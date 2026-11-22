#!/usr/bin/env python3
"""EM-2030 摆臂台架录制（BAM 辨识用），URT-2 直连总线。

摆臂、砝码、轨迹和舵机控制律都在 ostrbot/em3_bench.py。指南：docs/13-em3-bam-bench-guide.md。

    .venv/bin/python scripts/bam_bench/record_em3.py check                      # 读寄存器、行程、电压，不动舵机
    .venv/bin/python scripts/bam_bench/record_em3.py zero --weight 200 --pos 150  # 定零点（断力，左右各推一次）
    .venv/bin/python scripts/bam_bench/record_em3.py record --weight 200 --pos 100  # 一组配重的全部日志
    .venv/bin/python scripts/bam_bench/record_em3.py record --weight 0           # 只有摆臂
    .venv/bin/python scripts/bam_bench/record_em3.py record --fake --weight 100 --pos 100 --yes   # 不接硬件，假舵机

默认 ID 35（嘴巴舵机），端口自动找 /dev/cu.usbmodem*。ESP32 必须从总线上拔掉，否则两个主机抢总线。
增益只写 RAM（FLASH_SWITCH 为 0 时断电即恢复），结束或 Ctrl-C 时把 P/I/D、acc/dec、目标速度、
回包延时、控制模式写回原值，然后断力。

每条日志 6 s（bam.fit 会把一批日志截到最短的那条），前面先慢慢移到起点、停 1 s，后面慢慢回零。
写成 BAM 的原始 JSON（runs/bam_em3/<舵机>/raw/），另外加 pwm（占空比，带符号）、current（A）、
profile_position（舵机内部的目标）和 temp；报警（堵转等）的日志放进 raw_rejected/，不参与拟合。
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import math
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ostrbot import em3  # noqa: E402
from ostrbot import em3_bench as eb  # noqa: E402
from ostrbot.scs import INST_PING, INST_READ, INST_WRITE, build_packet, find_reply  # noqa: E402

OUT_ROOT = REPO / "runs" / "bam_em3"
BLOCK_ADDR = em3.REG_PRESENT_VOLTAGE                          # 0x40..0x4D: volt temp pwm pvel ppos vel pos cur
BLOCK_LEN = em3.REG_PRESENT_CURRENT + 2 - BLOCK_ADDR          # 14
RETURN_DELAY = 50                                             # x 2 us, what the firmware runs at
MOVE_DPS = 60.0                                               # getting to the start and back to zero
PRE_HOLD_S = 1.0
DROP_SETTLE_S = 2.5
ROBOT_ACC, ROBOT_DEC = 0, 0


def s16(v: int) -> int:
    return v - 65536 if v >= 32768 else v


# ----------------------------------------------------------------------------- clocks

class WallClock:
    def now(self) -> float:
        return time.perf_counter()

    def sleep(self, s: float) -> None:
        if s > 0:
            time.sleep(s)


class VirtualClock:
    """For --fake: time moves only when the fake bus is used or someone sleeps."""

    def __init__(self):
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += max(s, 0.0)


# ----------------------------------------------------------------------------- bus

class Link:
    """One servo through the URT-2: instruction out, status back, our own echo skipped."""

    def __init__(self, port: str, sid: int, baud: int = 1_000_000, timeout: float = 0.012):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0)
        self.sid = sid
        self.timeout = timeout
        self.last_error = 0

    def transact(self, inst: int, params: bytes = b"") -> tuple[int, bytes] | None:
        pkt = build_packet(self.sid, inst, params)
        self.ser.reset_input_buffer()
        self.ser.write(pkt)
        deadline = time.perf_counter() + self.timeout
        buf = b""
        while time.perf_counter() < deadline:
            n = self.ser.in_waiting
            if n:
                buf += self.ser.read(n)
                found = find_reply(buf, pkt, self.sid)
                if found is not None:
                    self.last_error = found[0]
                    return found
            else:
                time.sleep(0.0001)
        return None

    def close(self):
        self.ser.close()


class FakeLink:
    """A simulated EM-2030 with the arm on it, behind the same register interface.

    Law of em3_bench (10-bit grid, dead LSB, P/D), DC motor, Coulomb + Stribeck friction
    with a load term, armature, the profile at the target velocity, a stall alarm at
    MAX_CURRENT for CURRENT_TIME. Integrated at 0.5 ms on a VirtualClock; each
    transaction costs 1.0-1.6 ms of it. Parameters in TRUE, to see whether the fit finds them."""

    TRUE = dict(kt=0.6, R=9.0, armature=4e-4, f0=0.012, fs=0.010, ws=0.15, alpha=1.5,
                f_load=0.08, viscous=0.002, vin=7.4)

    def __init__(self, sid: int, clock: VirtualClock, load: eb.BenchLoad, zero_count: int = 1520,
                 seed: int = 0):
        self.sid = sid
        self.clock = clock
        self.load = load
        self.rng = random.Random(seed)
        self.zero = zero_count
        self.q = 0.0                      # rad from hanging straight down
        self.dq = 0.0
        self.t = clock.now()
        self.last_error = 0
        self.reg = {em3.REG_P_GAIN: 6000, em3.REG_I_GAIN: 0, em3.REG_D_GAIN: 150,
                    em3.REG_VEL_TARGET_ACC: 150, em3.REG_VEL_TARGET_DEC: 40,
                    em3.REG_VEL_TARGET_VELOCITY: em3.FULL_SPEED, em3.REG_RETURN_DELAY: 250,
                    em3.REG_CONTROL_MODE: em3.MODE_VELOCITY_POSITION, em3.REG_TORQUE_SWITCH: 0,
                    em3.REG_MIN_ANGLE_LIMIT: 0, em3.REG_MAX_ANGLE_LIMIT: 3000,
                    em3.REG_MAX_CURRENT: 400, em3.REG_CURRENT_TIME: 1000, em3.REG_TARGET_CURRENT: 400,
                    em3.REG_FLASH_SWITCH: 0, em3.REG_MODEL_NUMBER: em3.MODEL_EM2030,
                    em3.REG_VEL_TARGET_POSITION: zero_count}
        self.prof = self.q                 # the servo's own moving target, rad
        self.duty = 0.0
        self.current = 0.0
        self.over_s = 0.0
        self.alarm = 0

    U16 = {em3.REG_P_GAIN, em3.REG_I_GAIN, em3.REG_D_GAIN, em3.REG_VEL_TARGET_VELOCITY,
           em3.REG_MIN_ANGLE_LIMIT, em3.REG_MAX_ANGLE_LIMIT, em3.REG_MAX_CURRENT, em3.REG_CURRENT_TIME,
           em3.REG_TARGET_CURRENT, em3.REG_MODEL_NUMBER, em3.REG_VEL_TARGET_POSITION}

    def _advance(self):
        T = self.TRUE
        h = 0.0005
        tb = self.load
        I = tb.inertia() + T["armature"]
        while self.t + h <= self.clock.now():
            self.t += h
            on = self.reg[em3.REG_TORQUE_SWITCH] == 1
            goal = (self.reg[em3.REG_VEL_TARGET_POSITION] - self.zero) * math.radians(eb.COUNT_DEG)
            v = self.reg[em3.REG_VEL_TARGET_VELOCITY] * math.radians(eb.COUNT_DEG) * h
            self.prof = min(max(goal, self.prof - v), self.prof + v) if on else self.q
            d = float(eb.duty(self.prof, self.q, self.dq, self.reg[em3.REG_P_GAIN],
                              self.reg[em3.REG_D_GAIN], self.zero)) if on else 0.0
            vin = T["vin"]
            cur = (vin * d - T["kt"] * self.dq) / T["R"] if on else 0.0
            cap = self.reg[em3.REG_TARGET_CURRENT] / 1000.0
            if on and abs(cur) > cap:                    # the cap, as a duty window
                cur = math.copysign(cap, cur)
                d = (cur * T["R"] + T["kt"] * self.dq) / vin
            self.duty, self.current = d, cur
            tau_m = T["kt"] * cur if on else 0.0
            tau_g = -tb.gravity_arm() * math.sin(self.q)
            strib = math.exp(-abs(self.dq / T["ws"]) ** T["alpha"])
            fric = T["f0"] + T["fs"] * strib + T["f_load"] * abs(tau_m - tau_g) * (0.5 + strib)
            net = tau_m + tau_g
            tau_stop = I / h * self.dq + net
            net -= math.copysign(min(abs(tau_stop), fric + T["viscous"] * abs(self.dq)), tau_stop)
            a = net / I
            self.dq += a * h
            self.q += self.dq * h
            if on and abs(cur) * 1000 >= self.reg[em3.REG_MAX_CURRENT] * 0.98:
                self.over_s += h
                if self.over_s * 1000 >= self.reg[em3.REG_CURRENT_TIME]:
                    self.alarm |= 0x20
                    self.reg[em3.REG_TORQUE_SWITCH] = 0
            else:
                self.over_s = 0.0

    def _pos_count(self) -> int:
        deg = self.zero * eb.COUNT_DEG + math.degrees(self.q)
        return int(round(round(deg / eb.LSB_DEG) * eb.LSB_DEG / eb.COUNT_DEG))

    def transact(self, inst: int, params: bytes = b"") -> tuple[int, bytes] | None:
        self.clock.sleep(0.0010 + 0.0006 * self.rng.random())
        self._advance()
        if self.rng.random() < 0.002:
            return None
        self.last_error = self.alarm
        if inst == INST_PING:
            return self.alarm, b""
        if inst == INST_WRITE:
            addr, data = params[0], params[1:]
            if addr == em3.REG_TORQUE_SWITCH:
                self.reg[addr] = data[0]
                self.alarm = 0
                self.over_s = 0.0
                self.prof = self.q
            elif addr == em3.REG_VEL_TARGET_POSITION:
                c = em3.from_le16(data)
                c = min(max(c, self.reg[em3.REG_MIN_ANGLE_LIMIT]), self.reg[em3.REG_MAX_ANGLE_LIMIT])
                if self.reg[em3.REG_TORQUE_SWITCH] != 1:
                    self.prof = self.q
                self.reg[addr] = int(round(round(c * eb.COUNT_DEG / eb.LSB_DEG) * eb.LSB_DEG / eb.COUNT_DEG))
                self.reg[em3.REG_TORQUE_SWITCH] = 1
            elif addr in self.U16:
                self.reg[addr] = em3.from_le16(data)
            else:
                for k, b in enumerate(data):
                    self.reg[addr + k] = b
            return self.alarm, b""
        if inst == INST_READ:
            addr, n = params
            if self.alarm:
                return self.alarm, b""
            out = bytearray()
            a = addr
            while a < addr + n:
                if a == BLOCK_ADDR and n - (a - addr) >= BLOCK_LEN:
                    vin = self.TRUE["vin"] - 0.4 * abs(self.current) + 0.05 * self.rng.random()
                    out += bytes([int(round(vin * 10)), 30])
                    for v in (int(round(self.duty * 1000)), 0, 0,
                              int(round(math.degrees(self.dq) / 20) * 20), self._pos_count(),
                              int(round(self.current * 1000))):
                        out += em3.le16(v & 0xFFFF)
                    prof = int(round(self.zero + math.degrees(self.prof) / eb.COUNT_DEG))
                    out[a - addr + 6:a - addr + 8] = em3.le16(prof)
                    a += BLOCK_LEN
                elif a in self.U16:
                    out += em3.le16(self.reg.get(a, 0))
                    a += 2
                else:
                    out.append(self.reg.get(a, 0) & 0xFF)
                    a += 1
            return 0, bytes(out[:n])
        return None

    def close(self):
        pass


# ----------------------------------------------------------------------------- servo

class Servo:
    def __init__(self, link, clock):
        self.link = link
        self.clock = clock

    def read(self, addr: int, n: int, tries: int = 3) -> bytes | None:
        for _ in range(tries):
            r = self.link.transact(INST_READ, bytes([addr, n]))
            if r is not None and len(r[1]) == n:
                return r[1]
        return None

    def u8(self, addr):
        d = self.read(addr, 1)
        return None if d is None else d[0]

    def u16(self, addr):
        d = self.read(addr, 2)
        return None if d is None else em3.from_le16(d)

    def write(self, addr: int, data: bytes, verify: bool = True) -> bool:
        for _ in range(5):
            r = self.link.transact(INST_WRITE, bytes([addr]) + data)
            if not verify:
                return r is not None
            if r is not None and self.read(addr, len(data)) == data:
                return True
        return False

    def torque(self, on: bool) -> bool:
        return self.write(em3.REG_TORQUE_SWITCH, bytes([1 if on else 0]))

    def goal(self, count: int) -> bool:
        """No read-back: the goal write is on the clock of the trajectory."""
        r = self.link.transact(INST_WRITE, bytes([em3.REG_VEL_TARGET_POSITION]) + em3.le16(int(count)))
        return r is not None

    def block(self) -> tuple[dict | None, int]:
        """(state, error byte). With an alarm set the servo answers with no data."""
        r = self.link.transact(INST_READ, bytes([BLOCK_ADDR, BLOCK_LEN]))
        if r is None:
            return None, 0
        err, d = r
        if len(d) != BLOCK_LEN:
            return None, err
        g = lambda a: em3.from_le16(d[a - BLOCK_ADDR:])  # noqa: E731
        return {
            "volts": d[0] * 0.1,
            "temp": d[1],
            "pwm": s16(g(em3.REG_PRESENT_PWM)) * 0.001,             # x 0.1 % -> duty
            "profile": g(em3.REG_PRESENT_PROFILE_POSITION),
            "vel_dps": s16(g(em3.REG_PRESENT_VELOCITY)),            # 1 deg/s per unit (11-09 sniff)
            "pos": g(em3.REG_PRESENT_POSITION),
            "current": s16(g(em3.REG_PRESENT_CURRENT)) * 0.001,     # mA -> A
        }, err


SAVED = (  # (addr, length) put back at the end
    (em3.REG_P_GAIN, 6),                       # P, I, D
    (em3.REG_VEL_TARGET_VELOCITY, 4),          # velocity, acc, dec
    (em3.REG_RETURN_DELAY, 1),
    (em3.REG_TARGET_CURRENT, 2),
)


class Session:
    def __init__(self, args, load: eb.BenchLoad | None = None):
        self.args = args
        self.out = Path(args.out) if args.out else OUT_ROOT / f"id{args.id}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.bench_file = self.out / "bench.json"
        self.bench = json.loads(self.bench_file.read_text()) if self.bench_file.exists() else {}
        if args.fake:
            self.clock = VirtualClock()
            zero = self.bench.get("zero_count", 1520)
            self.link = FakeLink(args.id, self.clock, load or eb.BenchLoad.make(0, 0), zero_count=zero)
        else:
            self.clock = WallClock()
            self.link = Link(args.port or find_port(), args.id)
        self.servo = Servo(self.link, self.clock)
        self.saved: dict[int, bytes] = {}
        self.mode_saved = None

    # -- registers in and out
    def open(self, writes: bool) -> dict:
        s = self.servo
        if s.link.transact(INST_PING) is None:
            raise SystemExit(f"ID {self.args.id} 不应答：查电源、URT-2 端口、1 Mbps，以及 ESP32 已从总线上拔掉")
        info = {
            "model": s.u16(em3.REG_MODEL_NUMBER),
            "flash_switch": s.u8(em3.REG_FLASH_SWITCH),
            "mode": s.u8(em3.REG_CONTROL_MODE),
            "limits": (s.u16(em3.REG_MIN_ANGLE_LIMIT), s.u16(em3.REG_MAX_ANGLE_LIMIT)),
            "max_current_ma": s.u16(em3.REG_MAX_CURRENT),
            "current_time_ms": s.u16(em3.REG_CURRENT_TIME),
            "target_current_ma": s.u16(em3.REG_TARGET_CURRENT),
            "max_pwm": s.u16(em3.REG_MAX_PWM),
            "punch": s.u8(em3.REG_PWM_PUNCH),
            "deadband": (s.u8(em3.REG_CW_DEADBAND), s.u8(em3.REG_CCW_DEADBAND)),
            "return_delay": s.u8(em3.REG_RETURN_DELAY),
            "shutdown": s.u8(em3.REG_SHUTDOWN_CONDITION),
        }
        pid = s.read(em3.REG_P_GAIN, 6)
        info["pid"] = None if pid is None else tuple(em3.from_le16(pid[k:k + 2]) for k in (0, 2, 4))
        prof = s.read(em3.REG_VEL_TARGET_VELOCITY, 4)
        info["vel_acc_dec"] = None if prof is None else (em3.from_le16(prof), prof[2], prof[3])
        if not writes:
            return info
        if info["model"] not in BENCH_MODELS:
            raise SystemExit(f"型号 {info['model']}，不是 EM-2030（{'/'.join(map(str, BENCH_MODELS))}）")
        if info["flash_switch"] != 0 and not self.args.allow_flash:
            raise SystemExit("FLASH_SWITCH = 1：这时写增益会永久保存。先用 biped_servo_setup 把它关掉，"
                             "或者加 --allow-flash（结束时会写回原值，但中途断电就留下了）")
        for addr, n in SAVED:
            d = s.read(addr, n)
            if d is None:
                raise SystemExit(f"读不到 0x{addr:02X}")
            self.saved[addr] = d
        if info["mode"] != em3.MODE_VELOCITY_POSITION:
            self.mode_saved = info["mode"]
            s.torque(False)
            if not s.write(em3.REG_CONTROL_MODE, bytes([em3.MODE_VELOCITY_POSITION])):
                raise SystemExit("切不到模式 1")
        if not s.write(em3.REG_RETURN_DELAY, bytes([RETURN_DELAY])):
            print("  回包延时写不进去，保持原值")
        ok = s.write(em3.REG_VEL_TARGET_VELOCITY, em3.le16(em3.FULL_SPEED)) and \
            s.write(em3.REG_VEL_TARGET_ACC, bytes([ROBOT_ACC, ROBOT_DEC]))
        if not ok:
            raise SystemExit("目标速度 / acc / dec 写不进去")
        return info

    def restore(self):
        s = self.servo
        try:
            s.torque(False)
            for addr, d in self.saved.items():
                s.write(addr, d)
            if self.mode_saved is not None:
                s.write(em3.REG_CONTROL_MODE, bytes([self.mode_saved]))
        finally:
            self.link.close()

    # -- geometry
    @property
    def zero(self) -> int:
        if "zero_count" not in self.bench:
            raise SystemExit("还没有零点：先跑 zero")
        return int(self.bench["zero_count"])

    def to_count(self, q: float) -> int:
        return int(round(self.zero + math.degrees(q) / eb.COUNT_DEG))

    def to_rad(self, count: float) -> float:
        return math.radians((count - self.zero) * eb.COUNT_DEG)

    def save_bench(self):
        self.bench_file.write_text(json.dumps(self.bench, indent=2, ensure_ascii=False))


def find_port() -> str:
    ports = sorted(glob.glob("/dev/cu.usbmodem*")) + sorted(glob.glob("/dev/cu.usbserial*"))
    if not ports:
        raise SystemExit("找不到 URT-2（/dev/cu.usbmodem*）：插上它，或者用 --port")
    if len(ports) > 1:
        print(f"  有几个串口 {ports}，用 {ports[0]}；不对就 --port")
    return ports[0]


def load_from_args(args) -> eb.BenchLoad:
    return eb.BenchLoad.make(args.weight, args.pos, args.weight_g, args.arm_mass / 1000.0,
                             args.arm_com / 1000.0, args.arm_inertia)


# ----------------------------------------------------------------------------- commands

def cmd_check(args):
    ses = Session(args)
    try:
        info = ses.open(writes=False)
        st, err = ses.servo.block()
    finally:
        ses.link.close()
    print(f"ID {args.id}: 型号 {info['model']}  模式 {info['mode']}  FLASH_SWITCH {info['flash_switch']}")
    print(f"  P/I/D {info['pid']}   目标速度/acc/dec {info['vel_acc_dec']}   回包延时 {info['return_delay']}")
    print(f"  角度限位 {info['limits']}   MAX_CURRENT {info['max_current_ma']} mA / {info['current_time_ms']} ms   "
          f"TARGET_CURRENT {info['target_current_ma']} mA   MAX_PWM {info['max_pwm']}   punch {info['punch']}   "
          f"死区 {info['deadband']}   断力条件 0x{(info['shutdown'] or 0):02X}")
    if st:
        print(f"  现在：位置 {st['pos']}  电压 {st['volts']:.1f} V  温度 {st['temp']} °C  PWM {st['pwm']*100:+.1f} %  "
              f"电流 {st['current']*1000:+.0f} mA  报警 0x{err:02X}")
    if info["flash_switch"]:
        print("  ！FLASH_SWITCH = 1：record 默认拒绝写增益")
    if "zero_count" in ses.bench:
        z = ses.bench["zero_count"]
        lo, hi = info["limits"]
        need_lo = z - int(math.degrees(math.pi / 2) / eb.COUNT_DEG) - 50
        need_hi = z + int(math.degrees(math.pi / 2) / eb.COUNT_DEG) + 50
        ok = lo is not None and lo <= need_lo and hi >= need_hi
        print(f"  零点 {z}（{ses.bench.get('zero_method')}），±95° 需要 {need_lo}..{need_hi}：{'够' if ok else '不够，见指南'}")
    print("\n各种配重的最大重力矩（水平时）和对轴惯量：")
    for name, tau, inertia in eb.load_table():
        print(f"  {name:14s} {tau:6.3f} N·m   {inertia*1e4:5.2f}e-4 kg·m²")


def mean_pos(ses: Session, n: int = 25) -> tuple[float, float]:
    xs = []
    for _ in range(n * 2):
        st, _ = ses.servo.block()
        if st:
            xs.append(st["pos"])
        if len(xs) >= n:
            break
        ses.clock.sleep(0.01)
    if not xs:
        raise SystemExit("读不到位置")
    return float(np.mean(xs)), float(np.ptp(xs))


def cmd_zero(args):
    """断力后摆臂停下的位置受摩擦影响：左推一次、右推一次，取中点。"""
    load = load_from_args(args)
    ses = Session(args, load)
    try:
        ses.open(writes=False)
        ses.servo.torque(False)
        if args.hold:
            ask(args, "用铅垂线/水平仪把摆臂扶正到竖直向下，扶稳后回车")
            mid, spread = mean_pos(ses)
            ses.bench.update(zero_count=int(round(mid)), zero_method="hold", zero_spread=spread)
        else:
            reads = []
            for side in ("左", "右"):
                if args.fake:   # the fake has to be pushed by us
                    ses.link.q, ses.link.dq = (0.5 if side == "左" else -0.5), 0.0
                    ses.clock.sleep(3.0)
                ask(args, f"把摆臂往{side}推开 30° 左右，轻轻松手，等它完全停下后回车")
                p, spread = mean_pos(ses)
                reads.append(p)
                print(f"  {side}：{p:.1f}（抖动 {spread:.0f}）")
            mid = 0.5 * (reads[0] + reads[1])
            half = abs(reads[0] - reads[1]) * 0.5 * eb.COUNT_DEG
            fric = load.gravity_arm() * math.sin(math.radians(half))
            ses.bench.update(zero_count=int(round(mid)), zero_method=f"two-sided, {load.name}",
                             zero_halfgap_deg=round(half, 2), backdrive_friction_nm=round(fric, 4))
            print(f"  两边差的一半 {half:.1f}°：断力时的静摩擦约 {fric*1000:.1f} mN·m（{load.name}）")
            if half > 20:
                print("  ！差太大：摩擦相对重力矩太大，换更重的配重再做一次（200 g @ 150 mm）")
        ses.bench.update(servo_id=args.id, zero_date=dt.datetime.now().isoformat(timespec="seconds"))
        ses.save_bench()
        print(f"零点 {ses.bench['zero_count']}，写进 {ses.bench_file}")
        lo, hi = ses.servo.u16(em3.REG_MIN_ANGLE_LIMIT), ses.servo.u16(em3.REG_MAX_ANGLE_LIMIT)
        if lo is not None and (ses.bench["zero_count"] - 950 < lo or ses.bench["zero_count"] + 950 > hi):
            print(f"  ！限位 {lo}..{hi} 盖不住零点 ±95°：把摆臂在舵盘上转一个齿重装，让竖直向下靠近 1500")
    finally:
        ses.link.close()


def ask(args, prompt: str) -> None:
    if args.yes or args.fake:
        print(f"  {prompt}（--yes）")
        return
    input(f"  {prompt} ")


# The legs read 20303; the mouth servo (same part, user 2026-11-17) reads 20302,
# the number in the SDK notes.
BENCH_MODELS = (em3.MODEL_EM2030, 20302)


GUARD_ALARM = 0x100                          # not a servo bit: our clutch guard tripped
GUARD_WINDOW_S = 0.05
GUARD_SAMPLES = 10


class Stop(Exception):
    """This log is lost (alarm, a write that did not take); the next one can go on."""


class Abort(Exception):
    """Ctrl-C: stop everything."""


ABORT = {"flag": False}


def check_abort():
    if ABORT["flag"]:
        raise Abort("Ctrl-C")


def move_to(ses: Session, q_goal: float, keep: list | None = None) -> None:
    """Ramp the goal from where the arm is to q_goal at MOVE_DPS (torque on)."""
    st, _ = ses.servo.block()
    q = ses.to_rad(st["pos"]) if st else 0.0
    step = math.radians(MOVE_DPS)
    t0 = ses.clock.now()
    n = max(1, int(abs(q_goal - q) / step / 0.01))
    for k in range(1, n + 1):
        check_abort()
        target = q + (q_goal - q) * k / n
        ses.servo.goal(ses.to_count(target))
        _, err = ses.servo.block()
        if err:
            raise Stop(f"报警 0x{err:02X}（{em3.alarm_text(err)}）")
        dt_left = t0 + 0.01 * k - ses.clock.now()
        ses.clock.sleep(dt_left)


def hold(ses: Session, seconds: float) -> None:
    t_end = ses.clock.now() + seconds
    while ses.clock.now() < t_end:
        check_abort()
        _, err = ses.servo.block()
        if err:
            raise Stop(f"报警 0x{err:02X}（{em3.alarm_text(err)}）")
        ses.clock.sleep(0.005)


def record_one(ses: Session, info: dict, load: eb.BenchLoad, traj: str, P: int, D: int, amp: float) -> dict:
    s = ses.servo
    f = eb.TRAJECTORIES[traj]
    if not (s.write(em3.REG_P_GAIN, em3.le16(P)) and s.write(em3.REG_D_GAIN, em3.le16(D))
            and s.write(em3.REG_I_GAIN, em3.le16(0))):
        raise Stop("增益写不进去")
    st, _ = s.block()
    if st is None:
        raise Stop("读不到位置")
    s.goal(st["pos"])                        # torque on where it is, not at a stale goal
    move_to(ses, f(0.0, amp)[0])
    hold(ses, PRE_HOLD_S)

    entries, misses, alarm = [], 0, 0
    enabled, last_count = True, None
    # Clutch guard: torque through the slip clutch ~ I*q'' + gravity, q'' from the speed
    # register over 50 ms (it moves in 20 deg/s steps, so 20 ms read noise as
    # ~0.1 N*m and tripped on a stalled 100 g @ 150 mm); 10 samples in a row above --tau-guard -> torque off (the
    # unpowered servo brakes the arm) and the log goes to raw_rejected.
    inertia, kg = load.inertia(), load.gravity_arm()
    j_back, over, guard_t = 0, 0, None
    t0 = ses.clock.now()
    while True:
        check_abort()
        t = ses.clock.now() - t0
        if t >= eb.DURATION:
            break
        goal, en = f(t, amp)
        count = ses.to_count(goal)
        if en != enabled:
            if en:
                s.goal(count)
                last_count = count
            else:
                s.torque(False)
            enabled = en
        elif en and count != last_count:
            s.goal(count)
            last_count = count
        ta = ses.clock.now()
        st, err = s.block()
        tb = ses.clock.now()
        if err:
            alarm = err
            break
        if st is None:
            misses += 1
            continue
        entries.append({
            "timestamp": 0.5 * (ta + tb) - t0,
            "position": ses.to_rad(st["pos"]),
            "speed": math.radians(st["vel_dps"]),
            "load": 0.0,
            "input_volts": st["volts"],
            "goal_position": ses.to_rad(count) if en else goal,
            "torque_enable": bool(en),
            "pwm": st["pwm"],
            "current": st["current"],
            "profile_position": ses.to_rad(st["profile"]),
            "temp": float(st["temp"]),
        })
        if ses.args.tau_guard > 0 and en:
            now = entries[-1]["timestamp"]
            while entries[j_back]["timestamp"] < now - GUARD_WINDOW_S:
                j_back += 1
            span = now - entries[j_back]["timestamp"]
            if span > 0.75 * GUARD_WINDOW_S:
                qdd = (entries[-1]["speed"] - entries[j_back]["speed"]) / span
                tau = abs(inertia * qdd + kg * math.sin(entries[-1]["position"]))
                over = over + 1 if tau > ses.args.tau_guard else 0
                if over >= GUARD_SAMPLES:
                    s.torque(False)
                    guard_t, alarm, enabled = now, GUARD_ALARM, False
                    break

    if alarm:
        s.torque(False)                      # clears the alarm bits (and stops the guard's swing)
        ses.clock.sleep(DROP_SETTLE_S)
    elif not enabled:                        # after the drop: let it settle, then take it back
        hold_off = ses.clock.now() + DROP_SETTLE_S
        while ses.clock.now() < hold_off:
            s.block()
            ses.clock.sleep(0.01)
    st, _ = s.block()
    if st:
        s.goal(st["pos"])                    # torque on where it is
    move_to(ses, 0.0)
    hold(ses, 0.3)

    ts = np.array([e["timestamp"] for e in entries]) if entries else np.zeros(1)
    vin = float(np.mean([e["input_volts"] for e in entries])) if entries else 0.0
    meta = load.meta() | {
        "kp": P, "kd": D, "vin": round(vin, 3),
        "motor": f"em2030_id{ses.args.id}", "trajectory": traj, "amp": amp,
        "zero_count": ses.zero, "servo_id": ses.args.id,
        "target_current_ma": info["target_current_ma"] or 0, "max_current_ma": info["max_current_ma"] or 0,
        "acc": ROBOT_ACC, "dec": ROBOT_DEC, "target_velocity": em3.FULL_SPEED,
        "date": dt.datetime.now().isoformat(timespec="seconds"), "fake": bool(ses.args.fake),
        "alarm": alarm, "misses": misses, "guard_t": guard_t,
        "rate_hz": round(len(entries) / max(ts[-1] - ts[0], 1e-6), 1) if len(entries) > 1 else 0.0,
        "entries": entries,
    }
    return meta


def cmd_record(args):
    load = load_from_args(args)
    gains = [tuple(int(x) for x in g.split("/")) for g in args.gains.split(",")]
    plan = {(P, D): (args.traj.split(",") if args.traj else list(eb.plan_trajectories(load, P, D)))
            for P, D in gains}
    skipped = [f"P {P} D {D}" for (P, D), ts in plan.items() if not ts]
    plan = {k: ts for k, ts in plan.items() if ts}
    gains = list(plan)
    if skipped:
        print(f"这组配重惯量大，跳过 {', '.join(skipped)}（离合器）")
    trajs = sorted({t for ts in plan.values() for t in ts}, key=list(eb.TRAJECTORIES).index)
    n_logs = sum(len(ts) for ts in plan.values())
    for tname in trajs:
        if tname not in eb.TRAJECTORIES:
            raise SystemExit(f"没有轨迹 {tname}；有 {', '.join(eb.TRAJECTORIES)}")
    ses = Session(args, load)
    raw = ses.out / "raw"
    rejected = ses.out / "raw_rejected"
    raw.mkdir(exist_ok=True)
    rejected.mkdir(exist_ok=True)

    def on_sigint(_sig, _frm):
        ABORT["flag"] = True
    old = signal.getsignal(signal.SIGINT)
    try:
        info = ses.open(writes=True)
        z = ses.zero
        amps = {t: eb.amp_for_torque(t, load, args.tau_max, args.amp) for t in trajs}
        reach = [eb.trajectory_reach(t, amps[t]) for t in trajs]
        lo = min(r[0] for r in reach)
        hi = max(r[1] for r in reach)
        c_lo, c_hi = ses.to_count(lo), ses.to_count(hi)
        lim = info["limits"]
        if lim[0] is None or c_lo < lim[0] or c_hi > lim[1]:
            raise SystemExit(f"轨迹要 {c_lo}..{c_hi}（零点 {z}），舵机限位 {lim}：重装摆臂或调 --amp")
        tau = load.gravity_arm()
        print(f"{load.name}：配重 {load.mass*1000:.1f} g @ {load.length*1000:.0f} mm，水平时重力矩 {tau:.3f} N·m，"
              f"惯量 {load.inertia()*1e4:.2f}e-4 kg·m²；{n_logs} 条，"
              f"约 {n_logs*(eb.DURATION+6)/60:.0f} 分钟")
        for (P, D), ts in plan.items():
            print(f"  P {P} D {D}：{', '.join(ts)}")
        print(f"  峰值力矩上限 {args.tau_max:g} N·m，各轨迹幅度：" + "，".join(
            f"{t} {amps[t]:g}（{eb.goal_torque_peak(t, load, amps[t]):.2f}）" for t in trajs))
        if tau * math.sin(min(abs(hi), math.pi / 2) * 1.0) > 0.2:
            print("  ！90° 附近重力矩超过 0.2 N·m：P 4000 下会掉得很低，可能堵转报警（报警的日志会被丢进 raw_rejected）")
        ask(args, "摆臂周围清空、舵机夹牢后回车开始（Ctrl-C 随时停，会断力并写回寄存器）")
        signal.signal(signal.SIGINT, on_sigint)
        n_ok = n_bad = 0
        for P, D in gains:
            for tname in plan[(P, D)]:
                try:
                    log = record_one(ses, info, load, tname, P, D, amps[tname])
                except Stop as e:
                    print(f"  P {P} D {D} {tname}: 停 —— {e}")
                    ses.servo.torque(False)
                    ses.clock.sleep(1.0)
                    n_bad += 1
                    continue
                stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
                name = f"{load.name}_P{P}_D{D}_{tname}_a{amps[tname]:g}_{stamp}.json"
                bad = log["alarm"] or len(log["entries"]) < 50
                dest = (rejected if bad else raw) / name
                dest.write_text(json.dumps(log))
                e = log["entries"]
                peak_i = max((abs(x["current"]) for x in e), default=0) * 1000
                vmin = min((x["input_volts"] for x in e), default=0)
                err_max = max((abs(x["goal_position"] - x["position"]) for x in e if x["torque_enable"]), default=0)
                if log["alarm"] == GUARD_ALARM:
                    flag = f"  离合器保护：{log['guard_t']:.2f} s 力矩超 {args.tau_guard:g} N·m，已断力 → raw_rejected"
                elif log["alarm"]:
                    flag = f"  报警 0x{log['alarm']:02X} {em3.alarm_text(log['alarm'])} → raw_rejected"
                else:
                    flag = ""
                print(f"  P {P:5d} D {D:3d} {tname:16s} {len(e):5d} 点 {log['rate_hz']:5.0f} Hz  丢 {log['misses']:3d}  "
                      f"最大误差 {math.degrees(err_max):5.1f}°  峰值电流 {peak_i:4.0f} mA  最低电压 {vmin:.1f} V{flag}")
                n_bad += bool(bad)
                n_ok += not bad
        print(f"完成：{n_ok} 条进 {raw}，{n_bad} 条没用")
    except (Abort, KeyboardInterrupt) as e:
        print(f"停止：{e or 'Ctrl-C'}")
    finally:
        signal.signal(signal.SIGINT, old)
        ses.restore()
        print("已断力，寄存器已写回")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("check", "zero", "record"))
    ap.add_argument("--id", type=int, default=35, help="舵机 ID（嘴巴 35）")
    ap.add_argument("--port", default=None)
    ap.add_argument("--out", default=None, help="默认 runs/bam_em3/id<ID>")
    ap.add_argument("--weight", type=float, default=0, help="砝码标称克数 50/100/200，0 = 只有摆臂")
    ap.add_argument("--pos", type=float, default=150, help="配重位 mm：50/100/150")
    ap.add_argument("--weight-g", type=float, default=None, help="秤上称的砝码 + 护套克数（不给就用标称 + 护套）")
    ap.add_argument("--arm-mass", type=float, default=eb.ARM_MASS * 1000, help="摆臂克数（含舵盘螺丝）")
    ap.add_argument("--arm-com", type=float, default=eb.ARM_COM * 1000, help="摆臂重心到轴心 mm")
    ap.add_argument("--arm-inertia", type=float, default=eb.ARM_INERTIA, help="摆臂对轴惯量 kg·m²")
    ap.add_argument("--gains", default=",".join(f"{p}/{d}" for p, d in eb.DEFAULT_GAINS), help="P/D,P/D,...")
    ap.add_argument("--traj", default=None,
                    help="逗号分隔，所有增益都跑这些；不给就按 em3_bench.plan_trajectories（带配重时不跑 sin_time_square，"
                         "惯量大时只跑 P 4000/8000 D 600）")
    ap.add_argument("--amp", type=float, default=1.0, help="所有轨迹的角度乘这个数（重配重用 0.6–0.8）")
    ap.add_argument("--tau-max", type=float, default=0.2,
                    help="目标轨迹要的峰值力矩上限 N·m（I·|q''|+重力，按每条轨迹缩幅度；0 = 不限）。"
                         "舵机里有离合器，2026-11-17 200 g @ 50 mm 时打滑过一次")
    ap.add_argument("--tau-guard", type=float, default=0.3,
                    help="录制中估计的离合器力矩（I·q''+重力，50 ms 速度差分）连续 10 个点超过它就断力，0 = 关")
    ap.add_argument("--hold", action="store_true", help="zero：手扶竖直定零，不用左右推")
    ap.add_argument("--allow-flash", action="store_true")
    ap.add_argument("--fake", action="store_true", help="假舵机 + 虚拟时钟，不接硬件")
    ap.add_argument("--yes", action="store_true", help="不等回车")
    args = ap.parse_args(argv)
    if args.weight and args.pos not in eb.POSITIONS_MM:
        raise SystemExit(f"--pos 只有 {eb.POSITIONS_MM}")
    {"check": cmd_check, "zero": cmd_zero, "record": cmd_record}[args.cmd](args)


if __name__ == "__main__":
    main()
