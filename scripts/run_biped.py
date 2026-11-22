#!/usr/bin/env python3
"""robot v13 实机：监视、IMU 安装方向、站立、行走。电脑经 USB 连 ESP32（双足固件），ESP32 驱动总线上
最多 15 个 EM-2030。旧的 biped10（SC0043）不再支持，它最后一版固件和电脑程序是 3338d20。

策略在电脑上跑，50Hz，由 ESP32 的状态帧驱动节拍：每收到一帧就算一步、回一帧目标。
观测和动作映射与训练环境用的是同一份代码（ostrbot/walk_obs.py、walk_policy.py），
舵机零位/方向用 configs/robot_v13_servos.yaml，IMU 安装方向用 configs/robot_v13_imu.yaml，
都在电脑上换算，改标定不用重新烧录。

舵机分三种：策略控制的关节（按模型的执行器顺序，例如 robot_v13_neck_g1 是 10 条腿 + neck_pitch，
对应标定文件里的 neck）；标定文件里有、策略不控制的舵机，ARM 后由固件慢慢转到零位（CAD 姿态）
并保持；标定文件里没有的舵机不碰。

    pio run -d firmware -e biped -t upload                       # 先烧双足固件
    python scripts/run_biped.py --port /dev/cu.usbserial-XXXX monitor   # 看关节角、姿态、温度
    python scripts/run_biped.py --port ... imu                   # 标定 IMU 安装方向（两个姿态）
    python scripts/run_biped.py --port ... stand --run runs/biped_walk/<tag>      # 上力矩、站好
    python scripts/run_biped.py --port ... stand --run ... --level-imu   # 站在平桌面上重定 IMU 的"水平"
    python scripts/run_biped.py --port ... walk  --run runs/biped_walk/<tag> --vx 0.08
    python scripts/run_biped.py --port ... sysid --joint left_knee   # 悬空：单个关节阶跃 + 扫频，记录响应
    python scripts/run_biped.py --port ... sysid --joint left_hip_yaw --d 600   # 换一组舵机增益再辨识
    python scripts/run_biped.py --port ... sysid --floor --joint left_knee --steps 5 --chirp-amp 3   # 站在地上（带载）
    python scripts/run_biped.py --port ... gains                 # 读每个舵机的增益和基线，不上力矩
    python scripts/run_biped.py --sim walk --run runs/biped_walk/<tag> --yes      # 全流程在仿真里跑一遍

`stand`/`walk` 的流程：上传关节限位和每个舵机的角色 → ARM（保持当前姿态；不控制的舵机以
--hold-rate 转向零位）→ 1.5s 内慢慢过渡到起步姿态 → 回车开始（这时把机器人放到地上）→ 行走
→ 停步、站住 → 回车失能。时钟在指令为 0 时停住的策略（task.stand_clock: hold），停步时不等相位，
直接用最后的目标站住。
`walk --shadow` 不 ARM、不发动作，只在实时状态上跑一遍策略并记录它想发什么。
`sysid` 同样 ARM 并过渡到起步姿态，然后逐个关节（--joint，默认策略控制的全部关节，之间回车）
在起步角附近做 ±10/20/30° 阶跃（各 0.6 s）和 ±8° 0.3→6 Hz 的扫频（12 s），其余关节保持起步姿态；
每个关节一个 CSV + JSON 到 runs/servo_sysid/，每帧一行，带固件的时序（ostrbot/servo_sysid.py）。

舵机增益：`stand`/`walk`/`sysid` 的 --p --i --d --deadband --acc --dec 是这一次 ARM 给所有受控和
保持的舵机设的位置环（ARM 时写入、回读并打印，记进 sysid 的 JSON 和 walk 日志旁的 JSON）。只写
舵机内存，FLASH_SWITCH 保持 0，断电就没了。不给的：P 24000（策略训练时的值），其余用舵机的基线，
也就是没被任何一次运行改过时的值。ESP32 重启（烧录、复位键、看门狗）时舵机不断电，内存里还留着
上一次运行写的增益，所以基线由固件在舵机刚上电后的那次开机读出、按舵机 ID 存在 ESP32 自己的 flash
里；每次运行的 HELLO 又把增益请求清回默认，不加参数的运行因此总回到基线。`gains` 打印每个舵机
现在的值和基线，不上力矩。--sim 接受这些参数，仿真的固件照样记下、回读，物理模型不用它们。

**会动**：先悬空跑 stand，确认姿态和方向都对再落地。Ctrl-C 随时失能；固件侧还有
100ms 动作超时、关节限位、躯干倾斜（默认 45°）兜底。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import select
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ostrbot.biped_io import (  # noqa: E402
    CAL_ALIASES,
    CalibrationError,
    ImuMount,
    JointMap,
    firmware_servo_ids,
    tilt_deg,
)
from ostrbot.biped_link import BipedLink  # noqa: E402
from ostrbot.link import DEFAULT_BAUD, LinkError  # noqa: E402
from ostrbot.protocol import (  # noqa: E402
    BIPED_SLOTS,
    GAIN_KEEP8,
    GAIN_KEEP16,
    P_GAIN_DEFAULT,
    READ_US_NONE,
    AckFrame,
    BipedFlag,
    BipedGainsFrame,
    BipedServoGainsFrame,
    Command,
    Mode,
    MsgType,
    ServoGainsFlag,
)
from ostrbot.servo_setup import EM3, Calibration, plan_ids  # noqa: E402
from ostrbot.servo_sysid import SIM_NOTES, TIMING_NOTES, Profile, Unwrap, joint_response  # noqa: E402

SERVOS = REPO_ROOT / "configs" / "robot_v13_servos.yaml"
IMU = REPO_ROOT / "configs" / "robot_v13_imu.yaml"
# The model monitor/imu read the joints from when no --run is given.
WALK_CONFIG = REPO_ROOT / "configs" / "robot_v13_neck_walk.yaml"
SYSID_RUN = REPO_ROOT / "runs" / "biped_walk" / "robot_v13_neck_g1"
SYSID_DIR = REPO_ROOT / "runs" / "servo_sysid"
# The bodies this firmware drives: v14 is v13 with its sole pads, same servos and calibration.
EM3_MODELS = ("robot_v13", "robot_v14")
RETURN_DELAY_US = 100   # firmware/src/em3.h kReturnDelay x 2 us
SHORT = {"hip_yaw": "yaw", "hip_roll": "roll", "hip_pitch": "pitch", "knee": "knee", "ankle": "ankle"}


# ------------------------------------------------------------------ setup

def model_joints(cfg: dict) -> tuple[list[str], np.ndarray, np.ndarray]:
    m = mujoco.MjModel.from_xml_path(str(REPO_ROOT / cfg["model_dir"] / "scene.xml"))
    names = [m.actuator(i).name for i in range(m.nu)]
    return names, m.jnt_range[1:, 0] * 0.95, m.jnt_range[1:, 1] * 0.95


def sim_calibration(args, names: list[str]) -> Calibration:
    """No calibration file in --sim: the policy's joints plus one servo for every other
    slot of the firmware's ID table, as servo_<id>, all at the servo's centre."""
    cal = Calibration.new(str(args.servos), names, servo=EM3.name)
    ids = plan_ids(names)
    for sid in firmware_servo_ids():
        if sid and sid not in ids.values():
            cal.add_missing([f"servo_{sid}"])
            cal.joints[f"servo_{sid}"].id = sid
    for j in cal.joints.values():
        j.zero = EM3.center
    return cal


def load_joints(args, names: list[str]) -> JointMap:
    path = Path(args.servos)
    if args.sim and not path.exists():
        print(f"[sim] 没有 {path}，按固件的舵机 ID 表造一份理想标定")
        cal = sim_calibration(args, names)
    else:
        cal = Calibration.load(path)
    try:
        return JointMap.from_calibration(cal, names, require_checked=not args.allow_unchecked)
    except CalibrationError as exc:
        if not args.sim:
            raise
        print(f"[sim] 标定不完整，仿真里没定的方向按 +1、零位按文件里的：\n  {exc}")
        for j in cal.joints.values():
            j.sign = j.sign or 1
            j.zero_checked = True
        return JointMap.from_calibration(cal, names)


def open_link(args, cfg: dict, joints: JointMap, mount: ImuMount) -> tuple[BipedLink, object]:
    if args.sim:
        from ostrbot.sim_esp import SimEspPort
        # sysid is for the hanging robot: the sim pins the trunk in the air, unless --floor.
        hanging = args.cmd == "sysid" and not getattr(args, "floor", False)
        port = SimEspPort(cfg, joints, mount, delay=args.sim_delay, hang=0.15 if hanging else 0.0)
        link = BipedLink(port)
        link.connect(settle_s=0.0)
        return link, port
    if not args.port:
        raise LinkError("需要 --port（或者用 --sim）")
    link = BipedLink(args.port, args.baud)
    link.connect()
    return link, None


def print_logs(link: BipedLink) -> None:
    for line in link.drain_logs():
        print(f"  esp32 {line}")


def fmt_joints(names: list[str], q: np.ndarray) -> str:
    """Left leg, right leg, then anything else (robot v13's neck_pitch)."""
    rows = []
    for side in ("left", "right"):
        parts = [f"{SHORT.get(n.split('_', 1)[1], n)} {math.degrees(v):+6.1f}"
                 for n, v in zip(names, q) if n.startswith(side + "_")]
        rows.append(f"{side[0].upper()}: " + "  ".join(parts))
    rest = [f"{n} {math.degrees(v):+6.1f}" for n, v in zip(names, q)
            if not n.startswith(("left_", "right_"))]
    if rest:
        rows.append("+: " + "  ".join(rest))
    return "\n".join(rows)


def need_state(link: BipedLink, timeout: float = 1.0):
    state = link.wait_for_biped(timeout)
    if state is None:
        raise LinkError("收不到双足状态帧（固件烧的是 biped 吗？波特率对吗？）" + link.hint())
    return state


def fmt_held(joints: JointMap, pos, label: str = "保持零位") -> str:
    """The held servos' distance from their zero, deg (sign +1 where not set)."""
    if not joints.held_names or pos is None:
        return ""
    off = np.degrees(joints.held_offsets(pos))
    return f"{label}: " + "  ".join(f"{n} {v:+5.1f}" for n, v in zip(joints.held_names, off))


def fmt_timing(state) -> str:
    """Where the firmware's last cycle went, from the state frame, ms."""
    n = sum(1 for v in state.read_us if v != READ_US_NONE)
    each = f"，每个 {state.bus_us / n / 1e3:.2f}" if n else ""
    return (f"固件 ms：周期 {state.cycle_us / 1e3:.1f}  扫描 {state.pos_age_us / 1e3:.1f}"
            f"（读 {n} 个舵机 {state.bus_us / 1e3:.1f}{each}，IMU {state.imu_us / 1e3:.1f}，"
            f"收动作 {state.host_us / 1e3:.1f}）  增益读回 {state.gain_us / 1e3:.1f}  发帧 {state.tx_us / 1e3:.2f}")


def stdin_ready() -> bool:
    return bool(select.select([sys.stdin], [], [], 0)[0])


# ---------------------------------------------------------------- monitor

def cmd_monitor(args, cfg) -> int:
    names, lo, hi = model_joints(cfg)
    joints = load_joints(args, names)
    mount = ImuMount.load(Path(args.imu))
    link, _ = open_link(args, cfg, joints, mount)
    print(f"IMU 安装方向：{'已标定' if mount.measured else '未标定（按单位阵，先跑 imu）'}")
    slots = joints.slot_names()
    print("舵机槽位：" + "  ".join(f"{sid}={n or '(不用)'}" for sid, n in zip(joints.slot_ids, slots) if sid))
    with link:
        last_print = 0.0
        last_seq = None
        gaps = 0
        t_end = time.perf_counter() + args.seconds if args.seconds else math.inf
        while time.perf_counter() < t_end:
            state = need_state(link)
            if last_seq is not None and state.seq != last_seq + 1:
                gaps += 1
            last_seq = state.seq
            now = time.perf_counter()
            if now - last_print < 0.25:
                continue
            last_print = now
            q = joints.q_from_frame(state.pos)
            g = mount.gravity(state.gravity_unit)
            w = mount.gyro(state.gyro_rad_s)
            roll, pitch = tilt_deg(g)
            hot = int(np.argmax(state.temp_c))
            unread = [n for k, n in enumerate(slots) if n and not state.pos_valid >> k & 1]
            outside = [names[j] for j in range(len(names)) if not lo[j] <= q[j] <= hi[j]]
            print(f"\nseq {state.seq}  {state.mode.name} {state.fault.name}  {state.flags!r}  "
                  f"{state.volt_dv / 10:.1f}V  最高 {state.temp_c[hot]}C ({slots[hot] or hot})  丢帧 {gaps}")
            print(f"姿态 roll {roll:+6.1f}  pitch {pitch:+6.1f} deg   陀螺 "
                  + " ".join(f"{v:+.2f}" for v in w) + " rad/s（躯干系）")
            print(fmt_joints(names, q))
            if joints.held_names:
                print(fmt_held(joints, state.pos, "离零位（ARM 后保持零位）"))
            print("counts " + " ".join(f"{c:4d}" for c, sid in zip(state.pos, joints.slot_ids) if sid))
            print(fmt_timing(state))
            if unread:
                print(f"本周期没读到：{unread}")
            if outside:
                print(f"超出训练范围（ARM 会被拒）：{outside}")
            print_logs(link)
    return 0


# -------------------------------------------------------------------- imu

def mean_gravity(link: BipedLink, seconds: float = 1.0, settle: float = 0.3,
                 max_deg: float = 3.0) -> np.ndarray:
    """Mean gravity direction over `seconds` of fresh frames, after `settle` more.

    Everything buffered while the prompt waited is thrown away first: those
    frames are from while the robot was being put into the pose.
    """
    link.flush()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < settle:
        need_state(link)
    samples = []
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        state = need_state(link)
        if state.flags & BipedFlag.IMU_VALID:
            samples.append(state.gravity_unit)
    if len(samples) < 10:
        raise LinkError("IMU 没有数据（IMU_VALID 一直为 0）")
    G = np.array(samples)
    g = G.mean(axis=0)
    g /= np.linalg.norm(g)
    worst = float(np.degrees(np.arccos(np.clip(G @ g / np.linalg.norm(G, axis=1), -1, 1))).max())
    if worst > max_deg:
        raise LinkError(f"采样的 1 秒里重力方向变了 {worst:.1f}°（上限 {max_deg:.0f}°），拿稳再来")
    print(f"   1 秒内最大偏差 {worst:.2f}°，{len(samples)} 帧")
    return g


def cmd_imu(args, cfg) -> int:
    names, _, _ = model_joints(cfg)
    joints = load_joints(args, names)
    link, _ = open_link(args, cfg, joints, ImuMount(np.eye(3), measured=False))
    with link:
        need_state(link)
        input("1/2 机器人站正、躯干水平、静止，回车采样 1 秒 ...")
        g1 = mean_gravity(link)
        print(f"   芯片系重力 {np.round(g1, 3)}")
        input("2/2 整个机器人向前低头倾 15~30°，拿稳，回车采样 1 秒。\n"
              "    前 = 膝盖凸出方向的反面（膝盖像鸟腿一样朝后弯），也就是机器人走路的方向 ...")
        g2 = mean_gravity(link)
        print(f"   芯片系重力 {np.round(g2, 3)}")
    mount = ImuMount.from_two_poses(g1, g2)
    angle = math.degrees(math.acos(float(np.clip(g1 @ g2, -1, 1))))
    # 2026-10-15: a calibration tipped towards the knees (the robot's back) flipped forward
    # and left; the policy then saw roll and pitch inverted, shuffled and fell over.
    prev = ImuMount.load(Path(args.imu))
    if prev.measured:
        turn = math.degrees(math.acos(float(np.clip(prev.R[0] @ mount.R[0], -1, 1))))
        print(f"前向轴与上一次标定相差 {turn:.0f}°")
        if turn > 90 and not args.sim:
            print("!! 前后方向和上一次标定相反。要么电路板转了方向重装过，要么第 2 步倾错了方向"
                  "（往膝盖那一侧倾了）。")
            if input("确认电路板确实转过方向，输入 yes 写入；其他任何输入都不写：").strip() != "yes":
                print("未写入")
                return 1
    print(f"两个姿态相差 {angle:.1f}°。芯片 -> 躯干：")
    print(np.round(mount.R, 3))
    print(f"复核：姿态 1 → roll/pitch {np.round(tilt_deg(mount.gravity(g1)), 1)}，"
          f"姿态 2 → {np.round(tilt_deg(mount.gravity(g2)), 1)}（应为约 0/0 与 0/+{angle:.0f}）")
    if args.sim:
        print("[sim] 不写文件")
        return 0
    mount.save(Path(args.imu), note=f"two poses {angle:.0f} deg apart")
    print(f"已写入 {args.imu}")
    return 0


# ------------------------------------------------------------------ gains

GAIN_ARGS = ("p", "i", "d", "deadband", "acc", "dec")


def gains_request(args) -> BipedGainsFrame:
    """The BIPED_GAINS for --p --i --d --deadband --acc --dec; what is not given is the
    servo's baseline (P: P_GAIN_DEFAULT)."""
    def get(name, keep):
        v = getattr(args, name)
        return keep if v is None else int(v)
    return BipedGainsFrame(0, p=int(args.p), i=get("i", GAIN_KEEP16), d=get("d", GAIN_KEEP16),
                           deadband=get("deadband", GAIN_KEEP8), acc=get("acc", GAIN_KEEP8),
                           dec=get("dec", GAIN_KEEP8))


def requested(req: BipedGainsFrame) -> dict:
    """For the logs: None where the servo's baseline is used."""
    keep = {"p": GAIN_KEEP16, "i": GAIN_KEEP16, "d": GAIN_KEEP16, "deadband": GAIN_KEEP8,
            "acc": GAIN_KEEP8, "dec": GAIN_KEEP8}
    return {k: None if getattr(req, k) == keep[k] else getattr(req, k) for k in GAIN_ARGS}


def fmt_request(req: BipedGainsFrame) -> str:
    want = requested(req)
    label = {"p": "P", "i": "I", "d": "D", "deadband": "死区", "acc": "acc", "dec": "dec"}
    given = [f"{label[k]} {v}" for k, v in want.items() if v is not None]
    left = [label[k] for k, v in want.items() if v is None]
    return "，".join(given) + (f"；{'/'.join(left)} 用基线" if left else "")


def fmt_gain_set(g: dict) -> str:
    return (f"P {g['p']} I {g['i']} D {g['d']} 死区 {g['deadband_cw']}/{g['deadband_ccw']} "
            f"punch {g['punch']} acc/dec {g['acc']}/{g['dec']}")


def fmt_ids(ids) -> str:
    """11 12 13 21 -> "11-13 21"."""
    ids = sorted(ids)
    runs, start = [], None
    for k, v in enumerate(ids):
        if start is None:
            start = v
        if k + 1 == len(ids) or ids[k + 1] != v + 1:
            runs.append(str(start) if start == v else f"{start}-{v}")
            start = None
    return " ".join(runs)


def base_source(f: BipedServoGainsFrame) -> str:
    if not f.flags & ServoGainsFlag.BASE:
        return "none"
    if f.flags & ServoGainsFlag.FRESH:
        return "fresh"
    return "stored" if f.flags & ServoGainsFlag.STORED else "ram"


BASE_SOURCE_TEXT = {"fresh": "开机时舵机刚上电，读的", "stored": "ESP32 里存的",
                    "ram": "开机时内存里的（舵机没断过电，可能是上一次运行留下的）",
                    "none": "不知道（开机时没应答）"}


def gains_record(frames: dict, joints: JointMap | None) -> list[dict]:
    names = joints.slot_names() if joints is not None else [None] * BIPED_SLOTS
    return [{"slot": f.slot, "servo_id": f.servo_id, "name": names[f.slot] or None,
             "gains": f.gains(), "base": f.base(), "base_source": base_source(f)}
            for _, f in sorted(frames.items())]


def arm_with_gains(link: BipedLink, args, joints: JointMap) -> dict:
    """BIPED_GAINS, ARM, and what ARM set, read back, printed; returns it for the logs."""
    req = gains_request(args)
    print(f"舵机增益：{fmt_request(req)}" + ("（[sim] 物理模型不用它们）" if args.sim else ""))
    link.send_gains(req)
    link.arm()
    back = link.servo_gains
    groups: dict[str, list[int]] = {}
    for f in back.values():
        g = f.gains()
        groups.setdefault(fmt_gain_set(g) if g else "没读回", []).append(f.servo_id)
    print("ARMED，舵机回读：" + "；".join(f"{text}（{fmt_ids(ids)}）" for text, ids in groups.items()))
    missing = [int(joints.slot_ids[k]) for k in range(BIPED_SLOTS)
               if joints.active_mask >> k & 1 and k not in back]
    if missing:
        print(f"注意：这些舵机 ARM 后没报增益：{fmt_ids(missing)}（固件比电脑程序旧？）")
    return {"requested": requested(req), "requested_note": "null: the servo's baseline",
            "read_back": gains_record(back, joints)}


def cmd_gains(args, cfg) -> int:
    names, _, _ = model_joints(cfg)
    try:
        joints = load_joints(args, names)
    except CalibrationError as exc:
        print(f"标定读不全，只按舵机 ID 列：{exc}")
        joints = None
    mount = ImuMount.load(Path(args.imu))
    link, _ = open_link(args, cfg, joints, mount)
    with link:
        frames = link.read_gains()
        print_logs(link)
    rows = gains_record(frames, joints)
    # The CJK headings are two columns wide each.
    print(f"槽位 舵机  关节{'':12s} {'P':>6} {'I':>5} {'D':>5}   死区 punch  acc/dec   基线（不加参数时用）")
    for r in rows:
        g, b = r["gains"], r["base"]
        if g is None:
            print(f"{r['slot']:>4} {r['servo_id']:>4}  {r['name'] or '-':16s} 没应答")
            continue
        if b is None:
            base = "不知道"
        else:
            diff = [f"{k.upper() if k != 'punch' else k} {b[k]}" for k in ("p", "i", "d", "punch")
                    if b[k] != g[k]]
            if (b["deadband_cw"], b["deadband_ccw"]) != (g["deadband_cw"], g["deadband_ccw"]):
                diff.append(f"死区 {b['deadband_cw']}/{b['deadband_ccw']}")
            if (b["acc"], b["dec"]) != (g["acc"], g["dec"]):
                diff.append(f"acc/dec {b['acc']}/{b['dec']}")
            base = " ".join(diff) if diff else "同左"
        print(f"{r['slot']:>4} {r['servo_id']:>4}  {r['name'] or '-':16s} {g['p']:>6} {g['i']:>5} "
              f"{g['d']:>5} {str(g['deadband_cw']) + '/' + str(g['deadband_ccw']):>6} {g['punch']:>5} "
              f"{str(g['acc']) + '/' + str(g['dec']):>8}   {base}")
    sources: dict[str, list[int]] = {}
    for r in rows:
        if r["gains"] is not None:
            sources.setdefault(r["base_source"], []).append(r["servo_id"])
    for src, ids in sources.items():
        print(f"基线来源：{BASE_SOURCE_TEXT[src]}：{fmt_ids(ids)}")
    print(f"不加参数的 stand/walk/sysid：P {P_GAIN_DEFAULT}，其余用基线。只读，没写舵机。")
    return 0


# ---------------------------------------------------------- stand / walk

class Session:
    """ARM, ramp, hold, walk: everything that sends targets."""

    def __init__(self, args, cfg, link, joints, mount, names, lo, hi):
        self.args, self.cfg, self.link = args, cfg, link
        self.joints, self.mount, self.names = joints, mount, names
        self.lo, self.hi = lo, hi
        self.t0_us = None
        self.prev_us = None
        self.rows: list[dict] = []
        self.rejects = 0
        self.last_pos = None
        self.gaps = 0
        self.last_seq = None
        self.latency: list[float] = []
        self.timing: list[tuple] = []        # per frame: the firmware's cycle, ms
        self.goal_waits: list[float] = []    # per new goal: its action's wait in the firmware, ms
        self.last_action_seq = None
        self.sent_seq = 0
        self.sent_t = 0.0

    def limits(self) -> None:
        lo, hi = self.lo.copy(), self.hi.copy()
        path = Path(self.args.servos)
        cal = Calibration.load(path) if path.exists() else None
        margin = math.radians(3.0)
        for i, n in enumerate(self.names):
            j = None
            if cal is not None:
                c = [a for a in (n, *CAL_ALIASES.get(n, ())) if a in cal.joints]
                j = cal.joints[c[0]] if c else None
            if j is not None and j.lo is not None and j.hi is not None:
                lo[i] = max(lo[i], min(j.lo, j.hi) + margin)
                hi[i] = min(hi[i], max(j.lo, j.hi) - margin)
        self.lo, self.hi = lo, hi
        lo_c, hi_c, drive, hold = self.joints.limits_frame(lo, hi)
        rate = int(self.args.rate_limit * self.joints.counts_per_rad)
        hold_rate = max(1, int(self.args.hold_rate * self.joints.counts_per_rad))
        self.link.send_limits(lo_c, hi_c, rate, self.args.tilt_limit, drive, hold, hold_rate)

    def next_state(self):
        state = need_state(self.link, 0.2)
        if state.mode == Mode.FAULT:
            print_logs(self.link)
            slot = state.fault_joint
            raise LinkError(f"固件进入 FAULT：{state.fault.name}"
                            + ("" if slot == 0xFF else f"（槽位 {slot}：{self.joints.slot_names()[slot] or '?'}）"))
        if self.last_seq is not None and state.seq != self.last_seq + 1:
            self.gaps += state.seq - self.last_seq - 1
        self.last_seq = state.seq
        self.timing.append((state.cycle_us, state.pos_age_us, state.bus_us, state.imu_us,
                            state.host_us, state.gain_us, state.tx_us))
        if state.action_seq != self.last_action_seq and self.last_action_seq is not None:
            self.goal_waits.append(state.goal_wait_us / 1e3)
        self.last_action_seq = state.action_seq
        if self.t0_us is None:
            self.t0_us = state.t_us
        dt = 0.0 if self.prev_us is None else ((state.t_us - self.prev_us) & 0xFFFFFFFF) * 1e-6
        self.prev_us = state.t_us
        self.arrived = time.perf_counter()
        return state, dt, ((state.t_us - self.t0_us) & 0xFFFFFFFF) * 1e-6

    def send(self, q_target) -> tuple:
        """Send the joint targets (clipped to the limits); returns the slot counts sent."""
        counts = self.joints.frame_from_q(np.clip(q_target, self.lo, self.hi))
        self.sent_seq = self.link.send_targets(counts)
        self.sent_t = time.perf_counter()
        self.latency.append(self.sent_t - self.arrived)
        for frame in self.link.poll():
            if isinstance(frame, AckFrame) and frame.ref_type == MsgType.BIPED_ACTION:
                self.rejects += 1
        return counts

    def timing_report(self) -> None:
        """The firmware's cycle over the session (state frame timing fields)."""
        T = np.array([r for r in self.timing if r[0] > 0], dtype=float) / 1e3
        if len(T):
            names = ("周期", "扫描", "读舵机", "IMU", "收动作", "增益读回", "发帧")
            med, top = np.median(T, axis=0), T.max(axis=0)
            print("固件时序   : " + "，".join(f"{n} {m:.1f}/{t:.1f}" for n, m, t in zip(names, med, top))
                  + " ms（中位/最大）")
        if self.goal_waits:
            w = np.array(self.goal_waits)
            print(f"动作到写舵机: 中位 {np.median(w):.2f}ms，最大 {w.max():.2f}ms（固件里，从 USB 读到动作算起）")

    def ramp(self, q_goal: np.ndarray, seconds: float) -> np.ndarray:
        state, _, t = self.next_state()
        q_start = self.joints.q_from_frame(state.pos)
        t_start = t
        while True:
            u = min(1.0, (t - t_start) / seconds)
            u = 0.5 - 0.5 * math.cos(math.pi * u)
            self.send(q_start + u * (q_goal - q_start))
            if t - t_start >= seconds:
                return self.joints.q_from_frame(state.pos)
            state, _, t = self.next_state()

    def hold(self, q_goal: np.ndarray, prompt: str | None, seconds: float = 1.0) -> np.ndarray:
        """Hold a pose until Enter (or `seconds` with --yes), feeding the action timeout."""
        if prompt and not self.args.yes:
            print(prompt, end="", flush=True)
        state, _, t = self.next_state()
        t_start = t
        while True:
            self.send(q_goal)
            if prompt and not self.args.yes:
                if stdin_ready():
                    sys.stdin.readline()
                    break
            elif t - t_start >= seconds:
                break
            state, _, t = self.next_state()
        self.last_pos = state.pos
        return self.joints.q_from_frame(state.pos)

    def hold_until(self, q_goal: np.ndarray, done) -> None:
        """Hold a pose, feeding the action timeout, until `done()` (work on another thread)."""
        while not done():
            self.next_state()
            self.send(q_goal)

    def sample_gravity(self, pose: np.ndarray, seconds: float = 1.0, max_deg: float = 2.0) -> np.ndarray:
        """Mean chip-frame gravity over `seconds` while still holding `pose`."""
        samples = []
        state, _, t = self.next_state()
        t_end = t + seconds
        while t < t_end:
            self.send(pose)
            if state.flags & BipedFlag.IMU_VALID:
                samples.append(state.gravity_unit)
            state, _, t = self.next_state()
        if len(samples) < 10:
            raise LinkError("IMU 没有数据（IMU_VALID 一直为 0）")
        G = np.array(samples)
        g = G.mean(axis=0)
        g /= np.linalg.norm(g)
        worst = float(np.degrees(np.arccos(np.clip(G @ g / np.linalg.norm(G, axis=1), -1, 1))).max())
        if worst > max_deg:
            raise LinkError(f"采样的 {seconds:.0f} 秒里重力方向变了 {worst:.1f}°（上限 {max_deg:.0f}°），"
                            "别碰它，桌子放稳再来")
        return g

    def tracking_report(self, q_goal: np.ndarray, q: np.ndarray) -> None:
        err = np.degrees(q - q_goal)
        worst = int(np.argmax(np.abs(err)))
        print("姿态误差（实测 - 目标，deg）：")
        print(fmt_joints(self.names, np.radians(err)))
        if self.joints.held_names:
            print(fmt_held(self.joints, self.last_pos))
        if abs(err[worst]) > 8.0:
            print(f"!! {self.names[worst]} 差 {err[worst]:+.1f}°：负载太大、卡住，或者舵机没收到目标"
                  "（若所有关节都没动：SYNC WRITE 可能不被支持，把 board_config.h 的 kBipedSyncWrite 改成 false）")


def prepare(args, cfg, need_policy: bool):
    names, lo, hi = model_joints(cfg)
    joints = load_joints(args, names)
    mount = ImuMount.load(Path(args.imu))
    if not mount.measured:
        msg = f"IMU 安装方向未标定（{args.imu}），先跑 `run_biped.py imu`"
        if not args.sim:
            raise CalibrationError(msg)
        print(f"[sim] {msg}；仿真里按单位阵")
    ctrl = None
    if need_policy:
        from ostrbot.walk_policy import WalkController
        ctrl = WalkController(Path(args.run), args.which)
        if ctrl.names != names:
            raise CalibrationError("策略的关节顺序与模型不一致")
    return names, lo, hi, joints, mount, ctrl


def checked_start(link: BipedLink, s: Session) -> None:
    state = need_state(link)
    if state.mode == Mode.FAULT:
        if not s.args.clear_fault:
            raise LinkError(f"板子处于 FAULT（{state.fault.name}），确认机器人没事后加 --clear-fault")
        link.command(Command.CLEAR_FAULT)
        state = need_state(link)
    if not state.slots_valid(s.joints.active_mask):
        missing = [n for k, n in enumerate(s.joints.slot_names()) if n and not state.pos_valid >> k & 1]
        raise LinkError(f"这些舵机没应答：{missing}")
    if not state.flags & BipedFlag.IMU_VALID:
        raise LinkError("IMU 没有数据")
    if not state.flags & BipedFlag.IMU_CALIBRATED:
        print("注意：陀螺零偏还没在静止时测过（上电时在动）。可以静置后发 IMU_CALIBRATE，"
              "或者直接继续，影响很小。")
    s.limits()
    q = s.joints.q_from_frame(need_state(link).pos)
    outside = [f"{n} {math.degrees(v):+.0f}° 不在 [{math.degrees(a):+.0f}, {math.degrees(b):+.0f}]"
               for n, v, a, b in zip(s.names, q, s.lo, s.hi) if not a <= v <= b]
    if outside:
        raise LinkError("这些关节在限位外，ARM 会被拒，先用手掰回来：\n  " + "\n  ".join(outside))


def hold_with_status(s: Session, pose: np.ndarray, args) -> None:
    """Hold the pose until Enter (or --seconds with --yes), one status line a second.

    Put the robot down on the table during this: the trunk's roll/pitch should
    read ~0 standing on flat ground in this pose (the reference keeps the trunk
    level), which checks the IMU calibration's "level" better than holding it
    by hand; the worst joint error shows how hard the servos work against the load.
    """
    if not args.yes:
        print("保持中。可以把机器人放到桌面上看它站不站得住；回车失能（先扶住）。")
    state, _, t = s.next_state()
    t_start = last_print = t
    while True:
        s.send(pose)
        if t - last_print >= 1.0:
            last_print = t
            q = s.joints.q_from_frame(state.pos)
            err = np.degrees(q - pose)
            worst = int(np.argmax(np.abs(err)))
            roll, pitch = tilt_deg(s.mount.gravity(state.gravity_unit))
            hot = int(np.argmax(state.temp_c))
            held = np.degrees(np.abs(s.joints.held_offsets(state.pos))) if s.joints.held_names else None
            print(f"  躯干 roll {roll:+5.1f}  pitch {pitch:+5.1f} deg | 最大关节误差 {err[worst]:+5.1f} deg "
                  f"({s.names[worst]})"
                  + ("" if held is None else f" | 保持零位最大偏离 {held.max():.1f} deg")
                  + f" | 最高温 {state.temp_c[hot]}C ({s.joints.slot_names()[hot] or hot})", flush=True)
        if args.yes:
            if t - t_start >= args.seconds:
                break
        elif stdin_ready():
            sys.stdin.readline()
            break
        state, _, t = s.next_state()


def level_imu(s: Session, pose: np.ndarray, args) -> None:
    """Re-level the IMU with the robot standing in the start pose on a flat table.

    The forward axis is kept from the two-pose calibration (`imu`); "up" is
    replaced by the gravity measured now. Needed after the board is moved or
    remounted: the IMU sits on it.
    """
    s.hold(pose, "把机器人放到平整的桌面上，双脚放平、手离开，回车采样 1 秒 ... ", seconds=0.5)
    g = s.sample_gravity(pose)
    old = tilt_deg(s.mount.gravity(g))
    new = s.mount.releveled(g)
    turn = math.degrees(math.acos(float(np.clip(np.dot(new.R[0], s.mount.R[0]), -1, 1))))
    print(f"   按旧标定站着读 roll {old[0]:+.1f}° pitch {old[1]:+.1f}°；新标定 → "
          f"{np.round(tilt_deg(new.gravity(g)), 1)}，前向轴改动 {turn:.1f}°")
    s.mount = new
    if args.sim:
        print("[sim] 不写文件")
    else:
        new.save(Path(args.imu), note=f"re-levelled standing on a table (was roll {old[0]:+.1f}, pitch {old[1]:+.1f})")
        print(f"   已写入 {args.imu}")


def cmd_stand(args, cfg) -> int:
    names, lo, hi, joints, mount, ctrl = prepare(args, cfg, need_policy=True)
    link, port = open_link(args, cfg, joints, mount)
    with link:
        s = Session(args, cfg, link, joints, mount, names, lo, hi)
        checked_start(link, s)
        pose = ctrl.start_pose()
        arm_with_gains(link, args, joints)
        print("过渡到起步姿态 ...")
        try:
            s.ramp(pose, args.ramp)
            q = s.hold(pose, None, seconds=0.5)
            s.tracking_report(pose, q)
            if args.level_imu:
                level_imu(s, pose, args)
            hold_with_status(s, pose, args)
        finally:
            link.disarm()
            print("DISARMED")
        print_logs(link)
        s.timing_report()
    return 0


def cmd_walk(args, cfg) -> int:
    names, lo, hi, joints, mount, ctrl = prepare(args, cfg, need_policy=True)
    vx_max = float(ctrl.cfg["task"]["cmd_vx"][1])
    if args.vx is None:
        args.vx = round(vx_max / 2, 3)
    if not 0.0 <= args.vx <= vx_max:
        raise CalibrationError(f"--vx {args.vx} 不在这个策略训练过的范围 [0, {vx_max}] m/s 内")
    link, port = open_link(args, cfg, joints, mount)
    print(f"策略 {args.run} ({args.which})，步态周期 {ctrl.period:.2f}s，速度 {args.vx:.2f} m/s，"
          f"{'SHADOW：不会动' if args.shadow else 'LIVE：会动'}")
    log_path = Path(args.log) if args.log else (
        REPO_ROOT / "runs" / "biped_real" / f"{time.strftime('%Y%m%d-%H%M%S')}{'-sim' if args.sim else ''}.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exit_reason = "completed"
    xy0 = None
    gains = None
    with link:
        s = Session(args, cfg, link, joints, mount, names, lo, hi)
        if not args.shadow:
            checked_start(link, s)
            pose = ctrl.start_pose()
            gains = arm_with_gains(link, args, joints)
            print("过渡到起步姿态 ...")
        try:
            if not args.shadow:
                s.ramp(pose, args.ramp)
                s.hold(pose, "已站好。把机器人放到地上，回车开始走 ... ", seconds=0.5)
            state, _, t = s.next_state()
            ctrl.reset(joints.q_from_frame(state.pos), phase=0.0)
            t_walk = t
            xy0 = None if port is None else port.trunk_xy
            stopping_at = None
            while True:
                state, dt, t = s.next_state()
                tw = t - t_walk
                if tw < args.seconds:
                    cmd = args.vx * min(1.0, tw / max(args.cmd_ramp, 1e-6))
                else:
                    cmd = 0.0
                    # Step in place for stop_seconds, then stop in the double support
                    # just before the phase wraps: both feet down, and at zero speed
                    # the reference there is the start pose. A policy whose clock holds
                    # at cmd 0 has been standing all along, at whatever phase it stopped.
                    if tw >= args.seconds + args.stop_seconds and (ctrl.hold_clock or ctrl.phase >= 0.9):
                        stopping_at = t
                        break
                q = joints.q_from_frame(state.pos)
                g = mount.gravity(state.gravity_unit)
                w = mount.gyro(state.gyro_rad_s)
                target, a, _ = ctrl.step(g, w, q, dt if dt > 0 else ctrl.dt, cmd)
                if not args.shadow:
                    s.send(target)
                roll, pitch = tilt_deg(g)
                row = {"t": round(tw, 4), "dt_ms": round(dt * 1e3, 2), "t_us": state.t_us,
                       "cycle_ms": state.cycle_us / 1e3, "sweep_ms": state.pos_age_us / 1e3,
                       "goal_wait_ms": state.goal_wait_us / 1e3,
                       "goal_age_ms": ((state.t_us - state.goal_t_us) & 0xFFFFFFFF) / 1e3
                       if state.goal_t_us else "",
                       "phase": round(ctrl.phase, 4),
                       "cmd": round(cmd, 3), "roll_deg": round(roll, 2), "pitch_deg": round(pitch, 2),
                       "flags": int(state.flags), "temp_max": max(state.temp_c),
                       "pos_valid": state.pos_valid, "volt_min_v": state.volt_dv / 10}
                for n, v, tv, av in zip(names, q, target, a):
                    row[f"q_{n}"] = round(math.degrees(v), 2)
                    row[f"tgt_{n}"] = round(math.degrees(tv), 2)
                    row[f"a_{n}"] = round(float(av), 3)
                for n, v in zip(joints.held_names, joints.held_offsets(state.pos)):
                    row[f"held_{n}"] = round(math.degrees(v), 2)
                row.update({f"gyro_{k}": round(float(v), 3) for k, v in zip("xyz", w)})
                row["heading_deg"] = round(math.degrees(ctrl.heading_est.heading), 2)
                s.rows.append(row)
            if not args.shadow and stopping_at is not None:
                # The last target, not the start pose: the pose it stopped in, no jump.
                s.hold(ctrl.target, "停下了。扶住机器人，回车失能 ... ", seconds=1.0)
        except KeyboardInterrupt:
            exit_reason = "Ctrl-C"
            print("\nCtrl-C")
        except LinkError as exc:
            exit_reason = str(exc)
            print(f"\n中止：{exc}")
        finally:
            if not args.shadow:
                link.disarm()
                print("DISARMED")
        print_logs(link)

    if s.rows:
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(s.rows[0].keys()))
            writer.writeheader()
            writer.writerows(s.rows)
        meta = {"policy_run": str(args.run), "which": args.which, "vx": args.vx,
                "seconds": args.seconds, "shadow": bool(args.shadow), "sim": bool(args.sim),
                "exit_reason": exit_reason, "rate_limit_rad_s": args.rate_limit,
                "tilt_limit_deg": args.tilt_limit, "gains": gains}
        log_path.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    walked = s.rows
    print()
    print(f"结束原因   : {exit_reason}")
    print(f"控制步     : {len(walked)}，丢状态帧 {s.gaps}，动作被拒 {s.rejects}")
    if walked:
        dts = np.array([r["dt_ms"] for r in walked[1:]])
        if len(dts):
            print(f"帧间隔     : 中位 {np.median(dts):.1f}ms，最大 {dts.max():.1f}ms")
        if s.latency:
            lat = np.array(s.latency) * 1e3
            print(f"收帧到发目标: 中位 {np.median(lat):.2f}ms，p99 {np.percentile(lat, 99):.2f}ms")
        s.timing_report()
        rolls = np.abs([r["roll_deg"] for r in walked])
        pitches = np.abs([r["pitch_deg"] for r in walked])
        print(f"躯干倾斜   : |roll| 均值 {rolls.mean():.1f}° 最大 {rolls.max():.1f}°，"
              f"|pitch| 均值 {pitches.mean():.1f}° 最大 {pitches.max():.1f}°")
        print(f"舵机温度   : 最高 {max(r['temp_max'] for r in walked)}C")
        if joints.held_names:
            worst = max(abs(r[f"held_{n}"]) for r in walked for n in joints.held_names)
            print(f"保持零位   : {len(joints.held_names)} 个舵机，行走中最大偏离 {worst:.1f}°")
    if port is not None and xy0 is not None:
        d = port.trunk_xy - xy0
        dur = max(walked[-1]["t"], 1e-6) if walked else 1.0
        print(f"[sim] 位移 x {d[0]:+.3f} m，y {d[1]:+.3f} m，平均 {d[0] / dur:.3f} m/s")
    print(f"日志       : {log_path}")
    return 0 if exit_reason == "completed" else 1


# ------------------------------------------------------------------ sysid

def pick_joints(spec, names: list[str], joints: JointMap) -> list[int]:
    """--joint: policy joint names (or the calibration's: neck), their number in the
    policy's order (0..), or servo IDs (11..); default every joint the policy drives."""
    if not spec:
        return list(range(len(names)))
    by_id = {int(sid): i for i, sid in enumerate(joints.ids)}
    out = []
    for tok in (t.strip() for item in spec for t in item.split(",") if t.strip()):
        alias = [i for i, n in enumerate(names) if tok in CAL_ALIASES.get(n, ())]
        if tok in names:
            i = names.index(tok)
        elif alias:
            i = alias[0]
        elif tok.isdigit() and int(tok) < len(names):
            i = int(tok)
        elif tok.isdigit() and int(tok) in by_id:
            i = by_id[int(tok)]
        else:
            raise CalibrationError(f"--joint {tok}：不是策略的关节名、序号（0..{len(names) - 1}）"
                                   f"或舵机 ID（{sorted(by_id)}）")
        if i not in out:
            out.append(i)
    return out


def slot_labels(joints: JointMap) -> list[str]:
    return [f"s{k:02d}_{n or 'off'}" for k, n in enumerate(joints.slot_names())]


def sysid_row(s: Session, state, sent, unwrap: Unwrap, labels: list[str], segment: str,
              offset: float, t_session: float) -> dict:
    """One state frame, with the targets sent in answer to it (servo_sysid.TIMING_NOTES)."""
    j = s.joints
    t = unwrap(state.t_us)
    sweep = state.sweep_t_us
    row = {"host_rx_s": round(s.arrived - t_session, 6), "host_tx_s": round(s.sent_t - t_session, 6),
           "seq": state.seq, "t_us": state.t_us, "t": t, "segment": segment,
           "cmd_offset_deg": round(math.degrees(offset), 3), "mode": state.mode.name,
           "flags": int(state.flags), "pos_valid": state.pos_valid, "pos_age_us": state.pos_age_us,
           "sweep_t_us": sweep, "sweep_t": unwrap.other(sweep), "cycle_us": state.cycle_us,
           "bus_us": state.bus_us, "imu_us": state.imu_us, "host_us": state.host_us,
           "gain_us": state.gain_us, "tx_us": state.tx_us, "goal_t_us": state.goal_t_us,
           "goal_t": unwrap.other(state.goal_t_us) if state.goal_t_us else "",
           "goal_wait_us": state.goal_wait_us, "action_seq": state.action_seq, "sent_seq": s.sent_seq}
    meas, tgt, sent_rad = j.slot_rad(state.pos), j.slot_rad(state.target), j.slot_rad(sent)

    def rad(v):
        return round(float(v), 5) if np.isfinite(v) else ""

    for k, label in enumerate(labels):
        valid = bool(state.pos_valid >> k & 1)
        read = state.read_us[k]
        row[f"meas_counts_{label}"] = state.pos[k] if valid else ""
        row[f"meas_rad_{label}"] = rad(meas[k]) if valid else ""
        row[f"read_us_{label}"] = read
        row[f"read_t_{label}"] = unwrap.other((sweep + read) & 0xFFFFFFFF) if read != READ_US_NONE else ""
        row[f"fw_tgt_counts_{label}"] = state.target[k]
        row[f"fw_tgt_rad_{label}"] = rad(tgt[k])
        row[f"sent_counts_{label}"] = sent[k]
        row[f"sent_rad_{label}"] = rad(sent_rad[k])
    g = s.mount.gravity(state.gravity_unit)
    w = s.mount.gyro(state.gyro_rad_s)
    row.update({f"gravity_{a}": round(float(v), 5) for a, v in zip("xyz", g)})
    row.update({f"gyro_{a}": round(float(v), 4) for a, v in zip("xyz", w)})
    row["volt_min_v"] = state.volt_dv / 10
    row["temp_max_c"] = max(state.temp_c)
    return row


def sysid_joint(s: Session, pose: np.ndarray, i: int, profile: Profile, labels: list[str],
                t_session: float, rows: list[dict], pair: tuple = ()) -> None:
    """Joint i through the profile, each (joint, gain) of `pair` along with it, the rest at `pose`;
    one row per state frame."""
    unwrap = Unwrap()
    state, _, t = s.next_state()
    t_start = t
    while t - t_start < profile.duration:
        offset, segment = profile.offset(t - t_start)
        q = pose.copy()
        q[i] += offset
        for j, gain in pair:
            q[j] += gain * offset
        sent = s.send(q)
        rows.append(sysid_row(s, state, sent, unwrap, labels, segment, offset, t_session))
        state, _, t = s.next_state()


def sysid_summary(rows: list[dict], label: str) -> dict:
    def num(v):
        return math.nan if v == "" else float(v)
    goal = [(num(r["goal_t"]), num(r[f"fw_tgt_rad_{label}"])) for r in rows if r["goal_t"] != ""]
    meas = [(num(r[f"read_t_{label}"]), num(r[f"meas_rad_{label}"])) for r in rows]
    if not goal:
        return joint_response([], [], [], [])
    g_t, g_v = zip(*goal)
    m_t, m_v = zip(*meas)
    return joint_response(g_t, g_v, m_t, m_v)


def write_sysid(path: Path, rows: list[dict], meta: dict) -> None:
    with open(path.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")


def config_start_pose(cfg: dict) -> np.ndarray:
    """What WalkController.start_pose() gives for a run of this training config: the
    reference gait at phase 0 and zero speed, or its crouch for a no-reference policy."""
    from ostrbot.gait import GaitParams, ReferenceGait
    from ostrbot.walk_obs import is_free
    gait = ReferenceGait(REPO_ROOT / cfg["model_dir"] / "scene.xml", GaitParams.from_config(cfg["gait"]))
    return gait.crouch.copy() if is_free(cfg["task"]) else gait.joints(0.0, 0.0)


def cmd_sysid(args, cfg) -> int:
    names, lo, hi, joints, mount, ctrl = prepare(args, cfg, need_policy=not args.config)
    picked = pick_joints(args.joint, names, joints)
    pair = tuple((pick_joints([tok.split(":")[0]], names, joints)[0], float(tok.split(":")[1]) if ":" in tok else 1.0)
                 for tok in args.pair)
    profile = Profile(steps_deg=tuple(args.steps), step_hold=args.step_hold,
                      chirp_amp_deg=args.chirp_amp, chirp_f0=args.chirp_f0, chirp_f1=args.chirp_f1,
                      chirp_seconds=args.chirp_seconds, chirp_amp_end_deg=args.chirp_amp_end)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + ("-sim" if args.sim else "")
    labels = slot_labels(joints)
    slot_names = joints.slot_names()
    print(f"关节：{', '.join(f'{names[i]}（舵机 {int(joints.ids[i])}）' for i in picked)}；"
          f"每个 {profile.duration:.1f}s，输出到 {out_dir}")
    link, port = open_link(args, cfg, joints, mount)
    t_session = time.perf_counter()
    summaries: dict[str, dict] = {}
    exit_reason = "completed"
    gains = None
    leftover: list[tuple[int, list[dict]]] = []   # an interrupted joint's rows

    def finish(i: int, rows: list[dict]) -> None:
        """Summary, sidecar and CSV of joint i's recording, and its line."""
        slot = int(joints.slots[i])
        res = sysid_summary(rows, labels[slot])
        summaries[names[i]] = res
        read_order = sorted((k for k in range(BIPED_SLOTS)
                             if rows[-1][f"read_us_{labels[k]}"] != READ_US_NONE),
                            key=lambda k: rows[-1][f"read_us_{labels[k]}"])
        meta = {
            "joint": names[i], "policy_index": i, "slot": slot,
            "servo_id": int(joints.ids[i]), "column": labels[slot],
            "complete": rows[-1]["t"] - rows[0]["t"] >= (profile.duration - 0.1) * 1e6,
            "calibration": {"file": str(args.servos), "zero_counts": int(joints.zero[i]),
                            "sign": int(joints.sign[i]),
                            "counts_per_rad": float(joints.counts_per_rad)},
            "start_pose_rad": {nm: float(v) for nm, v in zip(names, pose)},
            "limits_rad": {"lo": float(s.lo[i]), "hi": float(s.hi[i])},
            "profile": profile.as_dict(),
            "firmware": {"sample_period_ms": 20, "return_delay_us": RETURN_DELAY_US,
                         "rate_limit_rad_s": args.rate_limit,
                         "tilt_limit_deg": args.tilt_limit},
            "slots": [{"slot": k, "servo_id": int(joints.slot_ids[k]),
                       "name": slot_names[k] or None, "column": labels[k],
                       "role": "drive" if joints.drive_mask >> k & 1 else
                       "hold" if joints.hold_mask >> k & 1 else "off"}
                      for k in range(BIPED_SLOTS)],
            "read_order": read_order,
            "timing": dict(TIMING_NOTES, **({"sim": SIM_NOTES} if args.sim else {})),
            "sim": bool(args.sim), "sim_delay_s": args.sim_delay if args.sim else None,
            "policy_run": None if args.config else str(args.run), "config": args.config,
            "model_dir": cfg["model_dir"], "gains": gains, "summary": res,
            "pair": {names[j]: gain for j, gain in pair},
        }
        path = out_dir / f"{stamp}-{names[i]}"
        write_sysid(path, rows, meta)
        print(f"   {fmt_sysid(names[i], res)}\n   → {path}.csv")

    # The summary and the ~1 MB CSV of a joint take longer than the firmware's 100 ms
    # action timeout (2026-11-03 on the robot: ACTION_TIMEOUT right after the first
    # joint), so they run off the control loop while it keeps holding the pose.
    worker = ThreadPoolExecutor(max_workers=1)
    with link:
        s = Session(args, cfg, link, joints, mount, names, lo, hi)
        checked_start(link, s)
        pose = ctrl.start_pose() if ctrl is not None else config_start_pose(cfg)
        gains = arm_with_gains(link, args, joints)
        print("过渡到起步姿态 ...")
        try:
            s.ramp(pose, args.ramp)
            for n, i in enumerate(picked, 1):
                slot = int(joints.slots[i])
                where = "机器人双脚着地、站稳、手在旁边护着，" if getattr(args, "floor", False) else ""
                s.hold(pose, f"{n}/{len(picked)} {names[i]}（舵机 {int(joints.ids[i])}，槽位 {slot}），"
                             f"{where}回车开始 ... ", seconds=0.5)
                rows: list[dict] = []
                try:
                    sysid_joint(s, pose, i, profile, labels, t_session, rows, pair)
                except BaseException:
                    if rows:
                        leftover.append((i, rows))   # written after DISARM
                    raise
                job = worker.submit(finish, i, rows)
                s.hold_until(pose, job.done)
                job.result()
            s.hold(pose, None, seconds=0.5)
        except KeyboardInterrupt:
            exit_reason = "Ctrl-C"
            print("\nCtrl-C")
        except LinkError as exc:
            exit_reason = str(exc)
            print(f"\n中止：{exc}")
        finally:
            link.disarm()
            print("DISARMED")
            worker.shutdown(wait=True)
        for i, rows in leftover:
            finish(i, rows)
        print_logs(link)
    print()
    print(f"结束原因   : {exit_reason}")
    print(f"丢状态帧 {s.gaps}，动作被拒 {s.rejects}")
    s.timing_report()
    for name, res in summaries.items():
        print("  " + fmt_sysid(name, res))
    return 0 if exit_reason == "completed" else 1


def fmt_sysid(name: str, res: dict) -> str:
    gains = res["step_gains"]
    return (f"{name:16s} 滞后 {res['lag_s'] * 1e3:5.0f} ms（相关 {res['corr']:.3f}）  "
            f"阶跃增益 {res['step_gain']:.2f}（{len(gains)} 个阶跃）  "
            f"最高速度 {res['top_speed_rad_s']:.1f} rad/s")


def ranged(lo: int, hi: int):
    def parse(text: str) -> int:
        v = int(text)
        if not lo <= v <= hi:
            raise argparse.ArgumentTypeError(f"{v} 不在 {lo}..{hi}")
        return v
    return parse


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    ap.add_argument("--servos", default=str(SERVOS), help="舵机标定（biped_servo_setup.py 写的）")
    ap.add_argument("--imu", default=str(IMU), help="IMU 安装方向（imu 子命令写的）")
    ap.add_argument("--allow-unchecked", action="store_true",
                    help="允许零位还没对过 CAD 的关节（只建议 monitor 时用）")
    ap.add_argument("--sim", action="store_true", help="不接硬件：对面换成仿真的机器人和固件")
    ap.add_argument("--sim-delay", type=float, default=0.031, help="仿真里采样到舵机动作的延迟，s")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("monitor", help="打印关节角、姿态、温度，不上力矩")
    p.add_argument("--seconds", type=float, default=0.0, help="0 = 一直跑，Ctrl-C 退出")
    sub.add_parser("gains", help="读每个舵机的 P/I/D/死区/punch/acc/dec 和基线，不上力矩")
    sub.add_parser("imu", help="两个姿态标定 IMU 安装方向，写 configs/robot_v13_imu.yaml")
    for name, helptext in (("stand", "上力矩，过渡到起步姿态并保持"), ("walk", "行走"),
                           ("sysid", "悬空：逐个关节阶跃 + 扫频，记录舵机响应")):
        p = sub.add_parser(name, help=helptext)
        if name == "sysid":
            p.add_argument("--run", default=str(SYSID_RUN), help="取它的起步姿态，runs/biped_walk/<tag>")
            p.add_argument("--config", default=None,
                           help="训练配置（configs/*_walk.yaml）：模型、限位和起步姿态都取它的参考步态，"
                                "不用策略；还没训练过的站姿用它（代替 --run）")
        else:
            p.add_argument("--run", required=True, help="runs/biped_walk/<tag>")
        p.add_argument("--which", default="final", help="final 或检查点步数")
        p.add_argument("--ramp", type=float, default=1.5, help="过渡到起步姿态的时间，s")
        p.add_argument("--tilt-limit", type=float, default=80.0 if name == "sysid" else 45.0,
                       help="固件倾斜保护，deg，相对 ARM 时（sysid 悬空，默认放宽到 80）")
        p.add_argument("--rate-limit", type=float, default=25.0, help="固件目标限速，rad/s")
        p.add_argument("--hold-rate", type=float, default=1.0,
                       help="不受策略控制的舵机 ARM 后转向零位的速度，rad/s")
        p.add_argument("--clear-fault", action="store_true")
        p.add_argument("--yes", action="store_true", help="不等回车（仿真/脚本用）")
        g = p.add_argument_group("舵机增益（ARM 时写入受控和保持的舵机并回读；只改内存。"
                                 "不给的用舵机的基线，见 `gains`）")
        g.add_argument("--p", type=ranged(1, 65534), default=P_GAIN_DEFAULT,
                       help=f"位置环 P（默认 {P_GAIN_DEFAULT}，策略训练时的值；出厂 6000）")
        g.add_argument("--i", type=ranged(0, 65534), default=None, help="位置环 I")
        g.add_argument("--d", type=ranged(0, 65534), default=None, help="位置环 D（出厂 150）")
        g.add_argument("--deadband", type=ranged(0, 254), default=None,
                       help="死区，×0.1°，CW 和 CCW 一起设")
        g.add_argument("--acc", type=ranged(0, 254), default=None, help="模式 1 加速度，×50°/s²")
        g.add_argument("--dec", type=ranged(0, 254), default=None, help="模式 1 减速度，×50°/s²")
        if name == "sysid":
            p.add_argument("--joint", nargs="+", default=None,
                           help="关节名、策略里的序号或舵机 ID，可以多个；默认策略控制的全部关节")
            p.add_argument("--steps", type=float, nargs="+", default=[10.0, 20.0, 30.0],
                           help="阶跃幅度，deg（每个先 +a 再 -a）")
            p.add_argument("--step-hold", type=float, default=0.6, help="每级保持，s")
            p.add_argument("--chirp-amp", type=float, default=8.0, help="扫频幅度，deg")
            p.add_argument("--chirp-f0", type=float, default=0.3, help="扫频起始频率，Hz")
            p.add_argument("--chirp-f1", type=float, default=6.0, help="扫频终止频率，Hz")
            p.add_argument("--chirp-seconds", type=float, default=12.0, help="扫频时长，s")
            p.add_argument("--chirp-amp-end", type=float, default=None, help="扫频结束时的幅度，deg；给了就从 --chirp-amp 线性增大到它")
            p.add_argument("--pair", nargs="+", default=[], metavar="关节[:比例]",
                           help="跟 --joint 一起动的关节，偏移 = 比例 × 主关节的偏移（默认比例 1）")
            p.add_argument("--out", default=str(SYSID_DIR), help="输出目录")
            p.add_argument("--floor", action="store_true",
                           help="站在地上做（带载）：其余关节保持起步姿态，仿真里躯干不钉在空中")
        elif name == "stand":
            p.add_argument("--seconds", type=float, default=3.0, help="--yes 时保持多久")
            p.add_argument("--level-imu", action="store_true",
                           help="站在平桌面上，用这时的重力重定 IMU 的水平（挪过电路板之后要做）")
        else:
            p.add_argument("--vx", type=float, default=None,
                           help="前进速度指令，m/s；默认取策略训练范围上限的一半，超出范围拒绝运行")
            p.add_argument("--seconds", type=float, default=10.0, help="行走时长")
            p.add_argument("--cmd-ramp", type=float, default=2.0, help="速度指令从 0 爬到 --vx 的时间")
            p.add_argument("--stop-seconds", type=float, default=1.5, help="停步前原地踏步的时间")
            p.add_argument("--shadow", action="store_true", help="不 ARM、不发动作")
            p.add_argument("--log", default=None)
    args = ap.parse_args()
    if args.sim and args.port:
        ap.error("--sim 和 --port 只能选一个")

    run_cfg = None
    if getattr(args, "config", None):
        run_cfg = yaml.safe_load(Path(args.config).read_text())
        # The model next to the config (its checkout may not be this script's).
        beside = Path(args.config).resolve().parent.parent / run_cfg["model_dir"]
        if beside.exists():
            run_cfg["model_dir"] = str(beside)
        if not any(m in run_cfg["model_dir"] for m in EM3_MODELS):
            ap.error(f"{args.config} 是 {run_cfg['model_dir']} 的配置；现在的固件只驱动 robot v13/v14 的 EM-2030")
    elif getattr(args, "run", None):
        from ostrbot.walk_policy import load_run_config
        run_cfg = load_run_config(Path(args.run))
        if not any(m in run_cfg["model_dir"] for m in EM3_MODELS):
            ap.error(f"{args.run} 是 {run_cfg['model_dir']} 的策略；现在的固件只驱动 robot v13/v14 的 EM-2030"
                     "（biped10 用 3338d20 的固件和程序）")
    cfg = run_cfg or yaml.safe_load(WALK_CONFIG.read_text())
    handler = {"monitor": cmd_monitor, "imu": cmd_imu, "stand": cmd_stand, "walk": cmd_walk,
               "sysid": cmd_sysid, "gains": cmd_gains}[args.cmd]
    return handler(args, cfg)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (LinkError, CalibrationError) as exc:
        print(f"\n失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
