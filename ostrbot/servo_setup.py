"""Servo bring-up for the biped, host side over the URT-2's own USB port.

Three stages, driven by scripts/biped_servo_setup.py:

- prep (before assembly, one servo on the bus): write the joint's ID and centre
  the horn at count 512, so the joint is assembled in its CAD zero pose with the
  servo's travel split evenly on both sides of it;
- ids (assembled, all servos chained): turn each joint by hand and check that the
  servo that answers is the one the joint is meant to have;
- calib (assembled): the direction of each joint by hand, then the CAD zero by
  nudging each servo until the robot matches the MJCF's q = 0 pose.

The result maps a servo count to the MJCF joint angle:

    q = sign * (count - zero) / counts_per_rad

The SCS memory table has no position-offset register (the STS series does), so
zero and sign live here, in the calibration file, not in the servo. The EM-2030 has
one, but only for a +-16 deg trim by a special instruction; it is left alone, and
zero and sign live in the file for it too.

Two servo models: the SC0043 the biped was built with, and the EM-2030 (EM3) it is
moving to. Both speak the same packets; `ServoKind` holds what differs (memory table,
byte order, count scale), `ServoBus` / `Em3Bus` drive them.
"""

from __future__ import annotations

import math
import queue
import random
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Iterable, Optional

import yaml

from ostrbot import em3
from ostrbot.scs import (
    COUNT_MAX,
    INST_READ,
    INST_WRITE,
    REG_GOAL_POSITION,
    REG_GOAL_SPEED,
    REG_GOAL_TIME,
    REG_ID,
    REG_LOCK,
    REG_MAX_TORQUE,
    REG_MIN_ANGLE_LIMIT,
    REG_D_COEF,
    REG_P_COEF,
    REG_PRESENT_POSITION,
    REG_TORQUE_ENABLE,
    ScsBus,
    be16,
    build_packet,
    find_reply,
    from_be16,
)

COUNTS = COUNT_MAX + 1          # the count wraps at 1024
CENTER = 512                    # farthest from the 0/1023 wrap
FACTORY_LIMITS = (20, 1003)     # MIN/MAX_ANGLE_LIMIT as shipped (docs/results/2026-09-19)
# 1024 counts over 270 degrees, the datasheet value. Checked on the assembled biped
# (2026-10-06): a joint turned 90 deg by hand reads 90 deg in `jog`. By eye, so good to
# a few percent, enough to rule out the product page's 300 deg (that would read 81).
COUNTS_PER_RAD_NOMINAL = 1024 / math.radians(270)
SIDE_ID_BASE = {"left": 11, "right": 21}
OTHER_ID_BASE = 31


# --------------------------------------------------------------------------- servo models


@dataclass(frozen=True)
class ServoKind:
    """What differs between the servo models: memory table, byte order, count scale."""

    name: str                       # --servo, and `servo:` in the calibration file
    label: str
    baud: int                       # factory baud rate
    counts: int                     # counts wrap at this (one turn of the horn for the EM3)
    count_max: int                  # largest goal
    center: int                     # where prep centres a new servo
    factory_limits: tuple[int, int]
    counts_per_rad: float
    little_endian: bool
    id_max: int
    supply: str                     # for the hints when nothing answers
    reg_id: int
    reg_min_limit: int              # MIN then MAX angle limit, 2 bytes each
    reg_torque: int
    reg_goal: int                   # the target position the tool writes
    reg_position: int
    unlock: tuple[int, int]         # (address, value) before an EEPROM/flash write that must be kept
    lock: tuple[int, int]           # (address, value) after it
    gain_range: tuple[int, int]     # P/D values `gains` accepts
    # How close its position loop settles to a goal, unloaded; and, for the guard, how
    # far short of the goal (and not moving) is a stall, how far it may be pushed. deg.
    settle_deg: float
    stall_deg: float
    pushed_deg: float

    def u16(self, value: int) -> bytes:
        return em3.le16(value) if self.little_endian else be16(value)

    def from_u16(self, data: bytes) -> int:
        return em3.from_le16(data) if self.little_endian else from_be16(data)

    def c(self, deg: float) -> int:
        """An angle (or angular speed, deg/s) in counts, at least 1."""
        return max(1, round(math.radians(deg) * self.counts_per_rad))


SC0043 = ServoKind(
    name="sc0043", label="SC0043", baud=500000, counts=COUNTS, count_max=COUNT_MAX,
    center=CENTER, factory_limits=FACTORY_LIMITS, counts_per_rad=COUNTS_PER_RAD_NOMINAL,
    little_endian=False, id_max=253, supply="6V",
    reg_id=REG_ID, reg_min_limit=REG_MIN_ANGLE_LIMIT, reg_torque=REG_TORQUE_ENABLE,
    reg_goal=REG_GOAL_POSITION, reg_position=REG_PRESENT_POSITION,
    unlock=(REG_LOCK, 0), lock=(REG_LOCK, 1), gain_range=(1, 100),
    settle_deg=1.0, stall_deg=4.0, pushed_deg=2.6)

# 3000 counts over 300 deg (datasheet: 0.1 deg per count), not yet checked on the robot.
# The potentiometer spans 330 deg, so the count is taken to wrap at one turn, 3600.
# Its factory loop (P/I/D 6000/0/150, no punch) stops short of a goal: on a bare servo
# (2026-10-30), 2-10 deg steps ended 15-23 counts away at 7.4 V (29-33 at 4.6 V), the
# same at 150, 200 and 400 mA and at either speed; a 2 deg step did not move it at all.
# It stops where ~0.18 % PWM per count of error no longer beats friction (3-4 % at 7.4 V).
# P 12000 left 3-8 counts, P 24000 0-3 with no hunting. Hence the wider margins, sized
# for factory P with a leg's weight on top.
EM3 = ServoKind(
    name="em3", label="EM-2030 (EM3)", baud=1000000, counts=3600, count_max=em3.COUNT_MAX,
    center=em3.CENTER, factory_limits=(0, em3.COUNT_MAX), counts_per_rad=3000 / math.radians(300),
    little_endian=True, id_max=252, supply="7.4V (2S, 6-8.4V)",
    reg_id=em3.REG_ID, reg_min_limit=em3.REG_MIN_ANGLE_LIMIT, reg_torque=em3.REG_TORQUE_SWITCH,
    reg_goal=em3.REG_VEL_TARGET_POSITION, reg_position=em3.REG_PRESENT_POSITION,
    unlock=(em3.REG_FLASH_SWITCH, 1), lock=(em3.REG_FLASH_SWITCH, 0), gain_range=(1, 30000),
    settle_deg=4.0, stall_deg=8.0, pushed_deg=5.0)

SERVO_KINDS = {k.name: k for k in (EM3, SC0043)}


def kind_of(bus) -> ServoKind:
    return getattr(bus, "kind", SC0043)


# --------------------------------------------------------------------------- calibration


def plan_ids(joints: Iterable[str]) -> dict[str, int]:
    """left_* -> 11, 12, ..; right_* -> 21, 22, ..; anything else -> 31, ..; in model order.

    The tens digit says which leg, the units digit which joint, and ID 1 (every new
    servo's factory ID) is never used, so a fresh spare on the bus cannot collide.
    """
    nxt = dict(SIDE_ID_BASE, other=OTHER_ID_BASE)
    out = {}
    for name in joints:
        side = name.split("_", 1)[0] if name.startswith(("left_", "right_")) else "other"
        out[name] = nxt[side]
        nxt[side] += 1
        if nxt[side] % 10 == 0:
            raise ValueError(f"more than 9 joints on the {side} side; extend plan_ids")
    return out


@dataclass
class JointCal:
    id: int
    zero: int = CENTER
    sign: Optional[int] = None          # +1 / -1 once checked by hand; None = not yet
    prepared: bool = False              # A: ID written and centred before assembly
    id_checked: bool = False            # B: turning this joint moved this ID
    zero_checked: bool = False          # C: zero nudged against the CAD pose
    lo: Optional[float] = None          # rad, mechanical stops measured by hand
    hi: Optional[float] = None
    axis: Optional[list[float]] = None  # joint axis (body frame) when the sign was set


_CPR_NOTE = {
    "sc0043": ("# counts_per_rad: 1024 counts / 270deg; checked on the robot 2026-10-06\n"
               "# (a 90deg turn of a joint reads 90deg).\n"),
    "em3": ("# counts_per_rad: 3000 counts / 300deg (EM-2030 datasheet, 0.1deg per count);\n"
            "# not yet checked on the robot.\n"),
}


@dataclass
class Calibration:
    model: str
    joints: dict[str, JointCal]
    servo: str = SC0043.name    # files from before the EM3 have no `servo:`: they are all SC0043
    counts_per_rad: float = COUNTS_PER_RAD_NOMINAL
    baud: int = 500000
    port: Optional[str] = None
    path: Optional[Path] = field(default=None, repr=False)

    @classmethod
    def new(cls, model: str, joints: Iterable[str], servo: str = SC0043.name) -> "Calibration":
        kind = SERVO_KINDS[servo]
        return cls(model=model, servo=servo, counts_per_rad=kind.counts_per_rad, baud=kind.baud,
                   joints={n: JointCal(id=i, zero=kind.center) for n, i in plan_ids(joints).items()})

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        raw = yaml.safe_load(Path(path).read_text())
        joints = {n: JointCal(**v) for n, v in raw.pop("joints").items()}
        if raw.get("servo", SC0043.name) not in SERVO_KINDS:
            raise ValueError(f"{path}: servo {raw['servo']!r} is none of {sorted(SERVO_KINDS)}")
        return cls(joints=joints, path=Path(path), **raw)

    @property
    def kind(self) -> ServoKind:
        return SERVO_KINDS[self.servo]

    def save(self, path: Optional[Path] = None) -> Path:
        path = Path(path or self.path)
        self.path = path
        body = {
            "model": self.model,
            "servo": self.servo,
            "counts_per_rad": float(self.counts_per_rad),
            "baud": self.baud,
            "port": self.port,
            "joints": {n: _clean(asdict(j)) for n, j in self.joints.items()},
        }
        header = (
            "# Servo calibration of the biped, written by scripts/biped_servo_setup.py.\n"
            "# q (MJCF joint angle, rad) = sign * (count - zero) / counts_per_rad\n"
            + _CPR_NOTE[self.servo]
        )
        path.write_text(header + yaml.safe_dump(body, sort_keys=False, allow_unicode=True))
        return path

    def add_missing(self, joints: Iterable[str]) -> list[str]:
        """Joints of the model that the file lacks, with IDs that do not collide."""
        used = {j.id for j in self.joints.values()}
        added = []
        for name, sid in plan_ids(joints).items():
            if name in self.joints:
                continue
            while sid in used:
                sid += 1
            self.joints[name] = JointCal(id=sid, zero=self.kind.center)
            used.add(sid)
            added.append(name)
        return added

    def name_of(self, sid: int) -> Optional[str]:
        return next((n for n, j in self.joints.items() if j.id == sid), None)

    def q(self, name: str, count: int) -> float:
        """Joint angle; an unchecked sign is taken as +1 so the 3D can still follow."""
        j = self.joints[name]
        return (j.sign or 1) * wrap_delta(j.zero, count, self.kind.counts) / self.counts_per_rad

    def count(self, name: str, q: float) -> int:
        j = self.joints[name]
        c = j.zero + (j.sign or 1) * q * self.counts_per_rad
        return int(min(max(round(c), 0), self.kind.count_max))


def _clean(d: dict) -> dict:
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()}


# --------------------------------------------------------------------------- pure helpers


def wrap_delta(a: int, b: int, counts: int = COUNTS) -> int:
    """b - a in counts, taking the short way across the wrap (SC0043: 1023/0)."""
    d = (b - a) % counts
    return d - counts if d > counts // 2 else d


def detect_moved(base: dict[int, Optional[int]], now: dict[int, Optional[int]],
                 threshold: int, counts: int = COUNTS) -> list[tuple[int, int]]:
    """(id, delta) of the servos that moved at least `threshold` counts, largest first."""
    moved = []
    for sid, b in base.items():
        n = now.get(sid)
        if b is None or n is None:
            continue
        d = wrap_delta(b, n, counts)
        if abs(d) >= threshold:
            moved.append((sid, d))
    return sorted(moved, key=lambda x: -abs(x[1]))


def renumber_plan(change: dict[int, int], in_use: Iterable[int]) -> list[tuple[int, int]]:
    """ID writes that turn every key of `change` into its value, swaps included.

    A servo is renamed straight away when its new ID is free; a cycle (13 -> 14,
    14 -> 13) is broken through a temporary ID from 200 up, so two servos never
    share an ID on the bus. Each write is an EEPROM write, so there are as few as can be.
    """
    pending = {a: b for a, b in change.items() if a != b}
    if len(set(pending.values())) != len(pending):
        raise ValueError(f"two servos would get the same ID: {pending}")
    current = set(in_use)
    clash = (current - set(pending)) & set(pending.values())
    if clash:
        raise ValueError(f"IDs {sorted(clash)} are taken by servos that are not being renumbered")
    plan = []
    while pending:
        free = [(a, b) for a, b in pending.items() if b not in current]
        if free:
            a, b = free[0]
        else:  # only cycles left: park one servo on a temporary ID
            a, b = next(iter(pending.items()))
            t = next(t for t in range(200, 253) if t not in current and t not in pending.values())
            pending[t] = b
            b = t
        plan.append((a, b))
        current.remove(a)
        current.add(b)
        del pending[a]
    return plan


def travel_report(cal: Calibration, name: str, lo: float, hi: float,
                  limits: Optional[tuple[int, int]] = None, zero: Optional[int] = None) -> tuple[bool, str]:
    """Does the joint range fit in the servo's travel around its zero (or `zero`), either sign?"""
    limits = limits or cal.kind.factory_limits
    zero = cal.joints[name].zero if zero is None else zero
    need = max(abs(lo), abs(hi)) * cal.counts_per_rad
    a, b = zero - need, zero + need
    ok = a >= limits[0] and b <= limits[1]
    room = min(zero - limits[0], limits[1] - zero) / cal.counts_per_rad
    text = (f"range {math.degrees(lo):+.0f}..{math.degrees(hi):+.0f}deg needs counts "
            f"{a:.0f}..{b:.0f}; servo travel {limits[0]}..{limits[1]} gives "
            f"+-{math.degrees(room):.0f}deg around {zero}")
    return ok, text


def both_legs_range(cal: Calibration, leg: Iterable[str]) -> Optional[dict[str, tuple[float, float]]]:
    """Measured stops as configs/biped10.yaml wants them: per left joint, the right leg mirrored.

    The build mirrors with q_R = -q_L, so the right leg's [lo, hi] is [-hi, -lo] in the
    left's terms; the range both legs can reach is the overlap. None until every stop
    of both legs is measured.
    """
    out = {}
    for j in leg:
        L, R = cal.joints.get(f"left_{j}"), cal.joints.get(f"right_{j}")
        if L is None or R is None or None in (L.lo, L.hi, R.lo, R.hi):
            return None
        out[j] = (max(L.lo, -R.hi), min(L.hi, -R.lo))
    return out


def with_joint_range(text: str, rng: dict[str, tuple[float, float]]) -> str:
    """configs/biped10.yaml with its joint_range entries replaced, comments kept."""
    block = re.search(r"(?m)^(\s*)joint_range:\n((?:\1\s+.*\n)+)", text)
    if block is None:
        raise ValueError("no joint_range block")
    body = block.group(2)
    for j, (lo, hi) in rng.items():
        body, n = re.subn(rf"(?m)^(\s+{j}:\s*)\[[^\]]*\]", rf"\g<1>[{lo:.3f}, {hi:.3f}]", body, count=1)
        if n != 1:
            raise ValueError(f"{j} not in joint_range")
    text = text[:block.start(2)] + body + text[block.end(2):]
    return re.sub(r"(?m)^(\s*)# PLACEHOLDER: hip_yaw/hip_roll as MicroDuck's.*$",
                  rf"\1# Mechanical stops measured on the robot ({date.today()}, biped_servo_setup.py limits).",
                  text)


# --------------------------------------------------------------------------- the bus


class ServoBus:
    """Several servos on one URT-2 port.

    Every transaction holds one lock, so the poller thread and the main flow can
    share the port. Reads return None on a failed transaction, as ScsBus does.

    Packets get lost: on the first real run (2026-10-04) about 4% of requests got no
    answer at all, while answers that came took under 1ms. So reads and pings retry,
    and every write that matters is read back until it holds (`write_verified`).
    An unverified write is only used where a lost one is harmless (sweep goals).

    This class drives SC0043s; Em3Bus the EM-2030s. What the two share (addresses,
    byte order) goes through `kind`, the rest is overridden there.
    """

    kind = SC0043

    def __init__(self, port: str, baud: Optional[int] = None, ser=None, tries: int = 3):
        self.port_name = port
        self.baud = baud = baud or self.kind.baud
        if ser is None:
            import serial  # only the real bus needs it

            ser = serial.Serial(port, baud, timeout=0)
            time.sleep(0.05)
        self.ser = ser
        self.tries = tries
        self._lock = threading.RLock()
        self._bus: dict[int, ScsBus] = {}
        self._limits: dict[int, tuple[int, int]] = {}

    def _b(self, sid: int) -> ScsBus:
        if sid not in self._bus:
            self._bus[sid] = ScsBus(self.ser, sid, timeout=0.01)
        return self._bus[sid]

    def close(self) -> None:
        self.ser.close()

    def reopen(self) -> bool:
        """Open the port again after the URT-2 dropped off USB and came back."""
        import serial

        with self._lock:
            try:
                self.ser.close()
            except Exception:
                pass
            try:
                self.ser = serial.Serial(self.port_name, self.baud, timeout=0)
            except Exception:
                return False
            time.sleep(0.05)
            self._bus.clear()
            return True

    def probe(self, sid: int, addr: Optional[int] = None, count: int = 2,
              timeout: float = 0.01) -> tuple[str, Optional[bytes]]:
        """One read, no retry, classified for the bus test: 'ok', 'none' (nothing came
        back) or 'bad' (bytes came back but no valid answer from `sid`: a garbled frame,
        a bad checksum, or another servo answering). Raises if the port itself is gone."""
        addr = self.kind.reg_position if addr is None else addr
        packet = build_packet(sid, INST_READ, bytes([addr, count]))
        with self._lock:
            self.ser.reset_input_buffer()
            self.ser.write(packet)
            self.ser.flush()
            deadline = time.perf_counter() + timeout
            buf = b""
            while time.perf_counter() < deadline:
                buf += self.ser.read(256)
                found = find_reply(buf, packet, sid)
                if found is not None:
                    return ("ok", found[1]) if len(found[1]) == count else ("bad", None)
                time.sleep(0.0003)
        return ("bad" if buf.replace(packet, b"") else "none"), None

    def _retry(self, fn, tries: Optional[int] = None):
        for _ in range(tries or self.tries):
            with self._lock:
                r = fn()
            if r is not None and r is not False:
                return r
        return r

    # reads
    def ping(self, sid: int, timeout: float = 0.006, tries: Optional[int] = None) -> bool:
        return bool(self._retry(lambda: self._b(sid).ping(timeout), tries))

    def read(self, sid: int, addr: int, count: int) -> Optional[bytes]:
        return self._retry(lambda: self._b(sid).read(addr, count))

    def read_u8(self, sid: int, addr: int) -> Optional[int]:
        data = self.read(sid, addr, 1)
        return None if data is None else data[0]

    def read_u16(self, sid: int, addr: int) -> Optional[int]:
        data = self.read(sid, addr, 2)
        return None if data is None else self.kind.from_u16(data)

    def position(self, sid: int) -> Optional[int]:
        return self.read_u16(sid, self.kind.reg_position)

    def angle_limits(self, sid: int) -> Optional[tuple[int, int]]:
        data = self.read(sid, self.kind.reg_min_limit, 4)
        return None if data is None else (self.kind.from_u16(data[:2]), self.kind.from_u16(data[2:]))

    def state(self, sid: int) -> Optional[tuple[int, int, int]]:
        """(torque flag, goal, position) in one read (18 bytes from address 40), for the guard."""
        o = REG_TORQUE_ENABLE
        data = self.read(sid, o, REG_PRESENT_POSITION + 2 - o)
        if data is None:
            return None
        goal = from_be16(data[REG_GOAL_POSITION - o:REG_GOAL_POSITION - o + 2])
        return data[0], goal, from_be16(data[REG_PRESENT_POSITION - o:])

    def alarm(self, sid: int) -> Optional[str]:
        """What the servo's last answer said was wrong; the SC0043's is not used."""
        return None

    def model(self, sid: int) -> Optional[int]:
        return None

    def prepare(self, sid: int) -> bool:
        """Whatever `arm_in_place` needs set first, with the torque off."""
        return True

    # writes
    def write(self, sid: int, addr: int, payload: bytes) -> bool:
        """Retried until acknowledged; a lost ack may still have been applied."""
        return bool(self._retry(lambda: self._b(sid).write(addr, payload)))

    def write_verified(self, sid: int, addr: int, payload: bytes, tries: int = 10) -> bool:
        """Write, read back, repeat until the register holds `payload`."""
        for _ in range(tries):
            with self._lock:
                self._b(sid).write(addr, payload)
                back = self._b(sid).read(addr, len(payload))
            if back == payload:
                return True
            time.sleep(0.005)
        return False

    def write_u8(self, sid: int, addr: int, value: int) -> bool:
        return self.write(sid, addr, bytes([value & 0xFF]))

    def write_u16(self, sid: int, addr: int, value: int) -> bool:
        return self.write(sid, addr, self.kind.u16(value))

    def torque(self, sid: int, on: bool) -> bool:
        return self.write_verified(sid, self.kind.reg_torque, bytes([1 if on else 0]))

    def set_speed(self, sid: int, counts_per_s: int) -> bool:
        return (self.write_verified(sid, REG_GOAL_TIME, be16(0))
                and self.write_verified(sid, REG_GOAL_SPEED, be16(int(counts_per_s))))

    def limits(self, sid: int) -> tuple[int, int]:
        """The servo's angle limits, read once; it clamps every goal to them."""
        if sid not in self._limits:
            self._limits[sid] = self.angle_limits(sid) or self.kind.factory_limits
        return self._limits[sid]

    def goal(self, sid: int, count: int, verify: bool = True) -> bool:
        """Also switches the torque on: the servo does that on any goal write."""
        lo, hi = self.limits(sid)
        payload = self.kind.u16(int(min(max(count, lo), hi)))
        if verify:
            return self.write_verified(sid, self.kind.reg_goal, payload)
        return self.write(sid, self.kind.reg_goal, payload)

    def max_torque(self, sid: int) -> Optional[int]:
        return self.read_u16(sid, REG_MAX_TORQUE)

    def set_max_torque(self, sid: int, value: int) -> bool:
        """With LOCK = 1 (its default) this is not kept over a power cycle."""
        if self.read_u8(sid, REG_LOCK) != 1 and not self.write_verified(sid, REG_LOCK, b"\x01"):
            return False
        return self.write_verified(sid, REG_MAX_TORQUE, be16(int(value)))

    def pid(self, sid: int) -> Optional[tuple[int, int, int]]:
        """Position-loop (P, D, I)."""
        data = self.read(sid, REG_P_COEF, 3)
        return None if data is None else (data[0], data[1], data[2])

    def gains(self, sid: int) -> Optional[tuple[int, int]]:
        """Position-loop (P, D)."""
        g = self.pid(sid)
        return None if g is None else g[:2]

    def set_gains(self, sid: int, p: Optional[int], d: Optional[int], persist: bool = False) -> bool:
        """Position-loop P and/or D. Like MAX_TORQUE, with LOCK = 1 the servo keeps them
        only until it is powered off; `persist` writes the EEPROM instead."""
        ok = True
        for addr, v in ((REG_P_COEF, p), (REG_D_COEF, d)):
            if v is None:
                continue
            if persist:
                ok = self.write_eeprom(sid, addr, bytes([int(v)])) and ok
            else:
                if self.read_u8(sid, REG_LOCK) != 1 and not self.write_verified(sid, REG_LOCK, b"\x01"):
                    return False
                ok = self.write_verified(sid, addr, bytes([int(v)])) and ok
        return ok

    # EEPROM: LOCK 0, write, LOCK 1, as the Feetech SCSCL library does (the EM3: flash
    # switch 1, write, 0). While unlocked the SC0043 misses requests every few tens of
    # ms, hence every step is read back.
    def _unlock(self, sid: int) -> bool:
        addr, value = self.kind.unlock
        return self.write_verified(sid, addr, bytes([value]))

    def _relock(self, sid: int) -> bool:
        addr, value = self.kind.lock
        return self.write_verified(sid, addr, bytes([value]))

    def write_eeprom(self, sid: int, addr: int, payload: bytes) -> bool:
        if not self._unlock(sid):
            return False
        ok = self.write_verified(sid, addr, payload)
        time.sleep(0.02)
        return self._relock(sid) and ok

    def set_angle_limits(self, sid: int, lo: int, hi: int) -> bool:
        self._limits.pop(sid, None)
        a = self.kind.reg_min_limit
        return (self.write_eeprom(sid, a, self.kind.u16(lo))
                and self.write_eeprom(sid, a + 2, self.kind.u16(hi)))

    def set_id(self, old: int, new: int, tries: int = 10) -> bool:
        """Unlock, write the ID until the servo answers to `new`, lock it there.

        The SC0043 answers the ID write from the old ID, the EM3 from neither (both
        seen on the real servos), and after it the SC0043 is busy for up to ~100ms, so
        success is judged by pinging `new`.
        """
        if self.ping(new, tries=5):
            raise ValueError(f"ID {new} is already on the bus")
        self._forget(old)
        self._forget(new)
        if not self._unlock(old):
            return False
        for _ in range(tries):
            with self._lock:
                self._b(old).transact(INST_WRITE, bytes([self.kind.reg_id, new]), timeout=0.01)
            t_end = time.monotonic() + 0.3
            while time.monotonic() < t_end and not self.ping(new, tries=1):
                time.sleep(0.01)
            if self.ping(new, tries=5):
                break
        else:
            self._relock(old)  # leave it as it was
            return False
        locked = self._relock(new)
        id_ok = any(self.read_u8(new, self.kind.reg_id) == new for _ in range(3))  # one lost read is not a failure
        return locked and id_ok and not self.ping(old, tries=5)

    def _forget(self, sid: int) -> None:
        """Drop what was read once from `sid`: it is about to change, or be another servo."""
        self._limits.pop(sid, None)


class Em3Bus(ServoBus):
    """The bus for EM-2030s (memory table: ostrbot/em3.py).

    Checked on one bare servo through the URT-2 (2026-10-30): the table reads back
    little-endian (limits 0/3000, model 20303, factory mode 1 with target velocity
    9000), a goal write switches the torque on, an ID write gets no answer and the new
    ID pings at once. The goal is the target position of mode 1 (velocity-based), whose
    target velocity is in 0.1 deg/s, i.e. counts/s: `set_speed` maps straight onto it.
    The torque limit is the target current, which in the position modes caps the output
    current: it is given, as for the SC0043, in per mille, here of MAX_CURRENT.
    """

    kind = EM3

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._current: dict[int, int] = {}

    def _forget(self, sid: int) -> None:
        super()._forget(sid)
        self._current.pop(sid, None)

    def reopen(self) -> bool:
        self._current.clear()
        return super().reopen()

    def state(self, sid: int) -> Optional[tuple[int, int, int]]:
        """(torque flag, goal, position) in one read, 0x30..0x4B (28 bytes read fine)."""
        o = em3.REG_TORQUE_SWITCH
        data = self.read(sid, o, em3.REG_PRESENT_POSITION + 2 - o)
        if data is None:
            return None
        goal = em3.from_le16(data[em3.REG_VEL_TARGET_POSITION - o:])
        return data[0], goal, em3.from_le16(data[em3.REG_PRESENT_POSITION - o:])

    def alarm(self, sid: int) -> Optional[str]:
        """While an alarm bit is set its answers carry no data, only this error byte."""
        with self._lock:
            err = self._b(sid).last_error
        return em3.alarm_text(err) if err else None

    def model(self, sid: int) -> Optional[int]:
        return self.read_u16(sid, em3.REG_MODEL_NUMBER)

    def prepare(self, sid: int) -> bool:
        """Mode 1 (velocity-based position), the one the goal and speed registers are
        for. It is the factory mode; the mode may change only with the torque off."""
        if self.read_u8(sid, em3.REG_CONTROL_MODE) == em3.MODE_VELOCITY_POSITION:
            return True
        return (self.write_verified(sid, em3.REG_TORQUE_SWITCH, b"\x00")
                and self.write_verified(sid, em3.REG_CONTROL_MODE, bytes([em3.MODE_VELOCITY_POSITION])))

    def set_speed(self, sid: int, counts_per_s: int) -> bool:
        """0 = full speed, as on the SC0043: the factory target velocity."""
        v = int(counts_per_s) or em3.FULL_SPEED
        return self.write_verified(sid, em3.REG_VEL_TARGET_VELOCITY, em3.le16(v))

    def _current_limit(self, sid: int) -> Optional[int]:
        if sid not in self._current:
            mc = self.read_u16(sid, em3.REG_MAX_CURRENT)
            if not mc:
                return None
            self._current[sid] = mc
        return self._current[sid]

    def max_torque(self, sid: int) -> Optional[int]:
        limit, cap = self._current_limit(sid), self.read_u16(sid, em3.REG_TARGET_CURRENT)
        if limit is None or cap is None:
            return None
        return min(1000, round(1000 * cap / limit))

    def set_max_torque(self, sid: int, value: int) -> bool:
        """RAM only, so a power cycle brings back the factory cap (= MAX_CURRENT)."""
        limit = self._current_limit(sid)
        if limit is None:
            return False
        cap = max(1, round(limit * min(max(int(value), 0), 1000) / 1000))
        return self.write_verified(sid, em3.REG_TARGET_CURRENT, em3.le16(cap))

    def pid(self, sid: int) -> Optional[tuple[int, int, int]]:
        """(P, D, I), the SC0043's order; factory 6000 / 150 / 0."""
        data = self.read(sid, em3.REG_P_GAIN, 6)
        if data is None:
            return None
        p, i, d = (em3.from_le16(data[k:k + 2]) for k in (0, 2, 4))
        return p, d, i

    def set_gains(self, sid: int, p: Optional[int], d: Optional[int], persist: bool = False) -> bool:
        """With the flash switch 0 (its factory state) they last until power-off;
        `persist` writes them with it on."""
        ok = True
        for addr, v in ((em3.REG_P_GAIN, p), (em3.REG_D_GAIN, d)):
            if v is None:
                continue
            write = self.write_eeprom if persist else self.write_verified
            ok = write(sid, addr, em3.le16(int(v))) and ok
        return ok


def open_bus(kind: ServoKind, port: str, baud: Optional[int] = None, ser=None) -> ServoBus:
    return (Em3Bus if kind is EM3 else ServoBus)(port, baud, ser=ser)


class FakeBus:
    """Stand-in for ServoBus: servos as numbers, for tests and `--fake` rehearsals.

    `mount` says, per joint ID, which servo really sits there and how it is turned
    (+1/-1), so tests can build a miswired or mirrored robot. `hand_hint` is called
    by the flows when they wait for a hand move: the fake answers by turning the
    servo at that joint, the way a person would.
    """

    def __init__(self, ids: Iterable[int], mount: Optional[dict[int, tuple[int, int]]] = None,
                 start: Optional[int] = None, hand_delay: float = 0.3, kind: ServoKind = SC0043):
        self.port_name = "fake"
        self.kind = kind
        start = kind.center if start is None else start
        self.servos = {sid: self._new_servo(start) for sid in ids}
        self.mount = mount or {}
        self.hand_delay = hand_delay
        self.writes: list[tuple[int, str, object]] = []
        self._timers: list[threading.Timer] = []
        self.obstacles: dict[int, tuple[int, int]] = {}  # id -> counts it can reach (a stop)
        self.loss = 0.0                                   # share of probes left unanswered

    def _new_servo(self, pos: int) -> dict:
        p, d, i = (6000, 150, 0) if self.kind is EM3 else (15, 15, 0)
        return {"pos": pos, "goal": pos, "torque": 0, "lock": 1, "max_torque": 1000,
                "limits": self.kind.factory_limits, "speed": 0, "p": p, "d": d, "i": i}

    def close(self) -> None:
        for t in self._timers:
            t.cancel()

    def _s(self, sid):
        return self.servos.get(sid)

    def ping(self, sid, timeout=0.0, tries=None):
        return sid in self.servos

    def position(self, sid):
        s = self._s(sid)
        return None if s is None else s["pos"]

    def angle_limits(self, sid):
        s = self._s(sid)
        return None if s is None else s["limits"]

    def state(self, sid):
        s = self._s(sid)
        return None if s is None else (s["torque"], s["goal"], s["pos"])

    def alarm(self, sid):
        return None

    def model(self, sid):
        return em3.MODEL_EM2030 if self.kind is EM3 and sid in self.servos else None

    def prepare(self, sid):
        return sid in self.servos

    def pid(self, sid):
        s = self._s(sid)
        return None if s is None else (s["p"], s["d"], s["i"])

    def _memory(self, s) -> bytearray:
        """The servo's memory table, as far as the tool reads it."""
        k, m = self.kind, bytearray(0x50)
        m[k.reg_min_limit:k.reg_min_limit + 4] = k.u16(s["limits"][0]) + k.u16(s["limits"][1])
        m[k.reg_torque] = s["torque"]
        m[k.reg_goal:k.reg_goal + 2] = k.u16(s["goal"])
        m[k.reg_position:k.reg_position + 2] = k.u16(s["pos"])
        if k is EM3:
            m[em3.REG_MODEL_NUMBER:2] = k.u16(em3.MODEL_EM2030)
            m[em3.REG_MAX_CURRENT:em3.REG_MAX_CURRENT + 2] = k.u16(400)
            m[em3.REG_TARGET_CURRENT:em3.REG_TARGET_CURRENT + 2] = k.u16(round(0.4 * s["max_torque"]))
            for addr, key in ((em3.REG_P_GAIN, "p"), (em3.REG_I_GAIN, "i"), (em3.REG_D_GAIN, "d")):
                m[addr:addr + 2] = k.u16(s[key])
            m[em3.REG_CONTROL_MODE] = em3.MODE_VELOCITY_POSITION
            m[em3.REG_FLASH_SWITCH] = 1 - s["lock"]
            m[em3.REG_PRESENT_VOLTAGE], m[em3.REG_PRESENT_TEMPERATURE] = 74, 30
        else:
            m[REG_MAX_TORQUE:REG_MAX_TORQUE + 2] = be16(s["max_torque"])
            m[REG_P_COEF], m[REG_D_COEF], m[REG_P_COEF + 2] = s["p"], s["d"], s["i"]
            m[REG_LOCK] = s["lock"]
        return m

    def read(self, sid, addr, count):
        s = self._s(sid)
        return None if s is None else bytes(self._memory(s)[addr:addr + count])

    def probe(self, sid, addr=None, count=2, timeout=0.0):
        if sid not in self.servos or random.random() < self.loss:
            return "none", None
        return "ok", self.read(sid, self.kind.reg_position if addr is None else addr, count)

    def read_u8(self, sid, addr):
        data = self.read(sid, addr, 1)
        return None if data is None else data[0]

    def read_u16(self, sid, addr):
        data = self.read(sid, addr, 2)
        return None if data is None else self.kind.from_u16(data)

    def torque(self, sid, on):
        s = self._s(sid)
        if s is None:
            return False
        s["torque"] = int(on)
        return True

    def set_speed(self, sid, counts_per_s):
        s = self._s(sid)
        if s is not None:
            s["speed"] = counts_per_s
        return s is not None

    def goal(self, sid, count, verify=True):
        s = self._s(sid)
        if s is None:
            return False
        lo, hi = s["limits"]
        s["goal"] = min(max(int(count), lo), hi)
        s["torque"] = 1  # as the real servo: a goal write switches the torque on
        reach = self.obstacles.get(sid, (0, self.kind.count_max))
        s["pos"] = min(max(s["goal"], reach[0]), reach[1])
        return True

    def max_torque(self, sid):
        s = self._s(sid)
        return None if s is None else s["max_torque"]

    def set_max_torque(self, sid, value):
        s = self._s(sid)
        if s is not None:
            s["max_torque"] = int(value)
        return s is not None

    def gains(self, sid):
        s = self._s(sid)
        return None if s is None else (s.get("p", 15), s.get("d", 15))

    def set_gains(self, sid, p, d, persist=False):
        s = self._s(sid)
        if s is None:
            return False
        for key, v in (("p", p), ("d", d)):
            if v is not None:
                s[key] = int(v)
                self.writes.append((sid, key + ("_eeprom" if persist else ""), int(v)))
        return True

    def set_angle_limits(self, sid, lo, hi):
        s = self._s(sid)
        if s is None:
            return False
        s["limits"] = (lo, hi)
        self.writes.append((sid, "limits", (lo, hi)))
        return True

    def set_id(self, old, new):
        if new in self.servos:
            raise ValueError(f"ID {new} is already on the bus")
        if old not in self.servos:
            return False
        self.servos[new] = self.servos.pop(old)
        self.writes.append((old, "id", new))
        self.mount = {j: ((new, sg) if s == old else (s, sg)) for j, (s, sg) in self.mount.items()}
        return True

    def swap_in(self, sid: int = 1, pos: Optional[int] = None):
        """Unplug everything, plug in one new servo (factory ID, horn anywhere)."""
        pos = self.kind.center + self.kind.c(58) if pos is None else pos
        self.servos = {sid: self._new_servo(pos)}

    def reopen(self):
        return True

    def reboot(self, sid):
        """What a power glitch does: the servo comes back limp, goal = where it is."""
        s = self._s(sid)
        s["torque"], s["goal"] = 0, s["pos"]

    def force(self, sid, delta):
        """A hand turning the joint even against the torque."""
        s = self._s(sid)
        s["pos"] = (s["pos"] + delta) % self.kind.counts

    # the fake's hand
    def turn(self, sid, delta):
        s = self._s(sid)
        if s is not None and not s["torque"]:
            s["pos"] = (s["pos"] + delta) % self.kind.counts

    def hand_hint(self, joint_id: int, direction: int = 1, counts: Optional[int] = None,
                  delay: Optional[float] = None):
        """Turn the servo at `joint_id` by `counts` (default ~16 deg) after `delay`."""
        counts = self.kind.c(16) if counts is None else counts
        servo, sign = self.mount.get(joint_id, (joint_id, 1))
        t = threading.Timer(self.hand_delay if delay is None else delay, self.turn,
                            (servo, direction * sign * counts))
        t.daemon = True
        t.start()
        self._timers.append(t)


class Poller:
    """Reads the present position of a set of servos in a loop, in its own thread."""

    def __init__(self, bus, ids: Iterable[int], period: float = 0.0):
        self.bus = bus
        self.ids = list(ids)
        self.period = period
        self._pos: dict[int, Optional[int]] = {sid: bus.position(sid) for sid in self.ids}
        now = time.monotonic()
        self._t = {sid: (now if p is not None else 0.0) for sid, p in self._pos.items()}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.failures = 0
        self.error: Optional[Exception] = None  # set when the port itself fails
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            for sid in self.ids:
                try:
                    p = self.bus.position(sid)
                except Exception as exc:  # e.g. the URT-2 dropped off USB: stop, say why
                    self.error = exc
                    return
                if p is None:
                    self.failures += 1
                    continue
                with self._lock:
                    self._pos[sid] = p
                    self._t[sid] = time.monotonic()
            time.sleep(self.period or 0.002)

    def snapshot(self) -> dict[int, Optional[int]]:
        with self._lock:
            return dict(self._pos)

    def age(self, sid: int) -> float:
        """Seconds since `sid` last answered: a snapshot keeps the last value it read,
        so a servo that stopped answering would otherwise look like one standing still."""
        with self._lock:
            return time.monotonic() - self._t.get(sid, 0.0)

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)


def wait_still(poller: Poller, quiet: float = 0.4, tol: Optional[int] = None, timeout: float = 5.0) -> bool:
    """Wait until no servo has moved more than `tol` counts (default ~0.8 deg) for `quiet` seconds."""
    kind = kind_of(poller.bus)
    tol = kind.c(0.8) if tol is None else tol
    t_end = time.monotonic() + timeout
    ref, t_ref = poller.snapshot(), time.monotonic()
    while time.monotonic() < t_end:
        time.sleep(0.03)
        now = poller.snapshot()
        if detect_moved(ref, now, tol + 1, kind.counts):
            ref, t_ref = now, time.monotonic()
        elif time.monotonic() - t_ref >= quiet:
            return True
    return False


def wait_for_move(poller: Poller, threshold: int, poll_key: Callable[[float], Optional[str]],
                  keys: str = "sq") -> tuple[str, object]:
    """Block until a servo turns `threshold` counts or one of `keys` is pressed.

    Returns ("moved", (id, delta)) or ("key", key). The delta is taken when the
    threshold is first crossed, so its sign is the direction the hand started in.
    """
    base = poller.snapshot()
    counts = kind_of(poller.bus).counts
    while True:
        k = poll_key(0.02)
        if k is not None and k in keys:
            return "key", k
        moved = detect_moved(base, poller.snapshot(), threshold, counts)
        if moved:
            return "moved", moved[0]


def stable_position(bus, sid: int, tol: Optional[int] = None, tries: int = 4) -> Optional[int]:
    """A position read twice in a row within `tol` counts (default ~0.8 deg), or None.

    A move starts from where the servo is; one garbled or stale reading must not be
    taken for that, or the first goal is a jump.
    """
    kind = kind_of(bus)
    tol = kind.c(0.8) if tol is None else tol
    last = None
    for _ in range(tries):
        p = bus.position(sid)
        if p is not None and last is not None and abs(wrap_delta(last, p, kind.counts)) <= tol:
            return p
        if p is not None:
            last = p
    return None


def arm_in_place(bus, sid: int, speed: int) -> Optional[int]:
    """Torque on without a jump: slow speed first, then goal = where it is.

    The goal write is what switches the torque on (the servo does it), so the speed
    must already be slow, and where it is must be a stable reading. A horn past the
    servo's angle limit is clamped to the limit: that small move is the only one.
    """
    p = stable_position(bus, sid)
    if p is None or not bus.prepare(sid) or not bus.set_speed(sid, speed) or not bus.goal(sid, p):
        return None
    return p if bus.torque(sid, True) else None


# --------------------------------------------------------------------------- guarding armed servos

# The SC0043's; a Guard takes its own from the bus's servo kind (degrees in ServoKind).
MAX_STEP = round(math.radians(15) * COUNTS_PER_RAD_NOMINAL)  # 57: farthest a goal may be from the servo
STALL_ERR = 15      # counts (~4deg) short of the goal ...
STALL_TIME = 0.5    # ... for this long, without moving more than STALL_MOVE, is a stall
STALL_MOVE = 2
PUSHED = 10         # counts the error may grow by while far from the goal: pushed away
SILENT_TIME = 0.6   # s without an answer from an armed servo


class Guard:
    """Watches every servo the setup flows switch on, and switches off one in trouble.

    The flows give torque only through `arm` and goals only through `command` /
    `move_to`. A thread reads each armed servo's torque flag, goal and position in one
    read (`bus.state`) every `period` and drops the torque when the servo

    - stalls: more than STALL_ERR short of its goal and not moving for STALL_TIME,
      i.e. something is in the way (2026-10-08: a servo stripped its gears so);
    - is pushed away from its goal: the error grows while it is far -- a hand forcing
      a held joint, or a servo running away by itself;
    - stops answering for SILENT_TIME: the torque cannot be switched off then, so the
      event says to cut the power;
    - reads its torque flag 0 while armed: it rebooted (a power glitch on a hand-soldered
      chain) or its own overload protection cut it. A later goal would switch it back
      on and drive it to a stale target, so it stays blocked until armed again;
    - (EM3) answers with an alarm bit set: its answers then carry no data.

    `command` refuses a servo that is not armed (a goal write alone would arm it), one
    in fault, and a goal more than MAX_STEP from where the servo was last seen; `move_to`
    walks longer moves in such steps, each one reached before the next is sent. The
    thresholds are set in degrees per servo kind; MAX_STEP etc. above are the SC0043's.
    """

    def __init__(self, bus, names: Optional[dict[int, str]] = None, period: float = 0.05):
        self.bus = bus
        self.names = names or {}
        self.period = period
        self.kind = k = kind_of(bus)
        self.max_step = k.c(15)
        self.stall_err, self.stall_move, self.pushed = k.c(k.stall_deg), k.c(0.5), k.c(k.pushed_deg)
        self.settle = k.c(k.settle_deg)
        self.armed: set[int] = set()
        self.faults: dict[int, str] = {}
        self.events: "queue.Queue[str]" = queue.Queue()
        self._restore: dict[int, int] = {}                 # id -> max torque before arming
        self._seen: dict[int, tuple[float, int]] = {}      # id -> (time, position) last read
        self._goal: dict[int, int] = {}                    # id -> goal register last read
        self._anchor: dict[int, tuple[float, int, int]] = {}  # id -> (moved at, from, min error)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def name(self, sid: int) -> str:
        return self.names.get(sid, f"ID {sid}")

    # ---------------------------------------------------------------- the flows' side

    def arm(self, sid: int, torque: int, speed: int) -> Optional[int]:
        """Limited torque on, in place. Returns the position, or None (left off)."""
        if not self.bus.prepare(sid):  # before the torque limit: it may switch the torque off
            self.release(sid)
            return None
        if sid not in self._restore:
            self._restore[sid] = self.bus.max_torque(sid) or 1000
        p = arm_in_place(self.bus, sid, speed) if self.bus.set_max_torque(sid, torque) else None
        if p is None:
            self.release(sid)  # half-armed is worse than off
            return None
        with self._lock:
            self.faults.pop(sid, None)
            self._anchor.pop(sid, None)
            self._seen[sid] = (time.monotonic(), p)
            self._goal[sid] = p
            self.armed.add(sid)
        return p

    def release(self, sid: Optional[int] = None) -> None:
        with self._lock:
            ids = sorted(self.armed | set(self._restore)) if sid is None else [sid]
            self.armed.difference_update(ids)  # first, so the thread does not take it for a reboot
        for i in ids:
            self.bus.torque(i, False)
            if i in self._restore:
                self.bus.set_max_torque(i, self._restore.pop(i))

    def position(self, sid: int, max_age: float = SILENT_TIME) -> Optional[int]:
        with self._lock:
            seen = self._seen.get(sid)
        return seen[1] if seen is not None and time.monotonic() - seen[0] <= max_age else None

    def goal_of(self, sid: int) -> Optional[int]:
        with self._lock:
            return self._goal.get(sid)

    def command(self, sid: int, count: int, verify: bool = True,
                max_step: Optional[int] = None) -> Optional[str]:
        """Send a goal, or say why not. `max_step` replaces MAX_STEP for a flow that has
        checked the wider move itself (step tests past 15 deg); never smaller than MAX_STEP."""
        with self._lock:
            if sid in self.faults:
                return f"{self.name(sid)}: {self.faults[sid]} -- arm it again first"
            if sid not in self.armed:
                return f"{self.name(sid)} has no torque: arm it first"
        p = self.position(sid)
        if p is None:
            return f"{self.name(sid)}: no recent position"
        limit = max(self.max_step, max_step or 0)
        d = wrap_delta(p, count, self.kind.counts)
        if abs(d) > limit:
            return f"{self.name(sid)}: goal {count} is {d:+d} counts from where it is ({p}), over {limit}"
        ok = self.bus.goal(sid, count, verify=verify)
        if verify and not ok:
            return f"{self.name(sid)}: goal not confirmed"
        with self._lock:
            self._goal[sid] = count
        return None

    def move_to(self, sid: int, target: int, speed: float = 150, tol: Optional[int] = None) -> Optional[str]:
        """Walk an armed servo to `target`, MAX_STEP at most per step from where it is.

        Done once the goal is `target` itself and the servo within `tol` of it (default:
        how close the kind's loop settles; a step that lands within it is not the end)."""
        counts = self.kind.counts
        tol = self.settle if tol is None else tol
        step = self.max_step - self.kind.c(1.3)
        target = int(min(max(target, 0), self.kind.count_max))
        start = self.position(sid)
        if start is None:
            return f"{self.name(sid)}: no recent position"
        t_end = time.monotonic() + abs(wrap_delta(start, target, counts)) / speed * 1.5 + 3.0
        sent = None
        while time.monotonic() < t_end:
            p = self.position(sid)
            if p is None:
                return f"{self.name(sid)}: no recent position"
            d = wrap_delta(p, target, counts)
            if abs(d) <= tol and sent == target:
                return None
            nxt = target if abs(d) <= step else p + (step if d > 0 else -step)
            err = self.command(sid, nxt)
            if err:
                return err
            sent = nxt
            sub_end = time.monotonic() + abs(nxt - p) / speed * 1.5 + 1.0
            while time.monotonic() < sub_end:
                time.sleep(0.02)
                with self._lock:
                    if sid in self.faults:
                        return f"{self.name(sid)}: {self.faults[sid]}"
                q = self.position(sid)
                if q is not None and abs(wrap_delta(nxt, q, counts)) <= tol:
                    break
        return f"{self.name(sid)}: did not reach {target} in time (at {self.position(sid)})"

    def drain(self) -> list[str]:
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)

    # ---------------------------------------------------------------- the thread

    def _fault(self, sid: int, reason: str) -> None:
        with self._lock:
            if sid not in self.armed:
                return
            self.armed.discard(sid)
            self.faults[sid] = reason
            self._anchor.pop(sid, None)
        self.events.put(f"{self.name(sid)}: {reason}")
        try:  # may not get through if the servo stopped answering; the message says so
            self.bus.torque(sid, False)
            if sid in self._restore:
                self.bus.set_max_torque(sid, self._restore.pop(sid))
        except Exception:
            pass

    def _check(self, sid: int, now: float) -> None:
        try:
            st = self.bus.state(sid)
            alarm = self.bus.alarm(sid)
        except Exception as exc:
            self._fault(sid, f"bus error ({exc}) -- if it is pushing on something, cut the power")
            return
        if st is None:
            if alarm:  # it answers, but an alarm bit keeps the data out of the answer
                self._fault(sid, f"the servo reports: {alarm} -- torque off")
                return
            with self._lock:
                last = self._seen.get(sid, (now, 0))[0]
            if now - last > SILENT_TIME:
                self._fault(sid, "stopped answering while it had torque -- if it is pushing on "
                                 "something, cut the power")
            return
        torque, goal, pos = st
        with self._lock:
            self._seen[sid] = (now, pos)
            self._goal[sid] = goal
        if torque == 0:
            self._fault(sid, "its torque switched off by itself: it rebooted (power glitch?) or its "
                             "overload protection cut it" + (f" (it reports: {alarm})" if alarm else ""))
            return
        counts = self.kind.counts
        err = abs(wrap_delta(pos, goal, counts))
        if err <= self.stall_err:
            self._anchor.pop(sid, None)
            return
        # While far from the goal: when it last moved, from where, and the smallest error.
        t_move, p_move, e_min = self._anchor.setdefault(sid, (now, pos, err))
        if abs(wrap_delta(p_move, pos, counts)) > self.stall_move:
            t_move, p_move = now, pos
        e_min = min(e_min, err)
        self._anchor[sid] = (t_move, p_move, e_min)
        if err - e_min > self.pushed:
            self._fault(sid, f"pushed {err} counts away from its goal (forced by hand, or running "
                             f"away by itself): torque off")
        elif now - t_move >= STALL_TIME:
            self._fault(sid, f"stalled {err} counts short of its goal: something is in the way -- "
                             f"torque off")

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                ids = sorted(self.armed)
            for sid in ids:
                self._check(sid, time.monotonic())
            time.sleep(self.period)
