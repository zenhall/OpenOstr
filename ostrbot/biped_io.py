"""Robot units <-> policy units for the biped: servo counts and IMU chip axes.

The biped firmware speaks raw servo counts, one per slot of its servo ID table,
and the IMU chip's own axes (ostrbot/protocol.py BIPED_*); the policy lives in
MJCF joint angles, in actuator order, and the trunk frame. Both calibrations are
files on the Mac, so neither needs a reflash:

- configs/robot_v13_servos.yaml (scripts/biped_servo_setup.py --servo em3):
  q = sign * (count - zero) / counts_per_rad, per servo;
- configs/robot_v13_imu.yaml (scripts/run_biped.py imu): the rotation taking
  chip-axis vectors into the trunk frame (x forward, y left, z up).

The firmware drives EM-2030s only (since 2026-11-01; the last SC0043 one is
3338d20). Its ID table (firmware/src/board_config.h kBipedServoIds) fixes which
servo sits in which slot. `JointMap` puts each of the policy's joints in its servo's slot; every
other servo in the calibration file is held at its zero (q = 0, the CAD pose) by
the firmware; a slot whose servo the file does not list is left alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from ostrbot.protocol import BIPED_SLOTS
from ostrbot.servo_setup import EM3, Calibration

REPO = Path(__file__).resolve().parents[1]
BOARD_CONFIG = REPO / "firmware" / "src" / "board_config.h"
# Policy joint -> its name in a servo calibration file, where the two differ. The setup
# tool frees robot v13's welded head joints under their link's name (ostrbot/setup_model.py:
# neck, neck_up, ...); the neck model drives the first of them as neck_pitch
# (configs/robot15_neck.yaml extra_joints). Same joint, same axis: +y in the world in both
# models at q = 0 (checked 2026-11-01), so the calibration's sign holds for neck_pitch.
CAL_ALIASES = {"neck_pitch": ("neck",)}


def firmware_servo_ids(path: Path = BOARD_CONFIG) -> tuple[int, ...]:
    """kBipedServoIds from board_config.h: slot i is servo ids[i], 0 = no servo there."""
    m = re.search(r"kBipedServoIds\[\w+\]\s*=\s*\{([^}]*)\}", Path(path).read_text())
    if m is None:
        raise CalibrationError(f"kBipedServoIds not found in {path}")
    ids = tuple(int(v) for v in m.group(1).split(","))
    if len(ids) != BIPED_SLOTS:
        raise CalibrationError(f"kBipedServoIds in {path} has {len(ids)} slots, the frames {BIPED_SLOTS}")
    return ids


class CalibrationError(RuntimeError):
    pass


def calibration_name(cal: Calibration, name: str) -> str:
    """The calibration file's name for the policy joint `name` (CAL_ALIASES)."""
    found = [n for n in (name, *CAL_ALIASES.get(name, ())) if n in cal.joints]
    if len(found) > 1:
        raise CalibrationError(f"{name}: the servo calibration has both {found}")
    if not found:
        raise CalibrationError(f"not in the servo calibration: {name}")
    return found[0]


def _mask(slots) -> int:
    return sum(1 << int(s) for s in slots)


@dataclass
class JointMap:
    """The policy's joints, in actuator order, in their servos' slots; plus the held servos.

    Constructed with only the first five fields: the joints in slots 0..n-1, nothing held.
    """

    names: list[str]
    ids: np.ndarray
    zero: np.ndarray
    sign: np.ndarray
    counts_per_rad: float
    wrap: int = EM3.counts               # counts per turn of the horn
    count_max: int = EM3.count_max
    slots: Optional[np.ndarray] = None   # frame slot of each policy joint
    slot_ids: tuple = ()                 # the firmware's ID table
    held_names: list[str] = field(default_factory=list)
    held_slots: list[int] = field(default_factory=list)
    held_zero: list[int] = field(default_factory=list)
    held_sign: list[int] = field(default_factory=list)   # +1 where not set: display only

    def __post_init__(self):
        if self.slots is None:
            self.slots = np.arange(len(self.names))
        if not self.slot_ids:
            ids = [int(i) for i in self.ids]
            self.slot_ids = tuple(ids + [0] * (BIPED_SLOTS - len(ids)))
        self.slots = np.asarray(self.slots, dtype=int)

    @classmethod
    def from_calibration(cls, cal: Calibration, names: list[str], require_checked: bool = True,
                         firmware_ids: tuple[int, ...] | None = None) -> "JointMap":
        """Joint map in `names` order (the policy's actuator order).

        Refuses joints whose sign was never set; with `require_checked`, also joints
        and held servos whose CAD zero was never matched (biped_servo_setup.py calib).
        `firmware_ids` is the firmware's ID table (default: board_config.h's): each joint
        goes to its servo's slot. Every other servo in the calibration is held at its
        zero; it needs no sign, only a zero.
        """
        if cal.kind is not EM3:  # the counts and the firmware's driver are the EM-2030's
            raise CalibrationError(f"{cal.path}: a calibration of {cal.kind.label} servos; the biped "
                                   f"firmware drives EM-2030s only (SC0043: firmware 3338d20)")
        if firmware_ids is None:
            firmware_ids = firmware_servo_ids()
        firmware_ids = tuple(int(i) for i in firmware_ids)
        cal_names = [calibration_name(cal, n) for n in names]
        problems = []
        for n, c in zip(names, cal_names):
            j = cal.joints[c]
            label = n if n == c else f"{n} ({c})"
            if j.sign is None:
                problems.append(f"{label}: direction (sign) not set")
            elif require_checked and not j.zero_checked:
                problems.append(f"{label}: CAD zero not matched")
        held = [c for c in cal.joints if c not in cal_names]
        if require_checked:
            problems += [f"{c}: CAD zero not matched (held at it)" for c in held
                         if not cal.joints[c].zero_checked]
        if problems:
            raise CalibrationError(
                "servo calibration incomplete -- run `mjpython scripts/biped_servo_setup.py calib`:\n  "
                + "\n  ".join(problems))
        ids = [cal.joints[c].id for c in cal_names + held]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise CalibrationError(f"servo IDs used twice in the calibration: {dup}")
        off_bus = [f"{c} (ID {cal.joints[c].id})" for c in cal_names + held
                   if cal.joints[c].id not in firmware_ids]
        if off_bus:
            raise CalibrationError(
                f"not in the firmware's servo ID table {[i for i in firmware_ids if i]}: {off_bus}")
        slot = {sid: k for k, sid in enumerate(firmware_ids) if sid}
        return cls(
            names=list(names),
            ids=np.array([cal.joints[c].id for c in cal_names]),
            zero=np.array([cal.joints[c].zero for c in cal_names], dtype=float),
            sign=np.array([cal.joints[c].sign for c in cal_names], dtype=float),
            counts_per_rad=float(cal.counts_per_rad),
            slots=np.array([slot[cal.joints[c].id] for c in cal_names]),
            slot_ids=firmware_ids,
            held_names=held,
            held_slots=[slot[cal.joints[c].id] for c in held],
            held_zero=[int(cal.joints[c].zero) for c in held],
            held_sign=[cal.joints[c].sign or 1 for c in held],
        )

    # ------------------------------------------------------------ policy order
    def q_from_counts(self, counts) -> np.ndarray:
        c = np.asarray(counts, dtype=float)
        d = (c - self.zero) % self.wrap
        d = np.where(d > self.wrap // 2, d - self.wrap, d)  # short way across the wrap
        return self.sign * d / self.counts_per_rad

    def counts_from_q(self, q) -> np.ndarray:
        c = self.zero + self.sign * np.asarray(q, dtype=float) * self.counts_per_rad
        return np.clip(np.round(c), 0, self.count_max).astype(int)

    def count_limits(self, lo_rad, hi_rad) -> tuple[np.ndarray, np.ndarray]:
        """Joint limits as count limits, lo < hi whatever the sign.

        The firmware compares raw counts, so a range that crosses the servo's wrap
        cannot be expressed; with every zero near the centre none does.
        """
        a = self.zero + self.sign * np.asarray(lo_rad) * self.counts_per_rad
        b = self.zero + self.sign * np.asarray(hi_rad) * self.counts_per_rad
        lo, hi = np.ceil(np.minimum(a, b)).astype(int), np.floor(np.maximum(a, b)).astype(int)
        bad = [n for n, x, y in zip(self.names, lo, hi) if x < 0 or y > self.count_max or x >= y]
        if bad:
            raise CalibrationError(f"joint range crosses the servo's 0/{self.count_max} wrap: {bad}")
        return lo, hi

    # ---------------------------------------------------------- the frame's slots
    @property
    def drive_mask(self) -> int:
        return _mask(self.slots)

    @property
    def hold_mask(self) -> int:
        return _mask(self.held_slots)

    @property
    def active_mask(self) -> int:
        return self.drive_mask | self.hold_mask

    def gather(self, values) -> np.ndarray:
        """Per-slot frame values -> the policy's joints, in actuator order."""
        return np.asarray(values)[self.slots]

    def q_from_frame(self, pos) -> np.ndarray:
        return self.q_from_counts(self.gather(pos))

    def frame_from_q(self, q) -> tuple:
        """Joint targets -> the 15 slot targets: held slots get their zero (the firmware
        ignores them anyway), off slots 0."""
        out = [0] * BIPED_SLOTS
        for s, c in zip(self.slots, self.counts_from_q(q)):
            out[s] = int(c)
        for s, z in zip(self.held_slots, self.held_zero):
            out[s] = z
        return tuple(out)

    def limits_frame(self, lo_rad, hi_rad) -> tuple[tuple, tuple, int, int]:
        """(lo, hi, drive_mask, hold_mask) for BIPED_LIMITS: the joints' count limits in
        their slots, each held servo's zero as lo == hi."""
        lo_c, hi_c = self.count_limits(lo_rad, hi_rad)
        lo, hi = [0] * BIPED_SLOTS, [0] * BIPED_SLOTS
        for s, a, b in zip(self.slots, lo_c, hi_c):
            lo[s], hi[s] = int(a), int(b)
        for s, z in zip(self.held_slots, self.held_zero):
            lo[s] = hi[s] = z
        return tuple(lo), tuple(hi), self.drive_mask, self.hold_mask

    def slot_names(self) -> list[str]:
        """What is in each slot: a policy joint, a held servo, or "" (left alone)."""
        out = [""] * BIPED_SLOTS
        for s, n in zip(self.slots, self.names):
            out[s] = n
        for s, n in zip(self.held_slots, self.held_names):
            out[s] = n
        return out

    def slot_rad(self, pos) -> np.ndarray:
        """Every slot's angle, rad: a policy joint's q, a held servo's offset from its
        zero (sign +1 where not set), NaN for a slot left alone."""
        out = np.full(BIPED_SLOTS, np.nan)
        out[list(self.slots)] = self.q_from_frame(pos)
        if self.held_slots:
            out[list(self.held_slots)] = self.held_offsets(pos)
        return out

    def held_offsets(self, pos) -> np.ndarray:
        """How far each held servo is from its zero, rad (sign +1 where not set)."""
        c = np.asarray(pos, dtype=float)[self.held_slots]
        d = (c - np.asarray(self.held_zero, dtype=float)) % self.wrap
        d = np.where(d > self.wrap // 2, d - self.wrap, d)
        return np.asarray(self.held_sign, dtype=float) * d / self.counts_per_rad


@dataclass
class ImuMount:
    """Chip axes -> trunk frame. `R @ v_chip = v_trunk`."""

    R: np.ndarray
    measured: bool

    @classmethod
    def load(cls, path: Path) -> "ImuMount":
        path = Path(path)
        if not path.exists():
            return cls(np.eye(3), measured=False)
        raw = yaml.safe_load(path.read_text())
        R = np.asarray(raw["chip_to_trunk"], dtype=float)
        if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-3):
            raise CalibrationError(f"{path}: chip_to_trunk is not a rotation")
        return cls(R, measured=bool(raw.get("measured", False)))

    @classmethod
    def from_two_poses(cls, g_level, g_nose_down) -> "ImuMount":
        """From gravity (chip axes, down) with the trunk level, then pitched nose-down.

        Level: gravity is the trunk's -z. Nose-down: gravity gains a +x component
        in the trunk frame, so its part perpendicular to the level reading is +x.
        """
        g1 = np.asarray(g_level, dtype=float)
        g1 /= np.linalg.norm(g1)
        g2 = np.asarray(g_nose_down, dtype=float)
        g2 /= np.linalg.norm(g2)
        z = -g1
        x = g2 - np.dot(g2, g1) * g1
        n = np.linalg.norm(x)
        if n < np.sin(np.radians(8.0)):
            raise CalibrationError(
                f"the two poses differ by only {np.degrees(np.arcsin(min(n, 1.0))):.1f} deg; "
                "tilt the nose down by 15-30 deg")
        x /= n
        y = np.cross(z, x)
        return cls(np.vstack([x, y, z]), measured=True)

    def releveled(self, g_standing) -> "ImuMount":
        """The same forward axis, with "up" from gravity read standing on flat ground.

        In the gait's start pose the soles are flat with the trunk level (the IK
        is solved that way), so standing on a table is a better "level" than a
        trunk held by hand: the hand-held one was 5.5 deg off in roll (every walk
        of 2026-10-08 started at -5.5 deg). Joint zero errors get folded in too,
        which is what the policy wants: the reading it was trained to see in
        this pose.
        """
        g = np.asarray(g_standing, dtype=float)
        g /= np.linalg.norm(g)
        z = -g
        x = self.R[0] - np.dot(self.R[0], z) * z
        n = np.linalg.norm(x)
        if n < 0.5:
            raise CalibrationError("standing gravity is nearly along the old forward axis")
        x /= n
        return ImuMount(np.vstack([x, np.cross(z, x), z]), measured=True)

    def save(self, path: Path, note: str = "") -> None:
        body = {
            "measured": self.measured,
            "date": str(date.today()),
            "chip_to_trunk": [[round(float(v), 5) for v in row] for row in self.R],
        }
        header = (
            "# IMU chip axes -> trunk frame (x forward, y left, z up): v_trunk = R @ v_chip.\n"
            "# Written by scripts/run_biped.py imu" + (f"; {note}" if note else "") + ".\n"
        )
        Path(path).write_text(header + yaml.safe_dump(body, sort_keys=False))

    def gravity(self, g_chip) -> np.ndarray:
        g = self.R @ np.asarray(g_chip, dtype=float)
        n = np.linalg.norm(g)
        return g / n if n > 0 else np.array([0.0, 0.0, -1.0])

    def gyro(self, w_chip) -> np.ndarray:
        return self.R @ np.asarray(w_chip, dtype=float)


def tilt_deg(g_trunk) -> tuple[float, float]:
    """(roll, pitch) in degrees from gravity in the trunk frame; pitch + = nose down."""
    gx, gy, gz = g_trunk
    return float(np.degrees(np.arctan2(-gy, -gz))), float(np.degrees(np.arctan2(gx, -gz)))
