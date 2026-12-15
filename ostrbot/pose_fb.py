"""POSE's standing feedback test: firmware/src/pose_fb.h in Python, for the simulation (runs/diag_1208_hand/hand_fb.py)
and for scripts/test_pose_fb_native.sh, which checks the two against each other.

On top of the held pose one pair of sagittal joints (ankles or hip pitches) gets the target offset

    u = clamp(-(kp * e + kd * pitch_rate), +-OUT_MAX_RAD) + pulse        rad, + = pitches the trunk forward

e = pitch - pitch0 (the mean pitch over the second before the feedback comes on), or with hp_ms > 0 the pitch minus
its own first-order low-pass. The pulse (pulse_deg for pulse_ms, from PULSE_AT_MS, alone or every pulse_every_ms with
alternating sign) is the repeatable disturbance. Times count from the moment the pose is reached.
docs/results/2026-12-08-hand-feedback-plan.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

ANKLE, HIP = 0, 1
PAIRS = {"ankle": ANKLE, "hip": HIP}
REF_FROM_MS = 2000
ON_MS = 3000
PULSE_AT_MS = 5000
KP_MAX = 1.5
KD_MAX = 0.15
OUT_MAX_RAD = 0.0523599      # 3 deg
PULSE_MAX_DEG = 4.0
PULSE_MAX_MS = 200
PULSE_EVERY_MIN_MS = 1000
HP_MIN_MS = 50
HP_MAX_MS = 5000
# The pair's joints in the policy's joint order (left, right) and the sign of each one's offset that pitches the
# trunk forward.
JOINTS = {ANKLE: ((4, 9), (1.0, -1.0)), HIP: ((2, 7), (-1.0, 1.0))}


@dataclass
class PoseFbParams:
    kp: float = 0.0
    kd: float = 0.0
    pair: int = ANKLE
    hp_ms: int = 0
    pulse_deg: float = 0.0
    pulse_ms: int = 0
    pulse_every_ms: int = 0

    def any(self) -> bool:
        return bool(self.kp or self.kd or self.pair or self.hp_ms or self.pulse_deg or self.pulse_ms or self.pulse_every_ms)

    def valid(self) -> bool:
        if not all(math.isfinite(x) for x in (self.kp, self.kd, self.pulse_deg)):
            return False
        if abs(self.kp) > KP_MAX or abs(self.kd) > KD_MAX or self.pair not in (ANKLE, HIP):
            return False
        if self.hp_ms and (not HP_MIN_MS <= self.hp_ms <= HP_MAX_MS or self.kp == 0.0):
            return False
        if (self.pulse_deg != 0.0) != (self.pulse_ms != 0):
            return False
        if abs(self.pulse_deg) > PULSE_MAX_DEG or not 0 <= self.pulse_ms <= PULSE_MAX_MS:
            return False
        if self.pulse_every_ms and (self.pulse_every_ms < PULSE_EVERY_MIN_MS or self.pulse_ms == 0):
            return False
        return True

    def form_fields(self) -> dict:
        """The /run form fields of a POSE with this test (only what is set)."""
        f = {}
        if self.kp:
            f["fb_kp"] = f"{self.kp:.4f}"
        if self.kd:
            f["fb_kd"] = f"{self.kd:.4f}"
        if self.pair:
            f["fb_pair"] = int(self.pair)
        if self.hp_ms:
            f["fb_hp_ms"] = int(self.hp_ms)
        if self.pulse_ms:
            f["pulse_deg"] = f"{self.pulse_deg:.3f}"
            f["pulse_ms"] = int(self.pulse_ms)
        if self.pulse_every_ms:
            f["pulse_every_ms"] = int(self.pulse_every_ms)
        return f


class PoseFb:
    def __init__(self, params: PoseFbParams):
        if not params.valid():
            raise ValueError(f"pose feedback out of range: {params}")
        self.p = params
        self.lp = None
        self.on = False
        self.pitch0 = 0.0
        self.fb = 0.0
        self.pulse = 0.0
        self.ref_sum = 0.0
        self.ref_n = 0

    def step(self, t_ms: int, pitch: float, rate: float, dt_s: float) -> float:
        p = self.p
        if self.lp is None:
            self.lp = pitch
        elif p.hp_ms:
            self.lp += (pitch - self.lp) * min(1.0, max(0.0, dt_s * 1000.0 / p.hp_ms))
        if REF_FROM_MS <= t_ms < ON_MS:
            self.ref_sum += pitch
            self.ref_n += 1
        self.fb = 0.0
        if t_ms >= ON_MS and (p.kp or p.kd):
            if not self.on:
                self.on = True
                self.pitch0 = self.ref_sum / self.ref_n if self.ref_n else pitch
            e = pitch - self.lp if p.hp_ms else pitch - self.pitch0
            self.fb = min(OUT_MAX_RAD, max(-OUT_MAX_RAD, -(p.kp * e + p.kd * rate)))
        self.pulse = 0.0
        if p.pulse_ms and t_ms >= PULSE_AT_MS:
            since = t_ms - PULSE_AT_MS
            k, into = divmod(since, p.pulse_every_ms) if p.pulse_every_ms else (0, since)
            if into < p.pulse_ms:
                self.pulse = (1.0 if k % 2 == 0 else -1.0) * math.radians(p.pulse_deg)
        return self.fb + self.pulse

    def action(self, u: float, n_joints: int = 11, action_scale: float = 1.0) -> list[float]:
        """The offset as a policy-style action vector (rad around the default pose / action_scale)."""
        (left, right), (s_left, s_right) = JOINTS[self.p.pair]
        a = [0.0] * n_joints
        a[left], a[right] = s_left * u / action_scale, s_right * u / action_scale
        return a
