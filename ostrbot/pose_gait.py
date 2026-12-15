"""POSE's stepping rhythm with foot placement: firmware/src/pose_gait.h in Python, for the simulation and for
scripts/test_pose_gait_native.sh, which checks the two against each other.

On top of the held pose (no policy) each leg has a phase in [0, 1) (left = f t, right = f t + 0.5) and a foot height

    dz = -push_mm * bump(phase; 0.25, push_w) + lift_mm * bump(phase; 0.25 + lift_d, lift_w)     mm, + = leg shorter

(bump: a raised cosine of total width w, in periods; widths and the delay are given in permille): the leg first
pushes, then lifts. Both hip rolls sway by roll_deg * sin(2 pi f t - roll_ph_deg). All of it grows from zero over
ramp_ms. The only feedback is where a lifted foot comes down, fore-aft:

    x = clamp(bias + kp * h * e + kd * (h / w0) * pitch_rate, +-x_max_mm)       mm, + = forward in the trunk's frame

steered at up to SLEW_MM_S while the foot is asked at least half its lift up and kept until its next lift;
e = pitch - pitch0 (rad), h = 107 mm, w0 = 9.57 rad/s, bias += ki * h * e at every lift. Only lifts that begin once
the ramp is done count (a foot is never steered on the floor). Times count from the moment the pose is reached:
pitch0 is the mean pitch over 2-3 s, the rhythm comes on at 3 s. docs/results/2026-12-08-hand-feedback-plan.md,
section 7.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ostrbot import pose_gait_table as T

N_JOINTS = 11
REF_FROM_MS = 2000
ON_MS = 3000
COM_MM = 107.0
W0 = 9.57
SLEW_MM_S = 200.0
CYCLE = 1_000_000
F_MIN_MHZ, F_MAX_MHZ = 500, 5000
PUSH_MAX_MM = 6.0
LIFT_MAX_MM = 15.0
WIDTH_MIN, WIDTH_MAX = 100, 600
LIFT_DELAY_MAX = 500
ROLL_MAX_DEG = 8.0
RAMP_MIN_MS, RAMP_MAX_MS = 500, 5000
K_MAX = 3.0
KI_MAX = 1.0
X_MAX_MM = 15.0


@dataclass
class PoseGaitParams:
    f_mhz: int = 0
    push_mm: float = 0.0
    push_w: int = 200
    lift_mm: float = 0.0
    lift_d: int = 200
    lift_w: int = 300
    roll_deg: float = 0.0
    roll_ph_deg: int = 0
    ramp_ms: int = 1000
    kp: float = 0.0
    kd: float = 0.0
    ki: float = 0.0
    x_max_mm: float = 0.0

    def any(self) -> bool:
        return bool(self.f_mhz or self.push_mm or self.lift_mm or self.roll_deg or self.kp or self.kd or self.ki
                    or self.x_max_mm)

    def valid(self) -> bool:
        if not all(math.isfinite(x) for x in (self.push_mm, self.lift_mm, self.roll_deg, self.kp, self.kd, self.ki,
                                              self.x_max_mm)):
            return False
        if not F_MIN_MHZ <= self.f_mhz <= F_MAX_MHZ:
            return False
        if not (0.0 <= self.push_mm <= PUSH_MAX_MM and 0.0 <= self.lift_mm <= LIFT_MAX_MM):
            return False
        if not (WIDTH_MIN <= self.push_w <= WIDTH_MAX and WIDTH_MIN <= self.lift_w <= WIDTH_MAX):
            return False
        if not 0 <= self.lift_d <= LIFT_DELAY_MAX or not 0 <= self.roll_ph_deg < 360 or abs(self.roll_deg) > ROLL_MAX_DEG:
            return False
        if not RAMP_MIN_MS <= self.ramp_ms <= RAMP_MAX_MS:
            return False
        if abs(self.kp) > K_MAX or abs(self.kd) > K_MAX or abs(self.ki) > KI_MAX:
            return False
        if not 0.0 <= self.x_max_mm <= X_MAX_MM:
            return False
        if bool(self.kp or self.kd or self.ki) != bool(self.x_max_mm):
            return False
        return True

    def form_fields(self) -> dict:
        """The /run form fields of a POSE with this rhythm."""
        f = {"g_f": int(self.f_mhz), "g_push": f"{self.push_mm:.3f}", "g_pw": int(self.push_w),
             "g_lift": f"{self.lift_mm:.3f}", "g_ld": int(self.lift_d), "g_lw": int(self.lift_w),
             "g_ramp": int(self.ramp_ms)}
        if self.roll_deg:
            f["g_roll"] = f"{self.roll_deg:.3f}"
            f["g_rph"] = int(self.roll_ph_deg)
        if self.x_max_mm:
            f.update(s_kp=f"{self.kp:.4f}", s_kd=f"{self.kd:.4f}", s_ki=f"{self.ki:.4f}", s_x=f"{self.x_max_mm:.2f}")
        return f


def bump(pl: int, c: int, w: int) -> float:
    """A raised cosine of total width w centred at c; pl, c, w in 1e-6 periods."""
    d = (pl + CYCLE + CYCLE // 2 - c) % CYCLE - CYCLE // 2
    half = w // 2
    if d <= -half or d >= half:
        return 0.0
    return 0.5 * (1.0 + math.cos(2.0 * math.pi * d / w))


def leg(dz: float, x: float, s: int, out: list[float]) -> None:
    """One leg's hip pitch, knee, ankle offsets (rad) for the foot dz mm up and x mm forward; s: 0 left, 1 right."""
    u = min(max((dz - T.DZ_MIN) / T.DZ_STEP, 0.0), float(T.N - 1))
    i = min(int(u), T.N - 2)
    fr = u - i
    sign = -1.0 if s else 1.0
    for k in range(3):
        a = T.LEG[i][k] + (T.LEG[i + 1][k] - T.LEG[i][k]) * fr
        b = T.LEG_DX[i][k] + (T.LEG_DX[i + 1][k] - T.LEG_DX[i][k]) * fr
        out[(7 if s else 2) + k] = sign * (a + x * b)


def pose_matches(default_pose) -> bool:
    """The table was made around one pose: is this (policy joint order, rad) it?"""
    return all(abs(default_pose[2 + k] - T.POSE[k]) <= 2e-3 and abs(default_pose[7 + k] + T.POSE[k]) <= 2e-3
               for k in range(3))


def _clamp(v: float, lim: float) -> float:
    return -lim if v < -lim else lim if v > lim else v


class PoseGait:
    def __init__(self, params: PoseGaitParams):
        if params.any() and not params.valid():
            raise ValueError(f"pose gait out of range: {params}")
        self.p = params
        self.on = False
        self.just_on = False
        self.swing = [False, False]     # in its lift window
        self.live = [False, False]      # ... and the lift counts (began after the ramp)
        self.pitch0 = 0.0
        self.bias = 0.0
        self.dz = [0.0, 0.0]
        self.x = [0.0, 0.0]
        self.ref_sum = 0.0
        self.ref_n = 0

    def step(self, t_ms: int, pitch: float, rate: float, dt_s: float) -> list[float]:
        """One control cycle: every joint's target offset, rad (policy joint order)."""
        p = self.p
        out = [0.0] * N_JOINTS
        if REF_FROM_MS <= t_ms < ON_MS:
            self.ref_sum += pitch
            self.ref_n += 1
        self.just_on = False
        if not p.f_mhz or t_ms < ON_MS:
            return out
        if not self.on:
            self.on = self.just_on = True
            self.pitch0 = self.ref_sum / self.ref_n if self.ref_n else pitch
        tg = t_ms - ON_MS
        amp = 1.0 if tg >= p.ramp_ms else tg / p.ramp_ms
        ph = (tg * p.f_mhz) % CYCLE
        e = pitch - self.pitch0
        dt = min(max(dt_s, 0.0), 0.05)
        lift_c = 250000 + 1000 * p.lift_d
        lift_w = 1000 * p.lift_w
        for s in (0, 1):
            pl = (ph + (CYCLE // 2 if s else 0)) % CYCLE
            self.dz[s] = amp * (-p.push_mm * bump(pl, 250000, 1000 * p.push_w) + p.lift_mm * bump(pl, lift_c, lift_w))
            prog = (pl + CYCLE + lift_w // 2 - lift_c) % CYCLE
            if prog < lift_w:
                if not self.swing[s]:               # a lift begins: it counts only with the rhythm at full size
                    self.swing[s] = True
                    self.live[s] = tg >= p.ramp_ms
                    if self.live[s]:
                        self.bias = _clamp(self.bias + p.ki * COM_MM * e, p.x_max_mm)
                if self.live[s] and self.dz[s] > 0.5 * p.lift_mm:
                    to = _clamp(self.bias + p.kp * COM_MM * e + p.kd * (COM_MM / W0) * rate, p.x_max_mm)
                    self.x[s] += _clamp(to - self.x[s], SLEW_MM_S * dt)
            else:
                self.swing[s] = self.live[s] = False
            leg(self.dz[s], self.x[s], s, out)
        out[1] = out[6] = amp * math.radians(p.roll_deg) * math.sin(2.0 * math.pi * ph * 1e-6 - math.radians(p.roll_ph_deg))
        return out

    def action(self, offsets: list[float], action_scale: float = 1.0) -> list[float]:
        """The offsets as a policy-style action vector (rad around the default pose / action_scale)."""
        return [v / action_scale for v in offsets]
