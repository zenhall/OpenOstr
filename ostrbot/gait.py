"""Reference walking gait for the 10-DOF biped, from foot trajectories by IK.

Every walking run before this one learned the gait from rewards alone and every
one of them settled into the same shuffle: 5-6 touchdowns per second per foot,
feet sliding, 2 cm steps (docs/results/2026-09-22, 2026-10-03). This module
writes down the gait we want instead -- the step clock, how far each foot goes
and how high it lifts -- and the walking env (ostrbot/walk_env.py) learns a
correction on top of it. The real-time loop (scripts/run_biped.py) evaluates
the same table, so the policy runs on the reference it was trained with.

The trajectory is in the trunk frame with the trunk level. Each foot, in turn:

- stance (fraction `duty` of the cycle): flat on the ground, sliding backwards
  under the trunk at the walking speed;
- swing: forward by the same distance, lifted `swing_height` at mid-swing.

Both feet are on the ground for (2 * duty - 1) of the cycle, half of it before
each swing. The left foot swings in phase [0, 1 - duty), the right foot half a
cycle later.

The legs have no ankle roll, so a foot stays flat only while trunk roll +
hip roll = 0, and the feet are 97 mm apart: the robot cannot move its weight
over one foot by kinematics, it has to rock. With the centre of mass ~32 mm
inside the stance foot's edge at 82 mm height, a foot lifted from a standing
start falls back within ~0.1 s; a longer swing needs the trunk already rolling
towards the stance foot when the other one lifts. An open-loop search over
hip-roll patterns found none that lifts a foot by itself, so the rocking is a
world-frame target for the trunk (`trunk_roll`), rewarded in the env, and
how the joints produce it is left to the policy.

Joint order is the actuator order of models/biped10: left hip_yaw, hip_roll,
hip_pitch, knee, ankle, then the right leg. q_R = -q_L is the mirror image.
Joints after the legs (cad.extra_joints: robot v13's neck pitch) have no
trajectory: the table holds them at their STAND angle (`extra`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

LEG = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
SAGITTAL = (2, 3, 4)  # hip_pitch, knee, ankle within a leg


@dataclass(frozen=True)
class GaitParams:
    period: float = 0.45          # s, one full cycle: a left and a right step
    duty: float = 0.6             # fraction of the cycle each foot is on the ground
    swing_height: float = 0.018   # m, foot lift at mid-swing
    height_offset: float = 0.006  # m, trunk lowered from STAND while walking (bent knees)
    hip_roll: float = 0.0         # rad, hip-roll rocking amplitude
    hip_roll_phase: float = 0.0   # cycles, shifts the rocking against the stepping
    trunk_roll: float = 0.0       # rad, trunk roll amplitude towards the stance foot
    # cycles, half-width of a roll pulse centred on each swing; 0 = one cosine over
    # the whole cycle (up to biped10_ref_v5). See trunk_roll().
    roll_width: float = 0.0
    # rad, added to both hip rolls all cycle (mirrored, + = feet in): the tilted CAD
    # sole sits flat at 5 deg and stands on its inner edge at 0. microduck stands at
    # 5 deg on the same kind of sole.
    hip_roll_stance: float = 0.0
    # m, swing-foot height the trunk lean adds on top of `swing_height`: in the
    # reference foot height only, not in the IK, since the leg does not lift it.
    lean_lift: float = 0.0
    # Push-off: the leg about to swing lengthens by `push_off` (m), a raised cosine of
    # half-width `push_width` (cycles) peaking at lift-off, while both hip rolls tilt
    # the trunk `push_kick` (rad) towards the stance foot. Soft servos (P = 15) lift no
    # foot from rocking alone; a scripted push like this does (results 2026-10-09 §9.5).
    push_off: float = 0.0
    push_width: float = 0.1
    push_kick: float = 0.0
    vx_max: float = 0.2           # m/s, top of the precomputed table

    @classmethod
    def from_config(cls, cfg: dict) -> "GaitParams":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: float(v) for k, v in cfg.items() if k in known})

    @property
    def swing(self) -> float:
        return 1.0 - self.duty

    def stride(self, vx: float) -> float:
        """How far a foot moves relative to the trunk during its stance."""
        return vx * self.period * self.duty


def foot_offsets(phase: float, vx: float, p: GaitParams) -> tuple[float, float]:
    """(dx, dz) of the left foot from its STAND position, trunk frame, at `phase`."""
    u = phase % 1.0
    s = p.stride(vx)
    if u < p.swing:
        tau = u / p.swing
        dx = -s / 2 + s * (1 - np.cos(np.pi * tau)) / 2
        dz = p.swing_height * (1 - np.cos(2 * np.pi * tau)) / 2
    else:
        tau = (u - p.swing) / p.duty
        dx = s / 2 - s * tau
        dz = 0.0
    if p.push_off:
        dz -= p.push_off * _bump(u, p.push_width)
    return float(dx), float(dz)


def stance_mask(phase: float, p: GaitParams) -> np.ndarray:
    """1 where a foot should be on the ground: [left, right]."""
    u = phase % 1.0
    return np.array([u >= p.swing, (u - 0.5) % 1.0 >= p.swing], dtype=float)


def swing_height(phase: float, p: GaitParams) -> np.ndarray:
    """Reference sole height above the ground: [left, right], m. The leg's lift plus `lean_lift`."""
    def h(u: float) -> float:
        u %= 1.0
        if u >= p.swing:
            return 0.0
        return (p.swing_height + p.lean_lift) * (1 - np.cos(2 * np.pi * u / p.swing)) / 2
    return np.array([h(phase), h(phase + 0.5)])


def hip_roll_offset(phase: float, p: GaitParams) -> float:
    """Left hip roll added by the reference (the right leg gets the mirror).

    A cosine at the gait frequency, peaking mid-stance of the left foot when
    `hip_roll_phase` is 0.
    """
    if p.hip_roll == 0.0:
        return 0.0
    mid_left_stance = p.swing + p.duty / 2
    return float(p.hip_roll * np.cos(2 * np.pi * (phase - mid_left_stance - p.hip_roll_phase)))


def push_kick(phase: float, p: GaitParams) -> float:
    """Left hip roll added for the push-off kick; the right leg's, mirrored, comes out the
    same raw sign, so the legs stay parallel and the trunk tilts over the stance foot."""
    if p.push_kick == 0.0:
        return 0.0
    return float(p.push_kick * (_bump(phase, p.push_width) - _bump(phase - 0.5, p.push_width)))


def _bump(x: float, width: float) -> float:
    """Raised cosine of half-width `width` centred on 0, x in cycles (wrapped)."""
    x = (x + 0.5) % 1.0 - 0.5
    return 0.5 * (1.0 + np.cos(np.pi * x / width)) if abs(x) < width else 0.0


def trunk_roll(phase: float, p: GaitParams) -> float:
    """Reference trunk roll (rad, + = right side down), peaking towards the stance
    foot at mid-swing of the other: + while the left foot is in the air.

    With `roll_width` 0 it is one cosine over the cycle, the robot rocking all the
    time (the 0.4 s gaits). A slow gait cannot rock like that: on a foot with no
    ankle roll the trunk falls back towards the middle within ~0.1 s of the other
    foot lifting, so a swing lasts only as long as the rocking that launched it
    (~0.15 s for 7 deg, ~0.2 s for 11 deg). With `roll_width` > 0 the roll is a
    pulse around each swing and the trunk is level in between, both feet down.
    """
    if p.roll_width <= 0.0:
        return float(p.trunk_roll * np.cos(2 * np.pi * (phase - p.swing / 2)))
    mid_left = p.swing / 2
    return float(p.trunk_roll * (_bump(phase - mid_left, p.roll_width)
                                 - _bump(phase - mid_left - 0.5, p.roll_width)))


class _LegIK:
    """Left-leg sagittal IK on the model with the trunk pinned at the origin."""

    def __init__(self, model_path: Path):
        self.m = mujoco.MjModel.from_xml_path(str(model_path))
        self.d = mujoco.MjData(self.m)
        m = self.m
        key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "STAND")
        self.stand = m.key_ctrl[key].copy()
        names = [f"left_{j}" for j in LEG]
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jids])
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self._set(self.stand[:5])
        self.p0 = self.d.site_xpos[self.site].copy()
        self.R0 = self.d.site_xmat[self.site].reshape(3, 3).copy()

    def _set(self, q_leg: np.ndarray) -> None:
        d = self.d
        d.qpos[:] = 0.0
        d.qpos[3] = 1.0  # trunk at the origin, level
        d.qpos[self.qadr] = q_leg
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)

    def solve(self, dx: float, dz: float, q_init: np.ndarray, iters: int = 50) -> np.ndarray:
        """Leg angles placing the sole (dx, dz) from STAND, flat, same y."""
        q = q_init.copy()
        target = self.p0 + np.array([dx, 0.0, dz])
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        cols = self.vadr[list(SAGITTAL)]
        for _ in range(iters):
            self._set(q)
            p = self.d.site_xpos[self.site]
            R = self.d.site_xmat[self.site].reshape(3, 3)
            # Pitch error about world y: rotation that carries R onto R0.
            Re = self.R0 @ R.T
            pitch_err = 0.5 * (Re[0, 2] - Re[2, 0])
            err = np.array([target[0] - p[0], target[2] - p[2], pitch_err])
            if np.max(np.abs(err)) < 1e-7:
                break
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.site)
            J = np.vstack([jacp[0, cols], jacp[2, cols], jacr[1, cols]])
            q[list(SAGITTAL)] += np.linalg.solve(J + 1e-9 * np.eye(3), err)
        else:
            raise RuntimeError(f"gait IK did not converge at dx={dx:.4f} dz={dz:.4f}: {err}")
        return q


class ReferenceGait:
    """Joint targets over (phase, vx), precomputed once and interpolated."""

    def __init__(self, model_path: str | Path, params: GaitParams,
                 n_phase: int = 120, n_v: int = 9):
        self.p = params
        ik = _LegIK(Path(model_path))
        self.stand = ik.stand.copy()
        # Joints after the two legs: held at their STAND angle by every pose below.
        self.extra = ik.stand[2 * len(LEG):].copy()
        self.n_extra = len(self.extra)
        # Both feet flat under the hips, trunk lowered by height_offset: the walking
        # pose at zero speed, and the fixed pose a no-reference policy acts around.
        crouch = ik.solve(0.0, params.height_offset, ik.stand[:5].copy())
        crouch[1] += params.hip_roll_stance
        self.crouch = np.concatenate([crouch, -crouch, self.extra])
        self.phases = np.linspace(0.0, 1.0, n_phase, endpoint=False)
        self.vs = np.linspace(0.0, params.vx_max, n_v)
        left = np.zeros((n_v, n_phase, 5))
        for i, v in enumerate(self.vs):
            q = ik.stand[:5].copy()
            # Settle onto the start of the cycle before recording, so the warm start
            # never has to jump.
            for k in list(range(n_phase)) + list(range(n_phase)):
                dx, dz = foot_offsets(self.phases[k], v, params)
                q = ik.solve(dx, dz + params.height_offset, q)
                left[i, k] = q
            left[i, :, 1] += [hip_roll_offset(ph, params) + params.hip_roll_stance + push_kick(ph, params)
                              for ph in self.phases]
        self.left = left

    def _left(self, phase: float, vx: float) -> np.ndarray:
        n = len(self.phases)
        x = (phase % 1.0) * n
        k0 = int(np.floor(x)) % n
        k1 = (k0 + 1) % n
        a = x - np.floor(x)
        v = float(np.clip(vx, self.vs[0], self.vs[-1]))
        j = np.interp(v, self.vs, np.arange(len(self.vs)))
        j0 = int(np.floor(j))
        j1 = min(j0 + 1, len(self.vs) - 1)
        b = j - j0
        row0 = (1 - a) * self.left[j0, k0] + a * self.left[j0, k1]
        row1 = (1 - a) * self.left[j1, k0] + a * self.left[j1, k1]
        return (1 - b) * row0 + b * row1

    def joints(self, phase: float, vx: float) -> np.ndarray:
        """Absolute joint targets (rad), actuator order."""
        left = self._left(phase, vx)
        right = -self._left(phase + 0.5, vx)
        return np.concatenate([left, right, self.extra])

    def stance(self, phase: float) -> np.ndarray:
        return stance_mask(phase, self.p)

    def foot_height(self, phase: float) -> np.ndarray:
        return swing_height(phase, self.p)

    def trunk_roll(self, phase: float) -> float:
        return trunk_roll(phase, self.p)

    def describe(self) -> dict:
        return asdict(self.p)
