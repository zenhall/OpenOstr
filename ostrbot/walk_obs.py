"""Observation and action mapping of the reference-gait walking policy.

Shared by the training env (ostrbot/walk_env.py) and the real-time loop
(scripts/run_biped.py), in the same way ostrbot/control.py is shared by the
pendulum's env and run_swingup.py: the policy never sees anything in simulation
that the robot cannot measure, and the real loop builds it the same way.

What the robot measures, and therefore all the policy gets:

- gravity in the trunk frame, unit vector pointing down (Mahony filter on the
  ESP32, rotated from the IMU chip's axes into the trunk's);
- trunk angular rate, rad/s, trunk frame (IMU gyro, bias removed at boot);
- joint angles from the servos' position counts, so quantised to one count;
- joint velocities as the difference of two such readings over their time step
  (the servos' speed register is not used, it has never been checked).

Layout (39): gravity(3), gyro(3), q - STAND (10), qdot (10), last action (10),
speed command (1), sin/cos of the gait phase (2); with joints after the legs
(robot v13's neck pitch) q, qdot and last action grow by one each per joint
(3 * nu + 9); with `heading` (from
biped10_ref_v4 on) a 40th entry, the heading error integrated from the IMU;
with `tilt_tau` (from biped10_slow_v1 on) two more, the gravity's forward and
sideways components averaged over ~tilt_tau seconds.

The average is the policy's only memory. The circuit board is half the robot's
mass and its centre of mass is known to within a centimetre or two (the first
walk on the floor fell forward over it, 2026-10-08), and the IMU's "level" is
off by a few degrees after every remount. Both show up as a lean that persists
over the gait cycle, which one sample cannot tell from the rocking.
"""

from __future__ import annotations

import numpy as np

from ostrbot.gait import ReferenceGait

OBS_DIM = 39
GYRO_SCALE = 0.25
QVEL_SCALE = 0.05
CMD_SCALE = 5.0


def wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


class HeadingEstimator:
    """Heading from the IMU alone, the way the Mac can compute it.

    The firmware sends gravity and the gyro, not a yaw angle. The rate of turn
    about the vertical is the gyro's component along "up", and up in the trunk
    frame is -gravity, so heading is the integral of -g . w. Integrating the
    measured (biased, noisy) signals in simulation too keeps the policy honest
    about the drift: 0.02 rad/s of bias is ~11 deg in 10 s.

    Without it the v3 policies saw only the yaw *rate* and drifted 50-120 deg
    in 10 s, with no way to know they had turned.
    """

    def __init__(self):
        self.heading = 0.0

    def reset(self, heading: float = 0.0) -> None:
        self.heading = float(heading)

    def update(self, gravity, gyro, dt: float) -> float:
        rate = -float(np.dot(np.asarray(gravity), np.asarray(gyro)))
        self.heading = wrap_angle(self.heading + rate * dt)
        return self.heading


class WalkObservation:
    def __init__(self, default_q: np.ndarray, heading: bool = False, tilt_tau: float = 0.0,
                 clock: bool = True):
        self.default = np.asarray(default_q, dtype=np.float64)
        self.heading = bool(heading)
        # clock false: the gait-phase entries stay in the layout but read 0 (microduck's
        # policy has no clock; it picks its own step timing).
        self.clock = bool(clock)
        self.tilt_tau = float(tilt_tau)
        self.dim = 9 + 3 * len(self.default) + (1 if self.heading else 0) + (2 if self.tilt_tau > 0 else 0)
        self.prev_q: np.ndarray | None = None
        self.tilt: np.ndarray | None = None

    def reset(self, q_meas: np.ndarray) -> None:
        self.prev_q = np.asarray(q_meas, dtype=np.float64).copy()
        self.tilt = None  # starts at the first gravity reading

    def __call__(self, gravity: np.ndarray, gyro: np.ndarray, q_meas: np.ndarray, dt: float,
                 last_action: np.ndarray, cmd: float, phase: float,
                 heading: float = 0.0) -> np.ndarray:
        q_meas = np.asarray(q_meas, dtype=np.float64)
        if self.prev_q is None or dt <= 0.0:
            qdot = np.zeros_like(q_meas)
        else:
            qdot = (q_meas - self.prev_q) / dt
        self.prev_q = q_meas.copy()
        ph = 2.0 * np.pi * phase
        clock = [np.sin(ph), np.cos(ph)] if self.clock else [0.0, 0.0]
        parts = [
            gravity,
            np.asarray(gyro) * GYRO_SCALE,
            q_meas - self.default,
            qdot * QVEL_SCALE,
            last_action,
            [cmd * CMD_SCALE],
            clock,
        ]
        if self.heading:
            parts.append([heading])
        if self.tilt_tau > 0:
            g = np.asarray(gravity, dtype=np.float64)[:2]
            if self.tilt is None:
                self.tilt = g.copy()
            elif dt > 0.0:
                self.tilt += min(1.0, dt / self.tilt_tau) * (g - self.tilt)
            parts.append(self.tilt)
        return np.concatenate(parts).astype(np.float32)


class WalkAction:
    """Policy output in [-1, 1] -> joint targets: reference + filtered, scaled residual.

    The reference is read `lead` seconds ahead of the phase the target is for:
    the servo acts ~31 ms after the sample and then needs time to get there, so
    a reference fed on time arrives late -- the swing foot was still up when the
    clock said stance (biped10_ref_v2b).

    `stand`: a speed command of exactly 0 means stand, and the reference is the
    crouch pose instead of stepping in place (task.stand_prob, see stand_mode()).
    """

    def __init__(self, gait: ReferenceGait, scale: np.ndarray, alpha: float,
                 lo: np.ndarray, hi: np.ndarray, lead: float = 0.0, stand: bool = False):
        self.gait = gait
        self.lead_phase = float(lead) / gait.p.period
        self.scale = np.asarray(scale, dtype=np.float64)
        self.alpha = float(alpha)
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.stand = bool(stand)
        self.filtered = np.zeros(len(self.scale))

    def reset(self) -> None:
        self.filtered[:] = 0.0

    def __call__(self, action: np.ndarray, phase: float, cmd: float) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.filtered = self.alpha * a + (1.0 - self.alpha) * self.filtered
        if self.stand and cmd == 0.0:
            ref = self.gait.crouch
        else:
            ref = self.gait.joints(phase + self.lead_phase, cmd)
        return np.clip(ref + self.scale * self.filtered, self.lo, self.hi)


class FreeAction:
    """Policy output in [-1, 1] -> joint targets: a fixed pose + scaled action, no reference.

    microduck's walking policy (pollen-robotics/microduck_rl) works this way: targets
    are the stand pose plus up to 1 rad, unfiltered. Its servos are softer than ours
    and it puts the knee target 25-45 deg ahead of the knee to get the torque; a
    residual of 8.6 deg on a reference never lets ours do that (2026-10-18).
    """

    def __init__(self, default: np.ndarray, scale: np.ndarray, alpha: float,
                 lo: np.ndarray, hi: np.ndarray):
        self.default = np.asarray(default, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.alpha = float(alpha)
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.filtered = np.zeros(len(self.scale))

    def reset(self) -> None:
        self.filtered[:] = 0.0

    def __call__(self, action: np.ndarray, phase: float, cmd: float) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.filtered = self.alpha * a + (1.0 - self.alpha) * self.filtered
        return np.clip(self.default + self.scale * self.filtered, self.lo, self.hi)


def is_free(task: dict) -> bool:
    """`task.reference: false`: no reference gait, the policy acts around the crouch pose."""
    return task.get("reference", True) is False


def stand_mode(task: dict) -> bool:
    """`task.stand_prob` > 0: a speed command of exactly 0 means stand still (microduck's
    standing envs). The reference holds the crouch pose, nothing pays for lifting a foot,
    and the robot has to step only when a push leaves it no other way."""
    return float(task.get("stand_prob", 0.0)) > 0.0


def clock_holds(task: dict) -> bool:
    """`task.stand_clock: hold`: while standing the gait phase stops where it is, and runs
    on from there once the command is not 0. With it running, robot_v13_g1 stood with its
    feet down but every leg joint swaying 2-7 deg at the clock's 2.25 Hz (2026-11-01);
    microduck's policy has no clock at all."""
    return stand_mode(task) and task.get("stand_clock", "run") == "hold"


def default_pose(gait: ReferenceGait, task: dict) -> np.ndarray:
    """The pose observations are relative to (and a free policy acts around)."""
    return (gait.crouch if is_free(task) else gait.stand).copy()


def make_action(gait: ReferenceGait, task: dict, lo: np.ndarray, hi: np.ndarray):
    """The env's and the real-time loop's action map, built the same way from the config."""
    scale = leg_scale(task["action_scale"], gait.n_extra)
    if is_free(task):
        return FreeAction(gait.crouch, scale, task["action_filter_alpha"], lo, hi)
    return WalkAction(gait, scale, task["action_filter_alpha"], lo, hi, lead=task.get("ref_lead", 0.0),
                      stand=stand_mode(task))


def leg_scale(per_joint: list[float], n_extra: int = 0) -> np.ndarray:
    """Five per-leg-joint values -> both legs (left, then right); then one value per
    joint after the legs (ReferenceGait.extra), as is."""
    v = np.asarray(per_joint, dtype=np.float64)
    if v.shape != (5 + n_extra,):
        raise ValueError(f"needs {5 + n_extra} values: hip_yaw, hip_roll, hip_pitch, knee, ankle"
                         + (f", then {n_extra} for the joints after the legs" if n_extra else ""))
    return np.concatenate([v[:5], v[:5], v[5:]])


def quantise(q: np.ndarray, counts_per_rad: float) -> np.ndarray:
    """What the servo reports: whole counts, q = sign * (count - zero) / counts_per_rad."""
    return np.round(np.asarray(q) * counts_per_rad) / counts_per_rad
