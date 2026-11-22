"""EM-2030 identification bench for BAM: the pendulum arm, the weights, the trajectories
and the servo's control law, without importing BAM.

The recorder (scripts/bam_bench/record_em3.py) runs in the repo's .venv, which has
pyserial but not BAM; the fit (scripts/bam_bench/bam_em2030.py) runs in the mjlab venv,
which has BAM. Everything both need lives here, as plain numpy.

The arm (2026-11-17, ~/Documents/3d/otr-bot/v2/bam-bang.stl): a flat bar from the horn
(x = 0, four M2 holes at +-3 mm and a 1.8 mm centre hole) to x = 170 mm, with three
cups of 32 mm inner diameter centred at x = 50, 100 and 150 mm. Printed, it weighs
37 g. The STL gives, scaled to 37 g, a centre of mass 97.2 mm from the shaft and an
inertia about the shaft of 4.27e-4 kg*m^2 if the infill were uniform; with all the mass
in the walls instead, 96.5 mm and 4.25e-4. The infill pattern does not matter at that
level, so the CAD numbers are used directly (a balance check on a pencil is enough to
catch a wrong print). The weights sit in the cups, 200 g directly, 100 g in a 7.69 g
sleeve, 50 g in a 6.74 g sleeve; each is taken as a solid cylinder filling the cup
(radius 16 mm) for its own inertia, a 5 % term at 50 mm and under 1 % beyond.

Unlike BAM's Pendulum (a uniform rod ending at the weight), the arm sticks out past the
weight and carries empty cups, so it has its own gravity term m_arm*g*r_arm and inertia
I_arm, written into every log as arm_mass, arm_com, arm_inertia.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np

G = 9.80665

# --- the arm ---------------------------------------------------------------------
ARM_MASS = 0.037            # kg, the printed arm, weighed by the user
ARM_COM = 0.0972            # m from the shaft (CAD, uniform; 0.0965 for walls only)
ARM_INERTIA = 4.27e-4       # kg*m^2 about the shaft (CAD scaled to 37 g; 4.25e-4 walls only)
ARM_CAD_PERIOD = 0.692      # s, small swings of the bare arm hung on a pin through its centre hole
CUP_RADIUS = 0.016          # m, the cups' inner radius
POSITIONS_MM = (50, 100, 150)

# --- the weights: nominal grams -> grams that sit in the cup (weight + sleeve) -----
SLEEVE_G = {50: 6.74, 100: 7.69, 200: 0.0}   # the heavy one is 200 g (user, 2026-11-17)

# --- the servo -----------------------------------------------------------------------
COUNT_DEG = 0.1             # register unit
LSB_DEG = 330.0 / 1024.0    # what it really resolves, position and goal (2026-11-10 sniff)
# Bus sniff, 2026-11-09, P 8000 D 600, all 11 joints: PWM % = 2.48 e[deg] - 0.028 v[deg/s],
# exactly 0 within one LSB of the goal. Per unit of P and D, as duty (fraction) per rad:
P_GAIN_PER_UNIT = 0.0248 * (180.0 / math.pi) / 8000.0     # 1.776e-4 duty / (P * rad)
D_GAIN_PER_UNIT = 0.00028 * (180.0 / math.pi) / 600.0     # 2.674e-5 duty / (D * rad/s)
FULL_SPEED_RAD = math.radians(900.0)                        # the target velocity the robot runs (9000 counts/s)


def weight_in_cup(nominal_g: float, measured_g: float | None = None) -> float:
    """kg sitting in the cup: the scale reading if given, else nominal + sleeve."""
    if measured_g is not None:
        return measured_g / 1000.0
    if nominal_g not in SLEEVE_G:
        raise ValueError(f"no sleeve known for a {nominal_g} g weight; give --weight-g measured")
    return (nominal_g + SLEEVE_G[nominal_g]) / 1000.0


@dataclass
class BenchLoad:
    """What hangs on the shaft for one set of logs. All SI."""
    name: str
    mass: float                 # kg in the cup (weight + sleeve), 0 for the bare arm
    length: float               # m, shaft to cup centre
    arm_mass: float = ARM_MASS
    arm_com: float = ARM_COM
    arm_inertia: float = ARM_INERTIA
    weight_inertia: float = 0.0  # about the weight's own centre

    @staticmethod
    def make(nominal_g: float, position_mm: float, measured_g: float | None = None,
             arm_mass: float = ARM_MASS, arm_com: float = ARM_COM,
             arm_inertia: float = ARM_INERTIA) -> "BenchLoad":
        if nominal_g <= 0:
            return BenchLoad("arm", 0.0, 0.0, arm_mass, arm_com, arm_inertia, 0.0)
        m = weight_in_cup(nominal_g, measured_g)
        return BenchLoad(f"w{int(nominal_g)}at{int(position_mm)}", m, position_mm / 1000.0,
                         arm_mass, arm_com, arm_inertia, 0.5 * m * CUP_RADIUS ** 2)

    def gravity_arm(self) -> float:
        """N*m per unit sin(q): the gravity torque at horizontal."""
        return G * (self.mass * self.length + self.arm_mass * self.arm_com)

    def inertia(self) -> float:
        return self.arm_inertia + self.mass * self.length ** 2 + self.weight_inertia

    def meta(self) -> dict:
        return asdict(self)


# Gravity torque at horizontal (N*m) and inertia for the combinations the arm takes:
def load_table() -> list[tuple[str, float, float]]:
    rows = [("arm", BenchLoad.make(0, 0))]
    for g_ in SLEEVE_G:
        for pos in POSITIONS_MM:
            rows.append((f"{g_} g @ {pos} mm", BenchLoad.make(g_, pos)))
    return [(n, b.gravity_arm(), b.inertia()) for n, b in rows]


# --- trajectories ----------------------------------------------------------------
# BAM's four (bam/trajectory.py, copied so the recorder needs no BAM; the fit's tests
# check they agree) plus two of ours. All last 6 s: bam.fit cuts every log of a batch
# to the shortest one. `amp` scales every angle, for the loads the servo cannot lift
# to 90 deg. Each returns (goal rad, torque on).

DURATION = 6.0


def _cubic(keyframes, t):
    if t < keyframes[0][0]:
        return keyframes[0][1]
    if t > keyframes[-1][0]:
        return keyframes[-1][1]
    for (t0, x0, v0), (t1, x1, v1) in zip(keyframes, keyframes[1:]):
        if t0 <= t <= t1:
            A = [[1, t0, t0 ** 2, t0 ** 3], [0, 1, 2 * t0, 3 * t0 ** 2],
                 [1, t1, t1 ** 2, t1 ** 3], [0, 1, 2 * t1, 3 * t1 ** 2]]
            w = np.linalg.solve(A, [x0, v0, x1, v1])
            return float(w[0] + w[1] * t + w[2] * t ** 2 + w[3] * t ** 3)


def lift_and_drop(t, amp=1.0):
    return amp * _cubic([[0.0, 0.0, 0.0], [2.0, -math.pi / 2, 0.0]], t), t < 2.0


def sin_time_square(t, amp=1.0):
    return amp * math.sin(t ** 2), True


def up_and_down(t, amp=1.0):
    return amp * _cubic([[0.0, 0.0, 0.0], [3.0, math.pi / 2, 0.0], [6.0, 0.8 * math.pi / 2, 0.0]], t), True


def sin_sin(t, amp=1.0):
    return amp * (math.sin(t) * math.pi / 2 + math.sin(5.0 * t) * 0.5 * math.sin(2.0 * t)), True


SLOW_START = 0.9            # rad: where the slow tests sit, under a large gravity load


def slow_ramp(t, amp=1.0, rate_dps=3.0):
    """Hold 0.5 s, climb at `rate_dps` for 2.5 s, come back for 2.5 s, hold: the
    Stribeck region (11-16: static/kinetic 1.6-2, the crossover between 3 and 15 deg/s)
    under the gravity load at SLOW_START."""
    r = math.radians(rate_dps)
    tt = min(max(t - 0.5, 0.0), 5.0)
    d = r * tt if tt <= 2.5 else r * (5.0 - tt)
    return amp * SLOW_START + d, True


def small_steps(t, amp=1.0):
    """Steps of 2 LSB (0.64 deg) every 0.5 s, six up and six down: the dead zone,
    breakaway and stick-slip at one load."""
    k = int(min(max(t, 0.0), DURATION - 1e-9) / 0.5)        # 0..11
    n = k if k <= 6 else 12 - k
    return amp * SLOW_START + n * math.radians(2 * LSB_DEG), True


TRAJECTORIES = {
    "lift_and_drop": lift_and_drop,
    "sin_time_square": sin_time_square,
    "up_and_down": up_and_down,
    "sin_sin": sin_sin,
    "slow_ramp_3": lambda t, amp=1.0: slow_ramp(t, amp, 3.0),
    "slow_ramp_12": lambda t, amp=1.0: slow_ramp(t, amp, 12.0),
    "small_steps": small_steps,
}
DEFAULT_TRAJECTORIES = ("lift_and_drop", "sin_time_square", "up_and_down", "sin_sin",
                        "slow_ramp_3", "slow_ramp_12", "small_steps")
# (P, D): robot P 8000 and 16000 with D 600, plus P 4000 for the hold-out, plus D 0 to
# separate the D term from viscous friction.
DEFAULT_GAINS = ((4000, 600), (8000, 600), (16000, 600), (8000, 0))
# With a weight on, the clutch slipped (2026-11-17): sin_time_square's fast reversals,
# and P 16000 or D 0 ringing with 1.7e-3 kg*m^2 (25-58 deg overshoot, ~1 N*m through the
# clutch); P 16000 on 50 g @ 150 mm set it off again even on up_and_down. The robot's
# walking hardly ever slips it, so the bench stays in that regime: with a weight on, only
# the robot's P 8000 D 600 and the validation P 4000 D 600, and no sin_time_square. P 16000
# and D 0 come from the bare arm and 200 g @ 50 mm (the low-inertia loads).
LOADED_TRAJECTORIES = ("lift_and_drop", "up_and_down", "sin_sin", "slow_ramp_3", "slow_ramp_12", "small_steps")
LOW_INERTIA = 1.0e-3        # kg*m^2: up to here (bare arm 4.3e-4, 200 g @ 50 mm 9.5e-4) all gains ran clean


def plan_trajectories(load: "BenchLoad", kp: float, kd: float) -> tuple[str, ...]:
    """Trajectories to run at these gains; () = skip the gains for this load."""
    if load.mass <= 0:
        return DEFAULT_TRAJECTORIES
    if load.inertia() > LOW_INERTIA and (kp > 8000 or kd == 0):
        return ()
    return LOADED_TRAJECTORIES


def trajectory_reach(name: str, amp: float = 1.0) -> tuple[float, float]:
    """(min, max) goal in rad over the trajectory."""
    f = TRAJECTORIES[name]
    qs = [f(t, amp)[0] for t in np.linspace(0.0, DURATION, 601)]
    return min(qs), max(qs)


def goal_torque_peak(name: str, load: "BenchLoad", amp: float = 1.0, dt: float = 0.002) -> float:
    """Peak output torque the goal itself asks for, I*|q''| + gravity, over the samples
    with torque on (N*m). The goal is smoothed twice over 40 ms first, so steps and
    kinks count as the servo can follow them, not as infinite acceleration. The servo
    lags and saturates, so this is a guide, not a bound."""
    f = TRAJECTORIES[name]
    ts = np.arange(0.0, DURATION + dt / 2, dt)
    q = np.array([f(t, amp)[0] for t in ts])
    on = np.array([f(t, amp)[1] for t in ts])
    n = max(1, int(round(0.04 / dt)))
    for _ in range(2):
        q = np.convolve(np.pad(q, (n // 2, n - 1 - n // 2), mode="edge"), np.ones(n) / n, mode="valid")
    qdd = np.gradient(np.gradient(q, dt), dt)
    tau = load.inertia() * np.abs(qdd) + load.gravity_arm() * np.abs(np.sin(q))
    return float(tau[on].max())


def amp_for_torque(name: str, load: "BenchLoad", tau_max: float, amp: float = 1.0) -> float:
    """Largest amplitude <= amp whose goal_torque_peak stays under tau_max (2 % steps)."""
    if tau_max <= 0 or goal_torque_peak(name, load, amp) <= tau_max:
        return amp
    lo, hi = 0.0, amp
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if goal_torque_peak(name, load, mid) <= tau_max else (lo, mid)
    return max(0.05, math.floor(lo * 50) / 50)


# --- the control law, numpy ----------------------------------------------------------

def quantize_error(goal, q, zero_count):
    """Position error as the servo sees it: goal and position on the 10-bit grid
    (origin at register count 0), nothing within one LSB. rad in, rad out."""
    lsb = math.radians(LSB_DEG)
    z = zero_count * math.radians(COUNT_DEG)
    k = np.round((goal + z) / lsb) - np.round((q + z) / lsb)
    return np.where(np.abs(k) <= 1, 0.0, k * lsb)


def duty(goal, q, dq, kp, kd, zero_count, p_ratio=1.0, d_ratio=1.0, max_pwm=1.0):
    e = quantize_error(goal, q, zero_count)
    u = P_GAIN_PER_UNIT * p_ratio * kp * e - D_GAIN_PER_UNIT * d_ratio * kd * dq
    return np.clip(u, -max_pwm, max_pwm)

