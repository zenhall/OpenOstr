"""EM-2030 actuator and the arm testbench for BAM (needs the mjlab venv, where bam is).

    from ostrbot import bam_em2030
    bam_em2030.register()          # adds "em2030" to bam.actuators.actuators

after which bam's load_model, Simulator and plot work on our logs and params. The
logs are the recorder's (scripts/bam_bench/record_em3.py) after bam.process.

Control law (ostrbot/em3_bench.py): duty = 1.776e-4 * P * e - 2.674e-5 * D * dq, with e
on the 10-bit grid and 0 within one LSB, as read off the bus on 2026-11-09 at P 8000
D 600. Whether it scales with P and D is what the bench's PWM column checks
(scripts/bam_bench/check_logs.py); p_ratio and d_ratio are fixed in the fit (1 unless
set from that check), since p_ratio and kt/R only appear as a product below saturation.
The servo's own target moves at most 900 deg/s (target velocity 9000, acc 0, as on the
robot): max_velocity, free. Then the DC motor: tau = kt (V duty - kt dq) / R, and the
current cap REG_TARGET_CURRENT as BAM models it (a duty window).
"""

from __future__ import annotations

import numpy as np
from bam.actuator import VoltageControlledActuator
from bam.parameter import Parameter
from bam.testbench import Testbench

from ostrbot import em3_bench as eb

NAME = "em2030"


class ArmBench(Testbench):
    """Arm with its own mass, COM and inertia, plus a weight in one cup (bam's
    Pendulum assumes a uniform rod ending at the weight). Works on batches: every
    log field is then an array."""

    def __init__(self, log: dict):
        self.mass = np.asarray(log["mass"], dtype=float)
        self.length = np.asarray(log["length"], dtype=float)
        self.arm_mass = np.asarray(log["arm_mass"], dtype=float)
        self.arm_com = np.asarray(log["arm_com"], dtype=float)
        self.inertia = (np.asarray(log["arm_inertia"], dtype=float) + self.mass * self.length ** 2
                        + np.asarray(log["weight_inertia"], dtype=float))

    def compute_mass(self, q, dq):
        return self.inertia

    def compute_bias(self, q, dq):
        return -eb.G * (self.mass * self.length + self.arm_mass * self.arm_com) * np.sin(q)


class EM2030Actuator(VoltageControlledActuator):
    """Energize Lab EM-2030 at 7-8 V, velocity-position mode, acc 0."""

    def __init__(self, testbench_class=ArmBench):
        super().__init__(testbench_class, vin=7.4, kp=8000, error_gain=eb.P_GAIN_PER_UNIT, max_pwm=1.0)
        self.kd = 600.0
        self.zero_count = 1500.0
        self.q_target_smooth = 0.0

    def initialize(self):
        # kt [N*m/A], R [ohm]: 11-10 slow sweeps gave ~4.8 mN*m per % PWM at ~7 V, i.e.
        # kt/R ~ 0.065 N*m/V; no-load ~720 deg/s at 7.4 V puts kt near 0.55.
        self.model.kt = Parameter(0.55, 0.05, 3.0)
        self.model.R = Parameter(8.0, 0.5, 40.0)
        self.model.armature = Parameter(5e-4, 1e-5, 5e-3)
        # Fixed by default: p_ratio only scales the duty, so against kt/R it is free only
        # where the duty saturates. check_logs.py measures both from the PWM register;
        # pass them with --set, free them with --free.
        self.model.p_ratio = Parameter(1.0, 0.6, 1.6, optimize=False)
        self.model.d_ratio = Parameter(1.0, 0.0, 3.0, optimize=False)
        self.model.max_velocity = Parameter(eb.FULL_SPEED_RAD, 3.0, 40.0)

    def get_extra_inertia(self) -> float:
        return self.model.armature.value

    def load_log(self, log: dict):
        super().load_log(log)                   # testbench, kp, vin
        self.kd = np.asarray(log.get("kd", 600.0), dtype=float)
        self.zero_count = np.asarray(log.get("zero_count", 1500.0), dtype=float)
        cap = np.asarray(log.get("target_current_ma", 0.0), dtype=float)
        self.max_current = None if np.all(cap <= 0) else cap / 1000.0
        self.q_target_smooth = np.array(log["entries"][0]["goal_position"], dtype=float)

    def compute_control(self, q_target, q, dq, dt):
        v = self.model.max_velocity.value * dt
        self.q_target_smooth = np.clip(q_target, self.q_target_smooth - v, self.q_target_smooth + v)
        e = eb.quantize_error(self.q_target_smooth, q, self.zero_count)
        u = (eb.P_GAIN_PER_UNIT * self.model.p_ratio.value * self.kp * e
             - eb.D_GAIN_PER_UNIT * self.model.d_ratio.value * self.kd * dq)
        if self.max_current is not None:
            kt, R = self.model.kt.value, self.model.R.value
            span = R * self.max_current / self.vin
            centre = kt * dq / self.vin
            u = np.clip(u, centre - span, centre + span)
        return self.vin * np.clip(u, -self.max_pwm, self.max_pwm)

    def to_mujoco(self):
        kt, R = self.model.kt.value, self.model.R.value
        kp = eb.P_GAIN_PER_UNIT * self.model.p_ratio.value * self.kp * self.vin * kt / R
        print(f"  at P {self.kp}, D {self.kd}, {self.vin} V:")
        print(f"  forcerange   {self.vin * kt / R:.4f} N*m (stall)")
        print(f"  armature     {self.model.armature.value:.3e} kg*m^2")
        print(f"  kp           {kp:.4f} N*m/rad")
        d = self.model.friction_viscous.value + kt ** 2 / R \
            + eb.D_GAIN_PER_UNIT * self.model.d_ratio.value * self.kd * self.vin * kt / R
        print(f"  damping      {d:.4f} N*m*s/rad (viscous + back-EMF + D)")
        print(f"  frictionloss {self.model.friction_base.value:.4f} N*m (base only; M6 adds load terms)")


def register() -> None:
    from bam.actuators import actuators
    actuators[NAME] = lambda: EM2030Actuator(ArmBench)
