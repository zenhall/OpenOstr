"""The RL training's servo model (configs/robot_v14_md_p8000.yaml, the "measured" plant of md_v14_m3/s2/w1/x1)
against the bench logs, through BAM's own integrator so it compares with the M1/M6 fits on equal terms.

Training actuator (ostrbot/walk_env.py, scripts/md_ft/v14_servo.py): torque = clip(kp x count error, +-torque_limit),
the error on the 10-bit grid and 0 within one count; joint damping, armature, frictionloss (Coulomb), optional
actuator.stribeck. kp is given at P 8000 and scaled with P here (the PWM law scales with P, check_logs). The damping
includes the servo's D at D 600, so D 0 logs are shown apart. Not modelled here: the gears' 4 deg spring
(actuator.backlash) and the command delay (the bench's goal goes straight to the servo).

    .venv-train/bin/python scripts/bam_bench/compare_train_model.py --dir runs/bam_em3/id35 \
        --params runs/bam_em3/id35/params/m1_on.json runs/bam_em3/id35/params/m6_on.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bam_em2030 as b                                   # noqa: E402  (registers em2030, loads logs)
from bam.actuator import Actuator                       # noqa: E402
from bam.model import models                            # noqa: E402
from bam.parameter import Parameter                     # noqa: E402
from bam import simulate                                # noqa: E402

from ostrbot import bam_em2030 as act                   # noqa: E402
from ostrbot import em3_bench as eb                     # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class TrainServo(Actuator):
    def __init__(self, kp, torque_limit, armature):
        super().__init__(act.ArmBench)
        self.kp8000, self.tl, self.arm = kp, torque_limit, armature

    def initialize(self):
        self.model.kt = Parameter(1.0, 0.0, 2.0, optimize=False)
        self.model.R = Parameter(1.0, 0.0, 2.0, optimize=False)

    def load_log(self, log):
        super().load_log(log)
        self.kp = self.kp8000 * np.asarray(log["kp"], dtype=float) / 8000.0
        self.zero = np.asarray(log.get("zero_count", 1500.0), dtype=float)

    def compute_control(self, q_target, q, dq, dt):
        return np.clip(self.kp * eb.quantize_error(q_target, q, self.zero), -self.tl, self.tl)

    def compute_torque(self, control, torque_enable, q, dq):
        return (0.0 if control is None else control) * np.asarray(torque_enable, dtype=float)

    def get_extra_inertia(self):
        return self.arm


def train_model(p: dict, stribeck: dict | None = None):
    m = models["m1"]()
    m.set_actuator(TrainServo(p["kp"], p["torque_limit"], p["armature"]))
    m.q_offset.value = 0.0
    m.friction_base.value = p["frictionloss"]
    m.friction_viscous.value = p["damping"]
    if stribeck:
        s, f0 = stribeck, p["frictionloss"]

        def frictions(motor_torque, external_torque, dtheta):
            w = np.abs(dtheta) / s["omega"]
            return f0 * (s["kinetic"] + (s["static"] - s["kinetic"]) * np.exp(-w ** s["alpha"])), p["damping"]
        m.compute_frictions = frictions
    return m


def errors(model, logs) -> np.ndarray:
    out = []
    for log in logs.logs:
        q, _, _ = simulate.Simulator(model).rollout_log(log, simulate_control=True)
        ref = np.array([e["position"] for e in log["entries"]])
        on = np.array([e["torque_enable"] for e in log["entries"]], dtype=bool)
        out.append(np.degrees(np.mean(np.abs(np.array(q) - ref)[on])))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/robot_v14_md_p8000.yaml"))
    ap.add_argument("--params", nargs="*", default=[])
    args = ap.parse_args()

    a = yaml.safe_load(Path(args.config).read_text())["actuator"]
    base = {k: float(a[k]) for k in ("kp", "damping", "armature", "frictionloss", "torque_limit")}
    variants = {"train_base": train_model(base)}
    for j, o in a.get("joints", {}).items():
        variants[f"train_{j}"] = train_model(base | {k: float(v) for k, v in o.items() if k in base})
    knee = base | {k: float(v) for k, v in a["joints"]["knee"].items() if k in base}
    variants["train_knee+strib"] = train_model(knee, {"static": 1.15, "kinetic": 0.7, "omega": 0.1, "alpha": 8.0})
    for pf in args.params:
        variants[Path(pf).stem] = b.load_model(pf)

    logs = b.load_logs(Path(args.dir), None)
    names = [Path(f).name for f in logs.json_files]
    rows = {k: errors(m, logs) for k, m in variants.items()}

    def tag(n, kind):
        parts = n.split("_")
        if kind == "pd":
            return f"{parts[1]} {parts[2]}"
        if kind == "load":
            return parts[0]
        return next(t for t in eb.TRAJECTORIES if f"_{t}_" in n) if hasattr(eb, "TRAJECTORIES") else \
            "_".join(parts[3:-2])

    keys = list(rows)
    w = max(len(k) for k in keys) + 1
    print("上力矩样本的平均位置误差（°），训练模型的 kp 按 P/8000 缩放")
    print(f"{'':22s}" + "".join(f"{k:>{w}s}" for k in keys))
    print(f"{'全部':22s}" + "".join(f"{rows[k].mean():{w}.2f}" for k in keys))
    for kind in ("pd", "load", "traj"):
        groups = sorted({tag(n, kind) for n in names})
        for g in groups:
            sel = np.array([tag(n, kind) == g for n in names])
            print(f"{g[:22]:22s}" + "".join(f"{rows[k][sel].mean():{w}.2f}" for k in keys))
        print()


if __name__ == "__main__":
    main()
