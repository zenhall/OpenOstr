"""Which difference from the sim makes the robot walk as it does? (2026-11-06)

One thing changed at a time on the nominal plant (plane floor), two tests each:
- closed loop: the policy walks with the log's speed, 9 s;
- open loop: the robot's logged targets, up to 4 s. Same targets, so what differs is the plant.
Printed with the same numbers from the robot's log: gait-locked trunk roll (amount, phase), how much
of the stance hip's motion reaches the trunk (gain, correlation; a flat sole and a rigid leg give
+1), the gyro above 5 Hz, the mean hip yaw per leg, and the foot lift (true clearance in sim; on the
robot from the joints and the IMU with its offset taken out).

"hold-down" pulls a sole to the floor while it is within 3 mm. The silicone has no suction: it is a
stand-in for whatever keeps the swing foot loaded on the robot, not a model of the pad.

    .venv/bin/python scripts/foot_lift/sim_variants.py runs/biped_real/<log>.csv [--only text] [--seconds 9]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lift_compare import REPO, Fk, make_env, swing_side  # noqa: E402

from ostrbot.biped_io import tilt_deg  # noqa: E402
from ostrbot.walk_policy import Policy  # noqa: E402

IMU_OFFSET = (-3.3, 2.7)    # roll, pitch (deg): what the IMU reads beyond the joints with both soles flat, 3 runs
VARIANTS = {
    "nominal": {},
    "mu 2": dict(mu=2.0),
    "mu 4": dict(mu=4.0),
    "mu 8": dict(mu=8.0),
    "mu 2, torsion+rolling": dict(mu=2.0, spin=(0.02, 0.01)),
    "mu 4, torsion+rolling": dict(mu=4.0, spin=(0.04, 0.02)),
    "mu 2, soft pad": dict(mu=2.0, solref=(0.05, 1.0)),
    "torque x0.7": dict(torque=0.7),
    "torque x0.5": dict(torque=0.5),
    "hip roll torque x0.5": dict(torque_j={"hip_roll": 0.5}),
    "kp x0.6": dict(kp=0.6),
    "kp x0.6, torque x0.7": dict(kp=0.6, torque=0.7),
    "mass x1.2": dict(mass=1.2),
    "mass x1.4": dict(mass=1.4),
    "mass x1.4, mu 2": dict(mass=1.4, mu=2.0),
    "mass x1.2, torque x0.7, mu 2": dict(mass=1.2, torque=0.7, mu=2.0),
    "mass x1.2, kp x0.6, torque x0.7, mu 2": dict(mass=1.2, kp=0.6, torque=0.7, mu=2.0),
    "servo all x0.8": dict(scale=0.8),
    "servo all x0.7": dict(scale=0.7),
    "servo all x0.6": dict(scale=0.6),
    "servo all x0.5": dict(scale=0.5),
    "servo all x0.7, mu 2": dict(scale=0.7, mu=2.0),
    "servo all x0.6, mu 2": dict(scale=0.6, mu=2.0),
    "servo all x0.7, mass x1.2": dict(scale=0.7, mass=1.2),
    "servo all x0.7, mass x1.2, mu 2": dict(scale=0.7, mass=1.2, mu=2.0),
    "463 g": dict(payload=0.0495),
    "463 g, stall x0.8": dict(payload=0.0495, stall=0.8),
    "463 g, stall x0.7": dict(payload=0.0495, stall=0.7),
    "463 g, stall x0.6": dict(payload=0.0495, stall=0.6),
    "463 g, stall x0.5": dict(payload=0.0495, stall=0.5),
    "463 g, stall x0.4": dict(payload=0.0495, stall=0.4),
    "463 g, COM left 8 mm": dict(payload=0.0495, com=(0.0, 0.008)),
    "463 g, COM left 15 mm": dict(payload=0.0495, com=(0.0, 0.015)),
    "463 g, COM right 8 mm": dict(payload=0.0495, com=(0.0, -0.008)),
    "463 g, COM right 15 mm": dict(payload=0.0495, com=(0.0, -0.015)),
    "463 g, COM forward 5 mm": dict(payload=0.0495, com=(0.005, 0.0)),
    "463 g, COM forward 10 mm": dict(payload=0.0495, com=(0.010, 0.0)),
    "463 g, COM back 5 mm": dict(payload=0.0495, com=(-0.005, 0.0)),
    "463 g, COM back 10 mm": dict(payload=0.0495, com=(-0.010, 0.0)),
    "cable on trunk 0.5 Nm/rad": dict(tether=0.5),
    "cable on trunk 1 Nm/rad": dict(tether=1.0),
    "cable on trunk 2 Nm/rad": dict(tether=2.0),
    "hip roll play 3 deg": dict(play={"hip_roll": 3.0}),
    "hold-down 2 N, mu 2 (stand-in)": dict(hold=2.0, mu=2.0),
}


def locked(phase: np.ndarray, x: np.ndarray):
    a = 2 * np.mean(x * np.exp(-2j * np.pi * phase))
    return abs(a), float(np.degrees(np.angle(a)))


def high_freq(g: np.ndarray, dt: float = 0.02) -> float:
    """RMS above 5 Hz, in g's units."""
    f = np.fft.rfftfreq(len(g), dt)
    return float(np.sqrt(2 * np.sum(np.abs(np.fft.rfft(g - g.mean()))[f > 5] ** 2)) / len(g))


def transmission(env, t, phase, roll_rate, hips):
    """Per swing side: the stance hip's rate against the trunk's roll rate, in single support."""
    side = swing_side(env, phase)
    smooth = lambda x: np.convolve(x, np.ones(3) / 3, "same")
    out = []
    for k in (0, 1):
        w = (side == k) & (t > 1.0)
        x, y = -smooth(np.gradient(hips[:, 1 - k], t))[w], smooth(roll_rate)[w]
        out.append((float(x @ y / (x @ x)), float(np.corrcoef(x, y)[0, 1])))
    return out


def peaks(env, t, phase, soles, t0):
    side, out, i = swing_side(env, phase), {0: [], 1: []}, 0
    while i < len(side):
        j = i
        while j + 1 < len(side) and side[j + 1] == side[i]:
            j += 1
        if side[i] >= 0 and t[i] >= t0:
            out[side[i]].append(1000 * (soles[i:j + 1, side[i]] - soles[i:j + 1, 1 - side[i]]).max())
        i = j + 1
    return [float(np.median(out[k])) if out[k] else float("nan") for k in (0, 1)]


def apply_variant(env, v: dict, names: list[str]) -> None:
    m, d = env.model, env.data
    if "kp" in v or "torque" in v or "torque_j" in v or "scale" in v or "stall" in v:
        # scale: kp, damping, torque, armature and friction together. A step test on a hanging
        # joint can't see it (the rotor dominates the link's inertia), only a load can.
        # stall: torque and damping together, kp and armature as fitted: the same stiffness at a
        # small load and the same no-load speed, less at stall (a gearbox losing more under load).
        a, st = float(v.get("scale", 1.0)), float(v.get("stall", 1.0))
        torque = np.full(m.nu, a * st * float(v.get("torque", 1.0)))
        for part, s in v.get("torque_j", {}).items():
            torque[[i for i, n in enumerate(names) if part in n]] *= s
        env._apply_plant(np.full(m.nu, a * float(v.get("kp", 1.0))), np.full(m.nu, a * st), a, a, torque)
    if "payload" in v:     # the robot weighs 463 g, the model 413.5 g: the rest on the trunk
        m.body_mass[env.payload_body] += v["payload"]
    if "com" in v:         # x forward, y left, m: the whole robot's centre of mass moved, by moving the trunk's
        welded = np.flatnonzero(m.body_weldid == m.body_weldid[env.trunk])
        shift = np.array([v["com"][0], v["com"][1], 0.0]) * m.body_mass.sum() / m.body_mass[welded].sum()
        for b in welded:   # the trunk body alone is 14.7 g of the 127.5 g welded to it
            m.body_ipos[b] += d.xmat[b].reshape(3, 3).T @ shift
    if "mass" in v:
        m.body_mass[:] = m.body_mass * v["mass"]
        m.body_inertia[:] = m.body_inertia * v["mass"]
    feet = [g for foot in env.sole_pts for g, _ in foot]
    if "mu" in v:
        m.geom_friction[feet, 0] = v["mu"]
        m.geom_friction[env.floor, 0] = v["mu"]
    if "spin" in v:
        m.geom_condim[feet] = 6
        m.geom_friction[feet, 1], m.geom_friction[feet, 2] = v["spin"]
    if "solref" in v:
        m.geom_solref[feet] = v["solref"]
        m.geom_solmix[feet] = 100.0
    for part, deg in v.get("play", {}).items():
        for i, n in enumerate(names):
            if part in n:
                m.jnt_range[env.jb[i]] = (-np.radians(deg), np.radians(deg))
    bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_foot", "right_foot")]
    force, k_t = v.get("hold", 0.0), v.get("tether", 0.0)
    if force or k_t:
        def passive(m_, d_):
            z = env._sole_lowest()
            for k, b in enumerate(bodies):
                if force and z[k] < 0.003:
                    f = -force * min(1.0, (0.003 - z[k]) / 0.003 * 2)
                    mujoco.mj_applyFT(m_, d_, np.array([0, 0, f]), np.zeros(3), d_.xipos[b], b, d_.qfrc_passive)
            if k_t:  # a restoring moment on the trunk's roll
                roll = np.radians(tilt_deg(env._gravity_true())[0])
                mujoco.mj_applyFT(m_, d_, np.zeros(3), np.array([-k_t * roll, 0, 0]), d_.xipos[env.trunk], env.trunk, d_.qfrc_passive)
        mujoco.set_mjcb_passive(passive)
    mujoco.mj_forward(m, d)


def closed(job):
    name, v, tag, which, vx, seconds = job
    env = make_env(tag)
    m = env.model
    names = [m.actuator(i).name for i in range(m.nu)]
    idx = [names.index(n) for n in ("left_hip_roll", "right_hip_roll", "left_hip_yaw", "right_hip_yaw")]
    pi = Policy(REPO / "runs/biped_walk" / tag, which)
    obs, _ = env.reset(seed=0, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    env.data.qvel[:] = 0
    apply_variant(env, v, names)
    rows, fell = [], None
    for k in range(int(seconds / env.dt)):
        env.cmd = min(vx, vx * k * env.dt / 2.0)
        obs, _, term, _, _ = env.step(pi(obs))
        _, gyro, q = env._measure()
        r, p = tilt_deg(env._gravity_true())
        rows.append((k * env.dt, env.phase, r, p, *np.degrees(q[idx]), *np.degrees(gyro), *env._sole_lowest()))
        if term:
            fell = k * env.dt
            break
    mujoco.set_mjcb_passive(None)
    a = np.array(rows)
    if a[-1, 0] < 3.0:
        return name, fell, None
    w = a[:, 0] >= 2
    return name, fell, dict(
        lock=locked(a[w, 1], a[w, 2]), gain=transmission(env, a[:, 0], a[:, 1], a[:, 8], a[:, 4:6]),
        hf=[high_freq(a[w, 8 + i] / 57.3) for i in range(3)], yaw=(a[w, 6].mean(), a[w, 7].mean()),
        lift=peaks(env, a[:, 0], a[:, 1], a[:, 11:13], 2.0))


def replay(job):
    name, v, tag, log = job
    df = pd.read_csv(log)
    env = make_env(tag)
    m = env.model
    names = [m.actuator(i).name for i in range(m.nu)]
    tgt = np.radians(np.stack([df["tgt_" + n] for n in names], 1))
    env.reset(seed=0, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    apply_variant(env, v, names)
    i = [0]
    env.act_map = lambda a, ph, cmd: tgt[i[0]]
    rows, fell = [], None
    for k in range(min(len(df), int(4 / env.dt))):
        i[0] = k
        env.cmd = float(df.cmd[k])
        _, _, term, _, _ = env.step(np.zeros(m.nu))
        rows.append(tilt_deg(env._gravity_true()))
        if term:
            fell = float(df.t[k])
            break
    mujoco.set_mjcb_passive(None)
    a = np.array(rows)
    n = len(a)
    w = df.t.to_numpy()[:n] >= 0.5
    if w.sum() < 25:
        return dict(fell=fell, lock=(float("nan"), float("nan")), rms=float("nan"))
    return dict(fell=fell, lock=locked(df.phase.to_numpy()[:n][w], a[w, 0] + IMU_OFFSET[0]),
                rms=float(np.sqrt(np.mean((a[w, 0] + IMU_OFFSET[0] - df.roll_deg.to_numpy()[:n][w]) ** 2))))


def robot_numbers(log: Path, env, fk: Fk, names: list[str]):
    d = pd.read_csv(log)
    t, ph = d.t.to_numpy(), d.phase.to_numpy()
    w = t >= 2
    Q = np.radians(np.stack([d["q_" + n] for n in names], 1))
    side, lift, i = swing_side(env, ph), {0: [], 1: []}, 0
    roll, pitch = np.radians(d.roll_deg - IMU_OFFSET[0]), np.radians(d.pitch_deg - IMU_OFFSET[1])
    while i < len(side):
        j = i
        while j + 1 < len(side) and side[j + 1] == side[i]:
            j += 1
        if side[i] >= 0 and t[i] >= 2:
            lift[side[i]].append(1000 * max(fk(Q[x], roll[x], pitch[x], side[i])[1] for x in range(i, j + 1)))
        i = j + 1
    w0 = (t >= 0.5) & (t < 4)
    return dict(lock=locked(ph[w], d.roll_deg.to_numpy()[w]), lock0=locked(ph[w0], d.roll_deg.to_numpy()[w0]),
                gain=transmission(env, t, ph, np.degrees(d.gyro_x.to_numpy()), d[["q_left_hip_roll", "q_right_hip_roll"]].to_numpy()),
                hf=[high_freq(d[c].to_numpy()[w]) for c in ("gyro_x", "gyro_y", "gyro_z")],
                yaw=(d.q_left_hip_yaw[w].mean(), d.q_right_hip_yaw[w].mean()), lift=[float(np.median(lift[k])) for k in (0, 1)])


def row(name, c, o=None):
    fell = ("%.1f" % c[1]) if c[1] is not None else "-"
    g = c[2]
    closed_part = (f"{g['lock'][0]:5.1f} {g['lock'][1]:+5.0f} {g['gain'][0][0]:+5.2f}/{g['gain'][1][0]:+5.2f} {g['gain'][0][1]:+5.2f}/{g['gain'][1][1]:+5.2f} "
                   f"{g['hf'][0]:4.2f}/{g['hf'][1]:4.2f}/{g['hf'][2]:4.2f} {g['yaw'][0]:+5.1f}/{g['yaw'][1]:+5.1f} {g['lift'][0]:5.1f}/{g['lift'][1]:5.1f}") if g else f"{'fell before 3 s':>58s}"
    open_part = ""
    if o is not None:
        open_part = f" | {('%.1f' % o['fell']) if o['fell'] else '-':>4s} {o['lock'][0]:5.1f} {o['lock'][1]:+5.0f} {o['rms']:5.1f}"
    print(f"{name:38s} {fell:>4s} {closed_part}{open_part}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("--seconds", type=float, default=9.0)
    p.add_argument("--only", default="")
    a = p.parse_args()
    log = Path(a.log)
    meta = json.loads(log.with_suffix(".json").read_text())
    tag, which, vx = Path(meta["policy_run"]).name, meta["which"], meta["vx"]
    env = make_env(tag)
    names = [env.model.actuator(i).name for i in range(env.model.nu)]
    r = robot_numbers(log, env, Fk(env), names)
    print(f"{'':38s} {'fell':>4s} {'lock':>5s} {'phase':>5s} {'hip->trunk gain':>11s} {'corr':>11s} {'gyro>5Hz x/y/z':>14s} {'hip yaw L/R':>11s} {'lift L/R':>11s} | open loop: fell lock phase rms roll")
    row(f"ROBOT {log.stem}", (None, None, r), dict(fell=None, lock=r["lock0"], rms=0.0))
    items = {k: v for k, v in VARIANTS.items() if a.only in k}
    with ProcessPoolExecutor(min(len(items), 10)) as ex:
        C = list(ex.map(closed, [(n, v, tag, which, vx, a.seconds) for n, v in items.items()]))
        O = list(ex.map(replay, [(n, v, tag, str(log)) for n, v in items.items()]))
    for c, o in zip(C, O):
        row(c[0], c, o)


if __name__ == "__main__":
    main()
