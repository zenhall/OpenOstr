"""Foot lift on the robot against the sim, measured the same way (2026-11-06).

Each swing comes from the logged gait phase. Two measures from forward kinematics, the same on
both sides, each the swing sole's lowest point above the stance sole's:
- frame: over the stance sole's own plane, from the joints alone. True if the stance sole is flat.
- imu:   along world up, with the trunk at the IMU's roll/pitch. Sees a tilted stance sole, and
         the IMU's bias (98 mm between the feet: 1 deg of roll reads as 1.7 mm).
The sim also prints the true clearance, so these two can be judged. The sim walks the same policy
with the log's command ramp, on the plane, nominal plant, friction as given.

    .venv/bin/python scripts/foot_lift/lift_compare.py runs/biped_real/<log>.csv
        [--mu 1.5 2.5] [--t0 2] [--t1 8]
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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from fit_biped_servo import trunk_quat  # noqa: E402
from ostrbot.biped_io import tilt_deg  # noqa: E402
from ostrbot.gpu.model import gpu_model_dir  # noqa: E402
from ostrbot.walk_env import BipedRefWalkEnv  # noqa: E402
from ostrbot.walk_policy import Policy  # noqa: E402


def make_env(tag: str, encoder: str | None = None) -> BipedRefWalkEnv:
    cfg = json.loads((REPO / "runs/biped_walk" / tag / "meta.json").read_text())["config"]
    if encoder:
        cfg["actuator"]["backlash"]["encoder"] = encoder
    cfg["model_dir"] = str(gpu_model_dir(cfg["model_dir"], maxhullvert=0, floor="plane"))
    cfg["sim"].pop("terrain_half_size", None)
    cfg["task"]["push_vel"] = 0.0
    cfg["task"].pop("start_tilt", None)
    return BipedRefWalkEnv(cfg, randomize=False)


class Fk:
    def __init__(self, env: BipedRefWalkEnv):
        self.env = env
        self.d = mujoco.MjData(env.model)
        self.feet = [mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_foot", "right_foot")]
        env.reset(seed=0, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
        self.up = [env.data.xmat[b].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0]) for b in self.feet]

    def __call__(self, q: np.ndarray, roll: float, pitch: float, swing: int):
        """Clearance of foot `swing`: (over the stance sole's plane, along world up), the stance sole's (pitch, roll), deg."""
        env, d = self.env, self.d
        d.qpos[:] = env.model.qpos0
        d.qpos[env.qa] = q
        d.qpos[0:3] = (0, 0, 1.0)
        d.qpos[3:7] = trunk_quat(roll, pitch)
        mujoco.mj_kinematics(env.model, d)
        pts = [np.vstack([d.geom_xpos[g] + local @ d.geom_xmat[g].reshape(3, 3).T for g, local in foot]) for foot in env.sole_pts]
        st = 1 - swing
        n = d.xmat[self.feet[st]].reshape(3, 3) @ self.up[st]
        frame = (pts[swing] @ n).min() - (pts[st] @ n).min()
        world = pts[swing][:, 2].min() - pts[st][:, 2].min()
        return frame, world, np.degrees(np.arctan2(n[0], n[2])), np.degrees(np.arctan2(n[1], n[2]))


def swing_side(env: BipedRefWalkEnv, phase: np.ndarray) -> np.ndarray:
    """Per frame: the foot that should be in the air (0 left, 1 right), or -1 in double support."""
    s = np.array([env.gait.stance(float(u)) for u in phase])
    return np.where(s[:, 0] == 0, 0, np.where(s[:, 1] == 0, 1, -1))


def per_swing(side: np.ndarray, t: np.ndarray, t0: float, t1: float):
    out, i = [], 0
    while i < len(side):
        j = i
        while j + 1 < len(side) and side[j + 1] == side[i]:
            j += 1
        if side[i] >= 0 and t0 <= t[i] and t[j] < t1:
            out.append((int(side[i]), i, j + 1))
        i = j + 1
    return out


def report(name: str, env, fk: Fk, names, phase, Q, T, roll, pitch, t, t0, t1, true=None, extra=""):
    side = swing_side(env, phase)
    sw = per_swing(side, t, t0, t1)
    rows = []
    curve = {0: [], 1: []}
    for k, a, b in sw:
        m = np.array([fk(Q[i], roll[i], pitch[i], k) for i in range(a, b)])
        mt = np.array([fk(T[i], roll[i], pitch[i], k)[0] for i in range(a, b)])
        u = np.linspace(0, 1, b - a)
        curve[k].append(np.interp(np.linspace(0, 1, 9), u, 1000 * m[:, 0]))
        tp = 1000 * (true[a:b, k] - true[a:b, 1 - k]).max() if true is not None else np.nan
        up = next((i for i, h in enumerate(m[:, 0]) if h > 0.003), len(m))
        rows.append((k, 1000 * m[:, 0].max(), 1000 * m[:, 1].max(), 1000 * mt.max(), tp, up * 0.02,
                     np.degrees(roll[a:b]).mean(), m[:, 2].mean(), m[:, 3].mean()))
    r = np.array(rows)
    print(f"== {name}: {len(sw)} swings in {t1 - t0:.0f} s {extra}")
    print(f"   {'':6s} {'n':>3s} {'frame':>13s} {'imu':>13s} {'targets':>8s} {'true':>6s} {'lift-off':>8s} {'roll':>6s} {'stance sole p/r':>16s}")
    for k, lab in ((0, "left"), (1, "right")):
        x = r[r[:, 0] == k]
        print(f"   {lab:6s} {len(x):3d} {np.median(x[:, 1]):5.1f} ({np.percentile(x[:, 1], 10):4.1f}-{np.percentile(x[:, 1], 90):4.1f}) "
              f"{np.median(x[:, 2]):5.1f} ({np.percentile(x[:, 2], 10):4.1f}-{np.percentile(x[:, 2], 90):4.1f}) "
              f"{np.median(x[:, 3]):8.1f} {np.median(x[:, 4]):6.1f} {1000 * np.median(x[:, 5]):6.0f}ms {np.median(x[:, 6]):+6.1f} {np.median(x[:, 7]):+7.1f}/{np.median(x[:, 8]):+5.1f}")
    print("   height over the swing (frame, mm, start..end): " + " | ".join(
        ("L " if k == 0 else "R ") + " ".join(f"{v:4.1f}" for v in np.median(curve[k], axis=0)) for k in (0, 1)))
    w = (t >= t0) & (t < t1)
    print(f"   {'joint':16s} {'q range':>17s} {'tgt range':>17s} {'q/tgt':>6s} {'rms err':>8s}")
    for i, n in enumerate(names):
        q, g = np.degrees(Q[w, i]), np.degrees(T[w, i])
        a, b = np.percentile(q, [5, 95]), np.percentile(g, [5, 95])
        print(f"   {n:16s} {a[0]:+7.1f}..{a[1]:+7.1f} {b[0]:+7.1f}..{b[1]:+7.1f} {(a[1] - a[0]) / max(b[1] - b[0], 1e-6):6.2f} {np.sqrt(np.mean((q - g) ** 2)):8.1f}")


def sim_run(args):
    tag, which, cmd_t, mu, t_end = args
    env = make_env(tag)
    m = env.model
    pi = Policy(REPO / "runs/biped_walk" / tag, which)
    obs, _ = env.reset(seed=0, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    env.data.qvel[:] = 0
    if mu is not None:
        for foot in env.sole_pts:
            for g, _p in foot:
                m.geom_friction[g, 0] = mu
        m.geom_friction[env.floor, 0] = mu
    rows, fell = [], None
    for k in range(int(t_end / env.dt)):
        env.cmd = float(np.interp(k * env.dt, *cmd_t))
        obs, _, term, _, _ = env.step(pi(obs))
        rows.append((k * env.dt, env.phase, env._q_enc().copy(), env.target.copy(), *np.radians(tilt_deg(env._gravity_true())), env._sole_lowest().copy()))
        if term:
            fell = k * env.dt
            break
    keys = ("t", "phase", "Q", "T", "roll", "pitch", "true")
    out = {key: np.array([r[i] for r in rows]) for i, key in enumerate(keys)}
    out.update(mu=mu, fell=fell)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("--mu", type=float, nargs="*", default=[])
    p.add_argument("--t0", type=float, default=2.0)
    p.add_argument("--t1", type=float, default=8.0)
    a = p.parse_args()
    log = Path(a.log)
    meta = json.loads(log.with_suffix(".json").read_text())
    tag, which = Path(meta["policy_run"]).name, meta["which"]
    df = pd.read_csv(log)
    env = make_env(tag)
    fk = Fk(env)
    names = [env.model.actuator(i).name for i in range(env.model.nu)]
    t = df.t.to_numpy()
    Q = np.radians(np.stack([df["q_" + n] for n in names], 1))
    T = np.radians(np.stack([df["tgt_" + n] for n in names], 1))
    roll, pitch = np.radians(df.roll_deg.to_numpy()), np.radians(df.pitch_deg.to_numpy())
    w = (t >= a.t0) & (t < a.t1)
    report(f"ROBOT {log.name}", env, fk, names, df.phase.to_numpy(), Q, T, roll, pitch, t, a.t0, min(a.t1, t[-1]),
           extra=f"| mean roll {df.roll_deg[w].mean():+.1f}, pitch {df.pitch_deg[w].mean():+.1f}")
    cmd_t = (np.append(t, 60.0), np.append(df.cmd.to_numpy(), df.cmd.iloc[-1]))
    jobs = [(tag, which, cmd_t, None, a.t1 + 1)] + [(tag, which, cmd_t, mu, a.t1 + 1) for mu in a.mu]
    with ProcessPoolExecutor(len(jobs)) as ex:
        res = list(ex.map(sim_run, jobs))
    for r in res:
        w = (r["t"] >= a.t0) & (r["t"] < a.t1)
        lab = "nominal" if r["mu"] is None else f"mu {r['mu']}"
        report(f"SIM {lab}{' FELL %.1f s' % r['fell'] if r['fell'] is not None else ''}", env, fk, names, r["phase"], r["Q"], r["T"], r["roll"], r["pitch"], r["t"], a.t0, a.t1,
               true=r["true"], extra=f"| mean roll {np.degrees(r['roll'][w]).mean():+.1f}, pitch {np.degrees(r['pitch'][w]).mean():+.1f}")


if __name__ == "__main__":
    main()
