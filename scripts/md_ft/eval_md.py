#!/usr/bin/env python3
"""A fine-tuned policy (policy_<iter>.npz) against the numbers of docs/results/2026-11-07-microduck-finetune.md, on the CPU env
with the fitted servos and 2 ms physics, not the training env. All simulation.

  walk    command by command, no kicks: falls, speed, flights, lift, double support, trunk rates, torque at the limit
  kick    0.3/0.4/0.5 m/s kicks fore-aft and sideways, standing and walking: falls; the landing law foot - CoM = a v + c cmd + b
  real    the conditions that reproduce the robot (v14 doc 7.3: 463 g, mu 2, x0.85, gyro 1, hip roll +-3 + structure k 2, others +-b;
          also hip roll and others +-1, the gears' play the user measured; the config's actuator.backlash.encoder says which side of
          the sensor the play is): 30 s from three start offsets, seconds to the fall
  stand   command 0 in those conditions, with more delay, kp x0.7 / x1.4 and a softer or stiffer structure: gyro rms, the roll rate's
          peak frequency, falls. On the robot md_v14_k's standing oscillated at 6.6 Hz and fell in 1.3 s (gyro rms 2.8 / 1.5 / 2.2 rad/s)
  side    side speed at lift-off and CoP margin, as scripts/foot_lift/side_shift.py

    .venv/bin/python scripts/md_ft/eval_md.py POLICY.npz [walk] [kick] [real] [stand] [side] [--kp-scale X] [--jobs N]
    alpha_walking itself: POLICY = "alpha" (warm_start's arrays, no training).

The CPU env is the config the policy file names (its meta "config"); the ones of 2026-11-07 name none and get configs/robot_v14_md.yaml.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")     # one numpy thread per worker: with several the small MLP takes 10x as long
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "md_ft"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "foot_lift"))
ALPHA = REPO / "models" / "microduck_policies" / "alpha_walking.onnx"
DIRS = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}
PARTS = ("hip_yaw", "hip_pitch", "knee", "ankle", "neck")


OLD_CONFIG = "configs/robot_v14_md.yaml"


def base_cfg(plant=1.0, play: bool = False) -> dict:
    """plant: kp_scale, or (kp_scale, config path), or (kp_scale, config path, default pose): the policy's meta "default_pose",
    which the CPU env then acts around (task.default_pose) instead of its gait's crouch."""
    from ostrbot.gpu.model import gpu_model_dir
    kp_scale, config, *pose = plant if isinstance(plant, tuple) else (plant, OLD_CONFIG)
    cfg = yaml.safe_load((REPO / config).read_text())
    if pose and pose[0] is not None:
        cfg["task"]["default_pose"] = [float(x) for x in pose[0]]
    cfg["model_dir"] = str(gpu_model_dir(cfg["model_dir"], maxhullvert=0, floor="plane"))
    cfg["task"]["push_vel"] = 0.0
    cfg["actuator"]["kp"] *= kp_scale
    for j in cfg["actuator"]["joints"].values():
        j["kp"] *= kp_scale
    if not play:
        cfg["actuator"].pop("backlash", None)
        cfg["actuator"].pop("structure", None)
        cfg["randomize"].pop("backlash_deg", None)
        cfg["randomize"].pop("backlash_deg_joints", None)
    return cfg


def robot_conditions(real: dict, plant) -> dict:
    """sim_flex.REAL for this config: one with body.measured already has the robot's mass and centre of mass."""
    if not base_cfg(plant, play=True)["body"].get("measured"):
        return dict(real)
    return {k: v for k, v in real.items() if k not in ("payload", "com")}


def load_policy(path: str):
    from ostrbot.md_policy import MdPolicy
    import warm_start
    if path == "alpha":
        pol = MdPolicy.__new__(MdPolicy)
        a = warm_start.actor_arrays(ALPHA)
        pol.meta = {}
        pol.mean, pol.std = a["obs_normalizer._mean"].ravel(), a["obs_normalizer._std"].ravel()
        pol.layers = [(a[f"mlp.{k}.weight"], a[f"mlp.{k}.bias"]) for k in (0, 2, 4, 6)]
        return pol
    return MdPolicy(Path(path))


class Runner:
    """The policy in BipedRefWalkEnv, with its observation built the way ostrbot.md_policy does on the robot."""

    def __init__(self, env, policy, gyro_sigma: float = 0.0, seed: int = 0):
        self.env, self.policy = env, policy
        self.rng = np.random.default_rng(seed)
        self.gyro_sigma = gyro_sigma
        pose = getattr(policy, "meta", {}).get("default_pose")
        if pose is not None and not np.allclose(env.default, pose, atol=1e-3):
            raise ValueError(f"the env acts around {np.round(env.default, 3)}, the policy around {np.round(pose, 3)}: "
                             "give the CPU env the policy's pose (cfg task.default_pose, base_cfg's plant tuple)")
        env.push_at = -1
        env.cmd_switch = None
        _, _, q = env._measure()
        self.q_prev = q.copy()
        self.last = np.zeros(env.nu)

    def step(self, cmd: np.ndarray):
        env = self.env
        g, gyro, q = env._measure()
        if self.gyro_sigma:
            gyro = gyro + self.rng.normal(0.0, self.gyro_sigma, 3)
        obs = np.concatenate([gyro, g, q - env.default, (q - self.q_prev) / env.dt, self.last, cmd])
        self.q_prev = q.copy()
        a = np.asarray(self.policy(obs), dtype=np.float64)
        self.last = a
        env.cmd = float(np.hypot(cmd[0], cmd[1]))
        # env.step clips actions to +-1 because its FreeAction does; scale them through instead
        env.act_map.scale = np.maximum(1.0, np.abs(a))
        return env.step(a / env.act_map.scale)


def tilt_of(env) -> float:
    g = env._gravity_true()
    return float(np.degrees(np.arccos(np.clip(-g[2], -1.0, 1.0))))


def make_env(kp_scale: float):
    from ostrbot.walk_env import BipedRefWalkEnv
    env = BipedRefWalkEnv(base_cfg(kp_scale), randomize=False)
    env.reset(seed=1, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    return env


def job_walk(j):
    path, kp, cmd, off = j
    env = make_env(kp)
    run = Runner(env, load_policy(path), seed=int(off * 100))
    n = int((8.0 + off) / env.dt)
    air, lift, rates, vx, dbl, sat, yaw = [], [], [], [], [], [], []
    fell = None
    for k in range(n):
        _, _, _, _, info = run.step(np.array(cmd))
        if k * env.dt > 2.0:
            rates.append(env.gyro_mean.copy())
            yaw.append(float(env.data.qvel[5]))
            R = env.data.xmat[env.trunk].reshape(3, 3)
            vx.append(R[:2, :2].T @ env.data.qvel[:2])
            dbl.append(info["contact"].sum() == 2)
            sat.append(info["sat"])
            for f in (0, 1):
                if info["flight_air"][f] >= 0.04:
                    air.append(float(info["flight_air"][f]))
                    lift.append(float(info["flight_peak"][f]) * 1000)
        if tilt_of(env) > 45.0:
            fell = (k + 1) * env.dt
            break
    return dict(cmd=cmd, off=off, fell=fell, air=air, lift=lift, rate=np.sqrt(np.mean(np.square(rates), axis=0)).tolist() if rates else None,
                v=np.mean(vx, axis=0).tolist() if vx else None, yaw=float(np.degrees(np.mean(yaw))) if yaw else None, dbl=float(np.mean(dbl)) if dbl else None, sat=float(np.mean(sat)) if sat else None)


def job_kick(j):
    path, kp, cmd, mag, dn, off = j
    env = make_env(kp)
    run = Runner(env, load_policy(path))
    t_ev = 3.0 + off
    k_ev = int(round(t_ev / env.dt))
    fell, lands, com = False, [], []
    for k in range(k_ev + int(3.0 / env.dt)):
        if k == k_ev and mag:
            dx, dy = DIRS[dn]
            env.data.qvel[0] += mag * dx
            env.data.qvel[1] += mag * dy
        com.append(env.data.subtree_com[env.trunk][:2].copy())
        _, _, _, _, info = run.step(np.array([cmd, 0.0, 0.0]))
        for f in (0, 1):
            if info["flight_air"][f] >= 0.05:
                t = (k + 1) * env.dt
                h = np.array(com)
                i = len(h) - 1
                lands.append((t - t_ev, float(((h[i] - h[max(i - 2, 0)]) / (2 * env.dt))[0]),
                              float(env.data.site_xpos[env.foot_sites[f]][0] - env.data.subtree_com[env.trunk][0]), float(info["flight_air"][f])))
        if tilt_of(env) > 40.0:
            fell = True
            break
    return dict(cmd=cmd, kick=mag, dir=dn, off=off, fell=fell, lands=lands)


def job_real(j):
    argv, sys.argv = sys.argv, sys.argv[:1]
    import lift_compare
    import sim_flex as sf
    from sim_variants import apply_variant
    from ostrbot.biped_io import tilt_deg
    from ostrbot.walk_env import BipedRefWalkEnv
    sys.argv = argv
    path, kp, hip, b, cmd, off, seconds = j

    def mk(tag, encoder=None):
        return BipedRefWalkEnv(base_cfg(kp, play=True), randomize=False)
    lift_compare.make_env = mk
    v = dict(robot_conditions(sf.REAL, kp), play={"hip_roll": hip, **{p: b for p in PARTS}}, passive=dict(hip_flex=2.0))
    env = sf.make(v)
    names = [env.model.actuator(i).name for i in range(env.model.nu)]
    env.reset(seed=0, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    env.data.qvel[:] = 0
    apply_variant(env, v, names)
    run = Runner(env, load_policy(path), gyro_sigma=float(v["gyro"]), seed=int(off * 1000) + 1)
    air, lift, fell, tilt, yaw, vx = [], [], None, (0.0, 0.0), [], []
    for k in range(int(seconds / env.dt)):
        t = k * env.dt
        c = cmd * min(1.0, max(0.0, t - off) / 2.0)
        _, _, _, _, info = run.step(np.array([c, 0.0, 0.0]))
        if t > 3.0:
            yaw.append(float(env.data.qvel[5]))
            R = env.data.xmat[env.trunk].reshape(3, 3)
            vx.append(float((R[:2, :2].T @ env.data.qvel[:2])[0]))
        for f in (0, 1):
            if t > 2.0 and info["flight_air"][f] >= 0.04:
                air.append(float(info["flight_air"][f]))
                lift.append(float(info["flight_peak"][f]) * 1000)
        if tilt_of(env) > 45.0:
            fell = (k + 1) * env.dt
            tilt = tilt_deg(env._gravity_true())
            break
    return dict(hip=hip, b=b, cmd=cmd, off=off, fell=fell, tilt=tilt, air=air, lift=lift, yaw=float(np.degrees(np.mean(yaw))) if yaw else 0.0,
                vx=float(np.mean(vx)) if vx else 0.0)


STAND_CASES = (("nominal", {}), ("+10 ms", {"delay": 0.010}), ("+20 ms", {"delay": 0.020}), ("+40 ms", {"delay": 0.040}), ("kp x0.7", {"kp": 0.7}), ("kp x1.4", {"kp": 1.4}),
               ("structure k 1", {"flex": 1.0}), ("structure k 4", {"flex": 4.0}), ("no structure spring", {"flex": None}), ("no play, no spring", {"flex": None, "bare": True}))


def job_stand(j):
    """Command 0 for 8 s in the robot's conditions: does it stand still or wind itself up?"""
    argv, sys.argv = sys.argv, sys.argv[:1]
    import lift_compare
    import sim_flex as sf
    from sim_variants import apply_variant
    from ostrbot.walk_env import BipedRefWalkEnv
    sys.argv = argv
    path, plant, name, hip, other, over, seed = j

    def mk(tag, encoder=None):
        return BipedRefWalkEnv(base_cfg(plant, play=not over.get("bare")), randomize=False)
    lift_compare.make_env = mk
    flex = over.get("flex", 2.0)
    v = dict(robot_conditions(sf.REAL, plant), play={"hip_roll": hip, **{p: other for p in PARTS}})
    if over.get("bare"):
        v["play"] = {}
    if flex is not None:
        v["passive"] = dict(hip_flex=flex)
    if "kp" in over:
        v["kp"] = over["kp"]
    env = sf.make(v)
    names = [env.model.actuator(i).name for i in range(env.model.nu)]
    env.reset(seed=seed, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    env.data.qvel[:] = 0
    apply_variant(env, v, names)
    env.delay += float(over.get("delay", 0.0))
    run = Runner(env, load_policy(path), gyro_sigma=float(v["gyro"]), seed=seed + 11)
    gz, acts, fell = [], [], None
    for k in range(int(8.0 / env.dt)):
        run.step(np.zeros(3))
        gz.append(env.gyro_mean.copy())
        acts.append(run.last.copy())
        if tilt_of(env) > 45.0:
            fell = (k + 1) * env.dt
            break
    G = np.array(gz[int(1.0 / env.dt):]) if len(gz) > 2.0 / env.dt else np.array(gz)
    f = np.fft.rfftfreq(len(G), env.dt)
    sp = np.abs(np.fft.rfft(G[:, 0] - G[:, 0].mean()))
    return dict(name=name, hip=hip, other=other, seed=seed, fell=fell, gyro=np.sqrt((G ** 2).mean(0)).tolist(), peak_hz=float(f[sp[1:].argmax() + 1]),
                action_std=float(np.std(np.array(acts[int(1.0 / env.dt):]), axis=0).mean()) if len(acts) > 2.0 / env.dt else 0.0)


def job_side(j):
    """scripts/foot_lift/side_shift.py's run_ours on this policy: its env and policy swapped in, the measurements its own."""
    argv, sys.argv = sys.argv, sys.argv[:1]
    import mujoco
    import side_shift as ss
    from ostrbot.walk_env import BipedRefWalkEnv
    sys.argv = argv
    path, kp, other, hip, cmd, phase, kw = j

    def patched(tag, which, gait_over=None, rand=False):
        env = BipedRefWalkEnv(base_cfg(kp, play=True), randomize=False)
        env.reset(seed=0, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
        m = env.model
        for i, n in enumerate(m.actuator(k).name for k in range(m.nu)):
            b = np.radians(hip if "hip_roll" in n else other)
            m.jnt_range[env.jb[i]] = (-b, b)
        fb = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_foot", "right_foot")]
        names = [m.actuator(i).name for i in range(m.nu)]
        leg = [names.index(f"{s_}_{jn}") for s_ in ("left", "right") for jn in ss.LEG_NAMES]
        B = ss.Body(m, env.data, "ours", env.trunk, env.trunk, env.sole_pts, fb, env.qa[leg], env.va[leg],
                    [names.index("left_hip_roll"), names.index("right_hip_roll")])
        policy = load_policy(path)
        st = {"last": np.zeros(env.nu), "q": None}

        def pi(_obs):
            g, gyro, q = env._measure()
            if st["q"] is None:
                st["q"] = q.copy()
            o = np.concatenate([gyro, g, q - env.default, (q - st["q"]) / env.dt, st["last"], [env.cmd, 0.0, 0.0]])
            st["q"] = q.copy()
            a = np.asarray(policy(o), dtype=np.float64)
            st["last"] = a
            env.act_map.scale = np.maximum(1.0, np.abs(a))
            return a / env.act_map.scale
        return env, pi, B, leg
    ss.ours_env = patched
    r = ss.run_ours(cmd, phase, tag=("md", "md"), **kw)
    keys = ("fell", "air", "hz", "double", "lift", "frame_rel", "tilt_term", "v_lo", "b_cop_edge", "b_lin", "b_rest")
    return (other, hip, cmd, phase, tuple(kw.items())), {k: r.get(k) for k in keys}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("what", nargs="*", default=[])
    ap.add_argument("--kp-scale", type=float, default=None)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    what = a.what or ["walk", "kick", "real"]
    kp, config = a.kp_scale, OLD_CONFIG
    if a.policy != "alpha":
        meta = load_policy(a.policy).meta
        config = meta.get("config", OLD_CONFIG)
        pose = meta.get("default_pose")
        if kp is None:
            kp = float(meta.get("kp_scale", 1.0))
    else:
        pose = None
    kp = 1.0 if kp is None else kp
    print(f"{a.policy}: {config}, kp x{kp}")
    kp = (kp, config, pose)
    out = {}
    with ProcessPoolExecutor(a.jobs) as ex:
        if "walk" in what:
            print("walk, nominal plant, no play, 8 s: fell, velocity, air ms, lift mm, double support, trunk rates rms, at torque limit")
            cmds = [(0.0, 0, 0), (0.05, 0, 0), (0.1, 0, 0), (0.15, 0, 0), (0.2, 0, 0), (0.3, 0, 0), (-0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.5)]
            R = list(ex.map(job_walk, [(a.policy, kp, c, o) for c in cmds for o in (0.0, 0.11, 0.23)], chunksize=1))
            out["walk"] = R
            for c in cmds:
                rr = [r for r in R if r["cmd"] == c]
                ok = [r for r in rr if r["v"] is not None]
                air = [x for r in rr for x in r["air"]]
                lift = [x for r in rr for x in r["lift"]]
                print(f"  cmd {c}: fell {sum(r['fell'] is not None for r in rr)}/{len(rr)} v {np.round(np.mean([r['v'] for r in ok], axis=0), 3) if ok else '-'} "
                      f"yaw {np.mean([r['yaw'] for r in ok]) if ok else 0:+.0f}deg/s air {1000 * np.median(air) if air else 0:.0f} lift {np.median(lift) if lift else 0:.1f} n {len(air)} double {100 * np.mean([r['dbl'] for r in ok]) if ok else 0:.0f}% "
                      f"rates {np.round(np.mean([r['rate'] for r in ok], axis=0), 2) if ok else '-'} sat {100 * np.mean([r['sat'] for r in ok]) if ok else 0:.0f}%", flush=True)
        if "kick" in what:
            jobs = [(a.policy, kp, c, 0.0, "+x", o) for c in (-0.2, -0.1, 0.0, 0.05, 0.1, 0.15, 0.2, 0.3) for o in (0.0, 0.07, 0.14)]
            jobs += [(a.policy, kp, c, m, d, o) for c in (0.0, 0.1, 0.2) for m in (0.3, 0.4, 0.5) for d in DIRS for o in (0.0, 0.07, 0.14)]
            R = list(ex.map(job_kick, jobs, chunksize=2))
            out["kick"] = R
            print("kicks: falls of 6, fore-aft / sideways")
            for c in (0.0, 0.1, 0.2):
                cells = []
                for m in (0.3, 0.4, 0.5):
                    x = [r for r in R if r["cmd"] == c and r["kick"] == m]
                    cells.append(f"{m}: {sum(r['fell'] for r in x if 'x' in r['dir'])} / {sum(r['fell'] for r in x if 'y' in r['dir'])}")
                print(f"  cmd {c}: " + "   ".join(cells), flush=True)
            X, Y = [], []
            for r in R:
                for t, v, rel, _ in r["lands"]:
                    if 0.0 <= t <= (3.0 if not r["kick"] else 1.5) and abs(v) <= 0.3:
                        X.append((v, r["cmd"]))
                        Y.append(rel)
            X, Y = np.array(X), np.array(Y)
            A = np.c_[X, np.ones(len(X))]
            b, *_ = np.linalg.lstsq(A, Y, rcond=None)
            e = Y - A @ b
            print(f"  landing law: a {b[0]:+.3f} s, c {b[1]:+.3f} s, b {b[2] * 1000:+.1f} mm, R2 {1 - e @ e / np.sum((Y - Y.mean()) ** 2):.2f}, n {len(Y)} (microduck +0.11, 0.00; side_ft4 -0.016, +0.108)", flush=True)
        if "real" in what:
            print("real-robot conditions, 30 s: seconds to the fall per start offset (roll, pitch at the fall), lift mm, air ms")
            plays = ((1.0, 1.0), (3.0, 1.0), (3.0, 2.0), (3.0, 2.5), (3.0, 3.0))   # (hip roll, the others): the first is the gears' own, the rest as 2026-11-07
            jobs = [(a.policy, kp, h, b, c, o, 30.0) for h, b in plays for c in (0.0, 0.05, 0.1, 0.2) for o in (0.0, 0.25, 0.5)]
            R = list(ex.map(job_real, jobs, chunksize=1))
            out["real"] = R
            for h, b in plays:
                for c in (0.0, 0.05, 0.1, 0.2):
                    rr = [r for r in R if r["hip"] == h and r["b"] == b and r["cmd"] == c]
                    air = [x for r in rr for x in r["air"]]
                    lift = [x for r in rr for x in r["lift"]]
                    print(f"  hip +-{h} others +-{b} cmd {c:.2f}: " + " ".join(f"{r['fell']:.1f}s({r['tilt'][0]:+.0f},{r['tilt'][1]:+.0f})" if r["fell"] else "held" for r in rr)
                          + f"  lift {np.median(lift) if lift else 0:.1f} air {1000 * np.median(air) if air else 0:.0f} vx {np.mean([r['vx'] for r in rr]):+.3f}"
                          + f" yaw {np.mean([abs(r['yaw']) for r in rr]):.0f}deg/s", flush=True)
        if "stand" in what:
            print("command 0, 8 s, robot conditions (hip roll, others, gyro noise 1 in the input): falls, gyro rms rad/s, roll rate's peak Hz, action std")
            print("  the robot, md_v14_k: fell in 1.3 s, gyro rms [2.82, 1.54, 2.22], peak 6.6 Hz")
            jobs = [(a.policy, kp, n, h, o, over, s_) for h, o in ((1.0, 1.0), (3.0, 2.5)) for n, over in STAND_CASES for s_ in (0, 1, 2)]
            R = list(ex.map(job_stand, jobs, chunksize=1))
            out["stand"] = R
            for h, o in ((1.0, 1.0), (3.0, 2.5)):
                print(f"  hip +-{h}, others +-{o}")
                for n, _ in STAND_CASES:
                    rr = [r for r in R if r["name"] == n and r["hip"] == h and r["other"] == o]
                    print(f"    {n:20s} fell {[r['fell'] for r in rr]} gyro rms {np.round(np.mean([r['gyro'] for r in rr], axis=0), 2)} peak {[round(r['peak_hz'], 1) for r in rr]} Hz action std {np.mean([r['action_std'] for r in rr]):.3f}", flush=True)
        if "side" in what:
            print("nominal plant, with play: air ms, Hz, double %, lift (joints + tilt), side speed at lift-off, CoP margin, lin + ang mm (microduck 0.20, 24, 33 + 10; side_ft4 0.21-0.24, 2-4)")
            cases = [(1.0, 1.0), (2.0, 3.0), (2.5, 3.5)]
            jobs = [(a.policy, kp, o, h, c, p, {}) for o, h in cases for c in (0.1, 0.2) for p in (0.0, 0.5)]
            R = list(ex.map(job_side, jobs, chunksize=1))
            out["side"] = [(k, v) for k, v in R]
            for o, h in cases:
                for c in (0.1, 0.2):
                    rr = [x for k, x in R if k[:3] == (o, h, c)]
                    ok = [x for x in rr if not x.get("fell")]
                    m = lambda key: float(np.nanmedian([x[key] if x.get(key) is not None else np.nan for x in ok])) if ok else float("nan")  # noqa: E731
                    print(f"  others +-{o:<3g} hip +-{h:<3g} {c:.2f}: fell {len(rr) - len(ok)}/{len(rr)} air {1000 * m('air'):4.0f} Hz {m('hz'):.2f} double {100 * m('double'):3.0f} "
                          f"lift {m('lift'):4.1f} ({m('frame_rel'):.1f} {m('tilt_term'):+.1f}) side {m('v_lo'):.3f} CoP margin {-m('b_cop_edge'):+.1f} lin+ang {m('b_lin'):.1f}+{m('b_rest'):.1f}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
