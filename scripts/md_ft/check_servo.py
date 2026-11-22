#!/usr/bin/env python3
"""Is the servo of the mjlab fine-tuning env the servo of the CPU env? Replays the hanging P 8000 sysid logs through both.

Each log's firmware targets drive one joint of a robot hung by its trunk (scripts/fit_biped_servo.py's episodes). Two steps, two
Python environments:

    .venv/bin/python scripts/md_ft/check_servo.py cpu OUT.npz        # BipedRefWalkEnv on the P 8000 config, 2 ms: what eval and --sim use
    PYTHONPATH=scripts/md_ft <mjlab python> scripts/md_ft/check_servo.py mjlab OUT.npz --device cpu   # v14_env's scene, Warp, 5 ms

The second prints the RMS against the measured angle and between the two, per log.
"""
from __future__ import annotations

import argparse
import glob
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
LOGS = ("20261108-154821", "20261108-154927", "20261108-160303", "20261108-160532", "20261108-160834", "20261108-160954")
# Reading the servos to their SYNC WRITE, measured. Training's delay runs from the read to the servo moving, so in the log's terms
# it is LINK + the fitted servo delay; the mjlab replay is driven at SYNC WRITE times, so each action goes in LINK before its write.
LINK = 0.0154
BASE_DELAY = 0.0141     # the servo delay that delay_extra is relative to, as in the fit


def step_cpu(out: Path, logs) -> int:
    import importlib.util
    import v14_robot
    import warm_start
    from ostrbot.walk_env import load_config
    spec = importlib.util.spec_from_file_location("fit", REPO / "scripts" / "fit_biped_servo.py")
    fit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit)
    names = warm_start.JOINTS
    cfg = load_config(v14_robot.SERVO_CFG)
    cfg["actuator"].pop("backlash", None)       # no play in either replay: the encoder reads the servo, hung, nothing to take it up
    cfg["randomize"].pop("backlash_deg", None)
    rep = fit.Replayer(cfg)
    assert rep.names == names, rep.names
    table = v14_robot.servo_table()
    arrays = {}
    n = 0
    for stem in logs:
        for path in sorted(glob.glob(str(REPO / "runs" / "servo_sysid" / f"{stem}-*.csv"))):
            ep = fit.load_sysid(Path(path), names, 0.5, False)
            tilted = rep.run(ep, BASE_DELAY + table[ep["joint"]]["delay_extra"])      # the trunk as logged, as the fit had it
            ep["roll"], ep["pitch"] = 0.0 * ep["roll"], 0.0 * ep["pitch"]
            level = rep.run(ep, BASE_DELAY + table[ep["joint"]]["delay_extra"])       # upright, as the mjlab replay has it
            for k in ("t_goal", "tgt", "t_meas", "q", "score"):
                arrays[f"{n}_{k}"] = ep[k]
            arrays[f"{n}_cpu"], arrays[f"{n}_cpu_tilted"] = level, tilted
            arrays[f"{n}_name"] = np.array(Path(path).name)
            arrays[f"{n}_joint"] = np.array(ep["joint"])
            print(path, flush=True)
            n += 1
    arrays["n"] = np.array(n)
    np.savez(out, **arrays)
    return 0


def rms(a, b, mask) -> float:
    e = (a - b)[mask & np.isfinite(a - b)]
    return math.degrees(float(np.sqrt(np.mean(e ** 2))))


def step_mjlab(out: Path, device: str) -> int:
    import mujoco
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    import mjlab_microduck.tasks  # noqa: F401
    import v14_env
    import v14_robot
    import warm_start

    names = warm_start.JOINTS
    cfg = v14_env.make_v14_env_cfg(with_play_joints=False)
    cfg.scene.num_envs = 1
    robot_cfg = cfg.scene.entities["robot"]

    def hung():
        spec = v14_robot.get_spec(play=False)
        for joint in list(spec.joints):
            if joint.type == mujoco.mjtJoint.mjJNT_FREE:
                spec.delete(joint)
        return spec
    robot_cfg.spec_fn = hung
    robot_cfg.init_state.pos = (0.0, 0.0, 1.0)
    # every episode the delay the log's joint has on the robot: link + its fitted servo delay, in physics steps
    table = v14_robot.servo_table()
    for act in robot_cfg.articulation.actuators:
        extra = table[act.target_names_expr[0].strip("^$")]["delay_extra"]
        act.delay_min_lag = act.delay_max_lag = max(1, round((LINK + BASE_DELAY + extra) / 0.005))
        act.delay_update_period = 0
    cfg.events = {}
    cfg.terminations = {}
    cfg.rewards = {}
    cfg.curriculum = {}
    cfg.commands = {}
    cfg.scene.sensors = ()
    cfg.observations = {"actor": cfg.observations["actor"]}
    cfg.observations["actor"].terms = {"actions": cfg.observations["actor"].terms["actions"]}
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    robot = env.scene["robot"]
    term = env.action_manager.get_term("joint_pos")
    order = list(term.target_names if hasattr(term, "target_names") else term._target_names)
    jorder = list(robot.joint_names)
    default = robot.data.default_joint_pos[0].cpu().numpy()
    print("actuators (lag in 5 ms steps):", [(a.cfg.delay_min_lag, list(a.target_names)) for a in robot.actuators])

    d = np.load(out)
    print(f"{'log':42s} {'joint':16s} {'mjlab-robot':>12s} {'cpu-robot':>12s} {'mjlab-cpu':>12s} {'cpu tilted-robot':>18s}  deg (mjlab and cpu: trunk upright)")
    totals, saved = [], {}
    for i in range(int(d["n"])):
        tg, tgt, tm, q, score, cpu, tilted = (d[f"{i}_{k}"] for k in ("t_goal", "tgt", "t_meas", "q", "score", "cpu", "cpu_tilted"))
        q0 = np.where(np.isfinite(q[0]), q[0], tgt[0])
        env.reset()
        q_init = torch.as_tensor(q0[[names.index(n) for n in jorder]], dtype=torch.float32, device=env.device)[None]
        robot.write_joint_position_to_sim(q_init)
        robot.write_joint_velocity_to_sim(torch.zeros_like(q_init))
        env.sim.forward()
        times, traj = [float(tg[0]) - LINK], [q0.copy()]
        for k in range(len(tg)):
            a = np.array([tgt[k][names.index(n)] - default[jorder.index(n)] for n in order])
            env.step(torch.as_tensor(a, dtype=torch.float32, device=env.device)[None])
            times.append(float(tg[k]) - LINK + env.step_dt)
            traj.append(robot.data.joint_pos[0].cpu().numpy()[[jorder.index(n) for n in names]])
        times, traj = np.array(times), np.array(traj)
        sim = np.full(q.shape, np.nan)
        for j in range(q.shape[1]):
            ok = np.isfinite(tm[:, j])
            sim[ok, j] = np.interp(tm[ok, j], times, traj[:, j])
        saved[f"{i}_mjlab"] = sim
        row = (rms(sim, q, score), rms(cpu, q, score), rms(sim, cpu, score), rms(tilted, q, score))
        totals.append(row)
        print(f"{str(d[f'{i}_name']):42s} {str(d[f'{i}_joint']):16s} {row[0]:12.2f} {row[1]:12.2f} {row[2]:12.2f} {row[3]:18.2f}", flush=True)
    np.savez(out.with_name(out.stem + "_mjlab.npz"), **saved)
    print("mjlab options: dt", env.sim.mj_model.opt.timestep, "integrator", env.sim.mj_model.opt.integrator, "iterations", env.sim.mj_model.opt.iterations, "ls", env.sim.mj_model.opt.ls_iterations, "cone", env.sim.mj_model.opt.cone, "disable", env.sim.mj_model.opt.disableflags, "enable", env.sim.mj_model.opt.enableflags)
    t = np.array(totals)
    print(f"{'all':59s} {math.sqrt((t[:, 0] ** 2).mean()):12.2f} {math.sqrt((t[:, 1] ** 2).mean()):12.2f} {math.sqrt((t[:, 2] ** 2).mean()):12.2f} {math.sqrt((t[:, 3] ** 2).mean()):18.2f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("cpu", "mjlab"))
    ap.add_argument("out")
    ap.add_argument("logs", nargs="*", default=list(LOGS))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    return step_cpu(Path(a.out), a.logs) if a.step == "cpu" else step_mjlab(Path(a.out), a.device)


if __name__ == "__main__":
    raise SystemExit(main())
