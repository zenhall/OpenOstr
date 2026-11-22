"""Evaluate a biped walking policy: gait first, then SC0043 torque sufficiency.

Works for both envs: the reward-only BipedWalkEnv (MicroDuck legs, biped10_v1)
and the reference-gait BipedRefWalkEnv (`env: ref_walk` in the run's config).

Reports, per joint: RMS / p95 / peak actuator torque, the fraction of physics
steps pinned at the torque limit, the fraction above the datasheet rated torque,
and joint speed against the no-load speed. Then re-runs the same policy with the
torque limit scaled down (and up to the 6V stall) to show the margin.

    python scripts/eval_biped_walk.py --tag sc0043_4v8 [--video]
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from ostrbot.biped_env import BipedWalkEnv
from ostrbot.walk_env import BipedRefWalkEnv
from ostrbot.walk_policy import Policy

REPO = Path(__file__).resolve().parents[1]


def make_env(cfg, torque_limit=None, randomize=True):
    if cfg.get("env") == "ref_walk":
        if torque_limit is not None:
            cfg = copy.deepcopy(cfg)
            cfg["actuator"]["torque_limit"] = torque_limit
        return BipedRefWalkEnv(cfg, randomize=randomize)
    return BipedWalkEnv(cfg, torque_limit=torque_limit, randomize=randomize)


def eval_cmds(cfg) -> list[float]:
    """Three speeds across what the run was trained for."""
    hi = float(cfg.get("task", {}).get("cmd_vx", [0.0, 0.18])[1])
    if hi <= 0.1:  # the slow gaits
        return [round(hi / 3, 3), round(2 * hi / 3, 3), round(hi, 3)]
    return [0.05, 0.10, 0.15]


def rollout(env, pi, cmd, seed, frames=None):
    obs, _ = env.reset(seed=seed, options={"cmd": cmd, "heading": 0.0})
    if hasattr(env, "measure_force"):
        env.measure_force = True
    xy0 = env.data.qpos[:2].copy()
    taus, qv, vx, force, sat = [], [], [], [], []
    yaw_total, prev = 0.0, 0.0
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(pi(obs))
        taus.append(info["tau"])
        qv.append(info["qvel"])
        vx.append(info["vx"])
        if "foot_force" in info:
            force.append(float(np.max(info["foot_force"])))
            sat.append(info["sat"])
        yaw_total += float(np.angle(np.exp(1j * (info["yaw"] - prev))))
        prev = info["yaw"]
        if frames is not None and env.steps % 2 == 0:
            frames.append(env.render())
        done = term or trunc
    # Net displacement along the reset heading: walking in circles scores ~0 here.
    dist = env.data.qpos[0] - xy0[0]
    return {"fell": bool(term), "t": env.steps * env.dt, "dist": float(dist), "yaw_deg": float(np.degrees(yaw_total)),
            "vx": float(np.mean(vx)), "tau": np.concatenate(taus), "qvel": np.array(qv),
            "force": np.array(force), "sat": float(np.mean(sat)) if sat else float("nan")}


def sole_heights(env) -> list[float]:
    """Height of each sole's lowest corner above the floor.

    Not the sole centre: a rocking foot rolled 10 deg onto its edge lifts its
    centre ~3 mm while still standing on that edge.
    """
    m, d = env.model, env.data
    out = []
    for parts in getattr(env, "foot_parts", [[g] for g in env.foot_geoms]):
        low = np.inf
        for g in parts:
            R = d.geom_xmat[g].reshape(3, 3)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:  # a sole pad
                k = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                low = min(low, float((d.geom_xpos[g] + v @ R.T)[:, 2].min()))
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:  # rounded sole edge
                r, half = m.geom_size[g][:2]
                ends = d.geom_xpos[g] + np.outer([-half, half], R[:, 2])
                rim = r * np.sqrt(max(0.0, 1.0 - R[2, 2] ** 2))  # lowest point of an end's rim
                low = min(low, float(ends[:, 2].min() - rim))
                continue
            hx, hy, hz = m.geom_size[g]
            corners = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            low = min(low, float((d.geom_xpos[g] + corners @ R.T)[:, 2].min()))
        out.append(low)
    return out


def gait_stats(env, pi, cmd=0.10, seed=3):
    """What the gait looks like, not just whether it survives.

    Each earlier failure passed the survival/velocity check: v2 vibrated forward
    (command power almost all >5Hz), v3 walked in circles, v4 shuffled at ~6Hz
    with sliding feet. These numbers catch those.

    Steps are counted from flights, not from contact changes: a rocking foot
    rolls from edge to edge and its contact flickers several times per stance,
    which the raw count (`contact_events_hz`) reports as a 10 Hz shuffle. A
    flight is a step when the sole's lowest corner rose more than 4 mm; stride is measured
    between consecutive step touchdowns of the same foot, and slide is how far
    the sole travelled over the ground between touching down and lifting off.
    """
    obs, _ = env.reset(seed=seed, options={"cmd": cmd, "heading": 0.0})
    xy0 = env.data.qpos[:2].copy()
    ctrl, contact, clear, agree, roll = [], [], [], [], []
    events = [0, 0]
    last = np.ones(2)
    flight_max = [0.0, 0.0]
    down_xy = [env.data.site_xpos[s][:2].copy() for s in env.foot_sites]
    td_x = [[], []]
    lifts = [[], []]
    flights = [[], []]
    lift_t = [0.0, 0.0]
    slides = []
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(pi(obs))
        c = info["contact"]
        if "roll" in info:
            roll.append(info["roll"])
        if "stance" in info:
            # Same rule as the env's contact reward: stance feet down, feet
            # well into their swing up, the edges of the swing do not count.
            swing = env.gait.foot_height(env.phase) > 0.004
            ok = np.where(info["stance"] > 0, c, np.where(swing, 1 - c, 1))
            agree.append(ok.mean())
        ctrl.append(env.data.ctrl.copy())
        contact.append(c)
        h = sole_heights(env)
        clear.append(h)
        for k, s in enumerate(env.foot_sites):
            xy = env.data.site_xpos[s][:2]
            if not c[k]:
                if last[k]:  # lift-off: close the stance
                    slides.append(float(np.linalg.norm(xy - down_xy[k])))
                    flight_max[k] = 0.0
                    lift_t[k] = env.steps * env.dt
                flight_max[k] = max(flight_max[k], h[k])
            elif not last[k]:
                events[k] += 1
                if flight_max[k] > 0.004:  # a real step, not a flicker
                    td_x[k].append(float(xy[0]))
                    lifts[k].append(flight_max[k])
                    flights[k].append(env.steps * env.dt - lift_t[k])
                    down_xy[k] = xy.copy()
        last = c
        done = term or trunc
    ctrl, contact = np.array(ctrl), np.array(contact)
    f = np.fft.rfftfreq(len(ctrl), env.dt)
    P = np.abs(np.fft.rfft(ctrl - ctrl.mean(0), axis=0)) ** 2
    t = len(ctrl) * env.dt
    return {
        "fell": bool(term),
        "seconds": float(t),
        "net_vx": float((env.data.qpos[0] - xy0[0]) / t),
        "contact_agreement": float(np.mean(agree)) if agree else None,
        "roll_p2p_deg": float(np.degrees(np.percentile(roll, 97) - np.percentile(roll, 3))) if roll else None,
        "clock_hz": 1.0 / env.period,
        "hf_share": float(np.mean(P[f > 5].sum(0) / P[f > 0].sum(0))),
        "contact_events_hz": [e / t for e in events],
        "step_hz": [len(x) / t for x in td_x],
        "stride_mm": [float(np.median(np.diff(x)) * 1000) if len(x) > 1 else 0.0 for x in td_x],
        "lift_mm": [float(np.median(x) * 1000) if x else 0.0 for x in lifts],
        "flight_s": [float(np.median(x)) if x else 0.0 for x in flights],
        "clearance_p95_mm": [float(x) for x in np.percentile(np.array(clear), 95, axis=0) * 1000],
        "slide_mm": float(np.median(slides) * 1000) if slides else 0.0,
        "double_support": float(np.mean(contact.sum(1) == 2)),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--which", default="final")
    p.add_argument("--episodes", type=int, default=10, help="randomized episodes per command")
    p.add_argument("--video", action="store_true")
    p.add_argument("--video-cmd", type=float, default=None, help="default: the middle eval speed")
    p.add_argument("--no-sweep", action="store_true", help="skip the torque-limit sweep")
    p.add_argument("--no-push", action="store_true",
                   help="ref_walk: randomized model but no shoves on the trunk")
    args = p.parse_args()

    run = REPO / "runs" / "biped_walk" / args.tag
    meta = json.loads((run / "meta.json").read_text())
    cfg = meta["config"]
    cfg.setdefault("model_dir", "models/microduck_legs")  # runs from before model_dir existed
    if args.no_push and "push_force" in cfg.get("task", {}):
        cfg["task"]["push_force"] = 0.0
    lim = meta["torque_limit"]
    rated = cfg["actuator"]["rated_torque"]
    w0 = cfg["actuator"]["no_load_speed"]
    pi = Policy(run, args.which)
    m = make_env(cfg, randomize=False).model
    joints = [m.actuator(i).name.replace("left_", "L_").replace("right_", "R_") for i in range(m.nu)]
    cmds = eval_cmds(cfg)
    mid = cmds[1]
    report = {"tag": args.tag, "torque_limit": lim, "per_cmd": {}, "sweep": {}}

    # 1) At the trained limit, with domain randomization on.
    env = make_env(cfg, randomize=True)
    all_tau, all_qv = [], []
    print(f"== {args.tag}: trained torque limit {lim} N*m, rated {rated}, no-load {w0} rad/s")
    for c in cmds:
        eps = [rollout(env, pi, c, seed=1000 + i) for i in range(args.episodes)]
        ok = sum(not e["fell"] for e in eps)
        vx = np.mean([e["vx"] for e in eps])
        vnet = np.mean([e["dist"] / e["t"] for e in eps])
        yaw = np.mean([abs(e["yaw_deg"]) for e in eps])
        force = np.concatenate([e["force"] for e in eps if not e["fell"]] or [np.zeros(1)])
        sat = float(np.nanmean([e["sat"] for e in eps]))
        report["per_cmd"][c] = {"success": ok, "n": len(eps), "mean_vx": float(vx),
                                "net_vx": float(vnet), "abs_yaw_deg": float(yaw),
                                "foot_force_p99": float(np.percentile(force, 99)),
                                "foot_force_over_2x": float(np.mean(force > 2.0)), "sat": sat}
        print(f"cmd {c:.2f} m/s: {ok}/{len(eps)} no fall over {env.max_steps * env.dt:.0f}s, mean vx {vx:.3f}, "
              f"net vx along start heading {vnet:.3f} m/s, |yaw drift| {yaw:.0f} deg; "
              f"foot force p99 {np.percentile(force, 99):.2f}x weight, >2x {100 * np.mean(force > 2.0):.1f}% of steps, "
              f"joints at the limit {100 * sat:.1f}%")
        all_tau += [e["tau"] for e in eps if not e["fell"]]
        all_qv += [e["qvel"] for e in eps if not e["fell"]]
    tau = np.abs(np.concatenate(all_tau)) if all_tau else np.zeros((1, len(joints)))
    qv = np.abs(np.concatenate(all_qv)) if all_qv else np.zeros((1, len(joints)))
    rows = []
    print(f"{'joint':12s} {'RMS':>7s} {'p95':>7s} {'peak':>7s} {'%@limit':>8s} {'%>rated':>8s} {'|w|p95':>7s} {'|w|max':>7s}")
    for j, n in enumerate(joints):
        r = {
            "rms": float(np.sqrt(np.mean(tau[:, j] ** 2))), "p95": float(np.percentile(tau[:, j], 95)),
            "peak": float(tau[:, j].max()), "sat": float(np.mean(tau[:, j] >= 0.98 * lim)),
            "over_rated": float(np.mean(tau[:, j] > rated)),
            "w_p95": float(np.percentile(qv[:, j], 95)), "w_max": float(qv[:, j].max()),
        }
        rows.append(r)
        print(f"{n:12s} {r['rms']:7.4f} {r['p95']:7.4f} {r['peak']:7.4f} {100*r['sat']:7.1f}% "
              f"{100*r['over_rated']:7.1f}% {r['w_p95']:7.2f} {r['w_max']:7.2f}")
    report["joints"] = dict(zip(joints, rows))

    report["gait"] = {}
    for gc in cmds:
        g = gait_stats(make_env(cfg, randomize=False), pi, cmd=gc)
        report["gait"][gc] = g
        agree = "" if g["contact_agreement"] is None else (
            f", contacts as reference {100*g['contact_agreement']:.0f}%, roll p2p {g['roll_p2p_deg']:.0f}deg")
        print(f"gait @{gc:.2f} m/s ({'FELL' if g['fell'] else 'ok'}, net {g['net_vx']:.3f} m/s): clock {g['clock_hz']:.2f}Hz, "
              f"steps L/R {g['step_hz'][0]:.2f}/{g['step_hz'][1]:.2f}Hz (contact events {g['contact_events_hz'][0]:.1f}/{g['contact_events_hz'][1]:.1f}Hz), "
              f"stride L/R {g['stride_mm'][0]:.0f}/{g['stride_mm'][1]:.0f}mm, lift L/R {g['lift_mm'][0]:.1f}/{g['lift_mm'][1]:.1f}mm, "
              f"in the air L/R {g['flight_s'][0]:.2f}/{g['flight_s'][1]:.2f}s, "
              f"slide/stance {g['slide_mm']:.1f}mm, double support {100*g['double_support']:.0f}%, "
              f"command power >5Hz {100*g['hf_share']:.0f}%{agree}")

    sweep = [] if args.no_sweep else sorted({0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.147, 0.216, lim})
    if sweep:
        print(f"torque-limit sweep (same policy, randomized model, cmd {mid:.2f} m/s, 10 seeds):")
    for L in sweep:
        e2 = make_env(cfg, torque_limit=L, randomize=True)
        eps = [rollout(e2, pi, mid, seed=2000 + i) for i in range(10)]
        ok = sum(not e["fell"] for e in eps)
        vx = float(np.mean([e["dist"] / e["t"] for e in eps]))
        report["sweep"][L] = {"success": ok, "net_vx": vx}
        print(f"  limit {L:.3f} N*m: {ok}/10, net vx {vx:.3f} m/s")

    (run / f"eval_{args.which}.json").write_text(json.dumps(report, indent=2))

    if args.video:
        venv = make_env(cfg, randomize=False)
        frames: list = []
        vcmd = mid if args.video_cmd is None else args.video_cmd
        rollout(venv, pi, vcmd, seed=7, frames=frames)
        vid = run / f"walk_{vcmd:.2f}".replace(".", "p")
        vid = vid.with_suffix(".mp4")
        h, w, _ = frames[0].shape
        proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{w}x{h}", "-r", "25", "-i", "-", "-pix_fmt", "yuv420p", str(vid)],
                                stdin=subprocess.PIPE)
        proc.stdin.write(np.stack(frames).tobytes())
        proc.stdin.close()
        proc.wait()
        print(f"video -> {vid}")


if __name__ == "__main__":
    main()
