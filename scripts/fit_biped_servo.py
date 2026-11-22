#!/usr/bin/env python3
"""用双足悬空日志辨识 EM-2030 的仿真模型：kp、阻尼、力矩上限、摩擦、总延迟。

`configs/robot_v13_*walk.yaml` 里的 EM3 参数（kp 1.2、离合 0.22 N·m、阻尼 0.0175……）是按
规格书估的，没在机器人上量过。2026-11-02 实机上从下发目标到测到关节动作要 133～155ms，仿真里
只有 80ms，策略在实机上越纠越过头。这个脚本把日志里的目标序列原样回放进训练用的同一个模型，
比较仿真关节角和实测关节角，最小化 RMS，方法和 `scripts/fit_actuator.py`（倒立摆）一样。

数据：`scripts/run_biped.py` 的 CSV，每帧一行，`t`、`roll_deg`/`pitch_deg`、每个关节的
`q_<name>`（实测）和 `tgt_<name>`（下发），单位度。只用**悬空**的日志：脚离地，躯干被手拿着，
回放里躯干钉在空中、姿态逐帧取日志的 roll/pitch（偏航对重力没有影响，取 0）。

延迟只加在动作一侧：日志第 k 帧的目标在 t_k + 延迟 生效，仿真在 t_k 的关节角和第 k 帧的实测比。
实测角其实是在 t_k 之前读的，所以拟合出的延迟 = "读舵机 → 目标生效"的全程，正是训练环境
`randomize.delay` 的含义（walk_env.step：采样在 d.time，舵机在 d.time + delay 看到目标）。

回放是开环的：策略在实机上看到的状态和仿真不同，但这里只问"给同一串目标，舵机怎么走"。

也吃 `run_biped.py sysid` 的日志（runs/servo_sysid/*.csv，旁边有同名 .json）。它带固件自己的
时间：每帧的目标在 `goal_t`（SYNC WRITE 发完）那一刻到舵机，每个关节在自己的 `read_t` 被读。
所以这时拟合出的延迟只是**舵机内部**的那一段（目标到了舵机以后多久开始动），不含读舵机、
电脑、USB；训练用的总延迟 = 这一段 + 链路那一段（脚本会从日志里算出来一起打印）。
sysid 日志默认只比被激励的那个关节（`--score all`：所有关节），躯干姿态取日志里的重力方向。

    python scripts/fit_biped_servo.py runs/biped_real/20261102-234626.csv
    python scripts/fit_biped_servo.py LOG.csv --run runs/biped_walk/robot_v13_neck_g1 --out configs/em3_fit.yaml
    python scripts/fit_biped_servo.py runs/servo_sysid/20261103-22*.csv --jobs 8 --out configs/em3_fit.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ostrbot.biped_io import tilt_deg  # noqa: E402
from ostrbot.walk_env import BipedRefWalkEnv, load_config  # noqa: E402
from ostrbot.walk_policy import load_run_config  # noqa: E402

HANG_Z = 1.0  # m: the feet nowhere near the floor


# An episode, whichever log it came from: frame k's target `tgt[k]` reaches the servos at
# `t_goal[k]` (+ the fitted delay); joint j was measured `q[k, j]` (NaN: not read) at
# `t_meas[k, j]`; the trunk's attitude from `t_frame[k]` on is (roll[k], pitch[k]);
# `score[k, j]` says which samples count. Times in s from the episode's start.

def load_log(path: Path, names: list[str], cmd_min: float, warmup: float) -> dict:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if float(r["cmd"]) >= cmd_min]
    if len(rows) < 50:
        raise SystemExit(f"{path}: only {len(rows)} rows with cmd >= {cmd_min}")
    t = np.array([float(r["t"]) for r in rows])
    q = np.radians([[float(r[f"q_{n}"]) for n in names] for r in rows])
    tgt = np.radians([[float(r[f"tgt_{n}"]) for n in names] for r in rows])
    roll = np.radians([float(r["roll_deg"]) for r in rows])
    pitch = np.radians([float(r["pitch_deg"]) for r in rows])
    t = t - t[0]
    legs = np.array(["neck" not in n for n in names])
    return {"name": path.name, "kind": "walk", "t_frame": t, "t_goal": t, "tgt": tgt,
            "t_meas": np.repeat(t[:, None], len(names), axis=1), "q": q,
            "roll": roll, "pitch": pitch, "score": (t >= warmup)[:, None] & legs[None, :]}


def is_sysid(path: Path) -> bool:
    with open(path) as f:
        header = f.readline()
    return "segment" in header.split(",") and "meas_rad_" in header


def load_sysid(path: Path, names: list[str], warmup: float, score_all: bool) -> dict:
    meta = json.loads(path.with_suffix(".json").read_text())
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["goal_t"] != ""]
    if len(rows) < 50:
        raise SystemExit(f"{path}: only {len(rows)} frames with a goal time")
    labels = {}
    for key in rows[0]:
        if key.startswith("meas_rad_s"):
            label = key[len("meas_rad_"):]
            labels[label.split("_", 1)[1]] = label
    missing = [n for n in names if n not in labels]
    if missing:
        raise SystemExit(f"{path}: no columns for {missing}")

    def col(key: str) -> np.ndarray:
        return np.array([float(r[key]) if r[key] != "" else np.nan for r in rows])

    goal = col("goal_t")
    read = np.stack([col(f"read_t_{labels[n]}") for n in names], axis=1)
    t0 = min(goal[0], np.nanmin(read[0]))
    t_goal = (goal - t0) * 1e-6
    t_meas = (read - t0) * 1e-6
    q = np.stack([col(f"meas_rad_{labels[n]}") for n in names], axis=1)
    tgt = np.stack([col(f"fw_tgt_rad_{labels[n]}") for n in names], axis=1)
    g = np.stack([col(f"gravity_{a}") for a in "xyz"], axis=1)
    tilt = np.radians([tilt_deg(v) for v in g])
    t_frame = (col("t") - t0) * 1e-6
    if score_all:
        score = np.ones(q.shape, dtype=bool)
    else:
        score = np.array([n == meta["joint"] for n in names])[None, :].repeat(len(rows), axis=0)
    score &= (t_meas >= warmup) & np.isfinite(q) & np.isfinite(t_meas)
    # The link's part of the delay, for the report: from reading a frame's servos to the
    # SYNC WRITE of the action that answered it (row m's answer went out as sent_seq[m];
    # row k's goal is the action action_seq[k]).
    read_of = dict(zip(col("sent_seq"), np.nanmean(read, axis=1)))
    link = [g_ - read_of[a] for g_, a in zip(goal, col("action_seq")) if a in read_of]
    return {"name": path.name, "kind": "sysid", "joint": meta["joint"], "gains": meta.get("gains"),
            "t_frame": t_frame, "t_goal": t_goal, "tgt": tgt, "t_meas": t_meas, "q": q,
            "roll": tilt[:, 0], "pitch": tilt[:, 1], "score": score,
            "link_delay_s": float(np.median(link)) * 1e-6 if link else math.nan}


def trunk_quat(roll: float, pitch: float) -> np.ndarray:
    """Trunk orientation (yaw 0) whose gravity reads (roll, pitch) as biped_io.tilt_deg does."""
    g = np.array([math.tan(pitch), -math.tan(roll), -1.0])
    up = -g / np.linalg.norm(g)          # world z in trunk coordinates
    # The shortest rotation taking `up` to the trunk's z: R (trunk -> world) maps up -> e_z.
    ez = np.array([0.0, 0.0, 1.0])
    axis = np.cross(up, ez)
    s, c = np.linalg.norm(axis), float(up @ ez)
    quat = np.zeros(4)
    if s < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    mujoco.mju_axisAngle2Quat(quat, axis / s, math.atan2(s, c))
    return quat


class Replayer:
    """The training env's robot and servo, its trunk pinned in the air."""

    def __init__(self, cfg: dict):
        self.env = BipedRefWalkEnv(config=cfg, randomize=False)
        self.m, self.d = self.env.model, self.env.data
        # The trunk is pinned by writing its state each step. A free trunk would still fall inside the step, and with it the joints
        # would feel no gravity at all (2026-11-08: left hip roll's 0.024 N*m, 3.4 deg of sag at P 8000, was missing). Heavy, it stays.
        self.m.dof_armature[:6] = 1e7
        self.names = list(self.env.names) if hasattr(self.env, "names") else [
            self.m.actuator(i).name for i in range(self.m.nu)]
        self.nominal = dict(self.env.nominal)

    def set_plant(self, kp: float, damping: float, torque: float, friction: float) -> None:
        # Scales of the nominal servo, the way the env's own randomization applies them.
        self.env._apply_plant(kp, damping, 1.0, friction, torque)

    def run(self, ep: dict, delay: float) -> np.ndarray:
        """The simulated angles at the episode's measurement times (NaN where none)."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        dt = m.opt.timestep
        t_goal, tgt, t_frame = ep["t_goal"], ep["tgt"], ep["t_frame"]
        q0 = np.where(np.isfinite(ep["q"][0]), ep["q"][0], tgt[0])
        d.qpos[7:] = q0
        d.ctrl[:] = q0
        quats = [trunk_quat(r, p) for r, p in zip(ep["roll"], ep["pitch"])]
        n_steps = int(math.ceil(np.nanmax(ep["t_meas"]) / dt)) + 1
        traj = np.empty((n_steps + 1, m.nu))
        traj[0] = d.qpos[7:]
        k_apply = 0            # next target to take effect
        k_frame = 0            # the frame whose attitude the trunk has
        for i in range(n_steps):
            time = i * dt
            while k_apply < len(t_goal) and t_goal[k_apply] + delay <= time + 1e-9:
                d.ctrl[:] = tgt[k_apply]
                k_apply += 1
            while k_frame + 1 < len(t_frame) and t_frame[k_frame + 1] <= time + 1e-9:
                k_frame += 1
            d.qpos[0:3] = (0.0, 0.0, HANG_Z)
            d.qpos[3:7] = quats[k_frame]
            d.qvel[0:6] = 0.0
            mujoco.mj_step(m, d)
            traj[i + 1] = d.qpos[7:]
        times = np.arange(n_steps + 1) * dt
        out = np.full(ep["q"].shape, np.nan)
        for j in range(m.nu):
            ok = np.isfinite(ep["t_meas"][:, j])
            out[ok, j] = np.interp(ep["t_meas"][ok, j], times, traj[:, j])
        return out


# The replays run in worker processes, one Replayer each: an evaluation is one replay per
# episode, and the sysid set is eleven 23 s episodes.
_REP: Replayer | None = None
_EPISODES: list[dict] = []


def _init_worker(cfg: dict, episodes: list[dict]) -> None:
    global _REP, _EPISODES
    _REP = Replayer(cfg)
    _EPISODES = episodes


def _episode_errors(i: int, scales: tuple, delay: float) -> tuple[np.ndarray, np.ndarray]:
    """Per joint: the sum of squared errors over the scored samples, and their count."""
    _REP.set_plant(*scales)
    ep = _EPISODES[i]
    e = _REP.run(ep, delay) - ep["q"]
    ok = ep["score"] & np.isfinite(e)
    e = np.where(ok, e, 0.0)
    return (e ** 2).sum(axis=0), ok.sum(axis=0)


class Evaluator:
    def __init__(self, cfg: dict, episodes: list[dict], jobs: int):
        self.n = len(episodes)
        self.pool = None
        if jobs > 1 and self.n > 1:
            ctx = mp.get_context("spawn")
            self.pool = ctx.Pool(min(jobs, self.n), initializer=_init_worker, initargs=(cfg, episodes))
        else:
            _init_worker(cfg, episodes)

    def errors(self, scales, delay: float) -> tuple[np.ndarray, np.ndarray]:
        args = [(i, tuple(float(s) for s in scales), float(delay)) for i in range(self.n)]
        parts = (self.pool.starmap(_episode_errors, args) if self.pool is not None
                 else [_episode_errors(*a) for a in args])
        return sum(p[0] for p in parts), sum(p[1] for p in parts)

    def rms_deg(self, scales, delay: float) -> float:
        sq, n = self.errors(scales, delay)
        return float(np.degrees(math.sqrt(sq.sum() / max(int(n.sum()), 1))))

    def per_joint_rms(self, scales, delay: float) -> np.ndarray:
        sq, n = self.errors(scales, delay)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.degrees(np.sqrt(sq / n))

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="run_biped.py 的悬空 CSV")
    ap.add_argument("--run", default=str(REPO_ROOT / "runs" / "biped_walk" / "robot_v13_neck_g1"),
                    help="取它的 config（模型和名义舵机参数）")
    ap.add_argument("--config", default=None,
                    help="改用这份训练配置（configs/*_walk.yaml）的模型和名义舵机参数，代替 --run；"
                         "膝盖朝后的日志要放在 models/robot_v13_neck_back 里回放")
    ap.add_argument("--cmd-min", type=float, default=0.04, help="只用速度指令不低于它的帧（走起来以后）")
    ap.add_argument("--warmup", type=float, default=0.5, help="每段开头这么多秒不计误差（初速度对不上）")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score", choices=("driven", "all"), default="driven",
                    help="sysid 日志：只比被激励的关节，还是所有关节")
    ap.add_argument("--jobs", type=int, default=min(8, mp.cpu_count()), help="并行回放的进程数")
    ap.add_argument("--out", default=None, help="写拟合结果的 yaml")
    args = ap.parse_args()

    cfg = load_config(Path(args.config)) if args.config else load_run_config(Path(args.run))
    rep = Replayer(cfg)
    names = rep.names
    episodes = [load_sysid(Path(p), names, args.warmup, args.score == "all") if is_sysid(Path(p))
                else load_log(Path(p), names, args.cmd_min, args.warmup) for p in args.logs]
    kinds = {ep["kind"] for ep in episodes}
    if len(kinds) > 1:
        raise SystemExit("不要混用 sysid 日志和行走日志：两者的延迟含义不同")
    sysid = kinds == {"sysid"}
    print(f"{len(episodes)} logs, {sum(len(e['t_frame']) for e in episodes)} frames; "
          f"joints: {', '.join(names)}")
    for ep in episodes:
        dt = np.median(np.diff(ep["t_frame"]))
        extra = ""
        if sysid:
            g = (ep["gains"] or {}).get("requested") or {}
            extra = (f", {ep['joint']}, link {ep['link_delay_s'] * 1e3:.1f}ms, "
                     f"P {g.get('p', '?')} D {g.get('d') or 'base'}")
        print(f"  {ep['name']}: {ep['t_frame'][-1]:.1f}s, frame {dt * 1e3:.1f}ms, "
              f"pitch {np.degrees(ep['pitch']).mean():+.1f}deg{extra}")
    # sysid: the fitted delay is the servo's own; the link's part is measured.
    link = float(np.nanmedian([ep["link_delay_s"] for ep in episodes])) if sysid else 0.0

    ev = Evaluator(cfg, episodes, args.jobs)
    n = rep.nominal
    act = cfg["actuator"]
    base_delay = max(0.0, float(np.mean(cfg["randomize"]["delay"])) - link)
    ones = (1.0, 1.0, 1.0, 1.0)
    base_rms = ev.rms_deg(ones, base_delay)
    print(f"\nnominal kp={n['kp']} damping={n['damping']} torque={act['torque_limit']} "
          f"friction={n['frictionloss']} delay={base_delay * 1e3:.0f}ms (training mean"
          f"{f' - link {link * 1e3:.1f}ms' if sysid else ''}) -> RMS {base_rms:.2f}deg")

    # Log-space random search over the four scales and the delay, then local refinement
    # (as fit_actuator.py): five parameters, a few hundred replays, no scipy.
    rng = np.random.default_rng(args.seed)
    lo = np.array([np.log(0.2), np.log(0.2), np.log(0.3), np.log(0.1), 0.0])
    hi = np.array([np.log(5.0), np.log(10.0), np.log(2.0), np.log(10.0), 0.200])
    cache: dict[tuple, float] = {}

    def evaluate(x: np.ndarray) -> float:
        x = np.clip(x, lo, hi)
        key = tuple(np.round(x[:4], 3)) + (round(float(x[4]), 3),)
        if key not in cache:
            cache[key] = ev.rms_deg(np.exp(x[:4]), float(x[4]))
        return cache[key]

    x0 = np.array([0.0, 0.0, 0.0, 0.0, base_delay])
    best = (evaluate(x0), x0)
    n_global = args.iters // 3
    for i in range(args.iters):
        if i < n_global:
            x = lo + rng.random(5) * (hi - lo)
        else:
            shrink = 1.0 - 0.8 * (i - n_global) / (args.iters - n_global)
            x = best[1] + rng.normal(0, 1, 5) * np.array([0.25, 0.35, 0.25, 0.4, 0.012]) * shrink
        x = np.clip(x, lo, hi)
        r = evaluate(x)
        if r < best[0]:
            best = (r, x)
            kp, damp, tq, fr = np.exp(x[:4])
            print(f"  [{i:3d}] RMS {r:5.2f}deg  kp x{kp:5.2f}  damping x{damp:5.2f}  torque x{tq:5.2f}  "
                  f"friction x{fr:5.2f}  delay {x[4] * 1e3:5.1f}ms")

    r, x = best
    scales = np.exp(x[:4])
    delay = float(x[4])
    print(f"\nbest RMS {r:.2f}deg (nominal {base_rms:.2f}deg)")
    sens = {}
    for label, idx, step in (("kp", 0, math.log(1.3)), ("damping", 1, math.log(1.3)),
                             ("torque_limit", 2, math.log(1.3)), ("frictionloss", 3, math.log(1.3)),
                             ("delay", 4, 0.010)):
        vals = []
        for sgn in (-1, 1):
            xx = x.copy()
            xx[idx] += sgn * step
            vals.append(evaluate(xx))
        sens[label] = [round(v, 3) for v in vals]
        print(f"  {label:13s} -/+ {'30%' if idx < 4 else '10ms'}: RMS {vals[0]:.2f} / {vals[1]:.2f}")

    pj = ev.per_joint_rms(scales, delay)
    pj0 = ev.per_joint_rms(ones, base_delay)
    ev.close()
    print("\nper joint RMS, deg (nominal -> fit):")
    for name, a, b in zip(names, pj0, pj):
        if np.isfinite(b):
            print(f"  {name:16s} {a:5.2f} -> {b:5.2f}")

    fit = {
        "kp": round(float(n["kp"] * scales[0]), 4),
        "damping": round(float(n["damping"] * scales[1]), 5),
        "torque_limit": round(float(act["torque_limit"]) * float(scales[2]), 4),
        "frictionloss": round(float(n["frictionloss"] * scales[3]), 5),
        "delay_s": round(delay, 4),
    }
    if sysid:
        fit.update({"servo_delay_s": fit.pop("delay_s"), "link_delay_s": round(link, 4),
                    "delay_s": round(delay + link, 4)})
    print("\nfit:", "  ".join(f"{k} {v}" for k, v in fit.items()))
    if args.out:
        payload = {"source": "scripts/fit_biped_servo.py", "run": None if args.config else args.run,
                   "config": args.config, "model_dir": cfg["model_dir"], "logs": args.logs,
                   "rms_deg": round(r, 3), "nominal_rms_deg": round(base_rms, 3), **fit,
                   "sensitivity_rms_deg": sens,
                   "per_joint_rms_deg": {k: round(float(v), 3) for k, v in zip(names, pj)
                                         if np.isfinite(v)}}
        with open(args.out, "w") as f:
            yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
