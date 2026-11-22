#!/usr/bin/env python3
"""躯干那个约 2.2 Hz 的被动摆动，弹性在腿的哪一段（docs/results/2026-11-09-md-p5-structure.md）。

舵机只保持姿态，不跑策略。每种固定方式下让躯干振一下，记录 IMU 和编码器，拟合衰减振荡的频率和阻尼。
固定到某一段之后频率明显升高或振荡消失，弹性就在这一段和它下面一段之间；频率不变，弹性就在这一段之上。

激励默认用颈部舵机自动阶跃：不用手、每次一样、双手可以去固定机器人。--excite tap 改成手敲躯干。

    .venv/bin/python scripts/foot_lift/tap_ring.py --port /dev/cu.usbserial-XXXX
    .venv/bin/python scripts/foot_lift/tap_ring.py --port ... --conditions free,thighs       # 只测其中几种
    .venv/bin/python scripts/foot_lift/tap_ring.py --port ... --excite tap --seconds 30      # 手敲
    .venv/bin/python scripts/foot_lift/tap_ring.py --sim --yes                               # 不接机器人

增益默认 P 16000 D 600 acc 0 dec 0：P 8000 只靠 PD 站不住，这里没有策略托着。弹性在编码器外面，舵机的 P 不影响它。
运行前手托着机器人：程序一开始就上力矩并过渡到默认姿态。全部测完、失能之后才算结果。Ctrl-C 随时失能。日志在 runs/tap_test/。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import run_biped as rb  # noqa: E402
import run_md  # noqa: E402
from ostrbot.biped_io import CalibrationError, tilt_deg  # noqa: E402
from ostrbot.link import DEFAULT_BAUD, LinkError  # noqa: E402

OUT_DIR = REPO / "runs" / "tap_test"
POLICY = "policies/md_v14_w1/policy_2899.npz"

CONDITIONS = {
    "free": "机器人自由站在地上，手离开（但放在旁边接着）",
    "feet": "两只脚掌用胶带或夹具固定在桌面上，手离开",
    "shanks": "固定两条小腿（夹具最好；用手就把手腕压在桌上）",
    "thighs": "固定两条大腿（夹具最好；用手就把手腕压在桌上）",
    "trunk": "固定躯干本身。这是对照：这里还在振，说明固定得不够硬",
}
SETTLE_S = 1.0          # before the first neck step
EDGE_SKIP_S = 0.14      # the neck is still moving just after a step
MIN_WINDOW_S = 0.8
STATIC_S = 0.5          # the end of a hold, for the static response
TAP_MIN_GAP_S = 0.6
TAP_WINDOW_S = 2.0
# What counts as a ring in a window: the fit explains most of the signal, is big enough to be above the noise, doesn't grow,
# and swings at least once (a step that only settles fits a heavily damped sine just as well).
RING_R2 = 0.6
RING_MIN_DEG = 0.02
RING_MAX_SIGMA = 1.0
RING_MAX_ZETA = 0.5


def ring_fit(t: np.ndarray, y: np.ndarray) -> dict:
    """A decaying (or growing) sine plus an offset and a slope, 1-12 Hz, by grid: f Hz, sigma 1/s (< 0 decays), r2, amp at the window's start."""
    t = np.asarray(t, dtype=float) - t[0]
    y = np.asarray(y, dtype=float)

    def err(s: float, f: float):
        b = np.exp((s + 2j * np.pi * f) * t)
        X = np.c_[b.real, b.imag, np.ones_like(t), t]
        c = np.linalg.lstsq(X, y, rcond=None)[0]
        r = y - X @ c
        return float(r @ r), c

    def search(ss, fs, best):
        for s in ss:
            for f in fs:
                e, c = err(s, f)
                if best is None or e < best[0]:
                    best = (e, s, f, c)
        return best

    best = search(np.arange(-14.0, 3.01, 0.5), np.arange(1.0, 12.01, 0.1), None)
    best = search(np.arange(best[1] - 0.5, best[1] + 0.51, 0.05), np.arange(max(1.0, best[2] - 0.1), best[2] + 0.101, 0.01), best)
    e, s, f, c = best
    base = y - c[2] - c[3] * t
    return {"f": float(f), "sigma": float(s), "r2": float(1.0 - e / max(float(base @ base), 1e-12)), "amp": float(np.hypot(c[0], c[1]))}


def step_windows(t: np.ndarray, cmd: np.ndarray) -> list[tuple[int, int, int]]:
    """(index of the step, first and last+1 sample of its ring) for each change of the neck command."""
    edges = list(np.flatnonzero(np.diff(cmd) != 0) + 1)
    out = []
    for e, end in zip(edges, edges[1:] + [len(t)]):
        a = int(np.searchsorted(t, t[e] + EDGE_SKIP_S))
        b = int(np.searchsorted(t, t[end - 1] - 0.03 if end < len(t) else t[-1] + 1.0))
        if t[min(b, len(t)) - 1] - t[a] >= MIN_WINDOW_S:
            out.append((int(e), a, b))
    return out


def tap_windows(t: np.ndarray, gyro: np.ndarray, threshold: float = 0.25) -> list[tuple[int, int, int]]:
    """(index of the tap, first and last+1 sample of its ring) for each spike of the pitch rate. A tap is far above any ring it leaves."""
    level = max(threshold, 6.0 * float(np.median(np.abs(gyro - np.median(gyro)))))
    above = np.flatnonzero(np.abs(gyro - np.median(gyro)) > level)
    peaks: list[int] = []
    for k in above:
        if peaks and t[k] - t[peaks[-1]] < TAP_MIN_GAP_S:
            continue
        peaks.append(int(k))
    out = []
    for p, nxt in zip(peaks, peaks[1:] + [None]):
        a = int(np.searchsorted(t, t[p] + 0.1))
        stop = t[p] + TAP_WINDOW_S if nxt is None else min(t[p] + TAP_WINDOW_S, t[nxt] - 0.05)
        b = int(np.searchsorted(t, stop))
        if b > a and t[b - 1] - t[a] >= MIN_WINDOW_S:
            out.append((p, a, b))
    return out


def is_ring(fit: dict) -> bool:
    zeta = -fit["sigma"] / (2.0 * math.pi * fit["f"])
    return fit["r2"] >= RING_R2 and fit["amp_deg"] >= RING_MIN_DEG and fit["sigma"] <= RING_MAX_SIGMA and zeta <= RING_MAX_ZETA


def analyse(t, gyro_y, pitch_deg, legs_deg, cmd=None) -> dict:
    """The rings of one recording. cmd: the neck command, deg (None: hand taps). legs_deg: the leg encoders, samples x joints."""
    t, gyro_y, pitch_deg, legs_deg = map(np.asarray, (t, gyro_y, pitch_deg, legs_deg))
    windows = tap_windows(t, gyro_y) if cmd is None else step_windows(t, np.asarray(cmd, dtype=float))
    segments = []
    for e, a, b in windows:
        fit = ring_fit(t[a:b], gyro_y[a:b])
        fit["amp_deg"] = math.degrees(fit["amp"] / (2.0 * math.pi * fit["f"]))
        fit["ring"] = is_ring(fit)
        fit["t"] = float(t[e])
        fit["encoders_deg"] = float(np.ptp(legs_deg[a:b], axis=0).max())
        if cmd is not None:
            fit["neck_step_deg"] = float(cmd[e] - cmd[e - 1])
            before = (t >= t[e] - STATIC_S) & (t < t[e])
            after = (t >= t[b - 1] - STATIC_S) & (t <= t[b - 1])
            fit["trunk_step_deg"] = float(pitch_deg[after].mean() - pitch_deg[before].mean())
        segments.append(fit)
    rings = [x for x in segments if x["ring"]]
    med = lambda key, rows: float(np.median([x[key] for x in rows])) if rows else float("nan")  # noqa: E731
    out = {"segments": segments, "n": len(segments), "n_ring": len(rings), "f": med("f", rings), "sigma": med("sigma", rings),
           "amp_deg": med("amp_deg", rings), "encoders_deg": med("encoders_deg", segments)}
    if cmd is not None:
        steps = [x for x in segments if abs(x["neck_step_deg"]) >= 1.0]
        out["trunk_per_neck"] = med("ratio", [{"ratio": x["trunk_step_deg"] / x["neck_step_deg"]} for x in steps])
    return out


def schedule(steps: list[float], hold: float) -> list[tuple[float, float]]:
    """(start time, neck offset deg): quiet first, then each step for `hold` s."""
    return [(0.0, 0.0)] + [(SETTLE_S + k * hold, v) for k, v in enumerate(steps)]


def offset_at(plan: list[tuple[float, float]], t: float) -> float:
    return next(v for start, v in reversed(plan) if t >= start)


def record(s, pose: np.ndarray, condition: str, plan: list[tuple[float, float]], seconds: float, neck: int) -> list[dict]:
    """Hold the pose (the neck on `plan`) for `seconds`, a row per state frame."""
    rows: list[dict] = []
    state, dt, t = s.next_state()
    t0 = t
    while True:
        tr = t - t0
        off = offset_at(plan, tr)
        goal = pose.copy()
        goal[neck] += math.radians(off)
        s.send(goal)
        q = s.joints.q_from_frame(state.pos)
        roll, pitch = tilt_deg(s.mount.gravity(state.gravity_unit))
        w = s.mount.gyro(state.gyro_rad_s)
        row = {"condition": condition, "t": round(tr, 4), "dt_ms": round(dt * 1e3, 2), "neck_cmd_deg": off, "roll_deg": round(roll, 3), "pitch_deg": round(pitch, 3),
               "gyro_x": round(float(w[0]), 4), "gyro_y": round(float(w[1]), 4), "gyro_z": round(float(w[2]), 4),
               "temp_max": max(state.temp_c), "volt_min_v": state.volt_dv / 10, "pos_valid": state.pos_valid, "flags": int(state.flags)}
        for n, v in zip(s.names, q):
            row[f"q_{n}"] = round(math.degrees(v), 2)
        rows.append(row)
        if tr >= seconds:
            return rows
        state, dt, t = s.next_state()


def analyse_rows(rows: list[dict], names: list[str], excite: str) -> dict:
    legs = [f"q_{n}" for n in names if n.startswith(("left_", "right_"))]
    return analyse([r["t"] for r in rows], [r["gyro_y"] for r in rows], [r["pitch_deg"] for r in rows], [[r[c] for c in legs] for r in rows],
                   None if excite == "tap" else [r["neck_cmd_deg"] for r in rows])


def fmt_quick(rows: list[dict], names: list[str]) -> str:
    """What can be said without fitting anything: cheap enough for the control loop."""
    legs = [f"q_{n}" for n in names if n.startswith(("left_", "right_"))]
    pitch = [r["pitch_deg"] for r in rows]
    moved = max(max(r[c] for r in rows) - min(r[c] for r in rows) for c in legs)
    return f"录完：躯干俯仰摆了 {max(pitch) - min(pitch):.1f}°，腿部编码器最多动 {moved:.1f}°，最高温 {max(r['temp_max'] for r in rows)}C"


def fmt_result(name: str, r: dict) -> str:
    head = f"{name:8s} {r['n_ring']}/{r['n']} 段有振荡"
    if not r["n_ring"]:
        return f"{head}：1-12 Hz 内没有明显的衰减振荡，编码器动 {r['encoders_deg']:.1f}°"
    fs = [x["f"] for x in r["segments"] if x["ring"]]
    extra = f"，躯干/颈 {r['trunk_per_neck']:+.2f}" if "trunk_per_neck" in r else ""
    return f"{head}：频率 {r['f']:.2f} Hz（{min(fs):.2f}-{max(fs):.2f}），σ {r['sigma']:+.1f}/s，幅值 {r['amp_deg']:.2f}°，编码器动 {r['encoders_deg']:.1f}°{extra}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    ap.add_argument("--servos", default=str(rb.SERVOS), help="舵机标定")
    ap.add_argument("--imu", default=str(rb.IMU), help="IMU 安装方向")
    ap.add_argument("--allow-unchecked", action="store_true")
    ap.add_argument("--sim", action="store_true", help="不接硬件")
    ap.add_argument("--sim-delay", type=float, default=0.028)
    ap.add_argument("--policy", default=POLICY, help="只取它的默认姿态，不跑")
    ap.add_argument("--conditions", default=",".join(CONDITIONS), help=f"按顺序测，逗号分隔；已知的有 {', '.join(CONDITIONS)}，其他名字也行")
    ap.add_argument("--excite", choices=("neck", "tap"), default="neck", help="neck：颈部舵机自动阶跃；tap：手敲躯干")
    ap.add_argument("--steps", default="10,0,-10,0,5,0,-5,0", help="颈部依次到这些角度，deg")
    ap.add_argument("--step-hold", type=float, default=2.0, help="每个角度停多久，s")
    ap.add_argument("--seconds", type=float, default=30.0, help="--excite tap 时每种固定方式录多久，s")
    ap.add_argument("--ramp", type=float, default=1.5, help="过渡到默认姿态的时间，s")
    ap.add_argument("--tilt-limit", type=float, default=30.0, help="固件倾斜保护，deg")
    ap.add_argument("--rate-limit", type=float, default=3.0, help="固件目标限速，rad/s（和颈部 sysid 一样）")
    ap.add_argument("--hold-rate", type=float, default=1.0)
    ap.add_argument("--clear-fault", action="store_true")
    ap.add_argument("--yes", action="store_true", help="不等回车")
    ap.add_argument("--p", type=int, default=16000)
    ap.add_argument("--i", type=int, default=None)
    ap.add_argument("--d", type=int, default=600)
    ap.add_argument("--deadband", type=int, default=None)
    ap.add_argument("--acc", type=int, default=0)
    ap.add_argument("--dec", type=int, default=0)
    ap.add_argument("--log", default=None)
    ap.set_defaults(cmd="tap")
    args = ap.parse_args()
    if args.sim and args.port:
        ap.error("--sim 和 --port 只能选一个")
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    if not conditions:
        ap.error("--conditions 是空的")
    steps = [float(v) for v in args.steps.split(",")]
    plan = schedule(steps, args.step_hold) if args.excite == "neck" else [(0.0, 0.0)]
    seconds = SETTLE_S + len(steps) * args.step_hold if args.excite == "neck" else args.seconds

    cfg = run_md.load_cfg(Path(args.policy))
    log_path = Path(args.log) if args.log else OUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}{'-sim' if args.sim else ''}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    results: dict[str, dict] = {}
    gains, exit_reason = None, "completed"
    try:
        names, lo, hi, joints, mount, ctrl = run_md.prepare(args, cfg)
        if args.sim:    # the sim's servos are the policy's fit and ignore BIPED_GAINS
            scale = args.p / {**run_md.DEFAULT_SERVO, **ctrl.servo}["p"]
            cfg["actuator"]["kp"] *= scale
            for j in cfg["actuator"]["joints"].values():
                if "kp" in j:
                    j["kp"] *= scale
        neck = names.index("neck_pitch")
        link, _ = rb.open_link(args, cfg, joints, mount)
    except (CalibrationError, LinkError) as exc:
        print(f"错误：{exc}")
        return 1
    print(f"上力矩后过渡到默认姿态，再测：{' → '.join(conditions)}。激励：{'颈部阶跃 ' + args.steps + ' deg' if args.excite == 'neck' else '手敲躯干'}。手托住机器人。")
    with link:
        s = rb.Session(args, cfg, link, joints, mount, names, lo, hi)
        try:
            rb.checked_start(link, s)
            pose = ctrl.start_pose()
            gains = rb.arm_with_gains(link, args, joints)
            print("过渡到默认姿态 ...")
            s.ramp(pose, args.ramp)
            for c in conditions:
                what = CONDITIONS.get(c, f"固定 {c}")
                s.hold(pose, f"\n[{c}] {what}。\n  准备好后回车开始（{seconds:.0f} s）... ", seconds=0.5)
                print("  录制中，别碰机器人 ..." if args.excite == "neck" else "  录制中，每隔约 3 秒轻敲一下躯干正面 ...", flush=True)
                got = record(s, pose, c, plan, seconds, neck)
                rows += got
                print("  " + fmt_quick(got, names), flush=True)
            s.hold(pose, "\n测完了。扶住机器人，回车失能 ... ", seconds=0.2)
        except KeyboardInterrupt:
            exit_reason = "Ctrl-C"
            print("\nCtrl-C")
        except LinkError as exc:
            exit_reason = str(exc)
            print(f"\n中止：{exc}")
        finally:
            link.disarm()
            print("DISARMED")
        rb.print_logs(link)
    # Only now, with the servos off: a fit outlasts the firmware's 100 ms action timeout, and on a second thread it still starves the
    # control loop of the GIL. A timeout is a fault and the servos let go of a standing robot.
    for c in conditions:
        got = [r for r in rows if r["condition"] == c]
        if got:
            results[c] = analyse_rows(got, names, args.excite)
    if rows:
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        log_path.with_suffix(".json").write_text(json.dumps(
            {"policy": str(args.policy), "conditions": conditions, "excite": args.excite, "steps_deg": steps, "step_hold_s": args.step_hold, "sim": bool(args.sim),
             "exit_reason": exit_reason, "gains": gains, "results": results}, indent=2, ensure_ascii=False) + "\n")
    print("\n结果")
    for c, r in results.items():
        print("  " + fmt_result(c, r))
    print("固定到某一段后频率明显升高或振荡消失，弹性就在这一段和它下面一段之间。")
    print(f"结束原因 : {exit_reason}")
    if rows:
        print(f"日志     : {log_path}")
    return 0 if exit_reason == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
