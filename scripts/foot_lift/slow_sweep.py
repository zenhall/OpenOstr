#!/usr/bin/env python3
"""舵机每 1% PWM 产生多少力矩、摩擦有多大：悬空，一个关节一个关节做很慢的三角波往返。

匀速转动时舵机的输出力矩只有两部分：重力负载和摩擦。往返两个方向的差是摩擦，随角度的变化是重力，重力矩由模型算（头部已称重：98.8 g、51 mm），
两者一比就是力矩系数。每个关节跑快慢两档，速度带来的那部分（反电动势）和摩擦就分开了。不用加砝码，也不用读 PWM：同一块舵机的 PWM 规律已经从总线数据测出来了（2.48 %/° × 误差 − 0.028 %/(°/s) × 速度，
P 8000 D 600），这里用目标角减编码器算。别的 P、D 按比例换算，没有验证过。

    .venv/bin/python scripts/foot_lift/slow_sweep.py --port /dev/cu.usbserial-XXXX                # 颈部、双踝、双膝、双髋俯仰
    .venv/bin/python scripts/foot_lift/slow_sweep.py --port ... --joints neck                     # 只测颈部
    .venv/bin/python scripts/foot_lift/slow_sweep.py --port ... --joints left_ankle --rates 2,6   # 换速度
    .venv/bin/python scripts/foot_lift/slow_sweep.py --sim --yes                                  # 不接机器人

机器人必须悬空：脚不碰任何东西，躯干挂住或夹住。每个关节开始前都等回车，中间可以歇。全部测完、失能之后才算结果。Ctrl-C 随时失能。日志在 runs/servo_sweep/。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import run_biped as rb  # noqa: E402
import run_md  # noqa: E402
from ostrbot.biped_io import CalibrationError, tilt_deg  # noqa: E402
from ostrbot.link import DEFAULT_BAUD, LinkError  # noqa: E402
from ostrbot.walk_env import load_scene  # noqa: E402

OUT_DIR = REPO / "runs" / "servo_sweep"
POLICY = "policies/md_v14_w1/policy_2899.npz"
JOINTS = "neck,left_ankle,right_ankle,left_knee,right_knee,left_hip_pitch,right_hip_pitch"
AMP_DEG = {"neck": 26.0, "ankle": 20.0, "knee": 20.0, "hip_pitch": 15.0, "hip_roll": 10.0, "hip_yaw": 10.0}
LIMIT_MARGIN_DEG = 2.0
SETTLE_S = 1.0
# The law read from the bus (2026-11-09 sniff, the same on all 11 joints): PWM % = 2.48 e - 0.028 v, nothing within one count (0.322 deg) of the goal.
PWM_PER_DEG, D_PER_DPS, REF_P, REF_D = 2.48, 0.028, 8000.0, 600.0
DEAD_DEG = 0.45
DELAY_S = 0.035             # from the frame's target to the servo acting on it (sniffed 26-47 ms)
SKIP_AFTER_TURN_DEG = 6.0   # the gears and the friction change sides after a reversal: not sliding yet
MIN_LOAD_NM = 0.010         # below this the gravity swing is too small to weigh anything with
BIN_DEG = 1.0


def amp_for(name: str, table: dict[str, float] = AMP_DEG) -> float:
    for part, amp in table.items():
        if part in name:
            return amp
    raise ValueError(f"没有 {name} 的默认幅度")


def triangle(lo: float, hi: float, rate: float, cycles: int) -> tuple[np.ndarray, np.ndarray]:
    """Breakpoints (t s, offset deg) from 0 up to hi, down to lo, `cycles` times, back to 0."""
    points = [0.0, hi]
    for _ in range(cycles - 1):
        points += [lo, hi]
    points += [lo, 0.0]
    y = np.array(points, dtype=float)
    return np.concatenate([[0.0], np.cumsum(np.abs(np.diff(y)) / rate)]), y


def segment(t: float, T: np.ndarray) -> int:
    return int(np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 2))


def direction(t: float, T: np.ndarray, Y: np.ndarray) -> float:
    k = segment(t, T)
    return float(np.sign(Y[k + 1] - Y[k]))


def travel_since_turn(t: float, T: np.ndarray, Y: np.ndarray, rate: float) -> float:
    return float((t - T[segment(t, T)]) * rate)


def record(s, pose: np.ndarray, joint: str, idx: int, T: np.ndarray, Y: np.ndarray, rate: float) -> list[dict]:
    """Hold the pose while one joint goes through its triangle at one speed, a row per state frame."""
    rows: list[dict] = []
    state, dt, t = s.next_state()
    t0 = t
    while True:
        tr = t - t0
        ts = tr - SETTLE_S
        sweeping = 0.0 <= ts <= T[-1]
        off = float(np.interp(ts, T, Y))
        goal = pose.copy()
        goal[idx] += math.radians(off)
        s.send(goal)
        q = s.joints.q_from_frame(state.pos)
        g = s.mount.gravity(state.gravity_unit)
        roll, pitch = tilt_deg(g)
        row = {"joint": joint, "rate_dps": rate, "t": round(tr, 4), "dt_ms": round(dt * 1e3, 2), "offset_deg": round(off, 3), "tgt_deg": round(math.degrees(float(np.clip(goal[idx], s.lo[idx], s.hi[idx]))), 3),
               "dir": direction(ts, T, Y) if sweeping else 0.0, "since_turn_deg": round(travel_since_turn(ts, T, Y, rate), 2) if sweeping else 0.0,
               "gx": round(float(g[0]), 5), "gy": round(float(g[1]), 5), "gz": round(float(g[2]), 5), "roll_deg": round(roll, 2), "pitch_deg": round(pitch, 2),
               "temp_max": max(state.temp_c), "volt_min_v": state.volt_dv / 10, "flags": int(state.flags)}
        for n, v in zip(s.names, q):
            row[f"q_{n}"] = round(math.degrees(v), 2)
        rows.append(row)
        if ts >= T[-1] + 0.5:
            return rows
        state, dt, t = s.next_state()


def gravity_torque(m: mujoco.MjModel, d: mujoco.MjData, names: list[str], q_rad: np.ndarray, g: np.ndarray, joint: str) -> np.ndarray:
    """N*m the motor must give `joint` to hold each pose, at the trunk's own attitude: the model's trunk stays at the identity and gravity turns."""
    adr = [int(m.joint(n).qposadr[0]) for n in names]
    dof = int(m.joint(joint).dofadr[0])
    out = np.zeros(len(q_rad))
    for k, (q, gv) in enumerate(zip(q_rad, g)):
        d.qpos[:] = m.qpos0
        d.qpos[:3] = (0.0, 0.0, 1.0)
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        d.qpos[adr] = q
        d.qvel[:] = 0.0
        m.opt.gravity[:] = 9.81 * np.asarray(gv, dtype=float) / np.linalg.norm(gv)
        mujoco.mj_forward(m, d)
        out[k] = d.qfrc_bias[dof]
    return out


def pwm_estimate(e_deg: np.ndarray, v_dps: np.ndarray, p: float, d_gain: float) -> np.ndarray:
    """PWM % from the error and speed, by the law read from the bus."""
    e = np.where(np.abs(e_deg) <= DEAD_DEG, 0.0, e_deg)
    return PWM_PER_DEG * (p / REF_P) * e - D_PER_DPS * (d_gain / REF_D) * v_dps


def fit_joint(pwm: np.ndarray, load: np.ndarray, dirn: np.ndarray, rate: np.ndarray | None = None) -> dict:
    """PWM = load / kt + friction * dir + speed term * dir * rate + offset, over samples sliding at a steady speed. With one speed the last term can't be told from friction and is left out."""
    two = rate is not None and float(np.ptp(rate)) > 0.0
    X = np.c_[load, dirn, np.ones_like(load)] if not two else np.c_[load, dirn, np.ones_like(load), dirn * rate]
    b = np.linalg.lstsq(X, pwm, rcond=None)[0]
    r = pwm - X @ b
    swing = float(np.ptp(load))
    ok = swing >= MIN_LOAD_NM and b[0] > 0.0
    return {"kt_nm_per_pct": float(1.0 / b[0]) if ok else float("nan"), "friction_pct": float(b[1]), "offset_pct": float(b[2]), "speed_pct_per_dps": float(b[3]) if two else float("nan"),
            "load_swing_nm": swing, "r2": float(1.0 - (r @ r) / max(float(((pwm - pwm.mean()) ** 2).sum()), 1e-12))}


def loop_half_width(q_deg: np.ndarray, pwm: np.ndarray, dirn: np.ndarray) -> float:
    """Friction with no model at all: half the PWM difference between the two directions, angle by angle."""
    bins = np.round(q_deg / BIN_DEG).astype(int)
    widths = []
    for b in np.unique(bins):
        m = bins == b
        up, down = pwm[m & (dirn > 0)], pwm[m & (dirn < 0)]
        if len(up) >= 3 and len(down) >= 3:
            widths.append(0.5 * (up.mean() - down.mean()))
    return float(np.median(widths)) if widths else float("nan")


def analyse_rows(rows: list[dict], names: list[str], model: mujoco.MjModel, p: float, d_gain: float) -> dict[str, dict]:
    data = mujoco.MjData(model)
    out: dict[str, dict] = {}
    for joint in dict.fromkeys(r["joint"] for r in rows):
        rs = [r for r in rows if r["joint"] == joint and r["dir"] != 0.0 and r["since_turn_deg"] >= SKIP_AFTER_TURN_DEG]
        if len(rs) < 20:
            out[joint] = {"n": len(rs), "skipped": True}
            continue
        q_deg = np.array([[r[f"q_{n}"] for n in names] for r in rs])
        g = np.array([[r["gx"], r["gy"], r["gz"]] for r in rs])
        dirn = np.array([r["dir"] for r in rs])
        rate = np.array([r["rate_dps"] for r in rs])
        j = names.index(joint)
        e = np.array([r["tgt_deg"] for r in rs]) - q_deg[:, j] - dirn * rate * DELAY_S
        pwm = pwm_estimate(e, dirn * rate, p, d_gain)
        load = gravity_torque(model, data, names, np.radians(q_deg), g, joint)
        fit = fit_joint(pwm, load, dirn, rate)
        slow = rate == rate.min()
        fit.update(n=len(rs), friction_loop_pct=loop_half_width(q_deg[slow, j], pwm[slow], dirn[slow]))
        out[joint] = fit
    return out


def model_values(cfg: dict, joint: str) -> tuple[float, float, float]:
    """kp, friction, damping of the model's servo."""
    part = joint.replace("left_", "").replace("right_", "").replace("neck_pitch", "neck")
    a = cfg["actuator"]
    j = a.get("joints", {}).get(part, {})
    return float(j.get("kp", a["kp"])), float(j.get("frictionloss", a["frictionloss"])), float(j.get("damping", a["damping"]))


def kp_from_kt(kt: float) -> float:
    return kt * PWM_PER_DEG * 180.0 / math.pi


def fmt_results(results: dict[str, dict], cfg: dict) -> list[str]:
    lines = [f"{'关节':<16s} {'样本':>5s} {'负载摆幅':>9s} {'力矩系数':>11s} {'等效kp/模型':>13s} {'摩擦%PWM':>9s} {'环宽%':>7s} {'摩擦N·m/模型':>15s} {'阻尼/模型':>13s} {'R²':>5s}"]
    neck = results.get("neck_pitch", {}).get("kt_nm_per_pct", float("nan"))
    for joint, r in results.items():
        if r.get("skipped"):
            lines.append(f"{joint:<16s} 有效样本太少（{r['n']}）")
            continue
        kp_m, f_m, d_m = model_values(cfg, joint)
        kt = r["kt_nm_per_pct"]
        use = neck if math.isfinite(neck) else kt
        kp = f"{kp_from_kt(kt):5.2f}/{kp_m:4.2f}" if math.isfinite(kt) else f"  ? /{kp_m:4.2f}"
        fr = f"{r['friction_pct'] * use:6.4f}/{f_m:6.4f}" if math.isfinite(use) else f"  ?   /{f_m:6.4f}"
        speed = r["speed_pct_per_dps"]
        dm = f"{speed * use * 180.0 / math.pi:6.3f}/{d_m:5.3f}" if math.isfinite(use) and math.isfinite(speed) else f"  ?  /{d_m:5.3f}"
        lines.append(f"{joint:<16s} {r['n']:5d} {r['load_swing_nm'] * 1e3:7.1f}mN {kt * 1e3 if math.isfinite(kt) else float('nan'):8.2f}m/% {kp:>13s} {r['friction_pct']:9.2f} {r['friction_loop_pct']:7.2f} {fr:>15s} {dm:>13s} {r['r2']:5.2f}")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    ap.add_argument("--servos", default=str(rb.SERVOS), help="舵机标定")
    ap.add_argument("--imu", default=str(rb.IMU), help="IMU 安装方向")
    ap.add_argument("--allow-unchecked", action="store_true")
    ap.add_argument("--sim", action="store_true", help="不接硬件（躯干悬在空中）")
    ap.add_argument("--sim-delay", type=float, default=0.028)
    ap.add_argument("--policy", default=POLICY, help="只取它的默认姿态和模型，不跑")
    ap.add_argument("--joints", default=JOINTS, help="按顺序测，名字包含即可，逗号分隔")
    ap.add_argument("--rates", default="3,9", help="往返速度，deg/s，逗号分隔；两档才能把摩擦和速度项分开")
    ap.add_argument("--cycles", type=int, default=1, help="每档速度往返几次")
    ap.add_argument("--ramp", type=float, default=2.0, help="过渡到默认姿态的时间，s")
    ap.add_argument("--tilt-limit", type=float, default=80.0, help="固件倾斜保护，deg（悬空）")
    ap.add_argument("--rate-limit", type=float, default=3.0, help="固件目标限速，rad/s")
    ap.add_argument("--hold-rate", type=float, default=1.0)
    ap.add_argument("--clear-fault", action="store_true")
    ap.add_argument("--yes", action="store_true", help="不等回车")
    ap.add_argument("--p", type=int, default=8000)
    ap.add_argument("--i", type=int, default=None)
    ap.add_argument("--d", type=int, default=600)
    ap.add_argument("--deadband", type=int, default=None)
    ap.add_argument("--acc", type=int, default=0)
    ap.add_argument("--dec", type=int, default=0)
    ap.add_argument("--log", default=None)
    ap.set_defaults(cmd="sysid", floor=False)    # sysid: the sim pins the trunk in the air
    args = ap.parse_args()
    if args.sim and args.port:
        ap.error("--sim 和 --port 只能选一个")
    rates = [float(v) for v in args.rates.split(",") if v.strip()]
    if not rates or min(rates) <= 0.0 or args.cycles < 1:
        ap.error("--rates 要都大于 0，--cycles 至少 1")

    cfg = run_md.load_cfg(Path(args.policy))
    log_path = Path(args.log) if args.log else OUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}{'-sim' if args.sim else ''}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    gains, exit_reason = None, "completed"
    try:
        names, lo, hi, joints, mount, ctrl = run_md.prepare(args, cfg)
        tokens = [t.strip() for t in args.joints.split(",") if t.strip()]
        chosen: list[str] = []
        for t in tokens:
            hit = [n for n in names if t in n]
            if not hit:
                raise CalibrationError(f"--joints：没有名字里含 {t!r} 的关节（关节：{', '.join(names)}）")
            chosen += [n for n in hit if n not in chosen]
        if args.sim:    # the sim's servos are the policy's fit and ignore BIPED_GAINS
            scale = args.p / {**run_md.DEFAULT_SERVO, **ctrl.servo}["p"]
            cfg["actuator"]["kp"] *= scale
            for j in cfg["actuator"]["joints"].values():
                if "kp" in j:
                    j["kp"] *= scale
        link, _ = rb.open_link(args, cfg, joints, mount)
    except (CalibrationError, LinkError) as exc:
        print(f"错误：{exc}")
        return 1
    plans: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = {}
    print(f"机器人必须悬空，脚不碰任何东西。增益 P {args.p} D {args.d} acc {args.acc} dec {args.dec}，速度 {args.rates} °/s，每档往返 {args.cycles} 次。")
    with link:
        s = rb.Session(args, cfg, link, joints, mount, names, lo, hi)
        try:
            rb.checked_start(link, s)      # also sets the session's limits, the servos' own included
            pose = ctrl.start_pose()
            for n in chosen:
                i = names.index(n)
                margin = math.radians(LIMIT_MARGIN_DEG)
                hi_off = min(amp_for(n), math.degrees(s.hi[i] - margin - pose[i]))
                lo_off = max(-amp_for(n), math.degrees(s.lo[i] + margin - pose[i]))
                if hi_off <= 0.0 or lo_off >= 0.0:
                    raise LinkError(f"{n} 的默认姿态离限位太近，没法往返")
                plans[n] = [(r, *triangle(lo_off, hi_off, r, args.cycles)) for r in rates]
            seconds = {n: sum(T[-1] + SETTLE_S + 0.5 for _, T, _ in plans[n]) for n in chosen}
            print("计划：" + "，".join(f"{n} {plans[n][0][2].min():+.0f}~{plans[n][0][2].max():+.0f}°" for n in chosen) + f"；一共约 {sum(seconds.values()):.0f} s。")
            gains = rb.arm_with_gains(link, args, joints)
            print("过渡到默认姿态 ...")
            s.ramp(pose, args.ramp)
            for n in chosen:
                s.hold(pose, f"\n[{n}] 回车开始（{seconds[n]:.0f} s）... ", seconds=0.5)
                print("  往返中，别碰机器人 ...", flush=True)
                got = []
                for r, T, Y in plans[n]:
                    got += record(s, pose, n, names.index(n), T, Y, r)
                rows += got
                print(f"  录完：{len(got)} 帧，躯干俯仰变化 {max(r['pitch_deg'] for r in got) - min(r['pitch_deg'] for r in got):.1f}°，最高温 {max(r['temp_max'] for r in got)}C", flush=True)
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
    # Only now, with the servos off: this outlasts the firmware's 100 ms action timeout.
    results: dict[str, dict] = {}
    if rows:
        model = load_scene(REPO / cfg["model_dir"] / "scene.xml", cfg)
        results = analyse_rows(rows, names, model, args.p, args.d)
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        log_path.with_suffix(".json").write_text(json.dumps(
            {"policy": str(args.policy), "joints": chosen, "rates_dps": rates, "cycles": args.cycles, "sim": bool(args.sim), "exit_reason": exit_reason, "gains": gains, "results": results},
            indent=2, ensure_ascii=False) + "\n")
    print("\n结果（力矩系数 mN·m 每 1% PWM；负载摆幅不够的关节算不出力矩系数；摩擦的 N·m 用颈部的力矩系数换算，模型的值写在斜杠后面）")
    for line in fmt_results(results, cfg):
        print("  " + line)
    print(f"结束原因 : {exit_reason}")
    if rows:
        print(f"日志     : {log_path}")
    return 0 if exit_reason == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
