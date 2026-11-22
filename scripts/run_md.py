#!/usr/bin/env python3
"""robot v14 实机：跑从 microduck 策略微调来的策略（scripts/md_ft，docs/results/2026-11-07-microduck-finetune.md）。

和 scripts/run_biped.py 并存。run_biped.py 没有改动，继续跑参考步态那一代策略（*_ft1、*_side_ft4、*_acc0_g1）；这里只跑
policy_<迭代>.npz。通信、标定、ARM、过渡姿态、限位、增益都直接用 run_biped.py 的那些函数，这个文件只换策略和指令。

和旧策略的区别：没有参考步态、没有时钟；默认姿态（蹲姿，髋侧摆放平鞋底）+ 动作 × 1 rad，不滤波；指令是 vx、vy、wz。
固件：现有的 `biped` 就能跑；`biped_md` 只是多发一帧舵机速度寄存器（只记日志，策略不用，见 docs/09 §3）。

    python scripts/run_md.py --sim walk --policy runs/md_v14/<tag>/policy_N.npz --vx 0.1 --yes       # 全流程在仿真里跑一遍
    python scripts/run_md.py --port /dev/cu.usbserial-XXXX walk --policy ... --shadow               # 不 ARM，只看它想发什么
    python scripts/run_md.py --port /dev/cu.usbserial-XXXX stand --policy ...                       # 上力矩，站好（不跑策略）
    python scripts/run_md.py --port /dev/cu.usbserial-XXXX walk --policy ... --vx 0.1               # 会动

默认增益取策略文件里训练时的值（P/D/acc/dec）。先悬空，再落地。P 8000 只靠 PD 站不住，落地时用 --start-after 0，手托着机身、到位后策略马上接管。Ctrl-C 随时失能；固件的 100ms 动作超时、关节限位、倾斜保护都在。
走完 --seconds 后指令回 0，策略继续跑（它自己会站住），回车才失能：这种策略停在半步时冻结目标会倒。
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
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_biped as rb  # noqa: E402
from ostrbot.biped_io import tilt_deg  # noqa: E402
from ostrbot.link import DEFAULT_BAUD, LinkError  # noqa: E402
from ostrbot.md_policy import MdController, MdPolicy  # noqa: E402
from ostrbot.walk_obs import HeadingEstimator, wrap_angle  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "robot_v14_md.yaml"
# Trained without a target rate limit: the firmware's slew must not get in the way.
RATE_LIMIT = 100.0
DEFAULT_SERVO = {"p": 16000, "d": 600, "acc": 0, "dec": 0}


def load_cfg(policy: Path) -> dict:
    """The CPU env and limits this policy was made for: its file names them (scripts/md_ft/export_md.py); md_v14_k and older don't."""
    config = MdPolicy(Path(policy)).meta.get("config")
    return yaml.safe_load(((REPO_ROOT / config) if config else CONFIG).read_text())


def scale_gravity(g: np.ndarray, scale: float) -> np.ndarray:
    """The gravity reading with its deviation from upright times `scale`, back to unit length: what --gravity-scale shows the policy."""
    if scale == 1.0:
        return g
    upright = np.array([0.0, 0.0, -1.0])
    out = upright + scale * (np.asarray(g, dtype=np.float64) - upright)
    return out / np.linalg.norm(out)


def lead_gravity(g: np.ndarray, gyro: np.ndarray, seconds: float) -> np.ndarray:
    """The gravity reading extrapolated `seconds` ahead with the gyro (a fixed world vector in the trunk frame: dg/dt = -w x g): what --gravity-lead shows the policy."""
    if seconds == 0.0:
        return g
    g = np.asarray(g, dtype=np.float64)
    out = g - seconds * np.cross(np.asarray(gyro, dtype=np.float64), g)
    return out / np.linalg.norm(out)


class JointFreeze:
    """--freeze: the named joints stop following the policy after `after` seconds and hold the mean of the policy's target until then. The policy
    itself goes on as before, last action included: only what reaches those servos changes. One way to see which joints feed an oscillation."""

    def __init__(self, names, spec: str, after: float):
        tokens = [t.strip() for t in spec.split(",") if t.strip()]
        self.mask = np.zeros(len(names), dtype=bool)
        for t in tokens:
            hit = np.array([t in n for n in names])
            if not hit.any():
                raise rb.CalibrationError(f"--freeze：没有名字里含 {t!r} 的关节（关节：{', '.join(names)}）")
            self.mask |= hit
        self.names = [n for n, m in zip(names, self.mask) if m]
        self.after = after
        self.sum = np.zeros(len(names))
        self.n = 0
        self.held: np.ndarray | None = None

    def __call__(self, target: np.ndarray, t: float) -> np.ndarray:
        if not self.mask.any():
            return target
        if t < self.after:
            self.sum += target
            self.n += 1
            return target
        if self.held is None:
            self.held = self.sum / self.n if self.n else target.copy()
        out = target.copy()
        out[self.mask] = self.held[self.mask]
        return out


def prepare(args, cfg):
    names, lo, hi = rb.model_joints(cfg)
    joints = rb.load_joints(args, names)
    mount = rb.ImuMount.load(Path(args.imu))
    if not mount.measured:
        msg = f"IMU 安装方向未标定（{args.imu}），先跑 `run_biped.py imu`"
        if not args.sim:
            raise rb.CalibrationError(msg)
        print(f"[sim] {msg}；仿真里按单位阵")
    ctrl = MdController(Path(args.policy))
    if ctrl.names != names:
        raise rb.CalibrationError(f"策略的关节顺序与模型不一致：{ctrl.names}")
    servo = {**DEFAULT_SERVO, **ctrl.servo}
    for k, v in servo.items():       # what training assumed, unless given on the command line
        if getattr(args, k) is None:
            setattr(args, k, v)
    return names, lo, hi, joints, mount, ctrl


def cmd_stand(args, cfg) -> int:
    names, lo, hi, joints, mount, ctrl = prepare(args, cfg)
    link, _ = rb.open_link(args, cfg, joints, mount)
    with link:
        s = rb.Session(args, cfg, link, joints, mount, names, lo, hi)
        rb.checked_start(link, s)
        pose = ctrl.start_pose()
        rb.arm_with_gains(link, args, joints)
        print("过渡到默认姿态 ...")
        try:
            s.ramp(pose, args.ramp)
            q = s.hold(pose, None, seconds=0.5)
            s.tracking_report(pose, q)
            rb.hold_with_status(s, pose, args)
        finally:
            link.disarm()
            print("DISARMED")
        rb.print_logs(link)
    return 0


def cmd_walk(args, cfg) -> int:
    names, lo, hi, joints, mount, ctrl = prepare(args, cfg)
    goal = np.array([args.vx, args.vy, args.wz])
    freeze = JointFreeze(names, args.freeze, args.freeze_after)
    link, port = rb.open_link(args, cfg, joints, mount)
    print(f"策略 {args.policy}，指令 vx {args.vx:+.2f} m/s vy {args.vy:+.2f} m/s wz {args.wz:+.2f} rad/s，"
          f"{'SHADOW：不会动' if args.shadow else 'LIVE：会动'}" + (f"，重力偏差 ×{args.gravity_scale:g}" if args.gravity_scale != 1.0 else "")
          + (f"，重力超前 {args.gravity_lead:g} ms" if args.gravity_lead != 0.0 else "")
          + (f"，{args.freeze_after:g} s 后冻结 {', '.join(freeze.names)}" if freeze.names else ""))
    log_path = Path(args.log) if args.log else (
        REPO_ROOT / "runs" / "biped_real" / f"{time.strftime('%Y%m%d-%H%M%S')}-md{'-sim' if args.sim else ''}.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exit_reason, gains, xy0 = "completed", None, None
    with link:
        s = rb.Session(args, cfg, link, joints, mount, names, lo, hi)
        if not args.shadow:
            rb.checked_start(link, s)
            pose = ctrl.start_pose()
            gains = rb.arm_with_gains(link, args, joints)
            print("过渡到默认姿态 ...")
        try:
            if not args.shadow:
                s.ramp(pose, args.ramp)
                if args.start_after is not None:
                    print(f"到位，{args.start_after:g} s 后策略接管，扶稳机器人 ...", flush=True)
                    s.hold(pose, None, seconds=args.start_after)
                else:
                    s.hold(pose, "已站好。把机器人放到地上，回车开始 ... ", seconds=0.5)
            state, _, t = s.next_state()
            roll0, pitch0 = tilt_deg(mount.gravity(state.gravity_unit))
            print(f"起步时躯干 roll {roll0:+.1f}° pitch {pitch0:+.1f}°")
            if not args.shadow and math.hypot(roll0, pitch0) > args.max_start_tilt:
                raise LinkError(f"起步时躯干倾斜 {math.hypot(roll0, pitch0):.0f}°，超过 --max-start-tilt {args.max_start_tilt:.0f}°："
                                "把机器人竖直拿稳再来（或者 IMU 标定不对）")
            ctrl.reset(joints.q_from_frame(state.pos))
            heading = HeadingEstimator()   # IMU-integrated, as the reference-gait policies' heading input
            t0 = t
            xy0 = None if port is None else port.trunk_xy
            stopping = False
            walking_started = False
            while True:
                state, dt, t = s.next_state()
                tw = t - t0
                walk_t = tw - args.settle_seconds
                if walk_t < 0.0:
                    cmd = np.zeros(3)
                elif walk_t < args.seconds:
                    if not walking_started:
                        walking_started = True
                        if args.reset_at_walk:
                            ctrl.reset(joints.q_from_frame(state.pos))
                        print("开始行走" + ("（清零上一帧动作）" if args.reset_at_walk else ""), flush=True)
                    cmd = goal * min(1.0, walk_t / max(args.cmd_ramp, 1e-6))
                else:
                    # Command 0 and the policy keeps running: it stands by itself. Holding its last target instead (what
                    # run_biped.py does at the end of a reference-gait walk) leaves it frozen mid-step, and it falls over.
                    cmd = np.zeros(3)
                    if not stopping:
                        stopping = True
                        if not args.yes and not args.shadow:
                            print("指令回 0，策略继续跑、自己站着。扶住机器人，回车失能 ... ", end="", flush=True)
                    if args.yes or args.shadow:
                        if walk_t >= args.seconds + args.stop_seconds:
                            break
                    elif rb.stdin_ready():
                        sys.stdin.readline()
                        break
                q = joints.q_from_frame(state.pos)
                g = mount.gravity(state.gravity_unit)
                w = mount.gyro(state.gyro_rad_s)
                yaw = heading.update(g, w, dt if dt > 0 else ctrl.dt)
                if args.heading_gain > 0.0 and args.wz == 0.0 and np.any(cmd[:2] != 0.0):
                    # The policy turns as told (wz 0.5 rad/s -> 0.57 in sim) but drifts 0-30 deg/s on its own: hold the start
                    # heading the way microduck's heading command does, wz from the heading error.
                    cmd = cmd.copy()
                    cmd[2] = float(np.clip(-args.heading_gain * wrap_angle(yaw), -args.heading_wz_max, args.heading_wz_max))
                g_seen = scale_gravity(lead_gravity(g, w, args.gravity_lead * 1e-3), args.gravity_scale)
                target, a, _ = ctrl.step(g_seen, w, q, dt if dt > 0 else ctrl.dt, cmd)
                target = freeze(target, tw)
                if not args.shadow:
                    s.send(target)
                roll, pitch = tilt_deg(g)
                roll_seen, pitch_seen = tilt_deg(g_seen)
                row = {"t": round(tw, 4), "dt_ms": round(dt * 1e3, 2), "t_us": state.t_us, "cycle_ms": state.cycle_us / 1e3,
                       "vx": round(float(cmd[0]), 3), "vy": round(float(cmd[1]), 3), "wz": round(float(cmd[2]), 3),
                       "heading_deg": round(math.degrees(yaw), 2),
                       "roll_deg": round(roll, 2), "pitch_deg": round(pitch, 2),
                       "roll_seen_deg": round(roll_seen, 2), "pitch_seen_deg": round(pitch_seen, 2), "flags": int(state.flags),
                       "temp_max": max(state.temp_c), "pos_valid": state.pos_valid, "volt_min_v": state.volt_dv / 10}
                for n, v, tv, av in zip(names, q, target, a):
                    row[f"q_{n}"] = round(math.degrees(v), 2)
                    row[f"tgt_{n}"] = round(math.degrees(tv), 2)
                    row[f"a_{n}"] = round(float(av), 3)
                for n, v in zip(joints.held_names, joints.held_offsets(state.pos)):
                    row[f"held_{n}"] = round(math.degrees(v), 2)
                # biped_md firmware: the velocity register, raw, to compare with the encoder difference. Not an input.
                vel = link.last_servo_vel
                if vel is not None and args.log_servo_vel:
                    for n, slot in zip(names, joints.slots):
                        row[f"velreg_{n}"] = vel.vel[slot]
                row.update({f"gyro_{k}": round(float(v), 3) for k, v in zip("xyz", w)})
                s.rows.append(row)
        except KeyboardInterrupt:
            exit_reason = "Ctrl-C"
            print("\nCtrl-C")
        except LinkError as exc:
            exit_reason = str(exc)
            print(f"\n中止：{exc}")
        finally:
            if not args.shadow:
                link.disarm()
                print("DISARMED")
        rb.print_logs(link)
    if s.rows:
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(s.rows[0].keys()))
            writer.writeheader()
            writer.writerows(s.rows)
        log_path.with_suffix(".json").write_text(json.dumps(
            {"policy": str(args.policy), "goal": goal.tolist(), "seconds": args.seconds, "shadow": bool(args.shadow), "sim": bool(args.sim),
             "exit_reason": exit_reason, "settle_seconds": args.settle_seconds, "reset_at_walk": args.reset_at_walk,
             "cmd_ramp_seconds": args.cmd_ramp, "heading_gain": args.heading_gain, "rate_limit_rad_s": args.rate_limit, "tilt_limit_deg": args.tilt_limit, "gains": gains,
             "gravity_scale": args.gravity_scale, "gravity_lead_ms": args.gravity_lead, "freeze": freeze.names, "freeze_after_s": args.freeze_after},
            indent=2, ensure_ascii=False) + "\n")
    print()
    print(f"结束原因   : {exit_reason}")
    print(f"控制步     : {len(s.rows)}，丢状态帧 {s.gaps}，动作被拒 {s.rejects}")
    if s.rows:
        dts = np.array([r["dt_ms"] for r in s.rows[1:]])
        if len(dts):
            print(f"帧间隔     : 中位 {np.median(dts):.1f}ms，最大 {dts.max():.1f}ms")
        if s.latency:
            lat = np.array(s.latency) * 1e3
            print(f"收帧到发目标: 中位 {np.median(lat):.2f}ms，p99 {np.percentile(lat, 99):.2f}ms")
        s.timing_report()
        rolls, pitches = np.abs([r["roll_deg"] for r in s.rows]), np.abs([r["pitch_deg"] for r in s.rows])
        print(f"躯干倾斜   : |roll| 均值 {rolls.mean():.1f}° 最大 {rolls.max():.1f}°，|pitch| 均值 {pitches.mean():.1f}° 最大 {pitches.max():.1f}°")
        print(f"舵机温度   : 最高 {max(r['temp_max'] for r in s.rows)}C")
    if port is not None and xy0 is not None:
        d = port.trunk_xy - xy0
        print(f"[sim] 位移 x {d[0]:+.3f} m，y {d[1]:+.3f} m")
    print(f"日志       : {log_path}")
    return 0 if exit_reason == "completed" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    ap.add_argument("--servos", default=str(rb.SERVOS), help="舵机标定")
    ap.add_argument("--imu", default=str(rb.IMU), help="IMU 安装方向")
    ap.add_argument("--allow-unchecked", action="store_true")
    ap.add_argument("--sim", action="store_true", help="不接硬件：对面换成仿真的机器人和固件")
    ap.add_argument("--sim-delay", type=float, default=0.028, help="仿真里采样到舵机动作的延迟，s")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, helptext in (("stand", "上力矩，过渡到默认姿态并保持，不跑策略"), ("walk", "跑策略")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--policy", required=True, help="runs/md_v14/<tag>/policy_<迭代>.npz")
        p.add_argument("--ramp", type=float, default=1.5, help="过渡到默认姿态的时间，s")
        p.add_argument("--tilt-limit", type=float, default=45.0, help="固件倾斜保护，deg")
        p.add_argument("--rate-limit", type=float, default=RATE_LIMIT, help="固件目标限速，rad/s（训练时没有限速）")
        p.add_argument("--hold-rate", type=float, default=1.0, help="不受策略控制的舵机转向零位的速度，rad/s")
        p.add_argument("--clear-fault", action="store_true")
        p.add_argument("--yes", action="store_true", help="不等回车（仿真/脚本用）")
        for g in ("p", "i", "d", "deadband", "acc", "dec"):
            p.add_argument(f"--{g}", type=int, default=None, help="舵机增益；不给 P/D/acc/dec 时用策略训练时的值")
        if name == "stand":
            p.add_argument("--seconds", type=float, default=3.0, help="--yes 时保持多久")
        else:
            p.add_argument("--vx", type=float, default=0.0, help="前进，m/s")
            p.add_argument("--vy", type=float, default=0.0, help="向左，m/s")
            p.add_argument("--wz", type=float, default=0.0, help="逆时针转，rad/s")
            p.add_argument("--seconds", type=float, default=10.0)
            p.add_argument("--reset-at-walk", action="store_true", help="从零速度站立切到行走时重置策略上一帧动作（诊断用）")
            p.add_argument("--settle-seconds", type=float, default=0.0,
                           help="行走前以零速度运行策略的时间，s；板端对照用 3")
            p.add_argument("--cmd-ramp", type=float, default=2.0, help="指令从 0 爬到目标的时间，s")
            p.add_argument("--heading-gain", type=float, default=2.0,
                           help="保持起步航向：wz = -增益 × 航向误差（IMU 积分），rad/s 每 rad；0 = 不保持；给了 --wz 时不用")
            p.add_argument("--heading-wz-max", type=float, default=0.5, help="保持航向时 wz 的上限，rad/s")
            p.add_argument("--gravity-scale", type=float, default=1.0,
                           help="策略看到的重力偏差（躯干倾斜）乘这个系数，0–1；倾斜保护和日志仍用真实值")
            p.add_argument("--gravity-lead", type=float, default=0.0,
                           help="策略看到的重力用陀螺外推这么多 ms（先超前再乘 --gravity-scale），0–60；倾斜保护和 pitch_deg 仍用真实值")
            p.add_argument("--freeze", default="", help="这些关节不再跟策略，名字包含即可，逗号分隔，比如 neck、ankle、left_ankle,knee；策略照跑，tgt_ 记的是实际发出的目标，a_ 仍是策略的输出")
            p.add_argument("--freeze-after", type=float, default=1.0, help="跑策略多少秒后开始冻结，冻结值是这段时间策略目标的平均，s")
            p.add_argument("--stop-seconds", type=float, default=2.0, help="--yes/--shadow 时指令回 0 后继续跑策略的时间，s；否则跑到回车")
            p.add_argument("--shadow", action="store_true", help="不 ARM、不发动作")
            p.add_argument("--start-after", type=float, default=None, help="到默认姿态后保持这么多秒就开始跑策略，不等回车（0 = 马上）。P 8000 下只靠 PD 站不住，放地上要这样启动")
            p.add_argument("--max-start-tilt", type=float, default=25.0, help="开始时躯干倾斜超过这个角度就不跑策略，deg")
            p.add_argument("--log", default=None)
            p.add_argument("--log-servo-vel", action="store_true", help="biped_md 固件：把舵机速度寄存器也记进日志")
    args = ap.parse_args()
    if args.sim and args.port:
        ap.error("--sim 和 --port 只能选一个")
    if args.cmd == "walk" and (not math.isfinite(args.settle_seconds) or args.settle_seconds < 0.0):
        ap.error("--settle-seconds 必须是非负有限数")
    if args.cmd == "walk" and not 0.0 <= args.gravity_scale <= 1.0:
        ap.error("--gravity-scale 要在 0 到 1 之间")
    if args.cmd == "walk" and not 0.0 <= args.gravity_lead <= 60.0:
        ap.error("--gravity-lead 要在 0 到 60 ms 之间")
    if args.cmd == "walk" and args.freeze_after < 0.0:
        ap.error("--freeze-after 不能是负数")
    cfg = load_cfg(Path(args.policy))
    try:
        return {"stand": cmd_stand, "walk": cmd_walk}[args.cmd](args, cfg)
    except (rb.CalibrationError, LinkError) as exc:
        print(f"错误：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
