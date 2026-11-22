#!/usr/bin/env python3
"""Test vectors for the on-board policy's native test (scripts/test_md_onboard_native.sh).

Writes, into --out-dir, md_policy_weights.h (the exporter's header for --policy, or for a random policy of the real
shape when none is given) and vectors.txt:

    SETUP policy_id counts_per_rad zero*11 sign*11 slot*11 mount*9
    STEP reset counts*15 gyro_chip*3 gravity_chip*3 dt cmd*3  obs*42 action*11 float_action*11 target_counts*11
    OBS obs*42 action*11 float_action*11

STEP expectations come from what scripts/run_md.py does on the Mac: JointMap.q_from_frame, ImuMount.gravity/gyro,
MdController.step with the board's net (ostrbot/md_onboard.py OnboardNet), JointMap.counts_from_q. `float_action` is
the float policy (MdPolicy) on the same observation. OBS lines are recorded robot observations (run_md.py logs) or
random ones, through the net alone.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ostrbot.biped_io import ImuMount, JointMap  # noqa: E402
from ostrbot.md_onboard import log_observations, quantize, write_header  # noqa: E402
from ostrbot.md_policy import EPS, MdController, MdPolicy  # noqa: E402
from ostrbot.servo_setup import EM3  # noqa: E402

JOINTS = ['left_hip_yaw', 'left_hip_roll', 'left_hip_pitch', 'left_knee', 'left_ankle', 'right_hip_yaw',
          'right_hip_roll', 'right_hip_pitch', 'right_knee', 'right_ankle', 'neck_pitch']
DEFAULT = [0.0, 0.0, 1.14973626, -1.65192417, -0.5021879, -0.0, -0.0, -1.14973626, 1.65192417, 0.5021879, 0.0]


def random_policy(path: Path, seed: int = 7) -> Path:
    """A policy_N.npz of the real shape with weights of the trained ones' scale (~0.05-0.2)."""
    rng = np.random.default_rng(seed)
    dims = [42, 512, 256, 128, 11]
    d = {"obs_normalizer._mean": rng.normal(0, 0.3, (1, 42)),
         "obs_normalizer._std": np.abs(rng.normal(0.5, 0.3, (1, 42))) + 0.01}
    d["obs_normalizer._var"] = d["obs_normalizer._std"] ** 2
    for k, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        d[f"mlp.{2 * k}.weight"] = rng.normal(0, 1.0 / np.sqrt(a), (b, a))
        d[f"mlp.{2 * k}.bias"] = rng.normal(0, 0.05, b)
    meta = {"joints": JOINTS, "default_pose": DEFAULT, "action_scale": 1.0, "control_dt": 0.02,
            "servo": {"p": 16000, "d": 600, "acc": 0, "dec": 0}}
    np.savez(path, meta=json.dumps(meta), **d)
    return path


def f32(x):
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def fmt(values) -> str:
    return " ".join(f"{float(v):.9g}" if isinstance(v, (float, np.floating)) else str(int(v))
                    for v in np.asarray(values).ravel().tolist())


def rotation(rng) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default=None, help="policy_N.npz；不给就用一个随机的同形状策略")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--logs", default=str(REPO_ROOT / "runs" / "biped_real" / "*-md.csv"))
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    policy_path = Path(args.policy) if args.policy else random_policy(out / "random_policy.npz")
    policy = MdPolicy(policy_path)
    files = sorted(glob.glob(args.logs))[-20:] if args.logs else []
    logged = [log_observations(Path(f), policy.meta) for f in files]
    logged = np.vstack([o for o in logged if len(o)]) if any(len(o) for o in logged) else np.zeros((0, 42))
    net = quantize(policy_path, logged[::2])
    write_header(net, out / "md_policy_weights.h")

    rng = np.random.default_rng(3)
    names = policy.meta["joints"]
    n = len(names)
    # A calibration like the robot's: zeros near the centre, mixed signs, the policy joints in slots 0..10 but
    # permuted, so a slot mix-up cannot pass.
    slots = rng.permutation(15)[:n]
    zero = f32(rng.uniform(1300, 1700, n))
    sign = rng.choice([-1.0, 1.0], n)
    joints = JointMap(names=list(names), ids=np.arange(1, n + 1), zero=zero, sign=sign,
                      counts_per_rad=float(np.float32(EM3.counts_per_rad)), slots=slots)
    R = f32(rotation(rng))
    mount = ImuMount(R, measured=True)
    ctrl = MdController(None, policy=net)
    default = np.asarray(policy.meta["default_pose"])

    lines = [f"SETUP {net.policy_id} {joints.counts_per_rad:.9g} {fmt(zero)} {fmt(sign)} {fmt(slots)} {fmt(R)}"]
    worst = 0.0
    for k in range(args.steps):
        t = 0.02 * k
        reset = k == 0 or k == args.steps // 2
        q = default + 0.35 * np.sin(2 * np.pi * (0.7 + 0.13 * np.arange(n)) * t + np.arange(n))
        counts = np.zeros(15, dtype=int)
        counts[slots] = joints.counts_from_q(q)
        counts[[s for s in range(15) if s not in slots]] = rng.integers(0, 3001, 15 - n)
        tilt = np.radians([8 * np.sin(1.3 * t), 6 * np.cos(0.9 * t)])
        g_trunk = np.array([np.sin(tilt[1]), -np.sin(tilt[0]) * np.cos(tilt[1]), -np.cos(tilt[0]) * np.cos(tilt[1])])
        g_chip = f32(R.T @ g_trunk * rng.uniform(0.97, 1.03))
        w_chip = f32(R.T @ rng.normal(0, 0.8, 3))
        dt = float(np.float32(0.02 + rng.uniform(-0.002, 0.004)))
        cmd = f32([0.15 * min(1.0, t / 2), 0.05 * np.sin(t), -0.2 * np.cos(0.5 * t)])
        qm = joints.q_from_frame(counts)
        if reset:
            ctrl.reset(qm)
        target, a, obs = ctrl.step(mount.gravity(g_chip), mount.gyro(w_chip), qm, dt, cmd)
        fa = policy(obs)
        worst = max(worst, float(np.abs(fa - a).max()))
        lines.append(f"STEP {int(reset)} {fmt(counts)} {fmt(w_chip)} {fmt(g_chip)} {dt:.9g} {fmt(cmd)}  "
                     f"{fmt(obs)} {fmt(a)} {fmt(fa)} {fmt(joints.counts_from_q(target))}")
    rec = logged[1::2][:400] if len(logged) else policy.mean + policy.std * rng.standard_normal((400, 42))
    for o in rec:
        lines.append(f"OBS {fmt(o)} {fmt(net(o))} {fmt(policy(o))}")
    (out / "vectors.txt").write_text("\n".join(lines) + "\n")
    print(f"{out}: policy {policy_path.name} id 0x{net.policy_id:08X}, {args.steps} steps, {len(rec)} recorded "
          f"observations ({'robot logs' if len(logged) else 'random'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
