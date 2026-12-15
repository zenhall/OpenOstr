#!/usr/bin/env python3
"""Test vectors for the on-board policy's native test (scripts/test_md_onboard_native.sh).

Writes, into --out-dir, md_policies.h (the exporter's multi-policy header: A, and B and C when given; random policies
of the real shape when none are, each with a different default pose) and vectors.txt:

    SETUP policy_id counts_per_rad zero*11 sign*11 slot*11 mount*9
    ROLE r                 # policy r (1 A, 2 B, 3 C) takes over: MdOnboard.set_net + Handover (no reset)
    STEP reset counts*15 gyro_chip*3 gravity_chip*3 dt cmd*3  obs*42 action*11 float_action*11 target_counts*11
    OBS role obs*42 action*11 float_action*11

The STEP sequence runs A, then hands over A -> C -> B -> A as the recovery mode does (md_modes.h): after a hand-over
the new policy sees its own default pose, its own last action from 0 and the joint speed continuing from the previous
reading (runs/diag_1130_v16/chain.py). B and C get command 0 there, A its walk command.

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
from ostrbot.md_onboard import log_observations, quantize, write_policies_header  # noqa: E402
from ostrbot.md_policy import MdController, MdPolicy  # noqa: E402
from ostrbot.servo_setup import EM3  # noqa: E402

JOINTS = ['left_hip_yaw', 'left_hip_roll', 'left_hip_pitch', 'left_knee', 'left_ankle', 'right_hip_yaw',
          'right_hip_roll', 'right_hip_pitch', 'right_knee', 'right_ankle', 'neck_pitch']
DEFAULT = [0.0, 0.0, 1.14973626, -1.65192417, -0.5021879, -0.0, -0.0, -1.14973626, 1.65192417, 0.5021879, 0.0]


def random_policy(path: Path, seed: int = 7, pose_shift: float = 0.0) -> Path:
    """A policy_N.npz of the real shape with weights of the trained ones' scale (~0.05-0.2)."""
    rng = np.random.default_rng(seed)
    dims = [42, 512, 256, 128, 11]
    d = {"obs_normalizer._mean": rng.normal(0, 0.3, (1, 42)),
         "obs_normalizer._std": np.abs(rng.normal(0.5, 0.3, (1, 42))) + 0.01}
    d["obs_normalizer._var"] = d["obs_normalizer._std"] ** 2
    for k, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        # The output layer smaller: the last action is an input, and a random net's loop through it can diverge
        # (seen: 1e9 within 50 steps), which tests nothing.
        gain = 0.25 if k == len(dims) - 2 else 1.0
        d[f"mlp.{2 * k}.weight"] = rng.normal(0, gain / np.sqrt(a), (b, a))
        d[f"mlp.{2 * k}.bias"] = rng.normal(0, 0.05, b)
    meta = {"joints": JOINTS, "default_pose": [d + pose_shift * (k % 3 - 1) for k, d in enumerate(DEFAULT)],
            "action_scale": 1.0, "control_dt": 0.02,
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
    ap.add_argument("--policy", default=None, help="A 的 policy_N.npz；不给就用随机的同形状策略（A、B、C 三个）")
    ap.add_argument("--b", default=None, help="B 的 policy_N.npz")
    ap.add_argument("--c", default=None, help="C 的 policy_N.npz")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--logs", default=str(REPO_ROOT / "runs" / "biped_real" / "*-md.csv"))
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.policy:
        paths = {"A": Path(args.policy)}
        if args.b:
            paths["B"] = Path(args.b)
        if args.c:
            paths["C"] = Path(args.c)
    else:
        paths = {"A": random_policy(out / "random_A.npz", 7, 0.0), "B": random_policy(out / "random_B.npz", 8, 0.15),
                 "C": random_policy(out / "random_C.npz", 9, -0.2)}
    policies = {r: MdPolicy(p) for r, p in paths.items()}
    files = sorted(glob.glob(args.logs))[-20:] if args.logs else []
    meta_a = policies["A"].meta
    logged = [log_observations(Path(f), meta_a) for f in files]
    logged = np.vstack([o for o in logged if len(o)]) if any(len(o) for o in logged) else np.zeros((0, 42))
    nets = {r: quantize(p, logged[::2]) for r, p in paths.items()}
    write_policies_header(nets, out / "md_policies.h")
    role_code = {"A": 1, "B": 2, "C": 3}

    rng = np.random.default_rng(3)
    names = meta_a["joints"]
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

    lines = [f"SETUP {nets['A'].policy_id} {joints.counts_per_rad:.9g} {fmt(zero)} {fmt(sign)} {fmt(slots)} {fmt(R)}"]
    # The recovery chain's order, as far as the roles given go. One MdController per policy (its own default pose and
    # last action); at a hand-over the new one takes the previous reading for its joint speed and starts its last
    # action at 0.
    order = [r for r in ("A", "C", "B", "A") if r in nets]
    seg = max(1, args.steps // len(order))
    ctrls = {r: MdController(None, policy=net) for r, net in nets.items()}
    role = None
    for k in range(args.steps):
        t = 0.02 * k
        want = order[min(k // seg, len(order) - 1)]
        base = np.asarray(policies["A"].meta["default_pose"])
        q = base + 0.35 * np.sin(2 * np.pi * (0.7 + 0.13 * np.arange(n)) * t + np.arange(n))
        counts = np.zeros(15, dtype=int)
        counts[slots] = joints.counts_from_q(q)
        counts[[s for s in range(15) if s not in slots]] = rng.integers(0, 3001, 15 - n)
        tilt = np.radians([8 * np.sin(1.3 * t), 6 * np.cos(0.9 * t)])
        g_trunk = np.array([np.sin(tilt[1]), -np.sin(tilt[0]) * np.cos(tilt[1]), -np.cos(tilt[0]) * np.cos(tilt[1])])
        g_chip = f32(R.T @ g_trunk * rng.uniform(0.97, 1.03))
        w_chip = f32(R.T @ rng.normal(0, 0.8, 3))
        dt = float(np.float32(0.02 + rng.uniform(-0.002, 0.004)))
        cmd = f32([0.15 * min(1.0, t / 2), 0.05 * np.sin(t), -0.2 * np.cos(0.5 * t)]) if want == "A" else np.zeros(3)
        qm = joints.q_from_frame(counts)
        reset = k == 0
        if reset:
            ctrls[want].reset(qm)
        elif want != role:
            lines.append(f"ROLE {role_code[want]}")
            ctrls[want].q_prev = ctrls[role].q_prev.copy()
            ctrls[want].last_action = np.zeros(n)
        if k == 0:
            lines.append(f"ROLE {role_code[want]}")
        role = want
        target, a, obs = ctrls[role].step(mount.gravity(g_chip), mount.gyro(w_chip), qm, dt, cmd)
        fa = policies[role](obs)
        lines.append(f"STEP {int(reset)} {fmt(counts)} {fmt(w_chip)} {fmt(g_chip)} {dt:.9g} {fmt(cmd)}  "
                     f"{fmt(obs)} {fmt(a)} {fmt(fa)} {fmt(joints.counts_from_q(target))}")
    rec = 0
    for r, net in nets.items():
        pol = policies[r]
        obs_set = logged[1::2][:400] if len(logged) else pol.mean + pol.std * rng.standard_normal((400, 42))
        for o in obs_set:
            lines.append(f"OBS {role_code[r]} {fmt(o)} {fmt(net(o))} {fmt(pol(o))}")
            rec += 1
    (out / "vectors.txt").write_text("\n".join(lines) + "\n")
    print(f"{out}: {', '.join(f'{r} {Path(paths[r]).name} 0x{nets[r].policy_id:08X}' for r in nets)}; "
          f"{args.steps} steps over {'->'.join(order)}, {rec} recorded observations "
          f"({'robot logs' if len(logged) else 'random'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
