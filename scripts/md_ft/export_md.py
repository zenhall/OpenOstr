#!/usr/bin/env python3
"""A checkpoint of train_md.py -> policy_<iter>.npz next to it: what scripts/run_md.py and the evaluation scripts load.

The arrays are the actor's with the normalizer in them (the mistake microduck's AGENTS.md warns about is losing it), plus the
joint names, the default pose and the action scale. No torch, onnx or mjlab needed to run it.

    <mjlab python> scripts/md_ft/export_md.py runs/md_v14/TAG/model_N.pt
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> int:
    import torch
    import v14_robot
    import warm_start

    pt = Path(sys.argv[1])
    it = re.search(r"model_(\d+)\.pt$", pt.name).group(1)
    sd = torch.load(pt, map_location="cpu", weights_only=False)["actor_state_dict"]
    a = {k: v.cpu().numpy().astype(np.float64) for k, v in sd.items() if k.startswith(("mlp.", "obs_normalizer._"))}
    # the same MLP by hand against the checkpoint's own numbers
    obs = np.random.default_rng(0).normal(0.0, 0.5, (32, 42))
    x = torch.as_tensor(obs, dtype=torch.float32)
    x = (x - sd["obs_normalizer._mean"]) / (sd["obs_normalizer._std"] + warm_start.EPS)
    for k in (0, 2, 4):
        x = torch.nn.functional.elu(x @ sd[f"mlp.{k}.weight"].T + sd[f"mlp.{k}.bias"])
    x = x @ sd["mlp.6.weight"].T + sd["mlp.6.bias"]
    err = float(np.abs(warm_start.forward(a, obs) - x.numpy()).max())
    if err > 1e-4:
        raise SystemExit(f"hand MLP differs from the checkpoint by {err}")
    out = pt.with_name(f"policy_{it}.npz")
    run_meta = json.loads((pt.parent / "meta.json").read_text())
    args = run_meta["args"]
    # The servo settings the plant stands for, and the CPU env that matches them: run_md.py and eval_md.py read both from here.
    pl = v14_robot.plant(args.get("plant", "measured"))
    # The run's own default pose (train_md --default-pose, 2026-11-30); runs before that used v14_robot.DEFAULT_POSE.
    pose = run_meta.get("default_pose") or v14_robot.DEFAULT_POSE
    meta = {"joints": warm_start.JOINTS, "default_pose": [float(pose[j]) for j in warm_start.JOINTS], "action_scale": 1.0,
            "control_dt": 0.02, "std": float(sd["distribution.std_param"].mean()), "train_args": args,
            "servo": dict(pl.gains), "config": pl.run_cfg, "model_dir": str(pl.model_dir.relative_to(v14_robot.REPO)),
            "task": args.get("task", "walk")}
    np.savez(out, meta=json.dumps(meta), **a)
    print(f"{out}  (hand MLP vs checkpoint {err:.2g}, action std {meta['std']:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
