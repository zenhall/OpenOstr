"""Train a biped to walk forward with PPO on CPU.

The config picks the env: `env: ref_walk` is the 10-DOF biped on a reference gait
(ostrbot/walk_env.py, configs/biped10_walk.yaml); without it, the reward-only
BipedWalkEnv of the earlier MicroDuck-leg runs.

    python scripts/train_biped_walk.py --tag biped10_ref_v1 --config configs/biped10_walk.yaml
    python scripts/train_biped_walk.py --tag x --config configs/biped10_walk.yaml --set ppo.n_envs=5 \
        --set "assist={kp: 0.5, kd: 0.02, decay_steps: 15000000}"
    python scripts/train_biped_walk.py --tag sc0043_4v8 [--config configs/biped_sc0043_6v.yaml] [--torque-limit 0.147]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from ostrbot.biped_env import CONFIG, BipedWalkEnv, load_config
from ostrbot.walk_env import BipedRefWalkEnv

REPO = Path(__file__).resolve().parents[1]


def make(cfg, torque_limit, seed):
    def _f():
        if cfg.get("env") == "ref_walk":
            if torque_limit is not None:
                raise SystemExit("--torque-limit is not supported for ref_walk; set actuator.torque_limit")
            return BipedRefWalkEnv(cfg, seed=seed)
        return BipedWalkEnv(cfg, torque_limit=torque_limit, seed=seed)
    return _f


def apply_overrides(cfg: dict, items: list[str]) -> dict:
    """`a.b=value` (value parsed as YAML) into the nested config, in place."""
    for item in items:
        key, _, raw = item.partition("=")
        node = cfg
        *path, leaf = key.split(".")
        for k in path:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(raw)
    return cfg


class AssistDecay(BaseCallback):
    """Training wheels off: the env's roll assist goes linearly from 1 to 0."""

    def __init__(self, decay_steps: float):
        super().__init__()
        self.decay_steps = float(decay_steps)

    def _on_rollout_start(self) -> None:
        scale = max(0.0, 1.0 - self.num_timesteps / self.decay_steps)
        self.training_env.env_method("set_assist", scale)
        self.logger.record("train/assist", scale)

    def _on_step(self) -> bool:
        return True


class PenaltyCurriculum(BaseCallback):
    """Penalties (the env's curriculum.terms) from `floor` of their weight up to all of it,
    linearly between `start` and `end` steps: off while the gait is being found."""

    def __init__(self, start: float, end: float, floor: float):
        super().__init__()
        self.start, self.end, self.floor = float(start), float(end), float(floor)

    def _on_rollout_start(self) -> None:
        x = min(1.0, max(0.0, (self.num_timesteps - self.start) / max(self.end - self.start, 1.0)))
        scale = self.floor + (1.0 - self.floor) * x
        self.training_env.env_method("set_penalty_scale", scale)
        self.logger.record("train/penalty_scale", scale)

    def _on_step(self) -> bool:
        return True


class TaskRamps(BaseCallback):
    """curriculum.ramps: task values moved piecewise-linearly over the training steps,
    e.g. {stand_prob: [[0, 0.02], [1.5e8, 0.25]], push_vel: [[0, 0.1], [1.5e8, 0.3]]}."""

    def __init__(self, ramps: dict):
        super().__init__()
        self.ramps = {k: np.asarray(v, dtype=np.float64) for k, v in ramps.items()}

    def _on_rollout_start(self) -> None:
        for name, pts in self.ramps.items():
            value = float(np.interp(self.num_timesteps, pts[:, 0], pts[:, 1]))
            self.training_env.env_method("set_task_value", name, value)
            self.logger.record(f"train/{name}", value)

    def _on_step(self) -> bool:
        return True


class KLAdaptiveLR(BaseCallback):
    """ppo.lr_adapt: the learning rate follows the KL of the last update, as rsl_rl's
    adaptive schedule does: /1.5 above 2x `kl`, x1.5 below `kl`/2, between `min` and the
    config's learning rate. With a fixed 3e-4 every run so far collapsed once the policy
    std got small (v4, g1, g1s: std ~0.02, KL 0.2-0.57 per update, results section 11.11);
    the same step in the mean is a bigger KL the smaller the std."""

    def __init__(self, lr0: float, kl: float, lr_min: float):
        super().__init__()
        self.lr, self.lr_max, self.kl, self.lr_min = float(lr0), float(lr0), float(kl), float(lr_min)

    def _on_rollout_start(self) -> None:
        # The previous update's mean KL: PPO.train() records it, and the logger dumps it
        # only after this rollout.
        kl = self.logger.name_to_value.get("train/approx_kl")
        if kl is None:
            return
        if kl > 2.0 * self.kl:
            self.lr = max(self.lr_min, self.lr / 1.5)
        elif kl < 0.5 * self.kl:
            self.lr = min(self.lr_max, self.lr * 1.5)
        self.model.lr_schedule = get_schedule_fn(self.lr)

    def _on_step(self) -> bool:
        return True


def schedule_callbacks(cfg: dict) -> list[BaseCallback]:
    """The callbacks the config asks for, shared by the CPU and GPU scripts."""
    out: list[BaseCallback] = []
    c = cfg.get("curriculum") or {}
    if c.get("terms"):
        out.append(PenaltyCurriculum(c["start"], c["end"], c.get("floor", 0.0)))
    if c.get("ramps"):
        out.append(TaskRamps(c["ramps"]))
    la = cfg["ppo"].get("lr_adapt")
    if la:
        out.append(KLAdaptiveLR(cfg["ppo"]["learning_rate"], la["kl"], la.get("min", 1e-5)))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--torque-limit", type=float, default=None)
    p.add_argument("--steps", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config entry, e.g. ppo.n_envs=5 (repeatable; saved in meta.json)")
    args = p.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    pc = cfg["ppo"]
    torch.set_num_threads(2)
    out = REPO / "runs" / "biped_walk" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    venv = SubprocVecEnv([make(cfg, args.torque_limit, args.seed * 100 + i) for i in range(pc["n_envs"])])
    venv = VecNormalize(VecMonitor(venv), norm_obs=True, norm_reward=True, gamma=pc["gamma"])
    model = PPO(
        "MlpPolicy", venv, n_steps=pc["n_steps"], batch_size=pc["batch_size"], n_epochs=pc["n_epochs"],
        learning_rate=pc["learning_rate"], gamma=pc["gamma"], gae_lambda=pc["gae_lambda"],
        ent_coef=pc["ent_coef"], clip_range=0.2, max_grad_norm=1.0, seed=args.seed, verbose=1,
        target_kl=pc.get("target_kl"),
        policy_kwargs=dict(net_arch=pc["net_arch"], log_std_init=pc.get("log_std_init", -1.0),
                           activation_fn=torch.nn.ELU),
        tensorboard_log=None,
    )
    total = int(args.steps or pc["total_timesteps"])
    (out / "meta.json").write_text(json.dumps({
        "torque_limit": args.torque_limit or cfg["actuator"]["torque_limit"],
        "steps": total, "seed": args.seed, "config": cfg,
    }, indent=2))
    ckpt = CheckpointCallback(save_freq=max(1, 2_000_000 // pc["n_envs"]), save_path=str(out / "ckpt"),
                              save_vecnormalize=True)
    t0 = time.time()
    callbacks = [ckpt]
    if cfg.get("assist"):
        callbacks.append(AssistDecay(cfg["assist"]["decay_steps"]))
    callbacks += schedule_callbacks(cfg)
    model.learn(total_timesteps=total, callback=CallbackList(callbacks))
    model.save(out / "final")
    venv.save(str(out / "vecnormalize.pkl"))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
