#!/usr/bin/env python3
"""Fine-tune microduck's policy on robot v14: its env and PPO through mjlab + rsl_rl (docs/results/2026-11-07-microduck-finetune.md).

Starts from the ONNX (warm_start.py) or from one of our checkpoints (--init). The critic starts fresh, the ONNX has none, so the
actor stays frozen for --critic-warmup iterations while the critic learns what this body earns: otherwise a random critic's
advantages throw away the walk the warm start is for. Curricula restart at step 0.

    <mjlab python> scripts/md_ft/train_md.py TAG --onnx alpha_walking.onnx --envs 4096 --iterations 2000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[1]


def calibrate_anchor(env, actor, steps: int) -> None:
    """Compare the frozen network to the resumed actor, then measure the sampled penalty."""
    import torch

    actor.eval()
    manager = env.unwrapped.reward_manager
    idx = manager.active_terms.index("pitch_anchor")
    with torch.inference_mode():
        obs = env.get_observations()
        obs, _, _, _ = env.step(actor(obs))
        rewards = manager._step_reward
        deterministic_mse = -rewards[:, idx].mean().item() / manager.get_term_cfg("pitch_anchor").weight
        print(f"[md_ft] deterministic anchor MSE: {deterministic_mse:.6g}", flush=True)
        penalty_total = reward_total = 0.0
        for _ in range(steps):
            obs, _, _, _ = env.step(actor(obs, stochastic_output=True))
            anchor = rewards[:, idx]
            penalty_total += anchor.abs().sum().item()
            reward_total += (rewards.sum(dim=1) - anchor).abs().sum().item()
    if reward_total == 0.0:
        raise RuntimeError("Cannot calibrate against zero base rewards")
    count = env.num_envs * steps
    ratio = penalty_total / reward_total
    print(f"[md_ft] sampled anchor penalty {penalty_total / count:.6g}, "
          f"mean |base reward| {reward_total / count:.6g}, share {ratio:.2%}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--onnx", help="microduck's policy to start from")
    p.add_argument("--init", help="a model_N.pt of ours to start from instead")
    p.add_argument("--out", default=str(REPO / "runs" / "md_v14"))
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--critic-warmup", type=int, default=60)
    p.add_argument("--resume-critic-warmup", type=int, metavar="N",
                   help="for a new resumed recipe, train only the critic for N of the requested iterations; "
                        "number updates after the source checkpoint and save at relative intervals")
    p.add_argument("--critic-lr", type=float, default=1e-3, help="learning rate while only the critic trains")
    p.add_argument("--init-std", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--air-min", type=float, default=0.125)
    p.add_argument("--air-weight", type=float, default=3.0)
    p.add_argument("--ang-var", type=float, default=0.5, help="track_angular_velocity's std^2 (microduck 0.5)")
    p.add_argument("--lin-var", type=float, default=0.1, help="track_linear_velocity's std^2 (microduck 0.1)")
    p.add_argument("--resume", help="a model_N.pt of this same recipe: everything goes on from it, curricula included")
    p.add_argument("--collapse-action-rate", action="store_true", help="action_rate at its final -1.0 from the start, not -0.1 -> -1 over 1500 iterations")
    p.add_argument("--no-play", action="store_true", help="no looseness in the model")
    p.add_argument("--plant", default="measured", choices=("measured", "measured16", "fit"),
                   help="measured: the CPU env's configs/robot_v14_md_p8000.yaml (2026-11-10); measured16: the same at P 16000 "
                        "(configs/robot_v14_md_p16000.yaml, kp x2); fit: md_v14_p5's plant")
    p.add_argument("--lateral-scale", type=float, nargs=2, metavar=("LO", "HI"), default=None,
                   help="the hip roll's structure spring (the lateral one) times a draw in [LO, HI] per episode; default the plant's 0.7 1.4")
    p.add_argument("--struct-scale", nargs=3, action="append", metavar=("PART", "LO", "HI"), default=[],
                   help="a structure spring's range, as --lateral-scale for hip_roll: PART is hip_pitch, knee or ankle (the sagittal ones); "
                        "repeat for more. w1@2899 falls like the robot with hip_pitch x0.3 (runs/diag_sagittal_20261111)")
    p.add_argument("--push-x", type=float, help="fore-aft push limit, m/s (default 0.3)")
    p.add_argument("--push-y", type=float, help="sideways push limit, m/s (default 0.3)")
    p.add_argument("--com-y", type=float, nargs=2, metavar=("LO", "HI"), help="whole-robot lateral CoM offset in m; positive is left")
    p.add_argument("--hiproll-kp", type=float, nargs=2, metavar=("LO", "HI"), help="scale range for hip-roll kp")
    p.add_argument("--hiproll-torque", type=float, nargs=2, metavar=("LO", "HI"), help="scale range for hip-roll torque limits")
    p.add_argument("--tilt-pitch", type=float, nargs=2, metavar=("LO", "HI"), help="reset pitch range in degrees; positive is nose down")
    p.add_argument("--tilt-roll", type=float, default=0.0, help="symmetric reset roll limit in degrees")
    p.add_argument("--tilt-rate", type=float, default=0.0, help="symmetric initial body pitch rate limit in rad/s")
    p.add_argument("--gyro-split", type=float, help="gyro sigma boundary between standing and moving commands, rad/s")
    p.add_argument("--anchor", type=Path, help="frozen reference policy exported with export_md.py")
    p.add_argument("--anchor-weight", type=float, nargs=2, metavar=("START", "END"), default=(1.0, 0.2))
    p.add_argument("--anchor-calibration-steps", type=int, default=0, help="measure the anchor penalty from the starting policy and exit")
    p.add_argument("--delay", type=float, nargs=2, metavar=("LO", "HI"), default=None,
                   help="the link delay range, s, before each joint's delay_extra; default the CPU config's 0.020 0.036")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-interval", type=int, default=100)
    a = p.parse_args()
    if sum(map(bool, (a.onnx, a.init, a.resume))) != 1:
        p.error("give one of --onnx, --init, --resume")
    if min(a.envs, a.iterations, a.save_interval) <= 0:
        p.error("--envs, --iterations and --save-interval must be positive")
    if a.resume_critic_warmup is not None and (not a.resume or a.resume_critic_warmup < 0):
        p.error("--resume-critic-warmup requires --resume and a nonnegative number of iterations")
    if a.anchor_calibration_steps < 0 or (a.anchor_calibration_steps and not a.anchor):
        p.error("--anchor-calibration-steps requires --anchor and a positive number of steps")
    for option in ("com_y", "hiproll_kp", "hiproll_torque", "tilt_pitch"):
        bounds = getattr(a, option)
        if bounds is not None and (not all(map(math.isfinite, bounds)) or bounds[0] > bounds[1]):
            p.error(f"--{option.replace('_', '-')} must be a finite, ordered range")
    for option in ("push_x", "push_y", "tilt_roll", "tilt_rate", "hiproll_kp", "hiproll_torque"):
        value = getattr(a, option)
        lower = value[0] if isinstance(value, list) else value
        if lower is not None and (not math.isfinite(lower) or lower < 0.0):
            p.error(f"--{option.replace('_', '-')} must be nonnegative")
    if not all(map(math.isfinite, a.anchor_weight)) or not 0.0 <= a.anchor_weight[1] <= a.anchor_weight[0] or not a.anchor_weight[0]:
        p.error("--anchor-weight must be a positive start and a nonnegative end at or below the start")

    import torch
    import mjlab_microduck.tasks  # noqa: F401  (microduck's patches: NaN-safe rewards and advantages)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
    from mjlab.utils.torch import configure_torch_backends
    import v14_env
    import warm_start

    if a.gyro_split is not None and not 0.0 <= a.gyro_split <= v14_env.GYRO_SIGMA_MAX:
        p.error(f"--gyro-split must be in [0, {v14_env.GYRO_SIGMA_MAX}]")
    device = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    configure_torch_backends()
    # RSL-RL saves on absolute multiples. A resumed recipe filters the save
    # callback so intervals land on completed updates relative to its source.
    relative_save = a.resume_critic_warmup is not None
    rl = v14_env.make_v14_rl_cfg(a.tag, a.iterations, init_std=a.init_std, learning_rate=a.lr, entropy_coef=a.entropy,
                                save_interval=1 if relative_save else a.save_interval)
    cfg = v14_env.make_v14_env_cfg(with_play_joints=not a.no_play, air_min=a.air_min, air_weight=a.air_weight,
                                   collapse_action_rate=a.collapse_action_rate, ang_var=a.ang_var, lin_var=a.lin_var,
                                   plant=plant_of(a), push_x=a.push_x, push_y=a.push_y, com_y=a.com_y,
                                   hiproll_kp=a.hiproll_kp, hiproll_torque=a.hiproll_torque,
                                   tilt_pitch=a.tilt_pitch, tilt_roll=a.tilt_roll, tilt_rate=a.tilt_rate,
                                   gyro_split=a.gyro_split, anchor=a.anchor, anchor_weight=a.anchor_weight,
                                   anchor_steps=a.iterations * rl.num_steps_per_env)
    cfg.scene.num_envs = a.envs
    cfg.seed = a.seed
    rl.seed = a.seed
    log_dir = Path(a.out) / a.tag
    if log_dir.exists() and any(log_dir.glob("model_*.pt")):
        raise SystemExit(f"{log_dir} already has checkpoints: pick a new tag")
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "meta.json").write_text(json.dumps({"args": vars(a), "joints": warm_start.JOINTS, "argv": sys.argv,
                                                "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1, default=str))

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    wrapper = v14_env.AnchoredVecEnvWrapper if a.anchor is not None else RslRlVecEnvWrapper
    env = wrapper(env, clip_actions=rl.clip_actions)
    agent = asdict(rl)

    class Runner(VelocityOnPolicyRunner):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.first_iteration = self.current_learning_iteration
            self.last_saved = None
            self.start_std = None
            self.alg_update = self.alg.update
            self.alg_train_mode = self.alg.train_mode
            self.alg_desired_kl = self.alg.desired_kl
            self.updates = 0
            self.warmup = (a.resume_critic_warmup or 0) if a.resume else (0 if a.init else a.critic_warmup)
            self.alg.train_mode = self.start_training
            self.alg.update = self.update

        def set_lr(self, lr: float) -> None:
            self.alg.learning_rate = lr
            for group in self.alg.optimizer.param_groups:
                group["lr"] = lr

        def start_training(self):
            self.first_iteration = self.current_learning_iteration
            self.alg_train_mode()
            if self.warmup:
                self.alg.actor.eval().requires_grad_(False)
                # The actor's eval mode also freezes empirical observation statistics.
                self.alg.desired_kl = None
                self.set_lr(a.critic_lr)

        def update(self):
            if self.updates == 0 and not self.warmup:
                self.set_lr(a.lr)
            out = self.alg_update()
            if self.updates % 50 == 0:
                print(f"[md_ft] iteration {self.first_iteration + self.updates} lr {self.alg.learning_rate:.2e}", flush=True)
            self.updates += 1
            if self.updates == self.warmup:
                self.alg.actor.train().requires_grad_(True)
                self.alg.desired_kl = self.alg_desired_kl
                self.set_lr(a.lr)
                print(f"[md_ft] actor enabled at iteration {self.first_iteration + self.updates}, lr {a.lr}", flush=True)
            return out

        def save(self, path: str, infos=None):
            iteration = self.current_learning_iteration
            if relative_save:
                completed = iteration - self.first_iteration + 1
                if iteration == self.last_saved or (completed % a.save_interval and completed != a.iterations):
                    return
            if self.start_std is not None:
                current_std = self.pitch_std()
                stats = {name: {"std": current, "initial_std": initial, "ratio": current / initial}
                         for name, current, initial in zip(self.pitch_joints, current_std, self.start_std, strict=True)}
                infos = {**(infos or {}), "pitch_action_std": stats}
                low = [name for name, values in stats.items() if values["ratio"] < 0.5]
                print(f"[md_ft] checkpoint {iteration} pitch std (rad): {current_std}", flush=True)
                if low:
                    print(f"[md_ft] pitch std below half the starting value: {', '.join(low)}", flush=True)
            super().save(path, infos)
            self.last_saved = iteration

        @property
        def pitch_joints(self):
            return [warm_start.JOINTS[i] for i in v14_env.PITCH_ACTION_IDS]

        def pitch_std(self):
            return self.alg.actor.distribution.std_param.detach().cpu().numpy()[list(v14_env.PITCH_ACTION_IDS)].tolist()

    runner = Runner(env, agent, str(log_dir), device)
    if a.resume:
        runner.load(a.resume, map_location=device)
        if relative_save:
            runner.current_learning_iteration += 1
            runner.start_std = runner.pitch_std()
            # The wrapper reset once before the checkpoint restored the DR and
            # reward curricula. Start the new recipe at the restored stage.
            env.reset()
        print(f"[md_ft] resumed from {a.resume}: iteration {runner.current_learning_iteration}, step counter {env.unwrapped.common_step_counter}", flush=True)
    elif a.onnx:
        sd = {k: v.to(device) for k, v in warm_start.actor_state_dict(Path(a.onnx), a.init_std).items()}
        runner.alg.actor.load_state_dict(sd, strict=True)
        print(f"[md_ft] actor from {a.onnx}, std {a.init_std}, critic fresh", flush=True)
    else:
        loaded = torch.load(a.init, map_location=device, weights_only=False)
        runner.alg.actor.load_state_dict(loaded["actor_state_dict"], strict=True)
        runner.alg.critic.load_state_dict(loaded["critic_state_dict"], strict=True)
        with torch.no_grad():
            runner.alg.actor.distribution.std_param.fill_(a.init_std)
        print(f"[md_ft] actor and critic from {a.init}; curricula restart at 0", flush=True)
    if a.anchor is not None:
        env.unwrapped._v14_anchor_start = env.unwrapped.common_step_counter
    if a.anchor_calibration_steps:
        calibrate_anchor(env, runner.alg.actor, a.anchor_calibration_steps)
        env.close()
        return 0
    runner.learn(num_learning_iterations=a.iterations, init_at_random_ep_len=True)
    print("[md_ft] training finished", flush=True)
    env.close()
    return 0


def plant_of(a):
    """--plant, with --lateral-scale and --delay widening its ranges."""
    import dataclasses
    import v14_robot
    pl = v14_robot.plant(a.plant)
    if a.lateral_scale:
        pl = dataclasses.replace(pl, structure_scale_part={**pl.structure_scale_part, "hip_roll": tuple(a.lateral_scale)})
    for part, lo, hi in getattr(a, "struct_scale", None) or []:
        if part not in pl.structure:
            raise SystemExit(f"--struct-scale: the plant has no structure spring {part!r} (it has {', '.join(pl.structure)})")
        pl = dataclasses.replace(pl, structure_scale_part={**pl.structure_scale_part, part: (float(lo), float(hi))})
    if a.delay:
        pl = dataclasses.replace(pl, delay_link=tuple(a.delay))
    return pl


if __name__ == "__main__":
    raise SystemExit(main())
