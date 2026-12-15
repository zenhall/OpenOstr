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
    p.add_argument("--air-max", type=float, default=None,
                   help="air_time's upper end, s (default microduck's 0.300); walk / velstand. 2026-12-08 short steps")
    p.add_argument("--foot-height", type=float, default=None,
                   help="foot_clearance's and foot_swing_height's target height, m (default microduck's 0.02); walk / velstand")
    p.add_argument("--air-weight", type=float, default=3.0)
    p.add_argument("--ang-var", type=float, default=0.5, help="track_angular_velocity's std^2 (microduck 0.5)")
    p.add_argument("--lin-var", type=float, default=0.1, help="track_linear_velocity's std^2 (microduck 0.1)")
    p.add_argument("--resume", help="a model_N.pt of this same recipe: everything goes on from it, curricula included")
    p.add_argument("--collapse-action-rate", action="store_true", help="action_rate at its final -1.0 from the start, not -0.1 -> -1 over 1500 iterations")
    p.add_argument("--no-play", action="store_true", help="no looseness in the model")
    p.add_argument("--plant", default="measured", choices=("measured", "measured16", "fit", "v16", "v16_16", "v17"),
                   help="measured: the CPU env's configs/robot_v14_md_p8000.yaml (2026-11-10); measured16: the same at P 16000 "
                        "(configs/robot_v14_md_p16000.yaml, kp x2); fit: md_v14_p5's plant; v16: robot v16 (heavier head), "
                        "configs/robot_v16_md_p8000.yaml; v16_16: v16 at P 16000 (configs/robot_v16_md_p16000.yaml, kp x2); "
                        "v17: robot v17 (board in the CAD, no trunk shell), configs/robot_v17_md_p8000.yaml")
    p.add_argument("--encoder-bias-deg", type=float, metavar="DEG",
                   help="each servo joint's zero offset drawn in +-DEG per episode (default v14_env.ENCODER_BIAS, +-2 deg); "
                        "2026-12-10 v17: 1 (jig-corrected zeros)")
    p.add_argument("--trunk-mass-scale", type=float, nargs=2, metavar=("LO", "HI"),
                   help="the trunk's mass (everything welded to it, ballast included) scaled within LO..HI per env, CoM kept "
                        "(default v14_env.TRUNK_MASS_SCALE 0.88 1.12); 2026-12-10 v17: 0.82 1.18, the trunk alone +-28 g = +-6 %% "
                        "of the unweighed 468 g")
    p.add_argument("--default-pose", type=Path, help="JSON {joint: rad} for all 11 joints: what actions and observations are relative "
                                                    "to (default: v14_robot.DEFAULT_POSE); written into meta.json and the exported policy")
    p.add_argument("--pose-surgery", action="store_true",
                   help="with --init on a new --default-pose: shift the actor's normalizer and output bias so that it gives the same "
                        "targets as before at step 0 (the pose change as a ramp the training takes, not a jump)")
    p.add_argument("--output-scale", type=float, metavar="K",
                   help="with --resume or --init: the actor's output x K at step 0 (last layer's weight and bias x K, action std x K; "
                        "the exported policy and the robot's action scale unchanged). 2026-12-08: x0.5 removes the P 16000 standing rock")
    p.add_argument("--init-critic-warmup", action="store_true", help="--init on the walk task: train only the critic for --critic-warmup first")
    p.add_argument("--neck-std", type=float, default=0.5, help="neck_hold's std, rad (0.5 since 2026-11-07; microduck's head pose is tighter)")
    p.add_argument("--head-mass", type=float, nargs=2, metavar=("LO", "HI"), help="g, all the neck axis carries, drawn once per env")
    p.add_argument("--head-com", type=float, default=0.0, help="mm, +- per axis added to the head's CoM at every reset")
    p.add_argument("--prone-weight", type=float, help="velstand: share of resets lying (mostly face-down), instead of microduck's mix")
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
    p.add_argument("--pitch-weight", type=float, default=0.0,
                   help="weight of a pitch-only upright term, exp(-(trunk pitch / std)^2); 0 = off (microduck's upright stays)")
    p.add_argument("--pitch-std", type=float, default=5.7, help="its std, deg")
    p.add_argument("--lin-weight", type=float, default=None, help="track_linear_velocity's weight (microduck's 2.0 if not given)")
    p.add_argument("--progress-weight", type=float, default=0.0,
                   help="weight of v14_env.progress, the linear share of the commanded speed achieved; 0 = off (2026-11-26)")
    p.add_argument("--cmd-x", type=float, nargs=2, metavar=("LO", "HI"), default=None,
                   help="the forward speed command's range, m/s; default v14_env.COMMAND_LIN_X (-0.3, 0.3)")
    p.add_argument("--delay", type=float, nargs=2, metavar=("LO", "HI"), default=None,
                   help="the link delay range, s, before each joint's delay_extra; default the CPU config's 0.020 0.036")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-interval", type=int, default=100)
    p.add_argument("--task", default="walk", choices=("walk", "sitstand", "velstand", "toprone"),
                   help="sitstand: microduck's sit <-> stand task on v14 (v14_sitstand_env); its curricula start at 0. "
                        "--init there takes only the actor (a walking policy's balance), the critic starts fresh behind --critic-warmup")
    p.add_argument("--sit-pose", default="folded", choices=("folded", "forward"),
                   help="sitstand: the SIT keyframe, folded legs (trunk upright) or microduck's legs forward (leans back ~22 deg on v14)")
    p.add_argument("--scratch", action="store_true", help="sitstand only: a fresh actor and critic (microduck trains it so)")
    p.add_argument("--clamp-targets", action="store_true",
                   help="clamp position targets to the firmware's drive range (joint range x 0.95), as the robot does, and penalise "
                        "the unclamped excess (v14_env.clamp_targets)")
    p.add_argument("--excess-weight", type=float, default=1.0, help="--clamp-targets: weight of the L1 excess penalty, per rad")
    p.add_argument("--rise-weight", type=float, help="sitstand: rise_bootstrap's weight (microduck 0.75)")
    # 2026-12-01 after the first v16 robot runs (scripts/md_ft/v16_quiet.py)
    p.add_argument("--torque-scale", type=float, nargs=2, metavar=("LO", "HI"), help="torque limit randomization range (default 0.8 1.15)")
    p.add_argument("--ramp-prone", type=float, default=0.0, help="velstand: share of resets face-down at 60-90 deg pitch in the default pose (the firmware's ramp)")
    p.add_argument("--backdrive-weight", type=float, default=0.0, help="cost per rad/s of servo joints moving against their own saturated torque")
    p.add_argument("--limit-weight", type=float, default=0.0, help="cost of knees/hip pitch within 15 deg of their range ends")
    p.add_argument("--error-weight", type=float, default=0.0, help="cost per rad of |target - joint| beyond 40 deg")
    p.add_argument("--still-weight", type=float, default=0.0, help="cost of neck speed and trunk roll/pitch rate at a standing command")
    p.add_argument("--still-neck", type=float, default=0.25, help="--still-weight: the neck speed's share")
    p.add_argument("--servo-scale", nargs=2, action="append", metavar=("PART", "F"), default=[],
                   help="what-if: F of the same servo side by side on the joints named like PART (kp, torque limit, damping, friction, "
                        "rotor inertia x F); 'all' for every servo. Repeatable")
    p.add_argument("--bend", type=float, nargs=3, metavar=("SHARE", "LO", "HI"),
                   help="share of episodes whose hip gives at the yaw horn (v14_robot.HORN_BENDS x a log-uniform draw in LO..HI, "
                        "hip structure springs stiff) instead of at the hip structure springs; the CPU screen's A1.0 / A1.5 are x1.0 / x1.5")
    p.add_argument("--stand-neck", type=float, nargs=2, metavar=("WEIGHT", "STD"), help="reward for the neck at its default pose at standing commands only (std rad)")
    p.add_argument("--stand-com", type=float, nargs=2, metavar=("WEIGHT", "STD_MM"),
                   help="reward for the whole robot's CoM over the middle of the soles (fore-aft) at standing commands only (2026-12-05)")
    a = p.parse_args()
    if a.scratch and a.task != "sitstand":
        p.error("--scratch is for --task sitstand")
    if a.pose_surgery and not ((a.init or a.resume) and a.default_pose):
        p.error("--pose-surgery needs --init or --resume, and --default-pose")
    if a.output_scale is not None and not ((a.init or a.resume) and math.isfinite(a.output_scale) and 0.0 < a.output_scale <= 2.0):
        p.error("--output-scale needs --init or --resume and a factor in (0, 2]")
    if sum(map(bool, (a.onnx, a.init, a.resume, a.scratch))) != 1:
        p.error("give one of --onnx, --init, --resume" + (", --scratch" if a.task == "sitstand" else ""))
    if a.task == "sitstand" and a.onnx:
        p.error("--task sitstand starts from --scratch, --init (actor only) or --resume")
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
    if a.torque_scale is not None and not (all(map(math.isfinite, a.torque_scale)) and 0.0 < a.torque_scale[0] <= a.torque_scale[1]):
        p.error("--torque-scale must be a positive, ordered range")
    for option in ("ramp_prone", "backdrive_weight", "limit_weight", "error_weight", "still_weight", "still_neck"):
        if not (math.isfinite(getattr(a, option)) and getattr(a, option) >= 0.0):
            p.error(f"--{option.replace('_', '-')} must be a nonnegative number")
    if a.stand_neck is not None and not (all(map(math.isfinite, a.stand_neck)) and a.stand_neck[0] >= 0.0 and a.stand_neck[1] > 0.0):
        p.error("--stand-neck is a nonnegative weight and a positive std")
    if a.stand_com is not None and not (all(map(math.isfinite, a.stand_com)) and a.stand_com[0] >= 0.0 and a.stand_com[1] > 0.0):
        p.error("--stand-com needs a finite WEIGHT >= 0 and STD_MM > 0")
    if a.encoder_bias_deg is not None and not (math.isfinite(a.encoder_bias_deg) and a.encoder_bias_deg >= 0.0):
        p.error("--encoder-bias-deg must be a nonnegative number of degrees")
    if a.trunk_mass_scale is not None and not (all(map(math.isfinite, a.trunk_mass_scale))
                                               and 0.0 < a.trunk_mass_scale[0] <= a.trunk_mass_scale[1]):
        p.error("--trunk-mass-scale needs 0 < LO <= HI")
    if a.ramp_prone > 1.0:
        p.error("--ramp-prone is a share, at most 1")
    for option in ("lin_weight", "progress_weight"):
        value = getattr(a, option)
        if value is not None and not (math.isfinite(value) and value >= 0.0):
            p.error(f"--{option.replace('_', '-')} must be a nonnegative number")
    if a.cmd_x is not None and not (all(map(math.isfinite, a.cmd_x)) and a.cmd_x[0] < a.cmd_x[1]):
        p.error("--cmd-x must be a finite range with LO < HI")
    if not (math.isfinite(a.excess_weight) and a.excess_weight >= 0.0):
        p.error("--excess-weight must be a nonnegative number")
    if a.rise_weight is not None and (a.task != "sitstand" or not (math.isfinite(a.rise_weight) and a.rise_weight >= 0.0)):
        p.error("--rise-weight is a nonnegative number for --task sitstand")
    if not (math.isfinite(a.pitch_weight) and a.pitch_weight >= 0.0 and math.isfinite(a.pitch_std) and a.pitch_std > 0.0):
        p.error("--pitch-weight must be nonnegative and --pitch-std positive")
    if not all(map(math.isfinite, a.anchor_weight)) or not 0.0 <= a.anchor_weight[1] <= a.anchor_weight[0] or not a.anchor_weight[0]:
        p.error("--anchor-weight must be a positive start and a nonnegative end at or below the start")
    if a.air_max is not None and not (math.isfinite(a.air_max) and a.air_max > a.air_min):
        p.error("--air-max must be a finite number above --air-min")
    if a.foot_height is not None and not (math.isfinite(a.foot_height) and a.foot_height > 0.0):
        p.error("--foot-height must be a positive number, m")
    if (a.air_max is not None or a.foot_height is not None) and a.task not in ("walk", "velstand"):
        p.error("--air-max and --foot-height are for --task walk or velstand")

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
    pl = plant_of(a)
    body = body_kw(a)
    if a.task in ("walk", "velstand"):
        body.update(air_max=a.air_max, foot_height=a.foot_height)
    if a.task == "velstand":
        import v14_velstand_env
        cfg = v14_velstand_env.make_v14_velstand_env_cfg(with_play_joints=not a.no_play, plant=pl, air_min=a.air_min,
                                                         air_weight=a.air_weight, collapse_action_rate=a.collapse_action_rate,
                                                         ang_var=a.ang_var, lin_var=a.lin_var, pitch_weight=a.pitch_weight,
                                                         pitch_std=math.radians(a.pitch_std), lin_weight=a.lin_weight,
                                                         progress_weight=a.progress_weight, cmd_x=tuple(a.cmd_x) if a.cmd_x else None,
                                                         prone_weight=a.prone_weight, **body)
    elif a.task == "toprone":
        import v16_toprone_env
        cfg = v16_toprone_env.make_toprone_env_cfg(with_play_joints=not a.no_play, plant=pl, **body)
    elif a.task == "sitstand":
        import v14_sitstand_env
        cfg = v14_sitstand_env.make_v14_sitstand_env_cfg(with_play_joints=not a.no_play, plant=pl, sit_pose=a.sit_pose)
        if a.rise_weight is not None:
            cfg.rewards["rise_bootstrap"].weight = a.rise_weight
    else:
        cfg = v14_env.make_v14_env_cfg(with_play_joints=not a.no_play, air_min=a.air_min, air_weight=a.air_weight,
                                       collapse_action_rate=a.collapse_action_rate, ang_var=a.ang_var, lin_var=a.lin_var,
                                       plant=pl, push_x=a.push_x, push_y=a.push_y, com_y=a.com_y,
                                       hiproll_kp=a.hiproll_kp, hiproll_torque=a.hiproll_torque,
                                       tilt_pitch=a.tilt_pitch, tilt_roll=a.tilt_roll, tilt_rate=a.tilt_rate,
                                       gyro_split=a.gyro_split, anchor=a.anchor, anchor_weight=a.anchor_weight,
                                       anchor_steps=a.iterations * rl.num_steps_per_env,
                                       pitch_weight=a.pitch_weight, pitch_std=math.radians(a.pitch_std),
                                       lin_weight=a.lin_weight, progress_weight=a.progress_weight,
                                       cmd_x=tuple(a.cmd_x) if a.cmd_x else None, **body)
    if a.encoder_bias_deg is not None:
        if "encoder_bias" not in cfg.events:
            p.error(f"--encoder-bias-deg: the {a.task} task has no encoder_bias event")
        r = math.radians(a.encoder_bias_deg)
        cfg.events["encoder_bias"].params["bias_range"] = (-r, r)
    if a.trunk_mass_scale is not None:
        if "randomize_mass_inertia" not in cfg.events:
            p.error(f"--trunk-mass-scale: the {a.task} task has no randomize_mass_inertia event")
        cfg.events["randomize_mass_inertia"].params["alpha_range"] = tuple(math.log(s) / 2.0 for s in a.trunk_mass_scale)
    if a.clamp_targets:
        v14_env.clamp_targets(cfg, a.excess_weight, pl.model_dir)
    import v16_quiet
    if a.torque_scale:
        v16_quiet.set_torque_scale(cfg, *a.torque_scale)
    if a.ramp_prone and a.task != "velstand":
        p.error("--ramp-prone is for --task velstand")
    v16_quiet.add_b_terms(cfg, a.ramp_prone, a.backdrive_weight, a.limit_weight, a.error_weight)
    v16_quiet.add_still(cfg, a.still_weight, a.still_neck)
    if a.stand_neck:
        v16_quiet.add_stand_neck(cfg, *a.stand_neck)
    if a.stand_com:
        v16_quiet.add_stand_com(cfg, a.stand_com[0], a.stand_com[1] / 1000.0)
    cfg.scene.num_envs = a.envs
    cfg.seed = a.seed
    rl.seed = a.seed
    log_dir = Path(a.out) / a.tag
    if log_dir.exists() and any(log_dir.glob("model_*.pt")):
        raise SystemExit(f"{log_dir} already has checkpoints: pick a new tag")
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "meta.json").write_text(json.dumps({"args": vars(a), "joints": warm_start.JOINTS, "argv": sys.argv,
                                                "default_pose": pl.pose, "model_dir": str(pl.model_dir.relative_to(REPO)),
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
            self.warmup = ((a.resume_critic_warmup or 0) if a.resume else 0 if a.scratch
                           else a.critic_warmup if (a.onnx or a.init_critic_warmup or a.task in ("sitstand", "velstand", "toprone")) else 0)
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

    def scale_actor_output(runner, k):
        runner.alg.actor.load_state_dict(warm_start.scale_output(runner.alg.actor.state_dict(), k), strict=True)
        with torch.no_grad():
            runner.alg.actor.distribution.std_param.mul_(k)
        print(f"[md_ft] actor output x {k:g} (last layer and action std); std now "
              f"{runner.alg.actor.distribution.std_param.detach().cpu().numpy().round(4).tolist()}", flush=True)

    if a.resume:
        runner.load(a.resume, map_location=device)
        if a.output_scale is not None:
            scale_actor_output(runner, a.output_scale)
        if relative_save:
            runner.current_learning_iteration += 1
            runner.start_std = runner.pitch_std()
            # The wrapper reset once before the checkpoint restored the DR and
            # reward curricula. Start the new recipe at the restored stage.
            env.reset()
        if a.pose_surgery:
            src = source_pose(Path(a.resume))
            runner.alg.actor.load_state_dict(warm_start.pose_surgery(runner.alg.actor.state_dict(), [src[j] for j in warm_start.JOINTS],
                                                                     [pl.pose[j] for j in warm_start.JOINTS]), strict=True)
            print(f"[md_ft] pose surgery on the resumed actor: max shift {max(abs(src[j] - pl.pose[j]) for j in warm_start.JOINTS):.3f} rad", flush=True)
        print(f"[md_ft] resumed from {a.resume}: iteration {runner.current_learning_iteration}, step counter {env.unwrapped.common_step_counter}", flush=True)
    elif a.onnx:
        sd = {k: v.to(device) for k, v in warm_start.actor_state_dict(Path(a.onnx), a.init_std).items()}
        runner.alg.actor.load_state_dict(sd, strict=True)
        print(f"[md_ft] actor from {a.onnx}, std {a.init_std}, critic fresh", flush=True)
    elif a.scratch:
        print(f"[md_ft] {a.task} from scratch, std {a.init_std}", flush=True)
    else:
        loaded = torch.load(a.init, map_location=device, weights_only=False)
        actor_sd = loaded["actor_state_dict"]
        if a.pose_surgery:
            src = source_pose(Path(a.init))
            actor_sd = warm_start.pose_surgery(actor_sd, [src[j] for j in warm_start.JOINTS], [pl.pose[j] for j in warm_start.JOINTS])
            print(f"[md_ft] pose surgery: {Path(a.init).parent.name}'s pose -> --default-pose, max shift "
                  f"{max(abs(src[j] - pl.pose[j]) for j in warm_start.JOINTS):.3f} rad", flush=True)
        runner.alg.actor.load_state_dict(actor_sd, strict=True)
        if a.task in ("sitstand", "velstand", "toprone"):   # another task's critic values the wrong rewards
            print(f"[md_ft] actor from {a.init}, critic fresh behind {a.critic_warmup} warm-up iterations", flush=True)
        else:
            runner.alg.critic.load_state_dict(loaded["critic_state_dict"], strict=True)
        with torch.no_grad():
            runner.alg.actor.distribution.std_param.fill_(a.init_std)
        if a.output_scale is not None:
            scale_actor_output(runner, a.output_scale)
        print(f"[md_ft] actor{'' if a.task in ('sitstand', 'velstand', 'toprone') else ' and critic'} from {a.init}; curricula restart at 0", flush=True)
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


def body_kw(a) -> dict:
    """make_v14_env_cfg's head and neck options from the command line."""
    return {"neck_std": getattr(a, "neck_std", 0.5),
            "head_mass": tuple(x / 1000.0 for x in a.head_mass) if getattr(a, "head_mass", None) else None,
            "head_com": getattr(a, "head_com", 0.0) / 1000.0}


def read_pose(path: Path) -> dict[str, float]:
    import warm_start
    pose = {k: float(v) for k, v in json.loads(Path(path).read_text()).items() if k in warm_start.JOINTS}
    missing = set(warm_start.JOINTS) - set(pose)
    if missing:
        raise SystemExit(f"{path}: no {sorted(missing)}")
    return pose


def source_pose(pt: Path) -> dict[str, float]:
    """The default pose a checkpoint was trained with: its run's meta.json, else v14's."""
    import v14_robot
    meta = pt.parent / "meta.json"
    if meta.exists():
        m = json.loads(meta.read_text())
        if "default_pose" in m:
            return {k: float(v) for k, v in m["default_pose"].items()}
    return dict(v14_robot.DEFAULT_POSE)


def plant_of(a):
    """--plant, with --lateral-scale and --delay widening its ranges, and --default-pose."""
    import dataclasses
    import v14_robot
    pl = v14_robot.plant(a.plant)
    if getattr(a, "default_pose", None):
        pl = v14_robot.with_pose(pl, read_pose(a.default_pose))
    if a.lateral_scale:
        pl = dataclasses.replace(pl, structure_scale_part={**pl.structure_scale_part, "hip_roll": tuple(a.lateral_scale)})
    for part, lo, hi in getattr(a, "struct_scale", None) or []:
        if part not in pl.structure:
            raise SystemExit(f"--struct-scale: the plant has no structure spring {part!r} (it has {', '.join(pl.structure)})")
        pl = dataclasses.replace(pl, structure_scale_part={**pl.structure_scale_part, part: (float(lo), float(hi))})
    if a.delay:
        pl = dataclasses.replace(pl, delay_link=tuple(a.delay))
    scale = getattr(a, "servo_scale", None) or []
    if scale:
        for part, f in scale:
            if part != "all" and not any(part in j for j in v14_robot.JOINTS):
                raise SystemExit(f"--servo-scale: no servo joint named like {part!r}")
            if not float(f) > 0.0:
                raise SystemExit("--servo-scale: F must be positive")
        pl = dataclasses.replace(pl, servo_scale=tuple(("" if part == "all" else part, float(f)) for part, f in scale))
    bend = getattr(a, "bend", None)
    if bend:
        share, lo, hi = bend
        if not (0.0 <= share <= 1.0 and 0.0 < lo <= hi):
            raise SystemExit("--bend: SHARE in 0..1 and 0 < LO <= HI")
        pl = dataclasses.replace(pl, bends=v14_robot.HORN_BENDS, bend_share=float(share), bend_scale=(float(lo), float(hi)))
    return pl


if __name__ == "__main__":
    raise SystemExit(main())
