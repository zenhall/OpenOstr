"""2026-12-01 fine-tune terms after the first v16 robot runs (WiFi firmware, on-board inference, run12 09:32):

B (v16_b1@799, face-down get-up) got up after 1.9 s and three fall-backs; the right knee was back-driven to its flex stop three times
at full PWM (the clutch the user heard), right hip pitch had |target - q| > 40 deg 30 % of the time, the servo supply sagged 7.4 ->
6.0-6.6 V on every push, and B took over at trunk pitch ~75 deg, not lying flat: the firmware ramps the joints to B's default
(standing) pose while the robot lies face-down, which props it up on knees and face. Terms for B:
- reset_ramped_prone: a share of resets lying propped up face-down, wide (the user, 2026-12-01: a wider start adapts better):
  pitch 40-90 deg, roll +-40, joints at the default pose (the firmware's ramp) or random (folded under the body), some with a
  leftover trunk velocity; flat face-down starts (random_prone_init) stay;
- backdrive: rad/s of servo joints moving against their own saturated torque (|force| >= 95 % of the env's limit);
- limit_margin: knees and hip pitch inside `margin` of their range ends, squared and normalized;
- target_error: rad of |policy target - joint| beyond 40 deg (the PWM saturates far below that), summed over servo joints;
- the torque randomization range is set with train_md --torque-scale (lower: sag and the weaker knee).

A (v16_r3d@6299) at a zero command stood in a sustained 1.7 Hz rock on the robot (trunk pitch p-p 6 deg, neck p-p 27-29 deg,
target = measured), quiet after a hand touch; the CPU sim shows a slower (0.2-0.7 Hz) version with the same neck swing. Term for A:
- still: while the command is a stand (|v| < 0.05 m/s, |wz| < 0.1 rad/s), neck_w * neck speed^2 + trunk pitch/roll rate^2;
- stand_neck: at a standing command only, a tight neck pose reward (exp(-(dq/std)^2)); neck_hold stays loose for walking.
"""
from __future__ import annotations

import math

import torch

from mjlab.managers import EventTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import v14_env as E
import v16_toprone_env as T

ERROR_DEG = 40.0
SAT_FRAC = 0.95


def _servo(env, asset):
    ids = getattr(env, "_v16q_servo", None)
    if ids is None:
        ids = torch.as_tensor(asset.find_joints(E.SERVO_JOINTS)[0], device=env.device).long()
        env._v16q_servo = ids
    return ids


def backdrive(env, asset_name: str = "robot") -> torch.Tensor:
    """Sum over servo joints of |joint speed| (rad/s) where the actuator is saturated and the joint moves against its force."""
    a = env.scene[asset_name]
    ids = _servo(env, a)
    f = torch.nan_to_num(a.data.actuator_force, nan=0.0)
    lim = env.sim.model.actuator_forcerange[:, :, 1]
    if lim.dim() == 1:
        lim = lim.expand_as(f)
    v = torch.nan_to_num(a.data.joint_vel[:, ids], nan=0.0)
    sat = f.abs() >= SAT_FRAC * lim
    against = f * v < 0.0
    return (v.abs() * (sat & against).float()).sum(dim=1)


def limit_margin(env, margin: float = math.radians(15.0), asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", joint_names=("left_knee", "right_knee", "left_hip_pitch", "right_hip_pitch"))) -> torch.Tensor:
    """Sum of ((margin - distance to the nearer hard range end) / margin)^2 where positive."""
    a = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    q = a.data.joint_pos[:, ids]
    lim = a.data.joint_pos_limits[:, ids] if hasattr(a.data, "joint_pos_limits") else a.data.soft_joint_pos_limits[:, ids]
    d = torch.minimum(q - lim[..., 0], lim[..., 1] - q)
    return (torch.clamp(margin - d, min=0.0) / margin).square().sum(dim=1)


def target_error(env, asset_name: str = "robot", action_name: str = "joint_pos") -> torch.Tensor:
    """Sum over servo joints of rad beyond ERROR_DEG between the policy's target and the joint."""
    a = env.scene[asset_name]
    ids = _servo(env, a)
    tgt = env.action_manager.get_term(action_name)._processed_actions
    e = (tgt - a.data.joint_pos[:, ids]).abs()
    return torch.clamp(e - math.radians(ERROR_DEG), min=0.0).sum(dim=1)


def still(env, neck_w: float = 0.25, command_name: str = "twist", asset_name: str = "robot") -> torch.Tensor:
    """At a standing command: neck_w * neck speed^2 + trunk roll/pitch rate^2 (rad/s)."""
    a = env.scene[asset_name]
    cmd = env.command_manager.get_command(command_name)
    stand = (cmd[:, :2].norm(dim=1) < 0.05) & (cmd[:, 2].abs() < 0.1)
    ids = _servo(env, a)
    neck = a.data.joint_vel[:, ids[-1]]
    w = a.data.root_link_ang_vel_b[:, :2]
    return stand.float() * (neck_w * neck.square() + w.square().sum(dim=1))


def stand_neck(env, std: float = 0.1, command_name: str = "twist", asset_name: str = "robot") -> torch.Tensor:
    """At a standing command only: exp(-((neck - its default) / std)^2), so walking keeps neck_hold's loose pose. 2026-12-01: a tight
    neck_hold everywhere (std 0.1) made r3d stand dead still in sim but stopped it walking at 0.3."""
    a = env.scene[asset_name]
    cmd = env.command_manager.get_command(command_name)
    stand = (cmd[:, :2].norm(dim=1) < 0.05) & (cmd[:, 2].abs() < 0.1)
    ids = _servo(env, a)
    err = a.data.joint_pos[:, ids[-1]] - a.data.default_joint_pos[:, ids[-1]]
    return stand.float() * torch.exp(-(err / std).square())


def stand_com(env, std: float = 0.005, command_name: str = "twist",
              asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", geom_names=E.FOOT_SOLES)) -> torch.Tensor:
    """At a standing command only: exp(-(x / std)^2), x = the whole robot's CoM ahead of the midpoint of the two sole boxes, along
    the trunk's heading, m (each world's own randomized masses and CoM). 2026-12-05: nothing in the rewards said where to stand, so
    u2 held the model's CoM at +3.7 mm with the head on its limit and r3d at -2.3 mm, and on the robot, whose CoM is 4 mm ahead of
    the model they were trained on, u2 stood at +7 mm and walked only within a window under 2 mm wide
    (docs/results/2026-12-05-com-rig.md). The CoM offset is visible to the actor as the ankles' standing target error."""
    a = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    stand = (cmd[:, :2].norm(dim=1) < 0.05) & (cmd[:, 2].abs() < 0.1)
    mass = env.sim.model.body_mass[:, a.indexing.body_ids.long()]
    com = (mass[..., None] * a.data.body_com_pos_w).sum(dim=1) / mass.sum(dim=1, keepdim=True)
    d = com[:, :2] - a.data.geom_pos_w[:, asset_cfg.geom_ids, :2].mean(dim=1)
    yaw = a.data.heading_w
    x = d[:, 0] * torch.cos(yaw) + d[:, 1] * torch.sin(yaw)
    return stand.float() * torch.exp(-(x / std).square())


def reset_ramped_prone(env, env_ids: torch.Tensor, prob: float = 0.4, pitch_deg: tuple[float, float] = (40.0, 90.0),
                       roll_deg: float = 40.0, default_prob: float = 0.5, joint_std: float = 0.1, joint_range_frac: float = 0.9,
                       vel_prob: float = 0.5, ang_vel: float = 1.0, lin_vel: float = 0.2, z: tuple[float, float] = (0.07, 0.10),
                       extra_z_random: float = 0.04, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None:
    """A share `prob` of resets lying propped up face-down (widened 2026-12-01 on the user's word: a wider start makes a more
    adaptable B): trunk pitched U(pitch_deg) nose down (90 = flat; the robot met 45 deg propped up, took over at ~75 after the
    firmware ramp), log-rolled about the trunk's long axis U(+-roll_deg), one side lower (it rolled to -37 deg while rising); joints at the default pose + N(0, joint_std) (after the
    firmware's ramp) in `default_prob` of them, else uniform over joint_range_frac of each servo's range (legs folded under the
    body and anything else a fall leaves); in `vel_prob` a leftover trunk velocity (+-ang_vel rad/s per axis, +-lin_vel m/s: a
    hand-over from C, or a fall-back from a failed push). Dropped from `z` (+extra_z_random with random joints: legs reach below
    the trunk). Runs after random_prone_init (overwrites its root pose and joints for the chosen envs)."""
    if env_ids is None or len(env_ids) == 0:
        return
    dev = env.device
    ids = env_ids.to(dev).long()
    ids = ids[torch.rand(len(ids), device=dev) < prob]
    n = len(ids)
    if not n:
        return
    asset = env.scene[asset_cfg.name]
    pitch = torch.deg2rad(pitch_deg[0] + (pitch_deg[1] - pitch_deg[0]) * torch.rand(n, device=dev))
    roll = torch.deg2rad((torch.rand(n, device=dev) * 2 - 1) * roll_deg)
    q = T._quat_mul(T._axis_quat(1, pitch), T._axis_quat(2, roll))
    q = T._quat_mul(T._axis_quat(2, (torch.rand(n, device=dev) * 2 - 1) * math.pi), q)
    q = q / q.norm(dim=1, keepdim=True)
    rnd = torch.rand(n, device=dev) >= default_prob
    qadr = asset.indexing.free_joint_q_adr.long()
    vadr = asset.indexing.free_joint_v_adr.long()
    pos = env.sim.data.qpos[ids[:, None], qadr[None, :3]]
    pos[:, 2] = z[0] + (z[1] - z[0]) * torch.rand(n, device=dev) + extra_z_random * rnd.float() + env.scene.env_origins[ids, 2]
    env.sim.data.qpos[ids[:, None], qadr[None, :3]] = pos
    env.sim.data.qpos[ids[:, None], qadr[None, 3:7]] = q
    vel = torch.zeros(n, 6, device=dev)
    moving = torch.rand(n, device=dev) < vel_prob
    vel[:, :3] = (torch.rand(n, 3, device=dev) * 2 - 1) * lin_vel
    vel[:, 2] = vel[:, 2].clamp(max=0.0)
    vel[:, 3:] = (torch.rand(n, 3, device=dev) * 2 - 1) * ang_vel
    env.sim.data.qvel[ids[:, None], vadr[None, :]] = vel * moving[:, None].float()
    # every hinge (servo, play, structure): the default pose; the servo joints noisy, or uniform over their range
    nq = asset.data.default_joint_pos.shape[1]
    allj = torch.arange(nq, device=dev)
    val = asset.data.default_joint_pos[ids].clone()
    sj = _servo(env, asset)
    val[:, sj] += joint_std * torch.randn(n, len(sj), device=dev)
    if rnd.any():
        lim = asset.data.soft_joint_pos_limits[ids[rnd]][:, sj]
        mid, half = (lim[..., 0] + lim[..., 1]) / 2, (lim[..., 1] - lim[..., 0]) / 2 * joint_range_frac
        sub = val[rnd]
        sub[:, sj] = mid + half * (torch.rand_like(mid) * 2 - 1)
        val[rnd] = sub
    cols = asset.indexing.joint_q_adr[allj].long()
    env.sim.data.qpos[ids[:, None], cols[None, :]] = val
    env.sim.data.qvel[ids[:, None], asset.indexing.joint_v_adr[allj].long()[None, :]] = 0.0


def add_b_terms(cfg, ramp_prob: float = 0.0, backdrive_w: float = 0.0, limit_w: float = 0.0, error_w: float = 0.0) -> None:
    if ramp_prob > 0.0:
        cfg.events["reset_ramped_prone"] = EventTermCfg(func=reset_ramped_prone, mode="reset", params={"prob": ramp_prob})
    if backdrive_w > 0.0:
        cfg.rewards["backdrive"] = RewardTermCfg(func=backdrive, weight=-backdrive_w, params={})
    if limit_w > 0.0:
        cfg.rewards["limit_margin"] = RewardTermCfg(func=limit_margin, weight=-limit_w, params={"asset_cfg": SceneEntityCfg(
            "robot", joint_names=("left_knee", "right_knee", "left_hip_pitch", "right_hip_pitch"))})
    if error_w > 0.0:
        cfg.rewards["target_error"] = RewardTermCfg(func=target_error, weight=-error_w, params={})


def add_still(cfg, weight: float, neck_w: float = 0.25) -> None:
    if weight > 0.0:
        cfg.rewards["still"] = RewardTermCfg(func=still, weight=-weight, params={"neck_w": neck_w})


def add_stand_neck(cfg, weight: float, std: float = 0.1) -> None:
    if weight > 0.0:
        cfg.rewards["stand_neck"] = RewardTermCfg(func=stand_neck, weight=weight, params={"std": std})


def add_stand_com(cfg, weight: float, std: float = 0.005) -> None:
    if weight > 0.0:
        cfg.rewards["stand_com"] = RewardTermCfg(func=stand_com, weight=weight, params={"std": std})


def set_torque_scale(cfg, lo: float, hi: float) -> None:
    cfg.events["randomize_torque"].params["effort_limit_range"] = (lo, hi)
