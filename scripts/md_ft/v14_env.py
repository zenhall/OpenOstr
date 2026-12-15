"""Microduck's walking recipe on robot v14: make_microduck_velocity_env_cfg() with only what the body forces changed.

Every change is listed in docs/results/2026-11-07-microduck-finetune.md section "What differs from microduck", with why.
Rewards, their weights, commands' timing, pushes, PPO and the privileged critic are microduck's own code.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.velocity import mdp
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg
from mjlab_microduck.tasks.microduck_velstand_env_cfg import _collapse_curricula_to_final

import v14_robot
import v14_servo
from warm_start import EPS, JOINTS

SERVO_JOINTS = (r"^(?!passive_).*",)
LEG_JOINTS = (r"^(?!passive_|.*neck.*).*",)
PLAY_JOINTS = (r"^passive_.*_backlash$",)
HIP_ROLL = (r"^(left|right)_hip_roll$",)
FOOT_SOLES = (r"^(left|right)_foot_collision$",)
PITCH_ACTION_IDS = tuple(i for i, name in enumerate(JOINTS) if name.endswith(("hip_pitch", "knee", "ankle", "neck_pitch")))
TRUNK_COM_RANGE = (-0.015, 0.015)

# As configs/robot_v14_p8000_walk.yaml: the gears' play the encoders can't see, deg each way, drawn per joint per episode.
# The wider ranges of before (+-2.5-5 at the hip roll) stood in for the structure's elasticity; a dead zone can't do that.
PLAY_DEG = (0.0, v14_robot.PLAY_MAX_DEG)
# The EM-2030 fit is one hanging sysid at one setting, not a calibrated model like microduck's BAM: our own ranges.
KP_SCALE = (0.7, 1.4)
TORQUE_SCALE = (0.8, 1.15)
DAMPING_SCALE = (0.7, 1.5)
ARMATURE_SCALE = (0.5, 2.0)
FRICTIONLOSS_SCALE = (0.5, 2.0)
FOOT_FRICTION = (0.4, 2.0)          # silicone on glass; microduck's pad 0.7-1.3
TRUNK_MASS_SCALE = (0.88, 1.12)     # +-21 g around the 177 g trunk (the real 463 g robot): payload 28-70 g
LIMB_MASS_SCALE = (0.9, 1.1)
ENCODER_BIAS = (-0.035, 0.035)      # our hand calibration, sensors.joint_offset; microduck +-0.015
GYRO_SIGMA_MAX = 1.2                # rad/s, drawn per env: the robot's gyro has 3-5x the sim's content above 5 Hz (sensors.gyro_obs_noise)
COMMAND_LIN_X, COMMAND_LIN_Y, COMMAND_ANG_Z = (-0.3, 0.3), (-0.2, 0.2), (-1.0, 1.0)  # microduck +-0.4, +-0.3, +-1
MIN_TRUNK_Z = 0.065                 # only the soles collide here, the trunk would sink through the floor
# Where the looseness and the gyro noise start, and how many env steps until they are at full size. Training's own stages
# (iteration x 24): the walk first survives, then adapts.
RAMP_START, RAMP_END_STEPS = 0.3, 1000 * 24


def _ramp(env) -> float:
    return min(1.0, RAMP_START + (1.0 - RAMP_START) * env.common_step_counter / max(RAMP_END_STEPS, 1))


@requires_model_fields("jnt_range")
def randomize_play(env, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=PLAY_JOINTS),
                   play_deg=PLAY_DEG, full: bool = False) -> None:
    """Each passive hinge's range for this episode. Non-accumulating: it writes the range, not an offset."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = asset_cfg.joint_ids if not isinstance(asset_cfg.joint_ids, slice) else torch.arange(asset.num_joints)
    lo, hi = play_deg
    scale = 1.0 if full else _ramp(env)
    b = torch.deg2rad((lo + (hi - lo) * torch.rand(len(env_ids), len(ids), device=env.device)) * scale)
    jnt = asset.indexing.joint_ids[torch.as_tensor(ids, device=env.device)].long()
    grid_e, grid_j = torch.meshgrid(env_ids.to(env.device).long(), jnt, indexing="ij")
    env.sim.model.jnt_range[grid_e, grid_j, 0] = -b
    env.sim.model.jnt_range[grid_e, grid_j, 1] = b


@requires_model_fields("jnt_stiffness")
def randomize_springs(env, env_ids: torch.Tensor | None, gear_k=(0.0, 0.0), structure: dict | None = None, structure_scale=(1.0, 1.0),
                      asset_name: str = "robot") -> None:
    """Per joint and episode: the gears' spring (passive_*_backlash) uniform in gear_k, N*m/rad, and each structure spring
    (passive_*_structure) its nominal k (structure: part of the name -> (k, c)) times a draw in structure_scale, one range or one per part."""
    asset = env.scene[asset_name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    names = list(asset.joint_names)
    rows = []
    for i, n in enumerate(names):
        if n.endswith("_backlash"):
            rows.append((i, gear_k[0], gear_k[1]))
        elif n.endswith("_structure") and structure:
            part, (k, _) = next((p, v) for p, v in structure.items() if p in n)
            lo, hi = structure_scale[part] if isinstance(structure_scale, dict) else structure_scale
            rows.append((i, k * lo, k * hi))
    if not rows:
        return
    local = torch.as_tensor([r[0] for r in rows], device=env.device)
    lo = torch.as_tensor([r[1] for r in rows], device=env.device, dtype=torch.float32)
    hi = torch.as_tensor([r[2] for r in rows], device=env.device, dtype=torch.float32)
    k = lo + (hi - lo) * torch.rand(len(env_ids), len(rows), device=env.device)
    jnt = asset.indexing.joint_ids[local].long()
    grid_e, grid_j = torch.meshgrid(env_ids.to(env.device).long(), jnt, indexing="ij")
    env.sim.model.jnt_stiffness[grid_e, grid_j] = k


@requires_model_fields("jnt_stiffness")
def randomize_bends(env, env_ids: torch.Tensor | None, bends: tuple = (), share: float = 0.0, scale=(1.0, 1.0),
                    structure: dict | None = None, hip_parts=("hip_pitch", "hip_roll"), asset_name: str = "robot") -> None:
    """Where the hip gives this episode (2026-12-01; runs after randomize_springs, which it overrides for the hip):
    a share of the episodes at the yaw horn's bend hinges (passive_*_bend<i>, k x a log-uniform draw in scale, one draw per
    episode for both axes and both legs) with the hip pitch / hip roll structure springs stiff (x BEND_STIFF, the CPU screen's
    A plants have none); the others keep randomize_springs' structure draw and have the bends stiff."""
    asset = env.scene[asset_name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    names = list(asset.joint_names)
    n = len(env_ids)
    bend_ep = torch.rand(n, device=env.device) < share
    lo, hi = math.log(scale[0]), math.log(scale[1])
    f = torch.exp(lo + (hi - lo) * torch.rand(n, device=env.device))
    e = env_ids.to(env.device).long()
    for i, name in enumerate(names):
        jnt = int(asset.indexing.joint_ids[i])
        if "_bend" in name:
            k = float(bends[int(name[-1])][2])
            env.sim.model.jnt_stiffness[e, jnt] = torch.where(bend_ep, k * f, torch.full_like(f, k * v14_robot.BEND_STIFF))
        elif name.endswith("_structure") and structure and any(p in name for p in hip_parts):
            k = float(next(v for p, v in structure.items() if p in name)[0])
            cur = env.sim.model.jnt_stiffness[e, jnt]
            env.sim.model.jnt_stiffness[e, jnt] = torch.where(bend_ep, torch.full_like(cur, k * v14_robot.BEND_STIFF), cur)


def base_ang_vel_noisy(env, max_angle_deg: float = 6.0, sigma_max: float = GYRO_SIGMA_MAX,
                       gyro_split: float | None = None, command_threshold: float = 0.01,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Misaligned gyro with per-env white noise, optionally redrawn by command."""
    asset = env.scene[asset_cfg.name]
    q = microduck_mdp._imu_misalignment_quat(env, math.radians(max_angle_deg))
    w = quat_apply(q, asset.data.root_link_ang_vel_b)
    if gyro_split is not None:
        twist = env.command_manager.get_term("twist")
        counter = twist.command_counter
        state = getattr(env, "_v14_gyro_command_draw", None)
        if state is None:
            state = env._v14_gyro_command_draw = (torch.full_like(counter, -1), torch.zeros_like(w[:, 0]))
        last_counter, draw = state
        draw.copy_(torch.where(counter != last_counter, torch.rand_like(draw), draw))
        last_counter.copy_(counter)
        speed = torch.linalg.vector_norm(twist.command[:, :2], dim=1) + twist.command[:, 2].abs()
        sigma = torch.where(speed > command_threshold, gyro_split + (sigma_max - gyro_split) * draw, gyro_split * draw)
        return w + torch.randn_like(w) * sigma[:, None]
    sig = getattr(env, "_v14_gyro_sigma", None)
    if sig is None:
        sig = env._v14_gyro_sigma = torch.rand(env.num_envs, 1, device=env.device) * sigma_max
    return w + torch.randn_like(w) * sig * _ramp(env)


def reset_gyro_command_draw(env, env_ids: torch.Tensor) -> None:
    state = getattr(env, "_v14_gyro_command_draw", None)
    if state is not None:
        state[0][env_ids] = -1


@requires_model_fields("body_ipos", recompute=RecomputeLevel.set_const)
def randomize_com_y(env, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg, com_y: tuple[float, float]) -> None:
    """Draw the requested whole-robot lateral displacement using each world's randomized mass ratio."""
    asset = env.scene[asset_cfg.name]
    trunk = asset.indexing.body_ids[asset_cfg.body_ids].long()
    body_ids = asset.indexing.body_ids.long()
    mass = env.sim.model.body_mass[env_ids[:, None], body_ids]
    trunk_mass = env.sim.model.body_mass[env_ids[:, None], trunk]
    offsets = torch.empty((len(env_ids), 3), device=env.device).uniform_(*TRUNK_COM_RANGE)
    offsets[:, 1].uniform_(*com_y)
    offsets[:, 1] *= mass.sum(dim=1) / trunk_mass[:, 0]
    nominal = env.sim.get_default_field("body_ipos")[trunk]
    env.sim.model.body_ipos[env_ids[:, None], trunk] = nominal + offsets[:, None, :]


@requires_model_fields("actuator_gainprm", "actuator_biasprm", "actuator_forcerange")
def randomize_hiproll(env, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg,
                      kp_range: tuple[float, float] | None, torque_range: tuple[float, float] | None) -> None:
    """Override just the two hip-roll servos in the existing delay groups."""
    asset = env.scene[asset_cfg.name]
    ids = asset.indexing.ctrl_ids[asset_cfg.actuator_ids].long()
    rows = env_ids[:, None]
    sim = env.sim
    if kp_range is not None:
        scale = torch.empty((len(env_ids), len(ids)), device=env.device).uniform_(*kp_range)
        sim.model.actuator_gainprm[rows, ids, 0] = sim.get_default_field("actuator_gainprm")[ids, 0] * scale
        sim.model.actuator_biasprm[rows, ids, 1] = sim.get_default_field("actuator_biasprm")[ids, 1] * scale
    if torque_range is not None:
        scale = torch.empty((len(env_ids), len(ids), 1), device=env.device).uniform_(*torque_range)
        sim.model.actuator_forcerange[rows, ids] = sim.get_default_field("actuator_forcerange")[ids] * scale


def reset_tilt_on_soles(env, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg,
                        pitch_range: tuple[float, float], roll_limit: float, rate_limit: float) -> None:
    """Tilt the reset pose and place the lowest corner of either sole 1 mm above the plane."""
    asset = env.scene[asset_cfg.name]
    qadr = asset.indexing.free_joint_q_adr.long()
    vadr = asset.indexing.free_joint_v_adr.long()
    geom_ids = asset.indexing.geom_ids[asset_cfg.geom_ids].long()
    roll = torch.empty(len(env_ids), device=env.device).uniform_(-roll_limit, roll_limit)
    pitch = torch.empty_like(roll).uniform_(*pitch_range)
    delta = quat_from_euler_xyz(roll, pitch, torch.zeros_like(roll))
    pose = env.sim.data.qpos[env_ids[:, None], qadr]
    pose[:, 3:] = quat_mul(pose[:, 3:], delta)
    asset.write_root_link_pose_to_sim(pose, env_ids)
    # Reset events run before mjlab refreshes derived positions. Only FK is needed here.
    with wp.ScopedDevice(env.sim.wp_device):
        mjwarp.kinematics(env.sim.wp_model, env.sim.wp_data)
    centers_z = env.sim.data.geom_xpos[env_ids[:, None], geom_ids, 2]
    vertical = env.sim.data.geom_xmat[env_ids[:, None], geom_ids, 2, :]
    half_sizes = env.sim.get_default_field("geom_size")[geom_ids]
    lowest_z = (centers_z - (vertical.abs() * half_sizes).sum(dim=-1)).amin(dim=1)
    pose[:, 2] += env.scene.env_origins[env_ids, 2] + 0.001 - lowest_z
    asset.write_root_link_pose_to_sim(pose, env_ids)
    # MuJoCo free joints store angular qvel in body axes. +y means nose down.
    env.sim.data.qvel[env_ids, vadr[4]] = torch.empty_like(roll).uniform_(-rate_limit, rate_limit)


class PitchAnchor(ManagerTermBase):
    """Frozen reference policy evaluated before the observation manager advances to the next frame."""

    def __init__(self, cfg, env):
        super().__init__(env)
        action_names = env.action_manager.get_term("joint_pos").target_names
        with np.load(cfg.params["policy"]) as policy:
            if json.loads(str(policy["meta"]))["joints"] != list(action_names) or list(action_names) != JOINTS:
                raise ValueError("Anchor policy and environment have different joint orders")

            def tensor(name):
                return torch.as_tensor(policy[name], dtype=torch.float32, device=env.device)

            self.mean = tensor("obs_normalizer._mean")
            self.scale = tensor("obs_normalizer._std") + EPS
            self.layers = [(tensor(f"mlp.{i}.weight"), tensor(f"mlp.{i}.bias")) for i in (0, 2, 4, 6)]

    @torch.no_grad()
    def __call__(self, env, policy: Path, weight_end: float, decay_steps: int) -> torch.Tensor:
        del policy
        # The wrapper supplies pre-clip actions. compute() returns the same cached
        # actor obs the runner received, without drawing noise or updating history.
        obs = env.observation_manager.compute()["actor"]
        x = (obs - self.mean) / self.scale
        for w, b in self.layers[:-1]:
            x = torch.nn.functional.elu(torch.nn.functional.linear(x, w, b))
        w, b = self.layers[-1]
        target = torch.nn.functional.linear(x, w, b)
        mse = (env._v14_raw_action[:, PITCH_ACTION_IDS] - target[:, PITCH_ACTION_IDS]).square().mean(dim=1)
        elapsed = env.common_step_counter - env._v14_anchor_start - 1
        fraction = min(max(elapsed / max(decay_steps - 1, 1), 0.0), 1.0)
        return -mse * (1.0 + (weight_end - 1.0) * fraction)


class AnchoredVecEnvWrapper(RslRlVecEnvWrapper):
    def step(self, actions):
        self.unwrapped._v14_raw_action = actions.to(self.device)
        return super().step(actions)


def joint_pos_encoder(env, cpr: float = 0.0, read_through: bool = False,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=SERVO_JOINTS)) -> torch.Tensor:
    """What the robot's encoders report, minus the default pose: through the gears' give, with the calibration's offset, on the
    10-bit grid (v14_servo.reading). microduck's joint_pos(biased=True) is this with cpr 0 and read_through False."""
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    return v14_servo.reading(asset, ids, cpr, read_through) - asset.data.default_joint_pos[:, ids]


def joint_vel_encoder(env, cpr: float = 0.0, read_through: bool = False,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=SERVO_JOINTS)) -> torch.Tensor:
    """What the host computes on the robot: the last two encoder readings' difference over the control period.

    microduck reads its servos' velocity register, one control step old. Ours (the EM-2030's) has never been checked, so
    the policy gets the signal we know it will get. The encoder's offset cancels in the difference. Safe to call several
    times per step (the actor group calls it; the counter keeps it to one update per step).
    """
    asset = env.scene[asset_cfg.name]
    q = v14_servo.reading(asset, asset_cfg.joint_ids, cpr, read_through, biased=False)
    state = getattr(env, "_v14_q_fd", None)
    if state is None:
        state = env._v14_q_fd = {"step": -1, "prev": q.clone(), "cur": q.clone()}
    if state["step"] != env.common_step_counter:
        state["prev"], state["cur"] = state["cur"], q.clone()
        state["step"] = env.common_step_counter
    fresh = env.episode_length_buf == 0
    prev = torch.where(fresh[:, None], state["cur"], state["prev"])
    return (state["cur"] - prev) / env.step_dt


def neck_hold(env, std: float = 0.5, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=("^neck_pitch$",))) -> torch.Tensor:
    """microduck's head_pose_tracking on the one joint we have, at a command of 0: keeps its 2.0 of reward mass."""
    asset = env.scene[asset_cfg.name]
    err = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.exp(-(err / std) ** 2).mean(dim=-1)


def trunk_pitch(env, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("trunk",))) -> torch.Tensor:
    """exp(-(pitch / std)^2) of the trunk's true pitch (nose down +), roll left out. microduck's `upright` charges roll and
    pitch together, and our policies step with a large side rock (roll sd 9-11 deg), so raising it would also cut that.
    Added 2026-11-25: on the stiffer (reinforced) hip w1@2899 walks leaning +6.7 deg in sim, the robot +8.5 and falls forward;
    the robot walked its full 5 s only once made to lean back 2 deg."""
    asset = env.scene[asset_cfg.name]
    q = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
    fwd = quat_apply(q, torch.tensor([1.0, 0.0, 0.0], device=q.device).expand(q.shape[0], 3))
    pitch = torch.asin(torch.clamp(-fwd[:, 2], -1.0, 1.0))
    return torch.exp(-(pitch / std) ** 2)


def progress(env, command_name: str = "twist", min_speed: float = 0.05,
             asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """The share of the commanded planar speed achieved along the command's direction, clipped to [-1, 1]; 0 for commands
    slower than min_speed (standing). Linear, so it pulls everywhere: track_linear_velocity's Gaussian (std^2 0.05) is nearly
    flat for a policy at 0.03 m/s under a 0.15-0.3 command, and the air-time reward pays stepping in place as much as walking
    (docs/results/2026-11-26-why-slow.md sections 7-8). Added 2026-11-26."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    speed = torch.linalg.norm(cmd, dim=1)
    along = torch.sum(asset.data.root_link_lin_vel_b[:, :2] * cmd, dim=1) / torch.clamp(speed, min=1e-6)
    share = torch.clamp(along / torch.clamp(speed, min=min_speed), -1.0, 1.0)
    return torch.where(speed > min_speed, share, torch.zeros_like(share))


DRIVE_RANGE_SCALE = 0.95   # scripts/run_biped.model_joints: the firmware's drive range is the model's joint range x 0.95


def drive_ranges(model_dir: Path | None = None) -> dict[str, tuple[float, float]]:
    """Joint -> (lo, hi) rad the firmware clamps position targets to (firmware/src/biped_safety.cpp, DriveLo/DriveHi; the host
    sends the model's joint range x 0.95, narrowed further by the calibration where that is tighter)."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(Path(model_dir or v14_robot.MODEL_DIR) / "robot.xml"))
    return {j: tuple(float(x) * DRIVE_RANGE_SCALE for x in m.jnt_range[m.joint(j).id]) for j in JOINTS}


def target_excess(env, action_name: str = "joint_pos") -> torch.Tensor:
    """Sum over joints of how far the unclamped position target lies outside the clamp, rad. Beyond the clamp every sampled
    action gives the same target, so exploration has no effect there and PPO gets no gradient back; this term supplies one.
    (2026-11-26: ssB/ssF held the seated knee target at -8.5 rad against a -2.4 stop, docs/results/2026-11-26-sitstand-velstand.md.)"""
    term = env.action_manager.get_term(action_name)
    target = term.raw_action * term._scale + term._offset
    lo, hi = term._clip[..., 0], term._clip[..., 1]
    return (torch.relu(lo - target) + torch.relu(target - hi)).sum(dim=1)


def clamp_targets(cfg: ManagerBasedRlEnvCfg, excess_weight: float = 1.0, model_dir: Path | None = None) -> None:
    """Clamp position targets to the firmware's drive range, as the robot does, and penalise the unclamped excess (L1, rad).
    model_dir: the robot's (v14_robot.Plant.model_dir); the joint ranges of v14 and v16 are the same."""
    cfg.actions["joint_pos"].clip = {f"^{j}$": r for j, r in drive_ranges(model_dir).items()}
    if excess_weight > 0.0:
        cfg.rewards["target_excess"] = RewardTermCfg(func=target_excess, weight=-excess_weight)


def head_mass_nominal(pl: "v14_robot.Plant") -> float:
    """kg of the fused "neck" body (all the neck axis carries) as the plant builds it."""
    table = v14_robot._composite(__import__("mujoco").MjModel.from_xml_path(str(pl.model_dir / "robot.xml")), True, pl.measured)
    return float(table["neck"][0])


def add_head_randomization(e: dict, pl: "v14_robot.Plant", head_mass: tuple[float, float] | None, head_com: float) -> None:
    """The limbs' +-10 % mass, and the head's: within head_mass (kg) if given, else the limbs' range; its CoM +-head_com per reset."""
    limbs = (".*hip_yaw", ".*hip_roll", ".*thigh", ".*shank", ".*foot") + (() if head_mass else ("neck",))
    e["randomize_limb_mass"] = EventTermCfg(func=dr.pseudo_inertia, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=limbs), "alpha_range": tuple(math.log(s) / 2.0 for s in LIMB_MASS_SCALE)})
    if head_mass:
        nominal = head_mass_nominal(pl)
        e["randomize_head_mass"] = EventTermCfg(func=dr.pseudo_inertia, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("neck",)),
            "alpha_range": tuple(math.log(x / nominal) / 2.0 for x in head_mass)})
    if head_com > 0.0:
        e["randomize_head_com"] = EventTermCfg(func=dr.body_ipos, mode="reset", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("neck",)), "operation": "add", "ranges": (-head_com, head_com)})


def make_v14_env_cfg(play: bool = False, with_play_joints: bool = True, air_min: float = 0.125,
                     air_weight: float = 3.0, collapse_action_rate: bool = True, ang_var: float = 0.5, lin_var: float = 0.1,
                     plant: "str | v14_robot.Plant" = "fit", *, push_x: float | None = None, push_y: float | None = None,
                     com_y: tuple[float, float] | None = None, hiproll_kp: tuple[float, float] | None = None,
                     hiproll_torque: tuple[float, float] | None = None, tilt_pitch: tuple[float, float] | None = None,
                     tilt_roll: float = 0.0, tilt_rate: float = 0.0, gyro_split: float | None = None,
                     anchor: Path | None = None, anchor_weight: tuple[float, float] = (1.0, 0.2),
                     anchor_steps: int = 1, pitch_weight: float = 0.0, pitch_std: float = 0.1,
                     lin_weight: float | None = None, progress_weight: float = 0.0,
                     cmd_x: tuple[float, float] | None = None, base=None, sit_collisions: bool = False,
                     min_trunk_z: float | None = None, neck_std: float = 0.5, head_mass: tuple[float, float] | None = None,
                     head_com: float = 0.0, air_max: float | None = None,
                     foot_height: float | None = None) -> ManagerBasedRlEnvCfg:
    """plant: v14_robot.plant, "fit" (md_v14_p5 and before) or "measured" (the CPU env's configs/robot_v14_md_p8000.yaml), "v16", or a
    Plant (its default_pose is what actions and observations are relative to). neck_std: neck_hold's std, rad (microduck's head pose
    reward is tighter). head_mass: kg range for everything the neck axis carries (the fused "neck" body), drawn once per env around
    the plant's nominal; head_com: +-m added to that body's CoM per axis at every reset (microduck's randomize_head_com, 2026-11-30
    for v16's unweighed head). air_max: air_time's upper end, s (None: microduck's 0.300); foot_height: foot_clearance's and
    foot_swing_height's target_height, m (None: microduck's 0.02). Both 2026-12-08, for the short-step line."""
    pl = v14_robot.as_plant(plant)
    # base: a microduck env built on its velocity recipe (v14_velstand_env passes its velstand); sit_collisions: the trunk, head,
    # thighs and shanks touch the floor too; min_trunk_z: the too_low termination (MIN_TRUNK_Z; velstand has none, falls are
    # what it trains on).
    cfg = (base or make_microduck_velocity_env_cfg)(play=play, rough=False)
    action_rate_stages = cfg.curriculum["action_rate_weight"].params["weight_stages"]

    # ---- robot
    cfg.scene.entities = {"robot": v14_robot.make_robot_cfg(play=with_play_joints, plant_name=pl, sit_collisions=sit_collisions)}
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "self_collision")
    cfg.viewer.body_name = "trunk"

    # ---- rewards: microduck's, the body names and the head terms aside
    r = cfg.rewards
    r["pose"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=LEG_JOINTS)
    r["upright"].params["asset_cfg"].body_names = ("trunk",)
    r["body_ang_vel"].params["asset_cfg"].body_names = ("trunk",)
    r["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=SERVO_JOINTS)
    for name in ("self_collisions", "head_pose_tracking", "head_pose_bias", "body_pose_tracking"):
        r.pop(name, None)
    r["neck_hold"] = RewardTermCfg(func=neck_hold, weight=2.0, params={"std": neck_std})
    r["track_angular_velocity"].params["std"] = math.sqrt(ang_var)
    r["track_linear_velocity"].params["std"] = math.sqrt(lin_var)
    if lin_weight is not None:
        r["track_linear_velocity"].weight = lin_weight
    if progress_weight > 0.0:
        r["progress"] = RewardTermCfg(func=progress, weight=progress_weight, params={"command_name": "twist"})
    r["air_time"].weight = air_weight
    r["air_time"].params["threshold_min"] = air_min
    if air_max is not None:
        r["air_time"].params["threshold_max"] = air_max
    if foot_height is not None:
        for name in ("foot_clearance", "foot_swing_height"):
            r[name].params["target_height"] = foot_height
    if anchor is not None:
        r["pitch_anchor"] = RewardTermCfg(func=PitchAnchor, weight=anchor_weight[0], params={
            "policy": anchor, "weight_end": anchor_weight[1] / anchor_weight[0], "decay_steps": anchor_steps})
    if pitch_weight > 0.0:
        r["trunk_pitch"] = RewardTermCfg(func=trunk_pitch, weight=pitch_weight, params={
            "std": pitch_std, "asset_cfg": SceneEntityCfg("robot", body_names=("trunk",))})

    # ---- commands: no head or body pose to command
    for name in ("head_pose", "body_pose"):
        cfg.commands.pop(name)
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x, twist.ranges.lin_vel_y, twist.ranges.ang_vel_z = cmd_x or COMMAND_LIN_X, COMMAND_LIN_Y, COMMAND_ANG_Z

    # ---- observations: 42, base_ang_vel, projected_gravity, joint_pos, joint_vel, actions, command
    for group in ("actor", "critic"):
        for name in ("head_command", "body_command"):
            cfg.observations[group].terms.pop(name)
    actor = cfg.observations["actor"].terms
    actor["base_ang_vel"].func = base_ang_vel_noisy
    actor["base_ang_vel"].params = {"max_angle_deg": 6.0, "sigma_max": GYRO_SIGMA_MAX}
    if gyro_split is not None:
        actor["base_ang_vel"].params.update(gyro_split=gyro_split, command_threshold=r["air_time"].params["command_threshold"])
    through = pl.read_through and with_play_joints
    enc = {"cpr": pl.counts_per_rad, "read_through": through}
    actor["joint_vel"] = ObservationTermCfg(func=joint_vel_encoder, params={**enc, "asset_cfg": SceneEntityCfg("robot", joint_names=SERVO_JOINTS)},
                                            noise=Unoise(n_min=-0.25, n_max=0.25))
    if pl.counts_per_rad > 0 or through:
        # the counts themselves: microduck's +-0.001 noise on top would only blur the grid
        actor["joint_pos"] = ObservationTermCfg(func=joint_pos_encoder, params={**enc, "asset_cfg": SceneEntityCfg("robot", joint_names=SERVO_JOINTS)})

    # ---- events
    e = cfg.events
    for name in ("expand_bam_friction_fields", "randomize_head_com", "randomize_joint_friction"):
        e.pop(name, None)
    tz = v14_robot.trunk_z(pl)
    e["reset_base"].params["pose_range"]["z"] = (tz + 0.0005, tz + 0.0105)
    if tilt_pitch is not None or tilt_roll or tilt_rate:
        e["reset_tilt_on_soles"] = EventTermCfg(func=reset_tilt_on_soles, mode="reset", params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_SOLES),
            "pitch_range": tuple(map(math.radians, tilt_pitch or (0.0, 0.0))),
            "roll_limit": math.radians(tilt_roll), "rate_limit": tilt_rate})
    if gyro_split is not None:
        e["reset_gyro_command_draw"] = EventTermCfg(func=reset_gyro_command_draw, mode="reset")
    for axis, limit in (("x", push_x), ("y", push_y)):
        if limit is not None:
            e["push_robot"].params["velocity_range"][axis] = (-limit, limit)
    e["foot_friction"].params["ranges"] = FOOT_FRICTION
    e["encoder_bias"].params["bias_range"] = ENCODER_BIAS
    e["encoder_bias"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=SERVO_JOINTS)
    e["randomize_com"].params["asset_cfg"] = SceneEntityCfg("robot", body_names=("trunk",))
    e["randomize_com"].params["ranges"] = TRUNK_COM_RANGE
    if com_y is not None:
        e["randomize_com"] = EventTermCfg(func=randomize_com_y, mode="reset", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk",)), "com_y": com_y})
        cfg.curriculum.pop("com_range", None)
    e["randomize_mass_inertia"].params["asset_cfg"] = SceneEntityCfg("robot", body_names=("trunk",))
    e["randomize_mass_inertia"].params["alpha_range"] = tuple(math.log(s) / 2.0 for s in TRUNK_MASS_SCALE)
    add_head_randomization(e, pl, head_mass, head_com)
    servos = SceneEntityCfg("robot", joint_names=SERVO_JOINTS)
    e["randomize_armature"].params.update(asset_cfg=servos, ranges=ARMATURE_SCALE)
    e["randomize_frictionloss"] = EventTermCfg(func=dr.joint_friction, mode="reset", params={"asset_cfg": servos, "operation": "scale", "ranges": FRICTIONLOSS_SCALE})
    e["randomize_damping"] = EventTermCfg(func=dr.joint_damping, mode="reset", params={"asset_cfg": servos, "operation": "scale", "ranges": DAMPING_SCALE})
    e["randomize_kp"] = EventTermCfg(func=dr.pd_gains, mode="reset", params={"kp_range": KP_SCALE, "kd_range": (1.0, 1.0), "asset_cfg": SceneEntityCfg("robot")})
    e["randomize_torque"] = EventTermCfg(func=dr.effort_limits, mode="reset", params={"effort_limit_range": TORQUE_SCALE, "asset_cfg": SceneEntityCfg("robot")})
    if hiproll_kp is not None or hiproll_torque is not None:
        e["randomize_hiproll"] = EventTermCfg(func=randomize_hiproll, mode="reset", params={
            "asset_cfg": SceneEntityCfg("robot", actuator_names=HIP_ROLL),
            "kp_range": hiproll_kp, "torque_range": hiproll_torque})
    if with_play_joints:
        e["randomize_play"] = EventTermCfg(func=randomize_play, mode="reset", params={"asset_cfg": SceneEntityCfg("robot", joint_names=PLAY_JOINTS),
                                                                                      "play_deg": pl.play_deg})
    if (with_play_joints and pl.play_stiffness[1] > 0) or pl.structure:
        e["randomize_springs"] = EventTermCfg(func=randomize_springs, mode="reset", params={
            "gear_k": pl.play_stiffness, "structure": pl.structure,
            "structure_scale": {p: pl.structure_scale_part.get(p, pl.structure_scale) for p in pl.structure} if pl.structure_scale_part else pl.structure_scale})
    if pl.bends:
        e["randomize_bends"] = EventTermCfg(func=randomize_bends, mode="reset", params={
            "bends": pl.bends, "share": pl.bend_share, "scale": pl.bend_scale, "structure": pl.structure})
    if pl.counts_per_rad > 0:
        e["redraw_grid"] = EventTermCfg(func=v14_servo.redraw_grid, mode="reset", params={})

    # ---- terminations
    if base is None or min_trunk_z is not None:
        cfg.terminations["too_low"] = TerminationTermCfg(func=mdp.root_height_below_minimum,
                                                         params={"minimum_height": MIN_TRUNK_Z if min_trunk_z is None else min_trunk_z})

    # ---- curricula: the policy comes from a finished run, so its curricula stand at their final stages (microduck's rule
    # for a warm start, velstand's _collapse_curricula_to_final). The head's are gone with the head.
    for name in ("head_pose_range", "body_pose_range", "head_com_range", "head_pose_bias_weight"):
        cfg.curriculum.pop(name, None)
    _collapse_curricula_to_final(cfg)
    if not collapse_action_rate:
        cfg.curriculum["action_rate_weight"].params["weight_stages"] = action_rate_stages
        r["action_rate_l2"].weight = action_rate_stages[0]["weight"]
    return cfg


def make_v14_rl_cfg(run_name: str, max_iterations: int, init_std: float = 0.1, learning_rate: float = 3e-4, entropy_coef: float = 0.01, save_interval: int = 100):
    """microduck's PPO (MicroduckRlCfg). Lower start: the adaptive schedule takes it from here. std: see the doc."""
    actor = replace(MicroduckRlCfg.actor, distribution_cfg={**MicroduckRlCfg.actor.distribution_cfg, "init_std": init_std})
    algo = replace(MicroduckRlCfg.algorithm, learning_rate=learning_rate, entropy_coef=entropy_coef)
    return replace(MicroduckRlCfg, actor=actor, algorithm=algo, logger="tensorboard", upload_model=False, wandb_project="ostrbot",
                   experiment_name="md_v14", run_name=run_name, save_interval=save_interval, max_iterations=max_iterations)
