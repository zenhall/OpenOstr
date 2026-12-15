"""Policy C (2026-11-30): from any fallen pose that isn't face-down onto the face (prone) and lie still there, so that the get-up
policy (B, velstand, which gets up from face-down) can take over. A separate policy, switched by the host on tilt.

Built on v14_velstand_env (robot with the sit/fall collisions, 42 observations, v14_env's randomization, the privileged critic),
with everything task-specific replaced:
- resets: the robot dropped a few cm above the floor in a fallen orientation and left to settle: face-down rotated about its long
  axis (body z) by theta, |theta| in [ROLL_MIN, roll_max] (90 = on a side, 180 = flat on the back), a little pitch/yaw noise, the
  servo joints random over 0.9 of their range in most envs, else the default pose; a share at a uniformly random orientation (odd
  poses), dropped from higher. roll_max widens from near-on-side to flat on the back over training: microduck's partial-roll
  spawns (microduck_standup_env_cfg face_up_roll_max) as a reverse curriculum, since supine to prone pays nothing until it rolls.
- rewards: prone progress = the rise of phi = gravity in the trunk frame along +x (1 face-down, 0 on a side, -1 face-up), paid
  as a potential difference (rising pays, holding pays 0) and only while the trunk is low (no flinging it through the air:
  microduck's roulade pays rotation only in ground contact); once prone (phi > cos 25 deg): stillness and a leg pose near the
  default pose (what B starts from after the host's ramp); torque, action-rate and joint-limit costs; targets clamped as the
  firmware does (train_md --clamp-targets).
- no fall termination, 5 s episodes; command fixed at 0.
"""
from __future__ import annotations

import math

import torch

from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

import v14_env as E
import v14_robot
import v14_velstand_env as VS
from mjlab_microduck.tasks import mdp as microduck_mdp

EPISODE_S = 5.0
ROLL_MIN = math.radians(45.0)            # starts closer to face-down than this are already prone enough: not sampled
ROLL_STAGES = ((0, 110.0), (150, 135.0), (300, 160.0), (450, 180.0))   # (iteration, roll_max deg)
PRONE_COS = math.cos(math.radians(25.0))
LOW_Z = 0.085                            # m: trunk below this counts as on the ground (standing 0.107, lying 0.03-0.06)
SO3_PROB = 0.2
JOINT_RANDOM_PROB = 0.7
DROP_Z = (0.06, 0.09)                    # trunk origin above the floor at the spawn: lying face-down it rests at ~0.04
EXTRA_Z_RANDOM = 0.05                    # more for random joints / orientations (folded legs reach below the trunk)


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], dim=-1)


def _axis_quat(axis: int, angle: torch.Tensor) -> torch.Tensor:
    q = torch.zeros(*angle.shape, 4, device=angle.device)
    q[..., 0] = torch.cos(angle / 2)
    q[..., 1 + axis] = torch.sin(angle / 2)
    return q


def phi(env, asset_name: str = "robot") -> torch.Tensor:
    """Gravity in the trunk frame along its forward axis: 1 lying face-down, -1 on the back."""
    return env.scene[asset_name].data.projected_gravity_b[:, 0]


def reset_fallen(env, env_ids: torch.Tensor, roll_max: float = math.radians(110.0), roll_min: float = ROLL_MIN,
                 so3_prob: float = SO3_PROB, joint_random_prob: float = JOINT_RANDOM_PROB, joint_range_frac: float = 0.9,
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None:
    """The fallen starts of the module doc. Runs after reset_base / reset_robot_joints (it overwrites the root pose)."""
    if env_ids is None or len(env_ids) == 0:
        return
    asset = env.scene[asset_cfg.name]
    dev = env.device
    n = len(env_ids)
    s = 2.0 ** -0.5
    face_down = torch.tensor([s, 0.0, s, 0.0], device=dev).expand(n, 4)            # +90 deg pitch: nose down
    theta = (roll_min + (roll_max - roll_min) * torch.rand(n, device=dev)) * torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    q = _quat_mul(face_down, _axis_quat(2, theta))                                   # log-roll about the body's long axis
    q = _quat_mul(q, _axis_quat(1, (torch.rand(n, device=dev) * 2 - 1) * math.radians(15.0)))
    q = _quat_mul(_axis_quat(2, (torch.rand(n, device=dev) * 2 - 1) * math.pi), q)  # world yaw
    so3 = torch.rand(n, device=dev) < so3_prob
    if so3.any():
        u = torch.randn(int(so3.sum()), 4, device=dev)
        q[so3] = u / u.norm(dim=1, keepdim=True)
    q = q / q.norm(dim=1, keepdim=True)
    ids = env_ids.to(dev).long()
    qadr = asset.indexing.free_joint_q_adr.long()
    vadr = asset.indexing.free_joint_v_adr.long()
    rnd = (torch.rand(n, device=dev) < joint_random_prob) | so3
    z = DROP_Z[0] + (DROP_Z[1] - DROP_Z[0]) * torch.rand(n, device=dev) + EXTRA_Z_RANDOM * rnd.float()
    pos = env.sim.data.qpos[ids[:, None], qadr[None, :3]]
    pos[:, 2] = z + env.scene.env_origins[ids, 2]
    env.sim.data.qpos[ids[:, None], qadr[None, :3]] = pos
    env.sim.data.qpos[ids[:, None], qadr[None, 3:7]] = q
    env.sim.data.qvel[ids[:, None], vadr[None, :]] = 0.0
    if rnd.any():
        servo = asset.find_joints(E.SERVO_JOINTS)[0]
        jid = torch.as_tensor(servo, device=dev).long()
        lim = asset.data.soft_joint_pos_limits[ids[rnd]][:, jid] if hasattr(asset.data, "soft_joint_pos_limits") else None
        lo, hi = lim[..., 0], lim[..., 1]
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * joint_range_frac
        val = mid + half * (torch.rand_like(mid) * 2 - 1)
        cols = asset.indexing.joint_q_adr[jid].long()
        env.sim.data.qpos[ids[rnd][:, None], cols[None, :]] = val
        env.sim.data.qvel[ids[rnd][:, None], asset.indexing.joint_v_adr[jid].long()[None, :]] = 0.0


class ProneProgress(ManagerTermBase):
    """(phi_t - phi_{t-1}) / dt while the trunk is low: rising towards face-down pays, holding pays 0, rolling away costs."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.prev = torch.zeros(env.num_envs, device=env.device)
        self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self.fresh[env_ids] = True

    def __call__(self, env, low_z: float = LOW_Z, asset_name: str = "robot") -> torch.Tensor:
        p = phi(env, asset_name)
        low = env.scene[asset_name].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] < low_z
        d = torch.where(self.fresh, torch.zeros_like(p), p - self.prev)
        self.prev = p.clone()
        self.fresh[:] = False
        return torch.where(low, d, torch.clamp(d, max=0.0)) / env.step_dt


def prone_still(env, ang_std: float = 1.0, asset_name: str = "robot") -> torch.Tensor:
    a = env.scene[asset_name].data
    w = a.root_link_ang_vel_b.square().sum(dim=1)
    return (phi(env, asset_name) > PRONE_COS).float() * torch.exp(-w / ang_std ** 2)


def prone_pose(env, std: float = 0.5, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=E.LEG_JOINTS)) -> torch.Tensor:
    a = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    err = (a.joint_pos[:, ids] - a.default_joint_pos[:, ids]).square().mean(dim=1)
    return (phi(env, asset_cfg.name) > PRONE_COS).float() * torch.exp(-err / std ** 2)


def joint_torque_l2(env, asset_name: str = "robot") -> torch.Tensor:
    return env.scene[asset_name].data.actuator_force.square().sum(dim=1)


def make_toprone_env_cfg(play: bool = False, with_play_joints: bool = True, plant="v16", **kw):
    """kw: make_v14_env_cfg's body options (neck_std, head_mass, head_com)."""
    pl = v14_robot.as_plant(plant)
    cfg = VS.make_v14_velstand_env_cfg(play=play, with_play_joints=with_play_joints, plant=pl, **kw)
    cfg.episode_length_s = EPISODE_S

    # ---- commands: always 0
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x = tw.ranges.lin_vel_y = tw.ranges.ang_vel_z = (0.0, 0.0)

    # ---- events: our fallen starts instead of velstand's mix; no pushes
    e = cfg.events
    for name in ("random_prone_init", "topple_push", "push_robot", "reset_tilt_on_soles"):
        e.pop(name, None)
    e["reset_fallen"] = EventTermCfg(func=reset_fallen, mode="reset", params={"roll_max": math.radians(ROLL_STAGES[0][1])})

    # ---- rewards
    neck_std = kw.get("neck_std", 0.5)
    cfg.rewards = {
        "prone_progress": RewardTermCfg(func=ProneProgress, weight=5.0, params={"low_z": LOW_Z}),
        "prone_still": RewardTermCfg(func=prone_still, weight=2.0, params={"ang_std": 1.0}),
        "prone_pose": RewardTermCfg(func=prone_pose, weight=1.0, params={"std": 0.5, "asset_cfg": SceneEntityCfg("robot", joint_names=E.LEG_JOINTS)}),
        "neck_hold": RewardTermCfg(func=E.neck_hold, weight=0.5, params={"std": neck_std}),
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
        "joint_torque_l2": RewardTermCfg(func=joint_torque_l2, weight=-2.0),
        "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=E.SERVO_JOINTS)}),
    }

    # ---- terminations: time and NaN only
    cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("time_out", "nan_state")}

    # ---- curricula: only the roll range (velstand's refer to terms that are gone)
    cfg.curriculum = {"roll_range": CurriculumTermCfg(func=microduck_mdp.event_param_curriculum, params={
        "event_name": "reset_fallen",
        "param_stages": [{"step": it * 24, "params": {"roll_max": math.radians(deg)}} for it, deg in ROLL_STAGES]})}
    return cfg
