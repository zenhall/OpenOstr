"""Microduck's sit <-> stand task (microduck_sitstand_env_cfg, models/microduck_rl/docs/sitstand_policy.md) on robot v14.

Its rewards, posture command (cmd = [sit_flag, 0, 0], the target blend slewed over 2 s), curricula and reset mix are its own;
what changes is what the body forces, as v14_env does for walking:
- the robot: v14_robot with the measured plant, its looseness, and box collisions on the trunk, neck/head, thighs and shanks
  (v14_robot.SIT_BODIES, floor-only), since sitting puts them on the floor;
- the SIT keyframe: microduck sits on its trunk, but v14's trunk can't reach the floor with the feet flat (57 mm up standing, 29 mm
  at the knee's limit). Its stable low rest folds the legs (2026-11-25, runs/diag_1125_sit/sitpose2.py, sitrise.py): knee 40 deg
  past the stance, hip pitch 45 deg back, ankle as standing, hip roll/yaw 0: feet and thighs on the floor, trunk at 64 mm, tilt
  0.7 deg, 6 % of the torque limit, 8/8 noisy resets settle; knee -134.6 deg, inside the 0.9 soft limit;
- heights STAND_Z / SIT_Z and the upright gate rescaled to that 42 mm travel (microduck 55 mm);
- no head: the head_pose command, its tracking and the neck strain term go; the neck pitch is held at 0 (v14_env.neck_hold);
- observations (42) and domain randomization exactly as v14_env's walking env, so a walking policy can seed it.
"""
from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

import v14_env as E
import v14_robot
import v14_servo
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import make_microduck_sitstand_env_cfg

SERVO_JOINTS = v14_robot.JOINTS
SIT_POSE = {"hip_roll": 0.0, "hip_pitch": 0.3643, "knee": -2.3501, "ankle": -0.5022}   # left leg, rad; the right is mirrored
# microduck's way (2026-11-26, the user: it sits on its trunk with the legs stretched forward). On v14 the only rest with trunk and
# feet on the floor leans back 21-24 deg (runs/diag_1125_sit/sitfwd.py): knee 40 deg past the stance, ankle +30, hip pitch -15,
# neck +30 as a counterweight; 8/8 noisy resets, 4 % torque.
SIT_POSE_FWD = {"hip_roll": 0.0, "hip_pitch": 0.8879, "knee": -2.3501, "ankle": 0.0214}
SIT_NECK_FWD = 0.5236


def _overrides(pose: dict, neck: float | None = None) -> dict:
    out = {SERVO_JOINTS.index(f"{side}_{k}"): s * v for side, s in (("left", 1.0), ("right", -1.0)) for k, v in pose.items()}
    if neck is not None:
        out[SERVO_JOINTS.index("neck_pitch")] = neck
    return out


SIT_OVERRIDES = _overrides(SIT_POSE)
LEG_IDS = [i for i, n in enumerate(SERVO_JOINTS) if n != "neck_pitch"]
ALL_IDS = list(range(len(SERVO_JOINTS)))
STAND_Z = 0.105        # trunk height standing in DEFAULT_POSE on the measured plant (v14_robot.TRUNK_Z 0.1059 before sag)
SIT_Z = 0.064          # resting in SIT_POSE
SIT_Z_FWD = 0.062      # resting in SIT_POSE_FWD (sitfwd.py)
SIT_TILT_FWD = 0.39    # rad, how far it leans back resting in SIT_POSE_FWD (21-24 deg)


def upright_bands(sit_z: float) -> tuple[float, float]:
    """microduck: full upright incentive above 0.10, none below 0.075, of 0.060..0.115: the same fractions of our travel."""
    return (sit_z + (0.075 - 0.060) / 0.055 * (STAND_Z - sit_z), sit_z + (0.100 - 0.060) / 0.055 * (STAND_Z - sit_z))


SIT_UPRIGHT_Z, STAND_UPRIGHT_Z = upright_bands(SIT_Z)


def make_v14_sitstand_env_cfg(play: bool = False, with_play_joints: bool = True,
                              plant: "str | v14_robot.Plant" = "measured", sit_pose: str = "folded") -> ManagerBasedRlEnvCfg:
    """sit_pose: "folded" (SIT_POSE, trunk upright on folded legs) or "forward" (SIT_POSE_FWD, microduck's legs-forward sit, which
    on v14 rests leaning back ~22 deg: its neck is part of the pose, and the upright terms accept that lean)."""
    if sit_pose not in ("folded", "forward"):
        raise ValueError(f"sit_pose: 'folded' or 'forward', not {sit_pose!r}")
    fwd = sit_pose == "forward"
    overrides = _overrides(SIT_POSE_FWD, SIT_NECK_FWD) if fwd else SIT_OVERRIDES
    joint_ids = ALL_IDS if fwd else LEG_IDS
    sit_z = SIT_Z_FWD if fwd else SIT_Z
    sit_upright_z, stand_upright_z = upright_bands(sit_z)
    pl = v14_robot.as_plant(plant)
    if pl.model_dir != v14_robot.MODEL_DIR or pl.pose != v14_robot.DEFAULT_POSE:
        raise NotImplementedError("sitstand's heights and SIT pose are v14's at its default pose (STAND_Z, SIT_Z)")
    cfg = make_microduck_sitstand_env_cfg(play=play, rough=False)

    # ---- robot
    cfg.scene.entities = {"robot": v14_robot.make_robot_cfg(play=with_play_joints, plant_name=pl, sit_collisions=True)}
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "self_collision")
    cfg.viewer.body_name = "trunk"

    # ---- rewards
    r = cfg.rewards
    for name in ("self_collisions", "head_pose_tracking", "neck_strain_leaned", "head_pose_bias", "body_pose_tracking"):
        r.pop(name, None)
    for term in r.values():
        ac = term.params.get("asset_cfg") if term.params else None
        if isinstance(ac, SceneEntityCfg) and ac.body_names and "trunk_base" in ac.body_names:
            term.params["asset_cfg"] = SceneEntityCfg(ac.name, body_names=("trunk",))
    for name in ("posture_pose_legs", "posture_pose_l1", "posture_composite"):
        r[name].params.update(sit_overrides=overrides, joint_indices=joint_ids)
    r["posture_composite"].params["head_std"] = None
    for name in ("posture_height", "posture_height_sharp", "posture_height_l1", "posture_stillness", "posture_composite"):
        r[name].params.update(sit_z=sit_z, stand_z=STAND_Z)
    r["rise_bootstrap"].params["max_height"] = STAND_Z + 0.010
    r["upright_while_tall"].params.update(height_low=sit_upright_z, height_high=stand_upright_z)
    if "dof_pos_limits" in r:
        r["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=E.SERVO_JOINTS)
    if fwd:
        # the seated rest leans back SIT_TILT_FWD: composite's upright factor (exp(-(1-cos tilt)/std^2)) gives it 0.88 at std 0.8
        # instead of 0.63 at microduck's 0.4; stillness pays in full up to 30 deg instead of 25. The stand side keeps upright_linear
        # and upright_while_tall. The neck is in the pose (its counterweight), so no neck_hold.
        r["posture_composite"].params["upright_std"] = 0.8
        r["posture_stillness"].params.update(tilt_full_deg=30.0, tilt_zero_deg=60.0)
    else:
        r["neck_hold"] = RewardTermCfg(func=E.neck_hold, weight=2.0, params={"std": 0.5})

    # ---- commands: the posture flag only
    cfg.commands.pop("head_pose", None)
    cfg.commands.pop("body_pose", None)
    twist = cfg.commands["twist"]
    twist.sit_z, twist.stand_z = sit_z, STAND_Z

    # ---- observations: v14_env's 42
    for group in ("actor", "critic"):
        for name in ("head_command", "body_command"):
            cfg.observations[group].terms.pop(name, None)
    actor = cfg.observations["actor"].terms
    actor["base_ang_vel"].func = E.base_ang_vel_noisy
    actor["base_ang_vel"].params = {"max_angle_deg": 6.0, "sigma_max": E.GYRO_SIGMA_MAX}
    through = pl.read_through and with_play_joints
    enc = {"cpr": pl.counts_per_rad, "read_through": through}
    actor["joint_vel"] = ObservationTermCfg(func=E.joint_vel_encoder, params={**enc, "asset_cfg": SceneEntityCfg("robot", joint_names=E.SERVO_JOINTS)},
                                            noise=Unoise(n_min=-0.25, n_max=0.25))
    if pl.counts_per_rad > 0 or through:
        actor["joint_pos"] = ObservationTermCfg(func=E.joint_pos_encoder, params={**enc, "asset_cfg": SceneEntityCfg("robot", joint_names=E.SERVO_JOINTS)})

    # ---- events: microduck's reset mix at our heights and keyframe, v14_env's randomization
    e = cfg.events
    for name in ("expand_bam_friction_fields", "randomize_head_com", "randomize_joint_friction", "randomize_motor_gains", "seated_head_jerk"):
        e.pop(name, None)
    e["reset_base"].params["pose_range"]["z"] = (v14_robot.TRUNK_Z + 0.0005, v14_robot.TRUNK_Z + 0.0105)
    e["set_ground_state"].params.update(sitting_joint_overrides=overrides, sitting_z_min=sit_z + 0.001, sitting_z_max=sit_z + 0.012,
                                        standing_z_min=v14_robot.TRUNK_Z + 0.0005, standing_z_max=v14_robot.TRUNK_Z + 0.0105)
    e["foot_friction"].params["ranges"] = E.FOOT_FRICTION
    e["encoder_bias"].params["bias_range"] = E.ENCODER_BIAS
    e["encoder_bias"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=E.SERVO_JOINTS)
    e["randomize_com"].params["asset_cfg"] = SceneEntityCfg("robot", body_names=("trunk",))
    e["randomize_mass_inertia"].params["asset_cfg"] = SceneEntityCfg("robot", body_names=("trunk",))
    e["randomize_mass_inertia"].params["alpha_range"] = tuple(math.log(s) / 2.0 for s in E.TRUNK_MASS_SCALE)
    e["randomize_limb_mass"] = EventTermCfg(func=dr.pseudo_inertia, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(".*hip_yaw", ".*hip_roll", ".*thigh", ".*shank", ".*foot", "neck")),
        "alpha_range": tuple(math.log(s) / 2.0 for s in E.LIMB_MASS_SCALE)})
    servos = SceneEntityCfg("robot", joint_names=E.SERVO_JOINTS)
    e["randomize_armature"].params.update(asset_cfg=servos, ranges=E.ARMATURE_SCALE)
    e["randomize_frictionloss"] = EventTermCfg(func=dr.joint_friction, mode="reset", params={"asset_cfg": servos, "operation": "scale", "ranges": E.FRICTIONLOSS_SCALE})
    e["randomize_damping"] = EventTermCfg(func=dr.joint_damping, mode="reset", params={"asset_cfg": servos, "operation": "scale", "ranges": E.DAMPING_SCALE})
    e["randomize_kp"] = EventTermCfg(func=dr.pd_gains, mode="reset", params={"kp_range": E.KP_SCALE, "kd_range": (1.0, 1.0), "asset_cfg": SceneEntityCfg("robot")})
    e["randomize_torque"] = EventTermCfg(func=dr.effort_limits, mode="reset", params={"effort_limit_range": E.TORQUE_SCALE, "asset_cfg": SceneEntityCfg("robot")})
    if with_play_joints:
        e["randomize_play"] = EventTermCfg(func=E.randomize_play, mode="reset", params={"asset_cfg": SceneEntityCfg("robot", joint_names=E.PLAY_JOINTS),
                                                                                        "play_deg": pl.play_deg})
    if (with_play_joints and pl.play_stiffness[1] > 0) or pl.structure:
        e["randomize_springs"] = EventTermCfg(func=E.randomize_springs, mode="reset", params={
            "gear_k": pl.play_stiffness, "structure": pl.structure,
            "structure_scale": {p: pl.structure_scale_part.get(p, pl.structure_scale) for p in pl.structure} if pl.structure_scale_part else pl.structure_scale})
    if pl.counts_per_rad > 0:
        e["redraw_grid"] = EventTermCfg(func=v14_servo.redraw_grid, mode="reset", params={})

    # ---- curricula: microduck's, from stage 0 (a new task); the head's go with the head. com_range ends at microduck's
    # 0.015, which is v14_env's TRUNK_COM_RANGE too.
    for name in ("head_pose_range", "head_com_range", "seated_head_jerk_prob"):
        cfg.curriculum.pop(name, None)
    return cfg
