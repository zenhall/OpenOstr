"""Microduck's velstand task (microduck_velstand_env_cfg, models/microduck_rl/docs/velstand_policy.md) on robot v14: one policy that
walks, stands at a zero command, falls protectively and gets back up. Added 2026-11-26 (the user: train sit/stand and velstand
together).

v14_env.make_v14_env_cfg does the body swap it does for walking (robot with the measured plant, 42 observations, v14's
randomization, head terms gone, curricula collapsed to their final stage as for any warm start), on microduck's velstand cfg
instead of its velocity one. What's velstand-specific and changed here:
- body pose control off (we have no body command in the 42 inputs) and no expert distillation (train_md runs plain PPO; microduck's
  teachers are for its body). The warm start is velstand.onnx itself (train_md --onnx), which already gets up on microduck;
- the robot collides with the floor through the sit boxes (trunk, neck/head, thighs, shanks; v14_robot.SIT_BODIES);
- contact sensors: the servo-housing and head ones go (no such geoms here), the trunk one reads our trunk;
- every height gate scaled from microduck's standing 0.115 m to ours (STAND_Z 0.105), the stall torque to our servos, and the
  topple pushes to our size; the crouch slice's anchor is our folded SIT pose (v14_sitstand_env), patched into microduck's mdp
  module (process-wide: only this task uses it);
- no too_low termination: falls are what it trains on (microduck's fallen_too_long recycles a failed recovery after 8 s).
"""
from __future__ import annotations

import functools
import math

from mjlab.managers.scene_entity_config import SceneEntityCfg

import v14_env as E
import v14_robot
import v14_sitstand_env as S
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_velstand_env_cfg as MV

MD_STAND_Z = 0.115
STAND_Z = S.STAND_Z
SCALE = STAND_Z / MD_STAND_Z
STALL_TORQUE = 0.12          # microduck 0.4 of its 1.07 N*m; ours 0.155-0.318
TOPPLE_MAX = 1.0             # m/s, microduck ramps to 1.2


def _z(x: float, stand_z: float = STAND_Z) -> float:
    return round(x * stand_z / MD_STAND_Z, 4)


def _velstand_base(play: bool = False, rough: bool = False):
    saved = MV.ENABLE_BODY_CONTROL
    MV.ENABLE_BODY_CONTROL = False
    try:
        return MV.make_microduck_velstand_env_cfg(play=play, rough=rough)
    finally:
        MV.ENABLE_BODY_CONTROL = saved


def make_v14_velstand_env_cfg(play: bool = False, with_play_joints: bool = True, plant="measured", prone_weight: float | None = None, **kw):
    """kw: make_v14_env_cfg's reward/plant options (air_min, air_weight, lin_var, pitch_weight, head_mass, ...). Heights follow the
    plant's robot and default pose (v14_robot.stand_z: v14 0.105, v16 ~2 mm taller). prone_weight: the share of resets lying
    face-down (microduck's random_prone_init mix otherwise; 2026-11-30, policy B gets up from prone only)."""
    pl = v14_robot.as_plant(plant)
    stand = v14_robot.stand_z(pl)
    lift = v14_robot.trunk_z(pl) - v14_robot.TRUNK_Z      # v16's hip yaw link is 2 mm taller: every resting height moves with it
    z = functools.partial(_z, stand_z=stand)
    cfg = E.make_v14_env_cfg(play=play, with_play_joints=with_play_joints, plant=pl, base=_velstand_base, sit_collisions=True, **kw)

    # ---- sensors: our trunk; no servo-housing or head geoms to sense
    keep = []
    for s in cfg.scene.sensors:
        if s.name in ("servo_ground_contact", "head_ground_contact"):
            continue
        if s.name == "trunk_ground_contact":
            s.primary.pattern = "^trunk$"
        keep.append(s)
    cfg.scene.sensors = tuple(keep)

    # ---- rewards
    r = cfg.rewards
    for name in ("servo_impact", "head_impact"):
        r.pop(name, None)
        cfg.curriculum.pop(f"{name}_weight", None)
    for term in r.values():
        ac = term.params.get("asset_cfg") if term.params else None
        if isinstance(ac, SceneEntityCfg) and ac.body_names and "trunk_base" in ac.body_names:
            term.params["asset_cfg"] = SceneEntityCfg(ac.name, body_names=("trunk",))
    r["height_progress"].params["ceiling"] = stand
    r["com_upward_velocity"].params["max_height"] = z(0.125)
    r["fallen_tax"].params["release_z_above"] = z(MV.RECOVERED_UP_Z)
    r["recovery_success"].params["up_z"] = z(MV.RECOVERED_UP_Z)
    r["servo_stall"].params["torque_thresh"] = STALL_TORQUE

    # ---- terminations: the failed-recovery backstop at our height
    cfg.terminations["fallen_too_long"].params["gate_z_below"] = z(MV.TERM_GATE_Z)

    # ---- events: prone spawns just above our floor contact, the sit slice in our SIT pose, pushes to our size
    e = cfg.events
    e["random_prone_init"].params.update(prone_z_min=0.045, prone_z_max=0.08, sit_params={
        "sitting_joint_overrides": S.SIT_OVERRIDES, "sitting_joint_noise_std": 0.15, "sitting_tilt_max": math.radians(20),
        "sitting_z_min": S.SIT_Z + lift + 0.001, "sitting_z_max": S.SIT_Z + lift + 0.025})
    if prone_weight is not None:
        # B (get up from prone): most resets lie face-down with the joints anywhere (a fall leaves them so); the curriculum's
        # collapsed final stage would overwrite the event's params, so both get it
        stage = {"prone_prob": prone_weight, "face_down_prob": 0.9, "side_prob": 0.0, "crouch_prob": 0.1}
        e["random_prone_init"].params.update(stage, so3_prob=0.1)
        if "prone_init_prob" in cfg.curriculum:
            cfg.curriculum["prone_init_prob"].params["param_stages"] = [{"step": 0, "params": stage}]
    for name, term in cfg.curriculum.items():
        if name == "topple_push_range":
            for st in term.params["push_stages"]:
                st["velocity_range"] = {ax: (-min(TOPPLE_MAX, -lo), min(TOPPLE_MAX, hi)) for ax, (lo, hi) in st["velocity_range"].items()}
    e["topple_push"].params["velocity_range"] = {ax: (-TOPPLE_MAX, TOPPLE_MAX) for ax in ("x", "y")}
    # its z_stand/z_deep defaults are microduck's: ours, process-wide (only this task uses it), for this plant's heights
    base_crouch = getattr(microduck_mdp.set_random_crouch_state, "func", microduck_mdp.set_random_crouch_state)
    microduck_mdp.set_random_crouch_state = functools.partial(base_crouch, z_stand=stand, z_deep=S.SIT_Z + lift)
    microduck_mdp._CROUCH_ANCHOR_BY_NAME.clear()
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        for k in ("hip_pitch", "knee", "ankle"):
            microduck_mdp._CROUCH_ANCHOR_BY_NAME[f"{side}_{k}"] = sgn * S.SIT_POSE[k]
    return cfg
