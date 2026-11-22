"""robot v14 as a mjlab entity, for fine-tuning microduck's walking policy (docs/results/2026-11-07-microduck-finetune.md).

Runs in the mjlab environment (Python 3.12, see scripts/md_ft/README in the doc), not in the repo's .venv.

The model is models/robot_v14_flat/robot.xml (soles level at hip roll 0, as the robot's are) with:
- the bodies welded to a parent fused into it. Microduck's trunk is one body, and its CoM and inertia randomization acts
  on that body; v14's trunk is 8 bodies, of which the one called "trunk" weighs 14.7 g of 127 g. Also makes Warp faster.
  MuJoCo's fusestatic gives the right tree and the wrong inertials (2026-11-07: the whole robot's CoM 5-8 mm off, left and
  right thigh no longer mirrored), so the tree is its and each body's mass, CoM and inertia are computed here (_composite).
- visual geoms and meshes dropped: nothing in physics reads them.
- the servos at P 8000 D 600 acc 0, joint by joint, instead of microduck's BAM XL330, and the looseness, as the plant says:
  "fit" (md_v14_p5 and before): configs/robot_v14_p8000_walk.yaml's hanging fit, the gears' play at most +-1 deg, which the
    encoder can't see: a passive hinge after every servo joint, as ostrbot.walk_env.add_backlash, so the servo's own joint is
    what the encoder and the servo's loop read. No structure (docs/results/2026-11-08-p8000-flat-soles.md).
  "measured" (from 2026-11-10): the CPU env's own configs/robot_v14_md_p8000.yaml (docs/results/2026-11-10-md-p5-servo-contact.md):
    the swept servos, the gears' give as a spring the encoder reads through (the servo's loop too, v14_servo.py), the
    structure's springs beyond every encoder, 10-bit counts, the stiff sole, the weighed head and the measured CoM.
  Named passive_* so microduck's selectors skip them.
- the sensors its rewards read: imu_ang_vel, imu_lin_vel, root_angmom.
"""

from __future__ import annotations

import math
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO / "models" / "robot_v14_flat"
SERVO_CFG = REPO / "configs" / "robot_v14_p8000_walk.yaml"
# What SERVO_CFG was fitted at, so what a policy trained on it has to run with. export_md.py writes both into the policy file.
SERVO_GAINS = {"p": 8000, "d": 600, "acc": 0, "dec": 0}
RUN_CFG = "configs/robot_v14_md_p8000.yaml"     # the CPU env of eval_md.py and run_md.py --sim for these policies
# The measured plants by name: the CPU config training reads, and the servo settings it stands for. "measured16" is the same robot
# at P 16000 (kp x2, see the config's header): a dead zone of about 0.8 deg instead of 2.
MEASURED = {"measured": (RUN_CFG, SERVO_GAINS), "measured16": ("configs/robot_v14_md_p16000.yaml", {**SERVO_GAINS, "p": 16000})}

# The crouch (ostrbot.gait.ReferenceGait, height_offset 8 mm: hip to ankle 85 % of the leg, knee bent 61 deg; microduck's
# stand 85 %, 57 deg). Hip roll 0: the real soles are flat there (microduck needs its +-0.087 for the same reason; the old
# model's box was 2.8 deg off, and -0.05 rad levelled the model and turned the real soles onto their outer edges).
# tests/test_md_ft.py checks these against the gait and the sole.
HIP_ROLL_STANCE = 0.0
LEG_POSE = {"hip_yaw": 0.0, "hip_roll": HIP_ROLL_STANCE, "hip_pitch": 1.14973626, "knee": -1.65192417, "ankle": -0.5021879}
JOINTS = [f"left_{j}" for j in LEG_POSE] + [f"right_{j}" for j in LEG_POSE] + ["neck_pitch"]
DEFAULT_POSE = {**{f"left_{k}": v for k, v in LEG_POSE.items()}, **{f"right_{k}": -v for k, v in LEG_POSE.items()}, "neck_pitch": 0.0}
TRUNK_Z = 0.1059      # trunk height with both soles on the floor in DEFAULT_POSE (checked in tests/test_md_ft.py)

# The robot weighs 463 g, the model 413.5 g: the rest is on the trunk, at the battery, and the whole robot's CoM is about
# 5 mm further forward (docs/results/2026-11-06-robot-v14-neck-back.md section 7.3). v14_env randomizes around this.
PAYLOAD_BODY, PAYLOAD_KG = "trunk_battery", 0.0495
COM_SHIFT_X = 0.005

# The gears' play, the most any episode draws, deg each way (the user, 2026-11-08: under 2 deg in all, the structure has none);
# the event narrows it per joint and episode (v14_env.randomize_play).
PLAY_MAX_DEG = 1.0
PLAY_DAMPING, PLAY_ARMATURE = 0.002, 2e-5

# mjlab's velocity env (microduck's): 5 ms physics. MuJoCo holds every constraint's solref at >= 2 steps, so the CPU env's
# 2-step stops (4 ms at its 2 ms) come out at 10 ms here; the sole's 0.01 still gives the robot's 2 Hz (sim-foot-contact memo).
PHYSICS_DT = 0.005


@dataclass(frozen=True)
class Plant:
    """What the model stands for. See the module doc; v14_env randomizes around it."""
    name: str
    servo_cfg: Path
    play_deg: tuple[float, float]               # the stops each episode draws, deg each way (x the ramp in v14_env)
    play_stiffness: tuple[float, float]         # N*m/rad, drawn per joint and episode; 0: free play up to the stop
    read_through: bool                          # the encoder and the servo's loop read the link, through the play
    structure: dict = field(default_factory=dict)     # part of a joint name -> (k N*m/rad, c N*m*s/rad), beyond every encoder
    structure_scale: tuple[float, float] = (1.0, 1.0)
    structure_scale_part: dict = field(default_factory=dict)   # part -> (lo, hi), instead of structure_scale for that part
    delay_link: tuple[float, float] = (0.020, 0.036)            # the CPU config's randomize.delay, s; each joint adds its delay_extra
    counts_per_rad: float = 0.0                 # > 0: the encoder and the servo's loop on this grid
    dead_counts: int = 0                        # the servo pushes nothing within this many counts of the goal
    contact_solref: tuple[float, float] | None = None     # the soles' (they have priority over the floor)
    friction_solref: tuple[float, float] | None = None    # how hard the servo joints' friction holds
    friction_solimp: tuple[float, ...] | None = None
    measured: dict | None = None                # body.measured of the CPU env (head, total mass, CoM); None: PAYLOAD/COM_SHIFT
    run_cfg: str = RUN_CFG                      # the CPU env for a policy trained on this plant (export_md.py writes it into the policy file)
    gains: tuple = tuple(SERVO_GAINS.items())   # the servo settings it has to run with, as items (the dataclass is frozen and compared)


def _at_least_two_steps(ref) -> tuple[float, float] | None:
    return None if ref is None else (max(float(ref[0]), 2.0 * PHYSICS_DT), float(ref[1]))


def plant(name: str = "measured") -> Plant:
    if name == "fit":
        return Plant("fit", SERVO_CFG, (0.0, PLAY_MAX_DEG), (0.0, 0.0), False)
    if name not in MEASURED:
        raise ValueError(f"plant: 'fit', 'measured' or 'measured16', not {name!r}")
    run_cfg, gains = MEASURED[name]
    cfg = yaml.safe_load((REPO / run_cfg).read_text())
    act, body = cfg["actuator"], cfg["body"]
    bl = act["backlash"]
    # The gears' spring: 2 N*m/rad fitted from one freeze test, 1-2 fit about as well (the 11-10 doc section 5); its stop between
    # the +-1 deg the user felt and the config's 4.
    k = float(bl.get("stiffness", 0.0))
    return Plant(name, REPO / run_cfg, play_deg=(1.0, float(bl["deg"])), play_stiffness=(0.5 * k, 1.5 * k),
                 read_through=bl.get("encoder") == "link",
                 structure={p: (float(v["k"]), float(v["c"])) for p, v in (act.get("structure") or {}).items()}, structure_scale=(0.7, 1.4),
                 counts_per_rad=float(cfg["sensors"]["counts_per_rad"]) if act.get("servo_counts") else 0.0,
                 dead_counts=int(act.get("dead_counts", 0)), contact_solref=_at_least_two_steps(body.get("contact_solref")),
                 friction_solref=_at_least_two_steps(act.get("friction_solref")),
                 friction_solimp=tuple(act["friction_solimp"]) if "friction_solimp" in act else None, measured=body.get("measured"),
                 run_cfg=run_cfg, gains=tuple(gains.items()))


def as_plant(p: "str | Plant") -> Plant:
    """A plant by name, or one already built (train_md widens a named plant's ranges with dataclasses.replace)."""
    return p if isinstance(p, Plant) else plant(p)


_cache: dict[str, str] = {}


def servo_table(path: Path = SERVO_CFG) -> dict[str, dict[str, float]]:
    """Joint name -> kp, damping, armature, frictionloss, torque_limit, delay_extra, as ostrbot.walk_env builds them."""
    act = yaml.safe_load(path.read_text())["actuator"]
    base = {k: float(act[k]) for k in ("kp", "damping", "armature", "frictionloss")}
    base.update(torque_limit=float(act["torque_limit"]), delay_extra=0.0)
    out = {}
    for name in JOINTS:
        row = dict(base)
        for part, over in (act.get("joints") or {}).items():
            if part in name:
                row.update({k: float(v) for k, v in over.items()})
        out[name] = row
    return out


def _fused_xml() -> str:
    """robot.xml with static bodies fused, as an XML string with absolute mesh paths."""
    if "xml" in _cache:
        return _cache["xml"]
    text = (MODEL_DIR / "robot.xml").read_text()
    text = re.sub(r'<compiler ([^>]*)meshdir="assets"', rf'<compiler \1meshdir="{MODEL_DIR}/assets" fusestatic="true"', text, count=1)
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "robot.xml", Path(tmp) / "fused.xml"
        src.write_text(text)
        m = mujoco.MjModel.from_xml_path(str(src))
        mujoco.mj_saveLastXML(str(out), m)
        _cache["xml"] = out.read_text()
    return _cache["xml"]


def apply_measured_body(m: mujoco.MjModel, measured: dict) -> None:
    """ostrbot.walk_env.apply_measured_body, line for line (that module needs the repo's environment; tests/test_md_ft.py
    checks the two agree): the weighed head, the robot's mass at the ballast body, the whole robot's CoM moved by the trunk."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    head = measured.get("head")
    if head:
        j = m.joint(head["joint"]).id
        carried = {int(m.jnt_bodyid[j])}
        for b in range(m.nbody):
            if int(m.body_parentid[b]) in carried:
                carried.add(b)
        ids = sorted(carried)
        mass = float(m.body_mass[ids].sum())
        anchor, axis = d.xanchor[j].copy(), d.xaxis[j].copy()
        r = (m.body_mass[ids][:, None] * d.xipos[ids]).sum(axis=0) / mass - anchor
        scale_m, scale_l = float(head["mass"]) / mass, float(head["com_from_axis"]) / float(np.linalg.norm(r - axis * (r @ axis)))
        for b in ids:
            R = d.xmat[b].reshape(3, 3)
            m.body_ipos[b] = R.T @ (anchor + scale_l * (d.xipos[b] - anchor) - d.xpos[b])
            m.body_mass[b] *= scale_m
            m.body_inertia[b] *= scale_m * scale_l ** 2
    if "total_mass" in measured:
        m.body_mass[m.body(measured["ballast"]).id] += float(measured["total_mass"]) - float(m.body_mass.sum())
    if "com_shift" in measured:
        welded = np.flatnonzero(m.body_weldid == m.body_weldid[m.body("trunk").id])
        shift = np.array([*measured["com_shift"], 0.0]) * float(m.body_mass.sum()) / float(m.body_mass[welded].sum())
        for b in welded:
            m.body_ipos[b] += d.xmat[b].reshape(3, 3).T @ shift


def _composite(orig: mujoco.MjModel, measured: bool = True, body: dict | None = None) -> dict[str, tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
    """Per moving body of the full model, with everything welded to it: mass, CoM in its frame, principal inertia, quat.
    measured: with the robot's real weight and CoM: body (a CPU config's body.measured) if given, else PAYLOAD_* and COM_SHIFT_X
    as ostrbot's sim_variants.apply_variant does on the CPU env."""
    d = mujoco.MjData(orig)
    mujoco.mj_kinematics(orig, d)
    if measured and body:
        apply_measured_body(orig, body)
        mujoco.mj_kinematics(orig, d)
    elif measured:
        orig.body_mass[mujoco.mj_name2id(orig, mujoco.mjtObj.mjOBJ_BODY, PAYLOAD_BODY)] += PAYLOAD_KG
        trunk = mujoco.mj_name2id(orig, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        welded = np.flatnonzero(orig.body_weldid == orig.body_weldid[trunk])
        shift = np.array([COM_SHIFT_X, 0.0, 0.0]) * orig.body_mass.sum() / orig.body_mass[welded].sum()
        for b in welded:
            orig.body_ipos[b] += d.xmat[b].reshape(3, 3).T @ shift
        mujoco.mj_kinematics(orig, d)
    out = {}
    for root in sorted(set(orig.body_weldid[1:].tolist())):
        members = np.flatnonzero(orig.body_weldid == root)
        mass = float(orig.body_mass[members].sum())
        com = (orig.body_mass[members, None] * d.xipos[members]).sum(axis=0) / mass
        inertia = np.zeros((3, 3))
        for b in members:
            R = d.ximat[b].reshape(3, 3)
            r = d.xipos[b] - com
            inertia += R @ np.diag(orig.body_inertia[b]) @ R.T + orig.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
        Rb = d.xmat[root].reshape(3, 3)
        principal, vec = np.linalg.eigh(Rb.T @ inertia @ Rb)
        if np.linalg.det(vec) < 0:
            vec[:, 2] = -vec[:, 2]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, vec.flatten())
        out[orig.body(root).name] = (mass, Rb.T @ (com - d.xpos[root]), principal, quat)
    return out


def _apply_composite(spec: mujoco.MjSpec, measured: bool = True, pl: Plant | None = None) -> None:
    table = _composite(mujoco.MjModel.from_xml_path(str(MODEL_DIR / "robot.xml")), measured, pl.measured if pl else None)
    for body in spec.bodies:
        if body.name in table:
            body.mass, body.ipos, body.inertia, body.iquat = table[body.name]
            body.explicitinertial = True


def _strip_visuals(spec: mujoco.MjSpec) -> None:
    for geom in list(spec.geoms):
        if geom.contype == 0 and geom.conaffinity == 0:
            spec.delete(geom)
    for mesh in list(spec.meshes):
        spec.delete(mesh)
    for material in list(spec.materials):
        spec.delete(material)


def _apply_servos(spec: mujoco.MjSpec, table: dict[str, dict[str, float]], pl: Plant | None = None) -> None:
    for act in spec.actuators:
        row = table[act.target]
        act.gainprm[0] = row["kp"]
        act.biasprm[1] = -row["kp"]
        act.forcerange = [-row["torque_limit"], row["torque_limit"]]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    for joint in spec.joints:
        if joint.name in table:
            row = table[joint.name]
            joint.damping = [row["damping"], 0.0, 0.0]
            joint.armature = row["armature"]
            joint.frictionloss = row["frictionloss"]
            if pl is not None and pl.friction_solref is not None:
                joint.solref_friction = list(pl.friction_solref)
            if pl is not None and pl.friction_solimp is not None:
                joint.solimp_friction = list(pl.friction_solimp)


def _add_play(spec: mujoco.MjSpec, deg: float = PLAY_MAX_DEG, stiffness: float = 0.0) -> None:
    """A passive hinge after every servo joint, same axis and place: the link turns by the servo's angle plus the play.
    solref 0.01 = 2 x the 5 ms physics step, the stiffest stable stop, as microduck's add_backlash.py. With a stiffness it is
    the gears' give, a spring up to the stop (ostrbot.walk_env.add_backlash's stiffness); v14_env draws both per episode."""
    b = math.radians(deg)
    for body in spec.bodies:
        for joint in list(body.joints):
            if joint.name in DEFAULT_POSE:
                body.add_joint(name=f"passive_{joint.name}_backlash", type=mujoco.mjtJoint.mjJNT_HINGE, pos=joint.pos, axis=joint.axis,
                               range=[-b, b], limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=[PLAY_DAMPING, 0.0, 0.0], armature=PLAY_ARMATURE,
                               stiffness=[stiffness, 0.0, 0.0], solref_limit=[0.01, 1.0], solimp_limit=[0.95, 0.999, 0.0001, 0.5, 2.0])


def _add_structure(spec: mujoco.MjSpec, structure: dict) -> None:
    """ostrbot.walk_env.add_structure: a sprung hinge after the servo joint and its play, beyond every encoder. armature >= c x dt:
    joint damping is explicit here, a big c on a light hinge blows up."""
    for body in spec.bodies:
        for joint in list(body.joints):
            part = next((p for p in structure if p in joint.name), None)
            if joint.name in DEFAULT_POSE and part is not None:
                k, c = structure[part]
                body.add_joint(name=f"passive_{joint.name}_structure", type=mujoco.mjtJoint.mjJNT_HINGE, pos=joint.pos, axis=joint.axis,
                               stiffness=[k, 0.0, 0.0], damping=[c, 0.0, 0.0], armature=max(2e-5, 1.5 * c * PHYSICS_DT))


def _add_sensors(spec: mujoco.MjSpec) -> None:
    spec.add_sensor(name="imu_ang_vel", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    spec.add_sensor(name="imu_lin_vel", type=mujoco.mjtSensor.mjSENS_VELOCIMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    spec.add_sensor(name="root_angmom", type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM, objtype=mujoco.mjtObj.mjOBJ_BODY, objname="trunk")


def get_spec(play: bool = True, measured: bool = True, plant_name: "str | Plant" = "fit") -> mujoco.MjSpec:
    pl = as_plant(plant_name)
    spec = mujoco.MjSpec.from_string(_fused_xml())
    _apply_composite(spec, measured, pl)
    _strip_visuals(spec)
    _apply_servos(spec, servo_table(pl.servo_cfg), pl)
    if play:
        _add_play(spec, pl.play_deg[1], float(np.mean(pl.play_stiffness)))
    if pl.structure:
        _add_structure(spec, pl.structure)
    _add_sensors(spec)
    return spec


def delay_lags(delay_extra: float, physics_dt: float = 0.005, link: tuple[float, float] = (0.020, 0.036)) -> tuple[int, int]:
    """The config's randomize.delay plus the joint's delay_extra, in physics steps."""
    lo = max(0, round((link[0] + delay_extra) / physics_dt))
    hi = max(lo, round((link[1] + delay_extra) / physics_dt))
    return lo, hi


def make_robot_cfg(play: bool = True, plant_name: "str | Plant" = "fit"):
    from mjlab.actuator import XmlActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.utils.spec_config import CollisionCfg
    import v14_servo

    pl = as_plant(plant_name)
    table = servo_table(pl.servo_cfg)
    groups: dict[tuple[int, int], list[str]] = {}
    for name, row in table.items():
        groups.setdefault(delay_lags(row["delay_extra"], link=pl.delay_link), []).append(name)
    # delay_update_period: a link's delay holds for a while (about 5 s); microduck re-draws it every physics step.
    own_loop = pl.read_through and play or pl.counts_per_rad > 0
    actuators = tuple(
        (v14_servo.V14ServoCfg(target_names_expr=tuple(f"^{n}$" for n in names), delay_min_lag=lo, delay_max_lag=hi, delay_update_period=1000,
                               counts_per_rad=pl.counts_per_rad, dead_counts=pl.dead_counts, read_through=pl.read_through and play)
         if own_loop else
         XmlActuatorCfg(target_names_expr=tuple(f"^{n}$" for n in names), delay_min_lag=lo, delay_max_lag=hi, delay_update_period=1000))
        for (lo, hi), names in sorted(groups.items()))
    feet = r"^(left|right)_foot_collision$"
    collisions = CollisionCfg(geom_names_expr=(".*_collision",), condim={feet: 3}, priority={feet: 1}, friction={feet: (1.0,)},
                              **({"solref": {feet: tuple(pl.contact_solref)}} if pl.contact_solref else {}))
    # pos stays at the origin, as microduck's: the reset event's z is absolute only then (it adds to this).
    init = EntityCfg.InitialStateCfg(
        joint_pos={**{f"^{k}$": v for k, v in DEFAULT_POSE.items()}, r"^passive_.*$": 0.0},
        joint_vel={".*": 0.0})
    return EntityCfg(spec_fn=lambda: get_spec(play, plant_name=pl), init_state=init, collisions=(collisions,),
                     articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=0.9))
