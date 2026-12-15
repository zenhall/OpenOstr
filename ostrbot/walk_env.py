"""Walking on a reference gait: the 10-DOF biped learns a correction, not a gait.

BipedWalkEnv (ostrbot/biped_env.py) asked PPO to invent the gait from rewards and
got a 5 Hz shuffle every time. Here the gait is given (ostrbot/gait.py): the
policy's action is a residual on the reference joint targets, and the reward is
mostly "look like the reference while keeping up with the speed command". The
step clock, stride and foot lift are therefore fixed by the reference; what the
policy has to find is the balance, above all the sideways rocking the legs need
because they have no ankle roll.

Everything the policy observes goes through ostrbot/walk_obs.py, which the
real-time loop uses too, and is degraded the way the robot degrades it: servo
counts, finite-difference joint speeds, a tilted and noisy IMU, a delay between
the sample and the servo acting on it.

The servo model is no longer the kp = 1 placeholder of biped10.yaml: the stage-1
pendulum identified the same SC0043 at kp 7-12.6 N*m/rad and a 31 ms total
delay (configs/actuator_fit.yaml, docs/results/2026-09-21-rl-swingup.md).
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import yaml

from ostrbot.gait import GaitParams, ReferenceGait
from ostrbot.walk_obs import (
    HeadingEstimator,
    WalkObservation,
    clock_holds,
    default_pose,
    is_free,
    leg_scale,
    make_action,
    quantise,
    stand_mode,
    wrap_angle,
)

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "biped10_walk.yaml"

FEET = ("left_foot_collision", "right_foot_collision")
FOOT_SITES = ("left_foot", "right_foot")


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _u(rng: np.random.Generator, lohi, size=None):
    lo, hi = lohi
    return rng.uniform(lo, hi, size)


def tilt_quat(pitch: float, roll: float) -> np.ndarray:
    """Ry(pitch) Rx(roll) as a quaternion (w, x, y, z); pitch + puts the nose (+x) down."""
    cp, sp, cr, sr = np.cos(pitch / 2), np.sin(pitch / 2), np.cos(roll / 2), np.sin(roll / 2)
    return np.array([cp * cr, cp * sr, cr * sp, -sp * sr])


def load_scene(scene: Path, cfg: dict) -> mujoco.MjModel:
    """The scene, with the terrain heightfield widened to sim.terrain_half_size (m) if given.

    The generated models' heightfield is +-1 m (sim.terrain in the builder config): a robot
    commanded up to 0.3 m/s for 12 s walks off it after ~1 m and drops, which the env counts
    as a fall (found 2026-10-19; biped10_free_v4's falls at 0.1-0.2 m/s were all at x = 1.04).
    Same cell size, so the bumps are the same; the robot model is untouched.
    """
    half = cfg.get("sim", {}).get("terrain_half_size")
    bl = backlash_cfg(cfg)
    st = structure_cfg(cfg)
    if not half and not bl and not st:
        m = mujoco.MjModel.from_xml_path(str(scene))
    else:
        spec = mujoco.MjSpec.from_file(str(scene))
        if half:
            hf = spec.hfields[0]
            cell = 2.0 * hf.size[0] / (hf.nrow - 1)
            n = int(round(2.0 * float(half) / cell)) + 1
            hf.size = [float(half), float(half), hf.size[2], hf.size[3]]
            hf.nrow = hf.ncol = n
            hf.userdata = [0.0] * (n * n)
        if bl:
            add_backlash(spec, bl)
        if st:
            add_structure(spec, st, float(cfg["sim"]["physics_dt"]))
        m = spec.compile()
    measured = cfg.get("body", {}).get("measured")
    if measured:
        apply_measured_body(m, measured)
    return m


def structure_cfg(cfg: dict) -> dict | None:
    """actuator.structure, if any: {part of a servo joint's name: {k, c}}, N*m/rad and N*m*s/rad.

    What the horn, brackets and printed parts give under load, beyond every encoder: a passive
    hinge after the servo joint and its play, same axis, per leg (scripts/foot_lift/tap_ring.py).
    """
    return cfg.get("actuator", {}).get("structure") or None


def add_structure(spec: mujoco.MjSpec, st: dict, dt: float) -> None:
    """A passive sprung hinge <joint>_structure after each servo joint named in `st`. Keyframes get a 0 for each."""
    targets = {a.target for a in spec.actuators}
    old = spec.compile()
    keys = [(np.array(k.qpos), np.array(k.qvel)) for k in spec.keys]
    found = set()
    for body in spec.bodies:
        for j in list(body.joints):
            part = next((p for p in st if p in j.name), None)
            if j.name in targets and part is not None:
                found.add(part)
                c = float(st[part]["c"])
                # armature >= c * dt: joint damping is explicit here, a big c on a light hinge blows up
                body.add_joint(name=f"{j.name}_structure", type=mujoco.mjtJoint.mjJNT_HINGE, pos=j.pos, axis=j.axis,
                               stiffness=float(st[part]["k"]), damping=c, armature=max(2e-5, 1.5 * c * dt))
    if found != set(st):
        raise ValueError(f"actuator.structure: no servo joint named like {sorted(set(st) - found)}")
    for k in spec.keys:
        k.qpos, k.qvel = [], []
    new = spec.compile()
    sizes = {0: (7, 6), 1: (4, 3), 2: (1, 1), 3: (1, 1)}     # free, ball, slide, hinge
    for k, (qp, qv) in zip(spec.keys, keys):
        q, v = new.qpos0.copy(), np.zeros(new.nv)
        for j in range(old.njnt):
            nj = new.joint(old.joint(j).name).id
            nq, nv = sizes[int(old.jnt_type[j])]
            if len(qp):
                q[new.jnt_qposadr[nj]:new.jnt_qposadr[nj] + nq] = qp[old.jnt_qposadr[j]:old.jnt_qposadr[j] + nq]
            if len(qv):
                v[new.jnt_dofadr[nj]:new.jnt_dofadr[nj] + nv] = qv[old.jnt_dofadr[j]:old.jnt_dofadr[j] + nv]
        if len(qp):
            k.qpos = q
        if len(qv):
            k.qvel = v


def apply_measured_body(m: mujoco.MjModel, measured: dict) -> None:
    """body.measured: what was weighed or calibrated on the robot, over the CAD model.

    head: {joint, mass, com_from_axis}: everything that joint carries gets this mass and centre of
    mass distance from the joint's axis, its shape scaled about the axis (only those two were measured).
    total_mass, ballast: the difference to the whole robot's mass, added to that body.
    com_shift: [forward, left] m, the whole robot's centre of mass, by moving what is welded to the trunk.
    """
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    head = measured.get("head")
    if head:
        j = m.joint(head["joint"]).id
        carried = {int(m.jnt_bodyid[j])}
        for b in range(m.nbody):                # parents come before their children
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
    mujoco.mj_setConst(m, d)


def backlash_cfg(cfg: dict) -> dict | None:
    """actuator.backlash, if it gives any play: {deg, encoder, damping, armature, frictionloss, stiffness}.

    deg: the play each way, the most any episode draws (randomize.backlash_deg and
    backlash_deg_joints narrow it).
    encoder: "servo" reads the servo's output shaft, the play is beyond it (horn, screws,
    printed parts: the 2026-11-05 robot logs, joints as in sim but the trunk turning 2-4x
    more); "link" reads through the play (microduck's gear backlash).
    stiffness: N*m/rad, 0 by default (free play up to a hard stop at deg). Given, the joint is the gear train's give instead:
    a spring the sensor reads, deg is then where it stops.
    """
    bl = cfg.get("actuator", {}).get("backlash")
    if not bl:
        return None
    rnd = cfg.get("randomize", {})
    deg = max(float(bl.get("deg", 0.0)), float(rnd.get("backlash_deg", [0.0, 0.0])[1]),
              *(float(hi) for _, hi in rnd.get("backlash_deg_joints", {}).values()))
    if deg <= 0.0:
        return None
    if bl.get("encoder", "servo") not in ("servo", "link"):
        raise ValueError(f"actuator.backlash.encoder: 'servo' or 'link', not {bl['encoder']!r}")
    return {"deg": deg, "nominal": float(bl.get("deg", 0.0)), "encoder": bl.get("encoder", "servo"), "damping": float(bl.get("damping", 0.002)),
            "armature": float(bl.get("armature", 2e-5)), "frictionloss": float(bl.get("frictionloss", 0.0)),
            "solref": list(bl.get("solref", [0.004, 1.0])), "stiffness": float(bl.get("stiffness", 0.0))}


def backlash_bounds(names: list[str], rnd: dict) -> tuple[np.ndarray, np.ndarray]:
    """The range each servo joint draws its play from, deg each way: randomize.backlash_deg,
    or backlash_deg_joints for joints whose name contains the key."""
    lo, hi = np.full(len(names), float(rnd["backlash_deg"][0])), np.full(len(names), float(rnd["backlash_deg"][1]))
    for part, (a, b) in rnd.get("backlash_deg_joints", {}).items():
        for i, n in enumerate(names):
            if part in n:
                lo[i], hi[i] = float(a), float(b)
    return lo, hi


def add_backlash(spec: mujoco.MjSpec, bl: dict) -> None:
    """A passive hinge <joint>_backlash after every actuated joint, same axis, +-deg of play.

    As microduck's add_backlash.py: in series, in the same body, so the link turns by the
    servo's angle plus the play. The limit is stiff (solref 2 physics steps) so the end of
    the play is a hard stop. Keyframes get a 0 for each new joint.
    """
    targets = {a.target for a in spec.actuators}
    old = spec.compile()
    after = [int(old.jnt_qposadr[j]) for j in range(old.njnt) if old.joint(j).name in targets]
    after_v = [int(old.jnt_dofadr[j]) for j in range(old.njnt) if old.joint(j).name in targets]
    b = np.radians(bl["deg"])
    for body in spec.bodies:
        for j in list(body.joints):
            if j.name in targets:
                body.add_joint(name=f"{j.name}_backlash", type=mujoco.mjtJoint.mjJNT_HINGE, pos=j.pos, axis=j.axis,
                               range=[-b, b], limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=bl["damping"],
                               armature=bl["armature"], frictionloss=bl["frictionloss"], stiffness=bl["stiffness"],
                               solref_limit=bl["solref"], solimp_limit=[0.95, 0.999, 0.0001, 0.5, 2.0])
    for key in spec.keys:
        if len(key.qpos):
            key.qpos = np.insert(np.asarray(key.qpos), np.array(after) + 1, 0.0)
        if len(key.qvel):
            key.qvel = np.insert(np.asarray(key.qvel), np.array(after_v) + 1, 0.0)


def small_rotation(rng: np.random.Generator, max_angle: float) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(0.0, max_angle)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class BipedRefWalkEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, config: dict | None = None, randomize: bool = True,
                 render_mode: str | None = None, seed: int | None = None):
        self.cfg = cfg = config or load_config()
        scene = REPO / cfg["model_dir"] / "scene.xml"
        self.model = m = load_scene(scene, cfg)
        self.data = mujoco.MjData(m)
        self.nu = m.nu
        # Servo joints, in actuator order, and their play joints (actuator.backlash). Without
        # play these are qpos 7.., qvel 6.., the layout everything here assumed before.
        self.ja = m.actuator_trnid[:, 0].copy()
        self.qa, self.va = m.jnt_qposadr[self.ja].copy(), m.jnt_dofadr[self.ja].copy()
        self.backlash = backlash_cfg(cfg)
        if self.backlash:
            jb = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, m.joint(j).name + "_backlash") for j in self.ja])
            self.qb, self.vb = m.jnt_qposadr[jb].copy(), m.jnt_dofadr[jb].copy()
            self.jb = jb
            m.jnt_range[jb] = np.radians(self.backlash["nominal"]) * np.array([-1.0, 1.0])
            self.enc_link = self.backlash["encoder"] == "link"
        else:
            self.enc_link = False
        if not self.backlash and not structure_cfg(cfg) and not (np.array_equal(self.qa, np.arange(7, 7 + m.nu)) and m.nq == 7 + m.nu):
            raise ValueError("BipedRefWalkEnv expects the actuated joints right after the free joint")
        self.randomize = randomize
        self.render_mode = render_mode
        self._renderer = None
        self.rng = np.random.default_rng(seed)

        act = cfg["actuator"]
        self.torque_limit = float(act["torque_limit"])
        self.deadband0 = float(act.get("deadband", 0.0))
        self.deadband_on = self.deadband0 > 0.0 or "deadband" in cfg["randomize"]
        self.deadband = np.full(m.nu, self.deadband0)
        # The EM-2030's own trapezoid (mode 1, acc register x 50 deg/s^2, top speed 9000
        # counts/s): the P loop chases a setpoint that runs to the goal at most profile_acc
        # rad/s^2 and profile_vmax rad/s. 0 = no profile, the P loop takes the goal as is
        # (docs/results/2026-11-04-foot-lift-feasibility.md).
        self.profile_acc0 = float(act.get("profile_acc", 0.0))
        self.profile_vmax = float(act.get("profile_vmax", 9000.0 / 572.9577951308232))
        self.profile_on = self.profile_acc0 > 0.0
        self.profile_acc = np.full(m.nu, self.profile_acc0)
        self.nominal = {
            "kp": float(act["kp"]),
            "damping": float(act["damping"]),
            "armature": float(act["armature"]),
            "frictionloss": float(act["frictionloss"]),
            "mass": m.body_mass.copy(),
            "ipos": m.body_ipos.copy(),
            "friction": float(cfg["body"]["foot_friction"]),
        }
        # actuator.joints: {name part: {kp, damping, armature, frictionloss, torque_limit,
        # delay_extra}}: a joint type's own servo fit over the defaults above, matched by
        # substring of the actuator name ("hip_roll" -> left_hip_roll, right_hip_roll). The
        # 2026-11-05 sysid: hip roll, hip yaw and neck overshoot where the knee, ankle and
        # hip pitch do not (scripts/foot_lift/fit_joints.py). delay_extra is on top of the
        # link delay (randomize.delay), per joint.
        self.delay_extra = np.zeros(m.nu)
        over = act.get("joints") or {}
        if over:
            names = [m.actuator(i).name for i in range(m.nu)]
            per = {k: np.full(m.nu, self.nominal[k]) for k in ("kp", "damping", "armature", "frictionloss")}
            tl = np.full(m.nu, self.torque_limit)
            for key, o in over.items():
                sel = np.array([key in n for n in names])
                if not sel.any():
                    raise ValueError(f"actuator.joints: no actuator named like {key!r}")
                unknown = set(o) - {*per, "torque_limit", "delay_extra"}
                if unknown:
                    raise ValueError(f"actuator.joints.{key}: unknown {sorted(unknown)}")
                for k in per:
                    if k in o:
                        per[k][sel] = float(o[k])
                if "torque_limit" in o:
                    tl[sel] = float(o["torque_limit"])
                if "delay_extra" in o:
                    self.delay_extra[sel] = float(o["delay_extra"])
            self.nominal.update(per)
            self.torque_limit = tl
        self.delay_per_joint = bool(np.any(self.delay_extra != 0.0))
        self.dofs = self.va
        # actuator.friction_solref, friction_solimp: how hard the servo joints' friction holds. MuJoCo's defaults let a joint
        # creep under a load inside the friction band; real gears hold it (the clamped tap test is the same at P 8000 and 16000).
        if "friction_solref" in act:
            m.dof_solref[self.dofs] = act["friction_solref"]
        if "friction_solimp" in act:
            m.dof_solimp[self.dofs] = act["friction_solimp"]
        st = act.get("stribeck")
        self.stribeck = None
        if st:
            unknown = set(st) - {"static", "kinetic", "omega", "alpha", "load"}
            if unknown:
                raise ValueError(f"actuator.stribeck: unknown {sorted(unknown)}")
            self.stribeck = {"static": float(st.get("static", 1.0)), "kinetic": float(st.get("kinetic", 1.0)),
                             "omega": float(st.get("omega", 0.1)), "alpha": float(st.get("alpha", 2.0)),
                             "load": float(st.get("load", 0.0))}
        self._apply_plant(1.0, 1.0, 1.0, 1.0, 1.0)

        task = cfg["task"]
        self.gait = ReferenceGait(scene, GaitParams.from_config(cfg["gait"]))
        # task.default_pose: the pose a free policy acts around instead of the gait's crouch (a policy's meta "default_pose",
        # scripts/md_ft/train_md.py --default-pose, 2026-11-30); also the reset pose.
        if task.get("default_pose") is not None:
            pose = np.asarray(task["default_pose"], dtype=np.float64)
            if pose.shape != self.gait.crouch.shape:
                raise ValueError(f"task.default_pose: {pose.shape[0]} values for {self.gait.crouch.shape[0]} joints")
            self.gait.crouch = pose.copy()
        self.period = self.gait.p.period
        # No reference (task.reference: false): the gait only keeps the clock and the
        # crouch pose; the policy's targets are that pose plus up to action_scale rad.
        self.free = is_free(task)
        self.default = default_pose(self.gait, task)
        # task.free_rewards: the free mode's rewards on a reference-driven action. The
        # reference only starts the policy off stepping (with the soft servos an open-loop
        # 20 mm swing lifts 13-17 mm, then falls within a second); nothing pays for following it.
        self.free_rewards = self.free or bool(task.get("free_rewards", False))
        # task.stand_prob: that share of the speed commands is exactly 0, which means stand
        # (walk_obs.stand_mode): the reference holds the crouch pose.
        self.stand = stand_mode(task)
        # task.stand_clock: hold: the gait phase stops while standing (walk_obs.clock_holds)
        self.hold_clock = clock_holds(task)
        # Task values the training script moves over the run (curriculum.ramps, set_task_value).
        self.task_over: dict[str, float] = {}
        sim = cfg["sim"]
        self.n_sub = int(round(sim["control_period"] / m.opt.timestep))
        self.dt = self.n_sub * m.opt.timestep
        self.max_steps = int(task["episode_seconds"] / self.dt)
        self.lo = m.jnt_range[self.ja, 0] * 0.95
        self.hi = m.jnt_range[self.ja, 1] * 0.95
        self.act_map = make_action(self.gait, task, self.lo, self.hi)
        # The ESP32 slews every target at most rate_limit rad/s (run_biped --rate-limit,
        # 25 by default): a free policy's targets can jump 2 rad between two cycles.
        self.target_rate = float(task.get("target_rate_limit", 0.0))
        # The firmware's stall fault (biped_safety.h): a joint more than `error` rad off its
        # target that moves at most `move` rad per cycle for `time` s drops every torque.
        # A policy that holds its targets far from the joints trips it on the robot.
        self.stall_cfg = task.get("stall_fault")
        self.obs_map = WalkObservation(self.default, heading=task.get("heading_obs", False),
                                       tilt_tau=task.get("tilt_obs_tau", 0.0), clock=task.get("clock_obs", True))
        self.heading_est = HeadingEstimator()
        self.yaw_goal = 0.0
        self.cpr = float(cfg["sensors"]["counts_per_rad"])
        # actuator.servo_counts: the servo's own loop works on the counts its sensor reports (sensors.counts_per_rad), goal and position on
        # that grid, and drives nothing within actuator.dead_counts of the goal (the EM-2030's 10 bits, read from the bus 2026-11-09). Each
        # joint's grid sits at its own offset from the pose, drawn at reset; the readings the policy gets are on the same grid.
        self.servo_counts = bool(cfg["actuator"].get("servo_counts", False))
        self.dead_counts = float(cfg["actuator"].get("dead_counts", 1))
        self.grid = np.zeros(m.nu)

        self.foot_geoms = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FEET]
        # Everything on a foot that touches the floor: the box, and with rounded sole
        # edges (cad.sole_edges) the cylinders along them.
        # Bodies welded to the foot count too (cad.sole_pad: a pad body under it).
        weld = m.body_weldid[m.geom_bodyid]
        self.foot_parts = [np.flatnonzero((weld == weld[g]) & (m.geom_contype != 0)) for g in self.foot_geoms]
        # geom -> foot (0 left, 1 right, -1 neither): np.isin over the parts on every
        # substep was half of env.step (2026-10-18 profile).
        self.geom_foot = np.full(m.ngeom, -1)
        for k, parts in enumerate(self.foot_parts):
            self.geom_foot[parts] = k
        self.foot_sites = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in FOOT_SITES]
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if "contact_solref" in cfg["body"]:
            # body.contact_solref: how hard the soles meet the floor, on both sides of the contact. MuJoCo's default (0.02) lets
            # the sole of this 463 g robot sink 2 mm and rock with the trunk; the silicone pad compresses a few um.
            m.geom_solref[np.flatnonzero(self.geom_foot >= 0)] = cfg["body"]["contact_solref"]
            m.geom_solref[self.floor] = cfg["body"]["contact_solref"]
        self.nominal["floor_friction"] = float(m.geom_friction[self.floor, 0])
        self.terrain = m.geom_type[self.floor] == mujoco.mjtGeom.mjGEOM_HFIELD
        if self.terrain:
            self.hfield = int(m.geom_dataid[self.floor])
            self.floor_z0 = float(m.geom_pos[self.floor, 2])
        self.weight = float(m.body_subtreemass[1] * -m.opt.gravity[2])
        self._f6 = np.zeros(6)
        self.trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        # The one heavy part whose mass and place are known worst: since export v7 the
        # circuit board (110 g weighed), before it a 20 g placeholder box.
        r = cfg["randomize"]
        if "electronics_mass" in r:
            raise ValueError("this config randomizes the placeholder 'electronics' box, which the "
                             "model has not had since export v7; use randomize.payload")
        self.payload = r.get("payload")
        self.payload_body = -1
        if self.payload:
            self.payload_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.payload["body"])
            if self.payload_body < 0:
                raise ValueError(f"no body {self.payload['body']!r} in {scene}")
        self.gyro_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]

        # Walking height: the reference at phase 0 standing on the floor, settled.
        self.key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "STAND")
        self._pose(self.default.copy() if self.free else self.gait.joints(self.gait.p.swing, 0.0), z=None)
        for _ in range(300):
            mujoco.mj_step(m, self.data)
        self.foot_z0 = float(np.mean([self.data.site_xpos[s][2] for s in self.foot_sites]))
        self.walk_z = float(self.data.qpos[2])
        if self.payload_body >= 0:
            # trunk frame -> the payload body's frame (they are welded: constant)
            self.payload_R = (self.data.xmat[self.payload_body].reshape(3, 3).T
                              @ self.data.xmat[self.trunk].reshape(3, 3))

        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.obs_map.dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.nu,), np.float32)
        rw = cfg["reward"]
        self.w = {k: float(v) for k, v in rw.items() if not isinstance(v, list)}
        # per-joint lists: 5 leg values, then one per joint after the legs (the neck)
        ne = self.gait.n_extra
        self.imit_w = leg_scale(rw.get("imitation_joint_weights", [1.0] * (5 + ne)), ne)
        self.pose_w = leg_scale(rw.get("pose_joint_weights", [1.0] * (5 + ne)), ne)
        # microduck's pose reward: exp(-mean(((q - pose) / std)^2)), std per leg joint
        self.pose_std = leg_scale(rw["pose_std"], ne) if "pose_std" in rw else None
        # ... and microduck's tighter one while standing (its std_standing)
        self.pose_std_stand = leg_scale(rw["pose_std_stand"], ne) if "pose_std_stand" in rw else self.pose_std
        self.pose_mean_std = leg_scale(rw["pose_mean_std"], ne) if "pose_mean_std" in rw else None
        # biped10_ref_v5 parked its left hip yaw residual at -1 (a 6 deg toe-out held
        # all the time): nothing left to steer with on the floor, where it turned 80 deg.
        self.residual_w = leg_scale(rw.get("residual_joint_weights", [1.0] * (5 + ne)), ne)
        # Foot height for the reward from the sole's lowest point instead of its site: a
        # foot rolled 14 deg onto its outer edge lifts the site ~5 mm while standing.
        self.feet_lowest = bool(rw.get("feet_height_lowest", False))
        if self.feet_lowest:
            self.sole_pts = [self._sole_points(parts) for parts in self.foot_parts]
            self.foot_z0 = float(np.mean(self._sole_lowest()))
        if cfg["task"].get("start_tilt") and not self.feet_lowest:
            raise ValueError("task.start_tilt needs reward.feet_height_lowest (the sole points)")
        self.measure_force = False  # eval: fill info["foot_force"] even without the reward
        self.gyro_obs_sigma = 0.0   # sensors.gyro_obs_noise of this episode (reset draws it)
        self.last_torque = np.zeros((self.n_sub, self.nu))
        # Training wheels: a roll torque on the trunk towards the reference roll,
        # scaled by set_assist() from the training script (1 -> 0 over training).
        self.assist_cfg = cfg.get("assist")
        self.assist = 0.0
        # Penalties held back while the gait is found (curriculum.terms, scaled by
        # set_penalty_scale() from the training script): microduck_rl's lesson, "any
        # attempt-tax active while a hard skill is being explored makes 'do nothing' win".
        self.penalty_terms = tuple((cfg.get("curriculum") or {}).get("terms", ()))
        self.penalty_scale = 1.0

    def set_assist(self, scale: float) -> None:
        self.assist = float(scale) if self.assist_cfg else 0.0

    def set_penalty_scale(self, scale: float) -> None:
        self.penalty_scale = float(scale)

    def set_task_value(self, name: str, value: float) -> None:
        self.task_over[name] = float(value)

    def _task(self, name: str) -> float:
        return self.task_over.get(name, self.cfg["task"][name])

    def _sample_cmd(self) -> float:
        """A speed command: 0 (stand) with probability stand_prob, else uniform in cmd_vx."""
        rng, task = self.rng, self.cfg["task"]
        if self.stand and rng.uniform() < self._task("stand_prob"):
            return 0.0
        return float(rng.uniform(*task["cmd_vx"]))

    def standing(self) -> bool:
        return self.stand and self.cmd == 0.0

    def start_pose(self, phase: float, cmd: float) -> np.ndarray:
        """Joint targets to start from: the reference at `phase`, or the crouch pose (no
        reference, or standing)."""
        if self.free:
            return self.default.copy()
        if self.stand and cmd == 0.0:
            return self.gait.crouch.copy()
        return self.gait.joints(phase, cmd)

    # ----------------------------------------------------------------- plant
    def _apply_plant(self, kp: float | np.ndarray, damping: float | np.ndarray, armature: float,
                     friction: float, torque: float | np.ndarray) -> None:
        """Scales of the nominal servo; kp, damping and torque may be one per joint."""
        m, n = self.model, self.nominal
        kp_v = n["kp"] * np.broadcast_to(kp, (m.nu,))
        m.actuator_gainprm[:, 0] = kp_v
        m.actuator_biasprm[:, 1] = -kp_v
        t = self.torque_limit * np.broadcast_to(torque, (m.nu,))
        m.actuator_forcerange[:] = np.stack([-t, t], axis=1)
        m.dof_damping[self.dofs] = n["damping"] * np.broadcast_to(damping, (len(self.dofs),))
        m.dof_armature[self.dofs] = n["armature"] * armature
        self.friction_base = n["frictionloss"] * friction * np.ones(len(self.dofs))
        m.dof_frictionloss[self.dofs] = self.friction_base * (self.stribeck["static"] if self.stribeck else 1.0)

    def update_friction(self) -> None:
        """actuator.stribeck: the servo joints' friction falls with their speed, set before every physics step from the
        speed now (as BAM's mjlab actuator does). Static (held) friction is frictionloss x static, sliding fast it falls to
        frictionloss x kinetic: F = f (kinetic + (static - kinetic) exp(-(|w| / omega)^alpha)). The 2026-11-10 slow sweeps
        stick and slip at 3 deg/s on every joint, static about 1.6-2 x the sliding friction (docs/results/2026-11-16-stribeck.md)."""
        s = self.stribeck
        if not s:
            return
        w = np.abs(self.data.qvel[self.dofs]) / s["omega"]
        # load: friction also grows with the torque the motor is making (BAM's M4-M6 load-dependent term, N*m per N*m;
        # the XL330's fitted value is 0.27). A what-if until the EM-2030 has its own bench fit.
        self.model.dof_frictionloss[self.dofs] = self.friction_base * (s["kinetic"] + (s["static"] - s["kinetic"]) * np.exp(-w ** s["alpha"])) \
            + s["load"] * np.abs(self.data.actuator_force)

    def _profile_step(self, h: float) -> np.ndarray:
        """One substep of the servo's own setpoint toward servo_target: speed up or slow down at
        most profile_acc, never past profile_vmax, braking in time to stop on the goal."""
        e = self.servo_target - self.profile_p
        a = self.profile_acc
        ae = np.abs(e)
        vd = np.sign(e) * np.minimum(np.minimum(self.profile_vmax, np.sqrt(2.0 * a * ae)), ae / h)
        self.profile_v += np.clip(vd - self.profile_v, -a * h, a * h)
        self.profile_p += self.profile_v * h
        return self.profile_p

    def _set_terrain(self, height: float, wavelength: tuple[float, float], flat_radius: float) -> None:
        """Refill the heightfield floor: smooth bumps `height` peak to peak, level where the robot starts.

        Cardboard on the floor (2026-10-16) was enough to tip the robot over; the flat
        floor of every earlier run never had a bump.
        """
        m, rng = self.model, self.rng
        h = self.hfield
        nr, nc = int(m.hfield_nrow[h]), int(m.hfield_ncol[h])
        sx, sy, top = m.hfield_size[h][:3]
        adr = int(m.hfield_adr[h])
        if height <= 0.0:
            m.hfield_data[adr:adr + nr * nc] = 0.0
            m.geom_pos[self.floor, 2] = self.floor_z0
            return
        x = np.linspace(-sx, sx, nc)[None, :]
        y = np.linspace(-sy, sy, nr)[:, None]
        z = np.zeros((nr, nc))
        for _ in range(12):
            lam = rng.uniform(*wavelength)
            th = rng.uniform(0, 2 * np.pi)
            z += np.sin(2 * np.pi * (np.cos(th) * x + np.sin(th) * y) / lam + rng.uniform(0, 2 * np.pi))
        z = (z - z.min()) / (np.ptp(z) + 1e-12)                  # 0..1
        r = np.hypot(x - self.data.qpos[0], y - self.data.qpos[1])
        w = np.clip((r - flat_radius) / flat_radius, 0.0, 1.0)  # 0 at the start, 1 a radius further out
        z = 0.5 + w * (z - 0.5)
        z *= height / top
        m.hfield_data[adr:adr + nr * nc] = z.ravel()
        m.geom_pos[self.floor, 2] = self.floor_z0 - 0.5 * height   # the start patch at z = 0

    def _randomize_plant(self) -> None:
        m, r, rng = self.model, self.cfg["randomize"], self.rng
        # per_joint_servo: each servo its own speed (damping) and torque. The SC0043s on
        # the robot differ by 20-40 % (step tests 2026-10-18: right knee 20 % slower than
        # the left, left hip pitch 40 % slower than the right), and one weak servo is
        # what takes the foot lift from 17 mm to 1 mm in the sim.
        per = m.nu if r.get("per_joint_servo") else None
        # draws in the order they always were, so older configs see the same random stream
        kp = _u(rng, r["kp_scale"], m.nu)
        damping = _u(rng, r["damping_scale"], per)
        armature, friction = _u(rng, r["armature_scale"]), _u(rng, r["frictionloss_scale"])
        torque = _u(rng, r["torque_scale"], per)
        centers = r.get("servo_centers")
        if centers:
            # This robot's own servos, joint by joint (step tests), each within +-spread.
            spread = np.asarray(r.get("servo_spread", 0.15))
            damping = np.asarray(centers["damping"]) * rng.uniform(1 - spread, 1 + spread, m.nu)
            torque = np.asarray(centers["torque"]) * rng.uniform(1 - spread, 1 + spread, m.nu)
            torque = np.minimum(torque, r["torque_scale"][1])     # never past the stall torque
        self._apply_plant(kp, damping, armature, friction, torque)
        m.body_mass[:] = self.nominal["mass"] * _u(rng, r["mass_scale"], m.nbody)
        m.body_ipos[:] = self.nominal["ipos"]
        if self.payload_body >= 0:
            m.body_mass[self.payload_body] = _u(rng, self.payload["mass"])
            shift = _u(rng, [-1, 1], 3) * np.asarray(self.payload["shift"])
            if self.payload.get("frame") == "trunk":
                # x forward, y left, z up. The board's own frame is turned 90 deg about z,
                # so before this the [0.020, 0.012] "forward, sideways" was 12 mm forward.
                shift = self.payload_R @ shift
            m.body_ipos[self.payload_body] += shift
        friction = self.nominal["friction"] * _u(rng, r["friction_scale"])
        # MuJoCo uses the larger of the two geoms' friction, and the floor's is 0.8:
        # up to biped10_ref_v5 the feet never saw less than that, however low the
        # draw. The floor now gets the same value as the feet.
        for parts in self.foot_parts:
            m.geom_friction[parts, 0] = friction
        if r.get("floor_friction", False):
            m.geom_friction[self.floor, 0] = friction
        if self.profile_on and "profile_acc_scale" in r:   # after the older draws, as above
            self.profile_acc = self.profile_acc0 * np.broadcast_to(_u(rng, r["profile_acc_scale"], per), (m.nu,))
        if self.backlash and "backlash_deg" in r:          # play each way, per joint
            # curriculum.ramps can narrow the play while a gait adapts (backlash_scale, default all of it)
            b = np.radians(rng.uniform(*backlash_bounds([m.joint(j).name for j in self.ja], r))) * self.task_over.get("backlash_scale", 1.0)
            m.jnt_range[self.jb] = np.stack([-b, b], axis=1)

    # --------------------------------------------------------------- helpers
    def _pose(self, q: np.ndarray, z: float | None, quat: np.ndarray | None = None) -> None:
        """Trunk level (or turned by quat) at the origin, joints at q, lowest sole on the floor
        (or trunk at z)."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        if quat is not None:
            d.qpos[3:7] = quat
        d.qpos[self.qa] = q
        d.ctrl[:] = q
        mujoco.mj_kinematics(m, d)
        if z is None and quat is not None:
            # tilted: a sole edge, not its site, is what touches
            z = -float(self._sole_lowest().min()) + 1e-4
        elif z is None:
            # site z is the sole; the collision box bottom is level with it
            z = -min(d.site_xpos[s][2] for s in self.foot_sites) + 1e-4
        d.qpos[2] = z
        mujoco.mj_forward(m, d)

    def _q_link(self) -> np.ndarray:
        """Joint angles of the links: the servo's plus its play."""
        q = self.data.qpos[self.qa]
        return q + self.data.qpos[self.qb] if self.backlash else q

    def _qd_link(self) -> np.ndarray:
        qd = self.data.qvel[self.va]
        return qd + self.data.qvel[self.vb] if self.backlash else qd.copy()

    def _q_enc(self) -> np.ndarray:
        """What the servo's encoder reads (no offset): its own shaft, or through the play."""
        return self._q_link() if self.enc_link else self.data.qpos[self.qa]

    def _sole_points(self, parts) -> list[tuple[int, np.ndarray]]:
        """Per colliding geom of a foot, the local points that can be its lowest.

        A box's corners; for a mesh, the hull vertices lowest for some tilt of up to
        50 deg from the current (standing) pose: a CAD sole has thousands.
        """
        m, d = self.model, self.data
        out = []
        a = np.radians(np.arange(-50.0, 50.1, 2.5))
        ups = []
        for ax in a:
            for ay in a:
                cx, sx, cy, sy = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay)
                ups.append([-cx * sy, sx, cx * cy])  # (Rx(ax) Ry(ay))^T e_z
        ups = np.array(ups)
        for g in parts:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                local = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * m.geom_size[g]
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                local_up = ups @ d.geom_xmat[g].reshape(3, 3)  # world tilts in the geom frame
                local = v[np.unique(np.argmin(v @ local_up.T, axis=0))]
            else:
                raise ValueError(f"feet_height_lowest: no sole points for geom type {m.geom_type[g]}")
            out.append((g, local))
        return out

    def _sole_lowest(self) -> np.ndarray:
        d = self.data
        return np.array([min(float(np.min(pts @ d.geom_xmat[g][6:9]) + d.geom_xpos[g][2]) for g, pts in foot)
                         for foot in self.sole_pts])

    def _gravity_true(self) -> np.ndarray:
        R = self.data.xmat[self.trunk].reshape(3, 3)
        return R.T @ np.array([0.0, 0.0, -1.0])

    def _contact_feet(self) -> np.ndarray:
        """Per active contact, the foot (0, 1) it puts on the floor, or -1."""
        d = self.data
        g1, g2 = d.contact.geom1, d.contact.geom2
        return np.where(g2 == self.floor, self.geom_foot[g1], np.where(g1 == self.floor, self.geom_foot[g2], -1))

    def _foot_contact_ids(self, k: int) -> np.ndarray:
        """Indices of the floor contacts of foot k."""
        return np.flatnonzero(self._contact_feet() == k)

    def _contacts(self) -> np.ndarray:
        c = np.zeros(2)
        if self.data.ncon:
            feet = self._contact_feet()
            for k in range(2):
                c[k] = float(np.any(feet == k))
        return c

    def _foot_forces(self) -> np.ndarray:
        """Normal force of the floor on each foot, N."""
        m, d, f = self.model, self.data, np.zeros(2)
        if d.ncon == 0:
            return f
        feet = self._contact_feet()
        for i in np.flatnonzero(feet >= 0):
            mujoco.mj_contactForce(m, d, int(i), self._f6)
            f[feet[i]] += self._f6[0]
        return f

    def _measure(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """gravity, gyro, q as the robot would report them."""
        d, s = self.data, self.cfg["sensors"]
        g = self.imu_R @ self._gravity_true()
        # The firmware reports the mean rate over the cycle (biped/main.cpp), not a sample.
        gyro = self.imu_R @ self.gyro_mean
        q = self._q_enc() + self.q_offset
        if self.randomize:
            g = g + self.rng.normal(0.0, s["gravity_noise"], 3)
            g /= np.linalg.norm(g)
            gyro = gyro + self.gyro_bias + self.rng.normal(0.0, s["gyro_noise"], 3)
        return g, gyro, quantise(q + self.grid, self.cpr) - self.grid

    def _servo_error(self, goal: np.ndarray) -> np.ndarray:
        """What the servo's loop drives on: the goal minus what its encoder reads; with actuator.servo_counts in whole counts, none within dead_counts."""
        q = self._q_enc()
        if not self.servo_counts:
            return goal - q
        e = (np.round((goal + self.grid) * self.cpr) - np.round((q + self.grid) * self.cpr)) / self.cpr
        return np.where(np.abs(e) * self.cpr <= self.dead_counts + 1e-6, 0.0, e)

    def _obs(self, integrate: bool = True) -> np.ndarray:
        g, gyro, q = self._measure()
        heading = self.heading_est.update(g, gyro, self.dt if integrate else 0.0)
        if self.gyro_obs_sigma > 0.0:
            # sensors.gyro_obs_noise: on the policy's gyro input only. The robot's gyro on
            # the floor has 3-5x the sim's content above 5 Hz (2026-11-05, real rotation the
            # model lacks), which integrates out of the heading but not out of a gyro read.
            gyro = gyro + self.rng.normal(0.0, self.gyro_obs_sigma, 3)
        return self.obs_map(g, gyro, q, self.dt, self.last_action, self.cmd, self.phase, heading)

    # ------------------------------------------------------------------- API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        rng, cfg = self.rng, self.cfg
        task, r, s = cfg["task"], cfg["randomize"], cfg["sensors"]
        if self.randomize:
            self._randomize_plant()
        self.cmd = float(options["cmd"]) if "cmd" in options else self._sample_cmd()
        self.cmd_switch = None
        if "cmd" not in options and rng.uniform() < task["cmd_change_prob"]:
            self.cmd_switch = int(rng.uniform(0.3, 0.7) * self.max_steps)
        if "phase" in options:
            self.phase = float(options["phase"])
        elif self.randomize and rng.uniform() < task["random_phase_prob"]:
            self.phase = float(rng.uniform())
        else:
            self.phase = 0.0

        q0 = self.start_pose(self.phase, self.cmd)
        if self.randomize:
            q0 = q0 + rng.uniform(-0.05, 0.05, self.nu)
        # task.start_tilt: some episodes start with the whole robot tipped (pitch + = nose
        # down), resting on a sole edge, as when it is set down leaning (robot, 2026-11-04:
        # 10.7 deg nose down at the first frame).
        quat = None
        tilt = task.get("start_tilt")
        if self.randomize and tilt and rng.uniform() < tilt["prob"]:
            quat = tilt_quat(np.radians(rng.uniform(*tilt["pitch_deg"])), np.radians(rng.uniform(*tilt["roll_deg"])))
        self._pose(np.clip(q0, self.lo, self.hi), z=None, quat=quat)
        self.data.qvel[0] = self.cmd * (rng.uniform(0.0, 1.0) if self.randomize else 0.0)

        if self.terrain:
            t = r.get("terrain") if self.randomize else None
            if t:
                self._set_terrain(_u(rng, t["height"]), tuple(t["wavelength"]), float(t["flat_radius"]))
            else:
                self._set_terrain(0.0, (0.05, 0.05), 0.05)
            mujoco.mj_forward(self.model, self.data)
        if self.randomize:
            self.delay = _u(rng, r["delay"])
            self.deadband = _u(rng, r["deadband"], self.nu) if "deadband" in r else np.full(self.nu, self.deadband0)
            self.imu_R = small_rotation(rng, np.radians(s["imu_mount_deg"]))
            self.gyro_bias = rng.uniform(-1, 1, 3) * s["gyro_bias"]
            self.q_offset = rng.uniform(-1, 1, self.nu) * s["joint_offset"]
            self.push_at = int(rng.uniform(*task["push_interval"]) / self.dt)
            gn = s.get("gyro_obs_noise")   # rad/s per read, [lo, hi] drawn per episode (or one value)
            self.gyro_obs_sigma = (_u(rng, gn) if isinstance(gn, (list, tuple)) else float(gn)) if gn else 0.0
        else:
            self.delay = float(np.mean(r["delay"]))
            self.deadband = np.full(self.nu, self.deadband0)
            self.imu_R = np.eye(3)
            self.gyro_bias = np.zeros(3)
            self.q_offset = np.zeros(self.nu)
            self.push_at = -1
            self.gyro_obs_sigma = 0.0
        self.grid = rng.uniform(0.0, 1.0, self.nu) / self.cpr if self.servo_counts else np.zeros(self.nu)
        self.push_left = 0
        self.pending: list[tuple[float, np.ndarray]] = []
        self.servo_target = self.data.ctrl.copy()
        self.profile_p = self.servo_target.copy()   # the servo's own setpoint, rad
        self.profile_v = np.zeros(self.nu)          # and its speed, rad/s
        self.gyro_mean =self.data.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
        self.act_map.reset()
        self.last_action = np.zeros(self.nu)
        self.steps = 0
        self.x0 = float(self.data.qpos[0])
        self.v_avg = np.array([self.data.qvel[0], 0.0])
        self.q_avg = self._q_enc().copy()
        self.last_contact = np.ones(2)
        self.air = np.zeros(2)          # s each foot has been off the floor
        self.peak = np.zeros(2)         # highest sole point during that flight, m
        self.stall_t = np.zeros(self.nu)
        self.q_prev = self._q_enc().copy()
        self.target = self.servo_target.copy()
        _, _, q = self._measure()
        self.obs_map.reset(q)
        # The robot believes it is `h0` off its heading and should turn by -h0:
        # trains heading correction from the first step, not only after drift.
        h0 = float(rng.uniform(-1, 1) * task.get("heading_offset", 0.0)) if self.randomize else 0.0
        if "heading" in options:
            h0 = float(options["heading"])
        self.heading_est.reset(h0)
        self.yaw_goal = -h0
        return self._obs(integrate=False), {}

    def _push(self) -> None:
        d, task = self.data, self.cfg["task"]
        if self.push_left > 0:
            self.push_left -= 1
            if self.push_left == 0:
                d.xfrc_applied[self.trunk, :3] = 0.0
            return
        if self.push_at >= 0 and self.steps == self.push_at:
            if "push_vel" in task:
                # microduck's push_by_setting_velocity: a kick, up to push_vel m/s added to the
                # trunk's velocity along x and along y. The force pushes (push_force for
                # push_duration) gave 348 g at most 0.086 m/s, which the stance absorbs
                # without a step; 0.2 m/s already puts the capture point past the sole's toe.
                v = self._task("push_vel")
                d.qvel[0:2] += self.rng.uniform(-v, v, 2)
            else:
                f = self.rng.normal(size=2)
                f *= self.rng.uniform(0.0, task["push_force"]) / np.linalg.norm(f)
                d.xfrc_applied[self.trunk, :2] = f
                self.push_left = int(round(task["push_duration"] / self.dt))
            self.push_at = self.steps + int(self.rng.uniform(*task["push_interval"]) / self.dt)

    def step(self, action):
        m, d, w = self.model, self.data, self.w
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self.cmd_switch is not None and self.steps == self.cmd_switch:
            self.cmd = self._sample_cmd()
        if self.hold_clock and self.standing():
            next_phase = self.phase
        else:
            next_phase = (self.phase + self.dt / self.period) % 1.0
        target = self.act_map(a, next_phase, self.cmd)
        if self.target_rate > 0.0:
            step = self.target_rate * self.dt
            target = np.clip(target, self.target - step, self.target + step)
        self.target = target
        # The sample the policy acted on was taken at d.time; the servos see the
        # result `delay` later, possibly after the next sample.
        self.pending.append((d.time, target))
        if self.randomize:
            self._push()
        roll_ref = self.gait.trunk_roll(next_phase)
        gyro_sum = np.zeros(3)
        want_force = self.w.get("impact", 0.0) > 0.0 or self.measure_force
        force_peak = np.zeros(2)
        for k in range(self.n_sub):
            if self.assist > 0.0:
                R = d.xmat[self.trunk].reshape(3, 3)
                roll = np.arctan2(R[2, 1], R[2, 2])
                ac = self.assist_cfg
                tq = self.assist * (ac["kp"] * (roll_ref - roll) - ac["kd"] * d.qvel[3])
                if ac.get("axis") == "trunk":
                    # About the trunk's own x (qvel[3] is the roll rate about it, roll its
                    # angle): about world x, a trunk yawed by psi also gets sin(psi) of it
                    # in pitch.
                    d.xfrc_applied[self.trunk, 3:6] = tq * R[:, 0]
                else:
                    d.xfrc_applied[self.trunk, 3] = tq
            if self.delay_per_joint and self.pending:
                # each joint takes the newest target that has reached it
                now = d.time + 1e-9
                D = self.delay + self.delay_extra
                for ts, tg in self.pending:
                    arrived = ts + D <= now
                    if not arrived.any():
                        break
                    self.servo_target = np.where(arrived, tg, self.servo_target)
                while self.pending and self.pending[0][0] + D.max() <= now:
                    self.pending.pop(0)
                d.ctrl[:] = self.servo_target
            else:
                while self.pending and self.pending[0][0] + self.delay <= d.time + 1e-9:
                    self.servo_target = self.pending.pop(0)[1]
                    d.ctrl[:] = self.servo_target
            goal = self.servo_target
            if self.profile_on:
                goal = self._profile_step(m.opt.timestep)
                d.ctrl[:] = goal
            if self.deadband_on or self.enc_link or self.servo_counts:
                # A servo does not push until it is `deadband` off its target: its dead zone
                # plus gear play, which the real joints show as sag under load. It pushes on
                # what its encoder reads: through the play with backlash.encoder "link".
                e = self._servo_error(goal)
                d.ctrl[:] = d.qpos[self.qa] + np.sign(e) * np.maximum(np.abs(e) - self.deadband, 0.0)
            self.update_friction()
            mujoco.mj_step(m, d)
            self.last_torque[k] = d.actuator_force
            gyro_sum += d.sensordata[self.gyro_adr:self.gyro_adr + 3]
            if want_force:
                force_peak = np.maximum(force_peak, self._foot_forces())
        self.gyro_mean = gyro_sum / self.n_sub
        self.steps += 1
        self.phase = next_phase

        # ---------------------------------------------------------- reward
        d.xfrc_applied[self.trunk, 3:6] = 0.0
        R = d.xmat[self.trunk].reshape(3, 3)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        g = self._gravity_true()
        # Velocity along / across the heading the robot is meant to hold.
        cg, sg = np.cos(self.yaw_goal), np.sin(self.yaw_goal)
        v = np.array([cg * d.qvel[0] + sg * d.qvel[1], -sg * d.qvel[0] + cg * d.qvel[1]])
        tau_f = self.dt / self.period
        self.v_avg += tau_f * (v - self.v_avg)
        self.q_avg += tau_f * (self._q_enc() - self.q_avg)
        contact = self._contacts()
        if self.feet_lowest:
            foot_h = self._sole_lowest() - self.foot_z0
        else:
            foot_h = np.array([d.site_xpos[s][2] for s in self.foot_sites]) - self.foot_z0
        foot_v = np.zeros(2)
        v6 = np.zeros(6)
        for k, s_ in enumerate(self.foot_sites):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, s_, v6, 0)
            foot_v[k] = np.hypot(v6[3], v6[4])
        stance = self.gait.stance(self.phase)
        h_ref = self.gait.foot_height(self.phase)
        in_swing = h_ref > self.cfg["reward"]["swing_threshold"]
        contact_ok = np.where(stance > 0, contact, np.where(in_swing, 1.0 - contact, 1.0))
        standing = self.standing()
        if standing:
            contact_ok = contact      # both feet down, whatever the clock says
        tau = self.last_torque
        # Pinned at the torque limit: the servo is pushing as hard as it can, which on
        # the robot is stall current, heat and the gear train at its rated stress.
        sat = float(np.mean(np.abs(tau) >= 0.95 * m.actuator_forcerange[:, 1]))
        # Landings and stamps: the floor pushing on a foot harder than the robot weighs.
        # Capped: on an edge of the CAD sole one 2 ms substep can read 30-50x body weight,
        # and squared that outweighs everything else in the episode.
        excess = np.clip(force_peak / self.weight - w.get("impact_free", 1.5), 0.0, w.get("impact_cap", np.inf))
        impact = float(np.sum(excess ** 2))
        # Flights: how long each foot has been up and how high its sole got, read out
        # when it lands.
        up = contact == 0
        self.air = np.where(up, self.air + self.dt, self.air)
        self.peak = np.where(up, np.maximum(self.peak, foot_h), self.peak)
        touchdown = (contact > 0) & (self.last_contact == 0)
        flight_air = np.where(touchdown, self.air, 0.0)
        flight_peak = np.where(touchdown, self.peak, 0.0)
        self.air[~up] = 0.0
        self.peak[~up] = 0.0
        # contact_walk: the clock's weight while the command moves; both feet down at command 0 keeps `contact`
        r = {
            "contact": (w["contact"] if standing else w.get("contact_walk", w["contact"])) * float(np.mean(contact_ok)),
            "vx": w["vx"] * np.exp(-((self.v_avg[0] - self.cmd) ** 2) / w["vx_sigma"] ** 2),
            "vy": w["vy"] * np.exp(-(self.v_avg[1] ** 2) / w["vx_sigma"] ** 2),
            # standing has no heading to hold: turning back would take steps (microduck's
            # standing envs have a zero turn command, not a heading)
            "heading": 0.0 if standing else -w["heading"] * wrap_angle(yaw - self.yaw_goal) ** 2,
            "yaw_rate": -w.get("yaw_rate", 0.0) * float(d.qvel[5] ** 2),
            "action_rate": -w["action_rate"] * float(np.sum((a - self.last_action) ** 2)),
            "torque": -w["torque"] * float(np.mean((tau / w["torque_ref"]) ** 2)),
            "torque_sat": -w.get("torque_sat", 0.0) * sat,
            "impact": -w.get("impact", 0.0) * impact,
            "slip": -w["slip"] * float(np.sum(contact * foot_v)),
            "alive": w["alive"],
        }
        if self.free_rewards:
            # microduck's walking rewards: time in the air within a window (a flicker
            # costs, a long hop earns no more), and the swing foot's height, here its
            # peak per flight up to a target, counted for real flights only.
            t_min, t_max = w.get("air_time_min", 0.1), w.get("air_time_max", 0.3)
            moving = self.cmd > w.get("air_time_cmd_min", 0.01)
            real = touchdown & (flight_air >= t_min)
            # On what the encoder reads: play it can't see is not the policy's to correct.
            dq0 = self._q_enc() - (self.default if self.free else self.gait.crouch)
            if self.pose_std is not None:
                pose = np.exp(-np.mean((dq0 / (self.pose_std_stand if standing else self.pose_std)) ** 2))
            else:
                pose = np.exp(-np.sum(self.pose_w * dq0 ** 2) / w.get("pose_sigma", 0.5))
            # The stance the gait swings around, a gait period's running mean against the crouch: not
            # saturating as pose does, and the swing itself costs nothing (2026-11-07: pose 0.5 let the
            # policy widen its support with the feet 40-50 deg apart and one leg splayed by 10 deg).
            pose_mean = 0.0
            if self.pose_mean_std is not None:
                base = self.default if self.free else self.gait.crouch
                pose_mean = min(float(np.mean(((self.q_avg - base) / self.pose_mean_std) ** 2)), w.get("pose_mean_cap", 4.0))
            target_h = w.get("swing_peak_target", 0.02)
            if w.get("air_time_dense"):
                # as mjlab's feet_air_time: per foot and per step while the flight is inside the window
                air_time = float(np.sum((self.air > t_min) & (self.air < t_max)))
            else:
                air_time = float(np.sum(touchdown * (np.minimum(flight_air, t_max) - t_min)))
            r.update({
                "air_time": w.get("air_time", 0.0) * air_time if moving else 0.0,
                "pose_mean": -w.get("pose_mean", 0.0) * pose_mean,
                # as mjlab's track_angular_velocity at zero turn command, all three trunk rates
                "ang_track": w.get("ang_track", 0.0) * np.exp(-float(np.sum(d.qvel[3:6] ** 2)) / w.get("ang_track_sigma", 0.5)),
                # as mjlab's feet_clearance and feet_swing_height: light pulls towards the target height
                "foot_clearance": -w.get("foot_clearance", 0.0) * float(np.sum(np.abs(np.maximum(foot_h, 0.0) - target_h) * foot_v))
                if moving else 0.0,
                "swing_height": -w.get("swing_height", 0.0) * float(np.sum(touchdown * (flight_peak / target_h - 1.0) ** 2))
                if moving else 0.0,
                "swing_peak": 0.0 if standing else w.get("swing_peak", 0.0) * float(np.sum(real * np.minimum(
                    flight_peak / w.get("swing_peak_target", 0.02), 1.0))),
                # Every cycle in the clock's swing window: the sole's height, up to the target,
                # nothing taken off above it. Dense, unlike the per-landing terms: with
                # exploration small enough not to fall, a foot never leaves the floor by chance
                # (biped10_free_v2 stood still at 4M steps).
                "swing_lift": w.get("swing_lift", 0.0) * float(np.sum(in_swing * np.clip(
                    foot_h / w.get("swing_peak_target", 0.02), 0.0, 1.0))) if moving else 0.0,
                "upright": w["upright"] * np.exp(-(g[0] ** 2 + g[1] ** 2) / w["upright_sigma"]),
                "pose": w.get("pose", 0.0) * pose,
                # trunk roll and pitch rate (yaw has yaw_rate)
                "body_ang_vel": -w.get("body_ang_vel", 0.0) * float(d.qvel[3] ** 2 + d.qvel[4] ** 2),
            })
        else:
            dq = self._q_link() - self.gait.joints(self.phase, self.cmd)
            r.update({
                "imitation": w["imitation"] * np.exp(-np.sum(self.imit_w * dq**2) / w["imitation_sigma"]),
                "feet_height": w["feet_height"] * np.exp(-np.sum((foot_h - h_ref) ** 2) / w["feet_height_sigma"] ** 2),
                # Pitch only when the reference rocks: roll has its own target.
                "upright": w["upright"] * np.exp(
                    -(g[0] ** 2 + (0.0 if self.gait.p.trunk_roll else g[1] ** 2)) / w["upright_sigma"]),
                "roll": w.get("roll", 0.0) * np.exp(
                    -((roll - self.gait.trunk_roll(self.phase)) ** 2) / w.get("roll_sigma", 0.07) ** 2),
                "residual": -w["residual"] * float(np.sum(self.residual_w * a**2)),
            })
        for t in self.penalty_terms:
            r[t] *= self.penalty_scale
        reward = float(sum(r.values()))
        self.last_action = a
        self.last_contact = contact

        stalled = False
        if self.stall_cfg:
            sc, q = self.stall_cfg, self._q_enc()
            still = (np.abs(self.servo_target - q) > sc["error"]) & (np.abs(q - self.q_prev) <= sc["move"])
            self.stall_t = np.where(still, self.stall_t + self.dt, 0.0)
            stalled = bool(np.any(self.stall_t >= sc["time"]))
        self.q_prev = self._q_enc().copy()
        fell = d.qpos[2] < self.walk_z - self.cfg["task"]["fall_drop"] or g[2] > -np.cos(
            np.radians(self.cfg["task"]["fall_tilt_deg"]))
        terminated = bool(fell or stalled)
        truncated = self.steps >= self.max_steps
        if terminated:
            reward -= w["fall"]
        reward *= self.dt / 0.02
        info = {"vx": float(v[0]), "vx_avg": float(self.v_avg[0]), "yaw": yaw, "roll": roll,
                "tau": tau.copy(),
                "qvel": self._qd_link(), "contact": contact, "stance": stance, "foot_h": foot_h,
                "foot_force": force_peak / self.weight, "sat": sat, "stall": stalled,
                "flight_air": flight_air, "flight_peak": flight_peak,
                "fell": terminated, "rew": r, "cmd": self.cmd}
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
            self._cam = mujoco.MjvCamera()
            self._cam.distance, self._cam.elevation, self._cam.azimuth = 0.5, -15, 120
        self._cam.lookat[:] = self.data.qpos[:3] - [0, 0, 0.04]
        self._renderer.update_scene(self.data, self._cam)
        return self._renderer.render()
