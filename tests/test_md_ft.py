"""The path for policies fine-tuned from microduck's: pose and joint map, the weight surgery, the run-time controller, the new
frame, and that the old path doesn't see any of it. Runs in the repo's .venv; the mjlab env itself needs its own environment
(scripts/md_ft/smoke.py)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "md_ft"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "foot_lift"))

import v14_robot  # noqa: E402
import warm_start  # noqa: E402

from ostrbot.gait import GaitParams, ReferenceGait  # noqa: E402
from ostrbot.md_policy import OBS_DIM, MdController, MdPolicy  # noqa: E402
from ostrbot.protocol import BipedServoVelFrame, BipedStateFrame, FrameDecoder, MsgType  # noqa: E402

MD_CFG = REPO / "configs" / "robot_v14_md_p8000.yaml"
ONNX = REPO / "models" / "microduck_policies" / "alpha_walking.onnx"
ORIG_MODEL = REPO / "models" / "robot_v14_flat" / "scene.xml"


def posed(pose: dict) -> tuple[mujoco.MjModel, mujoco.MjData]:
    m = mujoco.MjModel.from_xml_path(str(ORIG_MODEL))
    d = mujoco.MjData(m)
    d.qpos[:7] = [0, 0, 0.3, 1, 0, 0, 0]
    for k, v in pose.items():
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, k)]] = v
    mujoco.mj_forward(m, d)
    return m, d


def test_default_pose_is_the_crouch_with_the_sole_flat():
    cfg = yaml.safe_load(MD_CFG.read_text())
    gait = ReferenceGait(ORIG_MODEL, GaitParams.from_config(cfg["gait"]))
    want = dict(zip(warm_start.JOINTS, gait.crouch))
    for k, v in v14_robot.DEFAULT_POSE.items():
        assert v == pytest.approx(want[k], abs=1e-6), k
    m, d = posed(v14_robot.DEFAULT_POSE)
    for side in ("left", "right"):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot_collision")
        assert d.geom_xmat[g].reshape(3, 3)[2, 2] == pytest.approx(1.0, abs=2e-5)   # the box is level at hip roll 0
        bottom = d.geom_xpos[g][2] - m.geom_size[g][2] - d.qpos[2]
        assert -bottom == pytest.approx(v14_robot.TRUNK_Z, abs=5e-4)


def test_the_plant_is_the_p8000_fit_with_flat_soles():
    fit = yaml.safe_load((REPO / "configs" / "robot_v14_p8000_walk.yaml").read_text())
    assert v14_robot.MODEL_DIR.name == fit["model_dir"].split("/")[-1] == "robot_v14_flat"
    assert v14_robot.SERVO_GAINS == {"p": 8000, "d": 600, "acc": 0, "dec": 0}
    assert v14_robot.HIP_ROLL_STANCE == 0.0 and v14_robot.PLAY_MAX_DEG == 1.0
    table = v14_robot.servo_table()
    for name, row in table.items():
        part = next(p for p in fit["actuator"]["joints"] if p in name)
        over = fit["actuator"]["joints"][part]
        for k in ("kp", "damping", "torque_limit", "frictionloss", "delay_extra"):
            assert row[k] == pytest.approx(over[k]), (name, k)
        assert row["armature"] == pytest.approx(fit["actuator"]["armature"])
    # the CPU env of evaluation and --sim is the same plant
    run = yaml.safe_load(MD_CFG.read_text())
    assert run["model_dir"] == fit["model_dir"] and run["gait"]["hip_roll_stance"] == 0.0 and set(run["actuator"]["joints"]) == set(fit["actuator"]["joints"])
    swept = {"hip_pitch", "knee", "ankle", "neck"}     # kp and friction measured hanging (slow_sweep.py), the rest as fitted
    for part, row in run["actuator"]["joints"].items():
        for k, v in row.items():
            if not (part in swept and k in ("kp", "frictionloss")) and (part, k) != ("knee", "damping"):
                assert v == pytest.approx(fit["actuator"]["joints"][part][k]), (part, k)
    assert (REPO / v14_robot.RUN_CFG).resolve() == MD_CFG.resolve()


def test_the_measured_plant_is_the_cpu_envs_config():
    """Training's "measured" plant reads configs/robot_v14_md_p8000.yaml itself: servos, the gears' spring, structure, counts, contact."""
    run = yaml.safe_load(MD_CFG.read_text())
    pl = v14_robot.plant("measured")
    assert pl.servo_cfg.resolve() == MD_CFG.resolve()
    table = v14_robot.servo_table(pl.servo_cfg)
    for name, row in table.items():
        part = next(p for p in run["actuator"]["joints"] if p in name)
        for k, v in run["actuator"]["joints"][part].items():
            assert row[k] == pytest.approx(v), (name, k)
    bl = run["actuator"]["backlash"]
    assert pl.read_through == (bl["encoder"] == "link") is True
    assert pl.play_deg[1] == bl["deg"] and pl.play_stiffness[0] < bl["stiffness"] < pl.play_stiffness[1]
    assert pl.structure == {p: (v["k"], v["c"]) for p, v in run["actuator"]["structure"].items()}
    assert pl.counts_per_rad == run["sensors"]["counts_per_rad"] and pl.dead_counts == run["actuator"]["dead_counts"]
    # MuJoCo holds solref at >= 2 physics steps: at mjlab's 5 ms the CPU env's 4-5 ms stops are 10 ms
    assert pl.contact_solref == (0.01, 1.0) and pl.friction_solref == (0.01, 1.0)
    assert pl.measured == run["body"]["measured"]
    assert v14_robot.plant("fit").servo_cfg.name == "robot_v14_p8000_walk.yaml" and not v14_robot.plant("fit").structure


def test_the_measured_body_is_the_cpu_envs():
    from ostrbot.walk_env import apply_measured_body
    measured = yaml.safe_load(MD_CFG.read_text())["body"]["measured"]
    a = mujoco.MjModel.from_xml_path(str(v14_robot.MODEL_DIR / "robot.xml"))
    b = mujoco.MjModel.from_xml_path(str(v14_robot.MODEL_DIR / "robot.xml"))
    v14_robot.apply_measured_body(a, measured)
    apply_measured_body(b, measured)
    assert np.allclose(a.body_mass, b.body_mass) and np.allclose(a.body_ipos, b.body_ipos) and np.allclose(a.body_inertia, b.body_inertia)
    table = v14_robot._composite(mujoco.MjModel.from_xml_path(str(v14_robot.MODEL_DIR / "robot.xml")), True, measured)
    assert sum(row[0] for row in table.values()) == pytest.approx(measured["total_mass"], abs=1e-6)
    assert table["neck"][0] == pytest.approx(measured["head"]["mass"], abs=1e-6)


@pytest.mark.skipif(not hasattr(mujoco.MjSpec, "delete"), reason="MjSpec editing needs the mjlab environment's MuJoCo (3.3+)")
def test_the_measured_spec_has_the_springs_and_the_stiff_sole():
    m = v14_robot.get_spec(plant_name="measured").compile()
    pl = v14_robot.plant("measured")
    for side in ("left", "right"):
        for part in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"):
            j = m.joint(f"passive_{side}_{part}_backlash")
            assert m.jnt_stiffness[j.id] == pytest.approx(np.mean(pl.play_stiffness))
            assert np.degrees(m.jnt_range[j.id, 1]) == pytest.approx(pl.play_deg[1])
            st = f"passive_{side}_{part}_structure"
            if part in pl.structure:
                assert m.jnt_stiffness[m.joint(st).id] == pytest.approx(pl.structure[part][0])
            else:
                assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, st) == -1
        knee = m.joint(f"{side}_knee")
        assert m.dof_solref[knee.dofadr[0]] == pytest.approx(pl.friction_solref)
        assert m.dof_frictionloss[knee.dofadr[0]] == pytest.approx(0.0245)
    assert m.nu == 11 and m.jnt_stiffness[m.joint("passive_neck_pitch_backlash").id] > 0
    # the fit plant is untouched: free play, no structure
    f = v14_robot.get_spec(plant_name="fit").compile()
    assert f.njnt == 1 + 22 and not f.jnt_stiffness.any()


def test_train_md_widens_the_lateral_spring_and_the_delay_only():
    """--lateral-scale and --delay change the measured plant's hip roll spring range and the link delay, nothing else."""
    from types import SimpleNamespace
    import train_md
    base = v14_robot.plant("measured")
    pl = train_md.plant_of(SimpleNamespace(plant="measured", lateral_scale=[0.4, 1.4], delay=[0.02, 0.05]))
    assert pl.structure_scale_part == {"hip_roll": (0.4, 1.4)} and pl.structure_scale == base.structure_scale
    assert pl.delay_link == (0.02, 0.05) and base.delay_link == (0.020, 0.036)
    assert v14_robot.delay_lags(0.0, link=pl.delay_link) == (4, 10) and v14_robot.delay_lags(0.0, link=base.delay_link) == (4, 7)
    assert pl.structure == base.structure and pl.servo_cfg == base.servo_cfg
    assert train_md.plant_of(SimpleNamespace(plant="measured", lateral_scale=None, delay=None)) == base
    assert v14_robot.as_plant(pl) is pl and v14_robot.as_plant("measured") == base


def test_tap_ring_reads_a_decaying_sine():
    import tap_ring
    t = np.arange(0.0, 1.8, 0.02)
    y = 0.4 * np.exp(-1.6 * t) * np.sin(2 * np.pi * 2.2 * t + 0.7) + 0.02 + 0.01 * t + np.random.default_rng(0).normal(0, 0.003, t.size)
    fit = tap_ring.ring_fit(t, y)
    assert fit["f"] == pytest.approx(2.2, abs=0.05)
    assert fit["sigma"] == pytest.approx(-1.6, abs=0.3)
    assert fit["r2"] > 0.9


def test_tap_ring_counts_rings_and_not_noise_or_a_step_that_only_settles():
    import tap_ring
    rng = np.random.default_rng(1)
    t = np.arange(0.0, 7.0, 0.02)
    cmd = np.where(t < 1.0, 0.0, np.where(t < 4.0, 10.0, 0.0))
    legs = np.zeros((t.size, 10))
    since = lambda t0: np.clip(t - t0, 0.0, None)  # noqa: E731
    noise = rng.normal(0, 0.004, t.size)
    ring = sum(0.3 * np.exp(-1.6 * since(t0)) * np.sin(2 * np.pi * 2.2 * since(t0)) * (t >= t0) for t0 in (1.0, 4.0)) + noise
    r = tap_ring.analyse(t, ring, np.zeros_like(t), legs, cmd)
    assert (r["n"], r["n_ring"]) == (2, 2) and r["f"] == pytest.approx(2.2, abs=0.05)
    assert tap_ring.analyse(t, noise, np.zeros_like(t), legs, cmd)["n_ring"] == 0
    settle = sum(0.8 * np.exp(-14.0 * since(t0)) * np.sin(2 * np.pi * 2.9 * since(t0)) * (t >= t0) for t0 in (1.0, 4.0)) + noise
    assert tap_ring.analyse(t, settle, np.zeros_like(t), legs, cmd)["n_ring"] == 0


def test_tap_ring_fits_only_after_the_servos_are_off(tmp_path):
    """A fit outlasts the firmware's 100 ms action timeout: during the session it faults and the servos let go of a standing robot."""
    log = tmp_path / "tap.csv"
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "foot_lift" / "tap_ring.py"), "--sim", "--yes", "--policy", str(fake_policy_file(tmp_path)),
                        "--conditions", "free,thighs", "--steps", "5,0,-5,0", "--step-hold", "1.0", "--ramp", "0.3", "--log", str(log)],
                       capture_output=True, text=True, timeout=120, cwd=REPO)
    assert r.returncode == 0 and "FAULT" not in r.stdout and "DISARMED" in r.stdout, r.stdout + r.stderr
    saved = json.loads(log.with_suffix(".json").read_text())
    assert list(saved["results"]) == ["free", "thighs"] and saved["exit_reason"] == "completed"


def test_slow_sweep_triangle_goes_up_down_and_home():
    import slow_sweep as ss
    T, Y = ss.triangle(-10.0, 20.0, 5.0, 2)
    assert list(Y) == [0.0, 20.0, -10.0, 20.0, -10.0, 0.0]
    assert np.allclose(T, [0.0, 4.0, 10.0, 16.0, 22.0, 24.0])
    assert ss.direction(1.0, T, Y) == 1.0 and ss.direction(5.0, T, Y) == -1.0 and ss.direction(24.0, T, Y) == 1.0 * np.sign(0.0 - (-10.0))
    assert ss.travel_since_turn(5.0, T, Y, 5.0) == pytest.approx(5.0)
    assert ss.amp_for("left_hip_pitch") == 15.0 and ss.amp_for("neck_pitch") == 26.0


def test_slow_sweep_reads_the_torque_constant_and_friction_through_the_pwm_quantisation():
    import slow_sweep as ss
    kt, friction_pct = 0.004, 5.5
    t = np.arange(0.0, 48.0, 0.02)
    q = 26.0 * (2.0 / np.pi) * np.arcsin(np.sin(2 * np.pi * t / 20.0))
    dirn = np.sign(np.gradient(q))
    load = 0.0494 * np.sin(np.radians(q + 4.0)) + 0.002
    pwm = load / kt + friction_pct * dirn
    count = 330.0 / 1024
    e = np.round((pwm + ss.D_PER_DPS * dirn * 5.0) / ss.PWM_PER_DEG / count) * count   # what the servo's own 10 bits would show
    est = ss.pwm_estimate(e, dirn * 5.0, 8000, 600)
    r = ss.fit_joint(est, load, dirn)
    assert r["kt_nm_per_pct"] == pytest.approx(kt, rel=0.05) and r["friction_pct"] == pytest.approx(friction_pct, abs=0.3)
    assert np.isnan(r["speed_pct_per_dps"])     # one speed: no telling that term from friction
    two = np.tile([3.0, 9.0], len(t) // 2 + 1)[:len(t)]
    r2 = ss.fit_joint(load / kt + (friction_pct + 0.2 * two) * dirn, load, dirn, two)
    assert r2["friction_pct"] == pytest.approx(friction_pct, abs=0.01) and r2["speed_pct_per_dps"] == pytest.approx(0.2, abs=0.001)
    assert ss.loop_half_width(q, est, dirn) == pytest.approx(friction_pct, abs=0.5)
    assert ss.kp_from_kt(kt) == pytest.approx(kt * 2.48 * 180.0 / np.pi)


def test_slow_sweep_says_nothing_about_the_torque_constant_without_a_load_swing():
    import slow_sweep as ss
    dirn = np.tile([1.0, -1.0], 50)
    r = ss.fit_joint(5.0 * dirn + 1.0, np.linspace(-0.003, 0.003, 100), dirn)
    assert np.isnan(r["kt_nm_per_pct"]) and r["friction_pct"] == pytest.approx(5.0, abs=0.01)


def test_slow_sweep_in_the_simulator_gets_the_fitted_servo_back(tmp_path):
    """The whole thing once on the hanging sim: the sign of the gravity torque and of the error have to agree, and the fit has to find the servo the sim has."""
    log = tmp_path / "sweep.csv"
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "foot_lift" / "slow_sweep.py"), "--sim", "--yes", "--joints", "neck", "--rates", "6,18", "--ramp", "0.3", "--log", str(log)],
                       capture_output=True, text=True, timeout=240, cwd=REPO)
    assert r.returncode == 0 and "FAULT" not in r.stdout and "DISARMED" in r.stdout, r.stdout + r.stderr
    saved = json.loads(log.with_suffix(".json").read_text())
    n = saved["results"]["neck_pitch"]
    cfg = yaml.safe_load(MD_CFG.read_text())["actuator"]["joints"]["neck"]
    import slow_sweep as ss
    assert ss.kp_from_kt(n["kt_nm_per_pct"]) == pytest.approx(cfg["kp"], rel=0.25)
    assert n["friction_pct"] * n["kt_nm_per_pct"] == pytest.approx(cfg["frictionloss"], rel=0.35)


def test_the_diagnostic_model_reads_the_gear_play_through_the_sensor():
    """The EM-2030's sensor is past its gears (joints rocked by hand, 2026-11-09): the joint reading and the servo's loop include the play."""
    from ostrbot.walk_env import BipedRefWalkEnv
    env = BipedRefWalkEnv(yaml.safe_load(MD_CFG.read_text()), randomize=False)
    env.reset(seed=0, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    assert env.enc_link
    env.data.qpos[env.qb] = np.radians(0.5)
    assert np.allclose(env._q_enc(), env.data.qpos[env.qa] + np.radians(0.5))


def test_the_diagnostic_model_has_what_was_measured_on_the_robot():
    from ostrbot.walk_env import BipedRefWalkEnv
    cfg = yaml.safe_load(MD_CFG.read_text())
    env = BipedRefWalkEnv(cfg, randomize=False)
    env.reset(seed=0, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    m, d = env.model, env.data
    assert m.body_subtreemass[m.body("trunk").id] == pytest.approx(cfg["body"]["measured"]["total_mass"])
    # the head, wherever the pose put it
    mujoco.mj_forward(m, d)
    j = m.joint("neck_pitch").id
    carried = {int(m.jnt_bodyid[j])}
    for b in range(m.nbody):
        if int(m.body_parentid[b]) in carried:
            carried.add(b)
    ids = sorted(carried)
    head = cfg["body"]["measured"]["head"]
    assert m.body_mass[ids].sum() == pytest.approx(head["mass"])
    r = (m.body_mass[ids][:, None] * d.xipos[ids]).sum(axis=0) / m.body_mass[ids].sum() - d.xanchor[j]
    assert np.linalg.norm(r - d.xaxis[j] * (r @ d.xaxis[j])) == pytest.approx(head["com_from_axis"], abs=1e-6)
    assert np.allclose(m.dof_solref[env.dofs], cfg["actuator"]["friction_solref"])
    # the soles meet the floor as hard as the config says, both sides of the contact
    for g in ("left_foot_collision", "right_foot_collision", "floor"):
        assert np.allclose(m.geom_solref[m.geom(g).id], cfg["body"]["contact_solref"])
    # the structure's springs are there and no encoder reads them
    for part, s in cfg["actuator"]["structure"].items():
        for side in ("left", "right"):
            jid = m.joint(f"{side}_{part}_structure").id
            assert m.jnt_stiffness[jid] == pytest.approx(s["k"]) and m.dof_damping[m.jnt_dofadr[jid]] == pytest.approx(s["c"])
    before = env._q_enc().copy()
    d.qpos[m.joint("left_hip_pitch_structure").qposadr[0]] = 0.05
    assert np.allclose(env._q_enc(), before)


def test_the_gears_give_is_a_spring_the_sensor_reads():
    from ostrbot.walk_env import BipedRefWalkEnv
    cfg = yaml.safe_load(MD_CFG.read_text())
    env = BipedRefWalkEnv(cfg, randomize=False)
    m = env.model
    jb = [m.joint(m.joint(j).name + "_backlash").id for j in env.ja]
    assert np.allclose(m.jnt_stiffness[jb], cfg["actuator"]["backlash"]["stiffness"])
    assert np.allclose(m.jnt_range[jb, 1], np.radians(cfg["actuator"]["backlash"]["deg"]))
    cfg["actuator"]["backlash"].pop("stiffness")
    assert np.allclose(BipedRefWalkEnv(cfg, randomize=False).model.jnt_stiffness[jb], 0.0)    # free play unless given


def test_the_servo_and_the_policy_see_the_same_ten_bit_counts():
    from ostrbot.walk_env import BipedRefWalkEnv
    cfg = yaml.safe_load(MD_CFG.read_text())
    assert cfg["sensors"]["counts_per_rad"] == pytest.approx(1024 / np.radians(330), rel=1e-4)
    env = BipedRefWalkEnv(cfg, randomize=False)
    env.reset(seed=3, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    cpr = env.cpr
    assert np.all((env.grid >= 0) & (env.grid < 1 / cpr)) and np.ptp(env.grid) > 0
    _, _, q = env._measure()
    assert np.allclose((q + env.grid) * cpr, np.round((q + env.grid) * cpr), atol=1e-6)    # the policy's reading is on the servo's grid
    here = env._q_enc()
    on = (np.round((here + env.grid) * cpr)) / cpr - env.grid                                  # the count the joint is in
    assert np.all(env._servo_error(on + 0.9 / cpr) == 0.0)                                     # one count off: no drive
    e = env._servo_error(on + 3.0 / cpr)
    assert np.allclose(e * cpr, np.round(e * cpr)) and np.all(np.abs(e * cpr - 3.0) <= 1.0)   # beyond: whole counts
    cfg["actuator"]["servo_counts"] = False
    plain = BipedRefWalkEnv(cfg, randomize=False)
    plain.reset(seed=3, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    assert np.all(plain.grid == 0.0) and np.allclose(plain._servo_error(plain._q_enc() + 0.001), 0.001)


def test_structure_must_name_a_servo_joint():
    from ostrbot.walk_env import BipedRefWalkEnv
    cfg = yaml.safe_load(MD_CFG.read_text())
    cfg["actuator"]["structure"] = {"elbow": {"k": 1.0, "c": 0.01}}
    with pytest.raises(ValueError, match="elbow"):
        BipedRefWalkEnv(cfg, randomize=False)


def test_robot_conditions_do_not_add_what_the_config_measured():
    import eval_md
    real = {"payload": 0.05, "com": (0.005, 0.0), "mu": 2.0}
    assert eval_md.robot_conditions(real, (1.0, "configs/robot_v14_md_p8000.yaml")) == {"mu": 2.0}
    assert eval_md.robot_conditions(real, (1.0, "configs/robot_v14_md.yaml")) == real


@pytest.mark.parametrize("joint", ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"])
def test_signs_turn_the_foot_as_microduck_does(joint):
    """+0.1 rad on microduck's joint and SIGN * 0.1 on ours rotate the foot the same way about the world."""
    md_dir = REPO / "models" / "microduck_rl" / "src" / "mjlab_microduck" / "robot" / "microduck" / "scene_walk.xml"
    if not md_dir.exists():
        pytest.skip("no local microduck_rl")
    md_pose = {"left_hip_yaw": 0.0, "left_hip_roll": -0.0873, "left_hip_pitch": -0.4579, "left_knee": -0.0049, "left_ankle": 0.4530,
               "right_hip_yaw": 0.0, "right_hip_roll": 0.0873, "right_hip_pitch": 0.4579, "right_knee": 0.0049, "right_ankle": -0.4530}
    md = mujoco.MjModel.from_xml_path(str(md_dir))

    def turn(m, pose, name, delta):
        def foot(p):
            d = mujoco.MjData(m)
            d.qpos[:7] = [0, 0, 0.3, 1, 0, 0, 0]
            for k, v in p.items():
                d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, k)]] = v
            mujoco.mj_forward(m, d)
            return d.site_xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name.split("_")[0] + "_foot")].reshape(3, 3).copy()
        a, b = foot(pose), foot({**pose, name: pose[name] + delta})
        r = b @ a.T
        return np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / 2
    ours = mujoco.MjModel.from_xml_path(str(ORIG_MODEL))
    for side in ("left", "right"):
        name = f"{side}_{joint}"
        i = warm_start.JOINTS.index(name)
        w_md = turn(md, md_pose, name, 0.1)
        w_v14 = turn(ours, v14_robot.DEFAULT_POSE, name, warm_start.SIGN[i] * 0.1)
        assert w_md @ w_v14 > 0.9 * 0.1 ** 2, name
        assert warm_start.SLOT[i] == ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch", "head_pitch", "head_yaw", "head_roll",
                                      "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"].index(name)


@pytest.mark.skipif(not ONNX.exists(), reason="no local microduck policies")
def test_surgery_matches_the_onnx():
    pytest.importorskip("onnxruntime")  # in .venv-train, not the host env
    assert warm_start.check(ONNX, n=64) < 1e-4


def fake_policy_file(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    arrays = {"obs_normalizer._mean": rng.normal(size=(1, OBS_DIM)), "obs_normalizer._std": np.abs(rng.normal(size=(1, OBS_DIM))) + 0.1}
    sizes = [OBS_DIM, 16, 8, 4, 11]
    for k, (a, b) in zip((0, 2, 4, 6), zip(sizes, sizes[1:])):
        arrays[f"mlp.{k}.weight"] = rng.normal(size=(b, a))
        arrays[f"mlp.{k}.bias"] = rng.normal(size=b)
    meta = {"joints": warm_start.JOINTS, "default_pose": [v14_robot.DEFAULT_POSE[j] for j in warm_start.JOINTS], "action_scale": 1.0, "control_dt": 0.02}
    path = tmp_path / "policy_1.npz"
    np.savez(path, meta=json.dumps(meta), **arrays)
    return path


def test_the_p16000_plant_is_the_p8000_one_with_twice_the_kp():
    """configs/robot_v14_md_p16000.yaml differs from the p8000 config in kp only, and the "measured16" plant names it and P 16000."""
    lo, hi = (yaml.safe_load((REPO / "configs" / f"robot_v14_md_p{p}.yaml").read_text()) for p in (8000, 16000))
    assert hi["actuator"]["kp"] == pytest.approx(2 * lo["actuator"]["kp"])
    for part, row in lo["actuator"]["joints"].items():
        assert hi["actuator"]["joints"][part]["kp"] == pytest.approx(2 * row["kp"])
        row["kp"] = hi["actuator"]["joints"][part]["kp"]
    lo["actuator"]["kp"] = hi["actuator"]["kp"]
    assert lo == hi
    base, pl = v14_robot.plant("measured"), v14_robot.plant("measured16")
    assert dict(pl.gains) == {"p": 16000, "d": 600, "acc": 0, "dec": 0} and dict(base.gains) == v14_robot.SERVO_GAINS
    assert pl.run_cfg == "configs/robot_v14_md_p16000.yaml" and base.run_cfg == v14_robot.RUN_CFG
    assert pl.structure == base.structure and pl.counts_per_rad == base.counts_per_rad and pl.measured == base.measured
    t8, t16 = v14_robot.servo_table(base.servo_cfg), v14_robot.servo_table(pl.servo_cfg)
    for name in t8:
        assert t16[name]["kp"] == pytest.approx(2 * t8[name]["kp"]) and t16[name]["torque_limit"] == t8[name]["torque_limit"]
    if hasattr(mujoco.MjSpec, "delete"):     # the mjlab environment's MuJoCo
        m = v14_robot.get_spec(plant_name="measured16").compile()
        assert m.actuator("left_knee").gainprm[0] == pytest.approx(t16["left_knee"]["kp"])


def test_the_v16_p16000_plant_is_the_v16_one_with_twice_the_kp():
    """configs/robot_v16_md_p16000.yaml differs from the v16 p8000 config in kp only; the "v16_16" plant names it and P 16000."""
    lo, hi = (yaml.safe_load((REPO / "configs" / f"robot_v16_md_p{p}.yaml").read_text()) for p in (8000, 16000))
    assert hi["actuator"]["kp"] == pytest.approx(2 * lo["actuator"]["kp"])
    for part, row in lo["actuator"]["joints"].items():
        assert hi["actuator"]["joints"][part]["kp"] == pytest.approx(2 * row["kp"])
        row["kp"] = hi["actuator"]["joints"][part]["kp"]
    lo["actuator"]["kp"] = hi["actuator"]["kp"]
    assert lo == hi
    base, pl = v14_robot.plant("v16"), v14_robot.plant("v16_16")
    assert dict(pl.gains) == {"p": 16000, "d": 600, "acc": 0, "dec": 0} and dict(base.gains) == v14_robot.SERVO_GAINS
    assert pl.run_cfg == "configs/robot_v16_md_p16000.yaml" and base.run_cfg == "configs/robot_v16_md_p8000.yaml"
    assert pl.model_dir == base.model_dir and pl.structure == base.structure and pl.counts_per_rad == base.counts_per_rad
    assert pl.default_pose == base.default_pose
    t8, t16 = v14_robot.servo_table(base.servo_cfg), v14_robot.servo_table(pl.servo_cfg)
    for name in t8:
        assert t16[name]["kp"] == pytest.approx(2 * t8[name]["kp"])
        assert all(t16[name][k] == t8[name][k] for k in t8[name] if k != "kp")


def test_train_md_widens_a_sagittal_spring():
    """--struct-scale sets one structure spring's range, next to --lateral-scale's, and refuses a part the plant doesn't have."""
    from types import SimpleNamespace
    import train_md
    a = SimpleNamespace(plant="measured16", lateral_scale=[0.4, 1.4], delay=None, struct_scale=[["hip_pitch", "0.25", "1.4"]])
    pl = train_md.plant_of(a)
    assert pl.structure_scale_part == {"hip_roll": (0.4, 1.4), "hip_pitch": (0.25, 1.4)} and pl.name == "measured16"
    a.struct_scale = [["elbow", "0.5", "1"]]
    with pytest.raises(SystemExit):
        train_md.plant_of(a)


def test_a_policy_file_names_its_gains_and_config(tmp_path):
    """md_v14_k and the others of 2026-11-07 name neither: they keep P 16000 and the old CPU env."""
    import run_md
    path = fake_policy_file(tmp_path)
    assert run_md.load_cfg(path)["model_dir"] == "models/robot_v14_neck_back"
    assert MdController(path).servo == {}
    d = dict(np.load(path))
    meta = json.loads(str(d["meta"]))
    meta.update(servo=v14_robot.SERVO_GAINS, config=v14_robot.RUN_CFG)
    d["meta"] = json.dumps(meta)
    new = tmp_path / "policy_2.npz"
    np.savez(new, **d)
    assert run_md.load_cfg(new)["model_dir"] == "models/robot_v14_flat"
    assert MdController(new).servo["p"] == 8000


def test_gravity_scale_shrinks_the_tilt_the_policy_sees():
    import run_md
    g = np.array([np.sin(np.radians(10.0)), 0.0, -np.cos(np.radians(10.0))])
    assert run_md.scale_gravity(g, 1.0) is g
    half = run_md.scale_gravity(g, 0.5)
    assert abs(np.linalg.norm(half) - 1.0) < 1e-9
    assert abs(np.degrees(np.arctan2(half[0], -half[2])) - 5.0) < 0.1
    assert np.allclose(run_md.scale_gravity(g, 0.0), [0.0, 0.0, -1.0])


def test_gravity_lead_extrapolates_the_tilt_the_way_the_trunk_is_turning():
    import run_md
    def pitched(deg):
        r = np.radians(deg)
        return np.array([np.sin(r), 0.0, -np.cos(r)])   # tilt_deg's pitch convention: gravity +x = nose down, as in the scale test
    g = pitched(10.0)
    assert run_md.lead_gravity(g, np.array([0.0, 1.0, 0.0]), 0.0) is g
    # Pitching nose-down at +1 rad/s about +y for 30 ms is 1.72 deg further on.
    ahead = run_md.lead_gravity(g, np.array([0.0, 1.0, 0.0]), 0.03)
    assert abs(np.linalg.norm(ahead) - 1.0) < 1e-9
    assert abs(np.degrees(np.arctan2(ahead[0], -ahead[2])) - (10.0 + np.degrees(0.03))) < 0.02


def test_freeze_holds_the_named_joints_at_their_mean_after_the_settling_time():
    import run_md
    names = ["left_ankle", "right_ankle", "left_knee", "neck_pitch"]
    f = run_md.JointFreeze(names, "ankle", 1.0)
    assert f.names == ["left_ankle", "right_ankle"]
    out = f(np.array([1.0, 2.0, 3.0, 4.0]), 0.2)
    assert np.allclose(out, [1.0, 2.0, 3.0, 4.0])          # still following
    f(np.array([3.0, 6.0, 3.0, 4.0]), 0.6)
    out = f(np.array([9.0, 9.0, 5.0, 6.0]), 1.0)
    assert np.allclose(out, [2.0, 4.0, 5.0, 6.0])          # the mean, the other joints untouched
    assert np.allclose(f(np.array([-9.0, -9.0, 7.0, 8.0]), 5.0), [2.0, 4.0, 7.0, 8.0])


def test_freeze_from_the_start_takes_the_first_target_and_nothing_frozen_passes_through():
    import run_md
    f = run_md.JointFreeze(["left_knee", "neck_pitch"], "neck", 0.0)
    assert np.allclose(f(np.array([1.0, 2.0]), 0.0), [1.0, 2.0])
    assert np.allclose(f(np.array([3.0, 5.0]), 0.02), [3.0, 2.0])
    target = np.array([1.0, 2.0])
    assert run_md.JointFreeze(["left_knee", "neck_pitch"], "", 1.0)(target, 9.0) is target


def test_freeze_refuses_a_name_that_matches_no_joint():
    import run_md
    with pytest.raises(run_md.rb.CalibrationError):
        run_md.JointFreeze(["left_knee", "neck_pitch"], "knee,elbow", 1.0)


def test_policy_is_the_training_forward_pass(tmp_path):
    path = fake_policy_file(tmp_path)
    d = dict(np.load(path))
    obs = np.random.default_rng(1).normal(size=OBS_DIM)
    assert np.allclose(MdPolicy(path)(obs), warm_start.forward(d, obs))


def test_controller_observation_and_target(tmp_path):
    c = MdController(fake_policy_file(tmp_path))
    q0 = c.default + 0.01
    c.reset(q0)
    q1 = q0 + 0.002
    g, w, cmd = np.array([0.0, 0.1, -1.0]), np.array([0.3, 0.2, 0.1]), np.array([0.1, -0.05, 0.2])
    target, a, obs = c.step(g, w, q1, 0.02, cmd)
    assert obs.shape == (OBS_DIM,)
    assert np.allclose(obs[:3], w) and np.allclose(obs[3:6], g)
    assert np.allclose(obs[6:17], q1 - c.default)
    assert np.allclose(obs[17:28], 0.1)                  # encoder difference over the frame's time step
    assert np.allclose(obs[28:39], 0.0)                  # first step: no last action
    assert np.allclose(obs[39:42], cmd)
    assert np.allclose(target, c.default + a)            # unfiltered, scale 1
    _, a2, obs2 = c.step(g, w, q1, 0.02, cmd)
    assert np.allclose(obs2[28:39], a)
    assert np.allclose(obs2[17:28], 0.0)
    assert a2.shape == (11,)


def test_servo_velocity_frame_round_trip_and_old_decoder_contract():
    f = BipedServoVelFrame(seq=7, vel=tuple(range(15)))
    out = FrameDecoder().feed(f.encode())
    assert len(out) == 1 and out[0] == f and len(f.encode()) == 41
    assert MsgType.BIPED_SERVO_VEL == 0x0B


def test_a_firmware_with_the_velocity_frame_is_fine_for_the_old_decoder():
    """biped_md sends one more frame type. An old host's decoder doesn't know it: it must drop that frame and keep the states."""
    import ostrbot.protocol as P
    state = BipedStateFrame(seq=1, t_us=2, session_id=3, pos=(1500,) * 15, pos_valid=0x7FFF, pos_age_us=1, gravity=(0, 0, -1000), gyro=(0, 0, 0),
                            imu_age_us=1, target=(1500,) * 15, action_seq=0, flags=P.BipedFlag(0), mode=P.Mode.DISARMED, fault=P.Fault.NONE, fault_joint=255,
                            temp_c=(30,) * 15, volt_dv=70)
    stream = state.encode() + BipedServoVelFrame(1, (5,) * 15).encode() + state.encode()
    saved = P._PAYLOAD_PARSERS.pop(P.MsgType.BIPED_SERVO_VEL)
    try:
        # the old table, and the old enum's view of the byte: unknown type
        out = FrameDecoder().feed(stream)
    finally:
        P._PAYLOAD_PARSERS[P.MsgType.BIPED_SERVO_VEL] = saved
    assert [type(x) for x in out if isinstance(x, BipedStateFrame)] == [BipedStateFrame, BipedStateFrame]


def test_run_md_in_the_simulator(tmp_path):
    """The whole host side once; the random policy falls or not, what counts is that the program gets to its end."""
    log = tmp_path / "run.csv"
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "run_md.py"), "--sim", "walk", "--policy", str(fake_policy_file(tmp_path)), "--vx", "0.05",
                        "--seconds", "0.5", "--stop-seconds", "0.1", "--yes", "--log", str(log)], capture_output=True, text=True, timeout=120, cwd=REPO)
    assert "DISARMED" in r.stdout, r.stdout + r.stderr
    assert log.exists() and log.with_suffix(".json").exists()


def test_pose_surgery_gives_the_same_targets():
    """warm_start.pose_surgery: the rewritten actor around the new pose gives the targets the old one gave around the old pose."""
    import torch
    rng = np.random.default_rng(1)
    sd = {"obs_normalizer._mean": torch.tensor(rng.normal(0, 0.3, (1, 42))), "obs_normalizer._std": torch.tensor(rng.uniform(0.2, 1.0, (1, 42)))}
    for k, (o, i) in {0: (64, 42), 2: (32, 64), 4: (16, 32), 6: (11, 16)}.items():
        sd[f"mlp.{k}.weight"] = torch.tensor(rng.normal(0, 0.3, (o, i)))
        sd[f"mlp.{k}.bias"] = torch.tensor(rng.normal(0, 0.1, o))
    old = np.array([v14_robot.DEFAULT_POSE[j] for j in warm_start.JOINTS])
    new = old + rng.normal(0, 0.1, 11)
    sd2 = warm_start.pose_surgery(sd, old, new)
    arr = lambda d: {k: v.numpy() for k, v in d.items()}   # noqa: E731
    q, last = old + rng.normal(0, 0.1, 11), rng.normal(0, 0.2, 11)
    obs_old = np.concatenate([rng.normal(0, 1, 6), q - old, rng.normal(0, 1, 11), last, [0.1, 0, 0]])
    a_old = warm_start.forward(arr(sd), obs_old[None])[0]
    obs_new = obs_old.copy()
    obs_new[warm_start.OBS_JOINT_POS] = q - new
    obs_new[warm_start.OBS_LAST_ACTION] = last - (new - old)
    a_new = warm_start.forward(arr(sd2), obs_new[None])[0]
    assert np.allclose(old + a_old, new + a_new, atol=1e-9)


def test_the_v16_plant_and_its_stand():
    """v16: its own model and CPU config, v14's servos and structure; trunk_z follows the model and the pose (v14's TRUNK_Z)."""
    pl, base = v14_robot.plant("v16"), v14_robot.plant("measured")
    assert pl.model_dir.name == "robot_v16_flat" and pl.run_cfg == "configs/robot_v16_md_p8000.yaml"
    assert pl.structure == base.structure and v14_robot.servo_table(pl.servo_cfg) == v14_robot.servo_table(base.servo_cfg)
    assert v14_robot.trunk_z("measured") == pytest.approx(v14_robot.TRUNK_Z, abs=5e-4)
    assert v14_robot.trunk_z(pl) == pytest.approx(v14_robot.TRUNK_Z + 0.002, abs=5e-4)     # v16's hip yaw link is 2 mm taller
    pose = dict(v14_robot.DEFAULT_POSE, left_knee=-1.5, right_knee=1.5)
    moved = v14_robot.with_pose(pl, pose)
    assert moved.pose == pose and v14_robot.trunk_z(moved) > v14_robot.trunk_z(pl)
    table = v14_robot._composite(mujoco.MjModel.from_xml_path(str(pl.model_dir / "robot.xml")), True, pl.measured)
    assert sum(r[0] for r in table.values()) == pytest.approx(pl.measured["total_mass"], abs=1e-6)
    assert table["neck"][0] == pytest.approx(pl.measured["head"]["mass"], abs=1e-6)
    m = mujoco.MjModel.from_xml_path(str(pl.model_dir / "robot.xml"))
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk_battery") >= 0      # the export has it again (v16)
    assert [m.body(b).name for b in range(m.nbody)].count("mouth_up") == 1            # the head-yaw copy is hidden in the export


def test_the_v17_plant():
    """v17 (2026-12-10): its own model (the board one welded body, no trunk shell) and CPU config, v16's servos, structure and head;
    zeros drawn +-1 deg; the measured body's total mass is what the composite carries."""
    pl, v16 = v14_robot.plant("v17"), v14_robot.plant("v16")
    assert pl.model_dir.name == "robot_v17_flat" and pl.run_cfg == "configs/robot_v17_md_p8000.yaml" and dict(pl.gains)["p"] == 8000
    assert pl.structure == v16.structure and v14_robot.servo_table(pl.servo_cfg) == v14_robot.servo_table(v16.servo_cfg)
    assert pl.measured["head"] == v16.measured["head"]
    cfg = yaml.safe_load((REPO / pl.run_cfg).read_text())
    assert cfg["sensors"]["joint_offset"] == pytest.approx(np.radians(1.0), abs=1e-3)
    m = mujoco.MjModel.from_xml_path(str(pl.model_dir / "robot.xml"))
    names = [m.body(b).name for b in range(m.nbody)]
    assert "trunk_board" in names and "trunk_shell" not in names and "trunk_bat_shell" in names
    assert not any(n.startswith("trunk_board") and n != "trunk_board" for n in names)
    assert m.body_mass[m.body("trunk_board").id] == pytest.approx(0.014, abs=1e-6)
    assert m.body_mass[m.body("trunk_battery").id] == pytest.approx(0.060, abs=1e-6)          # with its protection board (user)
    table = v14_robot._composite(m, True, pl.measured)
    assert sum(r[0] for r in table.values()) == pytest.approx(pl.measured["total_mass"], abs=1e-6)
    assert v14_robot.trunk_z(pl) == pytest.approx(v14_robot.trunk_z(v16), abs=5e-4)          # same legs


@pytest.mark.parametrize("bad", [["--encoder-bias-deg", "-1"], ["--encoder-bias-deg", "nan"], ["--trunk-mass-scale", "1.2", "0.8"],
                                 ["--trunk-mass-scale", "0", "1.1"], ["--trunk-mass-scale", "0.8", "inf"]])
def test_train_md_refuses_a_bad_encoder_bias(bad):
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "md_ft" / "train_md.py"), "t", "--scratch", "--task", "sitstand", *bad],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 2 and "error" in r.stderr


def test_the_cpu_env_acts_around_the_policys_pose():
    """task.default_pose replaces the gait's crouch (eval_md passes the policy's meta pose; Runner refuses a mismatch)."""
    import eval_md
    from ostrbot.walk_env import BipedRefWalkEnv
    pose = [v14_robot.DEFAULT_POSE[j] for j in warm_start.JOINTS]
    pose[3] -= 0.1
    pose[8] += 0.1
    env = BipedRefWalkEnv(eval_md.base_cfg((1.0, "configs/robot_v16_md_p8000.yaml", pose)), randomize=False)
    assert np.allclose(env.default, pose) and np.allclose(env.gait.crouch, pose)
    class P:
        meta = {"default_pose": [v14_robot.DEFAULT_POSE[j] for j in warm_start.JOINTS]}
    with pytest.raises(ValueError):
        eval_md.Runner(env, P())


@pytest.mark.parametrize("bad", [["--torque-scale", "1.0", "0.6"], ["--torque-scale", "0", "1"], ["--ramp-prone", "1.5"],
                                 ["--backdrive-weight", "-1"], ["--still-weight", "nan"]])
def test_train_md_refuses_bad_round4_options(bad):
    """2026-12-01 (v16_quiet): torque range, propped-up start share and the new costs are checked before anything is built."""
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "md_ft" / "train_md.py"), "t", "--scratch", "--task", "sitstand", *bad],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 2 and "error" in r.stderr


MJLAB_PY = Path.home() / ".cache" / "ostrbot-mjlab" / "bin" / "python"
REWARD_PARAMS = """
import json, sys
import mjlab_microduck.tasks  # noqa: F401
import v14_env
kw = json.loads(sys.argv[1])
r = v14_env.make_v14_env_cfg(plant="v16_16", **kw).rewards
print(json.dumps({"air": [r["air_time"].params["threshold_min"], r["air_time"].params["threshold_max"]],
                  "clear": r["foot_clearance"].params["target_height"], "swing": r["foot_swing_height"].params["target_height"]}))
"""


def reward_params(**kw) -> dict:
    r = subprocess.run([str(MJLAB_PY), "-c", REWARD_PARAMS, json.dumps(kw)], capture_output=True, text=True, cwd=REPO,
                       env={**os.environ, "PYTHONPATH": str(REPO / "scripts" / "md_ft")})
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def train_md_refuses(*args) -> bool:
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "md_ft" / "train_md.py"), "t", "--init", "x.pt", *args],
                       capture_output=True, text=True, cwd=REPO)
    return r.returncode == 2 and "error" in r.stderr


@pytest.mark.skipif(not MJLAB_PY.exists(), reason="needs the mjlab environment (~/.cache/ostrbot-mjlab)")
def test_air_max_sets_the_air_time_window_top_and_defaults_to_microducks():
    """2026-12-08 short-step line: --air-max is air_time's threshold_max; without it the window stays microduck's 0.300 s."""
    assert reward_params(air_min=0.08)["air"] == [0.08, 0.3]
    assert reward_params(air_min=0.06, air_max=0.16)["air"] == [0.06, 0.16]
    assert train_md_refuses("--air-min", "0.08", "--air-max", "0.08") and train_md_refuses("--air-max", "nan")
    assert train_md_refuses("--task", "sitstand", "--air-max", "0.2")


@pytest.mark.skipif(not MJLAB_PY.exists(), reason="needs the mjlab environment (~/.cache/ostrbot-mjlab)")
def test_foot_height_sets_both_lift_targets_and_defaults_to_microducks():
    """2026-12-08: --foot-height is foot_clearance's and foot_swing_height's target_height; without it both stay 0.02 m."""
    d = reward_params()
    assert (d["clear"], d["swing"]) == (0.02, 0.02)
    d = reward_params(foot_height=0.012)
    assert (d["clear"], d["swing"]) == (0.012, 0.012)
    assert train_md_refuses("--foot-height", "0") and train_md_refuses("--foot-height", "-0.01")


def test_output_scale_scales_the_whole_action_and_is_refused_out_of_range():
    """2026-12-08 gain line: warm_start.scale_output gives k x the old actor's action for any observation (what the CPU screen's
    ACT_SCALE does outside the network); train_md --output-scale refuses 0, negatives, > 2, nan and a start without a checkpoint."""
    import torch
    rng = np.random.default_rng(2)
    sd = {"obs_normalizer._mean": torch.tensor(rng.normal(0, 0.3, (1, 42))), "obs_normalizer._std": torch.tensor(rng.uniform(0.2, 1.0, (1, 42)))}
    for k, (o, i) in {0: (64, 42), 2: (32, 64), 4: (16, 32), 6: (11, 16)}.items():
        sd[f"mlp.{k}.weight"] = torch.tensor(rng.normal(0, 0.3, (o, i)))
        sd[f"mlp.{k}.bias"] = torch.tensor(rng.normal(0, 0.1, o))
    sd2 = warm_start.scale_output(sd, 0.5)
    arr = lambda d: {k: v.numpy() for k, v in d.items()}   # noqa: E731
    obs = rng.normal(0, 1, (5, 42))
    assert np.allclose(warm_start.forward(arr(sd2), obs), 0.5 * warm_start.forward(arr(sd), obs), atol=1e-12)
    assert torch.equal(sd["mlp.6.bias"], sd2["mlp.6.bias"] * 2) and torch.equal(sd["obs_normalizer._mean"], sd2["obs_normalizer._mean"])
    for bad in ("0", "-0.5", "2.5", "nan"):
        assert train_md_refuses("--output-scale", bad)
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "md_ft" / "train_md.py"), "t", "--onnx", "x.onnx", "--output-scale", "0.5"],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 2 and "--output-scale" in r.stderr
