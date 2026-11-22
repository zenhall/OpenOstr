"""What the encoders can't see (2026-11-07): passive joints added to the model, then the numbers of
sim_variants.py: the head's four held servos as springs, roll play or flex at the ankle or the hip
beyond the encoder. The sim reads the servo's own shaft, so the policy doesn't know about them.

    .venv/bin/python scripts/foot_lift/sim_flex.py [runs/biped_real/<log>.csv] [--measured]

--measured: the leg as measured by hand on 2026-11-07, gear play and structure in series at the hip
roll, closed loop only.
--falls: how long ft1 lasts and which way it falls, with that hip roll and play at the other joints.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, mujoco
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "scripts/foot_lift"))
import ostrbot.walk_env as W
import lift_compare, sim_variants
from sim_variants import apply_variant, locked, transmission, high_freq, peaks
from lift_compare import swing_side
from ostrbot.biped_io import tilt_deg
from ostrbot.walk_policy import Policy

TAG, WHICH = "robot_v14_neck_back_ft1", "49971200"
LOG = next((a for a in sys.argv[1:] if not a.startswith("--")), str(REPO / "runs/biped_real/20261106-231523.csv"))
ORIG = W.add_backlash
HEAD = {"neck_up": ((0, 0, 1), (0, 0, 0)), "head_yaw": ((0, 0, 1), (0.0002, 0, 0)), "head_roll": ((0, 1, 0), (0, -0.01, -0.014)), "mouth_up": ((-1, 0, 0), (-0.0132790256, 0.0246739523, -0.0239529778))}
BASE = dict(payload=0.0495, com=(0.005, 0.0))


def add_passive(spec, p):
    """p: head=k (N*m/rad), ankle=(k, play deg[, damping]), hip=(k, play deg[, damping]), hip_flex=k or (k, damping)
    (a second hinge in series, no stops). Damping N*m*s/rad, 0.004 if not given. Keyframes rebuilt by joint name."""
    old = spec.compile()
    bodies = {b.name: b for b in spec.bodies}
    data = mujoco.MjData(old)
    keys = [(np.array(k.qpos), np.array(k.qvel)) for k in spec.keys]
    mujoco.mj_resetDataKeyframe(old, data, 0) if old.nkey else None
    mujoco.mj_forward(old, data)
    if "head" in p:
        for name, (axis, pos) in HEAD.items():
            bodies[name].add_joint(name=f"{name}_soft", type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis, pos=pos, stiffness=p["head"], damping=0.024, armature=5e-4, frictionloss=0.0 if "head_play" in p else 0.0106,
                                       **(dict(range=[-np.radians(p["head_play"]), np.radians(p["head_play"])], limited=mujoco.mjtLimited.mjLIMITED_TRUE, solref_limit=[0.004, 1.0], solimp_limit=[0.95, 0.999, 0.0001, 0.5, 2.0]) if "head_play" in p else {}))
    for side in ("left", "right"):
        if "ankle" in p:
            k, play, c = (*p["ankle"], 0.004)[:3]
            b = mujoco.mj_name2id(old, mujoco.mjtObj.mjOBJ_BODY, f"{side}_foot")
            jid = mujoco.mj_name2id(old, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_ankle")
            axis = data.xmat[b].reshape(3, 3).T @ np.array([1.0, 0.0, 0.0])
            kw = dict(range=[-np.radians(play), np.radians(play)], limited=mujoco.mjtLimited.mjLIMITED_TRUE, solref_limit=[0.004, 1.0], solimp_limit=[0.95, 0.999, 0.0001, 0.5, 2.0]) if play else {}
            bodies[f"{side}_foot"].add_joint(name=f"{side}_ankle_roll_soft", type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis, pos=old.jnt_pos[jid], stiffness=k, damping=c, armature=max(2e-5, 1.5 * c * old.opt.timestep), **kw)
        if "hip" in p:
            k, play, c = (*p["hip"], 0.004)[:3]
            jid = mujoco.mj_name2id(old, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_hip_roll")
            body = mujoco.mj_id2name(old, mujoco.mjtObj.mjOBJ_BODY, old.jnt_bodyid[jid])
            kw = dict(range=[-np.radians(play), np.radians(play)], limited=mujoco.mjtLimited.mjLIMITED_TRUE, solref_limit=[0.004, 1.0], solimp_limit=[0.95, 0.999, 0.0001, 0.5, 2.0]) if play else {}
            bodies[body].add_joint(name=f"{side}_hip_flex_soft", type=mujoco.mjtJoint.mjJNT_HINGE, axis=old.jnt_axis[jid], pos=old.jnt_pos[jid], stiffness=k, damping=c, armature=2e-5, **kw)
        if "hip_flex" in p:
            k, c = (*np.atleast_1d(p["hip_flex"]), 0.004)[:2]
            jid = mujoco.mj_name2id(old, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_hip_roll")
            body = mujoco.mj_id2name(old, mujoco.mjtObj.mjOBJ_BODY, old.jnt_bodyid[jid])
            # armature >= c * dt: the model's damping is explicit (eulerdamp off), a big c on a light hinge blows up
            bodies[body].add_joint(name=f"{side}_hip_struct_soft", type=mujoco.mjtJoint.mjJNT_HINGE, axis=old.jnt_axis[jid], pos=old.jnt_pos[jid], stiffness=float(k), damping=float(c), armature=max(2e-5, 1.5 * float(c) * old.opt.timestep))
    for k in spec.keys:
        k.qpos = []; k.qvel = []
    new = spec.compile()
    for k, (qp, qv) in zip(spec.keys, keys):
        q, v = new.qpos0.copy(), np.zeros(new.nv)
        for j in range(old.njnt):
            nj = mujoco.mj_name2id(new, mujoco.mjtObj.mjOBJ_JOINT, old.joint(j).name)
            n = {0: 7, 1: 4, 2: 1, 3: 1}[int(old.jnt_type[j])]
            nv = {0: 6, 1: 3, 2: 1, 3: 1}[int(old.jnt_type[j])]
            if len(qp): q[new.jnt_qposadr[nj]:new.jnt_qposadr[nj] + n] = qp[old.jnt_qposadr[j]:old.jnt_qposadr[j] + n]
            if len(qv): v[new.jnt_dofadr[nj]:new.jnt_dofadr[nj] + nv] = qv[old.jnt_dofadr[j]:old.jnt_dofadr[j] + nv]
        if len(qp): k.qpos = q
        if len(qv): k.qvel = v


def make(v):
    p = v.get("passive")
    W.add_backlash = (lambda spec, bl: (ORIG(spec, bl), add_passive(spec, p))[0]) if p else ORIG
    env = lift_compare.make_env(TAG, encoder=v.get("encoder"))
    W.add_backlash = ORIG
    return env


def closed(job):
    name, v = job
    env = make(v); m = env.model
    names = [m.actuator(i).name for i in range(m.nu)]
    ih = [names.index("left_hip_roll"), names.index("right_hip_roll")]; iy = [names.index("left_hip_yaw"), names.index("right_hip_yaw")]
    pi = Policy(REPO / "runs/biped_walk" / TAG, WHICH)
    obs, _ = env.reset(seed=v.get("seed", 0), options={"cmd": 0.0, "phase": 0.0, "heading": 0.0}); env.data.qvel[:] = 0
    apply_variant(env, v, names)
    head = [(n, m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_soft")]) for n in HEAD if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_soft") >= 0]
    rows, H, fell = [], [], None
    vx = v.get("vx", 0.05)
    for k in range(int(v.get("seconds", 9) / env.dt)):
        env.cmd = min(vx, vx * k * env.dt / 2.0)
        obs, _, term, _, _ = env.step(pi(obs))
        _, gyro, q = env._measure()
        r, p = tilt_deg(env._gravity_true())
        rows.append((k * env.dt, env.phase, r, p, *np.degrees(q[ih]), *np.degrees(q[iy]), *np.degrees(gyro), *env._sole_lowest()))
        H.append([np.degrees(env.data.qpos[a]) for _, a in head])
        if term: fell = k * env.dt; break
    a = np.array(rows)
    if a[-1, 0] < 3: return name, fell, None
    w = a[:, 0] >= 2
    side = swing_side(env, a[:, 1])
    read = [(-a[(side == s) & w, 2] - a[(side == s) & w, 4 + (1 - s)]).mean() for s in (0, 1)]
    g = a[w, 8]; F = np.abs(np.fft.rfft(g - g.mean())) ** 2; fr = np.fft.rfftfreq(len(g), 0.02)
    HH = np.array(H)[w] if head else None
    return name, fell, dict(lock=locked(a[w, 1], a[w, 2]), gain=transmission(env, a[:, 0], a[:, 1], a[:, 8], a[:, 4:6]), hf=[high_freq(a[w, 8 + i] / 57.3) for i in range(3)],
                            yaw=(a[w, 6].mean(), a[w, 7].mean()), lift=peaks(env, a[:, 0], a[:, 1], a[:, 11:13], 2.0), read=read, peak=float(fr[1:][np.argmax(F[1:])]),
                            head=[float(HH[:, i].std()) for i in range(HH.shape[1])] if head else None)


def replay(job):
    name, v = job
    sim_variants.make_env = lambda tag: make(v)
    return sim_variants.replay((name, v, TAG, LOG))


REAL = dict(BASE, mu=2.0, torque=0.85, gyro=1.0)   # the robot's conditions as far as known: 463 g, a sticky pad, 6.4 V, its gyro


def measured() -> dict:
    """15-20 mm of sole travel by hand, a bit over half of it gear play at the hip roll, the rest structure."""
    V = {"no looseness": dict(REAL)}
    for b in (2.5, 3.0, 3.5):
        for k in (8.0, 4.0, 2.0, 1.0):
            V[f"unseen +-{b} + k {k:g}"] = dict(REAL, passive=dict(hip=(0.02, b), hip_flex=k))
        V[f"seen +-{b}, stiff"] = dict(REAL, play={"hip_roll": b})
        for k in (4.0, 2.0, 1.0):
            V[f"seen +-{b} + k {k:g}"] = dict(REAL, play={"hip_roll": b}, passive=dict(hip_flex=k))
    return V


def fall_run(job):
    """Up to 30 s from a given gait phase: seconds to the fall (None = held) and the last roll and pitch."""
    name, v = job
    env = make(v); m = env.model
    names = [m.actuator(i).name for i in range(m.nu)]
    pi = Policy(REPO / "runs/biped_walk" / TAG, WHICH)
    obs, _ = env.reset(seed=0, options={"cmd": 0.0, "phase": v["phase0"], "heading": 0.0}); env.data.qvel[:] = 0
    apply_variant(env, v, names)
    tilt = (0.0, 0.0)
    for k in range(int(30 / env.dt)):
        env.cmd = min(v["vx"], v["vx"] * k * env.dt / 2.0)
        obs, _, term, _, _ = env.step(pi(obs))
        tilt = tilt_deg(env._gravity_true())
        if term:
            return name, k * env.dt, tilt
    return name, None, tilt


def falls() -> None:
    """Robot, ft1: forward, 9.0 and 3.8 s at 0.05 m/s, 2.7 s at 0.10."""
    parts = ("hip_yaw", "hip_pitch", "knee", "ankle", "neck")
    rows = [("servo", b) for b in (0.02, 1.0, 1.5, 2.0, 2.5, 3.0)] + [("link", b) for b in (2.0, 3.0, 5.0)]
    jobs = {}
    for enc, b in rows:
        for vx in (0.05, 0.10):
            for ph in (0.0, 0.25, 0.5):
                jobs[(enc, b, vx, ph)] = dict(REAL, encoder=enc, vx=vx, phase0=ph, play={"hip_roll": 3.0, **{p: b for p in parts}}, passive=dict(hip_flex=2.0))
    with ProcessPoolExecutor(10) as ex:
        R = dict((k, (f, t)) for k, f, t in ex.map(fall_run, jobs.items()))
    print("hip roll +-3 + structure k 2 at both legs; three start phases each; fell in seconds, pitch at the end")
    for enc, b in rows:
        cells = []
        for vx in (0.05, 0.10):
            x = [R[(enc, b, vx, ph)] for ph in (0.0, 0.25, 0.5)]
            cells.append(f"{vx:.2f}: " + " ".join(f"{f:.1f} s ({t[1]:+.0f})" if f else "held" for f, t in x))
        print(f"{'unseen' if enc == 'servo' else 'seen':6s} others +-{b:<4g} " + "   ".join(cells))


def print_closed(C: list) -> None:
    print(f"{'':28s} {'fell':>4s} {'lock':>5s} {'ph':>5s} {'gain':>11s} {'gyro>5Hz x/y/z':>14s} {'pk':>4s} {'yaw L/R':>11s} {'lift L/R':>11s} {'sole read':>11s}")
    print(f"{'ROBOT (9 s run)':28s}    -   3.5    -7 +0.51/+0.35 1.68/0.96/1.64  6.7  -5.4/ -3.5   2.8/  8.0  +5.5/ -2.6")
    for name, fell, g in C:
        if g is None:
            print(f"{name:28s} fell {fell:.1f} s"); continue
        print(f"{name:28s} {('%.1f' % fell) if fell else '-':>4s} {g['lock'][0]:5.1f} {g['lock'][1]:+5.0f} {g['gain'][0][0]:+5.2f}/{g['gain'][1][0]:+5.2f} {g['hf'][0]:4.2f}/{g['hf'][1]:4.2f}/{g['hf'][2]:4.2f} {g['peak']:4.1f} {g['yaw'][0]:+5.1f}/{g['yaw'][1]:+5.1f} {g['lift'][0]:5.1f}/{g['lift'][1]:5.1f} {g['read'][0]:+5.1f}/{g['read'][1]:+5.1f}")


if __name__ == "__main__":
    if "--falls" in sys.argv:
        falls()
        raise SystemExit
    if "--measured" in sys.argv:
        with ProcessPoolExecutor(10) as ex:
            print_closed(list(ex.map(closed, measured().items())))
        raise SystemExit
    V = {
        "463 g": dict(BASE),
        "463 g, mu 2, x0.85, gyro 1": dict(REAL),
        "hip play 3": dict(REAL, passive=dict(hip=(0.02, 3.0))),
        "hip play 4": dict(REAL, passive=dict(hip=(0.02, 4.0))),
        "hip play 6": dict(REAL, passive=dict(hip=(0.02, 6.0))),
        "hip flex k=2": dict(REAL, passive=dict(hip=(2.0, 0))),
        "hip flex k=1": dict(REAL, passive=dict(hip=(1.0, 0))),
        "ankle play 4": dict(REAL, passive=dict(ankle=(0.02, 4.0))),
        "ankle play 6": dict(REAL, passive=dict(ankle=(0.02, 6.0))),
        "ankle flex k=1": dict(REAL, passive=dict(ankle=(1.0, 0))),
        "head k=1.35": dict(REAL, passive=dict(head=1.35)),
        "loose head k=.1 +-4": dict(REAL, passive=dict(head=0.1, head_play=4.0)),
        "hip play 6, mu 0.8 instead": dict(BASE, torque=0.85, gyro=1.0, passive=dict(hip=(0.02, 6.0))),
        "hip play 6, mu 1.2 instead": dict(BASE, mu=1.2, torque=0.85, gyro=1.0, passive=dict(hip=(0.02, 6.0))),
    }
    d = pd.read_csv(LOG); t = d.t.to_numpy()
    env = lift_compare.make_env(TAG)
    side = swing_side(env, d.phase.to_numpy()); w = t >= 2
    read = [(-(d.roll_deg[(side == s) & w] + 3.3) - d["q_left_hip_roll" if s == 1 else "q_right_hip_roll"][(side == s) & w]).mean() for s in (0, 1)]
    g = d.gyro_x.to_numpy()[w]; F = np.abs(np.fft.rfft(g - g.mean())) ** 2; fr = np.fft.rfftfreq(len(g), 0.02)
    print(f"robot: stance sole as read from the joints and IMU, offset removed: L swing (right sole) {read[0]:+.1f}, R swing (left sole) {read[1]:+.1f}; gyro_x peak {fr[1:][np.argmax(F[1:])]:.1f} Hz; held std neck_up {d.held_neck_up[w].std():.1f} yaw {d.held_head_yaw[w].std():.1f} roll {d.held_head_roll[w].std():.1f} mouth {d.held_mouth_up[w].std():.2f}")
    print(f"{'':28s} {'fell':>4s} {'lock':>5s} {'ph':>5s} {'gain':>11s} {'gyro>5Hz x/y/z':>14s} {'pk':>4s} {'yaw L/R':>11s} {'lift L/R':>11s} {'sole read':>11s} {'held std':>18s} | open: fell lock ph rms")
    print(f"{'ROBOT (9 s run)':28s}    -   3.5    -7 +0.51/+0.35 1.68/0.96/1.64  6.7  -5.4/ -3.5   2.8/  8.0 {read[0]:+5.1f}/{read[1]:+5.1f} |    -  4.5  +15")
    with ProcessPoolExecutor(10) as ex:
        C = list(ex.map(closed, V.items())); O = list(ex.map(replay, V.items()))
    for (name, fell, g), o in zip(C, O):
        op = f" | {('%.1f' % o['fell']) if o['fell'] else '-':>4s} {o['lock'][0]:4.1f} {o['lock'][1]:+4.0f} {o['rms']:4.1f}"
        if g is None:
            print(f"{name:28s} fell {fell:.1f} s" + op); continue
        hd = "/".join(f"{x:.1f}" for x in g["head"]) if g["head"] else ""
        print(f"{name:28s} {('%.1f' % fell) if fell else '-':>4s} {g['lock'][0]:5.1f} {g['lock'][1]:+5.0f} {g['gain'][0][0]:+5.2f}/{g['gain'][1][0]:+5.2f} {g['hf'][0]:4.2f}/{g['hf'][1]:4.2f}/{g['hf'][2]:4.2f} {g['peak']:4.1f} {g['yaw'][0]:+5.1f}/{g['yaw'][1]:+5.1f} {g['lift'][0]:5.1f}/{g['lift'][1]:5.1f} {g['read'][0]:+5.1f}/{g['read'][1]:+5.1f} {hd:>18s}" + op)
