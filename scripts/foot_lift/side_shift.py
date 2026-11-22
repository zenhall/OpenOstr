"""Joints move a lot, the foot barely lifts; microduck the other way round, with a visible side shift. Why?

The same ruler on three things: the robot's logs (forward kinematics plus IMU, IMU offset removed), our policy
in sim, microduck's policies in sim (XML PD, 25 ms delay).
- world: swing sole's lowest point above the stance sole's, along world up.
- frame: the same along the stance sole's own normal: the joints alone. world - frame = stance sole tilt x lever.
- split of frame between lift's start and its peak, one joint group at a time (mean of both orders).
- sim only: moment balance in single support, push before lift-off, foot load.
- causal tests, policy not retrained: lateral damping on the trunk (both robots); ours with a lateral force or a
  hip-roll offset locked to the clock.

usage: side_shift.py base OUT.json | damp OUT.json | pump OUT.json | ff OUT.json
"""
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
SCENE = REPO / "models/microduck_rl/src/mjlab_microduck/robot/microduck/scene_allcollisions_backlash_x.xml"
DEFAULT_POSE = np.array([0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.3491, 0.3491, 0.0, 0.0,
                         0.0, 0.0873, 0.4579, 0.0049, -0.4530], dtype=np.float32)
FT1 = ("robot_v14_neck_back_ft1", "49971200")
IMU_OFFSET = (-3.3, 2.7)
T, T0 = 12.0, 3.0
G = 9.81
TAU = {"ours": 0.105, "md": 0.118}
HALF = {"ours": 0.0166, "md": 0.02065}
I_ALL = {"ours": 0.0023, "md": 0.00506}     # roll inertia about the CoM at the standing pose, side_world.py
LEG_NAMES = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")


class Body:
    """Handles for one robot. sole: per foot, [(geom, local points)]; qa: 10 leg qpos addresses, left then right."""

    def __init__(self, m, d, who, root, trunk, sole, foot_bodies, qa, va, act_hr):
        import mujoco
        self.m, self.who, self.root, self.trunk, self.sole, self.foot_bodies = m, who, root, trunk, sole, foot_bodies
        self.qa, self.va, self.act_hr = np.array(qa), np.array(va), act_hr
        self.hip_j = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_hip_roll") for s in ("left", "right")]
        z = np.array([0.0, 0.0, 1.0])
        self.up = [d.xmat[b].reshape(3, 3).T @ z for b in foot_bodies]
        self.trunk_up = d.xmat[trunk].reshape(3, 3).T @ z
        self.mass = float(m.body_subtreemass[root])
        self.d2 = mujoco.MjData(m)

    def points(self, d):
        return [np.vstack([d.geom_xpos[g] + loc @ d.geom_xmat[g].reshape(3, 3).T for g, loc in foot]) for foot in self.sole]

    def frame_q(self, q, k):
        """Height of swing sole k over the stance sole's plane, from the leg joints alone."""
        import mujoco
        d = self.d2
        d.qpos[:] = self.m.qpos0
        d.qpos[self.qa] = q
        mujoco.mj_kinematics(self.m, d)
        P = self.points(d)
        n = d.xmat[self.foot_bodies[1 - k]].reshape(3, 3) @ self.up[1 - k]
        return float((P[k] @ n).min() - (P[1 - k] @ n).min())


def feat(B, d):
    P = B.points(d)
    zlow = np.array([p[:, 2].min() for p in P])
    c = [(p[:, :2].min(0) + p[:, :2].max(0)) / 2 for p in P]
    n = [d.xmat[b].reshape(3, 3) @ B.up[i] for i, b in enumerate(B.foot_bodies)]
    u = c[0] - c[1]
    sep = float(np.linalg.norm(u))
    u = u / sep
    U = np.array([u[0], u[1], 0.0])
    mid = (c[0] + c[1]) / 2
    com = d.subtree_com[B.root].copy()
    hip = d.xanchor[B.hip_j].copy()
    tup = d.xmat[B.trunk].reshape(3, 3) @ B.trunk_up
    frame, com_st, tilt_st, hipz, shrink, trunk_st = [np.zeros(2) for _ in range(6)]
    for k in (0, 1):
        s = 1 - k
        to_swing = U if k == 0 else -U
        frame[k] = (P[k] @ n[s]).min() - (P[s] @ n[s]).min()
        com_st[k] = (com[:2] - c[s]) @ to_swing[:2]
        tilt_st[k] = np.degrees(np.arcsin(np.clip(n[s] @ to_swing, -1, 1)))
        hipz[k] = hip[k, 2] - zlow[s]
        shrink[k] = hip[k, 2] - zlow[k]
        trunk_st[k] = np.degrees(np.arcsin(np.clip(-tup @ to_swing, -1, 1)))
    return dict(zlow=zlow, frame=frame, com_st=com_st, tilt_st=tilt_st, hipz=hipz, shrink=shrink, trunk_st=trunk_st,
                sep=sep, com_lat=float((com[:2] - mid) @ u), pel_lat=float((hip.mean(0)[:2] - mid) @ u),
                comz=float(com[2]), q=np.degrees(d.qpos[B.qa]), U=U, c=np.array(c))


def forces(B, d, geom_foot, floor):
    """Floor on each foot: force (world), CoP."""
    import mujoco
    F, M = np.zeros((2, 3)), np.zeros((2, 3))
    f6 = np.zeros(6)
    for i in range(d.ncon):
        con = d.contact[i]
        if con.geom1 == floor:
            k, sign = geom_foot.get(con.geom2, -1), 1.0
        elif con.geom2 == floor:
            k, sign = geom_foot.get(con.geom1, -1), -1.0
        else:
            continue
        if k < 0:
            continue
        mujoco.mj_contactForce(B.m, d, i, f6)
        F[k] += sign * (con.frame.reshape(3, 3).T @ f6[:3])
        M[k] += f6[0] * con.pos
    cop = np.where(F[:, 2:3] > 1e-6, M / np.maximum(np.abs(F[:, 2:3]), 1e-9), np.nan)
    return F, cop


class MdReward:
    """microduck's walking reward on any robot. Left out: head tracking, self collision, joint limits (no difference here)."""
    STD = np.array([0.3, 0.05, 0.4, 0.4, 0.25])

    def __init__(self, B, default_leg, cmd, action_w=1.0, dt=0.02):
        self.B, self.q0, self.cmd, self.dt, self.action_w = B, np.asarray(default_leg), cmd, dt, action_w
        self.air, self.peak = np.zeros(2), np.zeros(2)
        self.last_c = np.ones(2, bool)
        self.last_a = None
        self.std = np.concatenate([self.STD, self.STD])

    def step(self, d, a, contact):
        import mujoco
        B, m = self.B, self.B.m
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, B.trunk, v6, 1)
        w_b, v_b = v6[:3], v6[3:]
        R = d.xmat[B.trunk].reshape(3, 3)
        w_w = R @ w_b
        g_b = R.T @ np.array([0.0, 0.0, -1.0])
        g_b = g_b - (-B.trunk_up) * 0 if False else g_b
        up = R @ B.trunk_up
        tilt_sq = up[0] ** 2 + up[1] ** 2
        mujoco.mj_subtreeVel(m, d)
        L = d.subtree_angmom[B.root]
        q = d.qpos[B.qa]
        r = {}
        r["lin"] = 2.0 * np.exp(-((self.cmd - v_b[0]) ** 2 + v_b[1] ** 2 + v_b[2] ** 2) / 0.1)
        r["wx2"], r["wy2"], r["wz2"], r["vy2"] = w_b[0] ** 2, w_b[1] ** 2, w_b[2] ** 2, v_b[1] ** 2
        r["ang"] = 2.0 * np.exp(-(w_b[2] ** 2 + w_b[0] ** 2 + w_b[1] ** 2) / 0.5)
        r["upright"] = 2.0 * np.exp(-tilt_sq / 0.05)
        r["pose"] = 1.0 * np.exp(-np.mean((q - self.q0) ** 2 / self.std ** 2))
        r["ang_vel"] = -0.05 * (w_w[0] ** 2 + w_w[1] ** 2)
        r["ang_mom"] = -0.02 * float(L @ L)
        if self.last_a is None:
            self.last_a = np.array(a)
        r["action"] = -self.action_w * float(np.sum((np.asarray(a) - self.last_a) ** 2))
        self.last_a = np.array(a)
        P = B.points(d)
        h = np.array([max(p[:, 2].min(), 0.0) for p in P])
        vf = np.zeros(2)
        for i, b in enumerate(B.foot_bodies):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
            vf[i] = float(np.hypot(v6[3], v6[4]))
        self.air = np.where(contact, 0.0, self.air + self.dt)
        r["air"] = 3.0 * float(np.sum((self.air > 0.125) & (self.air < 0.3)))
        r["clear"] = -2.0 * float(np.sum(np.abs(h - 0.02) * vf))
        self.peak = np.where(contact, self.peak, np.maximum(self.peak, h))
        first = contact & ~self.last_c
        r["swing_h"] = -0.25 * float(np.sum(((self.peak / 0.02 - 1.0) ** 2) * first))
        self.peak = np.where(first, 0.0, self.peak)
        r["slip"] = -0.1 * float(np.sum(vf ** 2 * contact))
        self.last_c = np.array(contact)
        return r


def add_rew(store, r, scale=1.0):
    for k, v in r.items():
        store[k] = store.get(k, 0.0) + float(v) * scale


def stack(rows):
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def flights(contact, dt, gap=0.008, tmin=0.05):
    out = []
    for k in (0, 1):
        up = ~contact[:, k]
        runs, i, n = [], 0, len(up)
        while i < n:
            if up[i]:
                j = i
                while j + 1 < n and up[j + 1]:
                    j += 1
                runs.append([i, j])
                i = j + 1
            else:
                i += 1
        merged = []
        for r in runs:
            if merged and (r[0] - merged[-1][1]) * dt <= gap:
                merged[-1][1] = r[1]
            else:
                merged.append(r)
        out += [(k, a, b) for a, b in merged if (b - a + 1) * dt >= tmin and a > 0 and b < n - 1]
    return sorted(out, key=lambda x: x[1])


def clock_swings(phase):
    u = phase % 1.0
    side = np.where(u < 0.4, 0, np.where((u >= 0.5) & (u < 0.9), 1, -1))
    out, i = [], 0
    while i < len(side):
        j = i
        while j + 1 < len(side) and side[j + 1] == side[i]:
            j += 1
        if side[i] >= 0 and i > 0 and j < len(side) - 1:
            out.append((int(side[i]), i, j))
        i = j + 1
    return out


def decomp(B, q, a, p, k):
    b_sw, b_st = 5 * k, 5 * (1 - k)
    groups = {"sw_yaw": [b_sw], "sw_roll": [b_sw + 1], "sw_sag": [b_sw + 2, b_sw + 3, b_sw + 4],
              "st_yaw": [b_st], "st_roll": [b_st + 1], "st_sag": [b_st + 2, b_st + 3, b_st + 4]}
    qa, qp = np.radians(q[a]), np.radians(q[p])
    f0, f1 = B.frame_q(qa, k), B.frame_q(qp, k)
    out = {}
    for name, idx in groups.items():
        x = qa.copy()
        x[idx] = qp[idx]
        y = qp.copy()
        y[idx] = qa[idx]
        out[name] = 0.5 * (B.frame_q(x, k) - f0) + 0.5 * (f1 - B.frame_q(y, k))
    out["total"] = f1 - f0
    return out


def swing_rows(B, S, ev, dt, who, lift_at=None):
    """One row per swing. ev: (foot, start, end)."""
    world = np.stack([S["zlow"][:, 0] - S["zlow"][:, 1], S["zlow"][:, 1] - S["zlow"][:, 0]], 1)
    vel = np.gradient(S["com_st"], dt, axis=0)
    if dt > 0.015:      # 50 Hz logs
        ker = np.ones(3) / 3
        vel = np.stack([np.convolve(vel[:, i], ker, "same") for i in (0, 1)], 1)
    rows = []
    for k, a, b in ev:
        p = a + int(np.argmax(world[a:b + 1, k]))
        s = 1 - k
        # lift-off: start of a contact flight, or for the clock the last time the sole is under 1.5 mm before the peak
        if lift_at == "clock":
            under = np.flatnonzero(world[a:p + 1, k] < 0.0015)
            lo = a + int(under[-1]) if len(under) else a
        else:
            lo = a
        back = max(0, lo - int(0.2 / dt))
        shr = S["shrink"][:, k]
        ext = back + int(np.argmax(shr[back:lo + 1]))
        kn = S["q"][:, 3 + 5 * k]
        d = decomp(B, S["q"], lo, p, k)
        d0 = decomp(B, S["q"], a, p, k)
        win = range(max(0, a - int(0.05 / dt)), b + 1)
        q_sw = S["q"][win][:, 5 * k:5 * k + 5]
        q_st = S["q"][win][:, 5 * s:5 * s + 5]
        rows.append(dict(
            foot=k, air=(b - a + 1) * dt, lift=1000 * world[p, k], lift_rel=1000 * (world[p, k] - world[lo, k]),
            frame=1000 * S["frame"][p, k], frame_rel=1000 * (S["frame"][p, k] - S["frame"][lo, k]),
            tilt_term=1000 * ((world[p, k] - S["frame"][p, k]) - (world[lo, k] - S["frame"][lo, k])),
            tilt_abs=1000 * (world[p, k] - S["frame"][p, k]),
            tilt_st=S["tilt_st"][p, k], tilt_st_mean=float(np.mean(S["tilt_st"][lo:b + 1, k])),
            trunk_st=S["trunk_st"][p, k], trunk_lo=S["trunk_st"][lo, k],
            trunk_dps=float(S["trunk_st"][p, k] - S["trunk_st"][lo, k]),
            sh_total=1000 * (shr[ext] - shr[p]), sh_before=1000 * (shr[ext] - shr[lo]), sh_after=1000 * (shr[lo] - shr[p]),
            hip_rise=1000 * (S["hipz"][p, k] - S["hipz"][lo, k]),
            kn_total=abs(kn[p] - kn[ext]), kn_before=abs(kn[lo] - kn[ext]),
            com_edge_lo=1000 * (S["com_st"][lo, k] - HALF[who]), com_edge_pk=1000 * (S["com_st"][p, k] - HALF[who]),
            com_edge_end=1000 * (S["com_st"][b, k] - HALF[who]),
            v_lo=float(-vel[lo, k]), v_end=float(-vel[b, k]), com_travel=1000 * float(S["com_st"][lo, k] - S["com_st"][lo:b + 1, k].min()),
            r_sw=[float(np.ptp(q_sw[:, i])) for i in range(5)], r_st=[float(np.ptp(q_st[:, i])) for i in range(5)],
            rise0=1000 * (world[p, k] - world[a, k]), frame0=1000 * (S["frame"][p, k] - S["frame"][a, k]),
            tilt0=1000 * ((world[p, k] - S["frame"][p, k]) - (world[a, k] - S["frame"][a, k])),
            com_left=float(1000 * S["com_lat"][p]), com_left_mid=float(1000 * np.mean(S["com_lat"][a:b + 1])),
            v_start=float(-vel[a, k]),
            **{"d_" + n: v * 1000 for n, v in d.items()}, **{"d0_" + n: v * 1000 for n, v in d0.items()}))
    return rows


def balance_rows(B, S, ev, dt, who):
    """Sim only. In single support: CoM offset from CoP towards the swing side = h Fy/Fz + rest (angular momentum)."""
    mg = B.mass * G
    rows = []
    for k, a, b in ev:
        s = 1 - k
        U = S["U"][a:b + 1]
        to_sw = U if k == 0 else -U
        F = S["F"][a:b + 1, s]
        Fz = F[:, 2]
        ok = Fz > 0.1 * mg
        if ok.sum() < 3:
            continue
        cop = S["cop"][a:b + 1, s]
        c = S["c"][a:b + 1, s]
        com_rel = S["com_st"][a:b + 1, k]
        cop_rel = np.einsum("ij,ij->i", cop[:, :2] - c, to_sw[:, :2])
        h = S["comz"][a:b + 1] - cop[:, 2]
        Fy = np.einsum("ij,ij->i", F, to_sw)
        r = com_rel - cop_rel
        lin = h * Fy / Fz
        rest = r - lin
        v = np.einsum("ij,ij->i", S["v"][a:b + 1], to_sw)
        # checks: floor force against the change of momentum; moment against the change of angular momentum
        Fsum = (S["F"][a:b + 1, 0] + S["F"][a:b + 1, 1])
        imp = float(np.sum(np.einsum("ij,ij->i", Fsum, to_sw)) * dt)
        xax = np.cross(to_sw, np.array([0.0, 0.0, 1.0]))
        Lx = np.einsum("ij,ij->i", S["L"][a:b + 1], xax)
        Ldot = np.gradient(Lx, dt)
        rest_L = -Ldot / np.maximum(Fz, 1e-3)
        back0, back1 = max(0, a - int(0.17 / dt)), max(1, a - int(0.03 / dt))
        Fk = S["F"][back0:back1, k]
        to_st = -(S["U"][back0:back1] if k == 0 else -S["U"][back0:back1])
        rows.append(dict(
            foot=k, r=1000 * float(np.mean(r[ok])), lin=1000 * float(np.mean(lin[ok])), rest=1000 * float(np.mean(rest[ok])),
            cop_edge=1000 * float(np.mean(cop_rel[ok]) - HALF[who]), Fz=float(np.mean(Fz[ok]) / mg),
            push_lat=float(np.mean(np.einsum("ij,ij->i", Fk, to_st)) / mg) if len(Fk) else float("nan"),
            push_z=float(np.mean(Fk[:, 2]) / mg) if len(Fk) else float("nan"),
            ext=1000 * float(S["shrink"][back1, k] - S["shrink"][back0, k]),
            load40=float(S["F"][max(0, a - int(0.04 / dt)), k, 2] / mg), load20=float(S["F"][max(0, a - int(0.02 / dt)), k, 2] / mg),
            hr_tau=float(np.mean(np.abs(S["hr_tau"][a:b + 1, s]))),
            v_off=float(-v[0]), v_land=float(-v[-1]), dv=float(v[-1] - v[0]), imp_over_m=imp / B.mass,
            rest_L=1000 * float(np.mean(rest_L[ok])), dL=float(Lx[-1] - Lx[0]), L_amp=float(np.ptp(Lx)),
        ))
    return rows


def summary(S, B, dt, who, fell):
    contact = S["F"][:, :, 2] > 0.02 * B.mass * G
    ev = flights(contact, dt)
    rows = swing_rows(B, S, ev, dt, who) if ev else []
    amp = lambda x: float((np.percentile(x, 95) - np.percentile(x, 5)) / 2)
    win = int(0.45 / dt)
    com = S["com_lat"]
    out = dict(fell=fell, double=float(np.mean(contact.all(1))), n=len(ev), com_amp=1000 * amp(com), pel_amp=1000 * amp(S["pel_lat"]),
               dur=len(com) * dt, hz=len(ev) / 2 / (len(com) * dt))
    if rows:
        for key in ("air", "lift", "frame_rel", "tilt_term", "trunk_st", "v_lo", "com_edge_pk", "sh_total", "sh_before", "kn_total", "kn_before"):
            out[key] = float(np.median([r[key] for r in rows]))
    return out, rows, ev


def ours_env(tag, which, gait_over=None, rand=False):
    import mujoco
    from ostrbot.gpu.model import gpu_model_dir
    from ostrbot.walk_env import BipedRefWalkEnv
    from ostrbot.walk_policy import Policy
    run = REPO / "runs" / "biped_walk" / tag
    cfg = copy.deepcopy(json.loads((run / "meta.json").read_text())["config"])
    cfg["model_dir"] = str(gpu_model_dir(cfg["model_dir"], maxhullvert=0, floor="plane"))
    cfg["sim"].pop("terrain_half_size", None)
    cfg["task"]["push_vel"] = 0.0
    cfg["task"].pop("start_tilt", None)
    if gait_over:
        cfg["gait"].update(gait_over)
    env = BipedRefWalkEnv(cfg, randomize=rand)
    env.reset(seed=0, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    m = env.model
    fb = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_foot", "right_foot")]
    names = [m.actuator(i).name for i in range(m.nu)]
    leg = [names.index(f"{s}_{j}") for s in ("left", "right") for j in LEG_NAMES]
    B = Body(m, env.data, "ours", env.trunk, env.trunk, env.sole_pts, fb, env.qa[leg], env.va[leg], [names.index("left_hip_roll"), names.index("right_hip_roll")])
    return env, Policy(run, which), B, leg


def locked(S, u, dt):
    """First harmonic of the side motion against the gait: amplitude and the phase of its peak to the left."""
    out = {}
    series = {"com": 1000 * S["com_lat"], "pelvis": 1000 * S["pel_lat"], "trunk": -S["trunk_st"][:, 0], "r_sole": S["tilt_st"][:, 0], "l_sole": -S["tilt_st"][:, 1]}
    for name, x in series.items():
        w = np.isfinite(u)
        a = 2 * np.mean((x[w] - x[w].mean()) * np.exp(-2j * np.pi * u[w]))
        out[name] = (float(abs(a)), float((-np.angle(a) / (2 * np.pi)) % 1.0), float(x[w].mean()))
    return out


def u_from_lifts(ev, n):
    lifts = [a for k, a, b in ev if k == 0]
    u = np.full(n, np.nan)
    for a, b in zip(lifts[:-1], lifts[1:]):
        u[a:b] = (np.arange(a, b) - a) / (b - a)
    return u


def run_ours(cmd, phase, damp=0.0, pump=None, ff=None, tag=FT1, rdamp=0.0, sole_in=0.0, inertia=1.0, gait_over=None, seed=1, rand=False):
    import mujoco
    env, pi, B, leg = ours_env(*tag, gait_over=gait_over, rand=rand)
    m, d = env.model, env.data
    geom_foot = {int(g): k for k, parts in enumerate(env.foot_parts) for g in parts}
    obs, _ = env.reset(seed=seed, options={"cmd": cmd, "phase": phase, "heading": 0.0})
    env.cmd_switch = None
    env.push_at = -1
    c = damp * B.mass / TAU["ours"]
    mg = B.mass * G
    rk = rdamp * I_ALL["ours"] / TAU["ours"]
    if inertia != 1.0:
        for b in range(1, m.nbody):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if not nm.startswith(("left_", "right_")) and m.body_mass[b] > 0:
                m.body_inertia[b] *= inertia
        mujoco.mj_setConst(m, d)
    if sole_in:
        # the inner edge of each sole moved outwards: the outer edge stays
        for k, parts in enumerate(env.foot_parts):
            for g in parts:
                if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                    raise ValueError("sole_in needs box soles")
                side = 1.0 if k == 0 else -1.0
                # the box axis most aligned with world y at the flat pose
                R = d.geom_xmat[g].reshape(3, 3)
                ax = int(np.argmax(np.abs(R[1])))
                m.geom_size[g, ax] -= sole_in / 2
                m.geom_pos[g] += (d.xmat[m.geom_bodyid[g]].reshape(3, 3).T @ np.array([0.0, side * sole_in / 2, 0.0]))
        mujoco.mj_setConst(m, d)
        env.sole_pts = [env._sole_points(parts) for parts in env.foot_parts]
        B.sole = env.sole_pts
        obs, _ = env.reset(seed=1, options={"cmd": cmd, "phase": phase, "heading": 0.0})
        env.cmd_switch = None
        env.push_at = -1
    rows = []
    state = dict(k=0)
    orig = mujoco.mj_step
    if ff is not None:
        A, ph = ff
        map0 = env.act_map
        hr = np.array(B.act_hr)

        def mapped(a, p, cc):
            t = map0(a, p, cc).copy()
            t[hr] += np.radians(A) * np.sin(2 * np.pi * (p - ph))
            return t
        env.act_map = mapped

    def stepper(mm, dd, *arg):
        if damp or pump is not None or rdamp:
            mujoco.mj_subtreeVel(mm, dd)
            Rt = dd.xmat[env.trunk].reshape(3, 3)
            yt = Rt[:, 1] * np.array([1.0, 1.0, 0.0])
            yt = yt / np.linalg.norm(yt)
            fy = -c * float(dd.subtree_linvel[env.trunk] @ yt) if damp else 0.0
            if pump is not None:
                fy += pump[0] * mg * np.sin(2 * np.pi * (env.phase - pump[1]))
            dd.xfrc_applied[env.trunk, :3] = fy * yt
            if rdamp:
                xt = Rt[:, 0]
                dd.xfrc_applied[env.trunk, 3:6] = -rk * float(dd.cvel[env.trunk][:3] @ xt) * xt
        orig(mm, dd, *arg)
        if dd.time >= state["t0"]:
            f = feat(B, dd)
            F, cop = forces(B, dd, geom_foot, env.floor)
            f["F"], f["cop"], f["phase"] = F, cop, env.phase
            f["hr_tau"] = dd.actuator_force[B.act_hr].copy()
            mujoco.mj_subtreeVel(mm, dd)
            f["v"], f["L"] = dd.subtree_linvel[B.root].copy(), dd.subtree_angmom[B.root].copy()
            rows.append(f)

    state["t0"] = d.time + T0
    fell = False
    R_o, R_m, n_ss, ret = {}, {}, 0, 0.0
    mdr = MdReward(B, env.gait.crouch[leg], cmd)
    mujoco.mj_step = stepper
    try:
        for k in range(int(T / env.dt)):
            env.cmd = cmd
            a = pi(obs)
            obs, rw, term, trunc, info = env.step(a)
            ret += float(rw)
            F, _ = forces(B, d, geom_foot, env.floor)
            rm = mdr.step(d, a, F[:, 2] > 0)
            if k * env.dt >= T0:
                add_rew(R_o, info["rew"])
                add_rew(R_m, rm)
                n_ss += 1
            if term:
                fell = True
                break
    finally:
        mujoco.mj_step = orig
    extra = dict(ret=ret, rew_ours={k: v / max(n_ss, 1) for k, v in R_o.items()}, rew_md={k: v / max(n_ss, 1) for k, v in R_m.items()})
    if fell or len(rows) < 500:
        return dict(fell=True, cmd=cmd, **extra)
    out = analyze(B, stack(rows), m.opt.timestep, "ours", cmd)
    out.update(extra)
    return out


def _md_pose(m, d):
    import mujoco
    qadr = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in range(m.nu)]
    fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
    a0 = m.jnt_qposadr[fj]
    d.qpos[:] = m.qpos0
    d.qpos[a0:a0 + 3] = [0, 0, 0.125]
    d.qpos[a0 + 3:a0 + 7] = [1, 0, 0, 0]
    d.qpos[qadr] = DEFAULT_POSE
    mujoco.mj_forward(m, d)


def md_model(mods):
    """microduck, optionally with our body's conditions. Not retrained."""
    import mujoco
    spec = mujoco.MjSpec.from_file(str(SCENE))
    for key in list(spec.keys):
        key.delete()
    m = spec.compile()
    d = mujoco.MjData(m)
    corners = None
    names = ("left_foot_collision", "right_foot_collision")
    if mods.get("box"):
        _md_pose(m, d)
        corners, place = [], []
        for nm in names:
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            b = m.geom_bodyid[g]
            Rb, pb = d.xmat[b].reshape(3, 3), d.xpos[b]
            lo, hi = w.min(0), w.max(0)
            hx, hy = (hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2
            if mods["box"] is not True:
                hx, hy = mods["box"]
            c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] + 0.001])
            sg = [x for x in spec.worldbody.find_all("geom") if x.name == nm][0]
            sg.type = mujoco.mjtGeom.mjGEOM_BOX
            sg.meshname = ""
            sg.size = [hx, hy, 0.001]
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, Rb.T.flatten())
            place.append((nm, Rb.T @ (c - pb), q, (hx, hy)))
            corners.append(np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-0.001, 0.001)]))
        m = spec.compile()
        # set on the compiled model: in the spec a geom's pos and quat are relative to its frame
        for nm, pos, q, (hx, hy) in place:
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
            m.geom_pos[g], m.geom_quat[g] = pos, q
            m.geom_size[g] = (hx, hy, 0.001)    # the compiler fits a size from the mesh over what the spec sets
            m.geom_rbound[g] = float(np.sqrt(hx ** 2 + hy ** 2 + 1e-6))
            m.geom_aabb[g] = (0, 0, 0, hx, hy, 0.001)
        d = mujoco.MjData(m)
    m.opt.timestep = 0.005
    _md_pose(m, d)
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    legs = set()
    for sd in ("left", "right"):
        b0 = m.jnt_bodyid[jid(f"{sd}_hip_yaw")]
        for b in range(1, m.nbody):
            x = b
            while x > 0:
                if x == b0:
                    legs.add(b)
                    break
                x = m.body_parentid[x]
    trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
    upper = [b for b in range(1, m.nbody) if b not in legs and m.body_rootid[b] == m.body_rootid[trunk] and m.body_mass[b] > 0]
    if mods.get("torque_hr"):
        m.actuator_forcerange[[1, 10]] *= mods["torque_hr"]
    if mods.get("torque_all"):
        m.actuator_forcerange[[0, 1, 2, 3, 4, 9, 10, 11, 12, 13]] *= mods["torque_all"]
    if mods.get("widen"):
        for sd, sign in (("left", 1.0), ("right", -1.0)):
            b = m.jnt_bodyid[jid(f"{sd}_hip_pitch")]
            Rp = d.xmat[m.body_parentid[b]].reshape(3, 3)
            m.body_pos[b] += Rp.T @ np.array([0.0, sign * mods["widen"], 0.0])
    if mods.get("com_down"):
        for b in upper:
            m.body_ipos[b] += d.xmat[b].reshape(3, 3).T @ np.array([0.0, 0.0, -mods["com_down"]])
    if mods.get("inertia"):
        for b in upper:
            m.body_inertia[b] *= mods["inertia"]
    if any(k in mods for k in ("widen", "com_down", "inertia")):
        mujoco.mj_setConst(m, d)
    return m, mujoco.MjData(m), corners


def run_md(pol, cmd, damp=0.0, delay=5, rdamp=0.0, mods=None):
    import mujoco
    import onnxruntime as ort
    m, d, corners = md_model(mods or {})
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(REPO / f"models/microduck_policies/{pol}.onnx"), so)
    iname, oname = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    qadr = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in range(m.nu)]
    vadr = [int(m.jnt_dofadr[m.actuator_trnid[i, 0]]) for i in range(m.nu)]
    trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
    gyro = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")]
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("left_foot_collision", "right_foot_collision")]
    verts = []
    for i, g in enumerate(feet):
        if corners is not None:
            verts.append(corners[i])
            continue
        mid = m.geom_dataid[g]
        verts.append(m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].copy())
    fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
    a0 = m.jnt_qposadr[fj]
    _md_pose(m, d)
    d.ctrl[:] = DEFAULT_POSE
    if (mods or {}).get("widen"):
        # the feet moved out with the thighs: start with the soles on the floor
        pass
    leg = list(range(5)) + list(range(9, 14))
    B = Body(m, d, "md", trunk, trunk, [[(g, verts[i])] for i, g in enumerate(feet)], [m.geom_bodyid[g] for g in feet],
             [qadr[i] for i in leg], [vadr[i] for i in leg], [1, 10])
    geom_foot = {int(g): k for k, g in enumerate(feet)}
    c_vec = np.zeros(13, dtype=np.float32)
    c_vec[0] = cmd
    last = np.zeros(14, dtype=np.float32)
    queue = [DEFAULT_POSE.copy() for _ in range(delay)]
    target = DEFAULT_POSE.copy()
    damp_c = damp * B.mass / TAU["md"]
    rk = rdamp * I_ALL["md"] / TAU["md"]

    def grav(q):
        w, xyz = q[0], q[1:4]
        v = np.array([0, 0, -1.0])
        t = np.cross(xyz, v) * 2
        return v - w * t + np.cross(xyz, t)

    rows = []
    fell = False
    mdr = MdReward(B, DEFAULT_POSE[leg], cmd)
    R_m, n_ss = {}, 0
    for k in range(int(T / m.opt.timestep)):
        if k % 4 == 3 and d.time > 0:
            F_, _c = forces(B, d, geom_foot, floor)
            rm = mdr.step(d, last, F_[:, 2] > 0)
            if d.time >= T0:
                add_rew(R_m, rm)
                n_ss += 1
        if k % 4 == 0:
            obs = np.concatenate([d.sensordata[gyro:gyro + 3], grav(d.xquat[trunk]), d.qpos[qadr] - DEFAULT_POSE, d.qvel[vadr], last, c_vec]).astype(np.float32)
            act = sess.run([oname], {iname: obs[None]})[0][0].astype(np.float32)
            last = act.copy()
            target = DEFAULT_POSE + act
        queue.append(target)
        d.ctrl[:] = queue.pop(0)
        if damp or rdamp:
            mujoco.mj_subtreeVel(m, d)
            Rt = d.xmat[trunk].reshape(3, 3)
            yt = Rt[:, 1] * np.array([1.0, 1.0, 0.0])
            yt = yt / np.linalg.norm(yt)
            d.xfrc_applied[trunk, :3] = -damp_c * float(d.subtree_linvel[trunk] @ yt) * yt
            if rdamp:
                xt = Rt[:, 0]
                d.xfrc_applied[trunk, 3:6] = -rk * float(d.cvel[trunk][:3] @ xt) * xt
        mujoco.mj_step(m, d)
        q = d.xquat[trunk]
        if np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1))) > 40:
            fell = True
            break
        if d.time >= T0:
            f = feat(B, d)
            F, cop = forces(B, d, geom_foot, floor)
            f["F"], f["cop"], f["phase"] = F, cop, 0.0
            f["hr_tau"] = d.actuator_force[[1, 10]].copy()
            mujoco.mj_subtreeVel(m, d)
            f["v"], f["L"] = d.subtree_linvel[B.root].copy(), d.subtree_angmom[B.root].copy()
            rows.append(f)
    if fell or len(rows) < 500:
        return dict(fell=True, cmd=cmd)
    out = analyze(B, stack(rows), m.opt.timestep, "md", cmd)
    out["rew_md"] = {k: v / max(n_ss, 1) for k, v in R_m.items()}
    return out


def analyze(B, S, dt, who, cmd):
    out, rows, ev = summary(S, B, dt, who, False)
    out["cmd"] = cmd
    out["rows"] = rows
    out["bal"] = balance_rows(B, S, ev, dt, who) if ev else []
    for key in ("cop_edge", "lin", "rest", "r", "push_lat", "v_off", "v_land", "hr_tau"):
        out["b_" + key] = med(out["bal"], key) if out["bal"] else float("nan")
    out["tilt_st_med"] = med(rows, "tilt_st") if rows else float("nan")
    out["locked_contact"] = locked(S, u_from_lifts(ev, len(S["com_lat"])), dt) if ev else {}
    if who == "ours":
        out["locked_clock"] = locked(S, S["phase"], dt)
        cl = clock_swings(S["phase"])
        out["clock_rows"] = swing_rows(B, S, cl, dt, who, lift_at="clock")
    return out


def run_real(name, t0, t1, offset=IMU_OFFSET):
    import mujoco
    import pandas as pd
    from fit_biped_servo import trunk_quat
    env, _, B, leg = ours_env(*FT1)
    df = pd.read_csv(REPO / f"runs/biped_real/{name}.csv")
    names = [env.model.actuator(i).name for i in range(env.model.nu)]
    Qall = np.radians(np.stack([df["q_" + n] for n in names], 1))
    roll, pitch = np.radians(df.roll_deg.to_numpy() - offset[0]), np.radians(df.pitch_deg.to_numpy() - offset[1])
    d = mujoco.MjData(env.model)
    t = df.t.to_numpy()
    rows = []
    for i in range(len(df)):
        d.qpos[:] = env.model.qpos0
        d.qpos[env.qa] = Qall[i]
        d.qpos[0:3] = (0, 0, 1.0)
        d.qpos[3:7] = trunk_quat(roll[i], pitch[i])
        mujoco.mj_kinematics(env.model, d)
        mujoco.mj_comPos(env.model, d)
        f = feat(B, d)
        f["phase"] = float(df.phase.iloc[i])
        rows.append(f)
    S = stack(rows)
    ev = [e for e in clock_swings(S["phase"]) if t0 <= t[e[1]] and t[e[2]] < t1]
    r = swing_rows(B, S, ev, 0.02, "ours", lift_at="clock")
    w = (t >= t0) & (t < t1)
    amp = lambda x: float((np.percentile(x, 95) - np.percentile(x, 5)) / 2)
    Sw = {k: v[w] for k, v in S.items()}
    return dict(name=name, rows=r, locked_clock=locked(Sw, Sw["phase"], 0.02), com_amp=1000 * amp(S["com_lat"][w]), pel_amp=1000 * amp(S["pel_lat"][w]))


def run(j):
    kind, args, kw = j[1], j[2], j[3]
    fn = {"ours": run_ours, "md": run_md, "real": run_real}[kind]
    return j[0], fn(*args, **kw)


def med(rows, key, foot=None):
    x = [r[key] for r in rows if foot is None or r["foot"] == foot]
    return float(np.nanmedian(x)) if x else float("nan")


def print_base(res):
    keys = [("swings", None), ("lift", "world peak mm"), ("lift_rel", "world rise from lift-off"), ("frame_rel", " joints only rise"), ("tilt_term", " stance-sole tilt term"),
            ("d_sw_sag", "  swing leg pitch+knee+ankle"), ("d_sw_roll", "  swing hip roll"), ("d_sw_yaw", "  swing hip yaw"), ("d_st_roll", "  stance hip roll"), ("d_st_sag", "  stance leg sagittal"), ("d_st_yaw", "  stance hip yaw"),
            ("sh_total", "leg shorten total mm"), ("sh_before", " before lift-off"), ("sh_after", " after lift-off"), ("hip_rise", "swing hip rise mm"),
            ("kn_total", "knee to peak deg"), ("kn_before", " before lift-off"),
            ("tilt_st", "stance sole tilt to swing, peak deg"), ("tilt_st_mean", " mean in swing"), ("trunk_st", "trunk lean to stance, peak deg"), ("trunk_dps", " change lift-off to peak"),
            ("com_edge_lo", "CoM past inner edge, lift-off mm"), ("com_edge_pk", " peak"), ("com_edge_end", " landing"), ("com_travel", "CoM travel to stance mm"), ("v_lo", "CoM speed to stance, lift-off m/s"), ("v_end", " at landing"), ("air", "swing s"),
            ("rise0", "FROM CLOCK START: world rise"), ("frame0", " joints only"), ("tilt0", " stance-sole tilt term"), ("d0_sw_sag", "  swing pitch+knee+ankle"), ("d0_sw_roll", "  swing hip roll"), ("d0_sw_yaw", "  swing hip yaw"), ("d0_st_roll", "  stance hip roll"), ("d0_st_sag", "  stance sagittal"), ("d0_st_yaw", "  stance yaw"),
            ("com_left", "CoM left of mid at peak mm"), ("com_left_mid", " mean over swing"), ("v_start", "CoM speed to stance at window start")]
    groups = {}
    for lab, r in res:
        groups.setdefault(lab, []).append(r)
    labels = list(groups)
    cols = []
    for lab in labels:
        ok = [r for r in groups[lab] if not r.get("fell")]
        kinds = ["rows"] if "real" in lab else ["clock_rows", "rows"] if lab.startswith("ours") else ["rows"]
        for kd in kinds:
            rows = [x for r in ok for x in r.get(kd, [])]
            if "real" in lab:
                for f in (0, 1):
                    cols.append((f"{lab} {'LR'[f]}", [x for x in rows if x["foot"] == f]))
            else:
                cols.append((f"{lab} {'clock' if kd == 'clock_rows' else 'contact'}", rows))
    print("\nPhase-locked side motion: amplitude, phase of peak to the LEFT (cycles; left swing is clock 0-0.4, so the right answer peaks near 0.7), mean")
    for lab in labels:
        ok = [r for r in groups[lab] if not r.get("fell")]
        for lk in ("locked_clock", "locked_contact"):
            L = [r[lk] for r in ok if r.get(lk)]
            if not L:
                continue
            txt = "  ".join(f"{n} {np.median([x[n][0] for x in L]):5.1f} @{np.median([x[n][1] for x in L]):.2f} ({np.median([x[n][2] for x in L]):+5.1f})" for n in L[0])
            print(f"{lab:24s} {lk[7:]:8s} {txt}")
    print()
    print(" " * 38 + " ".join(f"{c[0][:14]:>14s}" for c in cols))
    for key, name in keys:
        if key == "swings":
            print(f"{'swings':38s}" + " ".join(f"{len(c[1]):14d}" for c in cols))
            continue
        print(f"{name:38s}" + " ".join(f"{med(c[1], key):14.2f}" for c in cols))
    print("\nJoint range over a swing (median, deg): swing yaw/roll/pitch/knee/ankle | stance yaw/roll/pitch/knee/ankle, and sum")
    for name, rows in cols:
        if not rows:
            continue
        a, b = np.median([r["r_sw"] for r in rows], axis=0), np.median([r["r_st"] for r in rows], axis=0)
        print(f"{name:26s} " + " ".join(f"{x:5.1f}" for x in a) + " | " + " ".join(f"{x:5.1f}" for x in b) + f"  sum {a.sum() + b.sum():5.1f}  lift/sum {med(rows, 'lift') / (a.sum() + b.sum()):.3f} mm/deg")
    print("\nSim, single support: CoM-CoP towards the swing side mm = linear + angular; CoP vs inner edge; push before lift-off (foot about to lift, -170..-30 ms)")
    print("Checks (sim): dv vs impulse/m (m/s); angular term from moment vs from dL/dt (mm); dL over the window, L ptp (1e-3 kg m2/s)")
    for lab in labels:
        bal = [x for r in groups[lab] if not r.get("fell") for x in r.get("bal", [])]
        if bal:
            print(f"{lab:26s} dv {med(bal, 'dv'):+.3f} impulse/m {med(bal, 'imp_over_m'):+.3f}  ang {med(bal, 'rest'):+.1f} vs dL/dt {med(bal, 'rest_L'):+.1f}  dL {1e3 * med(bal, 'dL'):+.2f} ptp {1e3 * med(bal, 'L_amp'):.2f}  true v lift-off {med(bal, 'v_off'):+.3f} landing {med(bal, 'v_land'):+.3f}")
    print(f"{'':26s}   r    lin    ang   cop_edge  Fz/mg  push_lat/mg push_z/mg  leg ext mm  load -40/-20 ms  hipR tau  double%  CoM amp  pelvis amp")
    for lab in labels:
        ok = [r for r in groups[lab] if not r.get("fell")]
        bal = [x for r in ok for x in r.get("bal", [])]
        if not bal:
            print(f"{lab:26s}  CoM amp {np.median([r['com_amp'] for r in ok]):.1f} pelvis amp {np.median([r['pel_amp'] for r in ok]):.1f}")
            continue
        print(f"{lab:26s} {med(bal, 'r'):5.1f} {med(bal, 'lin'):5.1f} {med(bal, 'rest'):5.1f}  {med(bal, 'cop_edge'):6.1f}   {med(bal, 'Fz'):.2f}   {med(bal, 'push_lat'):6.3f}   {med(bal, 'push_z'):6.2f}   {med(bal, 'ext'):6.1f}    {med(bal, 'load40'):.2f}/{med(bal, 'load20'):.2f}   {med(bal, 'hr_tau'):.3f}   "
              f"{100 * np.median([r['double'] for r in ok]):4.0f}   {np.median([r['com_amp'] for r in ok]):5.1f}  {np.median([r['pel_amp'] for r in ok]):5.1f}")


def print_table(res, title):
    groups = {}
    for lab, r in res:
        groups.setdefault(lab, []).append(r)
    print(title)
    print(f"{'condition':32s} fell  Hz    air ms  double%  lift mm  rise(joints/tilt)  v off/land m/s   trunk  sole tilt  edge pk  CoP margin mm  r=lin+ang mm    push/mg  knee")
    for lab, R in groups.items():
        ok = [r for r in R if not r.get("fell")]
        fell = sum(bool(r.get("fell")) for r in R)
        if not ok or not all("air" in r for r in ok):
            print(f"{lab:32s} {fell}/{len(R)}")
            continue
        g = lambda k: float(np.nanmedian([r[k] for r in ok]))
        print(f"{lab:32s} {fell}/{len(R):<2d} {g('hz'):.2f}  {1000 * g('air'):5.0f}   {100 * g('double'):4.0f}    {g('lift'):5.1f}    {g('frame_rel'):5.1f}/{g('tilt_term'):5.1f}    {g('b_v_off'):+.3f}/{g('b_v_land'):+.3f}   {g('trunk_st'):5.1f}   {g('tilt_st_med'):+5.1f}    {g('com_edge_pk'):5.1f}   {-g('b_cop_edge'):5.1f}     {g('b_r'):5.1f}={g('b_lin'):5.1f}+{g('b_rest'):5.1f}   {g('b_push_lat'):.3f}  {g('kn_total'):5.1f}  hipR {g('b_hr_tau'):.3f}")


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]
    C = (0.05, 0.10, 0.15)
    PH = (0.0, 0.33, 0.66)
    jobs = []
    if mode == "base":
        jobs += [("real 23:15 cmd .05", "real", ("20261106-231523", 2.0, 8.0), {}), ("real 23:21 cmd .10", "real", ("20261106-232105", 1.0, 2.5), {})]
        for c in C:
            for p in PH:
                jobs.append(("ours ft1", "ours", (c, p), {}))
        for c in (0.15, 0.2, 0.3):
            jobs.append(("md velstand", "md", ("velstand", c), {}))
            jobs.append(("md alpha", "md", ("alpha_walking", c), {}))
    elif mode == "damp":
        for a in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
            for c in C:
                for p in PH:
                    jobs.append((f"ours damp {a}", "ours", (c, p), dict(damp=a)))
            for c in (0.15, 0.2, 0.3):
                for pol in ("velstand", "alpha_walking"):
                    jobs.append((f"md {pol[:5]} damp {a}", "md", (pol, c), dict(damp=a)))
    elif mode == "rdamp":
        for a in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            for c in C:
                for p in PH:
                    jobs.append((f"ours roll damp {a}", "ours", (c, p), dict(rdamp=a)))
            for c in (0.15, 0.2, 0.3):
                for pol in ("velstand", "alpha_walking"):
                    jobs.append((f"md {pol[:5]} roll damp {a}", "md", (pol, c), dict(rdamp=a)))
    elif mode == "sole":
        for dlt in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
            for c in C:
                for p in PH:
                    jobs.append((f"sole inner -{dlt:.0f} mm", "ours", (c, p), dict(sole_in=dlt / 1000)))
    elif mode == "inertia":
        for k in (1.5, 2.0, 3.0, 4.0):
            for c in C:
                for p in PH:
                    jobs.append((f"upper inertia x{k}", "ours", (c, p), dict(inertia=k)))
    elif mode == "reward":
        for lab, kw in (("ft1", {}), ("ft1 hip ref x0.75", dict(gait_over=dict(hip_roll=0.075))), ("ft1 hip ref x0.5", dict(gait_over=dict(hip_roll=0.05))),
                        ("ft1 hip ref x0.25", dict(gait_over=dict(hip_roll=0.025))), ("ft1 hip ref 0", dict(gait_over=dict(hip_roll=0.0))), ("ft1 hip ref -x0.5", dict(gait_over=dict(hip_roll=-0.05))),
                        ("ft1 ff 3 @.875", dict(ff=(3.0, 0.875))), ("ft1 ff 6 @.875", dict(ff=(6.0, 0.875))), ("ft1 ff 6 @0", dict(ff=(6.0, 0.0))), ("ft1 ff 6 @.375", dict(ff=(6.0, 0.375))),
                        ("ft1 roll damp 8", dict(rdamp=8.0)), ("ft1 side damp 4", dict(damp=4.0))):
            for c in C:
                for p in PH:
                    jobs.append((lab, "ours", (c, p), kw))
        for lab, kw in (("md base", {}), ("md side damp 1", dict(damp=1.0)), ("md side damp 4", dict(damp=4.0)), ("md roll damp 8", dict(rdamp=8.0))):
            for c in (0.15, 0.2, 0.3):
                for pol in ("velstand", "alpha_walking"):
                    jobs.append((lab, "md", (pol, c), kw))
    elif mode == "mdbody":
        V = (("md base", {}), ("md hip roll torque x0.55", dict(torque_hr=0.55)), ("md hip roll torque x0.35", dict(torque_hr=0.35)), ("md hip roll torque x0.2", dict(torque_hr=0.2)),
             ("md all leg torque x0.35", dict(torque_all=0.35)), ("md all leg torque x0.2", dict(torque_all=0.2)),
             ("md feet out 4 mm", dict(widen=0.004)), ("md feet out 8 mm", dict(widen=0.008)), ("md box sole same size", dict(box=True)), ("md box 54x33 mm", dict(box=(0.027, 0.0166))),
             ("md trunk CoM down 15", dict(com_down=0.015)), ("md trunk CoM down 30", dict(com_down=0.030)), ("md upper inertia x0.5", dict(inertia=0.5)),
             ("md feet out 8 + box 54x33", dict(widen=0.008, box=(0.027, 0.0166))), ("md out 8+box+torque .35", dict(widen=0.008, box=(0.027, 0.0166), torque_hr=0.35)))
        for lab, mods in V:
            for c in (0.15, 0.2, 0.3):
                for pol in ("velstand", "alpha_walking"):
                    jobs.append((lab, "md", (pol, c), dict(mods=mods)))
    elif mode == "pump":
        for A in (0.05, 0.10, 0.15):
            for i in range(8):
                for c in (0.05, 0.10):
                    for p in (0.0, 0.5):
                        jobs.append((f"pump {A} ph {i / 8:.3f}", "ours", (c, p), dict(pump=(A, i / 8))))
    elif mode == "ff":
        for A in (3.0, 6.0):
            for i in range(8):
                for c in (0.05, 0.10):
                    for p in (0.0, 0.5):
                        jobs.append((f"ff {A} deg ph {i / 8:.3f}", "ours", (c, p), dict(ff=(A, i / 8))))
    with ProcessPoolExecutor(10) as ex:
        res = list(ex.map(run, jobs, chunksize=1))
    Path(out).write_text(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    if mode == "base":
        print_base(res)
    elif mode == "reward":
        print_table(res, mode)
        groups = {}
        for lab, r in res:
            groups.setdefault(lab, []).append(r)
        O = ("contact", "vx", "vy", "heading", "yaw_rate", "action_rate", "slip", "alive", "air_time", "swing_peak", "swing_lift", "upright", "pose", "body_ang_vel")
        M = ("lin", "ang", "upright", "pose", "ang_vel", "ang_mom", "action", "air", "clear", "swing_h", "slip")
        print("Trunk rates, rms rad/s roll / pitch / yaw; side speed rms m/s")
        for lab, R in groups.items():
            ok = [r for r in R if r.get("rew_md")]
            if ok:
                g = lambda k: float(np.sqrt(np.median([r["rew_md"].get(k, 0.0) for r in ok])))
                print(f"{lab:24s} {g('wx2'):.2f} / {g('wy2'):.2f} / {g('wz2'):.2f}   vy {g('vy2'):.3f}")
        print("\nOUR reward per step, t > 3 s, ft1's weights")
        print(f"{'':24s}" + "".join(f"{x[:7]:>8s}" for x in O) + "   total")
        for lab, R in groups.items():
            ok = [r for r in R if r.get("rew_ours")]
            if ok:
                vals = [float(np.median([r["rew_ours"].get(k, 0.0) for r in ok])) for k in O]
                print(f"{lab:24s}" + "".join(f"{v:8.3f}" for v in vals) + f"  {sum(vals):6.2f}  falls {sum(bool(r.get('fell')) for r in R)}/{len(R)}")
        print("\nMICRODUCK's reward per step, t > 3 s")
        print(f"{'':24s}" + "".join(f"{x[:7]:>8s}" for x in M) + "   total")
        for lab, R in groups.items():
            ok = [r for r in R if r.get("rew_md")]
            if ok:
                vals = [float(np.median([r["rew_md"].get(k, 0.0) for r in ok])) for k in M]
                print(f"{lab:24s}" + "".join(f"{v:8.3f}" for v in vals) + f"  {sum(vals):6.2f}  falls {sum(bool(r.get('fell')) for r in R)}/{len(R)}")
    else:
        print_table(res, mode)
