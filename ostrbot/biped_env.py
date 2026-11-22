"""Leg-only MicroDuck on SC0043 servos: a plain forward-walking task.

The question this env exists to answer is whether 8 (or 10) SC0043s can carry the
MicroDuck legs through a walking gait, so it logs actuator torque every physics
step and the evaluation reports saturation against the configured limit. The
task is deliberately simple (MicroDuck-style velocity tracking plus a phase
clock for the stepping pattern), not a port of MicroDuck's full recipe.
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "biped_sc0043.yaml"

FEET = ("left_foot_collision", "right_foot_collision")
FOOT_SITES = ("left_foot", "right_foot")


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


class BipedWalkEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, config: dict | None = None, torque_limit: float | None = None,
                 randomize: bool = True, render_mode: str | None = None, seed: int | None = None):
        self.cfg = config or load_config()
        self.model = mujoco.MjModel.from_xml_path(str(REPO / self.cfg["model_dir"] / "scene.xml"))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.nu = m.nu  # 8 or 10; actuators are left leg then right leg, same order per leg
        act = self.cfg["actuator"]
        self.torque_limit = float(torque_limit if torque_limit is not None else act["torque_limit"])
        m.actuator_forcerange[:] = [-self.torque_limit, self.torque_limit]
        self.nominal = {
            "kp": m.actuator_gainprm[:, 0].copy(),
            "mass": m.body_mass.copy(),
            "friction": m.geom_friction[:, 0].copy(),
        }
        self.randomize = randomize
        self.render_mode = render_mode
        self._renderer = None

        task = self.cfg["task"]
        self.n_sub = int(round(self.cfg["sim"]["control_period"] / m.opt.timestep))
        self.dt = self.n_sub * m.opt.timestep
        self.max_steps = int(task["episode_seconds"] / self.dt)
        self.action_scale = float(task["action_scale"])
        self.period = float(task["gait_period"])
        self.swing_h = float(task["swing_height"])
        self.obs_delay = int(task["obs_delay_steps"])
        # Reward terms added after the first two runs; the defaults reproduce those runs.
        rw = self.cfg.get("reward", {})
        self.torque_ref = float(rw.get("torque_ref") or self.torque_limit)
        self.w_height = float(rw.get("height", 200.0))
        self.w_pose = float(rw.get("pose", 0.0))
        self.pose_w = np.tile(rw.get("pose_joint_weights", [1.0] * (self.nu // 2)), 2)
        if len(self.pose_w) != self.nu:
            raise ValueError(f"pose_joint_weights needs {self.nu // 2} entries (one per leg joint)")
        self.w_sym = float(rw.get("symmetry", 0.0))
        self.w_rate = float(rw.get("action_rate", 0.02))
        self.w_contact = float(rw.get("contact", 0.4))
        self.w_swing = float(rw.get("swing", 0.6))
        self.w_qvel = float(rw.get("joint_vel", 0.0))
        # World-frame tracking along the reset heading (x) plus a heading penalty;
        # heading-frame tracking (earlier runs) is satisfied by walking in circles.
        self.world_vel = bool(rw.get("world_frame_velocity", False))
        self.w_heading = float(rw.get("heading", 0.0))
        # Stepping terms (v4 shuffled at ~5.8Hz with feet sliding, ignoring the 1.67Hz clock).
        self.w_air = float(rw.get("air_time", 0.0))
        self.air_target = float(rw.get("air_time_target", 0.25))
        self.w_swing_contact = float(rw.get("swing_contact", 0.0))
        self.w_slip = float(rw.get("foot_slip", 0.0))
        # Clip the per-step sum at 0 so ending the episode early never pays
        # (legged_gym's only_positive_rewards); the fall penalty is applied after.
        self.only_positive = bool(rw.get("only_positive", False))
        # First-order low-pass on the commanded offset; 1.0 = unfiltered (earlier runs).
        self.alpha = float(task.get("action_filter_alpha", 1.0))
        self.half = int(round(self.period / 2 / self.dt))
        if self.w_sym and abs(self.half * self.dt - self.period / 2) > 1e-6:
            raise ValueError("symmetry reward needs gait_period/2 to be a whole number of control periods")

        key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "STAND")
        self.key_qpos = m.key_qpos[key].copy()
        self.default = m.key_ctrl[key].copy()
        self.jnt_lo = m.jnt_range[1:, 0] * 0.95
        self.jnt_hi = m.jnt_range[1:, 1] * 0.95
        self.foot_geoms = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FEET]
        self.foot_sites = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in FOOT_SITES]
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.gyro_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]

        # Standing foot-site height, so foot clearance is measured from the floor.
        mujoco.mj_resetDataKeyframe(m, self.data, key)
        for _ in range(500):
            mujoco.mj_step(m, self.data)
        self.foot_z0 = float(np.mean([self.data.site_xpos[s][2] for s in self.foot_sites]))
        self.stand_z = float(self.data.qpos[2])
        self.key_qpos[2] = self.stand_z + 0.002

        nobs = 3 + 3 + 3 * self.nu + 1 + 2
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (nobs,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.nu,), np.float32)
        self.rng = np.random.default_rng(seed)
        self.last_torque = np.zeros((self.n_sub, self.nu))

    # ------------------------------------------------------------------ helpers
    def _gravity_body(self) -> np.ndarray:
        R = self.data.xmat[1].reshape(3, 3)
        return R.T @ np.array([0.0, 0.0, -1.0])

    def _contacts(self) -> np.ndarray:
        c = np.zeros(2)
        d = self.data
        for i in range(d.ncon):
            g = (d.contact[i].geom1, d.contact[i].geom2)
            if self.floor in g:
                for k, fg in enumerate(self.foot_geoms):
                    if fg in g:
                        c[k] = 1.0
        return c

    def _proprio(self) -> np.ndarray:
        d = self.data
        return np.concatenate([
            self._gravity_body(),
            d.sensordata[self.gyro_adr:self.gyro_adr + 3] * 0.25,
            d.qpos[7:] - self.default,
            d.qvel[6:] * 0.05,
        ])

    def _obs(self) -> np.ndarray:
        p = self._delay_buf[0]
        ph = 2 * np.pi * self.phase
        return np.concatenate([p, self.cmd_action, [self.cmd * 5.0], [np.sin(ph), np.cos(ph)]]).astype(np.float32)

    # ---------------------------------------------------------------------- API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        if self.randomize:
            m.actuator_gainprm[:, 0] = self.nominal["kp"] * self.rng.uniform(0.8, 1.2)
            m.actuator_biasprm[:, 1] = -m.actuator_gainprm[:, 0]
            m.body_mass[:] = self.nominal["mass"] * self.rng.uniform(0.9, 1.1, m.nbody)
            m.geom_friction[:, 0] = self.nominal["friction"] * self.rng.uniform(0.6, 1.25)
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.key_qpos
        if self.randomize:
            d.qpos[7:] += self.rng.uniform(-0.05, 0.05, self.nu)
        d.ctrl[:] = self.default
        mujoco.mj_forward(m, d)
        lo, hi = self.cfg["task"]["cmd_vx"]
        self.cmd = float(self.rng.uniform(lo, hi)) if (options or {}).get("cmd") is None else float(options["cmd"])
        self.phase = float(self.rng.uniform()) if self.randomize else 0.0
        self.prev_action = np.zeros(self.nu)
        self.cmd_action = np.zeros(self.nu)
        self.air_time = np.zeros(2)
        self.last_contact = np.ones(2)
        self.steps = 0
        p = self._proprio()
        self._delay_buf = [p] * (self.obs_delay + 1)
        self._q_hist = [d.qpos[7:] - self.default] * self.half
        return self._obs(), {}

    def step(self, action):
        m, d = self.model, self.data
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self.cmd_action = self.alpha * a + (1.0 - self.alpha) * self.cmd_action
        d.ctrl[:] = np.clip(self.default + self.action_scale * self.cmd_action, self.jnt_lo, self.jnt_hi)
        for k in range(self.n_sub):
            mujoco.mj_step(m, d)
            self.last_torque[k] = d.actuator_force
        self.steps += 1
        self.phase = (self.phase + self.dt / self.period) % 1.0

        # Heading-frame velocity.
        R = d.xmat[1].reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        vx = c * d.qvel[0] + s * d.qvel[1]
        vy = -s * d.qvel[0] + c * d.qvel[1]
        wz = d.qvel[5]
        if self.world_vel:
            vx, vy = d.qvel[0], d.qvel[1]
        g = self._gravity_body()
        contact = self._contacts()
        foot_h = np.array([d.site_xpos[s_][2] for s_ in self.foot_sites]) - self.foot_z0
        foot_v = np.zeros(2)
        v6 = np.zeros(6)
        for k, s_ in enumerate(self.foot_sites):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, s_, v6, 0)
            foot_v[k] = np.hypot(v6[3], v6[4])
        # Air time, credited once per touchdown (legged_gym style).
        touchdown = (contact > 0) & (self.last_contact == 0)
        air_reward = float(np.sum((self.air_time - self.air_target) * touchdown))
        self.air_time = np.where(contact > 0, 0.0, self.air_time + self.dt)
        self.last_contact = contact

        # Phase clock: left stance in [0, 0.5), right stance in [0.5, 1).
        stance = np.array([self.phase < 0.5, self.phase >= 0.5], dtype=float)
        swing_frac = (self.phase % 0.5) / 0.5
        h_ref = self.swing_h * np.sin(np.pi * swing_frac)
        swing = 1.0 - stance
        tau = self.last_torque
        dq = d.qpos[7:] - self.default
        # Mirror of the pose half a gait period ago: swap legs, flip sign (STAND is L = -R).
        h = self.nu // 2
        mirror = -np.concatenate([self._q_hist[0][h:], self._q_hist[0][:h]])
        self._q_hist.append(dq)
        self._q_hist.pop(0)
        r = {
            "vx": 2.0 * np.exp(-((vx - self.cmd) ** 2) / 0.05**2),
            "vy_wz": 0.5 * np.exp(-(vy**2) / 0.05**2 - (wz**2) / 0.3**2),
            "heading": -self.w_heading * float(yaw**2),
            "upright": -4.0 * float(g[0] ** 2 + g[1] ** 2),
            "height": -self.w_height * (d.qpos[2] - self.stand_z) ** 2,
            "pose": -self.w_pose * float(np.sum(self.pose_w * dq**2)),
            "symmetry": -self.w_sym * float(np.sum((dq - mirror) ** 2)),
            "contact": self.w_contact * float(np.sum(contact == stance)) / 2,
            "swing_h": self.w_swing * float(np.sum(swing * np.exp(-((foot_h - h_ref) ** 2) / 0.005**2))),
            "air_time": self.w_air * air_reward,
            "swing_contact": -self.w_swing_contact * float(np.sum((1.0 - stance) * contact)),
            "foot_slip": -self.w_slip * float(np.sum(contact * foot_v)),
            "action_rate": -self.w_rate * float(np.sum((a - self.prev_action) ** 2)),
            "joint_vel": -self.w_qvel * float(np.sum(d.qvel[6:] ** 2)),
            "torque": -0.1 * float(np.mean((tau / self.torque_ref) ** 2)),
            "alive": 0.5,
        }
        reward = float(sum(r.values()))
        if self.only_positive:
            reward = max(reward, 0.0)
        reward *= self.dt / 0.02
        self.prev_action = a

        self._delay_buf.append(self._proprio())
        self._delay_buf.pop(0)
        fell = d.qpos[2] < self.stand_z - 0.04 or g[2] > -0.7
        terminated = bool(fell)
        truncated = self.steps >= self.max_steps
        if terminated:
            reward -= 10.0
        info = {"vx": vx, "yaw": yaw, "tau": tau.copy(), "qvel": d.qvel[6:].copy(), "contact": contact,
                "fell": terminated, "rew": r}
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
            self._cam = mujoco.MjvCamera()
            self._cam.distance, self._cam.elevation, self._cam.azimuth = 0.55, -15, 120
        self._cam.lookat[:] = self.data.qpos[:3] - [0, 0, 0.04]
        self._renderer.update_scene(self.data, self._cam)
        return self._renderer.render()
