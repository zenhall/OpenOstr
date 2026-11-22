"""A trained walking policy, packaged for anything that is not the training env.

`Policy` is the network plus the observation normaliser SB3's VecNormalize
learned during training. `WalkController` adds what the env does around it --
the gait table, the observation layout, the residual action mapping, the gait
clock -- built from the run's own config snapshot (runs/biped_walk/<tag>/
meta.json), never from configs/, so a policy always runs with the reference
and scales it was trained with.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import mujoco
import numpy as np

from ostrbot.gait import GaitParams, ReferenceGait
from ostrbot.walk_obs import HeadingEstimator, WalkObservation, clock_holds, default_pose, is_free, make_action

REPO = Path(__file__).resolve().parents[1]


class Policy:
    def __init__(self, run: Path, which: str = "final"):
        from stable_baselines3 import PPO  # heavy import, only when a policy is used

        run = Path(run)
        # `which` is "final" or a checkpoint step count.
        if which == "final":
            model_path, vn_path = run / "final", run / "vecnormalize.pkl"
        else:
            model_path = run / "ckpt" / f"rl_model_{which}_steps"
            vn_path = run / "ckpt" / f"rl_model_vecnormalize_{which}_steps.pkl"
        self.model = PPO.load(model_path, device="cpu")
        vn = pickle.loads(vn_path.read_bytes())
        self.mean, self.var, self.clip, self.eps = vn.obs_rms.mean, vn.obs_rms.var, vn.clip_obs, vn.epsilon

    def __call__(self, obs):
        o = np.clip((obs - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        return self.model.predict(o, deterministic=True)[0]


def load_run_config(run: Path) -> dict:
    return json.loads((Path(run) / "meta.json").read_text())["config"]


class WalkController:
    """obs in, joint targets out, exactly as BipedRefWalkEnv.step() does it."""

    def __init__(self, run: Path, which: str = "final", policy=None):
        self.cfg = cfg = load_run_config(run)
        if cfg.get("env") != "ref_walk":
            raise ValueError(f"{run} is not a reference-gait walking run")
        self.policy = policy if policy is not None else Policy(run, which)
        scene = REPO / cfg["model_dir"] / "scene.xml"
        m = mujoco.MjModel.from_xml_path(str(scene))
        self.names = [m.actuator(i).name for i in range(m.nu)]
        self.lo = m.jnt_range[1:, 0] * 0.95
        self.hi = m.jnt_range[1:, 1] * 0.95
        self.gait = ReferenceGait(scene, GaitParams.from_config(cfg["gait"]))
        self.period = self.gait.p.period
        self.dt = float(cfg["sim"]["control_period"])
        task = cfg["task"]
        self.free = is_free(task)
        self.obs_map = WalkObservation(default_pose(self.gait, task), heading=task.get("heading_obs", False),
                                       tilt_tau=task.get("tilt_obs_tau", 0.0), clock=task.get("clock_obs", True))
        self.heading_est = HeadingEstimator()
        self.act_map = make_action(self.gait, task, self.lo, self.hi)
        # The firmware slews the targets anyway; slewing them here too keeps the logged
        # targets the ones the servos get, and the same as the env's.
        self.target_rate = float(task.get("target_rate_limit", 0.0))
        # task.stand_clock: hold: the gait phase stops while the command is 0, as in the env
        self.hold_clock = clock_holds(task)
        self.target = self.start_pose()
        self.nu = len(self.names)
        self.last_action = np.zeros(self.nu)
        self.phase = 0.0

    def start_pose(self) -> np.ndarray:
        """Phase 0 at zero speed: both feet down, the left one about to lift (the crouch
        pose for a no-reference policy)."""
        return self.gait.crouch.copy() if self.free else self.gait.joints(0.0, 0.0)

    def reset(self, q_meas, phase: float = 0.0, heading: float = 0.0) -> None:
        """`heading`: how far the robot is off the heading it should hold, rad."""
        self.obs_map.reset(q_meas)
        self.heading_est.reset(heading)
        self.act_map.reset()
        self.last_action = np.zeros(self.nu)
        self.phase = float(phase)
        self.target = self.start_pose()

    def step(self, gravity, gyro, q_meas, dt: float, cmd: float):
        """One control step. Returns (joint targets, raw action, observation)."""
        heading = self.heading_est.update(gravity, gyro, dt)
        obs = self.obs_map(gravity, gyro, q_meas, dt, self.last_action, cmd, self.phase, heading)
        a = np.clip(np.asarray(self.policy(obs), dtype=np.float64), -1.0, 1.0)
        if self.hold_clock and cmd == 0.0:
            next_phase = self.phase
        else:
            next_phase = (self.phase + dt / self.period) % 1.0
        target = self.act_map(a, next_phase, cmd)
        if self.target_rate > 0.0:
            target = np.clip(target, self.target - self.target_rate * dt, self.target + self.target_rate * dt)
        self.target = target
        self.last_action = a
        self.phase = next_phase
        return target, a, obs
