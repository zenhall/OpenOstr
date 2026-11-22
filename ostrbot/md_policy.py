"""A policy fine-tuned from microduck's (scripts/md_ft), on the robot's side: no reference, no clock.

Observation (42), as microduck's without its head: trunk rate (3), gravity in the trunk (3), q - default (11), joint speed (11),
last action (11), command vx, vy, wz (3). Joint speed is the difference of the last two encoder readings over their time step,
what training gives it too (scripts/md_ft/v14_env.py joint_vel_encoder). Target = default + action, unfiltered; the firmware clamps
to the joint limits. The network and its normalizer come from policy_<iter>.npz (scripts/md_ft/export_md.py), plain numpy: no
stable_baselines3, torch or onnx at run time.

Separate from ostrbot/walk_policy.py, which is untouched and keeps running the reference-gait policies.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OBS_DIM = 42
EPS = 0.01         # rsl_rl's EmpiricalNormalization: (x - mean) / (std + eps)


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.exp(np.minimum(x, 0.0)) - 1.0)


class MdPolicy:
    def __init__(self, path: Path):
        d = np.load(path)
        self.meta = json.loads(str(d["meta"]))
        self.mean = d["obs_normalizer._mean"].ravel()
        self.std = d["obs_normalizer._std"].ravel()
        self.layers = [(d[f"mlp.{k}.weight"], d[f"mlp.{k}.bias"]) for k in (0, 2, 4, 6)]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = (np.asarray(obs, dtype=np.float64) - self.mean) / (self.std + EPS)
        for w, b in self.layers[:-1]:
            x = _elu(w @ x + b)
        w, b = self.layers[-1]
        return w @ x + b


class MdController:
    """obs in, joint targets out, the same every step in simulation and on the robot."""

    def __init__(self, path: Path, policy=None):
        self.policy = policy if policy is not None else MdPolicy(path)
        meta = self.policy.meta
        self.names = list(meta["joints"])
        self.default = np.asarray(meta["default_pose"], dtype=np.float64)
        self.scale = float(meta["action_scale"])
        self.dt = float(meta["control_dt"])
        self.servo = meta.get("servo", {})
        self.nu = len(self.names)
        self.last_action = np.zeros(self.nu)
        self.q_prev: np.ndarray | None = None
        self.target = self.default.copy()

    def start_pose(self) -> np.ndarray:
        return self.default.copy()

    def reset(self, q_meas) -> None:
        self.last_action = np.zeros(self.nu)
        self.q_prev = np.asarray(q_meas, dtype=np.float64).copy()
        self.target = self.default.copy()

    def observation(self, gravity, gyro, q_meas, dt: float, cmd) -> np.ndarray:
        q = np.asarray(q_meas, dtype=np.float64)
        qd = np.zeros(self.nu) if self.q_prev is None or dt <= 0.0 else (q - self.q_prev) / dt
        self.q_prev = q.copy()
        return np.concatenate([gyro, gravity, q - self.default, qd, self.last_action, cmd]).astype(np.float64)

    def step(self, gravity, gyro, q_meas, dt: float, cmd):
        """One control step. cmd: vx, vy (m/s), wz (rad/s). Returns (joint targets, action, observation)."""
        obs = self.observation(gravity, gyro, q_meas, dt, cmd)
        a = np.asarray(self.policy(obs), dtype=np.float64)
        self.last_action = a
        self.target = self.default + self.scale * a
        return self.target.copy(), a, obs
