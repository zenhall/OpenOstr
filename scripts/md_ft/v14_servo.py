"""The EM-2030's own loop and its encoder in mjlab, as ostrbot.walk_env does them for the CPU env (configs/robot_v14_md_p8000.yaml).

On the robot (docs/results/2026-11-10-md-p5-servo-contact.md section 2.1) the servo reads one sensor, through its gears, on a 10-bit
grid (0.322 deg), and pushes PWM 2.48 %/deg on its own count error, nothing within a count of the goal. The host reads the same
sensor, so the policy's joint angles are those counts too. Here:
- reading(): the link's angle (servo joint + the gears' give, passive_<joint>_backlash) plus the encoder's offset, on the grid;
  the grid's phase is drawn per joint and episode (redraw_grid). Policy observation and servo loop both use it.
- V14Servo: an XML position actuator whose ctrl is set every physics step, after the command delay, so that kp x (ctrl - q) is
  kp x the count error: ctrl = q + e. Gains, force limits and their randomization stay the actuator's.
Only the "measured" plant uses this (v14_robot.make_robot_cfg); "fit" keeps mjlab's XmlActuator.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.xml_actuator import XmlActuator


def _state(asset) -> dict:
    """Per entity, built once: each joint's backlash joint (or itself, with a 0 mask) and the grid's phase per env and joint."""
    st = getattr(asset, "_v14_enc", None)
    if st is None:
        names = list(asset.joint_names)
        device = asset.data.joint_pos.device
        bl = torch.arange(len(names), device=device)
        has = torch.zeros(len(names), device=device)
        for i, n in enumerate(names):
            j = f"passive_{n}_backlash"
            if j in names:
                bl[i], has[i] = names.index(j), 1.0
        n_env = asset.data.joint_pos.shape[0]
        st = asset._v14_enc = {"bl": bl, "has": has, "grid": torch.rand(n_env, len(names), device=device)}
    return st


def link_pos(asset, ids, read_through: bool) -> torch.Tensor:
    q = asset.data.joint_pos[:, ids]
    if not read_through:
        return q
    st = _state(asset)
    return q + asset.data.joint_pos[:, st["bl"][ids]] * st["has"][ids]


def to_grid(x: torch.Tensor, asset, ids, cpr: float) -> torch.Tensor:
    """The nearest count, in radians. grid holds the phase as a fraction of a count."""
    g = _state(asset)["grid"][:, ids] / cpr
    return torch.round((x + g) * cpr) / cpr - g


def reading(asset, ids, cpr: float, read_through: bool, biased: bool = True) -> torch.Tensor:
    """What the encoder reports for joints ids (entity indices), radians."""
    x = link_pos(asset, ids, read_through)
    if biased and asset.data.encoder_bias.shape[1]:
        x = x + asset.data.encoder_bias[:, ids]
    return to_grid(x, asset, ids, cpr) if cpr > 0 else x


def redraw_grid(env, env_ids, asset_name: str = "robot") -> None:
    """Event (reset): a new phase of the 10-bit grid for every joint of these envs."""
    asset = env.scene[asset_name]
    st = _state(asset)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    st["grid"][env_ids] = torch.rand(len(env_ids), st["grid"].shape[1], device=st["grid"].device)


@dataclass(kw_only=True)
class V14ServoCfg(XmlActuatorCfg):
    counts_per_rad: float = 0.0     # 0: no grid
    dead_counts: int = 0
    read_through: bool = False

    def build(self, entity, target_ids, target_names) -> "V14Servo":
        return V14Servo(self, entity, target_ids, target_names)


class V14Servo(XmlActuator):
    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        target = super().compute(cmd)
        c = self.cfg
        ids = self.target_ids
        now = reading(self.entity, ids, c.counts_per_rad, c.read_through)
        if c.counts_per_rad > 0:
            e = to_grid(target, self.entity, ids, c.counts_per_rad) - now
            e = torch.where(torch.abs(e) * c.counts_per_rad <= c.dead_counts + 1e-3, torch.zeros_like(e), e)
        else:
            e = target - now
        return cmd.pos + e
