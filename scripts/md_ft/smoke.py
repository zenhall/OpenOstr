#!/usr/bin/env python3
"""The fine-tuning env in a few envs on the CPU: dimensions, joint order, delays, and what each reward term pays for the
warm-started policy against doing nothing and against a shuffle. Run it before renting anything.

    <mjlab python> scripts/md_ft/smoke.py --onnx models/microduck_policies/alpha_walking.onnx --envs 32 --steps 300
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--init", help="a model_N.pt to run instead of the ONNX")
    p.add_argument("--plant", default="measured", choices=("measured", "fit"))
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--device", default="cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu")
    a = p.parse_args()

    import numpy as np
    import torch
    import mjlab_microduck.tasks  # noqa: F401  (microduck's patches)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    import v14_env
    import warm_start

    cfg = v14_env.make_v14_env_cfg(plant=a.plant)
    cfg.scene.num_envs = a.envs
    env = ManagerBasedRlEnv(cfg=cfg, device=a.device)
    robot = env.scene["robot"]
    term = env.action_manager.get_term("joint_pos")
    print("joints in the entity:", robot.joint_names)
    print("action order:", term.target_names if hasattr(term, "target_names") else term._target_names)
    print("default pose:", robot.data.default_joint_pos[0].cpu().numpy().round(3))
    print("actuators:", [(type(x).__name__, x.target_names if hasattr(x, "target_names") else x._target_names, x.cfg.delay_min_lag, x.cfg.delay_max_lag) for x in robot.actuators])
    wrapped = RslRlVecEnvWrapper(env)
    obs = wrapped.get_observations().to(a.device)
    print("obs dims:", {k: tuple(v.shape) for k, v in obs.items()}, "action dim", wrapped.num_actions)
    assert obs["actor"].shape[1] == 42 and wrapped.num_actions == 11
    print("actor terms:", env.observation_manager.active_terms["actor"], env.observation_manager.group_obs_term_dim["actor"])
    print("critic terms:", env.observation_manager.active_terms["critic"], env.observation_manager.group_obs_term_dim["critic"])
    if a.init:
        sd = torch.load(a.init, map_location="cpu", weights_only=False)["actor_state_dict"]
        arrays = {k: v.numpy() for k, v in sd.items()}
    else:
        arrays = warm_start.actor_arrays(Path(a.onnx))
    mean = torch.as_tensor(arrays["obs_normalizer._mean"], dtype=torch.float32, device=a.device)
    std = torch.as_tensor(arrays["obs_normalizer._std"], dtype=torch.float32, device=a.device)

    weights = [torch.as_tensor(arrays[f"mlp.{k}.weight"], dtype=torch.float32, device=a.device) for k in (0, 2, 4, 6)]
    biases = [torch.as_tensor(arrays[f"mlp.{k}.bias"], dtype=torch.float32, device=a.device) for k in (0, 2, 4, 6)]

    def warm(o):
        x = (o - mean) / (std + warm_start.EPS)
        for w, b in zip(weights[:3], biases[:3]):
            x = torch.nn.functional.elu(x @ w.T + b)
        return x @ weights[3].T + biases[3]

    policies = {"warm-started": warm, "warm + noise 0.1": lambda o: warm(o) + 0.1 * torch.randn(a.envs, 11, device=a.device),
                "do nothing": lambda o: torch.zeros(a.envs, 11, device=a.device)}
    for name, pi in policies.items():
        wrapped.reset()
        obs = wrapped.get_observations().to(a.device)
        total = {}
        dones_n = 0
        ep_steps = 0
        lens = []
        for _ in range(a.steps):
            obs, rew, dones, extras = wrapped.step(pi(obs["actor"]))
            obs = obs.to(a.device)
            dones_n += int(dones.sum())
            ep_steps += a.envs
            for k, s in env.reward_manager._step_reward.items() if isinstance(env.reward_manager._step_reward, dict) else []:
                total[k] = total.get(k, 0.0) + float(s.mean())
        terms = env.reward_manager.active_terms
        step_r = env.reward_manager._step_reward
        print(f"\n{name}: {dones_n} resets in {ep_steps} env-steps; NaN in obs {bool(torch.isnan(obs['actor']).any())}; "
              f"last step per-term mean/step*dt: " + " ".join(f"{t} {float(step_r[:, i].mean()):+.2f}" for i, t in enumerate(terms)))
        print("episode sums so far (mean per second):", {t: round(float(env.reward_manager._episode_sums[t].mean()) / max(a.steps * env.step_dt, 1e-6), 3) for t in terms})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
