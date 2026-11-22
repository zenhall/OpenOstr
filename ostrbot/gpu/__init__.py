"""The walking env on an NVIDIA GPU (MuJoCo Warp): thousands of robots per step.

ostrbot/gpu/walk_env.py is BipedRefWalkEnv (ostrbot/walk_env.py) written for a
batch of worlds; ostrbot/gpu/vec_env.py hands it to stable-baselines3, so
scripts/gpu/train_biped_walk_gpu.py writes the same run layout as the CPU
training and WalkController runs its policies unchanged.

Needs `mujoco-warp` (and a newer `mujoco` than the CPU env's 3.2.7); install it
only where the GPU training runs (docs/11-cloud-training.md).
"""
