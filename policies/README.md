# 策略

| 文件 | 内容 |
| --- | --- |
| `v17_ws_ff35n3/policy_7699.npz` | **新头（v17）的行走策略**，板端固件的 A。`ws@7699` 的权重，默认姿态改成脚前移 3.5°、颈前倾 3°。实机（2026-12-11，自制主控板）：指令 0.15 m/s 走 5 次，3 次走满 5 s，2 次向后倒，前进 2.5–4.2 cm/s |
| `v16_qb1/policy_1599.npz` | 趴地起身，板端固件的 B。v16 上训练；实机 2026-12-01 起身 6 次成功 5 次 |
| `v16_c1/policy_1499.npz` | 从站立趴下，板端固件的 C。v16 上训练 |
| `md_v14_w1/policy_2899.npz` | **w1@2899**，旧头（v14）的行走策略，在新头上会摔（纯 numpy：MLP 权重 + 观测归一化 + 元数据） |
| `md_v14_w1/model_2899.pt` | 同一策略的 rsl_rl 检查点（含 critic 和优化器），用于 `train_md.py --resume / --init` 继续训练 |
| `md_v14_w1/meta.json` | 训练这一段的命令行参数 |

三个新头策略没有带训练检查点（`.pt`），不能直接 `--resume`。

训练配置：P 8000 / D 600 / acc 0 / dec 0，控制周期 20 ms；CPU 评估环境 v17 是 `configs/robot_v17_md_p8000.yaml`，v14 是 `configs/robot_v14_md_p8000.yaml`。
来历（5 段微调，起点是 microduck 的 `alpha_walking.onnx`）见 [docs/05-training.md §5.5](../docs/05-training.md#55-从-microduck-一路训到-w1完整链路)。

许可证：Apache-2.0（从 Pollen Robotics 的 Apache-2.0 权重微调而来，见 [NOTICE.md](../NOTICE.md)）。
