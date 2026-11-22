# 策略

| 文件 | 内容 |
| --- | --- |
| `md_v14_w1/policy_2899.npz` | **w1@2899**，推荐策略。上机、`--sim`、评估、板端导出都用它（纯 numpy：MLP 权重 + 观测归一化 + 元数据） |
| `md_v14_w1/model_2899.pt` | 同一策略的 rsl_rl 检查点（含 critic 和优化器），用于 `train_md.py --resume / --init` 继续训练 |
| `md_v14_w1/meta.json` | 训练这一段的命令行参数 |

训练配置：P 8000 / D 600 / acc 0 / dec 0，CPU 评估环境 `configs/robot_v14_md_p8000.yaml`，控制周期 20 ms。
来历（5 段微调，起点是 microduck 的 `alpha_walking.onnx`）见 [docs/05-training.md §5.5](../docs/05-training.md#55-从-microduck-一路训到-w1完整链路)。

许可证：Apache-2.0（从 Pollen Robotics 的 Apache-2.0 权重微调而来，见 [NOTICE.md](../NOTICE.md)）。
