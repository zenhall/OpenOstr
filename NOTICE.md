# 许可证与第三方说明

| 内容 | 许可证 |
| --- | --- |
| 代码：`firmware/`、`ostrbot/`、`scripts/`、`tests/`、`configs/`、`mechanical/fusion/` | MIT（`LICENSE`） |
| 硬件与结构：`hardware/`、`mechanical/stl/`、`MJCF/`、`models/` | CC BY-NC-SA 4.0（`LICENSE-HARDWARE.md`） |
| 训练好的策略：`policies/` | Apache-2.0（见下） |

## 第三方

- **microduck / microduck_rl**（Pollen Robotics，Apache-2.0）：训练环境、奖励与 PPO 配方来自
  https://github.com/pollen-robotics/microduck_rl ，`scripts/setup_train.sh` 按固定提交克隆，不随本仓库分发。
- **microduck-policies**（Pollen Robotics，Apache-2.0）：`alpha_walking.onnx` 是本项目微调的起点，
  由 `scripts/setup_train.sh` 从 https://huggingface.co/pollen-robotics/microduck-policies 下载。
  `policies/md_v14_w1/` 是在它的权重上微调得到的衍生作品，按 Apache-2.0 发布，保留本说明。
- **mjlab**、**rsl_rl**、**MuJoCo / MuJoCo Warp**、**BAM（better-actuator-models, Rhoban）**：作为依赖安装，各自许可证见其项目。
