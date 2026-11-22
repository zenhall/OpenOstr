# 5. 训练（本地）

不训练也能复刻：仓库带了训练好的 `policies/md_v14_w1/policy_2899.npz`。改了结构、舵机或想继续改进时再看这一章。

## 5.1 方法

- 环境和 PPO 来自 [microduck_rl](https://github.com/pollen-robotics/microduck_rl)（mjlab + rsl_rl，MuJoCo Warp 并行仿真）。
- 起点是 microduck 官方的 `alpha_walking.onnx`：把它的权重迁到我们的机器人上接着训（`scripts/md_ft/warm_start.py`）。先冻结 actor 只训 critic 60 轮，避免随机 critic 毁掉迁过来的步态。
- 机器人模型换成 `scripts/md_ft/v14_robot.py`：`models/robot_v14_flat` + 按实测拟合的 EM-2030（P 8000 / D 600，含齿隙、死区、10 位编码器）+ 编码器看不到的结构弹簧 + 实测质量与重心。这些参数都在 `configs/robot_v14_md_p8000.yaml`（`--plant measured`）。
- 控制方式照搬 microduck：默认蹲姿 + 动作 × 1 rad，不滤波，没有参考步态和时钟；指令 vx、vy、wz。
- 域随机化：延迟、摩擦、质量、重心、舵机强弱、结构刚度（`--lateral-scale`、`--struct-scale`）、陀螺噪声、推力。

## 5.2 硬件需求

- **推荐**：Linux + NVIDIA GPU（作者用 RTX 4090 / A100），4096 个并行环境。4090 上单独跑约 3.7 万步/秒，一段 800 轮的微调大约几十分钟到一小时。
- **macOS / CPU**：只能跑冒烟测试（几十个环境、几轮），确认环境能用。

## 5.3 冒烟测试

装好训练环境（[01-software-setup.md §1.2](01-software-setup.md#12-训练环境可选)）后：

```bash
.venv-train/bin/python scripts/md_ft/train_md.py smoke --onnx models/microduck_policies/alpha_walking.onnx --envs 32 --iterations 3 --critic-warmup 1 --device cpu --out /tmp/md_smoke
```

## 5.4 从 w1 继续训（最常用）

适合：你的机器人和作者的基本一样，想换随机化范围或奖励权重继续训。`--resume` 接着 w1 的优化器状态、课程和迭代编号：

```bash
.venv-train/bin/python scripts/md_ft/train_md.py my_w1_ft --resume policies/md_v14_w1/model_2899.pt --plant measured --air-min 0.08 --air-weight 8 --lin-var 0.05 --entropy 0.002 --lateral-scale 0.4 1.4 --delay 0.02 0.05 --iterations 800
```

结构改动较大时用 `--init`（只拿权重，课程从头开始）代替 `--resume`。检查点写在 `runs/md_v14/<tag>/model_<N>.pt`，每 100 轮一个。

查看训练进度：用 TensorBoard 看 `runs/md_v14/`；或者训练时把输出 `| tee runs/md_v14/my_w1_ft.log` 存下来，再按迭代列出奖励、腾空时间等关键项：

```bash
.venv-train/bin/tensorboard --logdir runs/md_v14
```

```bash
.venv-train/bin/python scripts/md_ft/progress.py runs/md_v14/my_w1_ft.log --every 50
```

## 5.5 从 microduck 一路训到 w1（完整链路）

w1 是 5 段微调接起来的，每段从上一段的某个检查点继续。下面是每段实际用的参数（来自各段的 `meta.json`）。代码在这期间有改动，照着跑能得到同类的策略，但不保证逐位复现 w1。

| 段 | 起点 | 关键参数 | 结束 |
| --- | --- | --- | --- |
| p3 | `alpha_walking.onnx` | `--plant fit --iterations 1000 --air-weight 5` | 用 p3@300 |
| p5 | `--resume p3/model_300.pt` | `--plant fit --iterations 700 --air-weight 8` | p5@999 |
| m1 | `--resume p5/model_999.pt` | `--plant measured --iterations 700` | m1@1698 |
| s2 | `--resume m1/model_1698.pt` | `--plant measured --iterations 800` | 用 s2@2100 |
| **w1** | `--resume s2/model_2100.pt` | `--plant measured --lateral-scale 0.4 1.4 --delay 0.02 0.05 --iterations 800` | **w1@2899** |

每段共同的参数：`--envs 4096 --entropy 0.002 --air-min 0.08 --lin-var 0.05 --ang-var 0.5 --seed 42`（p3 的 `--air-weight` 是 5，其余是 8）。例如第一段：

```bash
.venv-train/bin/python scripts/md_ft/train_md.py md_v14_p3 --onnx models/microduck_policies/alpha_walking.onnx --plant fit --iterations 1000 --entropy 0.002 --air-min 0.08 --air-weight 5 --lin-var 0.05
```

`--plant fit` 是早期只按悬空数据拟合的舵机模型；`measured` 加上了地面辨识出的结构弹簧、齿隙和编码器量化，是现在的默认值。

## 5.6 导出与评估

导出成上机用的 `policy_<N>.npz`（纯 numpy，带观测归一化）：

```bash
.venv-train/bin/python scripts/md_ft/export_md.py runs/md_v14/my_w1_ft/model_3600.pt
```

在 CPU 环境（2 ms 物理步长、按关节拟合的舵机，和训练环境不同）里评估，用主机环境：

```bash
python scripts/md_ft/eval_md.py runs/md_v14/my_w1_ft/policy_3600.npz walk real stand --jobs 8
```

- `walk`：各种指令下摔倒数、速度、腾空时间、抬脚高度；
- `real`：复现真机的条件（重量、摩擦、齿隙、结构弹簧）下 30 s 能撑多久；
- `stand`：零速度站立，加延迟、改舵机刚度、改结构刚度时会不会自激振荡。

w1 的 `walk` 结果供对照：0.1–0.3 m/s 指令 0/3 摔倒，抬脚 15–25 mm，腾空约 220 ms。

然后照 [04-run-robot.md](04-run-robot.md) 先 `--sim`、再悬空、再落地。板端运行还要重新生成权重头文件（[03-firmware.md §3.3](03-firmware.md#33-板端固件)）。
