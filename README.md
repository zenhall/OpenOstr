# OpenOstr

<table>
  <tr>
    <td align="center" width="50%"><img src="docs/images/ostrbot.jpg" alt="OstrBot 实物" width="360"><br>实物</td>
    <td align="center" width="50%"><img src="docs/images/ostrbot-sim.jpg" alt="OstrBot 仿真模型" width="360"><br>MuJoCo 仿真</td>
  </tr>
</table>

**百元级强化学习双足小鸭子。** 一台约 443 g、15 个关节的双足机器人：9 g 级 EM-2030 总线舵机、ESP32-S3 主控、LSM6DSV16X IMU，行走策略在仿真里用强化学习训练，可以由电脑拉线控制，也可以直接在 ESP32 上推理。

参照 [microduck](https://github.com/pollen-robotics/microduck) 的思路，但把成本砍到最低：

- **舵机**：保留总线（装配简单、走线干净），砍掉力矩。靠结构减重，用 3 kg·cm 级的 9 g 总线舵机带动整机。
- **主控**：只跑步态网络不需要 Linux 板，一块 ESP32-S3 就够（int8/fp16 量化，单次推理约 7.5 ms）。
- **训练**：从 microduck 官方的走路策略出发微调到这台机器人上；仿真里的舵机模型按实测（含齿隙、死区、编码器分辨率和编码器看不到的结构弹性）拟合。

软件、固件、训练代码、电路、BOM 和 STL 全部开源，欢迎一起复刻、一起改进。

## 参数

| | |
| --- | --- |
| 关节 | 15：每腿 5（髋 yaw / roll / pitch、膝、踝），颈 2，头 2，嘴 1；策略驱动 11 个（两腿 + 颈俯仰） |
| 重量 | 443 g（自制主控板，含 2S 1000 mAh 电池）；模块拼接加躯干外壳时 515 g |
| 舵机 | EM-2030 × 15，7.4 V，TTL 总线 1 Mbps，P 8000 / D 600 |
| 控制 | 50 Hz，输入 IMU + 关节角 + 上一帧动作 + 速度指令，输出关节目标 |
| 策略 | `policies/v17_ws_ff35n3/policy_7699.npz`（行走）；板端固件里另有趴地起身和趴下两个策略 |

## 复刻步骤

| 步骤 | 做什么 | 文档 |
| --- | --- | --- |
| 0 | 采购 | [hardware/README.md](hardware/README.md)（BOM、引脚、供电；躯干电路可选模块拼接或[自制主控板](hardware/controller-board/README.md)） |
| 1 | 打印结构件、浇注脚底硅胶套 | [mechanical/README.md](mechanical/README.md) |
| 2 | 装软件环境 | [docs/01-software-setup.md](docs/01-software-setup.md) |
| 3 | 逐个写舵机 ID、装配、标定方向和零位、标定 IMU | [docs/02-assembly-calibration.md](docs/02-assembly-calibration.md) |
| 4 | 接线、烧固件 | [hardware/wiring.svg](hardware/wiring.svg)、[docs/03-firmware.md](docs/03-firmware.md) |
| 5 | 仿真预演 → 悬空 → 落地 → 无线 | [docs/04-run-robot.md](docs/04-run-robot.md) |
| 6 | （可选）本地训练自己的策略 | [docs/05-training.md](docs/05-training.md) |

最快的体验（不需要硬件）：

```bash
bash scripts/setup_host.sh
```

```bash
.venv/bin/python scripts/run_md.py --sim walk --policy policies/v17_ws_ff35n3/policy_7699.npz --vx 0.15 --seconds 8 --yes --start-after 0
```

![系统接线图](hardware/wiring.svg)

## 目录

```
OpenOstr/
├── firmware/          ESP32-S3 固件（PlatformIO）：拉线 biped、板端 biped_onboard
├── ostrbot/           Python 包：串口协议、EM-2030、仿真环境、策略推理、标定
├── scripts/
│   ├── run_md.py              上机 / --sim 预演（策略在电脑上跑）
│   ├── run_biped.py           monitor、IMU 标定、舵机辨识
│   ├── biped_servo_setup.py   舵机 ID、方向、零位标定（带 3D 视图）
│   ├── export_md_*.py         板端权重与标定头文件导出、板端日志导出
│   ├── md_ft/                 训练（mjlab）、导出、评估
│   ├── bam_bench/             EM-2030 的 BAM 辨识台架（可选）
│   └── setup_*.sh             环境安装
├── configs/           标定、仿真中的舵机与结构参数（robot_v17_md_p8000.yaml 是训练用的实测模型）
├── models/            MuJoCo 模型（robot_v17_flat 训练用，robot_v13 标定用；v14、v16 是旧版）
├── MJCF/              Fusion 360 原始导出（标定工具和模型生成脚本用）
├── policies/          训练好的策略：v17_ws_ff35n3（行走）、v16_qb1（起身）、v16_c1（趴下）；md_v14_w1 是旧头的
├── hardware/          BOM、引脚、接线图；controller-board/ 是自制主控板的原理图和 layout
├── mechanical/        STL、硅胶模具、BAM 台架、Fusion 导出脚本
├── docs/              复刻文档
└── tests/             Python 测试；固件测试在 firmware/test/native
```

## 许可证

- 代码：MIT（[LICENSE](LICENSE)）
- 硬件与结构（STL、电路、BOM、模型）：CC BY-NC-SA 4.0（[LICENSE-HARDWARE.md](LICENSE-HARDWARE.md)）
- 策略 `policies/`：从 microduck 的 Apache-2.0 权重微调而来，按 Apache-2.0 发布

详见 [NOTICE.md](NOTICE.md)。

## 致谢

- [Pollen Robotics](https://www.pollen-robotics.com/) 的 microduck / [microduck_rl](https://github.com/pollen-robotics/microduck_rl) / [microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies)：训练配方和起点策略
- [mjlab](https://github.com/mujocolab/mjlab)、[rsl_rl](https://github.com/leggedrobotics/rsl_rl)、[MuJoCo](https://github.com/google-deepmind/mujoco)
- [BAM（better-actuator-models）](https://github.com/Rhoban/bam)：舵机辨识
