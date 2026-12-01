# 结构：STL 与说明

机器人在 Fusion 360 里设计，这里提供打印用的 STL（单位 mm），以及从 Fusion 导出仿真模型的脚本。

```
mechanical/
├── stl/
│   ├── robot/       机器人本体打印件
│   ├── sole-mold/   脚底硅胶套的浇注模具
│   └── bam-bench/   EM-2030 舵机辨识（BAM）台架，不装在机器人上
└── fusion/OstrBotExport/   Fusion 360 脚本：把装配体导出成 MJCF（见文末）
```

## 1. 打印建议

- 材料：PLA。仿真模型按 PLA 实心密度 1.24 g/cm³ 估算打印件质量，再按整机实测 463 g 修正。
- 层高 0.12–0.2 mm；受力件（髋、膝、踝、L 件）建议 4 层壁、较高填充，越硬越好：实测发现编码器看不到的结构弹性是摔倒的主因之一。
- 舵盘、舵机座的孔位按 EM-2030 设计，首件打印后先试装一个舵机。
- 具体的填充率、支撑方向：TODO（欢迎补充）。

## 2. 机器人本体（`stl/robot/`）

左右按**机器人自身的左右**。带 `left-` / `right-` 的是镜像件，各打 1 个；没有分左右的件按下表数量打。外形尺寸是 STL 包围盒（mm），用于核对文件。

### 躯干

| 文件 | 作用 | 数量 | 尺寸 (mm) |
| --- | --- | ---: | --- |
| `Base-link.stl` | 躯干主体：装两侧髋 yaw 舵机、电池和电路 | 1 | 48 × 55 × 37 |
| `base-link-xiao.stl` | 躯干小件，与 Base-link 配合 | 1 | 12 × 5 × 31 |
| `shell.stl` | 躯干外壳 | 1 | 70 × 102 × 93 |
| `base-link-shell.stl` | 躯干外壳（2026-12-01 新增） | 1 | 80 × 86 × 96 |

### 腿（每条腿 5 个舵机：髋 yaw → 髋 roll → 髋 pitch → 膝 → 踝）

| 文件 | 作用 | 数量 | 尺寸 (mm) |
| --- | --- | ---: | --- |
| `left-hip-yaw.stl` / `right-hip-yaw.stl` | 髋 yaw 连杆，装髋 roll 舵机 | 各 1 | 37 × 17 × 23 |
| `left-hip-roll.stl` / `right-hip-roll.stl` | 髋 roll 的 L 件（2026-11-19 加固版：两侧支撑，另一侧加从动轴） | 各 1 | 27 × 12 × 33 |
| `left-hip-pitch.stl` / `right-hip-pitch.stl` | 大腿，装髋 pitch 和膝舵机 | 各 1 | 50 × 38 × 24 |
| `left-hip-pitch-up.stl` / `right-hip-pitch-up.stl` | 大腿盖板 | 各 1 | 29 × 17 × 4 |
| `left-knee.stl` | 小腿（膝），CAD 里右腿用的是同一个零件 | **2** | 55 × 17 × 26 |
| `left-ankle.stl` / `right-ankle.stl` | 脚掌 + 踝舵机座，外面套硅胶套 | 各 1 | 29 × 54 × 40 |

### 颈和头（5 个舵机：颈 pitch、上颈、头 yaw、头 roll、嘴）

| 文件 | 作用 | 数量 | 尺寸 (mm) |
| --- | --- | ---: | --- |
| `neck-back.stl` | 颈部后件 | 1 | 61 × 16 × 24 |
| `neck-up.stl` | 上颈 | 1 | 64 × 17 × 23 |
| `neck-head-yaw.stl` | 颈到头 yaw 的连接件 | 1 | 21 × 12 × 31 |
| `head-yaw.stl` | 头 yaw 支架 | 1 | 32 × 19 × 23 |
| `head-up.stl` / `head-bottom.stl` | 头部上下件 | 各 1 | 31 × 19 × 24 |
| `head-back.stl` | 头部后件 | 1 | 79 × 50 × 20 |
| `head-shell.stl` | 头部外壳（2026-12-01 新增） | 1 | 75 × 99 × 39 |
| `mouth-up.stl` / `mouth-bottom.stl` | 上嘴 / 下嘴 | 各 1 | 83 × 59 × 19 / 76 × 35 × 34 |

### 舵机座（通用件）

| 文件 | 作用 | 数量 | 尺寸 (mm) |
| --- | --- | ---: | --- |
| `servo-back.stl` | 舵机后座（2026-11-19 更新，配合髋部加固） | TODO（按 CAD 约 10） | 31 × 16 × 24 |
| `servo_up.stl` | 舵机上盖 | TODO（按 CAD 约 6） | 32 × 17 × 23 |

> 舵机座数量是按 CAD 装配树估的，装配前请对照 `MJCF/robot-v14/robot-v14.xml` 里 `servo-back` / `servo-up` 的出现次数核对。

仿真模型 `models/robot_v14_*` 来自 11-19 加固**之前**的 CAD 导出；加固只改了髋 roll 的支撑方式，对质量和关节位置影响很小，训练里用结构弹簧范围覆盖。

**2026-12-01 更新的打印件**：`Base-link`、`left-/right-hip-yaw`、`head-back`、`mouth-up`、`mouth-bottom`，新增 `base-link-shell`、`head-shell`。新的头和外壳比 `models/robot_v14_*` 里的更重（颈俯仰轴承载约 125 g：称重 97.9 g 加颈部连杆的 CAD 值 27.6 g；v14 实测 98.8 g）。仓库里的仿真模型和策略 `w1@2899` 仍是按 v14 的头训练的，没有在新头上验证过；我们在新头上试过的 v14 策略会摔倒，按新件打印需要重新导出模型并重训。

## 3. 脚底硅胶套模具（`stl/sole-mold/`）

| 文件 | 作用 | 数量 |
| --- | --- | ---: |
| `sole-mold-bottom.stl` | 模具下壳 | 1 |
| `sole-mold-up.stl` | 模具上壳 | 1 |

浇注液体硅胶，脱模后套在脚掌（`*-ankle.stl`）上。硅胶套提供摩擦，不提供吸附；仿真里鞋底按实测的硅胶垫建模（`models/robot_v14_*`）。硅胶硬度、两只脚是否共用模具：TODO。

## 4. BAM 辨识台架（`stl/bam-bench/`，可选）

用于给 EM-2030 做 [BAM](https://github.com/Rhoban/bam) 执行器辨识，不复刻也能直接用仓库里的训练模型。流程见 [docs/bam/bench-guide.md](../docs/bam/bench-guide.md)，脚本在 `scripts/bam_bench/`。

| 文件 | 作用 | 数量 |
| --- | --- | ---: |
| `bam-jia.stl` | 舵机夹持支架（舵机输出轴水平） | 1 |
| `bam-bang.stl` | 摆臂，170 mm，三个配重杯（Ø32，距轴 50/100/150 mm） | 1 |
| `bam-tao1.stl` / `bam-tao2.stl` | 砝码护套（100 g / 50 g 砝码放进杯里时用） | 各 1 |

## 5. 改 CAD 之后：导出仿真模型

1. 在 Fusion 360 里装上 `fusion/OstrBotExport`（脚本与插件 → 添加），在主设计上运行。它只读设计：隐藏的东西不导出，顶层组件就是连杆，只用根组件里的关节。输出 `MJCF/<名字>/<名字>.xml` 和网格。
2. `python scripts/build_biped_from_cad.py` 把导出转成训练模型（`models/robot_v14_*`），参数见脚本 `--help`。
3. 关节名、零位、限位改了的话，训练配置 `configs/robot_v14_md_p8000.yaml` 和 `scripts/md_ft/v14_robot.py` 里的默认姿态要一起改，再重新训练。

Fusion 源文件（.f3d）目前不在仓库里。
