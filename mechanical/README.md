# 结构：STL 与说明

机器人在 Fusion 360 里设计，这里提供打印用的 STL（单位 mm）、摆好盘的打印工程，以及从 Fusion 导出仿真模型的脚本。

```
mechanical/
├── print/           拓竹 A1 mini 的打印工程（3 盘，方向已摆好）和摆盘图
├── stl/
│   ├── robot/       机器人本体打印件（和仿真模型 models/robot_v17_flat 是同一版 CAD）
│   ├── sole-mold/   脚底硅胶套的浇注模具
│   └── bam-bench/   EM-2030 舵机辨识（BAM）台架，不装在机器人上
└── fusion/OstrBotExport/   Fusion 360 脚本：把装配体导出成 MJCF
```

## 1. 打印

### 1.1 打印工程和摆盘

[print/ostrbot-a1mini.3mf](print/ostrbot-a1mini.3mf) 是 Bambu Studio 的工程文件，按拓竹 A1 mini（热床 180 × 180 mm）分成 3 盘，机器人本体的打印件都已经摆好方向，打开就能切片。

![三盘摆放](print/plates-a1mini.png)

| 盘 | 名称 | 件数 | 内容 |
| ---: | --- | ---: | --- |
| 1 | Head | 3 | 头部外壳、上嘴、下嘴 |
| 2 | Other | 9 | 两只脚掌、颈和头的支架、躯干小件 |
| 3 | Leg | 16 | 躯干主体、电池壳、两条腿的连杆、4 个舵机后座 |

不在这 3 盘里的：脚底硅胶套模具（§3）、BAM 台架（§4）、可选的躯干外壳 `base-link-shell.stl`。

### 1.2 打印方向

**打印方向尽量和 3mf 里一致。** FDM 打印件层与层之间最弱，这些件大多是薄壁的 U 形支架和舵机座，3mf 里的方向让受力沿着层内走。换了方向，受力落到层间，零件会沿 Z 轴方向（层与层之间）断开。

用别的打印机或切片软件时，按下表摆。「朝上的轴」指 STL 自身坐标里背离热床的那根轴：STL 导入后默认是 +Z 朝上，−Z 就是翻个面，+X / ±Y 就是把那根轴转到朝上。「打印高度」用来核对摆对了没有。

| 盘 | 文件 | 数量 | 朝上的轴 | 打印高度 (mm) |
| ---: | --- | ---: | :---: | ---: |
| 1 | `head-shell.stl` | 1 | +Z | 38.5 |
| 1 | `mouth-bottom.stl` | 1 | −Z | 33.5 |
| 1 | `mouth-up.stl` | 1 | −Z | 19.2 |
| 2 | `left-ankle.stl` | 1 | +Y | 54.0 |
| 2 | `right-ankle.stl` | 1 | −Y | 54.0 |
| 2 | `head-back.stl` | 1 | +Z | 19.5 |
| 2 | `neck-back.stl` | 1 | +Z | 24.4 |
| 2 | `neck-up.stl` | 1 | −Z | 22.7 |
| 2 | `head-yaw.stl` | 1 | −Z | 22.7 |
| 2 | `head-bottom.stl` | 1 | +X | 30.5 |
| 2 | `neck-head-yaw.stl` | 1 | +Y | 11.6 |
| 2 | `base-link-xiao.stl` | 1 | +Y | 4.8 |
| 3 | `Base-link.stl` | 1 | −Z | 36.8 |
| 3 | `bat-shell.stl` | 1 | +Z | 56.2 |
| 3 | `left-hip-yaw.stl` / `right-hip-yaw.stl` | 各 1 | −Z | 22.7 |
| 3 | `left-hip-roll.stl` / `right-hip-roll.stl` | 各 1 | +Y | 11.6 |
| 3 | `left-hip-pitch.stl` | 1 | +Z | 23.5 |
| 3 | `right-hip-pitch.stl` | 1 | −Z | 23.5 |
| 3 | `left-hip-pitch-up.stl` / `right-hip-pitch-up.stl` | 各 1 | +Z | 4.0 |
| 3 | `left-knee.stl` | 2 | −Z | 25.7 |
| 3 | `servo-back.stl` | 4 | +X | 30.5 |

### 1.3 打印参数

3mf 里带的参数：

| 项 | 值 |
| --- | --- |
| 打印机 / 喷嘴 | 拓竹 A1 mini，0.4 mm |
| 材料 | PLA，喷嘴 220 °C |
| 热床 | 纹理 PEI 板，65 °C |
| 层高 | 0.2 mm（预设「0.20mm Standard」） |
| 墙 | 5 层 |
| 顶 / 底 | 5 层 / 3 层 |
| 填充 | 15 %，螺旋体（gyroid） |
| 支撑 | 开，普通（自动），阈值角 30° |

- 壁厚和填充会改变零件的重量和硬度。仓库里的策略按整机 443 g 训练，改了参数先称整机重量。
- 下面各表的「实心质量」是 STL 体积 × 1.24 g/cm³（PLA 实心密度），是打印质量的上限，用来估耗材和核对文件。3 盘的实心质量合计约 185 g（49 / 64 / 73 g），按 15 % 填充打出来比这个数轻。
- 舵盘、舵机座的孔位按 EM-2030 设计，第一件打出来先试装一个舵机。

## 2. 机器人本体（`stl/robot/`）

左右按**机器人自身的左右**。带 `left-` / `right-` 的是镜像件，各打 1 个；没有分左右的件按下表数量打。外形尺寸是 STL 包围盒（mm），用于核对文件。

### 躯干

| 文件 | 作用 | 数量 | 尺寸 (mm) | 实心质量 (g) |
| --- | --- | ---: | --- | ---: |
| `Base-link.stl` | 躯干主体：装两侧髋 yaw 舵机、电池和电路 | 1 | 48 × 55 × 37 | 16.2 |
| `base-link-xiao.stl` | 躯干小件，与 Base-link 配合 | 1 | 12 × 5 × 31 | 0.9 |
| `bat-shell.stl` | 电池壳（2026-12-10）。自制主控板的那台只装它，不装躯干外壳 | 1 | 39 × 32 × 56 | 5.3 |
| `base-link-shell.stl` | 躯干外壳，可选：模块拼接时用它罩住开发板和模块。实心 60 g，装上它整机 515 g（2026-12-05 称） | 0 或 1 | 80 × 86 × 96 | 60.3 |
| `shell.stl` | 旧版（v14）躯干外壳，**不用打**，留作参考 | 0 | 70 × 102 × 93 | 46.5 |

### 腿（每条腿 5 个舵机：髋 yaw → 髋 roll → 髋 pitch → 膝 → 踝）

| 文件 | 作用 | 数量 | 尺寸 (mm) | 实心质量 (g) |
| --- | --- | ---: | --- | ---: |
| `left-hip-yaw.stl` / `right-hip-yaw.stl` | 髋 yaw 连杆，装髋 roll 舵机 | 各 1 | 37 × 17 × 23 | 3.7 |
| `left-hip-roll.stl` / `right-hip-roll.stl` | 髋 roll 的 L 件（2026-11-19 加固版：两侧支撑，另一侧装 MR63ZZ 轴承） | 各 1 | 27 × 12 × 33 | 3.0 |
| `left-hip-pitch.stl` / `right-hip-pitch.stl` | 大腿，装髋 pitch 和膝舵机 | 各 1 | 50 × 38 × 24 | 8.8 |
| `left-hip-pitch-up.stl` / `right-hip-pitch-up.stl` | 大腿盖板 | 各 1 | 29 × 17 × 4 | 0.8 |
| `left-knee.stl` | 小腿（膝），CAD 里右腿用的是同一个零件 | **2** | 55 × 17 × 26 | 4.6 |
| `left-ankle.stl` / `right-ankle.stl` | 脚掌 + 踝舵机座，外面套硅胶套 | 各 1 | 29 × 54 × 40 | 17.6 |

### 颈和头（5 个舵机：颈 pitch、上颈、头 yaw、头 roll、嘴）

| 文件 | 作用 | 数量 | 尺寸 (mm) | 实心质量 (g) |
| --- | --- | ---: | --- | ---: |
| `neck-back.stl` | 颈部后件 | 1 | 61 × 16 × 24 | 4.6 |
| `neck-up.stl` | 上颈 | 1 | 64 × 17 × 23 | 5.0 |
| `neck-head-yaw.stl` | 颈到头 yaw 的连接件 | 1 | 21 × 12 × 31 | 1.9 |
| `head-yaw.stl` | 头 yaw 支架 | 1 | 32 × 19 × 23 | 2.4 |
| `head-bottom.stl` | 头部下件 | 1 | 31 × 19 × 24 | 2.7 |
| `head-back.stl` | 头部后件 | 1 | 79 × 50 × 20 | 11.0 |
| `head-shell.stl` | 头部外壳，1.5 mm 壁厚 | 1 | 75 × 99 × 39 | 21.9 |
| `mouth-up.stl` / `mouth-bottom.stl` | 上嘴 / 下嘴 | 各 1 | 83 × 59 × 19 / 76 × 35 × 34 | 8.1 / 18.9 |

### 舵机座（通用件）

| 文件 | 作用 | 数量 | 尺寸 (mm) | 实心质量 (g) |
| --- | --- | ---: | --- | ---: |
| `servo-back.stl` | 舵机后座（2026-11-19 更新，配合髋部加固） | 4 | 31 × 16 × 24 | 2.3 |

### 这一套对应哪个模型和策略

`stl/robot/` 和 `MJCF/robot-v17`（Fusion 导出）是同一版 CAD：`Base-link`、`bat-shell`、`head-shell`、`base-link-xiao` 的 STL 体积和导出网格逐个对过，完全一致。仿真模型 `models/robot_v17_flat` 由这份导出生成，策略 `policies/v17_ws_ff35n3` 在它上面训练。

- 髋 roll 的 L 件是 2026-11-19 的加固版（两侧支撑，另一侧装 MR63ZZ 轴承），髋 yaw 是 11-24 加固舵盘一侧的版本。髋 yaw 装 6701ZZ 轴承；轴承的规格和数量见 [hardware/README.md §1.2](../hardware/README.md#12-结构与耗材)。
- 头是 2026-12-01 的新头：颈俯仰轴承载约 125 g（称重 97.9 g 加颈部连杆的 CAD 值 27.6 g）。
- 模型里躯干带的是自制主控板（14 g）和 `bat-shell`，整机按实测 443 g。模块拼接的那一套电路和线束重约 40 g，再加 `base-link-shell` 会重到 515 g：这个重量对应的模型是 `models/robot_v16_flat`，但它上面还没有能稳定行走的策略。模块拼接而不装躯干外壳时，按重量估算约 469 g（443 + 26），在 `v17_ws` 训练用的质量范围内（训练按 468 g，筛选按 443 g 和 468 g），没有在实机上验证过。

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
