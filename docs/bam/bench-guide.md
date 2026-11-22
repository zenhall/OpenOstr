> 原始实验记录，保留原样。文中引用的 `docs/results/*`、`runs/*` 是作者本地的实验日志，不在本仓库里。拟合出的参数在 `configs/bam_em2030/`。

# EM-2030 摆臂辨识（BAM M6）操作指南

2026-11-17。台架和方法的来由见 `docs/12-em3-bam-identification.md`；这里是用嘴巴舵机（ID 35）和 3D 打印摆臂（`~/Documents/3d/otr-bot/v2/bam-bang.stl`）实际操作的步骤。

| 文件 | 干什么 | 在哪个环境跑 |
|---|---|---|
| `ostrbot/em3_bench.py` | 摆臂和砝码的质量参数、轨迹、舵机控制律 | 两边都用 |
| `scripts/bam_bench/record_em3.py` | `check` / `zero` / `record`，URT-2 直连 | `.venv`（有 pyserial） |
| `scripts/bam_bench/check_logs.py` | 采样、报警、覆盖，量控制律和电机常数 | `.venv` |
| `ostrbot/bam_em2030.py` | BAM 的 EM-2030 执行器 + 摆臂台架类 | mjlab venv（有 bam） |
| `scripts/bam_bench/bam_em2030.py` | `process` / `fit` / `eval` / `plot` / `mujoco` | mjlab venv |

mjlab venv 这次装了 `optuna` 和 `cmaes`（BAM 的拟合要用）。BAM 自带的 `bam.fit` 还要 wandb，所以没用它，换成 `bam_em2030.py fit`：评分方法完全一样（CMA-ES，位置误差的平均），只是没有 wandb，并且注册了我们的执行器。

```bash
PY=.venv-train/bin/python
```

## 1. 摆臂的数

从 STL 算（轴是 STL 的 z 轴，转轴在 x = 0：中心 Ø1.8 孔 + 4 个 ±3 mm 的 M2 孔；三个配重杯内径 32 mm，杯心在 x = 50 / 100 / 150 mm）：

- 摆臂 37 g，重心离轴 **97.2 mm**，对轴惯量 **4.27e-4 kg·m²**。按填充均匀算是这个数；假设质量全在外壁上，是 96.5 mm、4.25e-4。所以填充方式影响不到 1%，CAD 数直接用。
- 砝码放在杯里：200 g 直接放，100 g 加 7.69 g 护套，50 g 加 6.74 g 护套。砝码自身的惯量按填满杯子的实心圆柱（半径 16 mm）算，在 50 mm 处约占 5%，更远处不到 1%。
- 摆臂不是 BAM 默认的"均匀杆 + 杆端质点"（`Pendulum`）：它伸出到 170 mm，还带着空杯。所以用自己的台架类 `ArmBench`，重力矩 = g·(m·L + m_arm·r_arm)·sin q，惯量 = I_arm + m·L² + I_w。这些数写进每条日志（`arm_mass`、`arm_com`、`arm_inertia`、`weight_inertia`）。

各种组合（水平时的重力矩、对轴惯量）：

| 配重 | 重力矩 N·m | 惯量 1e-4 kg·m² |
|---|---|---|
| 只有摆臂 | 0.035 | 4.3 |
| 50 g @ 50 / 100 / 150 | 0.063 / 0.091 / 0.119 | 5.8 / 10.0 / 17.1 |
| 100 g @ 50 / 100 / 150 | 0.088 / 0.141 / 0.194 | 7.1 / 15.2 / 28.6 |
| 200 g @ 50 / 100 / 150 | 0.133 / 0.231 / 0.329 | 9.5 / 24.5 / 49.5 |

机器人上要覆盖的范围是 0.01–0.3 N·m（docs/12 §2）。

**建议录 6 组**（约 6 分钟一组，总共 40 分钟左右）：

1. 只有摆臂（0.035 N·m，站立时的量级）
2. 200 g @ 50 mm（0.133 N·m，惯量小）
3. 50 g @ 150 mm（0.119 N·m，惯量是第 2 组的 1.8 倍）：和第 2 组力矩差不多、惯量不同，靠这一对把 armature 和摩擦分开
4. 100 g @ 100 mm（0.141）
5. 100 g @ 150 mm（0.194）
6. 200 g @ 100 mm（0.231，接近膝的上限；可能要 `--amp`，见 §4）
（200 g @ 150 mm 不录：0.329 N·m 超过机器人上的范围，离合器扛不住，见 §4“离合器”。）

## 2. 硬件准备

**舵机固定。** 最好把嘴巴舵机从头上拆下来，线不拔、留在总线上，用台钳（垫软口）或打印支架把舵机壳**夹死**，输出轴**水平**。如果不拆，就要把头本身夹在桌上。只夹身体不行：反力会从颈部舵机和结构走，颈部的间隙和弹性会混进数据（docs/12 §5 那种"编码器之外的柔度"）。

**摆臂。** 用 4 颗 M2 螺丝装在舵盘上。舵机通电断力时，摆臂竖直向下的位置读数要在 1500 附近（`check` 会告诉你够不够）：轨迹要 ±95°，也就是零点 ±950 计数都在限位以内。不够就把摆臂在舵盘花键上转一个齿重装。

**空间。** 摆臂在竖直平面里转 ±100°，半径 170 mm 以内不能碰到任何东西。`lift_and_drop` 会在 −90° 断力让它自由落下，最低点下面要空。

**总线。**
- ESP32 主板的舵机总线插头**拔掉**，否则两个主机抢总线。
- URT-2 接到总线上，USB 接 Mac（`/dev/cu.usbmodem*`）。
- 其他 14 个舵机可以留在总线上，不会被寻址，保持断力。
- 电源：7.4 V（机器人电池或台式电源）。每个采样都记电压。

**称重。** 用 0.1 g 的秤：
- 每个"砝码 + 护套"称一次，录的时候用 `--weight-g` 给实测值（不给就按标称 + 护套）。
- 摆臂连同 4 颗螺丝称一次；不是 37 g 就加 `--arm-mass`。
- 砝码在杯里要卡紧、不晃，可以用胶带或热熔胶点几下。晃动在数据里看起来像摩擦。

**（可选）核对重心。** 摆臂横放在铅笔上找平衡点，量平衡点到中心孔的距离，应在 96–97 mm。差 3 mm 以上说明打印件不均匀，用 `--arm-com` 给实测值。

## 3. 先空跑一遍（不接硬件）

```bash
.venv/bin/python scripts/bam_bench/record_em3.py zero --fake --weight 150 --pos 150 --out /tmp/bamfake
```

```bash
.venv/bin/python scripts/bam_bench/record_em3.py record --fake --weight 100 --pos 100 --out /tmp/bamfake
```

假舵机用 `em3_bench` 里的控制律、直流电机、Stribeck 和负载摩擦，以及 400 mA / 1 s 的堵转报警，跑在虚拟时钟上，几秒就跑完。整条流程（`check_logs`、`process`、`fit`、`plot`）都能用 `/tmp/bamfake` 先走一遍。

## 4. 录制

**① 检查。** 只读，不动舵机：

```bash
.venv/bin/python scripts/bam_bench/record_em3.py check
```

看型号 20303（嘴巴舵机读 20302，同一种舵机）、FLASH_SWITCH 0（是 1 的话，写增益会永久保存，`record` 会拒绝）、角度限位、电压，还有现在的位置。

**② 定零点。** 装上最重的组合（200 g @ 150 mm），舵机断力：

```bash
.venv/bin/python scripts/bam_bench/record_em3.py zero --weight 200 --pos 150
```

按提示把摆臂往左推开 30°、松手、等它停下，回车；再往右推一次，回车。程序取两边的中点作为零点，存在 `runs/bam_em3/id35/bench.json`。两边差值的一半记在 `backdrive_friction_nm`，但它只说明摆臂碰巧停在底部附近，**不是**断力摩擦的测量（2026-11-18：只挂摆臂断力后停在 −83° 不动，静摩擦至少 0.035 N·m）。用最重的配重，是因为摩擦相对重力矩越小，停的位置越靠近真正的竖直，中点越准；只挂摆臂时可能停在 ±20° 以外。剩下 ±0.1 rad 以内的误差由 BAM 的 `q_offset` 拟合掉。**摆臂从舵盘上拆下来再装，就要重新定零点。** 也可以用铅垂线扶正后回车：`zero --hold`。

**③ 每组配重录一次：**

```bash
.venv/bin/python scripts/bam_bench/record_em3.py record --weight 0
```

```bash
.venv/bin/python scripts/bam_bench/record_em3.py record --weight 200 --pos 50 --weight-g 200.3
```

……依次录 §1 那 6 组。每组是 4 组增益 × 7 条轨迹 = 28 条，每条 6 s：

- 增益（只挂摆臂时；挂配重见下面“离合器”）：P 4000 / 8000 / 16000 配 D 600，外加 P 8000 D 0。acc 0、dec 0、目标速度 9000，和机器人一样。P 4000 用来留作验证；D 0 用来把 D 项和黏性摩擦分开。
- 轨迹：BAM 的 4 条（`lift_and_drop`、`sin_time_square`、`up_and_down`、`sin_sin`）加我们的 3 条：
  - `slow_ramp_3` 和 `slow_ramp_12`：在 0.9 rad（52°，重力矩大的位置）以 3 和 12 °/s 慢慢上去再下来，测 Stribeck 区间（11-16 测到静/动摩擦比 1.6–2，转折点在 3–15 °/s 之间）
  - `small_steps`：在 0.9 rad 每 0.5 s 走 2 LSB（0.64°），测死区、起动和黏滑

每条之前慢慢移到起点、停 1 s，之后慢慢回零。终端每条打一行：采样率、丢包、最大跟踪误差、峰值电流、最低电压。

**离合器（2026-11-17 第一次实录时发现）。** EM-2030 的齿轮和输出轴之间有打滑离合器。挂上配重后，`sin_time_square` 末尾的急换向，以及 P 16000 或 D 0 在大惯量（≥1.5e-3 kg·m²）下的振荡（摆臂冲过目标 25–58°，离合器上估计 ~1 N·m），都让它打滑、连续响。机器人走路时基本不触发，所以台架也待在这个范围里，`record` 默认这样安排（`em3_bench.plan_trajectories`）：

- 只挂摆臂：全部 4 组增益 × 7 条轨迹。
- 挂配重、惯量 ≤ 1.0e-3（200 g @ 50 mm）：不跑 `sin_time_square`，4 组增益照跑。
- 挂配重、惯量更大：只跑 P 4000 / 8000 配 D 600，6 条轨迹，不跑 `sin_time_square`。P 16000 和 D 0 的数据来自前两种。
- `--tau-max`（默认 0.2 N·m）：按每条轨迹目标要的 I·q̈ + 重力矩缩幅度，开录时打印。
- `--tau-guard`（默认 0.3 N·m）：录制中用速度寄存器 50 ms 差分估计离合器上的力矩，连续 10 个点超过就断力（断力的舵机会把摆臂刹住），那条进 `raw_rejected/`。速度寄存器一档 20 °/s，窗口短了会把它当成力矩误触发（第 5 组就误触发过两次，已改）。
- 在终端里跑 `record`，听到离合器响就 Ctrl-C：会断力并写回寄存器。直接拔 USB 或断电时，舵机会停在录制用的增益上（RAM 里），所以 Ctrl-C 更好。

**堵转。** 舵机的保护是 MAX_CURRENT 400 mA 持续 1 s 就报警断力。重配重在 P 4000 下，或者在 90° 附近停留时，可能触发。报警的那条日志会进 `raw_rejected/`，不参与拟合，程序清掉报警后继续录下一条。只把报警的那几条用小一点的幅度补录，例如：

```bash
.venv/bin/python scripts/bam_bench/record_em3.py record --weight 200 --pos 100 --amp 0.7 --gains 4000/600 --traj up_and_down,slow_ramp_12
```

**每次退出**（正常结束或 Ctrl-C）都会断力，并把 P/I/D、目标速度、acc/dec、回包延时、TARGET_CURRENT 写回原值。这些本来只写在 RAM 里，断电也会恢复。

**多做一个舵机。** 舵机之间差 20%（docs/12 §4）。嘴巴舵机录完，有空再拿一个腿上的舵机（或备件）录一遍，`--id` 换成它的 ID，日志会自动分到 `runs/bam_em3/id<ID>/`。

## 5. 核对数据

```bash
.venv/bin/python scripts/bam_bench/check_logs.py runs/bam_em3/id35
```

看这几项：

- **采样间隔**：中位要在 5 ms 以内（`process` 默认按 5 ms 重采样）。如果更慢，`process` 用 `--dt 0.01`。
- **覆盖**：每组配重的角度范围、重力矩、速度 p99、电流 p99。
- **控制律**：每组 P/D 回归 PWM % = a·e − b·v，和总线上测到的 2.48·P/8000 %/°、0.028·D/600 %/(°/s) 比。**a 的比值就是 `p_ratio`**，b 的比值是 `d_ratio`（b 用位置导数估计，噪声大，看量级）。如果不同 P 下比值不一样，说明 P 不是按比例换算的。这一点以前只是假设（`slow_sweep.py`："没有验证过"），这次第一次能直接看到。
- **电机**：用读回的电流回归 I = V·duty/R − (kt/R)·ω，得到 R、kt。和 11-10 扫频的 kt/R ≈ 65 mN·m/V 对照，再和后面 BAM 拟合出来的 R、kt 对照。r² 低（或者电流从不为负）说明电流寄存器不是电机电流，R、kt 就只能靠 BAM 拟合。

## 6. 拟合

```bash
$PY scripts/bam_bench/bam_em2030.py process --dir runs/bam_em3/id35
```

```bash
$PY scripts/bam_bench/bam_em2030.py fit --dir runs/bam_em3/id35 --model m6 --trials 20000 --validation-kp 4000 --free d_ratio --on-only --output runs/bam_em3/id35/params/m6_on.json
```

- **`--on-only`**：只按上力矩的样本打分。断力后 EM-2030 是"静摩擦大、动起来摩擦小"：只挂摆臂时断力停在 −83° 不动，挂上配重则掉下来甩过头到 +25°。这和舵机驱动时的摩擦不是一回事，混在一起拟合会把参数带偏（2026-11-18 的第一轮 M1 拟出 3.9° 的 q_offset，M6 的 lift_and_drop 误差 2.9°）。机器人走路时从不断力，所以把这部分去掉。
- **试验次数**：CMA-ES 到 6 万次左右已经慢到每秒约 1 次。11-18 那次 M6 在第 7274 次就找到了最好值，所以 2 万次足够。

- `p_ratio`、`d_ratio` 填 §5 量到的比值（P 8000 那组的；不同 P 比值不同的话，先填 P 8000 的，再看 `eval` 里各个 P 的误差）。这两个默认是固定的：在 PWM 不饱和时，`p_ratio` 和 kt/R 只以乘积出现，放开会互相抵消。空跑时真的出现过（kt/R 偏 −18%，`p_ratio` 1.33 补回来）。要放开就加 `--free p_ratio`。
- 整批 168 条日志一次向量化仿真。空跑时 62 条一次试验约 0.04 s，168 条估计约 0.1 s，10 万次 2–3 小时。每 10 s 把当前最好的参数写进 `runs/bam_em3/id35/params/m6.json`，Ctrl-C 停了也不会丢。
- M1–M6 都拟一遍好比较（可以在几个终端同时跑）：

```bash
for m in m1 m2 m3 m4 m5; do $PY scripts/bam_bench/bam_em2030.py fit --dir runs/bam_em3/id35 --model $m --trials 30000 --validation-kp 4000 --free d_ratio --on-only --output runs/bam_em3/id35/params/${m}_on.json; done
```

参数说明：

| 参数 | 意思 | 初值 / 范围 |
|---|---|---|
| kt、R | 电机常数、电阻（τ = kt·(V·duty − kt·ω)/R） | 0.55 [0.05, 3]、8 [0.5, 40] |
| armature | 转子折算到输出轴的惯量 | 5e-4 [1e-5, 5e-3] |
| max_velocity | 舵机内部目标的最大速度（目标速度 9000 = 15.7 rad/s） | 15.7 [3, 40] |
| p_ratio、d_ratio | 控制律相对总线测量值的比例 | 1，固定 |
| q_offset | 零点误差 | [−0.1, 0.1] rad |
| friction_*、load_friction_*、dtheta_stribeck、alpha、friction_viscous | BAM 的 M1–M6 摩擦项 | BAM 默认 |

控制律（`em3_bench.duty`）：duty = 1.776e-4·P·e − 2.674e-5·D·ω；e 是 10-bit 网格上的误差（1 LSB = 0.322°），1 LSB 以内为 0；超过 TARGET_CURRENT 时按 BAM 的方式限占空比。

## 7. 看结果

```bash
$PY scripts/bam_bench/bam_em2030.py eval --dir runs/bam_em3/id35 --params runs/bam_em3/id35/params/m1_on.json runs/bam_em3/id35/params/m6_on.json --on-only
```

```bash
$PY scripts/bam_bench/compare_train_model.py --dir runs/bam_em3/id35 --params runs/bam_em3/id35/params/m1_on.json runs/bam_em3/id35/params/m6_on.json
```

`compare_train_model.py` 用同一个积分器回放训练用的舵机模型（`configs/robot_v14_md_p8000.yaml` 的 actuator，含各关节参数），和拟合结果放在一起比。11-18 的结果见 `docs/results/2026-11-18-bam-friction-sim.md`。

```bash
$PY scripts/bam_bench/bam_em2030.py plot --dir runs/bam_em3/id35 --params runs/bam_em3/id35/params/m6.json --select '*P8000_D600*'
```

```bash
$PY scripts/bam_bench/bam_em2030.py mujoco --params runs/bam_em3/id35/params/m6.json --kp 8000 --kd 600 --vin 7.4
```

- `eval`：每条日志的平均位置误差，并按轨迹、增益、配重分组。主要看验证组（P 4000）的误差，以及 M6 比 M1 好多少。
- `fit` 结束时会标出**顶到边界的参数**。顶到边界说明范围太窄，或者模型缺了什么（比如 max_velocity 顶到 40，说明速度限制从来没起作用）。
- `--select` 用文件名通配挑日志，`!` 开头的是排除，例如 `--select '*w200at100*' '!*lift_and_drop*'`。fit 和 eval 也支持。
- 和以前的测量对照：
  - kt/R 对 11-10 的 4.2–5.4 mN·m/%
  - friction_base 对 0.018–0.034 N·m
  - Stribeck 的 dtheta_stribeck 对 11-16 的 3–15 °/s（0.05–0.26 rad/s）
  - 静/动摩擦比 1.6–2

## 8. 这个台架测不到的

- **径向力**：杯里最多 158 g ≈ 1.5 N，机器人腿上行走时的 p95 约 7 N（docs/12 §2、§5）。M6 的负载摩擦只是"齿轮传的力矩"那一部分。径向力带来的摩擦要用 docs/12 §5 的支架 B 加径向预载另外测。
- **嘴巴舵机不等于腿上的舵机**：同型号也差 20%。
- **电流寄存器的含义**没验证过，§5 的回归会显示它是不是电机电流。
- **PWM 模式的起动测试**（docs/12 §4 的可选项）没有做：要切控制模式，目标 PWM 寄存器的单位和符号也没在我们的舵机上验证过。`small_steps` 和慢斜坡先覆盖了起动和 Stribeck。
- **延迟**：BAM 不建模延迟。录制时每 2–3 ms 写一次目标，延迟只有舵机内部那一段。

## 9. 之后接到仿真

按 docs/12 §6 的最后一条：CPU 环境的 `walk_env.update_friction` 换成 BAM 的 `compute_frictions`（M6 需要电机力矩和外力矩）；训练用 `bam.mjlab.BamActuatorCfg(json_path=...)`，外面套编码器透过齿轮读的写法和 10-bit 计数。控制律要用这里拟合出来的 p_ratio、d_ratio、kt、R，不要用 `to_mujoco` 那种线性近似的 kp。
