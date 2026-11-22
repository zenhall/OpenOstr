# 4. 上机：从仿真到落地

策略：`policies/md_v14_w1/policy_2899.npz`（下文写作 `W1`）。输入 IMU、关节角、上一帧动作和速度指令 (vx, vy, wz)，输出 11 个关节（两腿 + 颈俯仰）的目标，50 Hz。舵机参数 P 8000 / D 600 / acc 0 / dec 0 由程序按策略文件自动写入。

```bash
W1=policies/md_v14_w1/policy_2899.npz
```

**严格按下面的顺序来**，每一步正常再进入下一步。任何时候 `Ctrl-C` 都会失能。

## 4.1 仿真预演（不接硬件）

```bash
python scripts/run_md.py --sim walk --policy $W1 --vx 0.15 --seconds 8 --yes --start-after 0
```

`--sim` 把对面换成仿真的机器人和固件，整套流程（握手、上力矩、过渡、策略、保护）和实机完全一样。最后打印结束原因、帧率、躯干倾斜和位移。

## 4.2 检查读数（拉线固件 `biped`，不上力矩）

```bash
python scripts/run_biped.py --port PORT monitor
```

15 个舵机都有读数，关节角和姿态随手动变化正确。

## 4.3 悬空：只看不动（shadow）

机器人挂起来：

```bash
python scripts/run_md.py --port PORT walk --policy $W1 --shadow --vx 0.15
```

不上力矩、不发动作，只打印策略想发的目标。用来确认标定、IMU 方向没有离谱的错误。

## 4.4 悬空：真的动

```bash
python scripts/run_md.py --port PORT walk --policy $W1 --vx 0.15
```

上力矩，1.5 s 过渡到默认蹲姿，回车后策略接管，两腿应该交替摆动、左右对称。走完 `--seconds`（默认 10 s）后指令回 0，策略继续跑，按回车才失能。

## 4.5 落地

P 8000 下光靠舵机位置环站不住，所以落地时用 `--start-after 0`：到位后策略马上接管。手托着躯干放到平整地面上：

```bash
python scripts/run_md.py --port PORT walk --policy $W1 --vx 0.15 --start-after 0 --seconds 10
```

- 指令默认在 2 s 内从 0 爬到目标。
- 默认按 IMU 积分保持起步航向（`--heading-gain 2`，`0` 关掉）。
- 低于约 0.1 m/s 时策略基本原地站着；从 0.15 m/s 开始试。
- 电脑的 USB 线会拽机器人：把线放在机器人正后方或右侧并留松，作者曾因线压在左侧导致持续左倾。
- 日志写在 `runs/biped_real/*-md.csv`。

## 4.6 不接电脑

确认拉线走得正常后，烧板端固件，按 BOOT 启动，见 [03-firmware.md §3.3](03-firmware.md#33-板端固件)。
