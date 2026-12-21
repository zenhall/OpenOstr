# 2. 装配与标定

目标：每个舵机的 ID、方向（sign）和零位都和仿真模型对齐。全部由 `scripts/biped_servo_setup.py` 完成，结果写进 `configs/robot_v13_servos.yaml`；IMU 的安装方向写进 `configs/robot_v13_imu.yaml`。

> 仓库里这两个文件是**作者那台机器人**的标定，只作格式参考。你的机器人必须重新标定，工具会覆盖它们。
> 文件名里的 `v13` 是历史原因：v14 只改了鞋底和配重，舵机和关节定义与 v13 相同。

## 2.1 准备

- 机器人**挂起来**，脚不着地。
- 舵机接 7.4 V 电池（不要只靠 USB 5 V，舵机会很软）。
- 标定时电脑 USB 直接接 **URT-2 的 USB 口**，**ESP32 不能同时在总线上**：拔掉 ESP32 与 URT-2 之间的 TX/RX，或给开发板断电。否则两个主机抢总线，读数全乱。
- 舵机经**一分三转接线**（5264-3P → 3 × MX1.25-3P）接 URT-2 的 TTL 口：URT-2 的口插不上舵机自带的 MX1.25 线。线序和做法见 [hardware/README.md §1.3](../hardware/README.md#13-舵机总线转接线)。
- 断电开关（XT30）放在手边。
- 在**真正的终端**里运行（程序要读键盘）。macOS 上用 `mjpython` 打开 3D 窗口：

```bash
.venv/bin/mjpython scripts/biped_servo_setup.py view
```

3D 窗口会抢键盘焦点：字母、数字键要先点一下终端再按。

默认模型是 `models/robot_v13/scene.xml`：15 个关节，**3D 里膝盖朝前弯**，实物是朝后弯（v14 膝盖朝后）。两者零位姿态（腿伸直）和关节转轴完全相同，标定结果通用，只是点动膝关节时 3D 的弯曲外观和实物相反，不影响判断方向。

## 2.2 从零开始

### ① `view`：认识模型

看清每个关节的位置、ID 和正方向（黄色箭头指向 +）。ID 表见 [hardware/README.md §4](../hardware/README.md#4-舵机-id)。

### ② `prep`：装配前，逐个写 ID

**总线上一次只接 1 个舵机**（新舵机出厂 ID 为 1；转接线只插一个舵机，另两个头空着）：

```bash
.venv/bin/mjpython scripts/biped_servo_setup.py prep
```

程序扫描到舵机后问它要装在哪个关节，写入对应 ID（存进舵机 EEPROM），转到中位 1500 并保持力矩。按 3D 显示的 **CAD 零位姿态**装上舵盘和下一节，贴标签，回车松开。15 个依次处理。

### ③ 全部装好，串上总线

有舵机不应答时，用 `bus` 查接线：

```bash
.venv/bin/python scripts/biped_servo_setup.py bus --no-viewer
```

一边运行一边逐段弯折舵机线、按压接头。哪个舵机后面突然成串出现 `#`，问题就在它前面那一段。

### ④ `ids`：核对 ID 与关节

```bash
.venv/bin/mjpython scripts/biped_servo_setup.py ids
```

全部断力，按提示逐个手拨关节，确认实物动的就是 3D 里高亮的关节。装错的会提示交换 ID。

### ⑤ `calib`：方向和零位

```bash
.venv/bin/mjpython scripts/biped_servo_setup.py calib
```

1. 方向：按 3D 提示把关节往 + 方向手拨一下，程序据此定 sign。
2. 零位：逐个关节微调，直到实物和 3D 的 CAD 零位（腿伸直）一致。按 `z` 回到中位重来。
3. 扫动检查：每个关节单独上力矩 ±10° 摆一下，确认实物和 3D 同向。

只重标某几个关节：`calib --joint 7,9`（序号或关节名）；连方向一起重做加 `--redo`。

### ⑥ `jog` / `check`：最后核对

```bash
.venv/bin/mjpython scripts/biped_servo_setup.py jog
```

选中关节，←/→ 小步点动，看实物与 3D 是否同向；反了按 `f` 翻这一个关节。

### 没有硬件时预演

任何命令加 `--fake` 都能完整走一遍，`--calib /tmp/try.yaml` 避免覆盖真实标定：

```bash
.venv/bin/mjpython scripts/biped_servo_setup.py calib --fake --calib /tmp/try.yaml
```

### 换一个舵机

只接新舵机跑 `prep`，问「Which joint does it replace?」时输入要换的关节，再装回去跑 `calib`，它只处理这个新舵机。

## 2.3 IMU 安装方向

IMU 必须**牢固地**固定在躯干 base link 上（装在晃动的壳子上，陀螺仪高频噪声会大好几倍，策略会被带偏）。

接回 ESP32（烧好 `biped` 固件，见 [03-firmware.md](03-firmware.md)），断开 URT-2 的 USB：

```bash
python scripts/run_biped.py --port PORT imu
```

按提示摆两个姿态：先站正，再**向前**低头。**前 = 膝盖凸出方向的反面**（膝盖像鸟腿一样朝后弯，机器人朝膝盖的反方向走）。低错方向会前后左右全反，原地踏步然后栽倒。

然后核对：

```bash
python scripts/run_biped.py --port PORT monitor
```

躯干水平时 roll、pitch 都接近 0；机头朝下时 pitch 为正；左侧抬起（右侧往下）时 roll 为正。

挪动或重装过电路板 / IMU 之后都要重做这一步。

## 2.4 舵机参数

不用手动设：每次上机，主机或板端固件会按策略文件里记录的训练值写入 **P 8000 / D 600 / acc 0 / dec 0**（只写 RAM，不改 EEPROM）。acc / dec 必须为 0（关掉舵机自带的梯形加速度），否则策略会倒。
