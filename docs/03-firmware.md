# 3. 固件（ESP32-S3）

工程在 `firmware/`（PlatformIO，Arduino-ESP32 2.0.14）。板子：ESP32-S3-DevKitC-1 **N16R8**，引脚见 [hardware/README.md §2](../hardware/README.md#2-引脚表)。

## 3.1 两种运行方式

| 方式 | 固件 env | 策略在哪跑 | 适合 |
| --- | --- | --- | --- |
| **拉线**（默认） | `biped` | 电脑（`scripts/run_md.py`），USB 每 20 ms 收状态、发目标 | 调试、看日志、换策略不用重烧 |
| **板端** | `biped_onboard` | ESP32 本地（w1 权重编译进固件，int8/fp16 量化） | 不接电脑，按 BOOT 键走一段 |

其他 env：`biped_md`（同 `biped`，多发舵机速度寄存器，只用于记录日志）、`imu_euler`（台架工具：串口打印 IMU 欧拉角）、`esp32s3`（早期旋转倒立摆实验，与双足无关）。

两种方式共用同一套安全机制：关节限位、目标限速、45° 倾倒保护、传感器异常和 100 ms 动作超时都会让舵机失能。

## 3.2 编译与烧录（拉线固件）

```bash
pio run -d firmware -e biped
```

```bash
pio run -d firmware -e biped -t upload --upload-port PORT
```

烧录和运行都用 460800（板上的 CH340 在更高波特率下不稳定）。烧录后可以先不接舵机，跑 `python scripts/run_biped.py --port PORT monitor` 看 IMU 和舵机读数。

## 3.3 板端固件

板端固件里编译进两样东西：

| 文件 | 内容 | 什么时候重新生成 |
| --- | --- | --- |
| `firmware/onboard/md_policy_weights.h` | w1@2899 的量化权重（仓库已带，用作者实机日志做 GPTQ 校准） | 换策略时 |
| `firmware/onboard/md_robot_setup.h` | 舵机零位 / 方向 / 限位 + IMU 安装方向 + 默认姿态 | **每台机器人标定完都要重新生成** |

仓库里的 `md_robot_setup.h` 是作者那台机器人的标定，**一定要用你自己的标定重新生成**：

```bash
python scripts/export_md_autostart.py --policy policies/md_v14_w1/policy_2899.npz
```

它读 `configs/robot_v13_servos.yaml` 和 `configs/robot_v13_imu.yaml`（第 2 章写的）。然后测试、编译、烧录：

```bash
bash scripts/test_md_autowalk_native.sh
```

```bash
bash scripts/test_md_onboard_native.sh policies/md_v14_w1/policy_2899.npz
```

```bash
pio run -d firmware -e biped_onboard -t upload --upload-port PORT
```

换成自己训练的策略时，先重新生成权重（有 `runs/biped_real/*-md.csv` 实机日志时会用来校准量化，没有就只用随机观测）：

```bash
python scripts/export_md_onboard.py --policy runs/md_v14/<tag>/policy_<N>.npz
```

### 板端运行流程

上电 / 复位后**待机无力矩**，不会自己动。

1. 把机器人扶正放在地上，保持静止几秒（陀螺仪零偏标定需要静止）。
2. **短按 BOOT**，等 3 秒。到点检查：IMU 已标定、15 个舵机读数有效、躯干倾斜 < 15°、角速度 < 0.5 rad/s。不满足就打印原因回到待机，放稳后再按一次即可。
3. 上力矩，1.5 s 过渡到默认蹲姿；策略以零速度站立至少 3 s，连续稳定 1 s 后开始行走。
4. 以 vx = 0.15 m/s 前进 5 秒，然后指令回 0，继续站立。

出了故障（倾倒、超时等）会锁定失能，按 RST 复位后再按 BOOT。按住 BOOT 再复位是芯片的下载模式，不是启动。

### 板端日志

每轮从按 BOOT 开始记录到 PSRAM（约 26 s），结束后自动写入 Flash。接回 USB 后导出：

```bash
python scripts/export_md_run_log.py --port PORT
```

保存在 `runs/*-md-offline.jsonl`。

## 3.4 不用板子的测试

```bash
bash scripts/test_firmware_native.sh
```

用系统 C++ 编译器跑协议编解码、保护状态机和 EM-2030 驱动的测试（`firmware/test/native/`），不需要 Arduino。
