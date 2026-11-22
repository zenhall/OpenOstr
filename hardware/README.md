# 硬件：电路与 BOM

整机实测 **463 g**，2S 锂电供电，15 个 EM-2030 总线舵机，主控 ESP32-S3，IMU 为 LSM6DSV16X。没有自制 PCB，全部用现成模块和杜邦线 / 舵机线连接。

- [wiring.svg](wiring.svg)：系统接线图（电源、舵机总线、IMU、USB）
- [battery-plug-wiring.svg](battery-plug-wiring.svg)：电池组、保护板、充电座和拔插切换的接法

> 价格和购买链接列留空（`TODO`），欢迎复刻后提 PR 补上。

## 1. BOM

### 1.1 电控

| # | 器件 | 型号 / 规格 | 数量 | 说明 | 参考价 | 链接 |
| ---: | --- | --- | ---: | --- | --- | --- |
| 1 | 总线舵机 | **EM-2030**（约 9 g，3 kg·cm 级，TTL 总线 1 Mbps，0–3000 计数 / 300°，MX1.25-3P） | 15 | 两腿各 5、颈 2、头 2、嘴 1。策略驱动 11 个（两腿 + 颈俯仰），其余 4 个上电后保持零位 | TODO | TODO |
| 2 | 主控 | **ESP32-S3-DevKitC-1 N16R8**（16 MB flash + 8 MB PSRAM，带 CH340 USB 转串口） | 1 | 固件按这块板的引脚和串口写死；板端推理（不接电脑行走）需要 PSRAM | TODO | TODO |
| 3 | 舵机总线转接板 | **FE-URT-2** | 1 | ESP32 UART ↔ 舵机单线 TTL 总线；标定时也可直接插电脑 USB | TODO | TODO |
| 4 | IMU 模块 | **LSM6DSV16X**，须引出 SPI 全部 4 个引脚（CS/SCL/SDA/SDO），3.3 V | 1 | 固定在躯干 base link 上，越硬越好 | TODO | TODO |
| 5 | 降压模块 | 输入 6–8.4 V，输出 5 V，≥ 1 A | 1 | 给开发板供电 | TODO | TODO |
| 6 | 锂电池 | 2S 7.4 V 1000 mAh 20C | 1 | 含在躯干配重里（模型按 ~50 g 计） | TODO | TODO |
| 7 | 电池保护板 | 2S 20 A 均衡保护板 | 1 | | TODO | TODO |
| 8 | 电源接头 | XT30 公 / 母 | 2 对 | 带电侧用母头；行走 / 充电两路拔插切换 | TODO | TODO |
| 9 | 充电模块 | IP2326 2S 升压充电模块（USB-C 输入，8.4 V 约 1 A） | 1 | 配 5 V 2 A USB-C 充电头 | TODO | TODO |
| 10 | 舵机线 | MX1.25-3P 双头线 | ~15 | 长度按走线定 | TODO | TODO |
| 11 | 杜邦线 / 硅胶线 | 信号线若干；电源线 ≥ 20 AWG | 若干 | | TODO | TODO |
| 12 | USB 线 | 开发板 UART 口 ↔ 电脑 | 1 | 拉线调试、读板端日志 | TODO | TODO |

| ESP32-S3-DevKitC-1 N16R8 | FE-URT-2 | LSM6DSV16X |
| :---: | :---: | :---: |
| <img src="images/esp32-s3-devkitc-n16r8.jpg" height="220"> | <img src="images/urt-2.jpg" height="220"> | <img src="images/lsm6dsv16x.jpg" height="220"> |

### 1.2 结构与耗材

| # | 器件 | 规格 | 数量 | 说明 | 参考价 | 链接 |
| ---: | --- | --- | ---: | --- | --- | --- |
| 13 | 3D 打印耗材 | PLA | 1 卷 | 用量 TODO；打印件清单见 [mechanical/README.md](../mechanical/README.md) | TODO | TODO |
| 14 | 硅胶 | 液体硅胶（模具浇注） | 少量 | 脚底硅胶套，用 `mechanical/stl/sole-mold/` 的模具浇注；硬度 TODO | TODO | TODO |
| 15 | 螺丝 / 热熔螺母 | TODO | TODO | 舵盘固定、舵机固定、外壳 | TODO | TODO |
| 16 | 髋部 L 件从动轴 | TODO | 2 | 2026-11-19 的加固：L 件另一侧加从动轴，装在跟随 yaw 转动的 roll 舵机座上 | TODO | TODO |

## 2. 引脚表

全部引脚定义在 [`firmware/src/board_config.h`](../firmware/src/board_config.h)。

| ESP32-S3 | 接到 | 说明 |
| --- | --- | --- |
| GPIO17 (TX2) | URT-2 「MCU 发」 | 舵机总线 1 Mbps |
| GPIO18 (RX2) | URT-2 「返回 MCU」 | |
| GPIO39 | IMU SCL/SPC | SPI SCK |
| GPIO40 | IMU SDA/SDI | SPI MOSI |
| GPIO41 | IMU SDO | SPI MISO |
| GPIO42 | IMU CS | |
| 3V3 / GND | IMU VCC / GND | |
| 5V | 降压模块 5 V 输出 | |
| GND | 电池负、URT-2 GND、降压 GND | 必须共地 |
| GPIO0 (BOOT) | 板载按键 | 板端模式：短按开始一轮 站立→行走→站立 |
| USB（CH340 口） | 电脑 | 460800 baud |

注意：

- IMU 用 GPIO39–42，是为了让出 N16R8 八线 PSRAM 占用的 GPIO35–37。**不要接到 35–38**，否则板端推理固件（开 PSRAM）里 IMU 会失效。
- 39–42 也是外部 JTAG 引脚，不能同时接 JTAG。
- 开发板的 CH340 在 921600 下不稳定，烧录和运行统一 460800。

## 3. 舵机 ID

左右按**机器人自身的左右**（站在机器人背后看），不是正面看。

| ID | 关节 | ID | 关节 | ID | 关节 |
| ---: | --- | ---: | --- | ---: | --- |
| 11 | 左髋 yaw | 21 | 右髋 yaw | 31 | 颈俯仰（策略驱动） |
| 12 | 左髋 roll | 22 | 右髋 roll | 32 | 上颈 |
| 13 | 左髋 pitch | 23 | 右髋 pitch | 33 | 头 yaw |
| 14 | 左膝 | 24 | 右膝 | 34 | 头 roll |
| 15 | 左踝 | 25 | 右踝 | 35 | 嘴 |

ID 由 `scripts/biped_servo_setup.py prep` 在装配前逐个写入，见 [docs/02-assembly-calibration.md](../docs/02-assembly-calibration.md)。

## 4. 供电要点

- 舵机额定 7.4 V（2S，6–8.4 V，9 V 以上进保护）。只靠 URT-2 的 USB 5 V 供电时舵机回读约 4.6 V，位置环明显变软，**行走必须接电池**。
- 电源线要粗、短：曾经因为 0.6 Ω 的长引线，行走时舵机电压掉 2.5–3.4 V。
- 用 URT-2 直接接电脑标定舵机时，**ESP32 不能同时在总线上**（断开 TX/RX 或给开发板断电），否则两个主机抢总线。
- 断电开关（拔 XT30）放在手边：失联时只能靠断电松力矩。
