# 自制主控板 v1（方案 B）

把方案 A 里的四块模块（ESP32-S3 开发板、URT-2、IMU 模块、5 V 降压）合成一块 50.8 × 43.2 mm 的 4 层板。舵机总线和 IMU 用的 GPIO 与方案 A 相同，所以两种方案跑的是同一份固件代码，只是编译环境不同。

这里是原理图和 layout，供阅读、核对和改版参考。

| 文件 | 内容 |
| --- | --- |
| [schematic.pdf](schematic.pdf) | 原理图，A2 一页，9 个功能区，带器件型号、数值和注释。由嘉立创 EDA 导出的图片转成，放大看清晰，但不能搜索文字 |
| [schematic.png](schematic.png) | 同一张图的 PNG（4698 × 3326） |
| [layout/top.png](layout/top.png)、[layout/bottom.png](layout/bottom.png) | 正面、背面（背面是从板子下方看） |
| [layout/layer1-top-copper.png](layout/layer1-top-copper.png) … [layer4-bottom-copper.png](layout/layer4-bottom-copper.png) | 4 层铜：顶层（器件、信号、GND 覆铜）/ 内层 1（整片 GND）/ 内层 2（VBAT + GND）/ 底层（信号、VBAT、GND 覆铜） |
| [layout/silk-top.png](layout/silk-top.png)、[layout/silk-bottom-from-top.png](layout/silk-bottom-from-top.png) | 丝印（底层丝印是从正面透视的方向） |

> 图上有几处新旧两版注释叠在一起（① 的舵机口数量、⑧ 的标题和底部说明、⑨ 的排针说明）。以本页文字为准：舵机口 4 个，H1 是 UART0，H2 是 I²C。

![原理图](schematic.png)

![正面](layout/top.png)

## 1. 框图

```
XT30 公座 (2S, 6.0–8.4 V) ── VBAT ─┬─ 470 µF + TVS ── 4× MX1.25-3P 舵机口（2 脚 VBAT）
                                   ├─ 100k/33k 分压 ── GPIO1，电池电压
                                   └─ TPS563201 降压 → 5 V ─ 肖特基 ─┐
USB-C (VBUS) ─────────────────────────────────────── 肖特基 ─┴─ VSYS
                                                                 └─ AMS1117-3.3 → 3V3
3V3 → ESP32-S3-WROOM-1-N16R8、LSM6DSV16X、总线换向电路（74LVC2G241）
```

- 舵机电流从 XT30 直接到舵机口，不经过稳压或开关。4 个舵机口并联（左腿、右腿、颈和头各一路，1 个备用），比方案 A 的一条串接链压降小。
- 只插 USB、不接电池时，模组和 IMU 照常工作（可以烧录、读日志），舵机不上电。
- USB 是 ESP32-S3 的原生 USB（GPIO19/20），没有 CH340。电脑上的串口名是 `/dev/cu.usbmodem*`（macOS）或 `/dev/ttyACM*`（Linux），不是方案 A 的 `usbserial` / `ttyUSB`。
- IMU 在板上，方向和方案 A 的模块不同，装进机器人后要重做两姿态标定（[docs/02-assembly-calibration.md](../../docs/02-assembly-calibration.md)）。

## 2. 引脚

| ESP32-S3 | 用途 | 和方案 A 比 |
| --- | --- | --- |
| GPIO17 | 舵机总线 TX → 换向电路 | 相同 |
| GPIO18 | 舵机总线 RX ← 换向电路 | 相同 |
| GPIO39 / 40 / 41 / 42 | IMU SPI SCK / MOSI / MISO / CS | 相同 |
| GPIO0 | BOOT 键（板端模式的开始键） | 相同 |
| EN | RST 键 | 相同 |
| GPIO19 / 20 | USB D− / D+（原生 USB） | 方案 A 是 CH340 串口 |
| GPIO1 | 电池电压采样，VBAT × 33/133 | 新增 |
| GPIO2 | 状态 LED | 新增 |
| GPIO21 | IMU INT1（固件轮询，没有用到） | 新增 |
| GPIO16 | 总线方向，只在换向方式 B 时用（见 §4） | 新增，默认不用 |
| GPIO43 / 44 | H1 排针：UART0（GND TX RX 3V3），崩溃回溯从这里输出 | 新增 |
| GPIO8 / 9 | H2 排针：I²C（GND 3V3 SCL SDA，SDA = GPIO8、SCL = GPIO9，板上 4.7 kΩ 上拉） | 新增，备用 |

N16R8 的八线 PSRAM 占用 GPIO35–37，这些脚不引出。

## 3. 舵机口线序（v1 的已知问题）

正面朝上、舵机口开口朝向自己时：**右边 1 脚 GND，中间 2 脚 VBAT，左边 3 脚信号**，四个口都一样。

**v1 的 1、3 脚和 EM-2030 自带舵机线是反的。** 原线直接插上时，舵机的 GND 落在总线脚上，总线被拉低，所有舵机都不应答（电源在中间，不会接反，不会烧）。两种处理：

- 用 v1 这一版：把插到板上的那几根舵机线一端的 1、3 号端子对调。
- 改版：把 J3–J6 的 1、3 脚网络对调，就能直接用原线。

## 4. 总线换向

舵机总线是单线半双工。板上用一片 74LVC2G241 换向，MCU 一侧没有回显（固件靠 ID 和长度认应答，有回显会认错）。方向信号有两个来源，用 0603 的 0 Ω 电阻二选一：

- **方式 A（默认，贴 R18）**：方向由 TX 自己产生，固件不用改，和 URT-2 的用法一样。实测 1 Mbps 下每个舵机每秒约 336 次读取，几千次 0 失败。
- **方式 B（贴 R19、不贴 R18）**：方向由 GPIO16 给出，固件要用 RS485 半双工模式。只编译过，没在板上验证。

## 5. 验证情况

打样板 2026-12-09 回来，已验证：

- 原生 USB 枚举、烧录，16 MB flash，8 MB PSRAM；
- IMU：WHO_AM_I 正确，静止 |a| 1.014 g，采样率 246 Hz；
- 电池电压采样：读 7.31 V，舵机自报 7.4–7.5 V；
- 舵机总线（方式 A，对调线序之后）；
- 2026-12-11 装在机器人上，用板端固件走路。

没单独测过：换向方式 B、多个舵机带载时的电压跌落、状态 LED。

空板第一次上电时 flash 是空的，芯片大约每 2.8 s 复位一次，USB 口每次会消失约 0.2 s。烧录工具碰上复位会报错，重试即可，或按住 BOOT 点一下 RST 进下载模式。

## 6. 许可证

CC BY-NC-SA 4.0，见 [LICENSE-HARDWARE.md](../../LICENSE-HARDWARE.md)。
