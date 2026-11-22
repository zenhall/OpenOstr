# 1. 软件环境

仓库用两套 Python 环境，互不干扰：

| 环境 | 目录 | Python | 用途 |
| --- | --- | --- | --- |
| 主机环境 | `.venv` | 3.11 | 舵机标定、上机（拉线控制）、仿真预演、评估、导出板端权重、PlatformIO 编译烧录、测试 |
| 训练环境 | `.venv-train` | 3.12 | 训练（mjlab + rsl_rl，从 microduck 的策略微调），可选 |

只想用仓库里训练好的 `w1@2899` 复刻，**不需要训练环境**。

## 1.1 主机环境

macOS（Apple Silicon 已验证）或 Linux。需要 Python 3.11。

```bash
bash scripts/setup_host.sh
```

```bash
source .venv/bin/activate
```

装好后自检（不需要硬件）：

```bash
python -m pytest -q tests
```

```bash
bash scripts/test_firmware_native.sh
```

第一条是 Python 测试（少数几项需要训练环境下载的 ONNX 和 microduck_rl，没装时自动跳过）；第二条用系统 C++ 编译器跑固件的协议和保护测试。

macOS 上打开 MuJoCo 3D 窗口的程序（舵机标定工具）要用 `.venv/bin/mjpython` 启动。

## 1.2 训练环境（可选）

需要 `git`、`curl` 和 [uv](https://docs.astral.sh/uv/)。

```bash
bash scripts/setup_train.sh
```

它会：

1. 把 [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) 克隆到 `models/microduck_rl`，切到训练 w1 时的提交 `bae39f5`；
2. 按它的 `uv.lock` 把 mjlab、rsl_rl、bam、torch 等装进 `.venv-train`（Python 3.12）；
3. 从 Hugging Face 下载 microduck 的 `alpha_walking.onnx` 到 `models/microduck_policies/`。

- **Linux + NVIDIA GPU**：正式训练用这个。microduck_rl 的锁文件在 Linux x86_64 上装 CUDA 12 版本的 torch。
- **macOS / 没有 GPU**：也能装，但只适合加 `--device cpu` 跑几轮冒烟测试，正式训练太慢。

训练怎么跑见 [05-training.md](05-training.md)。

## 1.3 PlatformIO

`pip install -e ".[dev]"` 已经装了 PlatformIO 6.1.16。第一次编译会自动下载 ESP32 工具链（espressif32 6.5.0 / Arduino-ESP32 2.0.14，固件里写死了这个版本）。见 [03-firmware.md](03-firmware.md)。

## 1.4 串口

开发板的 USB 口是 CH340 转串口，波特率 460800。

- macOS：`/dev/cu.usbserial-*`（`ls /dev/cu.*`）
- Linux：`/dev/ttyUSB*`，用户需要在 `dialout` 组里

下文命令里的 `PORT` 都换成你的串口名。
