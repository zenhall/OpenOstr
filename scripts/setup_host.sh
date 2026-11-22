#!/usr/bin/env bash
# 主机环境：上机、仿真预演、评估、舵机标定、固件构建（Python 3.11 + MuJoCo 3.2.7 + PlatformIO）。
#   bash scripts/setup_host.sh            # 建 .venv 并安装
#   source .venv/bin/activate
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3.11}"
command -v "$PY" >/dev/null || { echo "需要 Python 3.11（找不到 $PY；可用 PYTHON=/path/to/python3.11 指定）" >&2; exit 1; }
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -c "import mujoco, serial, yaml, numpy; print('host env ok: mujoco', mujoco.__version__)"
echo "完成。运行 source .venv/bin/activate；macOS 上 3D 窗口要用 .venv/bin/mjpython。"
