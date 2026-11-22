#!/usr/bin/env bash
# 训练环境：microduck_rl（mjlab + rsl_rl + bam）装进 .venv-train，下载 microduck 的 alpha_walking.onnx。
# 需要 git、curl 和 uv（https://docs.astral.sh/uv/）。约 1–3 GB。
#   bash scripts/setup_train.sh
# Linux + NVIDIA GPU 用于正式训练；macOS / 无 GPU 机器也能装，只适合 --device cpu 的冒烟测试。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
MICRODUCK_RL_COMMIT=bae39f5   # 训练 w1 时用的版本
for c in git curl uv; do command -v $c >/dev/null || { echo "缺少 $c" >&2; exit 1; }; done

if [ ! -d models/microduck_rl/.git ]; then
    git clone https://github.com/pollen-robotics/microduck_rl models/microduck_rl
fi
git -C models/microduck_rl fetch -q origin || true
git -C models/microduck_rl checkout -q "$MICRODUCK_RL_COMMIT"

( cd models/microduck_rl && UV_PROJECT_ENVIRONMENT="$ROOT/.venv-train" uv sync --frozen --python 3.12 )

mkdir -p models/microduck_policies
for f in alpha_walking.onnx manifest.json; do
    [ -s "models/microduck_policies/$f" ] || curl -fsSL -o "models/microduck_policies/$f" \
        "https://huggingface.co/pollen-robotics/microduck-policies/resolve/main/$f"
done

.venv-train/bin/python - <<'PY'
import torch, mujoco, mjlab, rsl_rl, bam  # noqa: F401
import mjlab_microduck.tasks  # noqa: F401
print("train env ok: torch", torch.__version__, "| CUDA", torch.cuda.is_available(), "| mujoco", mujoco.__version__)
PY
