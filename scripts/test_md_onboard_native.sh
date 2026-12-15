#!/usr/bin/env bash
# Native parity test of the on-board policy (env biped_onboard): firmware/src/md_onboard.cpp, compiled for the host,
# against the Python reference (ostrbot/md_onboard.py, ostrbot/md_policy.py MdController).
#
#   scripts/test_md_onboard_native.sh                                   # random A, B, C of the real shape
#   scripts/test_md_onboard_native.sh runs/md_v14/<tag>/policy_N.npz    # a trained A, robot-log observations
#   scripts/test_md_onboard_native.sh A.npz B.npz C.npz                 # the three the board ships, with hand-overs
#
# Needs the project's Python (source scripts/dev_env.sh) and a C++17 compiler; no board.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ostrbot-md-onboard.XXXXXX")"
trap 'rm -rf "${OUT_DIR}"' EXIT
PYTHON="${PYTHON:-python}"

if [ $# -ge 3 ]; then
    "${PYTHON}" "${REPO_ROOT}/scripts/md_onboard_vectors.py" --policy "$1" --b "$2" --c "$3" --out-dir "${OUT_DIR}"
elif [ $# -ge 1 ]; then
    "${PYTHON}" "${REPO_ROOT}/scripts/md_onboard_vectors.py" --policy "$1" --out-dir "${OUT_DIR}"
else
    "${PYTHON}" "${REPO_ROOT}/scripts/md_onboard_vectors.py" --out-dir "${OUT_DIR}"
fi

CXX="${CXX:-c++}"
"${CXX}" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I "${REPO_ROOT}/firmware/src" \
    -I "${OUT_DIR}" \
    "${REPO_ROOT}/firmware/src/md_onboard.cpp" \
    "${REPO_ROOT}/firmware/test/native/test_md_onboard.cpp" \
    -o "${OUT_DIR}/test_md_onboard"

"${OUT_DIR}/test_md_onboard" "${OUT_DIR}/vectors.txt"
