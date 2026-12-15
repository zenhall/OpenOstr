#!/usr/bin/env bash
# Native test of POSE's stepping rhythm with foot placement (firmware/src/pose_gait.h): limits, the rhythm, the leg
# table, the placement law, and parity with the Python law the simulation uses (ostrbot/pose_gait.py, vectors from
# scripts/pose_gait_vectors.py). Also checks that the generated leg table is what the model gives now. No board.
# Needs the project's Python (source scripts/dev_env.sh, or PYTHON=.venv/bin/python) and a C++17 compiler.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
OUT="$(mktemp -d "${TMPDIR:-/tmp}/ostrbot-pose-gait.XXXXXX")"
trap 'rm -rf "$OUT"' EXIT
"${PYTHON:-python}" "$ROOT/scripts/pose_gait_table.py" --check
"${PYTHON:-python}" "$ROOT/scripts/pose_gait_vectors.py" --out-dir "$OUT"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -I "$ROOT/firmware/src" \
  "$ROOT/firmware/test/native/test_pose_gait.cpp" -o "$OUT/test"
"$OUT/test" "$OUT/pose_gait_vectors.txt"
