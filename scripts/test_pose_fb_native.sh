#!/usr/bin/env bash
# Native test of POSE's standing feedback (firmware/src/pose_fb.h): limits, the law, the pulse train, and parity with
# the Python law the simulation uses (ostrbot/pose_fb.py, vectors from scripts/pose_fb_vectors.py). No board.
# Needs the project's Python (source scripts/dev_env.sh, or PYTHON=.venv/bin/python) and a C++17 compiler.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
OUT="$(mktemp -d "${TMPDIR:-/tmp}/ostrbot-pose-fb.XXXXXX")"
trap 'rm -rf "$OUT"' EXIT
"${PYTHON:-python}" "$ROOT/scripts/pose_fb_vectors.py" --out-dir "$OUT"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -I "$ROOT/firmware/src" \
  "$ROOT/firmware/test/native/test_pose_fb.cpp" -o "$OUT/test"
"$OUT/test" "$OUT/pose_fb_vectors.txt"
