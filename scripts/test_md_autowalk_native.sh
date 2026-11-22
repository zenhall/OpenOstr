#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$(mktemp -d "${TMPDIR:-/tmp}/ostrbot-autowalk.XXXXXX")"
trap 'rm -rf "$OUT"' EXIT
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror \
  -I "$ROOT/firmware/src" -I "$ROOT/firmware/onboard" \
  "$ROOT/firmware/src/md_onboard.cpp" "$ROOT/firmware/src/biped_safety.cpp" \
  "$ROOT/firmware/test/native/test_md_autowalk.cpp" -o "$OUT/test"
"$OUT/test"
