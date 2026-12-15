#!/usr/bin/env bash
# Native test of the on-board run modes (firmware/src/md_modes.h): run kinds, start gates, C -> B -> A switching,
# per-mode limits and guards, stop/fault/command handling. No board, no Python.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$(mktemp -d "${TMPDIR:-/tmp}/ostrbot-md-modes.XXXXXX")"
trap 'rm -rf "$OUT"' EXIT
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -I "$ROOT/firmware/src" \
  "$ROOT/firmware/test/native/test_md_modes.cpp" -o "$OUT/test"
"$OUT/test"
