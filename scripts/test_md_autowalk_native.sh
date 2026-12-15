#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$(mktemp -d "${TMPDIR:-/tmp}/ostrbot-autowalk.XXXXXX")"
trap 'rm -rf "$OUT"' EXIT
# The compiled gains must be policy A's: its P as the exporter recorded it (A is the first entry; 8000 without the file).
P="$(grep -m1 '"p":' "$ROOT/firmware/onboard/md_policies.json" 2>/dev/null | tr -dc '0-9' || true)"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -DEXPECT_P="${P:-8000}" \
  -I "$ROOT/firmware/src" -I "$ROOT/firmware/onboard" \
  "$ROOT/firmware/src/md_onboard.cpp" "$ROOT/firmware/src/biped_safety.cpp" \
  "$ROOT/firmware/test/native/test_md_autowalk.cpp" -o "$OUT/test"
"$OUT/test"
