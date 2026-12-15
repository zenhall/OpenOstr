#!/usr/bin/env bash
# Native test of the on-board run-log ring (firmware/src/md_run_log.*) on a RAM fake of the mdlog partition, and the
# Mac's parser (ostrbot/md_runlog.py) on an image the firmware code wrote.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$(mktemp -d "${TMPDIR:-/tmp}/ostrbot-md-run-log.XXXXXX")"
trap 'rm -rf "$OUT"' EXIT
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -I "$ROOT/firmware/src" \
  "$ROOT/firmware/src/md_run_log.cpp" "$ROOT/firmware/test/native/test_md_run_log.cpp" -o "$OUT/test"
"$OUT/test" "$OUT/mdlog.bin"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
if [ -x "$PY" ] || command -v "$PY" >/dev/null 2>&1; then
  PYTHONPATH="$ROOT" "$PY" - "$OUT/mdlog.bin" <<'PYEOF'
import sys, zlib
from ostrbot import md_runlog
recs = md_runlog.parse_partition(open(sys.argv[1], "rb").read())
got = [(r["seq"], r["length"], r["boot_id"], r["roles"], r["listed"], r["downloaded"]) for r in recs]
want = [(1, 3000, "abcd1234", 2, True, False), (2, 70000, "abcd1234", 4, True, True), (3, 5000, "abcd1234", 8, True, False)]
assert got == want, got
for r, tag in zip(recs, (11, 22, 33)):
    assert zlib.crc32(r["data"]) == r["crc"]
    assert r["data"] == bytes((tag + i * 7) & 0xFF for i in range(r["length"]))
print("md_runlog.py parses the firmware's records: 3 runs, CRC, flags, data OK")
PYEOF
else
  echo "(no project Python: the Mac-side parser check skipped)"
fi
