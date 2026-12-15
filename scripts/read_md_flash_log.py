#!/usr/bin/env python3
"""Read the on-board run logs straight from the ESP32's flash, read-only, and write them as JSONL (+ a run_md CSV).

esptool reads the whole `mdlog` partition (`read_flash`, no writes; the board resets once into the bootloader and once
back; ~3.4 MB, about 90 s at 460800). Works when WiFi does not and when the USB stream (export_md_run_log.py) loses
bytes, as it did on the 2026-11-20 board.

    .venv/bin/python scripts/read_md_flash_log.py --port /dev/cu.usbserial-2120            # every run not yet exported
    .venv/bin/python scripts/read_md_flash_log.py --port ... --seq 12 13                   # these runs
    .venv/bin/python scripts/read_md_flash_log.py --port ... --image runs/x-mdlog.bin      # an earlier raw read

Layout since 2026-11-30 (firmware/src/md_run_log.h, firmware/partitions_onboard.csv): `mdlog` at 0xC90000, 3.4 MB, a
ring of records (4 KB header MDL2 + frames), several runs kept. The 2026-11-12 layout (two 512 KB slots MDL1 at
0xEF0000) lies inside the new partition: its runs are still found until new records overwrite them.

Output, per run (ostrbot/md_runlog.py, the same as `ostrbot_wifi.py logs get` and export_md_run_log.py):
runs/<now>-run<seq>-<boot>-md-offline.jsonl, and runs/biped_real/<same>-onboard-md.csv + .json in run_md.py's column
layout, each row with its own policy's default pose (the policies of firmware/onboard/md_policies.json, or --policy).
The raw image is kept as runs/<now>-mdlog.bin. A run already exported (same seq and boot id in runs/) is skipped
unless named with --seq.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ostrbot import md_runlog  # noqa: E402

ESPTOOL_PY = Path.home() / ".platformio/penv/bin/python"
ESPTOOL = Path.home() / ".platformio/packages/tool-esptoolpy/esptool.py"


def read_flash(port: str, addr: int, size: int, out: Path) -> bytes:
    r = subprocess.run([str(ESPTOOL_PY), str(ESPTOOL), "--chip", "esp32s3", "--port", port, "--baud", "460800",
                        "read_flash", hex(addr), hex(size), str(out)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"esptool failed:\n{r.stdout[-800:]}{r.stderr[-800:]}")
    return out.read_bytes()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/cu.usbserial-2120")
    ap.add_argument("--image", type=Path, help="parse this raw partition read instead of reading the board")
    ap.add_argument("--seq", type=int, nargs="*", help="only these runs (negative: legacy slots by -generation)")
    ap.add_argument("--policy", type=Path, nargs="*", help="policy files for the CSV (default: md_policies.json's)")
    a = ap.parse_args()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if a.image:
        image = a.image.read_bytes()
    else:
        raw = REPO_ROOT / "runs" / f"{stamp}-mdlog.bin"
        image = read_flash(a.port, md_runlog.PARTITION_OFFSET, md_runlog.PARTITION_SIZE, raw)
        print(f"raw partition -> {raw.relative_to(REPO_ROOT)}")
    records = md_runlog.parse_partition(image)
    if not records:
        print("no runs in the partition")
        return
    policies = md_runlog.policy_map(a.policy)
    done = {p.name.split("-run", 1)[1].split("-md-offline")[0] for p in (REPO_ROOT / "runs").glob("*-run*-md-offline.jsonl")}
    for r in records:
        tag = f"gen{r['generation']}" if r.get("legacy") else f"{r['seq']}-{r['boot_id']}"
        if a.seq is not None and r["seq"] not in a.seq:
            continue
        if a.seq is None and not r.get("legacy") and tag in done:
            print(f"#{r['seq']}: exported before, skipped")
            continue
        stem = f"{stamp}-run{tag}"
        try:
            out = md_runlog.export(r["data"], r["crc"], stem, policies,
                                   info={"seq": r["seq"], "via": "esptool", "truncated": bool(r["flags"] & 1)})
        except (ValueError, FileExistsError) as e:
            print(f"#{r['seq']}: {e}")
            continue
        print(f"#{r['seq']}{' (legacy slot)' if r.get('legacy') else ''}: {out['bytes']} B CRC ok, {out['frames']} frames"
              f" -> {Path(out['jsonl']).relative_to(REPO_ROOT)}"
              + (f", CSV {Path(out['csv']).relative_to(REPO_ROOT)}" if "csv" in out else ""))
        for line in out["logs"]:
            print("   ", line)


if __name__ == "__main__":
    main()
