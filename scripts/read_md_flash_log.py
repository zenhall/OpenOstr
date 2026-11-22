#!/usr/bin/env python3
"""Read the on-board run logs straight from the ESP32's flash, read-only, and write them as JSONL (+ a run_md CSV).

`scripts/export_md_run_log.py` asks the firmware to stream the latest log over USB (READ_RUN_LOG). On the PSRAM board
flashed 2026-11-20 (/dev/cu.usbserial-2120) that stream loses bytes from byte 640 on and the CRC check fails every time,
while the copy in flash is good. This reads the `mdlog` partition with esptool instead (`read_flash`, no writes; the board
resets once into the bootloader and once back).

    .venv/bin/python scripts/read_md_flash_log.py --port /dev/cu.usbserial-2120
    .venv/bin/python scripts/read_md_flash_log.py --port ... --policy runs/md_v14/md_v14_w1/policy_2899.npz   # + CSV

Layout (firmware/src/md_run_log.*, firmware/partitions_onboard.csv): `mdlog` at 0xEF0000, two 512 KB slots; each slot is a
4 KB header sector (magic MDL1, generation, length, crc32, flags bit 0 = truncated) and then the stored wire frames.
Only two runs are ever kept, and after a save the firmware erases the OLDER slot for the next recording, so in practice
only the latest run survives: read it before pressing BOOT again (an aborted start is saved too).

Output: runs/<now>-gen<N>-md-offline.jsonl per valid slot (same format as export_md_run_log.py). With --policy (the one
the board runs; its file gives joint names, default pose and action scale) also runs/biped_real/<now>-gen<N>-onboard-md.csv
+ .json in run_md.py's column layout, built from the policy's own observation (mount-corrected q, gravity, gyro, command).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
import time
import zlib
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ostrbot.protocol import FrameDecoder  # noqa: E402

ESPTOOL_PY = Path.home() / ".platformio/penv/bin/python"
ESPTOOL = Path.home() / ".platformio/packages/tool-esptoolpy/esptool.py"
BASE, SLOT, SECTOR, MAGIC = 0xEF0000, 0x80000, 0x1000, 0x314C444D


def read_flash(port: str, addr: int, size: int, tmp: Path) -> bytes:
    r = subprocess.run([str(ESPTOOL_PY), str(ESPTOOL), "--chip", "esp32s3", "--port", port, "--baud", "460800",
                        "read_flash", hex(addr), hex(size), str(tmp)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"esptool failed:\n{r.stdout[-800:]}{r.stderr[-800:]}")
    return tmp.read_bytes()


def to_csv(frames: list[dict], policy: Path) -> "pd.DataFrame":
    """run_md.py-style rows, one per policy frame (50 Hz), from the observation the policy itself saw."""
    import numpy as np
    import pandas as pd
    from ostrbot.md_policy import MdPolicy
    meta = MdPolicy(policy).meta
    names, d0, sc = meta["joints"], np.array(meta["default_pose"]), float(meta["action_scale"])
    state = {d["seq"]: d for d in frames if d["type"] == "BipedStateFrame"}
    pol = [d for d in frames if d["type"] == "BipedPolicyFrame"]
    if not pol:
        return pd.DataFrame()
    rows, s0 = [], pol[0]["seq"]
    for d in pol:
        o, a = np.array(d["obs"]), np.array(d["action"])
        g, q = o[3:6], d0 + o[6:17]
        s = state.get(d["seq"], {})
        r = {"t": round((d["seq"] - s0) * 0.02, 4), "dt_ms": d["dt_us"] / 1e3, "t_us": s.get("t_us", 0),
             "cycle_ms": s.get("cycle_us", 0) / 1e3, "vx": o[39], "vy": o[40], "wz": o[41], "heading_deg": 0.0,
             "roll_deg": round(math.degrees(math.atan2(-g[1], -g[2])), 2), "pitch_deg": round(math.degrees(math.atan2(g[0], -g[2])), 2)}
        r.update(roll_seen_deg=r["roll_deg"], pitch_seen_deg=r["pitch_deg"], flags=s.get("flags", 0),
                 temp_max=max(s.get("temp_c", [0])), pos_valid=s.get("pos_valid", 0), volt_min_v=s.get("volt_dv", 0) / 10,
                 mode=s.get("mode", -1), fault=s.get("fault", 0))
        for i, n in enumerate(names):
            r[f"q_{n}"] = round(math.degrees(q[i]), 2)
            r[f"tgt_{n}"] = round(math.degrees(d0[i] + sc * a[i]), 2)
            r[f"a_{n}"] = round(float(a[i]), 4)
        r.update({f"gyro_{k}": round(float(v), 4) for k, v in zip("xyz", o[0:3])})
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/cu.usbserial-2120")
    ap.add_argument("--policy", type=Path, help="the policy the board runs: also write a run_md-style CSV")
    a = ap.parse_args()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tmp = REPO_ROOT / "runs" / f".{stamp}-mdlog.bin"
    slots = []
    try:
        for s in (0, 1):
            magic, gen, length, crc, flags = struct.unpack("<IIIII", read_flash(a.port, BASE + s * SLOT, 20, tmp))
            if magic != MAGIC or not 0 < length <= SLOT - SECTOR:
                print(f"slot {s}: empty")
                continue
            slots.append((gen, s, length, crc, flags))
        for gen, s, length, crc, flags in sorted(slots, reverse=True):
            size = (length + SECTOR - 1) // SECTOR * SECTOR
            data = read_flash(a.port, BASE + s * SLOT + SECTOR, size, tmp)[:length]
            decoder = FrameDecoder(max_buffer=len(data) + 1)
            frames = [{"type": type(f).__name__, **asdict(f)} for f in decoder.feed(data)]
            path = REPO_ROOT / "runs" / f"{stamp}-gen{gen}-md-offline.jsonl"
            with path.open("x", encoding="utf-8") as f:
                for fr in frames:
                    f.write(json.dumps(fr) + "\n")
            ok = zlib.crc32(data) == crc
            print(f"slot {s} gen {gen}: {length} B, crc {'ok' if ok else 'BAD'}, truncated {bool(flags & 1)}, "
                  f"{len(frames)} frames -> {path.relative_to(REPO_ROOT)}")
            for fr in frames:
                if fr["type"] == "LogFrame":
                    print("   ", fr["text"])
            if a.policy:
                df = to_csv(frames, a.policy)
                if df.empty:
                    print("   no policy frames, no CSV")
                    continue
                out = REPO_ROOT / "runs" / "biped_real" / f"{stamp}-gen{gen}-onboard-md.csv"
                df.to_csv(out, index=False)
                walk = df[df.vx > 0]
                json.dump({"policy": str(a.policy), "goal": [float(df.vx.max()), 0.0, 0.0], "exit_reason": "onboard",
                           "src": str(path.relative_to(REPO_ROOT)), "generation": gen, "crc_ok": ok},
                          open(out.with_suffix(".json"), "w"), indent=1)
                print(f"   CSV {out.relative_to(REPO_ROOT)}: {len(df)} policy frames, walking {len(walk) * 0.02:.2f} s")
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
