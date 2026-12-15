"""The on-board run log (firmware/src/md_run_log.*) on the Mac: records -> JSONL and run_md-style CSV.

One code path for every way a run comes off the board: WiFi (scripts/ostrbot_wifi.py logs get), USB READ_RUN_LOG
(scripts/export_md_run_log.py) and esptool (scripts/read_md_flash_log.py). A record is the wire frames the board sent
during the run (ostrbot/protocol.py), byte for byte; its CRC-32 is zlib's.

Since 2026-11-30 a run can switch policies (A walk, B get up, C to prone): every BipedPolicyFrame names its policy_id
and BipedModeFrames mark the switches, so the CSV takes each row's default pose and action scale from that row's own
policy (`policy_map`) and carries `role`, `phase` and `policy_id` columns.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from dataclasses import asdict
from pathlib import Path

from ostrbot.protocol import FrameDecoder

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICIES_JSON = REPO_ROOT / "firmware" / "onboard" / "md_policies.json"
ROLE_NAMES = {0: "-", 1: "A", 2: "B", 3: "C"}
PHASES = ["idle", "wait", "ramp", "stand", "walk", "hold", "toprone", "getup", "done", "stopped", "pose"]
KINDS = ["none", "walk", "getup", "toprone", "recover", "pose"]

# firmware/src/md_run_log.h
MAGIC_V2 = 0x324C444D       # "MDL2"
MAGIC_V1 = 0x314C444D       # "MDL1", the 2026-11-12 two-slot layout
SECTOR = 0x1000
STATE_OFFSET = 128
_HEADER = struct.Struct("<7I4B3II")   # magic seq length crc flags boot_id uptime_ms kind source roles reserved ids*3 hcrc
MAX_DATA = 255 * SECTOR
PARTITION_OFFSET = 0xC90000
PARTITION_SIZE = 0x360000
LEGACY_OFFSET = 0xEF0000 - PARTITION_OFFSET   # where the old two slots lay, inside the new partition


def decode(data: bytes) -> list[dict]:
    """The frames of a record as dicts with their type name, as export_md_run_log.py always wrote them. Raises on a
    record that is not whole frames."""
    decoder = FrameDecoder(max_buffer=len(data) + 1)
    frames = decoder.feed(data)
    if decoder.stats.errors or decoder.stats.bytes_discarded or sum(len(f.encode()) for f in frames) != len(data):
        raise ValueError(f"record is not whole frames: {decoder.stats}")
    return [{"type": type(f).__name__, **asdict(f)} for f in frames]


def write_jsonl(frames: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("x", encoding="utf-8") as f:
        for fr in frames:
            f.write(json.dumps(fr) + "\n")


def policy_map(paths=None) -> dict[int, dict]:
    """policy_id -> meta (joints, default_pose, action_scale) for the policies a run may contain: the given npz files,
    else those firmware/onboard/md_policies.json names (what the current build carries)."""
    from ostrbot.md_onboard import policy_id
    from ostrbot.md_policy import MdPolicy
    if not paths:
        if not POLICIES_JSON.exists():
            return {}
        paths = [v["source"] for v in json.loads(POLICIES_JSON.read_text()).values()]
    out = {}
    for p in paths:
        p = Path(p)
        if p.exists():
            out[policy_id(p)] = dict(MdPolicy(p).meta, source=str(p))
    return out


def to_csv_rows(frames: list[dict], policies: dict[int, dict]) -> list[dict]:
    """run_md.py-style rows, one per policy frame (50 Hz), from the observation the policy itself saw; each row with
    its own policy's default pose. Frames of a policy not in `policies` are skipped (counted in the return's last
    row's `skipped_unknown_policy`, if any)."""
    state = {d["seq"]: d for d in frames if d["type"] == "BipedStateFrame"}
    mode = {"run": 0, "phase": 0, "role": 0}
    rows, s0 = [], None
    for d in frames:
        if d["type"] == "BipedModeFrame":
            mode = {"run": d["run"], "phase": d["phase"], "role": d["role"]}
            continue
        if d["type"] != "BipedPolicyFrame":
            continue
        meta = policies.get(d["policy_id"])
        if meta is None:
            continue
        names, d0, sc = meta["joints"], meta["default_pose"], float(meta["action_scale"])
        s0 = d["seq"] if s0 is None else s0
        o, a = d["obs"], d["action"]
        g = o[3:6]
        s = state.get(d["seq"], {})
        r = {"t": round((d["seq"] - s0) * 0.02, 4), "dt_ms": d["dt_us"] / 1e3, "t_us": s.get("t_us", 0),
             "cycle_ms": s.get("cycle_us", 0) / 1e3, "vx": o[39], "vy": o[40], "wz": o[41], "heading_deg": 0.0,
             "roll_deg": round(math.degrees(math.atan2(-g[1], -g[2])), 2),
             "pitch_deg": round(math.degrees(math.atan2(g[0], -g[2])), 2)}
        r.update(roll_seen_deg=r["roll_deg"], pitch_seen_deg=r["pitch_deg"], flags=s.get("flags", 0),
                 temp_max=max(s.get("temp_c", [0])), pos_valid=s.get("pos_valid", 0), volt_min_v=s.get("volt_dv", 0) / 10,
                 mode=s.get("mode", -1), fault=s.get("fault", 0), policy_id=f"{d['policy_id']:08X}",
                 role=ROLE_NAMES.get(mode["role"], "?"), phase=PHASES[mode["phase"]] if mode["phase"] < len(PHASES) else "?",
                 run=KINDS[mode["run"]] if mode["run"] < len(KINDS) else "?", policy_status=d["status"],
                 infer_us=d["infer_us"])
        for i, n in enumerate(names):
            r[f"q_{n}"] = round(math.degrees(d0[i] + o[6 + i]), 2)
            r[f"tgt_{n}"] = round(math.degrees(d0[i] + sc * a[i]), 2)
            r[f"a_{n}"] = round(float(a[i]), 4)
        r.update({f"gyro_{k}": round(float(v), 4) for k, v in zip("xyz", o[0:3])})
        rows.append(r)
    return rows


def export(data: bytes, crc: int | None, stem: str, policies: dict[int, dict] | None = None,
           runs_dir: Path = REPO_ROOT / "runs", info: dict | None = None) -> dict:
    """One record to runs/<stem>-md-offline.jsonl and, when it has policy frames of known policies,
    runs/biped_real/<stem>-onboard-md.csv + .json. Returns a summary. Raises on a CRC mismatch."""
    if crc is not None and zlib.crc32(data) != crc:
        raise ValueError(f"CRC mismatch: {zlib.crc32(data):08x} != {crc:08x}")
    frames = decode(data)
    jsonl = runs_dir / f"{stem}-md-offline.jsonl"
    write_jsonl(frames, jsonl)
    out = {"jsonl": str(jsonl), "frames": len(frames), "bytes": len(data), "crc_ok": crc is not None,
           "logs": [f["text"] for f in frames if f["type"] == "LogFrame"]}
    policies = policy_map() if policies is None else policies
    rows = to_csv_rows(frames, policies)
    ids = sorted({f["policy_id"] for f in frames if f["type"] == "BipedPolicyFrame"})
    out["policy_ids"] = [f"{i:08X}" for i in ids]
    out["unknown_policy_ids"] = [f"{i:08X}" for i in ids if i not in policies]
    if rows:
        import pandas as pd
        csv = runs_dir / "biped_real" / f"{stem}-onboard-md.csv"
        csv.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(csv, index=False)
        side = {"policies": {f"{k:08X}": v.get("source") for k, v in policies.items() if k in ids},
                "goal": [float(df.vx.max()), 0.0, 0.0], "exit_reason": "onboard", "src": str(jsonl), **(info or {})}
        csv.with_suffix(".json").write_text(json.dumps(side, indent=1))
        out["csv"] = str(csv)
        out["walk_s"] = float((df.vx != 0).sum() * 0.02)
    return out


def parse_partition(image: bytes) -> list[dict]:
    """The records in a raw read of the mdlog partition (scripts/read_md_flash_log.py): each {"seq", "length", "crc",
    "flags", "data", ...}. Also the 2026-11-12 layout's two slots where they still lie (seq from their generation,
    "legacy": True)."""
    out = []
    s = 0
    n = len(image) // SECTOR
    while s < n:
        base = s * SECTOR
        h = image[base:base + _HEADER.size]
        if len(h) < _HEADER.size:
            break
        f = _HEADER.unpack(h)
        magic, seq, length, crc, flags, boot_id, uptime_ms, kind, source, roles, _r, a, b, c, hcrc = f
        if magic == MAGIC_V2 and zlib.crc32(h[:-4]) == hcrc and 0 < length <= MAX_DATA:
            sectors = 1 + (length + SECTOR - 1) // SECTOR
            if s + sectors <= n:
                state = struct.unpack_from("<I", image, base + STATE_OFFSET)[0]
                out.append(dict(seq=seq, length=length, crc=crc, flags=flags, boot_id=f"{boot_id:08x}",
                                uptime_ms=uptime_ms, kind=kind, source=source, roles=roles,
                                policy_id=[f"{a:08X}", f"{b:08X}", f"{c:08X}"], listed=not state & 1,
                                downloaded=not state & 2, deleted=not state & 4, sector=s,
                                data=image[base + SECTOR:base + SECTOR + length]))
                s += sectors
                continue
        s += 1
    for slot in (0, 1):
        base = LEGACY_OFFSET + slot * 0x80000
        if base + 20 > len(image):
            continue
        magic, gen, length, crc, flags = struct.unpack_from("<5I", image, base)
        if magic == MAGIC_V1 and 0 < length <= 0x80000 - SECTOR:
            out.append(dict(seq=-gen, length=length, crc=crc, flags=flags, legacy=True, generation=gen,
                            data=image[base + SECTOR:base + SECTOR + length]))
    return sorted(out, key=lambda r: r["seq"])
