#!/usr/bin/env python3
"""One row per logged point for train_md.py logs: iteration, reward, episode length, the terms that decide stepping or standing.

    progress.py LOG [LOG ...] [--every N]
"""
import re
import sys
from pathlib import Path

KEYS = {"Mean reward": "rew", "Mean episode length": "len", "Mean action std": "std", "Episode_Reward/air_time": "air",
        "Episode_Reward/track_linear_velocity": "lin", "Episode_Reward/track_angular_velocity": "ang", "Episode_Reward/upright": "up",
        "Episode_Reward/pose": "pose", "Episode_Reward/action_rate_l2": "rate", "Metrics/air_time_mean": "air_s", "Metrics/peak_height_mean": "peak",
        "Episode_Termination/fell_over": "fell", "Episode_Termination/too_low": "low", "Episode_Termination/time_out": "t_out", "Steps per second": "sps"}


def parse(path: Path):
    rows, cur = [], None
    for line in path.read_text(errors="ignore").splitlines():
        m = re.search(r"Learning iteration (\d+)/(\d+)", line)
        if m:
            cur = {"it": int(m.group(1))}
            rows.append(cur)
            continue
        if cur is None:
            continue
        for k, short in KEYS.items():
            if k + ":" in line:
                try:
                    cur[short] = float(line.split(":")[-1].strip())
                except ValueError:
                    pass
    return rows


def main() -> None:
    args = sys.argv[1:]
    every = 100
    if "--every" in args:
        i = args.index("--every")
        every = int(args[i + 1])
        del args[i:i + 2]
    for p in args:
        rows = parse(Path(p))
        print(f"== {Path(p).stem}: {len(rows)} iterations")
        cols = list(KEYS.values())
        print("   it " + " ".join(f"{c:>7s}" for c in cols))
        last = rows[-1]["it"] if rows else 0
        for r in rows:
            if r["it"] % every == 0 or r["it"] == last:
                print(f"{r['it']:5d} " + " ".join(f"{r.get(c, float('nan')):7.3f}" if c != "sps" else f"{r.get(c, 0):7.0f}" for c in cols))


if __name__ == "__main__":
    main()
