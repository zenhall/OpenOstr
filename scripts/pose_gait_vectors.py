#!/usr/bin/env python
"""Reference vectors for the native test of firmware/src/pose_gait.h, from ostrbot/pose_gait.py (the same law in
Python): a few parameter sets, each run over a made-up trunk pitch record at the board's cycle.
scripts/test_pose_gait_native.sh runs this and then the C++ against the file.

    python scripts/pose_gait_vectors.py --out-dir DIR      ->  DIR/pose_gait_vectors.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ostrbot.pose_gait import PoseGait, PoseGaitParams  # noqa: E402

G = PoseGaitParams
CASES = [
    G(f_mhz=3000, push_mm=2.0, lift_mm=4.0),                                                  # open loop, defaults
    G(f_mhz=3020, push_mm=2.0, push_w=170, lift_mm=13.0, lift_d=230, lift_w=340, roll_deg=-4.0, roll_ph_deg=148),
    G(f_mhz=3000, push_mm=2.0, lift_mm=4.0, kp=0.3, kd=0.3, x_max_mm=12.0),                   # with foot placement
    G(f_mhz=2500, push_mm=0.0, lift_mm=6.0, lift_d=0, lift_w=600, kp=3.0, kd=3.0, ki=1.0, x_max_mm=15.0),   # saturates
    G(f_mhz=500, push_mm=6.0, push_w=600, lift_mm=15.0, lift_d=500, lift_w=100, roll_deg=8.0, roll_ph_deg=359, ramp_ms=5000),
    G(f_mhz=5000, push_mm=1.0, push_w=100, lift_mm=3.0, lift_d=137, lift_w=233, ramp_ms=500, kp=-1.0, kd=0.5, ki=-0.2,
      x_max_mm=6.0),
    G(f_mhz=1777, lift_mm=5.0, ki=0.1, x_max_mm=8.0),                                         # the slow trim alone
]


def record(rng: np.random.Generator, seconds: float = 14.0):
    """(t_ms, pitch rad, rate rad/s, dt s) per cycle: a rock on a slow lean, cycles of 20-22 ms (the board's 21.2)."""
    t = 0.0
    rows = []
    amp, lean, ph = rng.uniform(0.01, 0.12), rng.uniform(-0.05, 0.08), rng.uniform(0, 6.28)
    while t < seconds:
        dt = rng.uniform(0.020, 0.022)
        w = 2 * np.pi * 1.8
        pitch = lean + 0.004 * t + amp * np.sin(w * t + ph) + rng.normal(0, 0.002)
        rate = amp * w * np.cos(w * t + ph) + rng.normal(0, 0.05)
        rows.append((int(round(t * 1000)), float(pitch), float(rate), float(dt)))
        t += dt
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(20261208)
    lines = [f"{len(CASES)}"]
    cycles = 0
    for p in CASES:
        assert p.valid(), p
        rows = record(rng)
        gait = PoseGait(p)
        lines.append(f"{p.f_mhz} {p.push_mm!r} {p.push_w} {p.lift_mm!r} {p.lift_d} {p.lift_w} {p.roll_deg!r} {p.roll_ph_deg} "
                     f"{p.ramp_ms} {p.kp!r} {p.kd!r} {p.ki!r} {p.x_max_mm!r} {len(rows)}")
        for t_ms, pitch, rate, dt in rows:
            # the board's arithmetic is float32: give it float32 inputs and say so here too
            pitch, rate, dt = float(np.float32(pitch)), float(np.float32(rate)), float(np.float32(dt))
            out = gait.step(t_ms, pitch, rate, dt)
            lines.append(f"{t_ms} {pitch!r} {rate!r} {dt!r} " + " ".join(repr(v) for v in out)
                         + f" {gait.x[0]!r} {gait.x[1]!r} {gait.bias!r}")
            cycles += 1
    out = Path(a.out_dir) / "pose_gait_vectors.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"{out}: {len(CASES)} cases, {cycles} cycles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
