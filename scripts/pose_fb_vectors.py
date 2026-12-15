#!/usr/bin/env python
"""Reference vectors for the native test of firmware/src/pose_fb.h, from ostrbot/pose_fb.py (the same law in Python):
a few parameter sets, each run over a made-up trunk pitch record at the board's cycle. scripts/test_pose_fb_native.sh
runs this and then the C++ against the file.

    python scripts/pose_fb_vectors.py --out-dir DIR      ->  DIR/pose_fb_vectors.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ostrbot.pose_fb import ANKLE, HIP, PoseFb, PoseFbParams  # noqa: E402

CASES = [
    PoseFbParams(pulse_deg=4.0, pulse_ms=100, pulse_every_ms=4000),                       # stage A: pulses only
    PoseFbParams(pulse_deg=-3.0, pulse_ms=200),                                           # one pulse
    PoseFbParams(kp=0.3, pulse_deg=4.0, pulse_ms=100, pulse_every_ms=4000),
    PoseFbParams(kd=0.08, pulse_deg=4.0, pulse_ms=100, pulse_every_ms=4000),
    PoseFbParams(kp=1.5, kd=0.15),                                                        # saturates the +-3 deg output
    PoseFbParams(kp=-0.6, hp_ms=300, pulse_deg=4.0, pulse_ms=100, pulse_every_ms=1000),   # the yielding term
    PoseFbParams(kp=0.7, kd=-0.04, pair=HIP, pulse_deg=2.0, pulse_ms=60, pulse_every_ms=2500),
    PoseFbParams(kp=0.5, kd=0.02, pair=ANKLE, hp_ms=5000),
]


def record(rng: np.random.Generator, seconds: float = 16.0):
    """(t_ms, pitch rad, rate rad/s, dt s) per cycle: a 1.8 Hz rock on a slow lean, cycles of 20-22 ms."""
    t = 0.0
    rows = []
    amp, lean, ph = rng.uniform(0.01, 0.12), rng.uniform(-0.05, 0.08), rng.uniform(0, 6.28)
    while t < seconds:
        dt = rng.uniform(0.020, 0.022)
        w = 2 * np.pi * 1.8
        pitch = lean + 0.01 * t + amp * np.sin(w * t + ph) + rng.normal(0, 0.002)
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
    for p in CASES:
        assert p.valid(), p
        rows = record(rng)
        fb = PoseFb(p)
        lines.append(f"{p.kp!r} {p.kd!r} {p.pair} {p.hp_ms} {p.pulse_deg!r} {p.pulse_ms} {p.pulse_every_ms} {len(rows)}")
        for t_ms, pitch, rate, dt in rows:
            # the board's arithmetic is float32: give it float32 inputs and say so here too
            pitch, rate, dt = float(np.float32(pitch)), float(np.float32(rate)), float(np.float32(dt))
            u = fb.step(t_ms, pitch, rate, dt)
            lines.append(f"{t_ms} {pitch!r} {rate!r} {dt!r} {u!r} {fb.fb!r} {fb.pulse!r}")
    out = Path(a.out_dir) / "pose_fb_vectors.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"{out}: {len(CASES)} cases, {len(lines) - 1 - len(CASES)} cycles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
