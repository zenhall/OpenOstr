#!/usr/bin/env python
"""A POSE run with the standing feedback test (firmware/src/pose_fb.h), read from the board's run log: per pulse, how far
the trunk pitches and how fast it settles, in the same windows as the simulation's prediction
(runs/diag_1208_hand/hand_fb.py robot; docs/results/2026-12-08-hand-feedback-plan.md §2.1).

    python scripts/ostrbot_wifi.py logs get --new
    python scripts/pose_fb_log.py runs/<stamp>-run<N>-<boot>-md-offline.jsonl [...]   [--csv]

Trunk pitch and pitch rate are computed as the firmware does: gravity and the cycle's mean gyro through the compiled IMU
mount (firmware/onboard/md_robot_setup.h), pitch = atan2(g_x, -g_z), + = leaning forward. The offset the board added is
read back from the pair's targets. --csv writes t, pitch, rate, u and the pair's encoder angles next to the log.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from ostrbot.pose_fb import HIP, JOINTS, ON_MS, PULSE_AT_MS  # noqa: E402

SETUP_H = REPO_ROOT / "firmware" / "onboard" / "md_robot_setup.h"
PHASE_POSE = 10
GRAVITY_SCALE, GYRO_SCALE = 10000.0, 1000.0


def compiled_setup(path: Path = SETUP_H) -> dict:
    text = path.read_text()
    arr = lambda name, n: np.array([float(re.search(rf"s\.{name}\[{i}\] = ([-+0-9.eE]+)", text).group(1)) for i in range(n)])  # noqa: E731
    return dict(cpr=float(re.search(r"s\.counts_per_rad = ([-+0-9.eE]+)", text).group(1)), zero=arr("zero", 11), sign=arr("sign", 11),
                slot=arr("slot", 11).astype(int), mount=arr("mount", 9).reshape(3, 3))


def load(path: Path) -> dict:
    frames = [json.loads(line) for line in path.open()]
    st = [f for f in frames if f["type"] == "BipedStateFrame"]
    if not st:
        raise ValueError("no state frames")
    t_us = np.array([f["t_us"] for f in st], dtype=np.int64)
    t = np.concatenate([[0], np.cumsum(np.diff(t_us) % (1 << 32))]) * 1e-6        # micros() wraps at 2^32
    modes = [f for f in frames if f["type"] == "BipedModeFrame"]
    pose = [m for m in modes if m["phase"] == PHASE_POSE]
    if not pose:
        raise ValueError("the run never reached the pose (no mode frame with phase pose)")
    t_pose = ((pose[0]["t_us"] - int(t_us[0])) % (1 << 32)) * 1e-6
    after = [m for m in modes if m["seq"] > pose[0]["seq"]]
    return dict(t=t - t_pose, pos=np.array([f["pos"] for f in st], float), target=np.array([f["target"] for f in st], float),
                g=np.array([f["gravity"] for f in st], float) / GRAVITY_SCALE, w=np.array([f["gyro"] for f in st], float) / GYRO_SCALE,
                volt=np.array([f["volt_dv"] for f in st], float) / 10.0, logs=[f["text"] for f in frames if f["type"] == "LogFrame"],
                gains=[(f["p"], f["d"]) for f in frames if f["type"] == "BipedServoGainsFrame"], end=after[0] if after else None)


def params_of(logs: list[str]) -> dict:
    p = dict(pair="ankle", kp=0.0, kd=0.0, hp_ms=0, pulse_deg=0.0, pulse_ms=0, every_ms=0, pitch0=None)
    for line in logs:
        if m := re.match(r"pose fb: (ankle|hip) kp ([-+0-9.]+) kd ([-+0-9.]+) hp (\d+) ms", line):
            p.update(pair=m.group(1), kp=float(m.group(2)), kd=float(m.group(3)), hp_ms=int(m.group(4)))
        elif m := re.match(r"pose fb: pulse ([-+0-9.]+) deg (\d+) ms every (\d+)", line):
            p.update(pulse_deg=float(m.group(1)), pulse_ms=int(m.group(2)), every_ms=int(m.group(3)))
        elif m := re.match(r"pose fb on: pitch0 ([-+0-9.]+) deg", line):
            p["pitch0"] = float(m.group(1))
    return p


def ring(t: np.ndarray, pitch: np.ndarray, s: float) -> tuple[float, float, list[tuple[float, float]]]:
    """The trunk's ring-down after the pulse at s: its extrema (s after the pulse, deg from where it settles), and from
    them the frequency and the damping ratio (decay per half cycle). The first extremum is the forced swing: left out
    of the two numbers when there are enough others. nan when fewer than three extrema stand out of the noise."""
    w = np.where((t >= s + 0.1) & (t < s + 3.5))[0]; end = (t >= s + 3.0) & (t < s + 3.9)
    if len(w) < 100 or not end.any():
        return float("nan"), float("nan"), []
    y = pitch[w] - pitch[end].mean(); out: list[tuple[float, float]] = []
    for i in range(2, len(y) - 2):
        if abs(y[i]) > 0.12 and y[i] * (y[i] - y[i - 2]) > 0 and (y[i] >= y[i - 2:i + 3].max() or y[i] <= y[i - 2:i + 3].min()):
            if not out or t[w[i]] - s - out[-1][0] > 0.12:
                out.append((float(t[w[i]] - s), float(y[i])))
    use = out[1:] if len(out) >= 5 else out
    if len(use) < 3:
        return float("nan"), float("nan"), out
    n = len(use) - 1; ratio = (abs(use[-1][1]) / abs(use[0][1])) ** (1.0 / n); ln = -np.log(max(ratio, 1e-6))
    return n / (2.0 * (use[-1][0] - use[0][0])), float(ln / np.hypot(np.pi, ln)), out


def analyse(path: Path, csv: bool = False) -> str:
    L = load(path); S = compiled_setup(); par = params_of(L["logs"]); t = L["t"]
    g = L["g"] @ S["mount"].T
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    pitch = np.degrees(np.arctan2(g[:, 0], -g[:, 2])); roll = np.degrees(np.arctan2(-g[:, 1], -g[:, 2]))
    rate = np.degrees((L["w"] @ S["mount"].T)[:, 1])
    (jl, jr), (sl, sr) = JOINTS[HIP if par["pair"] == "hip" else 0]
    deg = lambda counts, j: S["sign"][j] * counts / S["cpr"] * 57.29578          # noqa: E731  counts -> joint deg (policy sign)
    quiet = (t >= 1.0) & (t < ON_MS / 1e3 - 0.1)
    if not quiet.any():
        return f"{path.name}: the pose was held for less than {ON_MS / 1e3:.0f} s"
    u = np.zeros(len(t)); enc = np.zeros(len(t))
    for j, s in ((jl, sl), (jr, sr)):
        tg, ps = L["target"][:, S["slot"][j]], L["pos"][:, S["slot"][j]]
        u += 0.5 * s * deg(tg - np.median(tg[quiet]), j)
        enc += 0.5 * s * deg(ps - np.median(ps[quiet]), j)
    w = lambda a, b, x=pitch: x[(t >= a) & (t < b)]                              # noqa: E731
    p_gain, d_gain = (sorted(set(x)) for x in zip(*L["gains"])) if L["gains"] else ([], [])
    head = (f"{path.name}\n  servos P {'/'.join(map(str, p_gain))} D {'/'.join(map(str, d_gain))}, {L['volt'][t >= 0].min():.1f}-{L['volt'][t >= 0].max():.1f} V | "
            f"{par['pair']} kp {par['kp']:+.3f} kd {par['kd']:+.4f} hp {par['hp_ms']} ms, pulse {par['pulse_deg']:+.1f} deg {par['pulse_ms']} ms every {par['every_ms']} ms | "
            f"held {t[-1]:.1f} s" + (f", ended: phase {L['end']['phase']} reason {L['end']['reason']}" if L["end"] else ""))
    rest = f"  rest pitch {w(2, 3).mean():+.2f} deg (roll {w(2, 3, roll).mean():+.2f}), pitch p-p 3.5-5 s {np.ptp(w(3.5, 5)) if len(w(3.5, 5)) else float('nan'):.2f}"
    if par["pitch0"] is not None:
        rest += f", board's pitch0 {par['pitch0']:+.2f}"
    lines = [head, rest]
    t0 = PULSE_AT_MS / 1e3; every = par["every_ms"] / 1e3
    if par["pulse_ms"] and t[-1] > t0 + 0.4:
        n = int((t[-1] - t0) // every) + 1 if every else 1
        rows = {+1: [], -1: []}; rings = []
        for k in range(n):
            s = t0 + k * every; sg = (1 if k % 2 == 0 else -1) * (1 if par["pulse_deg"] > 0 else -1)
            if t[-1] < s + 0.4:                                                  # a record that ends inside a pulse's first 0.4 s
                break
            base = w(s - 0.3, s).mean()
            first = w(s + 0.1, s + 0.4).mean() - base                            # where the trunk went right after the pulse
            seen_u = w(s, s + par["pulse_ms"] / 1e3 + 0.02, u); seen_e = w(s, s + 0.4, enc)
            win = [np.ptp(w(s + a, s + b)) if t[-1] >= s + b else np.nan for a, b in ((0, 1), (2, 3), (3, 4))]
            if not np.isnan(win[0]):                                             # a fall inside the first second: listed, not averaged
                rows[sg].append(win)
            lines.append(f"  pulse {k + 1:2d} at {s:5.1f} s {'fwd ' if sg > 0 else 'back'}: target offset peak {seen_u[np.abs(seen_u).argmax()]:+.1f} deg, "
                         f"encoders peak {seen_e[np.abs(seen_e).argmax()]:+.1f}, trunk first goes {first:+.2f} deg "
                         f"({'as commanded' if first * sg > 0.1 else 'OPPOSITE to the command' if first * sg < -0.1 else 'no clear move'}); "
                         f"p-p {win[0]:4.1f} / {win[1]:4.1f} / {win[2]:4.1f}")
            hz, zeta, ex = ring(t, pitch, s)
            if ex:
                lines[-1] += f"; ring {hz:.2f} Hz zeta {zeta:.2f}" if not np.isnan(hz) else "; no ring"
                lines.append("      extrema (s after: deg) " + " ".join(f"{a:.2f}:{b:+.1f}" for a, b in ex[:9]))
                if not np.isnan(hz):
                    rings.append((hz, zeta))
        txt = []
        for sg, name in ((+1, "fwd pulses"), (-1, "back pulses")):
            if rows[sg]:
                r = np.array(rows[sg]); m = [np.nanmedian(c) if not np.isnan(c).all() else np.nan for c in r.T]
                txt.append(f"{name} ({len(rows[sg])}) {m[0]:4.1f}/{m[1]:4.1f}/{m[2]:4.1f}")
        rg = (f"ring {np.median([r[0] for r in rings]):.2f} Hz, zeta {np.median([r[1] for r in rings]):.2f} (median of {len(rings)})"
              if rings else "no ring read")
        lines.append("  " + " ; ".join(txt) + f" deg p-p (0-1 / 2-3 / 3-4 s after) | {rg} | u max {np.abs(u[t >= 0]).max():.1f} | "
                     f"pitch range {pitch[t >= 0].min():+.1f}..{pitch[t >= 0].max():+.1f}")
        err = [S["sign"][j] * (np.median(L["target"][quiet, j]) - np.median(L["pos"][quiet, j])) / S["cpr"] * 57.29578 for j in range(len(S["sign"]))]
        lines.append("  rest target - encoder (deg, policy joints): " + " ".join(f"{e:+.1f}" for e in err))
    else:
        lines.append(f"  no pulses in this run; pitch std from 3 s {w(3, 1e9).std():.3f} deg, range {w(0, 1e9).min():+.2f}..{w(0, 1e9).max():+.2f}")
    if csv:
        out = path.with_name(path.stem + "-posefb.csv")
        np.savetxt(out, np.c_[t, pitch, roll, rate, u, enc, L["volt"]], delimiter=",", fmt="%.4f", comments="",
                   header="t,pitch_deg,roll_deg,pitch_rate_dps,u_deg,pair_enc_deg,volt")
        lines.append(f"  -> {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--csv", action="store_true")
    a = ap.parse_args()
    for p in a.logs:
        try:
            print(analyse(Path(p), a.csv))
        except ValueError as e:
            print(f"{p}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
