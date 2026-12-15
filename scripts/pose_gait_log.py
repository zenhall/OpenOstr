#!/usr/bin/env python
"""A POSE run with the stepping rhythm (firmware/src/pose_gait.h), read from the board's run log: how much of the rhythm
the joints and the feet really did, what the trunk did, the bus voltage, and whether any target was clamped
(docs/results/2026-12-08-hand-feedback-plan.md, section 7.5).

    python scripts/ostrbot_wifi.py logs get --new
    python scripts/pose_gait_log.py runs/<stamp>-run<N>-<boot>-md-offline.jsonl [...]   [--from S --to S] [--csv]

Times are seconds from the moment the pose was reached; the rhythm comes on at 3 s, ramps over its ramp_ms, and the
numbers are taken from 1 s after the ramp to 0.3 s before the record ends (--from / --to override). The rhythm's own
parameters come from the record's "pose gait:" / "pose step:" lines.

  joints   per leg joint, at the rhythm's frequency f: the command's and the encoder's amplitude (first harmonic) and
           the encoder's lag (ms); and the phase-folded cycle's peak-to-peak of both (the lift is not a sine: this is
           "how far it went"). Encoders do not see the structure's give beyond them.
  feet     the foot's height towards the trunk (mm, + = leg shorter; hip pitch, knee and ankle only, as dz) from the
           targets and from the encoders through the model's kinematics (models/robot_v16_flat), median per cycle of its
           highest and lowest; and the leg-length
           roll (what the trunk would roll if both feet stayed flat on the floor: atan of the height difference over
           the 100 mm between the feet, hip roll sway not included) against the IMU's roll at f: an IMU roll well
           above it means a foot is unloading.
  trunk    pitch (+ = leaning forward) and roll (+ = left side up) as the firmware reads them (gravity through the
           compiled IMU mount); pitch p-p, mean against the board's pitch0, drift (deg/s, linear fit), yaw rate.
  clamps   state frames flagged target-clamped / slew-saturated by BipedSafety, and targets at a compiled limit.
  replay   ostrbot/pose_gait.py run on the record's own pitch and rate: the targets the law asks for against the
           recorded ones (counts; a clamp or a different law shows here), the feet's fore-aft x and the lifts counted.
--csv writes the per-cycle numbers next to the log.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "scripts")]
from ostrbot import pose_gait_table as T  # noqa: E402
from ostrbot.pose_gait import ON_MS, PoseGait, PoseGaitParams  # noqa: E402
from pose_fb_log import SETUP_H, compiled_setup, load  # noqa: E402

FLAG_SLEW, FLAG_CLAMP = 1 << 5, 1 << 6
NAMES = ("L yaw", "L roll", "L pitch", "L knee", "L ankle", "R yaw", "R roll", "R pitch", "R knee", "R ankle", "neck")
SHOWN = (1, 2, 3, 4, 6, 7, 8, 9)
FEET_MM = 100.0


def compiled_limits(path: Path = SETUP_H) -> tuple[np.ndarray, np.ndarray]:
    text = path.read_text()
    text = text[text.index("MdRobotLimits"):]
    lo = np.array([int(re.search(rf"s\.lo\[{i}\] = (\d+);", text).group(1)) for i in range(11)])
    hi = np.array([int(re.search(rf"s\.hi\[{i}\] = (\d+);", text).group(1)) for i in range(11)])
    return lo, hi


def state_flags(path: Path) -> np.ndarray:
    """BipedSafety's flags of every state frame, in load()'s order."""
    import json
    return np.array([json.loads(line).get("flags", 0) for line in path.open() if '"BipedStateFrame"' in line], dtype=int)


def end_time(path: Path) -> float | None:
    """When the run left the pose (its next mode frame), s from the moment the pose was reached, as load()'s t."""
    import json
    first = pose = end = None
    for line in path.open():
        f = json.loads(line)
        if f["type"] == "BipedStateFrame" and first is None:
            first = f["t_us"]
        elif f["type"] == "BipedModeFrame":
            if pose is None and f["phase"] == 10:
                pose = f
            elif pose is not None and end is None and f["seq"] > pose["seq"]:
                end = f
    if first is None or pose is None or end is None:
        return None
    rel = lambda us: ((us - first) % (1 << 32)) * 1e-6          # noqa: E731
    return rel(end["t_us"]) - rel(pose["t_us"])


def params_of(logs: list[str]) -> tuple[PoseGaitParams | None, float | None]:
    """The rhythm's parameters from its four record lines (main.cpp StartRun), and the board's pitch0 (deg)."""
    v: dict = {}
    pitch0 = None
    for line in logs:
        if m := re.match(r"pose gait: f (\d+) push ([-+0-9.]+) lift ([-+0-9.]+)", line):
            v.update(f_mhz=int(m.group(1)), push_mm=float(m.group(2)), lift_mm=float(m.group(3)))
        elif m := re.match(r"pose gait: w (\d+) d (\d+) w (\d+) ramp (\d+)", line):
            v.update(push_w=int(m.group(1)), lift_d=int(m.group(2)), lift_w=int(m.group(3)), ramp_ms=int(m.group(4)))
        elif m := re.match(r"pose gait: roll ([-+0-9.]+) ph (\d+)", line):
            v.update(roll_deg=float(m.group(1)), roll_ph_deg=int(m.group(2)))
        elif m := re.match(r"pose step: kp ([-+0-9.]+) kd ([-+0-9.]+) ki ([-+0-9.]+) x ([-+0-9.]+)", line):
            v.update(kp=float(m.group(1)), kd=float(m.group(2)), ki=float(m.group(3)), x_max_mm=float(m.group(4)))
        elif m := re.match(r"pose gait on: pitch0 ([-+0-9.]+) deg", line):
            pitch0 = float(m.group(1))
    return (PoseGaitParams(**v) if "f_mhz" in v else None), pitch0


class Feet:
    """The foot's (x, z) in the trunk's frame (mm) from the leg joints, the model's kinematics (as pose_gait_table.py)."""

    def __init__(self):
        import mujoco
        import pose_gait_table as PT
        self.mj, self.PT = mujoco, PT
        self.m = mujoco.MjModel.from_xml_path(str(REPO_ROOT / PT.MODEL))
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in PT.JOINTS])

    def __call__(self, q: np.ndarray, side: str) -> np.ndarray:
        """q: (n, 11) joint angles, rad (policy order and signs) -> (n, 2) x, z mm."""
        return np.array([self.PT.foot(self.m, self.d, self.qadr, row, np.zeros(11), side)[:2] * 1e3 for row in q])


def harmonic(t: np.ndarray, y: np.ndarray, f: float) -> complex:
    """The first harmonic of y at f (complex amplitude: |.| is the sine's amplitude)."""
    y = y - y.mean()
    return complex(2.0 * np.mean(y * np.exp(-2j * np.pi * f * t)))


def folded(t: np.ndarray, y: np.ndarray, f: float, bins: int = 24) -> np.ndarray:
    """The mean cycle of y, phase-folded at f (bins over one period; empty bins nan)."""
    b = ((t * f) % 1.0 * bins).astype(int)
    return np.array([y[b == k].mean() if np.any(b == k) else np.nan for k in range(bins)])


def leg_cycles(t: np.ndarray, f: float, par: PoseGaitParams, s: int) -> np.ndarray:
    """Each sample's cycle number for leg s, the cycles cut half a period away from that leg's lift (so a lift and its
    landing fall in one cycle)."""
    return np.floor(t * f + 0.5 * s - (0.25 + par.lift_d / 1000.0) + 0.5).astype(int)


def per_cycle(c: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Median over whole cycles (c: cycle numbers) of each cycle's highest and lowest value."""
    hi = [y[c == k].max() for k in np.unique(c)[1:-1]]
    lo = [y[c == k].min() for k in np.unique(c)[1:-1]]
    return (float(np.median(hi)), float(np.median(lo))) if hi else (float("nan"), float("nan"))


def landing(z: np.ndarray, idx: np.ndarray) -> int | None:
    """In one cycle's samples idx: the first sample after the foot's highest where it is back below a quarter of it."""
    top = int(np.argmax(z[idx]))
    if z[idx][top] <= 0.0:
        return None
    after = np.flatnonzero(z[idx][top:] < 0.25 * z[idx][top])
    return int(idx[top + after[0]]) if len(after) else None


def replay(par: PoseGaitParams, t: np.ndarray, pitch: np.ndarray, rate: np.ndarray, default: np.ndarray, S: dict,
           shift_ms: int):
    """The law on the record's pitch and rate (rad, rad/s), its clock shifted by shift_ms: target counts, x, lifts."""
    g = PoseGait(par)
    want = np.zeros((len(t), 11)); xs = np.zeros((len(t), 2)); lifts = 0
    prev = None
    for k in range(len(t)):
        tm = int(round(t[k] * 1000)) + shift_ms
        dt = 0.02 if prev is None else t[k] - prev
        prev = t[k]
        was = list(g.live)
        offs = np.array(g.step(max(tm, 0), float(pitch[k]), float(rate[k]), float(dt)))
        lifts += sum(1 for s in (0, 1) if g.live[s] and not was[s])
        q = default + offs
        want[k] = S["zero"] + S["sign"] * q * S["cpr"]
        xs[k] = g.x
    return np.round(want), xs, lifts


def analyse(path: Path, t_from: float | None = None, t_to: float | None = None, csv: bool = False, feet: Feet | None = None,
            setup: Path = SETUP_H) -> str:
    L = load(path); S = compiled_setup(setup); lo, hi = compiled_limits(setup); t = L["t"]
    par, pitch0_board = params_of(L["logs"])
    if par is None:
        return f"{path.name}: no 'pose gait:' lines: not a run with the stepping rhythm"
    f = par.f_mhz / 1000.0
    slot = S["slot"]
    g = L["g"] @ S["mount"].T
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    pitch = np.arctan2(g[:, 0], -g[:, 2]); roll = np.arctan2(-g[:, 1], -g[:, 2])
    wt = L["w"] @ S["mount"].T
    rate, yaw_rate = wt[:, 1], wt[:, 2]
    tgt = L["target"][:, slot[:11]]; pos = L["pos"][:, slot[:11]]
    q_t = S["sign"] * (tgt - S["zero"]) / S["cpr"]; q_e = S["sign"] * (pos - S["zero"]) / S["cpr"]   # rad, policy joints
    on = ON_MS / 1e3; ramp_end = on + par.ramp_ms / 1e3
    a = t_from if t_from is not None else ramp_end + 1.0
    b = t_to if t_to is not None else t[-1] - 0.3
    rest = (t >= on - 1.0) & (t < on)
    w = (t >= a) & (t < b)
    gains = sorted({p for p, _ in L["gains"]}), sorted({d for _, d in L["gains"]})
    hold = t >= 0
    volt = L["volt"]
    out = [f"{path.name}",
           f"  servos P {'/'.join(map(str, gains[0]))} D {'/'.join(map(str, gains[1]))} | rhythm f {f:.3f} Hz push {par.push_mm:.2f} "
           f"(w {par.push_w / 1e3:.2f}) lift {par.lift_mm:.2f} (d {par.lift_d / 1e3:.2f} w {par.lift_w / 1e3:.2f}) roll {par.roll_deg:+.2f} "
           f"ph {par.roll_ph_deg} ramp {par.ramp_ms} ms | step kp {par.kp:+.2f} kd {par.kd:+.2f} ki {par.ki:+.2f} x {par.x_max_mm:.1f} mm",
           f"  held {t[-1]:.1f} s" + (f", ended: phase {L['end']['phase']} reason {L['end']['reason']}" if L["end"] else ", no end frame")
           + f" | bus {volt[hold].min():.1f}-{volt[hold].max():.1f} V over the hold"
           + (f", {volt[w].min():.1f}/{np.median(volt[w]):.1f}/{volt[w].max():.1f} V (min/median/max) in the window" if w.any() else "")]
    if not rest.any():
        out.append(f"  the pose was held for less than {on:.0f} s: no rhythm")
        return "\n".join(out)
    p0 = float(np.degrees(pitch[(t >= 2.0) & (t < on)].mean())) if np.any((t >= 2.0) & (t < on)) else float("nan")
    out.append(f"  rest (2-3 s): pitch {p0:+.2f} deg" + (f" (board's pitch0 {pitch0_board:+.2f})" if pitch0_board is not None else "")
               + f", roll {np.degrees(roll[rest]).mean():+.2f}")
    if w.sum() < 3 * max(1, int(1 / f / 0.021)):
        out.append(f"  window {a:.1f}-{b:.1f} s has fewer than three cycles: the record ends at {t[-1]:.1f} s")
        return "\n".join(out)
    tw = t[w] - on
    # Joints at the rhythm's frequency.
    rows = ["  joint      cmd amp  enc amp  gain  lag ms | cmd p-p  enc p-p (deg, folded cycle) | rest target-enc"]
    for j in SHOWN:
        ct = np.degrees(q_t[w, j]); ce = np.degrees(q_e[w, j])
        ht, he = harmonic(tw, ct, f), harmonic(tw, ce, f)
        lag = (np.angle(ht) - np.angle(he)) % (2 * np.pi)
        lag_ms = (lag if lag < 1.5 * np.pi else lag - 2 * np.pi) / (2 * np.pi * f) * 1e3
        ft, fe = folded(tw, ct, f), folded(tw, ce, f)
        rest_err = np.degrees(np.median(q_t[rest, j] - q_e[rest, j]))
        rows.append(f"  {NAMES[j]:8s}  {abs(ht):7.2f}  {abs(he):7.2f}  {abs(he) / abs(ht) if abs(ht) > 0.05 else float('nan'):4.2f}  "
                    f"{lag_ms:6.0f} | {np.nanmax(ft) - np.nanmin(ft):7.2f}  {np.nanmax(fe) - np.nanmin(fe):7.2f}"
                    f"                         | {rest_err:+5.2f}")
    out += rows
    # Feet.
    # Leg length only, what dz asks for: the hip yaws and rolls held at zero (a 3 deg hip roll alone moves a foot
    # about 1 mm up or down in the trunk's frame).
    feet = feet or Feet()
    zt, ze, xt, xe = {}, {}, {}, {}
    sagittal = lambda q: np.where(np.isin(np.arange(11), (0, 1, 5, 6)), 0.0, q)    # noqa: E731
    for s, side in ((0, "left"), (1, "right")):
        base_t = feet(sagittal(q_t[rest].mean(axis=0, keepdims=True)), side)[0]
        base_e = feet(sagittal(q_e[rest].mean(axis=0, keepdims=True)), side)[0]
        ft_, fe_ = feet(sagittal(q_t[w]), side) - base_t, feet(sagittal(q_e[w]), side) - base_e
        xt[s], zt[s], xe[s], ze[s] = ft_[:, 0], ft_[:, 1], fe_[:, 0], fe_[:, 1]
    cyc = {s: leg_cycles(tw, f, par, s) for s in (0, 1)}
    for s, side in ((0, "left "), (1, "right")):
        hi_t, lo_t = per_cycle(cyc[s], zt[s]); hi_e, lo_e = per_cycle(cyc[s], ze[s])
        out.append(f"  {side} foot height (mm, + = up): command {hi_t:+5.1f} / {lo_t:+5.1f}, encoders {hi_e:+5.1f} / {lo_e:+5.1f} "
                   f"(per cycle, highest / lowest; median) -> {hi_e / hi_t if hi_t > 0.5 else float('nan'):.0%} of the lift")
    if par.x_max_mm:
        # Where each foot comes down fore-aft (the commanded foot where the targets land, the real one where the
        # encoders land: they lag), against the trunk's pitch error while it was steered (the commanded foot above half
        # its lift): the law asks for kp * 107 mm/rad = kp * 1.87 mm/deg plus the rate term; the encoders' slope says
        # whether the feet really go that way (the hanging direction check).
        e_deg = np.degrees(pitch[w]) - (pitch0_board if pitch0_board is not None else p0)
        for s, side in ((0, "left "), (1, "right")):
            rows_ = []
            for k in np.unique(cyc[s])[1:-1]:
                idx = np.flatnonzero(cyc[s] == k)
                steer = idx[zt[s][idx] > 0.5 * par.lift_mm]
                lt, le = landing(zt[s], idx), landing(ze[s], idx)
                if len(steer) and lt is not None and le is not None:
                    rows_.append((e_deg[steer].mean(), xt[s][lt], xe[s][le]))
            r_ = np.array(rows_)
            if len(r_) >= 4 and np.ptp(r_[:, 0]) >= 0.5:
                st = np.polyfit(r_[:, 0], r_[:, 1], 1)[0]; se = np.polyfit(r_[:, 0], r_[:, 2], 1)[0]
                out.append(f"  {side} foot x where it lands vs pitch error: command {st:+.2f} mm/deg, encoders {se:+.2f} mm/deg "
                           f"(law kp {par.kp * 1.8675:+.2f}; {len(r_)} lifts, pitch error {r_[:, 0].min():+.1f}..{r_[:, 0].max():+.1f} deg)")
            else:
                out.append(f"  {side} foot x where it lands: {len(r_)} lifts, pitch error range "
                           f"{np.ptp(r_[:, 0]) if len(r_) else 0.0:.1f} deg: too little to read a direction")
    # Trunk.
    pw, rw = np.degrees(pitch[w]), np.degrees(roll[w])
    geo = np.degrees(-np.arctan2(ze[0] - ze[1], FEET_MM))                  # left shorter -> left side down -> roll < 0
    hr, hg = harmonic(tw, rw, f), harmonic(tw, geo, f)
    slope = np.polyfit(t[w], pw, 1)[0]
    pp = lambda x: float(np.percentile(x, 97) - np.percentile(x, 3))       # noqa: E731
    out.append(f"  trunk pitch: p-p {pp(pw):.1f} deg, mean {pw.mean() - p0:+.2f} vs rest, drift {slope:+.2f} deg/s, range "
               f"{pw.min():+.1f}..{pw.max():+.1f} | yaw rate {np.degrees(yaw_rate[w]).mean():+.1f} deg/s")
    out.append(f"  trunk roll: p-p {pp(rw):.1f} deg, at f {abs(hr):.1f} deg (leg-length roll from the encoders {abs(hg):.1f}, "
               f"IMU leads it by {np.degrees(np.angle(hr / hg)) if abs(hg) > 0.05 else float('nan'):+.0f} deg) | IMU roll / leg-length roll "
               f"{abs(hr) / abs(hg) if abs(hg) > 0.05 else float('nan'):.2f}")
    # Clamps.
    flags = state_flags(path)
    at_lim = np.any((tgt <= lo[slot[:11]]) | (tgt >= hi[slot[:11]]), axis=1)
    out.append(f"  clamps over the hold: target-clamped {int(np.sum((flags[hold] & FLAG_CLAMP) != 0))}, slew-saturated "
               f"{int(np.sum((flags[hold] & FLAG_SLEW) != 0))}, a target at a compiled limit {int(np.sum(at_lim[hold]))} (of {int(hold.sum())} frames)")
    # Replay of the law.
    default = np.array([0.0, 0.0, *T.POSE, 0.0, 0.0, *(-v for v in T.POSE), 0.0])   # the only pose the board runs the rhythm on
    t_end = end_time(path)
    after = (t >= on - 1.5) & (t < (t_end if t_end is not None else np.inf))   # the frames after the run's end are not the law's
    best = None
    for shift in range(-25, 26, 1):
        want, xs, lifts = replay(par, t[hold], pitch[hold], rate[hold], default, S, shift)
        sel = after[hold]
        for lagf in (0, 1):
            d = np.abs(want[: len(want) - lagf][sel[: len(want) - lagf]] - tgt[hold][lagf:][sel[: len(want) - lagf]])
            score = float(np.median(d.max(axis=1))) if len(d) else 1e9
            if best is None or score < best[0]:
                best = (score, shift, lagf, float(d.max()) if len(d) else float("nan"), xs, lifts)
    score, shift, lagf, worst, xs, lifts = best
    out.append(f"  law replay: recorded targets vs the law on the record's pitch/rate, median of the per-frame worst joint "
               f"{score:.1f} counts, worst {worst:.0f} (clock {shift:+d} ms, {lagf} frame later)")
    if par.x_max_mm:
        xw = xs[w[hold]]
        out.append(f"  foot x (replay, mm, + = forward): left {xw[:, 0].mean():+.1f} ({xw[:, 0].min():+.1f}..{xw[:, 0].max():+.1f}), "
                   f"right {xw[:, 1].mean():+.1f} ({xw[:, 1].min():+.1f}..{xw[:, 1].max():+.1f}), {lifts} lifts counted over the hold")
    if csv:
        out_p = path.with_name(path.stem + "-posegait.csv")
        full = lambda z: np.where(w, np.interp(t, t[w], z), np.nan)          # noqa: E731
        np.savetxt(out_p, np.c_[t, np.degrees(pitch), np.degrees(roll), np.degrees(rate), full(zt[0]), full(ze[0]), full(zt[1]),
                                full(ze[1]), xs if len(xs) == len(t) else np.full((len(t), 2), np.nan), volt],
                   delimiter=",", fmt="%.4f", comments="",
                   header="t,pitch_deg,roll_deg,pitch_rate_dps,zL_cmd_mm,zL_enc_mm,zR_cmd_mm,zR_enc_mm,xL_mm,xR_mm,volt")
        out.append(f"  -> {out_p.relative_to(REPO_ROOT) if out_p.is_relative_to(REPO_ROOT) else out_p}")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--from", dest="t_from", type=float, default=None, help="window start, s from the pose (default: ramp end + 1 s)")
    ap.add_argument("--to", dest="t_to", type=float, default=None, help="window end, s from the pose (default: record end - 0.3 s)")
    ap.add_argument("--csv", action="store_true")
    ap.add_argument("--setup", type=Path, default=SETUP_H,
                    help="the md_robot_setup.h the board was built with (zeros, limits); default: the working tree's. For a record made on another image, the copy saved with it in runs/onboard_images/<image>/")
    a = ap.parse_args()
    feet = None
    for p in a.logs:
        try:
            feet = feet or Feet()
            print(analyse(Path(p), a.t_from, a.t_to, a.csv, feet, a.setup))
        except ValueError as e:
            print(f"{p}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
