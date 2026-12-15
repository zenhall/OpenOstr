"""scripts/pose_gait_log.py on a made-up record: the board's frames for a POSE with the stepping rhythm, targets made by
the law itself (ostrbot/pose_gait.py) from the record's own IMU numbers, encoders that follow them at 0.7 of the size
and 40 ms late. The script must read back that gain and lag, replay the law to the count, and report no clamps."""

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pose_gait_log as PGL  # noqa: E402

from ostrbot import pose_gait_table as T  # noqa: E402
from ostrbot.pose_gait import PoseGait, PoseGaitParams  # noqa: E402

PAR = PoseGaitParams(f_mhz=3000, push_mm=2.0, lift_mm=6.0, roll_deg=3.0, roll_ph_deg=90, kp=0.3, kd=0.3, x_max_mm=12.0)
GAIN, LAG = 0.7, 0.040


def make_record(path: Path, S: dict) -> None:
    default = np.array([0.0, 0.0, *T.POSE, 0.0, 0.0, *(-v for v in T.POSE), 0.0])
    t0_us = 5_000_000
    ts = np.arange(-0.6, 12.0, 0.021)
    frames = [dict(type="BipedModeFrame", seq=1, t_us=t0_us - 1_500_000, phase=1, reason=1)]
    frames += [dict(type="BipedServoGainsFrame", slot=j, p=16000, d=600) for j in range(11)]
    frames += [dict(type="LogFrame", level=1, text=x) for x in (
        f"pose gait: f {PAR.f_mhz} push {PAR.push_mm:.2f} lift {PAR.lift_mm:.2f}",
        f"pose gait: w {PAR.push_w} d {PAR.lift_d} w {PAR.lift_w} ramp {PAR.ramp_ms}",
        f"pose gait: roll {PAR.roll_deg:+.2f} ph {PAR.roll_ph_deg}",
        f"pose step: kp {PAR.kp:+.2f} kd {PAR.kd:+.2f} ki {PAR.ki:+.2f} x {PAR.x_max_mm:.1f}")]
    frames.append(dict(type="BipedModeFrame", seq=2, t_us=t0_us, phase=PGL.PHASE_POSE if hasattr(PGL, "PHASE_POSE") else 10, reason=2))
    g = PoseGait(PAR)
    offs_hist = []
    seq = 3
    for k, t in enumerate(ts):
        lean = 0.04 * min(1.0, (t - 3.0) / 3.0) if t > 3.0 else 0.0     # leans forward once the rhythm runs
        theta = 0.02 + lean + 0.01 * math.sin(2 * math.pi * 1.1 * t)
        rate = (0.04 / 3.0 if 3.0 < t < 6.0 else 0.0) + 0.01 * 2 * math.pi * 1.1 * math.cos(2 * math.pi * 1.1 * t)
        phi = 0.05 * math.sin(2 * math.pi * 3.0 * (t - 3.0)) if t > 3.0 else 0.0
        gv = np.array([math.sin(theta) * math.cos(phi), -math.sin(phi), -math.cos(theta) * math.cos(phi)])
        gq = np.round(gv * 1e4).astype(int); wq = np.round(np.array([0.0, rate, 0.0]) * 1e3).astype(int)
        gn = gq / np.linalg.norm(gq)
        pitch = math.atan2(gn[0], -gn[2]); r = wq[1] / 1e3
        if t >= 0:
            dt = 0.02 if not offs_hist else t - offs_hist[-1][0]
            offs = np.array(g.step(int(round(t * 1000)), pitch, r, dt))
        else:
            offs = np.zeros(11)
        offs_hist.append((t, offs))
        tgt = np.round(S["zero"] + S["sign"] * (default + offs) * S["cpr"]).astype(int)
        # encoders: GAIN of the offset, LAG late
        past = np.array([o for (tt, o) in offs_hist if tt <= t - LAG] or [np.zeros(11)])[-1]
        if k > 0 and offs_hist[-2][0] <= t - LAG < t:
            (ta, oa), (tb, ob) = offs_hist[-2], offs_hist[-1]
            past = oa + (ob - oa) * (t - LAG - ta) / (tb - ta)
        else:
            ts_ = np.array([tt for tt, _ in offs_hist]); os_ = np.array([o for _, o in offs_hist])
            past = np.array([np.interp(t - LAG, ts_, os_[:, j]) for j in range(11)])
        pos = np.round(S["zero"] + S["sign"] * (default + GAIN * past) * S["cpr"]).astype(int)
        pos15 = list(map(int, pos)) + [1500] * 4; tgt15 = list(map(int, tgt)) + [1500] * 4
        frames.append(dict(type="BipedStateFrame", seq=seq, t_us=int(t0_us + round(t * 1e6)) % (1 << 32), pos=pos15, target=tgt15,
                           gravity=list(map(int, gq)), gyro=list(map(int, wq)), volt_dv=74, flags=139))
        seq += 1
    frames.append(dict(type="BipedModeFrame", seq=seq, t_us=t0_us + 12_100_000, phase=11, reason=22))
    path.write_text("\n".join(json.dumps(f) for f in frames) + "\n")


def test_reads_back_gain_lag_and_replays(tmp_path, monkeypatch):
    real = PGL.compiled_setup()
    S = dict(real, mount=np.eye(3))                       # the made-up IMU sits square in the trunk
    monkeypatch.setattr(PGL, "compiled_setup", lambda *a, **k: S)
    path = tmp_path / "20261208-000000-run999-00000000-md-offline.jsonl"
    make_record(path, S)
    txt = PGL.analyse(path)
    print(txt)
    assert "servos P 16000 D 600" in txt and "f 3.000 Hz" in txt and "kp +0.30" in txt
    knee = re.search(r"L knee\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(-?\d+)", txt)
    assert knee and float(knee.group(3)) == pytest.approx(GAIN, abs=0.03) and abs(int(knee.group(4)) - LAG * 1e3) <= 4
    for side in ("left ", "right"):
        m = re.search(rf"{side} foot height .* -> (\d+)% of the lift", txt)
        assert m and 55 <= int(m.group(1)) <= 85                 # the foot's height is not linear in the joints: about 0.7
    m = re.search(r"median of the per-frame worst joint ([\d.]+) counts, worst (\d+) \(clock ([-+]\d+) ms, (\d) frame later\)", txt)
    assert m and float(m.group(1)) <= 0.5 and int(m.group(2)) <= 1 and m.group(3) == "+0" and m.group(4) == "0"
    assert "target-clamped 0, slew-saturated 0, a target at a compiled limit 0" in txt
    x = re.search(r"foot x \(replay, mm, \+ = forward\): left ([-+][\d.]+)", txt)
    assert x and float(x.group(1)) > 0.5                         # leaning 2.3 deg further forward: the feet go forward
    for side in ("left ", "right"):                              # the direction check: forward lean, feet forward
        d = re.search(rf"{side} foot x where it lands vs pitch error: command ([-+][\d.]+) mm/deg, encoders ([-+][\d.]+)", txt)
        assert d and float(d.group(1)) == pytest.approx(0.3 * 1.8675, abs=0.15) and float(d.group(2)) == pytest.approx(GAIN * float(d.group(1)), abs=0.12)
    roll = re.search(r"trunk roll: p-p ([\d.]+) deg, at f ([\d.]+) deg", txt)
    assert roll and float(roll.group(2)) == pytest.approx(math.degrees(0.05), abs=0.3)
