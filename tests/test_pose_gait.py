"""POSE's stepping rhythm with foot placement, Python side (ostrbot/pose_gait.py): limits, the law's properties, the
/run form and what the firmware can take of it (body size, error texts). Parity with the firmware's pose_gait.h is
scripts/test_pose_gait_native.sh's job."""

import math
import re
from pathlib import Path
from urllib.parse import urlencode

import pytest

from ostrbot import pose_gait_table as T
from ostrbot.pose_fb import PoseFbParams
from ostrbot.pose_gait import (COM_MM, K_MAX, KI_MAX, LIFT_MAX_MM, ON_MS, PUSH_MAX_MM, RAMP_MAX_MS, ROLL_MAX_DEG,
                               SLEW_MM_S, W0, X_MAX_MM, PoseGait, PoseGaitParams, leg, pose_matches)
from ostrbot.robot_wifi import Robot

ROOT = Path(__file__).resolve().parents[1]
NET_SERVER = ROOT / "firmware" / "src" / "net_server.cpp"
G = PoseGaitParams


def base(**kw) -> PoseGaitParams:
    return G(**{"f_mhz": 3000, "push_mm": 2.0, "lift_mm": 4.0, **kw})


def run(gait: PoseGait, t0: int, t1: int, pitch=0.0, rate=0.0, dt_ms: int = 20):
    """Steps from t0 to t1 (ms); per cycle (t, offsets, dz, x, bias)."""
    rows = []
    for t in range(t0, t1, dt_ms):
        out = gait.step(t, pitch(t) if callable(pitch) else pitch, rate, dt_ms / 1000)
        rows.append((t, out, list(gait.dz), list(gait.x), gait.bias))
    return rows


def test_limits():
    assert not G().any() and not G().valid()
    assert base().valid()
    assert not G(push_mm=2.0).valid()                                   # a size without the rhythm itself
    assert not base(f_mhz=499).valid() and not base(f_mhz=5001).valid()
    assert G(f_mhz=500).valid() and G(f_mhz=5000).valid()
    assert not base(push_mm=PUSH_MAX_MM + 0.01).valid() and not base(push_mm=-0.1).valid()
    assert not base(lift_mm=LIFT_MAX_MM + 0.01).valid() and not base(lift_mm=float("nan")).valid()
    assert not base(push_w=99).valid() and not base(lift_w=601).valid() and not base(lift_d=501).valid()
    assert base(roll_deg=-ROLL_MAX_DEG, roll_ph_deg=359).valid()
    assert not base(roll_deg=ROLL_MAX_DEG + 0.1).valid() and not base(roll_ph_deg=360).valid()
    assert not base(ramp_ms=499).valid() and not base(ramp_ms=RAMP_MAX_MS + 1).valid()
    assert not base(kp=0.3).valid()                                     # gains without a range
    assert not base(x_max_mm=12.0).valid()                              # a range without gains
    assert base(kp=0.3, kd=0.3, x_max_mm=12.0).valid()
    assert base(kp=-K_MAX, kd=K_MAX, ki=-KI_MAX, x_max_mm=X_MAX_MM).valid()
    assert not base(kp=K_MAX + 0.01, x_max_mm=12.0).valid() and not base(ki=KI_MAX + 0.01, x_max_mm=12.0).valid()
    assert not base(kp=0.3, x_max_mm=X_MAX_MM + 0.1).valid()
    # the largest heights a valid request can ask for are inside the leg table
    assert -PUSH_MAX_MM >= T.DZ_MIN and LIFT_MAX_MM <= T.DZ_MIN + T.DZ_STEP * (T.N - 1)
    with pytest.raises(ValueError):
        PoseGait(base(lift_mm=20.0))


def test_table_and_pose():
    out = [0.0] * 11
    leg(0.0, 0.0, 0, out)
    leg(0.0, 0.0, 1, out)
    assert out == [0.0] * 11
    leg(8.0, 0.0, 0, out)
    leg(8.0, 0.0, 1, out)
    assert all(out[2 + k] * T.POSE[k] > 0 for k in range(3))           # shorter: the pose's own fold, further
    assert all(out[7 + k] == -out[2 + k] for k in range(3))            # the right leg mirrored
    assert 0.25 < abs(out[3]) < 0.45                                   # 8 mm is about 19 deg of knee
    pose = [0, 0, *T.POSE, 0, 0, *(-v for v in T.POSE), 0]
    assert pose_matches(pose)
    pose[3] += 0.01
    assert not pose_matches(pose)


def test_rhythm():
    g = PoseGait(base(roll_deg=4.0, roll_ph_deg=90))
    before = run(g, 0, ON_MS, pitch=0.03, rate=0.5)
    assert all(o == [0.0] * 11 for _, o, *_ in before)                 # nothing before the rhythm comes on
    g.step(ON_MS, 0.05, 0.0, 0.02)
    assert g.just_on and g.pitch0 == pytest.approx(0.03)               # the mean of 2..3 s
    rows = run(g, ON_MS + 3000, ON_MS + 3000 + 1000, dt_ms=1)          # three periods at full size
    lifts = [dz[0] for _, _, dz, _, _ in rows]
    assert max(lifts) == pytest.approx(4.0, abs=0.01) and min(lifts) == pytest.approx(-2.0, abs=0.01)
    # the right leg is the left one half a period (167 ms) later, mirrored
    by_t = {t: (o, dz) for t, o, dz, _, _ in rows}
    for t in range(ON_MS + 3000, ON_MS + 3000 + 800):
        o, dz = by_t[t]
        o2, dz2 = by_t[t + 167] if t + 167 in by_t else (None, None)
        if o2 is None:
            continue
        assert dz2[1] == pytest.approx(dz[0], abs=0.1)
    rolls = [o[1] for _, o, *_ in rows]
    assert all(o[1] == o[6] for _, o, *_ in rows)                      # both hip rolls the same
    assert max(map(abs, rolls)) == pytest.approx(math.radians(4.0), abs=2e-4)
    assert all(o[0] == 0 and o[5] == 0 and o[10] == 0 for _, o, *_ in rows)   # no yaw, no neck


def test_placement():
    g = PoseGait(base(kp=1.0, x_max_mm=12.0))
    run(g, 0, ON_MS)
    rows = run(g, ON_MS, ON_MS + 3000, pitch=0.05)
    prev = [0.0, 0.0]
    for t, _, dz, x, _ in rows:
        for s in (0, 1):
            if x[s] != prev[s]:
                assert dz[s] > 2.0                                     # only while asked at least half its lift up
                assert t >= ON_MS + 1000                               # and not during the ramp
                assert abs(x[s] - prev[s]) <= SLEW_MM_S * 0.02 + 1e-9
        prev = x
    assert g.x == pytest.approx([COM_MM * 0.05] * 2, abs=0.01)         # kp 1: under the lean's 5.35 mm
    # the rate term: 1 rad/s is h / w0 = 11.18 mm, and the clamp
    g = PoseGait(base(kd=1.0, x_max_mm=12.0))
    run(g, 0, ON_MS + 3000, rate=0.5)
    assert g.x == pytest.approx([0.5 * COM_MM / W0] * 2, abs=0.01)
    run(g, ON_MS + 3000, ON_MS + 6000, rate=-5.0)
    assert g.x == pytest.approx([-12.0, -12.0])
    # the trim: a step per lift after the ramp, six a second at 3 Hz
    g = PoseGait(base(ki=0.1, x_max_mm=12.0))
    run(g, 0, ON_MS)
    run(g, ON_MS, ON_MS + 1000, pitch=-0.02)
    assert g.bias == 0.0
    run(g, ON_MS + 1000, ON_MS + 2000, pitch=-0.02)
    assert g.bias == pytest.approx(6 * 0.1 * COM_MM * -0.02, abs=1e-9)
    # without gains nothing moves, whatever the pitch does
    g = PoseGait(base())
    run(g, 0, ON_MS + 3000, pitch=0.3, rate=3.0)
    assert g.x == [0.0, 0.0] and g.bias == 0.0


def test_form_fields_and_run(monkeypatch):
    sent = {}
    rb = Robot.__new__(Robot)
    monkeypatch.setattr(rb, "_post", lambda uri, fields=None, **k: sent.update(uri=uri, fields=fields) or {}, raising=False)
    rb.run("pose", walk_s=20, p=16000, gait=base())
    f = sent["fields"]
    assert sent["uri"] == "/run" and f["kind"] == "pose" and f["p"] == 16000
    assert f["g_f"] == 3000 and f["g_push"] == "2.000" and f["g_lift"] == "4.000"
    assert f["g_pw"] == 200 and f["g_ld"] == 200 and f["g_lw"] == 300 and f["g_ramp"] == 1000
    assert not any(k.startswith(("s_", "g_roll", "g_rph")) for k in f)   # open loop, no sway: not sent
    rb.run("pose", walk_s=20, gait=base(roll_deg=-4.0, roll_ph_deg=148, kp=0.3, kd=0.3, x_max_mm=12.0))
    f = sent["fields"]
    assert f["g_roll"] == "-4.000" and f["g_rph"] == 148
    assert f["s_kp"] == "0.3000" and f["s_kd"] == "0.3000" and f["s_ki"] == "0.0000" and f["s_x"] == "12.00"
    rb.run("pose", walk_s=20, gait=G())                                 # nothing set: a plain hold's form
    assert not any(k.startswith(("g_", "s_")) for k in sent["fields"])
    with pytest.raises(ValueError):
        rb.run("walk", gait=base())
    with pytest.raises(ValueError):
        rb.run("pose", gait=base(), fb=PoseFbParams(kp=0.3))
    with pytest.raises(ValueError):
        rb.run("pose", gait=base(lift_mm=16.0))


def test_firmware_takes_the_longest_form():
    """The firmware reads at most kBodyMax - 1 bytes of form and 23 characters of a value; its error answers are
    snprintf'd into 160 characters."""
    src = NET_SERVER.read_text()
    body_max = int(re.search(r"constexpr size_t kBodyMax = (\d+);", src).group(1))
    longest = G(f_mhz=5000, push_mm=PUSH_MAX_MM, push_w=600, lift_mm=LIFT_MAX_MM, lift_d=500, lift_w=600,
                roll_deg=-ROLL_MAX_DEG, roll_ph_deg=359, ramp_ms=RAMP_MAX_MS, kp=-K_MAX, kd=-K_MAX, ki=-KI_MAX,
                x_max_mm=X_MAX_MM)
    assert longest.valid()
    sent = {}
    rb = Robot.__new__(Robot)
    rb._post = lambda uri, fields=None, **k: sent.update(fields=fields) or {}
    rb.run("pose", vx=-0.3, wz=-1.0, walk_s=600, delay_s=10, deadman_s=60, nolog=True, p=24000, d=1200, gait=longest)
    body = urlencode(sent["fields"])
    assert len(body) < body_max, (len(body), body)
    assert all(len(str(v)) <= 23 for v in sent["fields"].values())
    # every literal error text of the server fits its answer
    texts = re.findall(r'SendError\(req, \d+, "([^"]*)"\)', src)
    assert any(t.startswith("gait:") for t in texts)
    for t in texts:
        assert len('{"ok":false,"code":400,"error":""}') + len(t) < 160, t


def test_targets_inside_the_compiled_limits():
    """Whatever a valid request asks for (foot heights -PUSH_MAX_MM..LIFT_MAX_MM, a foot +-X_MAX_MM fore-aft, the hip
    rolls +-ROLL_MAX_DEG) stays inside BipedSafety's compiled joint limits (md_robot_setup.h, MdRobotLimits) around the
    table's pose, so the rhythm is never clamped there (the table itself reaches further, to +20 mm, where the hip
    pitch and knee would be). The tightest corner, 2026-12-08: the hip pitch at a 15 mm lift with the foot 15 mm back,
    28 counts (2.9 deg) inside. And the knee's whole table span in one 20 ms cycle is still below the rate limit."""
    src = (ROOT / "firmware" / "onboard" / "md_robot_setup.h").read_text()
    lim = src[src.index("MdRobotLimits"):]
    lo = {int(j): int(v) for j, v in re.findall(r"s\.lo\[(\d+)\] = (\d+);", lim)}
    hi = {int(j): int(v) for j, v in re.findall(r"s\.hi\[(\d+)\] = (\d+);", lim)}
    rate = int(re.search(r"s\.rate_counts_s = (\d+);", lim).group(1))
    zero = {int(j): float(v) for j, v in re.findall(r"s\.zero\[(\d+)\] = ([-+0-9.e]+)f;", src)}
    sign = {int(j): int(v) for j, v in re.findall(r"s\.sign\[(\d+)\] = (-?\d+);", src)}
    slot = {int(j): int(v) for j, v in re.findall(r"s\.slot\[(\d+)\] = (\d+);", src)}
    cpr = float(re.search(r"s\.counts_per_rad = ([-+0-9.e]+)f;", src).group(1))
    default = [0.0, 0.0, *T.POSE, 0.0, 0.0, *(-v for v in T.POSE), 0.0]
    worst = 1e9
    for dz in [-PUSH_MAX_MM + 0.25 * i for i in range(int(4 * (PUSH_MAX_MM + LIFT_MAX_MM)) + 1)]:
        for x in (-X_MAX_MM, 0.0, X_MAX_MM):
            for roll in (-ROLL_MAX_DEG, ROLL_MAX_DEG):
                out = [0.0] * 11
                leg(dz, x, 0, out)
                leg(dz, x, 1, out)
                out[1] = out[6] = math.radians(roll)
                for j in range(11):
                    c = zero[j] + sign[j] * (default[j] + out[j]) * cpr
                    s = slot[j]
                    worst = min(worst, c - lo[s], hi[s] - c)
    assert worst > 20, worst                                            # counts of margin left at the worst corner
    # the knee's offset over the table, against the rate limit: 15 mm in 1/50 s is still far below it
    knee_span = abs(T.LEG[T.N - 1][1] - T.LEG[-T.DZ_MIN][1]) * cpr     # counts from dz 0 to the table's top
    assert knee_span / (1 / 50) < rate, (knee_span, rate)
