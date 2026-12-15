"""POSE's standing feedback test, Python side (ostrbot/pose_fb.py): limits, the law's pieces, the /run form.
Parity with the firmware's pose_fb.h is scripts/test_pose_fb_native.sh's job."""

import math

import pytest

from ostrbot.pose_fb import ANKLE, HIP, ON_MS, OUT_MAX_RAD, PULSE_AT_MS, PoseFb, PoseFbParams
from ostrbot.robot_wifi import Robot


def test_limits():
    assert PoseFbParams().valid() and not PoseFbParams().any()
    assert PoseFbParams(kp=1.5, kd=-0.15).valid()
    assert not PoseFbParams(kp=1.51).valid()
    assert not PoseFbParams(kd=0.151).valid()
    assert not PoseFbParams(kp=float("nan")).valid()
    assert not PoseFbParams(pair=2).valid()
    assert not PoseFbParams(hp_ms=300).valid()              # a high-pass without a proportional term
    assert PoseFbParams(kp=-0.6, hp_ms=300).valid()
    assert not PoseFbParams(kp=-0.6, hp_ms=49).valid()
    assert not PoseFbParams(pulse_deg=4.0).valid()          # a size without a length
    assert not PoseFbParams(pulse_ms=100).valid()           # a length without a size
    assert PoseFbParams(pulse_deg=-4.0, pulse_ms=200).valid()
    assert not PoseFbParams(pulse_deg=4.1, pulse_ms=100).valid()
    assert not PoseFbParams(pulse_deg=4.0, pulse_ms=201).valid()
    assert not PoseFbParams(pulse_deg=4.0, pulse_ms=100, pulse_every_ms=999).valid()
    assert not PoseFbParams(pulse_every_ms=4000).valid()    # a period without a pulse
    with pytest.raises(ValueError):
        PoseFb(PoseFbParams(kp=2.0))


def test_law_and_pulses():
    fb = PoseFb(PoseFbParams(kp=0.5, kd=0.02, pulse_deg=4.0, pulse_ms=100, pulse_every_ms=4000))
    for t in range(0, ON_MS, 20):
        assert fb.step(t, 0.05, 1.0, 0.02) == 0.0           # nothing before the feedback comes on
    assert fb.step(ON_MS, 0.07, 0.0, 0.02) == pytest.approx(-0.5 * 0.02)      # leaning forward: the pair moves back
    assert fb.step(ON_MS + 20, 0.05, -0.5, 0.02) == pytest.approx(0.02 * 0.5)
    assert fb.step(ON_MS + 40, 0.5, 0.0, 0.02) == pytest.approx(-OUT_MAX_RAD)  # clamped at 3 deg
    assert OUT_MAX_RAD == pytest.approx(math.radians(3.0), abs=1e-6)
    u = [fb.step(t, 0.05, 0.0, 0.02) for t in range(PULSE_AT_MS, PULSE_AT_MS + 8200, 20)]
    deg = [round(math.degrees(x), 3) for x in u]
    assert deg[:5] == [4.0] * 5 and deg[5] == 0.0            # 100 ms = 5 cycles
    assert deg[200:205] == [-4.0] * 5 and deg[400:405] == [4.0] * 5   # every 4 s, alternating
    assert sum(1 for x in deg if x) == 15


def test_action_vector():
    a = PoseFb(PoseFbParams(pulse_deg=1.0, pulse_ms=100)).action(0.1)
    assert a[4] == 0.1 and a[9] == -0.1 and sum(map(abs, a)) == pytest.approx(0.2)   # ankles: +L -R = trunk forward
    h = PoseFb(PoseFbParams(pair=HIP, pulse_deg=1.0, pulse_ms=100)).action(0.1, action_scale=0.5)
    assert h[2] == -0.2 and h[7] == 0.2 and sum(map(abs, h)) == pytest.approx(0.4)   # hip pitches: -L +R


def test_run_form(monkeypatch):
    sent = {}
    rb = Robot.__new__(Robot)
    monkeypatch.setattr(rb, "_post", lambda uri, fields=None, **k: sent.update(uri=uri, fields=fields) or {}, raising=False)
    rb.run("pose", walk_s=45, p=16000, fb=PoseFbParams(kp=0.3, pair=HIP, pulse_deg=4.0, pulse_ms=100, pulse_every_ms=4000))
    f = sent["fields"]
    assert sent["uri"] == "/run" and f["kind"] == "pose" and f["p"] == 16000 and f["walk_ms"] == 45000
    assert f["fb_kp"] == "0.3000" and f["fb_pair"] == HIP and f["pulse_deg"] == "4.000" and f["pulse_ms"] == 100
    assert f["pulse_every_ms"] == 4000 and "fb_kd" not in f and "fb_hp_ms" not in f
    rb.run("pose", walk_s=300, fb=PoseFbParams(pair=ANKLE))          # nothing set: a plain hold's form
    assert not any(k.startswith(("fb_", "pulse")) for k in sent["fields"])
    with pytest.raises(ValueError):
        rb.run("walk", fb=PoseFbParams(kp=0.3))
    with pytest.raises(ValueError):
        rb.run("pose", fb=PoseFbParams(kp=3.0))
