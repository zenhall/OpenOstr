import math
import subprocess
import sys
from pathlib import Path

import pytest

from ostrbot.protocol import (
    ACTION_FRAME_MAX,
    AGE_US_MAX,
    CDEG_MAX,
    CDEG_MIN,
    STATE_FRAME_MAX,
    AckCode,
    AckFrame,
    ActionFrame,
    Command,
    CommandFrame,
    Fault,
    FrameDecoder,
    LogFrame,
    LogLevel,
    Mode,
    MsgType,
    ProtocolError,
    StateFlag,
    StateFrame,
    StateGate,
    cdeg_from_rad,
    crc16_ccitt,
    encode_frame,
    rad_from_cdeg,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

VALID = StateFlag.THETA_VALID | StateFlag.ALPHA_VALID


def make_state(**overrides) -> StateFrame:
    fields = dict(
        seq=7,
        t_us=123456,
        session_id=3,
        theta_cdeg=-1234,
        theta_age_us=2000,
        alpha_cdeg=560,
        alpha_age_us=1500,
        target_cdeg=900,
        action_seq=5,
        flags=VALID | StateFlag.TORQUE_ON | StateFlag.MAGNET_OK,
        mode=Mode.ARMED,
        fault=Fault.NONE,
        servo_temp_c=35,
        servo_volt_dv=50,
    )
    fields.update(overrides)
    return StateFrame(**fields)


def test_crc16_ccitt_reference_vector():
    # CRC-16/CCITT-FALSE of "123456789" is the standard 0x29B1.
    assert crc16_ccitt(b"123456789") == 0x29B1


def test_frame_sizes_stay_inside_the_budget():
    # docs/04-mac-rl-training-plan.md §5.1 sizes the 921600bps link on these.
    assert len(make_state().encode()) <= STATE_FRAME_MAX
    assert len(ActionFrame(1, 1, 0).encode()) <= ACTION_FRAME_MAX


@pytest.mark.parametrize(
    "frame",
    [
        make_state(),
        ActionFrame(seq=9, ref_state_seq=7, target_cdeg=-4500, flags=0),
        CommandFrame(seq=2, command=Command.ARM, arg=0),
        AckFrame(ack_seq=9, ref_type=MsgType.ACTION, code=AckCode.REJECTED_STALE, detail=3),
        LogFrame(level=LogLevel.ERROR, text="fault latched"),
    ],
)
def test_round_trip_through_the_decoder(frame):
    decoder = FrameDecoder()
    decoded = decoder.feed(frame.encode())
    assert decoded == [frame]
    assert decoder.stats.frames == 1
    assert decoder.stats.errors == 0


def test_decoder_handles_fragmentation_and_coalescing():
    decoder = FrameDecoder()
    stream = make_state().encode() + ActionFrame(1, 7, 100).encode()
    # One byte at a time: nothing may be emitted early or lost.
    out = []
    for i in range(len(stream)):
        out.extend(decoder.feed(stream[i : i + 1]))
    assert [type(f) for f in out] == [StateFrame, ActionFrame]

    decoder2 = FrameDecoder()
    assert len(decoder2.feed(stream)) == 2


def test_decoder_skips_leading_noise():
    decoder = FrameDecoder()
    noise = b"\x00\xff\xa5garbage"  # includes a lone magic byte
    frames = decoder.feed(noise + make_state().encode())
    assert len(frames) == 1
    assert decoder.stats.bytes_discarded == len(noise)


def test_decoder_resyncs_after_a_corrupted_frame():
    good = ActionFrame(seq=2, ref_state_seq=7, target_cdeg=10).encode()
    corrupt = bytearray(make_state().encode())
    corrupt[8] ^= 0x20  # payload bit flip -> CRC mismatch

    decoder = FrameDecoder()
    frames = decoder.feed(bytes(corrupt) + good)
    assert frames == [ActionFrame(seq=2, ref_state_seq=7, target_cdeg=10)]
    assert decoder.stats.crc_errors >= 1


def test_decoder_drops_unknown_version_and_type():
    body = bytearray(make_state().encode())
    body[2] = 99  # version
    payload_len = body[4]
    crc = crc16_ccitt(bytes(body[2 : 5 + payload_len]))
    body[5 + payload_len] = crc & 0xFF
    body[6 + payload_len] = crc >> 8
    decoder = FrameDecoder()
    assert decoder.feed(bytes(body)) == []
    assert decoder.stats.version_errors == 1

    unknown = encode_frame(0x7E, b"\x01\x02")  # type not in MsgType
    decoder2 = FrameDecoder()
    assert decoder2.feed(unknown) == []
    assert decoder2.stats.type_errors == 1


def test_decoder_reports_a_payload_of_the_wrong_size():
    # Framing is fine, CRC is fine, but an action payload must be 11 bytes.
    decoder = FrameDecoder()
    assert decoder.feed(encode_frame(MsgType.ACTION, b"\x00" * 4)) == []
    assert decoder.stats.payload_errors == 1


def test_angle_fixed_point_round_trip_and_saturation():
    for deg in (-45.0, -0.01, 0.0, 12.34, 179.99):
        cdeg = cdeg_from_rad(math.radians(deg))
        assert abs(math.degrees(rad_from_cdeg(cdeg)) - deg) < 1e-6
    assert cdeg_from_rad(math.radians(10000.0)) == CDEG_MAX
    assert cdeg_from_rad(math.radians(-10000.0)) == CDEG_MIN


def test_non_finite_angles_never_reach_the_wire():
    # docs/04 §5.1: non-finite values are dropped, not encoded as something else.
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ProtocolError):
            cdeg_from_rad(bad)


def test_state_frame_ages_saturate():
    frame = make_state(theta_age_us=10**9, alpha_age_us=5)
    decoded = FrameDecoder().feed(frame.encode())[0]
    assert decoded.theta_age_us == AGE_US_MAX
    assert decoded.max_age_us == AGE_US_MAX


def test_state_gate_keeps_only_newer_frames_of_the_live_session():
    gate = StateGate(max_age_us=40000)
    gate.bind(3)
    assert gate.accept(make_state(seq=5))
    assert not gate.accept(make_state(seq=5))       # duplicate
    assert not gate.accept(make_state(seq=4))       # reordered
    assert gate.accept(make_state(seq=6))
    assert gate.dropped_order == 2


def test_state_gate_drops_frames_from_a_previous_session():
    gate = StateGate()
    gate.bind(4)
    assert not gate.accept(make_state(seq=100, session_id=3))
    assert gate.dropped_session == 1
    assert gate.accept(make_state(seq=1, session_id=4))


def test_state_gate_drops_stale_and_invalid_samples():
    gate = StateGate(max_age_us=40000)
    gate.bind(3)
    assert not gate.accept(make_state(seq=1, theta_age_us=41000))
    assert gate.dropped_stale == 1
    assert not gate.accept(make_state(seq=2, flags=StateFlag.THETA_VALID))
    assert gate.dropped_invalid == 1
    # A rejected frame must not advance the sequence filter.
    assert gate.accept(make_state(seq=1))


def test_golden_header_matches_the_current_wire_format():
    # firmware/test/native/golden_frames.h is generated from this module and
    # compiled into the firmware host test; if it is stale the two
    # implementations can drift apart unnoticed.
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "gen_protocol_golden.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
