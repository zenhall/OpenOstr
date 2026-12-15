#!/usr/bin/env python3
"""Render golden protocol frames from ostrbot.protocol into a C++ header.

The Mac and the ESP32 each have their own implementation of the wire format
(ostrbot/protocol.py and firmware/src/protocol.cpp). Golden vectors generated
from the Python side and compiled into the firmware's host test are what keep
them from drifting apart: change a field on one side and the other side's test
fails on the byte comparison.

The servo bus gets the same treatment: the packets the firmware sends to the
EM-2030s (firmware/src/em3.cpp) are checked against the ones ostrbot/scs.py
builds from ostrbot/em3.py's table, which the setup tool has run against real
servos.

    python3 scripts/gen_protocol_golden.py            # write the header
    python3 scripts/gen_protocol_golden.py --check    # fail if it is stale

tests/test_protocol.py runs the --check path, and
scripts/test_firmware_native.sh compiles the header into the C++ test.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ostrbot import em3  # noqa: E402
from ostrbot.protocol import (  # noqa: E402
    AckCode,
    AckFrame,
    ActionFrame,
    BipedActionFrame,
    BipedFlag,
    BipedGainsFrame,
    BipedLimitsFrame,
    BipedServoGainsFrame,
    BipedPolicyCmdFrame,
    BipedPolicyFrame,
    BipedPolicySetupFrame,
    BipedModeFrame,
    NetConfigFrame,
    BipedServoVelFrame,
    BipedStateFrame,
    CommandFrame,
    Fault,
    Mode,
    MsgType,
    ServoGainsFlag,
    StateFlag,
    StateFrame,
)
from ostrbot.scs import INST_READ, INST_WRITE, build_packet  # noqa: E402

HEADER_PATH = REPO_ROOT / "firmware" / "test" / "native" / "golden_frames.h"

# Distinctive values: every field gets a different one, and the angles cover
# both signs, so a swapped pair or a wrong byte order cannot pass unnoticed.
GOLDEN_STATE = StateFrame(
    seq=0x12345678,
    t_us=0x89ABCDEF,
    session_id=0x0507,
    theta_cdeg=-1234,       # -12.34 deg
    theta_age_us=4321,
    alpha_cdeg=17999,       # +179.99 deg
    alpha_age_us=65535,
    target_cdeg=4500,       # +45.00 deg
    action_seq=0x0000C0DE,
    flags=StateFlag.THETA_VALID | StateFlag.ALPHA_VALID | StateFlag.TORQUE_ON
    | StateFlag.MAGNET_OK,
    mode=Mode.ARMED,
    fault=Fault.NONE,
    servo_temp_c=41,
    servo_volt_dv=59,
)

GOLDEN_ACTION = ActionFrame(seq=0x00ABCDEF, ref_state_seq=0x12345678, target_cdeg=-3300, flags=0)

GOLDEN_COMMAND = CommandFrame(seq=0x00000101, command=5, arg=0)  # HELLO

GOLDEN_ACK = AckFrame(
    ack_seq=0x00ABCDEF, ref_type=MsgType.ACTION, code=AckCode.REJECTED_STALE, detail=0x0507
)


# EM-2030 counts (0..3000) in the 15 slots of robot v13: legs, then the head.
GOLDEN_BIPED_STATE = BipedStateFrame(
    seq=0x01020304,
    t_us=0xFEDCBA98,
    session_id=0x0102,
    pos=(11, 1500, 3000, 0, 300, 2701, 1489, 1520, 13, 2999, 1234, 1777, 256, 2048, 1501),
    pos_valid=0x7BFD,          # slot 1 missing this cycle, slot 10 not read (off)
    pos_age_us=7654,
    gravity=(-123, 4567, -9890),
    gyro=(-32000, 15, 31999),
    imu_age_us=4100,
    target=(12, 1501, 2999, 1, 301, 2700, 1488, 1521, 14, 2998, 0, 1500, 1499, 1502, 1503),
    action_seq=0x00BEEF01,
    flags=BipedFlag.IMU_VALID | BipedFlag.TORQUE_ON | BipedFlag.LIMITS_SET
    | BipedFlag.IMU_CALIBRATED,
    mode=Mode.ARMED,
    fault=Fault.SERVO_CONFIG,
    fault_joint=13,
    temp_c=(30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44),
    volt_dv=74,
    goal_t_us=0xFEDC9F00,
    goal_wait_us=312,
    read_us=(12, 470, 930, 1391, 1850, 2311, 2770, 3232, 3690, 4151, 0xFFFF, 4610, 5070, 5531,
             5990),  # slot 1 was asked and did not answer; slot 10 is off
    cycle_us=20004,
    bus_us=6012,
    imu_us=650,
    host_us=531,
    gain_us=402,
    tx_us=0xFFFF,
)

GOLDEN_BIPED_ACTION = BipedActionFrame(
    seq=0x00ABCDEF, ref_state_seq=0x01020304,
    target=(1, 2, 3, 511, 512, 513, 1021, 1022, 1023, 600, 2999, 3000, 1500, 258, 65535), flags=0x5A,
)

GOLDEN_BIPED_LIMITS = BipedLimitsFrame(
    seq=0x00000777,
    lo=(1200, 1270, 600, 610, 620, 1201, 1271, 601, 611, 621, 1300, 1490, 1510, 1520, 0),
    hi=(1800, 1730, 2400, 2390, 2380, 1801, 1731, 2401, 2391, 2381, 1700, 1490, 1510, 1520, 0),
    rate_counts_s=14324,
    tilt_limit_cdeg=6000,
    drive_mask=0x07FF,         # legs + neck
    hold_mask=0x3800,          # head held, slot 14 off
    hold_rate_counts_s=573,
)


GOLDEN_BIPED_GAINS = BipedGainsFrame(seq=0x00000999, p=18000, i=0xFFFF, d=600, deadband=3,
                                     acc=0xFF, dec=40)

GOLDEN_BIPED_SERVO_GAINS = BipedServoGainsFrame(
    slot=13, servo_id=34,
    flags=ServoGainsFlag.READ | ServoGainsFlag.BASE | ServoGainsFlag.STORED | ServoGainsFlag.ARM,
    p=18000, i=7, d=600, deadband_cw=3, deadband_ccw=4, punch=5, acc=150, dec=40,
    base_p=6000, base_i=1, base_d=150, base_deadband_cw=2, base_deadband_ccw=6, base_punch=9,
    base_acc=151, base_dec=149,
)


GOLDEN_BIPED_SERVO_VEL = BipedServoVelFrame(seq=0x00ABCDEF, vel=tuple(100 + 7 * k for k in range(15)))


# Floats exactly representable in float32, so both sides' bytes agree.
GOLDEN_BIPED_POLICY_SETUP = BipedPolicySetupFrame(
    seq=0x00000AAA, policy_id=0xDEADBEEF,
    zero=tuple(1400.5 + 12.25 * k for k in range(11)),
    sign=(1, -1, 1, 1, -1, -1, 1, -1, 1, 1, -1),
    slot=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
    counts_per_rad=572.5,
    mount=(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0),
)

GOLDEN_BIPED_POLICY_CMD = BipedPolicyCmdFrame(seq=0x00000BBB, run=1, vx=0.125, vy=-0.0625, wz=0.5)

GOLDEN_BIPED_POLICY = BipedPolicyFrame(
    seq=0x00012345, policy_id=0xDEADBEEF, run=2, status=0x21, infer_us=3456, dt_us=20012,
    obs=tuple((k - 21) * 0.125 for k in range(42)),
    action=tuple((k - 5) * -0.25 for k in range(11)),
)

GOLDEN_BIPED_MODE = BipedModeFrame(seq=0x00054321, t_us=0x0BADF00D, run=4, phase=7, role=3, reason=9,
                                   policy_id=0xCAFEF00D, vx=0.15625, wz=-0.375, duration_ms=5000, source=1)

GOLDEN_NET_CONFIG = NetConfigFrame(seq=0x00000CCC, key=4, value=b"ostrbot-test")


def _net_config_maker(frame) -> str:
    lines = ["inline ostr::NetConfigFrame MakeNetConfig() {", "  ostr::NetConfigFrame f;",
             f"  f.seq = {frame.seq}u;", f"  f.key = {frame.key}u;", f"  f.len = {len(frame.value)}u;"]
    lines += [f"  f.value[{i}] = {b}u;" for i, b in enumerate(frame.value)]
    return "\n".join(lines + ["  return f;", "}"]) + "\n"


INST_SYNC_WRITE = 0x83
BROADCAST_ID = 0xFE


def _sync_goals(reg: int, u16, ids, counts) -> bytes:
    data = b"".join(bytes([i]) + u16(c) for i, c in zip(ids, counts))
    return build_packet(BROADCAST_ID, INST_SYNC_WRITE, bytes([reg, 2]) + data)


# Packets to the servos, as the setup tool builds them. The ID/count lists are the
# ones firmware/test/native/test_firmware.cpp feeds its own builders.
SERVO_IDS = (11, 12, 35)
SERVO_COUNTS = (1500, 3000, 7)


def _table(values: dict) -> bytearray:
    """A memory table with `values` ({address: bytes}) at em3.py's addresses."""
    m = bytearray(0x50)
    for addr, data in values.items():
        m[addr:addr + len(data)] = data
    return m


# The gain block ARM writes (deadbands, punch, P, I, D) and the ARM goal (position,
# velocity, acc, dec), each laid out from em3.py's addresses.
GAIN_TABLE = _table({em3.REG_CW_DEADBAND: b"\x03", em3.REG_CCW_DEADBAND: b"\x04",
                     em3.REG_PWM_PUNCH: b"\x05", em3.REG_P_GAIN: em3.le16(24000),
                     em3.REG_I_GAIN: em3.le16(7), em3.REG_D_GAIN: em3.le16(600)})
GOAL_TABLE = _table({em3.REG_VEL_TARGET_POSITION: em3.le16(1234),
                     em3.REG_VEL_TARGET_VELOCITY: em3.le16(em3.FULL_SPEED),
                     em3.REG_VEL_TARGET_ACC: b"\x96", em3.REG_VEL_TARGET_DEC: b"\x28"})
SERVO_PACKETS = {
    "kEm3StatusReadBytes": build_packet(31, INST_READ, bytes([em3.REG_PRESENT_VOLTAGE, 12])),
    "kEm3ArmGoalBytes": build_packet(
        13, INST_WRITE, bytes([em3.REG_VEL_TARGET_POSITION])
        + GOAL_TABLE[em3.REG_VEL_TARGET_POSITION:em3.REG_VEL_TARGET_DEC + 1]),
    "kEm3GainBlockWriteBytes": build_packet(
        13, INST_WRITE, bytes([em3.REG_CW_DEADBAND])
        + GAIN_TABLE[em3.REG_CW_DEADBAND:em3.REG_D_GAIN + 2]),
    "kEm3SettingsReadBytes": build_packet(
        13, INST_READ, bytes([em3.REG_CW_DEADBAND, em3.REG_FLASH_SWITCH - em3.REG_CW_DEADBAND + 1])),
    "kEm3SyncGoalsBytes": _sync_goals(em3.REG_VEL_TARGET_POSITION, em3.le16, SERVO_IDS, SERVO_COUNTS),
}


def _cpp_bytes(name: str, data: bytes) -> str:
    rows = []
    for i in range(0, len(data), 12):
        rows.append("    " + " ".join(f"0x{b:02X}," for b in data[i : i + 12]))
    body = "\n".join(rows)
    return f"constexpr uint8_t {name}[] = {{\n{body}\n}};\n"


def _cpp_maker(name: str, cpp_type: str, frame) -> str:
    """Field-by-field initialiser: the C++ struct uses the same member names."""
    lines = [f"inline {cpp_type} {name}() {{", f"  {cpp_type} f;"]
    for field in fields(frame):
        raw = getattr(frame, field.name)
        items = list(enumerate(raw)) if isinstance(raw, tuple) else [(None, raw)]
        for i, v in items:
            member = field.name if i is None else f"{field.name}[{i}]"
            if isinstance(v, float):
                lines.append(f"  f.{member} = {v!r}f;")
                continue
            value = int(v)
            suffix = "u" if value >= 0 else ""
            lines.append(f"  f.{member} = {value}{suffix};")
    lines.append("  return f;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def render() -> str:
    parts = [
        "// GENERATED by scripts/gen_protocol_golden.py from ostrbot/protocol.py.",
        "// Do not edit by hand: regenerate, and expect the C++ test to fail if the",
        "// two implementations of the wire format no longer agree.",
        "",
        "#pragma once",
        "",
        "#include <stdint.h>",
        "",
        '#include "protocol.h"',
        "",
        "namespace golden {",
        "",
        _cpp_maker("MakeState", "ostr::StateFrame", GOLDEN_STATE),
        _cpp_bytes("kStateBytes", GOLDEN_STATE.encode()),
        _cpp_maker("MakeAction", "ostr::ActionFrame", GOLDEN_ACTION),
        _cpp_bytes("kActionBytes", GOLDEN_ACTION.encode()),
        _cpp_maker("MakeCommand", "ostr::CommandFrame", GOLDEN_COMMAND),
        _cpp_bytes("kCommandBytes", GOLDEN_COMMAND.encode()),
        _cpp_maker("MakeAck", "ostr::AckFrame", GOLDEN_ACK),
        _cpp_bytes("kAckBytes", GOLDEN_ACK.encode()),
        _cpp_maker("MakeBipedState", "ostr::BipedStateFrame", GOLDEN_BIPED_STATE),
        _cpp_bytes("kBipedStateBytes", GOLDEN_BIPED_STATE.encode()),
        _cpp_maker("MakeBipedAction", "ostr::BipedActionFrame", GOLDEN_BIPED_ACTION),
        _cpp_bytes("kBipedActionBytes", GOLDEN_BIPED_ACTION.encode()),
        _cpp_maker("MakeBipedLimits", "ostr::BipedLimitsFrame", GOLDEN_BIPED_LIMITS),
        _cpp_bytes("kBipedLimitsBytes", GOLDEN_BIPED_LIMITS.encode()),
        _cpp_maker("MakeBipedGains", "ostr::BipedGainsFrame", GOLDEN_BIPED_GAINS),
        _cpp_bytes("kBipedGainsBytes", GOLDEN_BIPED_GAINS.encode()),
        _cpp_maker("MakeBipedServoGains", "ostr::BipedServoGainsFrame", GOLDEN_BIPED_SERVO_GAINS),
        _cpp_bytes("kBipedServoGainsBytes", GOLDEN_BIPED_SERVO_GAINS.encode()),
        _cpp_maker("MakeBipedServoVel", "ostr::BipedServoVelFrame", GOLDEN_BIPED_SERVO_VEL),
        _cpp_bytes("kBipedServoVelBytes", GOLDEN_BIPED_SERVO_VEL.encode()),
        _cpp_maker("MakeBipedPolicySetup", "ostr::BipedPolicySetupFrame", GOLDEN_BIPED_POLICY_SETUP),
        _cpp_bytes("kBipedPolicySetupBytes", GOLDEN_BIPED_POLICY_SETUP.encode()),
        _cpp_maker("MakeBipedPolicyCmd", "ostr::BipedPolicyCmdFrame", GOLDEN_BIPED_POLICY_CMD),
        _cpp_bytes("kBipedPolicyCmdBytes", GOLDEN_BIPED_POLICY_CMD.encode()),
        _cpp_maker("MakeBipedPolicy", "ostr::BipedPolicyFrame", GOLDEN_BIPED_POLICY),
        _cpp_bytes("kBipedPolicyBytes", GOLDEN_BIPED_POLICY.encode()),
        _cpp_maker("MakeBipedMode", "ostr::BipedModeFrame", GOLDEN_BIPED_MODE),
        _cpp_bytes("kBipedModeBytes", GOLDEN_BIPED_MODE.encode()),
        _net_config_maker(GOLDEN_NET_CONFIG),
        _cpp_bytes("kNetConfigBytes", GOLDEN_NET_CONFIG.encode()),
        "// Servo bus packets (ostrbot/scs.py build_packet, ostrbot/em3.py).",
        *(_cpp_bytes(name, data) for name, data in SERVO_PACKETS.items()),
        "}  // namespace golden",
        "",
    ]
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero if the checked-in header differs from the generated one",
    )
    args = parser.parse_args()

    text = render()
    if args.check:
        if not HEADER_PATH.exists():
            print(f"{HEADER_PATH} is missing; run scripts/gen_protocol_golden.py")
            return 1
        if HEADER_PATH.read_text() != text:
            print(
                f"{HEADER_PATH} is stale; the Python wire format changed.\n"
                "Regenerate it and re-run the firmware host test:\n"
                "  python3 scripts/gen_protocol_golden.py && scripts/test_firmware_native.sh"
            )
            return 1
        return 0

    HEADER_PATH.parent.mkdir(parents=True, exist_ok=True)
    HEADER_PATH.write_text(text)
    print(f"wrote {HEADER_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
