"""USB serial framing between the Mac control loop and the ESP32.

Implements docs/04-mac-rl-training-plan.md §5.1 and is mirrored byte-for-byte
by firmware/src/protocol.h / protocol.cpp. The wire layout is defined once
here; `scripts/gen_protocol_golden.py` renders golden frames from *this*
module into firmware/test/native/golden_frames.h, and both test suites decode
them, so a layout change on one side fails the other side's tests instead of
silently drifting. See docs/06-esp32-firmware.md for the field tables.

This module is pure bytes in / bytes out: no pyserial, no timing, no policy.
Port handling lives in ostrbot/link.py.

Two firmwares speak it. The stage-1 pendulum (firmware/src/main.cpp) uses
STATE/ACTION: one servo angle and one encoder angle in centi-degrees. The
biped (firmware/biped/main.cpp, robot v13 on EM-2030s) uses BIPED_STATE/
BIPED_ACTION/BIPED_LIMITS: raw servo counts, one per servo slot of the
firmware's ID table, so the joint calibration (zero, sign, counts per radian)
stays on the Mac in configs/robot_v13_servos.yaml and a re-calibration never
needs a reflash; BIPED_GAINS sets the EM-2030s' gains per session and
BIPED_SERVO_GAINS reports them, one frame per servo. COMMAND, ACK and LOG are shared. Each firmware drops the
other's frame types as unknown, so neither can be driven by the other's host
script by accident. Adding types did not change any existing layout, so the
version is still 1. The biped frames went from 10 joints to 15 slots in
2026-11 (robot v13, EM-2030 only); a biped firmware from before that (SC0043,
3338d20) sends state frames this module counts as payload errors.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from math import degrees, isfinite, radians
from typing import Optional, Union

PROTOCOL_VERSION = 1

MAGIC = b"\xa5\x5a"
HEADER_SIZE = 5           # magic(2) + version(1) + type(1) + payload_len(1)
CRC_SIZE = 2
FRAME_OVERHEAD = HEADER_SIZE + CRC_SIZE
MAX_PAYLOAD = 255

# Frame size budget from docs/04 §5.1; asserted by the encoders below.
STATE_FRAME_MAX = 48
ACTION_FRAME_MAX = 32

# Fixed-point angle unit: 1/100 degree in an int16 -> +-327.67 deg, 0.01 deg
# resolution (finer than the AS5600's 12-bit 0.088 deg step).
CDEG_PER_DEG = 100.0
CDEG_MIN = -32768
CDEG_MAX = 32767

# Sample ages ride in a uint16 of microseconds -> 65.535 ms, saturating.
AGE_US_MAX = 65535


class MsgType(IntEnum):
    STATE = 0x01      # ESP32 -> Mac, 100 Hz
    ACTION = 0x02     # Mac -> ESP32, 50 Hz
    COMMAND = 0x03    # Mac -> ESP32, arm/disarm/hello/ping
    ACK = 0x04        # ESP32 -> Mac, answers COMMANDs and *rejected* actions
    LOG = 0x05        # ESP32 -> Mac, framed diagnostics (never raw text)
    BIPED_STATE = 0x06   # ESP32 -> Mac, 50 Hz, biped firmware only
    BIPED_ACTION = 0x07  # Mac -> ESP32, one target per slot, in servo counts
    BIPED_LIMITS = 0x08  # Mac -> ESP32, per-slot roles and count limits for this session
    BIPED_GAINS = 0x09   # Mac -> ESP32, the EM-2030 gains for this session's ARM
    BIPED_SERVO_GAINS = 0x0A  # ESP32 -> Mac, one servo's gains (READ_GAINS, ARM)
    BIPED_SERVO_VEL = 0x0B    # ESP32 -> Mac, 50 Hz, velocity registers, biped_md firmware only; logged, not used
    BIPED_POLICY_SETUP = 0x0C  # Mac -> ESP32, biped_onboard: the calibration the on-board policy needs, per session
    BIPED_POLICY_CMD = 0x0D    # Mac -> ESP32, biped_onboard: run/stop/shadow and the velocity command, every cycle
    BIPED_POLICY = 0x0E        # ESP32 -> Mac, biped_onboard: the on-board policy's observation and action of one cycle
    BIPED_MODE = 0x0F          # ESP32 -> Mac, biped_onboard: the run mode / active policy changed (also in the run log)
    NET_CONFIG = 0x10          # Mac -> ESP32, biped_onboard: one WiFi/auth setting into NVS (scripts/wifi_provision.py)


class Mode(IntEnum):
    DISARMED = 0
    ARMED = 1
    FAULT = 2


class Fault(IntEnum):
    NONE = 0
    ACTION_TIMEOUT = 1     # no accepted action for longer than the timeout
    ENCODER = 2            # AS5600 read failure or magnet not detected
    SERVO_COMM = 3         # SC0043 feedback read failed repeatedly
    THETA_LIMIT = 4        # measured arm angle outside the software limit
    SENSOR_RANGE = 5       # a sample outside the representable/plausible range
    INTERNAL = 6
    IMU = 7                # biped: IMU stopped delivering samples
    TILT = 8               # biped: trunk tilted past the limit from its pose at ARM
    JOINT_LIMIT = 9        # biped: a measured joint outside its limits plus margin
    STALL = 10             # biped: a joint held off its target without moving (pushing into a stop)
    SERVO_CONFIG = 11      # biped: ARM could not set or verify an EM-2030's gains / mode


class Command(IntEnum):
    ARM = 1
    DISARM = 2
    CLEAR_FAULT = 3
    PING = 4
    HELLO = 5              # session handshake: bumps session_id, forces DISARMED
    SERVO_SELF_TEST = 6    # bench-only bounded servo move, see docs/06 §3.1
    IMU_CALIBRATE = 7      # biped: re-measure the gyro bias, robot held still, disarmed only
    READ_GAINS = 8         # biped: a BIPED_SERVO_GAINS per servo, then the ACK; disarmed only
    READ_RUN_LOG = 9       # onboard: ACK, 12-byte little-endian header, then stored wire frames


class AckCode(IntEnum):
    OK = 0
    BAD_VERSION = 1
    UNKNOWN_TYPE = 2
    BAD_LENGTH = 3
    REJECTED_STALE = 4        # referenced state sample older than the age budget
    REJECTED_ORDER = 5        # seq not newer than the last accepted action
    REJECTED_NOT_ARMED = 6
    REJECTED_UNKNOWN_REF = 7  # ref_state_seq not in the ESP32's recent history
    REJECTED_SESSION = 8      # action from a previous session
    FAULT_LATCHED = 9         # command refused because a fault is latched
    REJECTED_ARMED = 10       # biped: not allowed while armed (limits, gains, READ_GAINS)
    BAD_LIMITS = 11           # biped: limits empty or out of the count range, or bad slot roles
    BAD_POLICY = 12           # biped_onboard: setup for another policy than the one flashed, bad calibration, or no setup yet


class StateFlag(IntFlag):
    NONE = 0
    THETA_VALID = 1 << 0      # servo feedback fresh and in range
    ALPHA_VALID = 1 << 1      # AS5600 sample fresh and in range
    TORQUE_ON = 1 << 2        # servo torque enable register is set
    MAGNET_OK = 1 << 3        # AS5600 STATUS reports a usable magnet
    ACTION_REJECTED = 1 << 4  # the most recent action frame was rejected
    SLEW_SATURATED = 1 << 5   # firmware rate limiter clipped the target
    TARGET_CLAMPED = 1 << 6   # target clipped to the travel limit


class LogLevel(IntEnum):
    INFO = 0
    WARN = 1
    ERROR = 2


LOG_TEXT_MAX = 48

# ---- biped ---------------------------------------------------------------
# One value per servo slot: slot i is the firmware's kBipedServoIds[i]
# (firmware/src/board_config.h, read by ostrbot/biped_io.py). BIPED_LIMITS says per
# session which slots the policy drives, which are held at a count, which are off.
BIPED_SLOTS = 15
ALL_SLOTS = (1 << BIPED_SLOTS) - 1
BIPED_STATE_FRAME_MAX = 176
BIPED_ACTION_FRAME_MAX = 48
GRAVITY_SCALE = 10000.0      # unit vector -> int16
GYRO_SCALE = 1000.0          # rad/s -> mrad/s in an int16, +-32.7 rad/s (chip range 34.9)
NO_JOINT = 0xFF              # fault_joint when the fault is not about one joint
READ_US_NONE = 0xFFFF        # BipedStateFrame.read_us: the slot was not read
GAIN_KEEP16 = 0xFFFF         # BipedGainsFrame: the servo's baseline
GAIN_KEEP8 = 0xFF
P_GAIN_DEFAULT = 24000       # what a session gets without a P (firmware em3::kPGain)


class BipedFlag(IntFlag):
    NONE = 0
    POS_VALID = 1 << 0        # every active slot's position is fresh
    IMU_VALID = 1 << 1        # IMU samples are arriving
    TORQUE_ON = 1 << 2        # every servo acknowledged torque on
    LIMITS_SET = 1 << 3       # BIPED_LIMITS received in this session; ARM needs it
    ACTION_REJECTED = 1 << 4  # the most recent action frame was rejected
    SLEW_SATURATED = 1 << 5   # firmware rate limiter clipped a target
    TARGET_CLAMPED = 1 << 6   # a target clipped to its joint limit
    IMU_CALIBRATED = 1 << 7   # gyro bias measured on a still robot since boot


class ServoGainsFlag(IntFlag):
    NONE = 0
    READ = 1 << 0             # p..dec were read off the servo
    BASE = 1 << 1             # base_* are known
    FRESH = 1 << 2            # ... read at boot off a servo that had just powered up
    STORED = 1 << 3           # ... kept in the ESP32's flash: the servo still had an
                              # earlier session's RAM at that boot
    ARM = 1 << 4              # ARM's: what it set, read back

_STATE_STRUCT = struct.Struct("<IIHhHhHhIBBBBB")
_ACTION_STRUCT = struct.Struct("<IIhB")
_COMMAND_STRUCT = struct.Struct("<IBB")
_ACK_STRUCT = struct.Struct("<IBBH")

STATE_PAYLOAD_SIZE = _STATE_STRUCT.size      # 29
ACTION_PAYLOAD_SIZE = _ACTION_STRUCT.size    # 11
COMMAND_PAYLOAD_SIZE = _COMMAND_STRUCT.size  # 6
ACK_PAYLOAD_SIZE = _ACK_STRUCT.size          # 8

_BIPED_STATE_STRUCT = struct.Struct("<IIH15HHH3h3hH15HIBBBB15BBIH15H6H")
_BIPED_ACTION_STRUCT = struct.Struct("<II15HB")
_BIPED_LIMITS_STRUCT = struct.Struct("<I15H15HHHHHH")
_BIPED_GAINS_STRUCT = struct.Struct("<IHHHBBB")
_BIPED_SERVO_GAINS_STRUCT = struct.Struct("<BBBHHHBBBBBHHHBBBBB")
BIPED_STATE_PAYLOAD_SIZE = _BIPED_STATE_STRUCT.size     # 160
BIPED_ACTION_PAYLOAD_SIZE = _BIPED_ACTION_STRUCT.size   # 39
BIPED_LIMITS_PAYLOAD_SIZE = _BIPED_LIMITS_STRUCT.size   # 74
BIPED_GAINS_PAYLOAD_SIZE = _BIPED_GAINS_STRUCT.size     # 13
BIPED_SERVO_GAINS_PAYLOAD_SIZE = _BIPED_SERVO_GAINS_STRUCT.size  # 25
_BIPED_SERVO_VEL_STRUCT = struct.Struct("<I15H")
BIPED_SERVO_VEL_PAYLOAD_SIZE = _BIPED_SERVO_VEL_STRUCT.size  # 34
# The on-board policy (env biped_onboard, docs/results/2026-11-12-onboard-policy.md): 11 joints, 42 observations.
MD_JOINTS = 11
MD_OBS = 42
_BIPED_POLICY_SETUP_STRUCT = struct.Struct(f"<II{MD_JOINTS}f{MD_JOINTS}b{MD_JOINTS}Bf9f")
_BIPED_POLICY_CMD_STRUCT = struct.Struct("<IB3f")
_BIPED_POLICY_STRUCT = struct.Struct(f"<IIBBHH{MD_OBS}f{MD_JOINTS}f")
BIPED_POLICY_SETUP_PAYLOAD_SIZE = _BIPED_POLICY_SETUP_STRUCT.size  # 114
BIPED_POLICY_CMD_PAYLOAD_SIZE = _BIPED_POLICY_CMD_STRUCT.size      # 17
BIPED_POLICY_PAYLOAD_SIZE = _BIPED_POLICY_STRUCT.size              # 226
_BIPED_MODE_STRUCT = struct.Struct("<IIBBBBIffHB")
BIPED_MODE_PAYLOAD_SIZE = _BIPED_MODE_STRUCT.size                  # 27
NET_CONFIG_VALUE_MAX = 64
_NET_CONFIG_STRUCT = struct.Struct(f"<IBB{NET_CONFIG_VALUE_MAX}s")
NET_CONFIG_PAYLOAD_SIZE = _NET_CONFIG_STRUCT.size                  # 70
assert BIPED_POLICY_PAYLOAD_SIZE <= MAX_PAYLOAD
assert BIPED_STATE_PAYLOAD_SIZE + FRAME_OVERHEAD <= BIPED_STATE_FRAME_MAX
assert BIPED_ACTION_PAYLOAD_SIZE + FRAME_OVERHEAD <= BIPED_ACTION_FRAME_MAX

assert STATE_PAYLOAD_SIZE + FRAME_OVERHEAD <= STATE_FRAME_MAX
assert ACTION_PAYLOAD_SIZE + FRAME_OVERHEAD <= ACTION_FRAME_MAX


class ProtocolError(ValueError):
    """A frame's payload does not match its declared type."""


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF, no reflection, no xorout."""
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def cdeg_from_rad(angle_rad: float) -> int:
    """Radians -> centi-degrees, saturating at the int16 range.

    Non-finite input is a caller bug (docs/04 §5.1 requires dropping non-finite
    values *before* they reach the wire), so it raises instead of encoding a
    silently wrong number.
    """
    if not isfinite(angle_rad):
        raise ProtocolError(f"non-finite angle {angle_rad!r}")
    value = round(degrees(angle_rad) * CDEG_PER_DEG)
    return max(CDEG_MIN, min(CDEG_MAX, value))


def rad_from_cdeg(value: int) -> float:
    return radians(value / CDEG_PER_DEG)


def clamp_age_us(age_us: int) -> int:
    return max(0, min(AGE_US_MAX, int(age_us)))


@dataclass(frozen=True)
class StateFrame:
    """ESP32 -> Mac sample report. Angles are centi-degrees on the wire."""

    seq: int
    t_us: int              # ESP32 monotonic microseconds when the frame was built
    session_id: int
    theta_cdeg: int        # arm angle from *servo feedback*, not the target
    theta_age_us: int      # age of that sample at t_us
    alpha_cdeg: int        # pendulum angle from the AS5600, 0 = upright
    alpha_age_us: int
    target_cdeg: int       # target actually written to the servo
    action_seq: int        # seq of the last accepted action, 0 if none this session
    flags: StateFlag
    mode: Mode
    fault: Fault
    servo_temp_c: int
    servo_volt_dv: int     # 0.1 V units

    @property
    def theta_rad(self) -> float:
        return rad_from_cdeg(self.theta_cdeg)

    @property
    def alpha_rad(self) -> float:
        return rad_from_cdeg(self.alpha_cdeg)

    @property
    def target_rad(self) -> float:
        return rad_from_cdeg(self.target_cdeg)

    @property
    def sensors_valid(self) -> bool:
        return bool(self.flags & StateFlag.THETA_VALID) and bool(
            self.flags & StateFlag.ALPHA_VALID
        )

    @property
    def max_age_us(self) -> int:
        return max(self.theta_age_us, self.alpha_age_us)

    def to_payload(self) -> bytes:
        return _STATE_STRUCT.pack(
            self.seq & 0xFFFFFFFF,
            self.t_us & 0xFFFFFFFF,
            self.session_id,
            self.theta_cdeg,
            clamp_age_us(self.theta_age_us),
            self.alpha_cdeg,
            clamp_age_us(self.alpha_age_us),
            self.target_cdeg,
            self.action_seq & 0xFFFFFFFF,
            int(self.flags),
            int(self.mode),
            int(self.fault),
            self.servo_temp_c,
            self.servo_volt_dv,
        )

    @classmethod
    def from_payload(cls, payload: bytes) -> "StateFrame":
        if len(payload) != STATE_PAYLOAD_SIZE:
            raise ProtocolError(
                f"state payload is {len(payload)} bytes, expected {STATE_PAYLOAD_SIZE}"
            )
        fields = _STATE_STRUCT.unpack(payload)
        return cls(
            seq=fields[0],
            t_us=fields[1],
            session_id=fields[2],
            theta_cdeg=fields[3],
            theta_age_us=fields[4],
            alpha_cdeg=fields[5],
            alpha_age_us=fields[6],
            target_cdeg=fields[7],
            action_seq=fields[8],
            flags=StateFlag(fields[9]),
            mode=Mode(fields[10]),
            fault=Fault(fields[11]),
            servo_temp_c=fields[12],
            servo_volt_dv=fields[13],
        )

    def encode(self) -> bytes:
        return encode_frame(MsgType.STATE, self.to_payload())


@dataclass(frozen=True)
class ActionFrame:
    """Mac -> ESP32 target. `ref_state_seq` is what the ESP32 ages, per §5.1."""

    seq: int
    ref_state_seq: int
    target_cdeg: int
    flags: int = 0

    @classmethod
    def from_target_rad(
        cls, seq: int, ref_state_seq: int, target_rad: float, flags: int = 0
    ) -> "ActionFrame":
        return cls(seq, ref_state_seq, cdeg_from_rad(target_rad), flags)

    @property
    def target_rad(self) -> float:
        return rad_from_cdeg(self.target_cdeg)

    def to_payload(self) -> bytes:
        return _ACTION_STRUCT.pack(
            self.seq & 0xFFFFFFFF,
            self.ref_state_seq & 0xFFFFFFFF,
            self.target_cdeg,
            self.flags,
        )

    @classmethod
    def from_payload(cls, payload: bytes) -> "ActionFrame":
        if len(payload) != ACTION_PAYLOAD_SIZE:
            raise ProtocolError(
                f"action payload is {len(payload)} bytes, expected {ACTION_PAYLOAD_SIZE}"
            )
        seq, ref, target, flags = _ACTION_STRUCT.unpack(payload)
        return cls(seq=seq, ref_state_seq=ref, target_cdeg=target, flags=flags)

    def encode(self) -> bytes:
        return encode_frame(MsgType.ACTION, self.to_payload())


@dataclass(frozen=True)
class CommandFrame:
    seq: int
    command: Command
    arg: int = 0

    def to_payload(self) -> bytes:
        return _COMMAND_STRUCT.pack(self.seq & 0xFFFFFFFF, int(self.command), self.arg)

    @classmethod
    def from_payload(cls, payload: bytes) -> "CommandFrame":
        if len(payload) != COMMAND_PAYLOAD_SIZE:
            raise ProtocolError(
                f"command payload is {len(payload)} bytes, expected {COMMAND_PAYLOAD_SIZE}"
            )
        seq, command, arg = _COMMAND_STRUCT.unpack(payload)
        return cls(seq=seq, command=Command(command), arg=arg)

    def encode(self) -> bytes:
        return encode_frame(MsgType.COMMAND, self.to_payload())


@dataclass(frozen=True)
class AckFrame:
    ack_seq: int       # seq of the frame being answered
    ref_type: MsgType  # which message type it answers
    code: AckCode
    detail: int = 0

    def to_payload(self) -> bytes:
        return _ACK_STRUCT.pack(
            self.ack_seq & 0xFFFFFFFF, int(self.ref_type), int(self.code), self.detail
        )

    @classmethod
    def from_payload(cls, payload: bytes) -> "AckFrame":
        if len(payload) != ACK_PAYLOAD_SIZE:
            raise ProtocolError(
                f"ack payload is {len(payload)} bytes, expected {ACK_PAYLOAD_SIZE}"
            )
        ack_seq, ref_type, code, detail = _ACK_STRUCT.unpack(payload)
        return cls(
            ack_seq=ack_seq, ref_type=MsgType(ref_type), code=AckCode(code), detail=detail
        )

    def encode(self) -> bytes:
        return encode_frame(MsgType.ACK, self.to_payload())


@dataclass(frozen=True)
class LogFrame:
    """Diagnostics as a typed frame so the control port carries no loose text."""

    level: LogLevel
    text: str

    def to_payload(self) -> bytes:
        raw = self.text.encode("ascii", errors="replace")[:LOG_TEXT_MAX]
        return bytes([int(self.level)]) + raw

    @classmethod
    def from_payload(cls, payload: bytes) -> "LogFrame":
        if not payload:
            raise ProtocolError("log payload is empty")
        return cls(
            level=LogLevel(payload[0]),
            text=payload[1:].decode("ascii", errors="replace"),
        )

    def encode(self) -> bytes:
        return encode_frame(MsgType.LOG, self.to_payload())


def _expect(name: str, payload: bytes, size: int) -> None:
    if len(payload) != size:
        raise ProtocolError(f"{name} payload is {len(payload)} bytes, expected {size}")


def _slots(values, name: str) -> tuple:
    out = tuple(int(v) for v in values)
    if len(out) != BIPED_SLOTS:
        raise ProtocolError(f"{name} needs {BIPED_SLOTS} values, got {len(out)}")
    return out


@dataclass(frozen=True)
class BipedStateFrame:
    """ESP32 -> Mac, biped. Positions and targets are raw EM-2030 counts (0..3000),
    one per slot.

    `gravity` (unit vector, down) and `gyro` (rad/s) are in the IMU chip's axes;
    the Mac rotates them into the trunk frame (configs/*_imu.yaml).

    The timing fields are on the firmware's clock (docs/09-biped-firmware.md §5).
    The sweep of status reads started at t_us - pos_age_us; slot i's read was sent
    read_us[i] after that, in slot order. target[] went out on the bus at goal_t_us,
    goal_wait_us after the firmware took its action off the USB port.
    """

    seq: int
    t_us: int
    session_id: int
    pos: tuple                 # counts per slot; only bits set in pos_valid mean anything
    pos_valid: int             # bit i: slot i was read this cycle
    pos_age_us: int            # age at t_us of the first position read of the cycle
    gravity: tuple             # int16, unit vector * GRAVITY_SCALE, chip axes
    gyro: tuple                # int16, mrad/s, chip axes, bias removed, mean since the last frame
    imu_age_us: int
    target: tuple              # counts actually commanded (after clamp and slew, or the hold)
    action_seq: int
    flags: BipedFlag
    mode: Mode
    fault: Fault
    fault_joint: int           # slot the fault is about, NO_JOINT otherwise
    temp_c: tuple              # per servo, refreshed every cycle it is read
    volt_dv: int               # lowest servo supply voltage this cycle, 0.1 V
    goal_t_us: int = 0         # when the goal write of target[] had left the UART; 0 none yet
    goal_wait_us: int = 0      # from the USB read that brought its action to then
    read_us: tuple = (READ_US_NONE,) * BIPED_SLOTS  # per slot, sent after the sweep started
    cycle_us: int = 0          # since the previous sweep started
    bus_us: int = 0            # this sweep, in status reads (and the waits after a goal SYNC WRITE)
    imu_us: int = 0            # ... in IMU polls between them
    host_us: int = 0           # ... serving the Mac between them (actions, goal writes)
    gain_us: int = 0           # the armed P readback after the previous state frame
    tx_us: int = 0             # encoding and queueing the previous state frame

    @property
    def gravity_unit(self) -> tuple:
        return tuple(v / GRAVITY_SCALE for v in self.gravity)

    @property
    def gyro_rad_s(self) -> tuple:
        return tuple(v / GYRO_SCALE for v in self.gyro)

    def slots_valid(self, mask: int) -> bool:
        """Every slot in `mask` was read this cycle."""
        return self.pos_valid & mask == mask

    @property
    def sweep_t_us(self) -> int:
        """When this cycle's status reads started, firmware clock."""
        return (self.t_us - self.pos_age_us) & 0xFFFFFFFF

    def read_t_us(self, slot: int):
        """When slot `slot`'s status read was sent, firmware clock; None if not read."""
        if self.read_us[slot] == READ_US_NONE:
            return None
        return (self.sweep_t_us + self.read_us[slot]) & 0xFFFFFFFF

    def to_payload(self) -> bytes:
        return _BIPED_STATE_STRUCT.pack(
            self.seq & 0xFFFFFFFF, self.t_us & 0xFFFFFFFF, self.session_id,
            *_slots(self.pos, "pos"), self.pos_valid, clamp_age_us(self.pos_age_us),
            *self.gravity, *self.gyro, clamp_age_us(self.imu_age_us),
            *_slots(self.target, "target"), self.action_seq & 0xFFFFFFFF,
            int(self.flags), int(self.mode), int(self.fault), self.fault_joint,
            *_slots(self.temp_c, "temp_c"), self.volt_dv,
            self.goal_t_us & 0xFFFFFFFF, clamp_age_us(self.goal_wait_us),
            *_slots(self.read_us, "read_us"), *(clamp_age_us(v) for v in (
                self.cycle_us, self.bus_us, self.imu_us, self.host_us, self.gain_us,
                self.tx_us)),
        )

    @classmethod
    def from_payload(cls, payload: bytes) -> "BipedStateFrame":
        _expect("biped state", payload, BIPED_STATE_PAYLOAD_SIZE)
        f = _BIPED_STATE_STRUCT.unpack(payload)
        n = BIPED_SLOTS
        i = 3
        pos = f[i:i + n]; i += n
        pos_valid, pos_age = f[i], f[i + 1]; i += 2
        gravity = f[i:i + 3]; i += 3
        gyro = f[i:i + 3]; i += 3
        imu_age = f[i]; i += 1
        target = f[i:i + n]; i += n
        action_seq, flags, mode, fault, fault_joint = f[i:i + 5]; i += 5
        temp = f[i:i + n]; i += n
        volt = f[i]; i += 1
        goal_t, goal_wait = f[i], f[i + 1]; i += 2
        read_us = f[i:i + n]; i += n
        cycle, bus, imu, host, gain, tx = f[i:i + 6]
        return cls(
            seq=f[0], t_us=f[1], session_id=f[2], pos=tuple(pos), pos_valid=pos_valid,
            pos_age_us=pos_age, gravity=tuple(gravity), gyro=tuple(gyro), imu_age_us=imu_age,
            target=tuple(target), action_seq=action_seq, flags=BipedFlag(flags), mode=Mode(mode),
            fault=Fault(fault), fault_joint=fault_joint, temp_c=tuple(temp), volt_dv=volt,
            goal_t_us=goal_t, goal_wait_us=goal_wait, read_us=tuple(read_us), cycle_us=cycle,
            bus_us=bus, imu_us=imu, host_us=host, gain_us=gain, tx_us=tx,
        )

    def encode(self) -> bytes:
        return encode_frame(MsgType.BIPED_STATE, self.to_payload())


@dataclass(frozen=True)
class BipedActionFrame:
    """Mac -> ESP32, biped: one target per slot, raw servo counts. Only the slots the
    limits mark as driven take theirs; the others are ignored."""

    seq: int
    ref_state_seq: int
    target: tuple
    flags: int = 0

    def to_payload(self) -> bytes:
        return _BIPED_ACTION_STRUCT.pack(
            self.seq & 0xFFFFFFFF, self.ref_state_seq & 0xFFFFFFFF,
            *_slots(self.target, "target"), self.flags,
        )

    @classmethod
    def from_payload(cls, payload: bytes) -> "BipedActionFrame":
        _expect("biped action", payload, BIPED_ACTION_PAYLOAD_SIZE)
        f = _BIPED_ACTION_STRUCT.unpack(payload)
        n = BIPED_SLOTS
        return cls(seq=f[0], ref_state_seq=f[1], target=tuple(f[2:2 + n]), flags=f[2 + n])

    def encode(self) -> bytes:
        return encode_frame(MsgType.BIPED_ACTION, self.to_payload())


@dataclass(frozen=True)
class BipedLimitsFrame:
    """Mac -> ESP32, biped: what the firmware enforces for this session.

    Every slot gets a role. Driven (bit in `drive_mask`): follows BIPED_ACTION,
    clamped to lo..hi (counts, lo < hi whatever the joint's sign) and slewed at
    `rate_counts_s`. Held (bit in `hold_mask`): lo == hi is the count it is held at,
    reached from wherever ARM finds it at `hold_rate_counts_s`, whatever the actions
    say. Off (neither): never torqued, and not read while these limits stand. The
    tilt limit is the trunk's tilt from its pose at ARM. Answered by an ACK; ARM is
    refused until one has been accepted.
    """

    seq: int
    lo: tuple
    hi: tuple
    rate_counts_s: int
    tilt_limit_cdeg: int
    drive_mask: int = 0
    hold_mask: int = 0
    hold_rate_counts_s: int = 0

    def to_payload(self) -> bytes:
        return _BIPED_LIMITS_STRUCT.pack(
            self.seq & 0xFFFFFFFF, *_slots(self.lo, "lo"), *_slots(self.hi, "hi"),
            self.rate_counts_s, self.tilt_limit_cdeg, self.drive_mask, self.hold_mask,
            self.hold_rate_counts_s,
        )

    @classmethod
    def from_payload(cls, payload: bytes) -> "BipedLimitsFrame":
        _expect("biped limits", payload, BIPED_LIMITS_PAYLOAD_SIZE)
        f = _BIPED_LIMITS_STRUCT.unpack(payload)
        n = BIPED_SLOTS
        return cls(seq=f[0], lo=tuple(f[1:1 + n]), hi=tuple(f[1 + n:1 + 2 * n]),
                   rate_counts_s=f[1 + 2 * n], tilt_limit_cdeg=f[2 + 2 * n],
                   drive_mask=f[3 + 2 * n], hold_mask=f[4 + 2 * n], hold_rate_counts_s=f[5 + 2 * n])

    def encode(self) -> bytes:
        return encode_frame(MsgType.BIPED_LIMITS, self.to_payload())


@dataclass(frozen=True)
class BipedGainsFrame:
    """Mac -> ESP32, biped: the EM-2030 gains the next ARM writes to every driven and
    held servo and reads back. GAIN_KEEP16 / GAIN_KEEP8: the servo's baseline, what it
    had before any session changed it (BipedServoGainsFrame.base_*). Without one, and
    again after HELLO: P_GAIN_DEFAULT and the baseline for the rest. Refused while
    armed. All of it RAM: FLASH_SWITCH stays 0.
    """

    seq: int
    p: int = P_GAIN_DEFAULT
    i: int = GAIN_KEEP16
    d: int = GAIN_KEEP16
    deadband: int = GAIN_KEEP8     # x 0.1 deg, CW and CCW alike
    acc: int = GAIN_KEEP8          # x 50 deg/s^2, mode 1's acceleration
    dec: int = GAIN_KEEP8          # ... and deceleration

    def resolve(self, base: dict) -> dict:
        """What a servo with baseline `base` (GAIN_FIELDS) runs at: firmware em3::Resolve."""
        out = dict(base)
        for k in ("p", "i", "d"):
            if getattr(self, k) != GAIN_KEEP16:
                out[k] = getattr(self, k)
        if self.deadband != GAIN_KEEP8:
            out["deadband_cw"] = out["deadband_ccw"] = self.deadband
        for k in ("acc", "dec"):
            if getattr(self, k) != GAIN_KEEP8:
                out[k] = getattr(self, k)
        return out

    def to_payload(self) -> bytes:
        return _BIPED_GAINS_STRUCT.pack(self.seq & 0xFFFFFFFF, self.p, self.i, self.d,
                                        self.deadband, self.acc, self.dec)

    @classmethod
    def from_payload(cls, payload: bytes) -> "BipedGainsFrame":
        _expect("biped gains", payload, BIPED_GAINS_PAYLOAD_SIZE)
        return cls(*_BIPED_GAINS_STRUCT.unpack(payload))

    def encode(self) -> bytes:
        return encode_frame(MsgType.BIPED_GAINS, self.to_payload())


GAIN_FIELDS = ("p", "i", "d", "deadband_cw", "deadband_ccw", "punch", "acc", "dec")


@dataclass(frozen=True)
class BipedServoGainsFrame:
    """ESP32 -> Mac, biped: one EM-2030's gains. Answers READ_GAINS (as the servo
    has them) and follows ARM (ServoGainsFlag.ARM: what ARM set, read back). base_*
    is the baseline a session gets for what it leaves unset."""

    slot: int
    servo_id: int
    flags: ServoGainsFlag
    p: int = 0
    i: int = 0
    d: int = 0
    deadband_cw: int = 0       # x 0.1 deg
    deadband_ccw: int = 0
    punch: int = 0             # x 0.1 %
    acc: int = 0               # x 50 deg/s^2
    dec: int = 0
    base_p: int = 0
    base_i: int = 0
    base_d: int = 0
    base_deadband_cw: int = 0
    base_deadband_ccw: int = 0
    base_punch: int = 0
    base_acc: int = 0
    base_dec: int = 0

    def gains(self) -> Optional[dict]:
        if not self.flags & ServoGainsFlag.READ:
            return None
        return {k: getattr(self, k) for k in GAIN_FIELDS}

    def base(self) -> Optional[dict]:
        if not self.flags & ServoGainsFlag.BASE:
            return None
        return {k: getattr(self, "base_" + k) for k in GAIN_FIELDS}

    def to_payload(self) -> bytes:
        return _BIPED_SERVO_GAINS_STRUCT.pack(
            self.slot, self.servo_id, int(self.flags),
            *(getattr(self, k) for k in GAIN_FIELDS),
            *(getattr(self, "base_" + k) for k in GAIN_FIELDS),
        )

    @classmethod
    def from_payload(cls, payload: bytes) -> "BipedServoGainsFrame":
        _expect("biped servo gains", payload, BIPED_SERVO_GAINS_PAYLOAD_SIZE)
        f = _BIPED_SERVO_GAINS_STRUCT.unpack(payload)
        return cls(f[0], f[1], ServoGainsFlag(f[2]), *f[3:])

    def encode(self) -> bytes:
        return encode_frame(MsgType.BIPED_SERVO_GAINS, self.to_payload())


@dataclass
class BipedServoVelFrame:
    """ESP32 -> Mac, biped_md firmware: the servos' velocity registers as read in the sweep of BIPED_STATE `seq`, raw,
    one per slot. The register's unit and sign have never been checked (docs/results/2026-11-07-microduck-finetune.md)."""

    seq: int
    vel: tuple

    def to_payload(self) -> bytes:
        return _BIPED_SERVO_VEL_STRUCT.pack(self.seq, *self.vel)

    @classmethod
    def from_payload(cls, payload: bytes) -> "BipedServoVelFrame":
        _expect("biped servo velocity", payload, BIPED_SERVO_VEL_PAYLOAD_SIZE)
        f = _BIPED_SERVO_VEL_STRUCT.unpack(payload)
        return cls(f[0], tuple(f[1:]))

    def encode(self) -> bytes:
        return encode_frame(MsgType.BIPED_SERVO_VEL, self.to_payload())


class PolicyRun(IntEnum):
    """BIPED_POLICY_CMD.run, and what BIPED_POLICY says is running."""
    OFF = 0
    LIVE = 1      # the board's policy drives the servos (armed only), through BipedSafety like a host action
    SHADOW = 2    # computed and reported every cycle, never applied; armed or not


class PolicyStatus(IntFlag):
    """BIPED_POLICY.status: why LIVE is not driving, when it is not."""
    NONE = 0
    NO_SETUP = 1 << 0       # no accepted BIPED_POLICY_SETUP this session
    NOT_ARMED = 1 << 1      # LIVE asked while not armed: nothing applied
    CMD_STALE = 1 << 2      # no BIPED_POLICY_CMD for 100 ms: stopped (the action timeout then faults)
    SENSORS = 1 << 3        # IMU or a driven joint's position not fresh this cycle: nothing applied
    REJECTED = 1 << 4       # BipedSafety refused the board's own action
    FROM_RAM = 1 << 5       # the weights run from internal RAM (else from flash)


@dataclass(frozen=True)
class BipedPolicySetupFrame:
    """Mac -> ESP32, biped_onboard: what the policy flashed into the board needs from the Mac's calibration, per
    session (HELLO drops it). `policy_id` must be the flashed one's (the first 4 bytes of its policy_N.npz's
    sha256, ostrbot/md_onboard.py policy_id), or BAD_POLICY. Per policy joint, in the policy's order: the servo's
    zero (counts), sign (+-1) and frame slot; counts per radian; `mount` the IMU chip -> trunk rotation, row-major."""

    seq: int
    policy_id: int
    zero: tuple
    sign: tuple
    slot: tuple
    counts_per_rad: float
    mount: tuple

    def to_payload(self) -> bytes:
        for name in ("zero", "sign", "slot"):
            if len(getattr(self, name)) != MD_JOINTS:
                raise ProtocolError(f"{name} needs {MD_JOINTS} values")
        if len(self.mount) != 9:
            raise ProtocolError("mount needs 9 values")
        return _BIPED_POLICY_SETUP_STRUCT.pack(self.seq & 0xFFFFFFFF, self.policy_id & 0xFFFFFFFF, *self.zero,
                                               *(int(v) for v in self.sign), *(int(v) for v in self.slot),
                                               self.counts_per_rad, *self.mount)

    @classmethod
    def from_payload(cls, payload: bytes) -> "BipedPolicySetupFrame":
        _expect("biped policy setup", payload, BIPED_POLICY_SETUP_PAYLOAD_SIZE)
        f = _BIPED_POLICY_SETUP_STRUCT.unpack(payload)
        n = MD_JOINTS
        return cls(f[0], f[1], tuple(f[2:2 + n]), tuple(f[2 + n:2 + 2 * n]), tuple(f[2 + 2 * n:2 + 3 * n]),
                   f[2 + 3 * n], tuple(f[3 + 3 * n:]))

    def encode(self) -> bytes:
        return encode_frame(MsgType.BIPED_POLICY_SETUP, self.to_payload())


@dataclass(frozen=True)
class BipedPolicyCmdFrame:
    """Mac -> ESP32, biped_onboard, every cycle: run (PolicyRun) and the command vx, vy (m/s), wz (rad/s). It is the
    on-board policy's keepalive: 100 ms without one and LIVE stops, after which the firmware's action timeout faults."""

    seq: int
    run: int
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0

    def to_payload(self) -> bytes:
        return _BIPED_POLICY_CMD_STRUCT.pack(self.seq & 0xFFFFFFFF, int(self.run), self.vx, self.vy, self.wz)

    @classmethod
    def from_payload(cls, payload: bytes) -> "BipedPolicyCmdFrame":
        _expect("biped policy cmd", payload, BIPED_POLICY_CMD_PAYLOAD_SIZE)
        return cls(*_BIPED_POLICY_CMD_STRUCT.unpack(payload))

    def encode(self) -> bytes:
        return encode_frame(MsgType.BIPED_POLICY_CMD, self.to_payload())


@dataclass(frozen=True)
class BipedPolicyFrame:
    """ESP32 -> Mac, biped_onboard: one cycle of the on-board policy, sent right after the BIPED_STATE `seq` whose
    sample it used, whenever a run is asked for. `obs` is exactly what went into the network and `action` what came
    out (the target is default + action_scale * action, clamped and slewed by BipedSafety; the state frame has it).
    `infer_us`: the network alone; `dt_us`: the time step of the joint-speed difference."""

    seq: int
    policy_id: int
    run: int
    status: int
    infer_us: int
    dt_us: int
    obs: tuple
    action: tuple

    def to_payload(self) -> bytes:
        return _BIPED_POLICY_STRUCT.pack(self.seq & 0xFFFFFFFF, self.policy_id & 0xFFFFFFFF, self.run, self.status,
                                         clamp_age_us(self.infer_us), clamp_age_us(self.dt_us), *self.obs, *self.action)

    @classmethod
    def from_payload(cls, payload: bytes) -> "BipedPolicyFrame":
        _expect("biped policy", payload, BIPED_POLICY_PAYLOAD_SIZE)
        f = _BIPED_POLICY_STRUCT.unpack(payload)
        return cls(f[0], f[1], f[2], f[3], f[4], f[5], tuple(f[6:6 + MD_OBS]), tuple(f[6 + MD_OBS:]))

    def encode(self) -> bytes:
        return encode_frame(MsgType.BIPED_POLICY, self.to_payload())


class RunKind(IntEnum):
    """BIPED_MODE.run: what the board is running on its own (firmware/src/md_modes.h)."""
    NONE = 0
    WALK = 1      # A: ramp, stand, walk (vx, wz, duration), stand
    GETUP = 2     # B alone (from face-down), then A standing once upright
    TOPRONE = 3   # C alone (from any fallen pose to face-down), then torque off
    RECOVER = 4   # A walking; on a fall C -> B -> A (runs/diag_1130_v16/chain.py)
    POSE = 5      # no policy: ramp to A's default pose and hold it (static measurements)


class PolicyRole(IntEnum):
    NONE = 0
    A = 1
    B = 2
    C = 3


class RunSource(IntEnum):
    BOOT = 0
    WIFI = 1
    USB = 2


@dataclass(frozen=True)
class BipedModeFrame:
    """ESP32 -> Mac, biped_onboard: sent (and stored in the run log) whenever the run, its phase or the active policy
    changes. `seq`: the BIPED_STATE it follows; `phase`/`reason`: firmware/src/md_modes.h MdPhase / MdReason."""

    seq: int
    t_us: int
    run: int
    phase: int
    role: int
    reason: int
    policy_id: int
    vx: float
    wz: float
    duration_ms: int
    source: int

    def to_payload(self) -> bytes:
        return _BIPED_MODE_STRUCT.pack(self.seq & 0xFFFFFFFF, self.t_us & 0xFFFFFFFF, self.run, self.phase, self.role,
                                       self.reason, self.policy_id & 0xFFFFFFFF, self.vx, self.wz,
                                       min(int(self.duration_ms), 0xFFFF), self.source)

    @classmethod
    def from_payload(cls, payload: bytes) -> "BipedModeFrame":
        _expect("biped mode", payload, BIPED_MODE_PAYLOAD_SIZE)
        return cls(*_BIPED_MODE_STRUCT.unpack(payload))

    def encode(self) -> bytes:
        return encode_frame(MsgType.BIPED_MODE, self.to_payload())


class NetKey(IntEnum):
    """NET_CONFIG.key. Values are stored in the board's NVS (namespace "ostrnet") and never sent back."""
    ERASE = 0      # forget every network setting
    SSID = 1
    PASSWORD = 2
    TOKEN = 3      # 32 bytes, the HMAC key of every authenticated WiFi request
    HOSTNAME = 4   # mDNS name, default "ostrbot"
    AP_PASSWORD = 5
    WIFI_MODE = 6  # "sta+ap" (default), "sta", "ap", "off"
    APPLY = 7      # restart the network task with the stored settings


@dataclass(frozen=True)
class NetConfigFrame:
    """Mac -> ESP32, biped_onboard, disarmed only: one setting. ACK detail = the key."""

    seq: int
    key: int
    value: bytes = b""

    def to_payload(self) -> bytes:
        if len(self.value) > NET_CONFIG_VALUE_MAX:
            raise ProtocolError(f"net config value longer than {NET_CONFIG_VALUE_MAX} bytes")
        return _NET_CONFIG_STRUCT.pack(self.seq & 0xFFFFFFFF, int(self.key), len(self.value), bytes(self.value))

    @classmethod
    def from_payload(cls, payload: bytes) -> "NetConfigFrame":
        _expect("net config", payload, NET_CONFIG_PAYLOAD_SIZE)
        seq, key, n, value = _NET_CONFIG_STRUCT.unpack(payload)
        if n > NET_CONFIG_VALUE_MAX:
            raise ProtocolError("net config length")
        return cls(seq, key, value[:n])

    def encode(self) -> bytes:
        return encode_frame(MsgType.NET_CONFIG, self.to_payload())


_PAYLOAD_PARSERS = {
    MsgType.STATE: StateFrame.from_payload,
    MsgType.ACTION: ActionFrame.from_payload,
    MsgType.COMMAND: CommandFrame.from_payload,
    MsgType.ACK: AckFrame.from_payload,
    MsgType.LOG: LogFrame.from_payload,
    MsgType.BIPED_STATE: BipedStateFrame.from_payload,
    MsgType.BIPED_ACTION: BipedActionFrame.from_payload,
    MsgType.BIPED_LIMITS: BipedLimitsFrame.from_payload,
    MsgType.BIPED_GAINS: BipedGainsFrame.from_payload,
    MsgType.BIPED_SERVO_GAINS: BipedServoGainsFrame.from_payload,
    MsgType.BIPED_SERVO_VEL: BipedServoVelFrame.from_payload,
    MsgType.BIPED_POLICY_SETUP: BipedPolicySetupFrame.from_payload,
    MsgType.BIPED_POLICY_CMD: BipedPolicyCmdFrame.from_payload,
    MsgType.BIPED_POLICY: BipedPolicyFrame.from_payload,
    MsgType.BIPED_MODE: BipedModeFrame.from_payload,
    MsgType.NET_CONFIG: NetConfigFrame.from_payload,
}

# Union rather than `X | Y`: this module stays importable on a stock
# /usr/bin/python3 (3.9 on this Mac) so a serial sniff needs no venv.
Frame = Union[StateFrame, ActionFrame, CommandFrame, AckFrame, LogFrame,
              BipedStateFrame, BipedActionFrame, BipedLimitsFrame, BipedGainsFrame,
              BipedServoGainsFrame, BipedServoVelFrame, BipedPolicySetupFrame, BipedPolicyCmdFrame,
              BipedPolicyFrame, BipedModeFrame, NetConfigFrame]


def encode_frame(msg_type: MsgType, payload: bytes) -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ProtocolError(f"payload of {len(payload)} bytes exceeds {MAX_PAYLOAD}")
    body = bytes([PROTOCOL_VERSION, int(msg_type), len(payload)]) + payload
    return MAGIC + body + struct.pack("<H", crc16_ccitt(body))


def decode_payload(msg_type: MsgType, payload: bytes) -> Frame:
    parser = _PAYLOAD_PARSERS.get(msg_type)
    if parser is None:
        raise ProtocolError(f"no parser for message type {msg_type!r}")
    return parser(payload)


@dataclass
class DecoderStats:
    frames: int = 0
    crc_errors: int = 0
    version_errors: int = 0
    type_errors: int = 0
    payload_errors: int = 0
    bytes_discarded: int = 0  # bytes dropped while hunting for the magic

    @property
    def errors(self) -> int:
        return (
            self.crc_errors + self.version_errors + self.type_errors + self.payload_errors
        )


class FrameDecoder:
    """Resynchronising stream decoder: handles fragmentation and coalescing.

    A bad CRC, unknown version or unknown type drops *only* the leading magic
    byte and rescans, so a frame that happens to start inside the corrupted
    bytes is still found (docs/04 §5.1: "解包支持分片、粘包、校验失败后的重新同步").
    """

    def __init__(self, max_buffer: int = 4096):
        self._buf = bytearray()
        self._max_buffer = max_buffer
        self.stats = DecoderStats()

    def reset(self) -> None:
        self._buf.clear()

    def feed(self, data: bytes) -> list[Frame]:
        self._buf.extend(data)
        if len(self._buf) > self._max_buffer:
            # Nothing parseable in a buffer this large: keep the tail, which is
            # where a fresh frame can still start.
            drop = len(self._buf) - self._max_buffer
            self.stats.bytes_discarded += drop
            del self._buf[:drop]
        return list(self._drain())

    def _drop_one(self) -> None:
        self.stats.bytes_discarded += 1
        del self._buf[:1]

    def _drain(self):
        while True:
            start = self._buf.find(MAGIC)
            if start < 0:
                # Keep a single trailing byte: it may be the first magic byte.
                keep = 1 if self._buf[-1:] == MAGIC[:1] else 0
                drop = len(self._buf) - keep
                if drop > 0:
                    self.stats.bytes_discarded += drop
                    del self._buf[: drop]
                return
            if start > 0:
                self.stats.bytes_discarded += start
                del self._buf[:start]
            if len(self._buf) < HEADER_SIZE:
                return
            version, raw_type, payload_len = self._buf[2], self._buf[3], self._buf[4]
            total = HEADER_SIZE + payload_len + CRC_SIZE
            if len(self._buf) < total:
                return
            body = bytes(self._buf[2 : HEADER_SIZE + payload_len])
            crc_rx = struct.unpack_from("<H", self._buf, HEADER_SIZE + payload_len)[0]
            if crc_rx != crc16_ccitt(body):
                self.stats.crc_errors += 1
                self._drop_one()
                continue
            if version != PROTOCOL_VERSION:
                self.stats.version_errors += 1
                del self._buf[:total]
                continue
            try:
                msg_type = MsgType(raw_type)
            except ValueError:
                self.stats.type_errors += 1
                del self._buf[:total]
                continue
            payload = bytes(self._buf[HEADER_SIZE : HEADER_SIZE + payload_len])
            del self._buf[:total]
            try:
                frame = decode_payload(msg_type, payload)
            except (ProtocolError, ValueError):
                self.stats.payload_errors += 1
                continue
            self.stats.frames += 1
            yield frame


class StateGate:
    """Host-side filter: keep only the newest state frame of the live session.

    The ESP32 bumps `session_id` on every HELLO, so frames still in the USB
    buffers from before a reconnect are dropped instead of being treated as
    fresh (docs/04 §5.1). Out-of-order and duplicate sequence numbers are
    dropped too; the loop always acts on the newest accepted frame.
    """

    def __init__(self, max_age_us: Optional[int] = None):
        self.session_id: Optional[int] = None
        self.last_seq: Optional[int] = None
        self.max_age_us = max_age_us
        self.dropped_session = 0
        self.dropped_order = 0
        self.dropped_stale = 0
        self.dropped_invalid = 0

    def bind(self, session_id: int) -> None:
        """Adopt the session id reported by the HELLO ack and clear history."""
        self.session_id = session_id
        self.last_seq = None

    def accept(self, frame: StateFrame) -> bool:
        if self.session_id is None:
            self.session_id = frame.session_id
        elif frame.session_id != self.session_id:
            self.dropped_session += 1
            return False
        if self.last_seq is not None and frame.seq <= self.last_seq:
            self.dropped_order += 1
            return False
        if not frame.sensors_valid:
            self.dropped_invalid += 1
            return False
        if self.max_age_us is not None and frame.max_age_us > self.max_age_us:
            self.dropped_stale += 1
            return False
        self.last_seq = frame.seq
        return True
