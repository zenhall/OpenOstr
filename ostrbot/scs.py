"""Feetech SCS bus protocol, host side.

The Mac talks to the SC0043 directly over the URT2's own USB port during
bring-up and calibration; the ESP32 speaks the same protocol on its UART
(firmware/src/scs_servo.cpp). This module is the host mirror of that driver:
packet framing only, no port management and no motion policy.

Verified against the real servo on 2026-09-19 (see
docs/results/2026-09-19-sc0043-identification.md): 500000 baud, ID 1, and
16-bit registers are **big-endian** in both directions. That last point was
checked for reads (angle limits read 20/1003, position tracks a hand-turned
horn) and separately for writes (write GOAL_SPEED, read the raw bytes back)
before any position was ever commanded.

Packet layout, both directions:

    FF FF  <id>  <len>  <inst/err>  <params...>  <checksum>

where len = len(params) + 2 and checksum = ~(id + len + inst + params) & 0xFF.
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

HEADER = b"\xff\xff"

INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03

# SCS/SCSCL memory table. Every address here reads back a coherent value on
# the bench servo; PRESENT_VOLTAGE is the one exception, see the results doc.
REG_ID = 5
REG_BAUD_CODE = 6
REG_MIN_ANGLE_LIMIT = 9
REG_MAX_ANGLE_LIMIT = 11
REG_MAX_TORQUE = 16
# Position-loop gains, EEPROM area: 15/15/0 on all ten biped servos (2026-10-17), the
# factory setting as far as we know. P is what makes the joint stiff, D what damps it.
REG_P_COEF = 21
REG_D_COEF = 22
REG_I_COEF = 23
REG_TORQUE_ENABLE = 40
# Writing GOAL_POSITION switches the torque on by itself, and the servo clamps the
# goal to its own MIN/MAX_ANGLE_LIMIT (both seen on the SC0043, 2026-10-04): never
# write a goal unless the servo may move to it.
REG_GOAL_POSITION = 42
REG_GOAL_TIME = 44
REG_GOAL_SPEED = 46
REG_LOCK = 48
REG_PRESENT_POSITION = 56
REG_PRESENT_SPEED = 58
REG_PRESENT_LOAD = 60
REG_PRESENT_VOLTAGE = 62
REG_PRESENT_TEMPERATURE = 63
REG_MOVING = 66

BAUD_CODES = {
    0: 1000000, 1: 500000, 2: 250000, 3: 128000,
    4: 115200, 5: 76800, 6: 57600, 7: 38400,
}

# Position counts span 0..1023 and wrap: turning the horn by hand walked the
# count 14 -> 1 -> 6 -> 1022, so 0/1023 is a real discontinuity. Anything that
# subtracts two counts has to keep the working range clear of it.
COUNT_MAX = 1023


def checksum(data: bytes) -> int:
    """~(sum of id, len, instruction and params), low byte."""
    return (~sum(data)) & 0xFF


def build_packet(servo_id: int, instruction: int, params: bytes = b"") -> bytes:
    length = len(params) + 2
    body = bytes([servo_id, length, instruction]) + params
    return HEADER + body + bytes([checksum(body)])


def be16(value: int) -> bytes:
    return bytes([(value >> 8) & 0xFF, value & 0xFF])


def from_be16(data: bytes) -> int:
    return (data[0] << 8) | data[1]


def find_reply(
    data: bytes, sent: bytes, servo_id: int
) -> Optional[Tuple[int, bytes]]:
    """Find a status packet from `servo_id` in `data`, skipping our own echo.

    The bus is half-duplex and the URT2 loops transmitted bytes back, so `data`
    normally starts with a copy of `sent`; a frame equal to `sent` is skipped
    rather than parsed. Returns (error_byte, params), or None if no complete
    valid frame is present yet.
    """
    i = 0
    while True:
        i = data.find(HEADER, i)
        if i < 0 or i + 4 > len(data):
            return None
        reply_id, length = data[i + 2], data[i + 3]
        total = 4 + length
        if length < 2 or i + total > len(data):
            i += 1
            continue
        frame = data[i : i + total]
        body = frame[2:-1]
        if checksum(body) != frame[-1] or reply_id != servo_id:
            i += 1
            continue
        if frame == sent:
            i += total
            continue
        return frame[4], frame[5:-1]


class ScsBus:
    """One servo bus on an open pyserial port.

    Read helpers return None on a failed transaction rather than raising, so
    callers can count failures the way the firmware does instead of aborting.
    """

    def __init__(self, port, servo_id: int = 1, timeout: float = 0.05):
        self.port = port
        self.servo_id = servo_id
        self.timeout = timeout
        self.failures = 0
        self.last_error: Optional[int] = None  # error byte of the last answer; None: no answer

    def transact(
        self, instruction: int, params: bytes = b"", timeout: Optional[float] = None
    ) -> Optional[Tuple[int, bytes]]:
        packet = build_packet(self.servo_id, instruction, params)
        self.last_error = None
        self.port.reset_input_buffer()
        self.port.write(packet)
        self.port.flush()
        deadline = time.perf_counter() + (self.timeout if timeout is None else timeout)
        buf = b""
        while time.perf_counter() < deadline:
            buf += self.port.read(64)
            found = find_reply(buf, packet, self.servo_id)
            if found is not None:
                self.last_error = found[0]
                return found
            time.sleep(0.001)
        self.failures += 1
        return None

    def ping(self, timeout: float = 0.02) -> bool:
        return self.transact(INST_PING, timeout=timeout) is not None

    def read(self, addr: int, count: int) -> Optional[bytes]:
        found = self.transact(INST_READ, bytes([addr, count]))
        if found is None:
            return None
        _error, params = found
        return params if len(params) == count else None

    def read_u8(self, addr: int) -> Optional[int]:
        data = self.read(addr, 1)
        return None if data is None else data[0]

    def read_u16(self, addr: int) -> Optional[int]:
        data = self.read(addr, 2)
        return None if data is None else from_be16(data)

    def write(self, addr: int, payload: bytes) -> bool:
        return self.transact(INST_WRITE, bytes([addr]) + payload) is not None

    def write_u8(self, addr: int, value: int) -> bool:
        return self.write(addr, bytes([value & 0xFF]))

    def write_u16(self, addr: int, value: int) -> bool:
        return self.write(addr, be16(value))

    # --- convenience wrappers used by the bring-up scripts -----------------

    def position(self) -> Optional[int]:
        return self.read_u16(REG_PRESENT_POSITION)

    def travel_limits(self) -> Optional[Tuple[int, int]]:
        lo = self.read_u16(REG_MIN_ANGLE_LIMIT)
        hi = self.read_u16(REG_MAX_ANGLE_LIMIT)
        return None if lo is None or hi is None else (lo, hi)

    def set_torque(self, enable: bool) -> bool:
        return self.write_u8(REG_TORQUE_ENABLE, 1 if enable else 0)

    def torque_enabled(self) -> Optional[bool]:
        value = self.read_u8(REG_TORQUE_ENABLE)
        return None if value is None else bool(value)
