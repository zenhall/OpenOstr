"""Energize Lab EM-2030 ("EM3") bus servo: its memory table, host side.

Same framing and instructions as the Feetech SCS (ostrbot/scs.py: FF FF id len inst
params ~sum; PING 1, READ 2, WRITE 3), so the same packet code talks to it. What
differs is the memory table below and the byte order: 16-bit values are
**little-endian**, low byte first.

Taken from Energize Lab's ServoSDK (github.com/EnergizeLab/ServoSDK, "primary memory
table", and its Example&DemoAnnotation.md) and the EM-2030 datasheet, then read back
from one bare servo through the URT-2 at 1 Mbps (2026-10-30): the whole table 0x00..0x4D
in one read, little-endian, limits 0/3000, factory mode 1, flash switch 0; a goal
write switched the torque on; an ID write got no answer and the new ID pinged at once.
What matters to the setup tool:

- 0..3000 counts over 300 deg (0.1 deg per count), centre 1500. The potentiometer
  covers 330 deg; what it reads past 0 / 3000 is not documented.
- A write to the flash area (every address below FLASH_SWITCH) takes effect at once
  but survives a power cycle only if FLASH_SWITCH was 1 when it was written. It is 0
  from the factory: the opposite polarity of the SC0043's LOCK.
- Writing the target position of the current control mode switches the torque on by
  itself, and the goal is clamped to the angle limits: as on the SC0043.
- An ID write is answered by neither ID.
- While any alarm bit is set, a status packet carries no parameters: a read then gets
  only the error byte back. Switching the torque clears the bits.
- The control mode may only change with the torque off.
"""

from __future__ import annotations

REG_MODEL_NUMBER = 0x00         # 2 bytes; 20303 on ours (the SDK notes give 20302)
REG_FIRMWARE_VERSION = 0x02
REG_ID = 0x07                   # 0..252, factory 1
REG_BAUD_CODE = 0x08            # 7 = 1 Mbps (factory), 1 = 9600
REG_RETURN_DELAY = 0x09         # x 2 us; factory 250, i.e. 500 us before each answer
REG_RETURN_LEVEL = 0x0A         # 2 = answer every instruction (factory)
REG_MIN_ANGLE_LIMIT = 0x0B      # counts, factory 0 / 3000
REG_MAX_ANGLE_LIMIT = 0x0D
REG_MAX_TEMPERATURE = 0x0F      # deg C
REG_MAX_VOLTAGE = 0x10          # x 0.1 V, factory 90 / 33
REG_MIN_VOLTAGE = 0x11
REG_MAX_PWM = 0x12              # x 0.1 %
REG_MAX_CURRENT = 0x14          # mA: over this for CURRENT_TIME is a stall (ours: 400)
REG_CURRENT_TIME = 0x16         # ms (ours: 1000)
REG_CW_DEADBAND = 0x18          # x 0.1 deg
REG_CCW_DEADBAND = 0x19
REG_PWM_PUNCH = 0x1A            # x 0.1 %
REG_P_GAIN = 0x1B               # position loop, 2 bytes each
REG_I_GAIN = 0x1D
REG_D_GAIN = 0x1F
REG_LED_CONDITION = 0x21        # alarm bits that blink the LED
REG_SHUTDOWN_CONDITION = 0x22   # alarm bits that cut the torque (factory 0x24: stall, overheating)
REG_CONTROL_MODE = 0x23
REG_CALIBRATION = 0x24          # midpoint offset, set by the calibration instruction only
REG_FLASH_SWITCH = 0x2E         # 1: flash-area writes are kept over a power cycle
REG_LED_SWITCH = 0x2F
REG_TORQUE_SWITCH = 0x30        # 0 off, 1 on, 2 brake
REG_TARGET_PWM = 0x31
REG_TARGET_CURRENT = 0x33       # mA; in the position modes, the cap on the output current
REG_VEL_TARGET_POSITION = 0x35  # mode 1
REG_VEL_TARGET_VELOCITY = 0x37  # x 0.1 deg/s, which is counts/s
REG_VEL_TARGET_ACC = 0x39       # x 50 deg/s^2
REG_VEL_TARGET_DEC = 0x3A
REG_TIME_TARGET_ACC = 0x3B      # mode 0
REG_TIME_TARGET_POSITION = 0x3C
REG_TIME_TARGET_MOVING_TIME = 0x3E  # ms, written together with the position
REG_PRESENT_VOLTAGE = 0x40      # x 0.1 V
REG_PRESENT_TEMPERATURE = 0x41  # deg C
REG_PRESENT_PWM = 0x42
REG_PRESENT_PROFILE_VELOCITY = 0x44
REG_PRESENT_PROFILE_POSITION = 0x46
REG_PRESENT_VELOCITY = 0x48
REG_PRESENT_POSITION = 0x4A
REG_PRESENT_CURRENT = 0x4C      # mA

MODE_TIME_POSITION = 0
MODE_VELOCITY_POSITION = 1      # the one the setup tool uses: target position + velocity
MODE_CURRENT = 2
MODE_PWM = 3

MODEL_EM2030 = 20303            # what ours reads
COUNT_MAX = 3000
CENTER = 1500
FULL_SPEED = 9000               # counts/s: the factory target velocity (the datasheet's no-load speed is 7200)

# Error byte of a status packet.
ALARMS = (
    (0x01, "voltage out of its limits"),
    (0x02, "angle out of its limits"),
    (0x04, "overheating"),
    (0x08, "instruction length"),
    (0x10, "checksum"),
    (0x20, "stall (overcurrent)"),
    (0x40, "instruction parsing"),
)


def le16(value: int) -> bytes:
    return bytes([value & 0xFF, (value >> 8) & 0xFF])


def from_le16(data: bytes) -> int:
    return data[0] | (data[1] << 8)


def alarm_text(error: int) -> str:
    return ", ".join(name for bit, name in ALARMS if error & bit)
