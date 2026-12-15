// Pins, rates and calibration for the stage-1 rotary pendulum rig.
//
// Pin map: docs/01-rotary-pendulum.md §4.2, ESP32-S3-DevKitC-1 (N16R8)
// numbering. The board on the bench is an ESP32-S3, NOT the WROOM-32 the BOM
// originally listed, so the WROOM-32 pin table does not apply: GPIO22 does not
// exist on the S3 at all, GPIO19/20 are the native USB pins, GPIO0/3/45/46 are
// strapping pins, GPIO26-32 are taken by the flash and GPIO33-37 by the octal
// PSRAM once it is enabled. Every pin below avoids all of those; the IMU was moved to GPIO39-42
// for the N16R8 on-board policy build (2026-11-12).
//
// Values marked UNVERIFIED are not measured on hardware yet; every one of them
// has to be checked during the first power-on sequence (docs/01 §4.3) before
// the arm is attached.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "protocol.h"

namespace ostr {

// BOOT button on the ESP32-S3 DevKitC: active-low; download strap at reset. The same GPIO0 key on the
// OstrBot controller board v1.
constexpr int kPolicyBootPin = 0;

#ifdef OSTR_BOARD_V1
// ---- OstrBot controller board v1 (docs/hardware/ostr-board, envs *_ostr) ----
// Same ESP32-S3 N16R8 (WROOM-1 module), same servo bus pins (17/18) and IMU pins (39-42) as the
// DevKitC; what differs is below. docs/hardware/ostr-board/firmware-port.md has the full list.
//  - USB: the S3's own USB-Serial-JTAG on GPIO19/20 (Serial = HWCDC, /dev/cu.usbmodem*), no CH340.
//  - Servo bus: the board's 74LVC2G241 interface, no URT-2. As fabricated (R18 fitted, "way A" in the README
//    §2) the direction comes from TX itself and the MCU side has no echo, so the bus code is unchanged
//    (em3_scan_ostr: thousands of reads, 0 failures, 2026-12-09). Way B (R19 instead of R18: direction from
//    GPIO16 as the UART's RTS in RS485 half-duplex mode) is OSTR_BUS_RTS_DIR, NOT tried on hardware.
//  - Battery: 100k over 33k divider into GPIO1 (ADC1_CH0, usable with WiFi on); 8.4 V reads 2.08 V.
//  - Status LED on GPIO2 (lit = high; the README marks it optional, not yet checked on the board).
constexpr const char* kBoardName = "ostr_v1";
constexpr int kVbatSensePin = 1;
constexpr float kVbatDivider = 133.0f / 33.0f;
constexpr int kStatusLedPin = 2;
constexpr int kServoDirPin = 16;  // way B only
#endif

// ---- USB link to the Mac ------------------------------------------------
// docs/04 §5.1 set 921600 as the starting point, but this board's USB bridge
// is a CH340G (1a86:7523), not a USB-CDC port: at 921600 the flash upload loses
// the chip after the baud switch and the runtime stream decodes as pure noise
// (2026-09-19 bench). 460800 is the fastest rate this bridge holds. The frame
// budget still fits easily: 45000 bit/s is 9.8% of the line, 0.78ms per state
// frame, well inside the 40ms end-to-end budget of §5.2.
constexpr uint32_t kUsbBaud = 460800;

// ---- Servo bus (UART2 -> URT2 -> SC0043) ---------------------------------
constexpr int kServoTxPin = 17;  // ESP32 TX2 -> URT2 "MCU sends" pin
constexpr int kServoRxPin = 18;  // ESP32 RX2 <- URT2 "returns to MCU" pin
// VERIFIED 2026-09-19 over URT2's own USB port: this servo answers at 500000
// baud as ID 1, and its BAUD_CODE register reads 1, which is 500000.
constexpr uint32_t kServoBaud = 500000;
constexpr uint8_t kServoId = 1;
constexpr uint32_t kServoReplyTimeoutUs = 3000;  // per transaction

// SC0043 position mode: 0..1023 counts over ~270 deg (docs/01 "选型依据").
// UNVERIFIED: the product page and datasheet disagree on the travel angle, so
// measure counts-per-degree during calibration and update these two numbers.
constexpr float kServoCountsPerRev = 1024.0f;
constexpr float kServoRangeDeg = 270.0f;
constexpr float kServoCountsPerDeg = kServoCountsPerRev / kServoRangeDeg;  // ~3.79

// theta = (count - kServoZeroCount) * kServoDirection / kServoCountsPerDeg.
// UNVERIFIED placeholders: the zero is the mechanical centre recorded during
// calibration, the direction sign is whichever makes +theta match the sim.
//
// The zero must stay away from the counter's wrap. Turning the horn by hand on
// the bench walked the count 14 -> 1 -> 6 -> 1022, so 0/1023 is a real
// discontinuity, and ThetaFromCounts() subtracts without unwrapping. At 512
// the +-45deg working range is roughly 342..682, nowhere near it. If
// calibration ever lands the zero near 0 or 1023, either move the mechanical
// centre or teach ThetaFromCounts to unwrap -- a wrap inside the travel would
// read as a full-scale jump. It would fault rather than drive (the safety
// layer rejects |theta| > 50deg), but the rig would simply stop working.
constexpr uint16_t kServoZeroCount = 512;
constexpr float kServoDirection = +1.0f;

// Written with every goal position. 0 = "as fast as the servo can" for SCS
// speed registers; the real rate limit lives in SafetyController.
constexpr uint16_t kServoGoalTime = 0;
constexpr uint16_t kServoGoalSpeed = 0;

// ---- AS5600 (pendulum angle) --------------------------------------------
constexpr int kEncoderSdaPin = 8;  // Arduino-ESP32's default SDA on the S3
constexpr int kEncoderSclPin = 9;  // default SCL; the WROOM-32's 21/22 is wrong
                                    // here - GPIO22 does not exist on the S3
constexpr uint32_t kEncoderI2cHz = 400000;
constexpr uint8_t kEncoderAddress = 0x36;

// alpha = wrap(raw_rad * kEncoderDirection - kEncoderZeroRad), 0 = upright.
// UNVERIFIED: both come from the calibration run (docs/01 §4.3 step 3).
constexpr float kEncoderZeroRad = 0.0f;
constexpr float kEncoderDirection = +1.0f;

// ---- LSM6DSV16X IMU (biped, SPI) -----------------------------------------
// GPIO39-42 are routed through the GPIO matrix; external pin JTAG must not use them.
// Wiring changed from 35/36/37/38 to free the octal PSRAM pins (2026-11-12).
constexpr int kImuSckPin = 39;   // module SCL/SPC
constexpr int kImuMosiPin = 40;  // module SDA/SDI
constexpr int kImuMisoPin = 41;  // module SDO
constexpr int kImuCsPin = 42;
// The chip allows 10 MHz; 1 MHz keeps loose jumper wires out of the picture
// and still reads a 12-byte sample in ~0.15 ms.
constexpr uint32_t kImuSpiHz = 1000000;

// ---- Biped: robot v13 (biped/main.cpp) -----------------------------------
// Same board, same UART2 -> URT-2 bus (GPIO17/18), IMU and USB link as before
// (user, 2026-11-01: robot v13 keeps the ESP32-S3 DevKitC and its wiring); the
// servos are EM-2030s at 1 Mbps (em3.h). SC0043 support is gone: the last biped
// firmware for them is 3338d20.
//
// Slot i of every BIPED_* frame is servo kBipedServoIds[i] (0 = no servo there):
// the legs as configs/robot_v13_servos.yaml numbers them (left hip_yaw, hip_roll,
// hip_pitch, knee, ankle, then the right leg), then the neck and head: 31 neck
// (the neck model's neck_pitch), 32 neck_up, 33 head_yaw, 34 head_roll, 35 mouth_up.
// The firmware works in raw counts only; zero, sign and counts-per-radian stay on
// the Mac, which also decides per session which slots the policy drives, which are
// held at their zero and which are left alone (BIPED_LIMITS), so re-calibrating or
// another policy never needs a reflash. ostrbot/biped_io.py reads this table.
constexpr uint8_t kBipedServoIds[kBipedSlots] = {11, 12, 13, 14, 15, 21, 22, 23, 24, 25,
                                                 31, 32, 33, 34, 35};

constexpr uint16_t SlotMask(const uint8_t* ids, size_t n) {
  return n == 0 ? 0 : static_cast<uint16_t>(SlotMask(ids, n - 1) | (ids[n - 1] != 0 ? 1u << (n - 1) : 0u));
}
constexpr uint16_t kBipedSlotMask = SlotMask(kBipedServoIds, kBipedSlots);

// 50 Hz, the policy's rate. One cycle reads every slot in use: an EM-2030 answers
// only after its RETURN_DELAY (factory 500 us), so fifteen of them take ~13 ms at
// 1 Mbps, still with room for the goal write and a missed reply or two.
constexpr uint32_t kBipedSamplePeriodUs = 20000;
// An EM-2030's status reply comes back ~0.7 ms after the request (500 us delay +
// 18 bytes at 1 Mbps, computed; the SC0043's took 632 us); a servo that does not
// answer costs this much of the cycle.
constexpr uint32_t kBipedServoReplyTimeoutUs = 1500;
// Goal positions go out in one SYNC WRITE packet (unanswered). It worked on the
// SC0043s (2026-10-08) and the EM-2030 has the same instruction, but it is not
// tried on one yet. If its joints do not move in `stand`, set this to false: one
// acknowledged write per servo, ~1 ms each.
constexpr bool kBipedSyncWrite = true;
// Mahony gain: rad/s of correction per unit of gravity-direction error. The
// accelerometer is ignored while |a| is off 1 g by more than the gate (steps).
constexpr float kImuMahonyKp = 1.0f;
constexpr float kImuAccelGateG = 0.15f;

// ---- Scheduling ----------------------------------------------------------
constexpr uint32_t kSamplePeriodUs = 10000;   // 100 Hz sampling/reporting
constexpr uint32_t kSlowPeriodUs = 200000;    // 5 Hz temperature/voltage read
constexpr uint32_t kWatchdogTimeoutMs = 500;

}  // namespace ostr
