// AS5600 magnetic encoder over I2C: raw angle + magnet status.
//
// Only what the pendulum needs: RAW_ANGLE (unfiltered, no OTP writes) and
// STATUS. docs/01-rotary-pendulum.md §4.2.

#pragma once

#include <stdint.h>

namespace ostr {

class As5600 {
 public:
  bool Begin(int sda_pin, int scl_pin, uint32_t i2c_hz, uint8_t address);

  // Reads RAW_ANGLE (12 bit, 0..4095). Returns false on a bus error.
  bool ReadRaw(uint16_t* raw);

  // Reads STATUS: true when the magnet is *usable for angle output*, which is
  // MD set (the chip locked onto a magnet) and MH clear (not saturated).
  //
  // ML - field too weak - is reported separately through `weak` and does NOT
  // make the sample unusable. The AS5600 keeps outputting RAW_ANGLE with ML
  // set; it only means the AGC ran out of gain. On this bench (2026-09-20) the
  // gap could not be closed any further, yet the reading was stable to 0.5
  // count (0.04 deg, better than the 12-bit LSB), so gating ARM on ML would
  // block the rig on a condition the measurements say is workable. It stays a
  // 1 Hz warning instead, and `weak` is what keeps that warning alive.
  bool ReadMagnetStatus(bool* usable, bool* weak);

  // Reads the three registers that say *why* a magnet is unusable: STATUS
  // (MD/ML/MH bits), AGC (gain the chip had to apply: saturated low = magnet
  // too close, saturated high = too far) and MAGNITUDE (the measured field).
  // Bench diagnosis only - the control loop uses ReadMagnetStatus().
  bool ReadDiagnostics(uint8_t* status, uint8_t* agc, uint16_t* magnitude);

  uint32_t error_count() const { return error_count_; }

 private:
  bool ReadRegisters(uint8_t reg, uint8_t* out, uint8_t count);

  uint8_t address_ = 0x36;
  uint32_t error_count_ = 0;
};

}  // namespace ostr
