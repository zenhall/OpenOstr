#include "as5600.h"

#include <Arduino.h>
#include <Wire.h>

namespace ostr {
namespace {
constexpr uint8_t kRegStatus = 0x0B;
constexpr uint8_t kRegRawAngleHigh = 0x0C;
constexpr uint8_t kRegAgc = 0x1A;
constexpr uint8_t kRegMagnitudeHigh = 0x1B;
constexpr uint8_t kStatusMagnetDetected = 1 << 5;  // MD
constexpr uint8_t kStatusTooWeak = 1 << 4;         // ML
constexpr uint8_t kStatusTooStrong = 1 << 3;       // MH
}  // namespace

bool As5600::Begin(int sda_pin, int scl_pin, uint32_t i2c_hz, uint8_t address) {
  address_ = address;
  if (!Wire.begin(sda_pin, scl_pin, i2c_hz)) return false;
  Wire.setTimeOut(5);  // ms; never block the 100 Hz cycle on a stuck bus
  uint8_t status = 0;
  return ReadRegisters(kRegStatus, &status, 1);
}

bool As5600::ReadRegisters(uint8_t reg, uint8_t* out, uint8_t count) {
  Wire.beginTransmission(address_);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) {  // repeated start
    ++error_count_;
    return false;
  }
  if (Wire.requestFrom(address_, count) != count) {
    ++error_count_;
    return false;
  }
  for (uint8_t i = 0; i < count; ++i) out[i] = static_cast<uint8_t>(Wire.read());
  return true;
}

bool As5600::ReadRaw(uint16_t* raw) {
  uint8_t bytes[2] = {0, 0};
  if (!ReadRegisters(kRegRawAngleHigh, bytes, 2)) return false;
  // Big-endian, 12 significant bits.
  *raw = static_cast<uint16_t>((static_cast<uint16_t>(bytes[0]) << 8) | bytes[1]) & 0x0FFF;
  return true;
}

bool As5600::ReadMagnetStatus(bool* usable, bool* weak) {
  uint8_t status = 0;
  if (!ReadRegisters(kRegStatus, &status, 1)) return false;
  // MD says the chip locked onto a magnet, MH says the field saturated the
  // front end - either of those breaks the angle. ML only says the AGC ran out
  // of gain; the angle is still produced, just noisier (see the header).
  *usable = (status & kStatusMagnetDetected) != 0 && (status & kStatusTooStrong) == 0;
  *weak = (status & kStatusTooWeak) != 0;
  return true;
}

bool As5600::ReadDiagnostics(uint8_t* status, uint8_t* agc, uint16_t* magnitude) {
  if (!ReadRegisters(kRegStatus, status, 1)) return false;
  if (!ReadRegisters(kRegAgc, agc, 1)) return false;
  uint8_t bytes[2] = {0, 0};
  if (!ReadRegisters(kRegMagnitudeHigh, bytes, 2)) return false;
  *magnitude = static_cast<uint16_t>((static_cast<uint16_t>(bytes[0]) << 8) | bytes[1]) & 0x0FFF;
  return true;
}

}  // namespace ostr
