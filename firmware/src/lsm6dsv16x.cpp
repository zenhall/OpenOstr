#include "lsm6dsv16x.h"

#include <Arduino.h>
#include <SPI.h>
#include <math.h>

namespace ostr {
namespace {
// Register map: LSM6DSV16X datasheet DS13510 §8-9.
constexpr uint8_t kRegIfCfg = 0x03;
constexpr uint8_t kRegWhoAmI = 0x0F;
constexpr uint8_t kRegCtrl1 = 0x10;  // accel ODR / mode
constexpr uint8_t kRegCtrl2 = 0x11;  // gyro ODR / mode
constexpr uint8_t kRegCtrl3 = 0x12;  // BDU, IF_INC, SW_RESET
constexpr uint8_t kRegCtrl6 = 0x15;  // gyro full scale
constexpr uint8_t kRegCtrl8 = 0x17;  // accel full scale
constexpr uint8_t kRegStatus = 0x1E;
constexpr uint8_t kRegOutTempL = 0x20;
constexpr uint8_t kRegOutxLG = 0x22;  // gyro X/Y/Z then accel X/Y/Z, 12 bytes

constexpr uint8_t kSpiRead = 0x80;
constexpr uint8_t kIfCfgI2cI3cDisable = 1 << 0;
constexpr uint8_t kCtrl3Bdu = 1 << 6;
constexpr uint8_t kCtrl3IfInc = 1 << 2;
constexpr uint8_t kCtrl3SwReset = 1 << 0;
constexpr uint8_t kStatusGda = 1 << 1;

// High-performance mode (OP_MODE = 000), ODR code 0111 = 240 Hz for both.
constexpr uint8_t kOdr240Hz = 0x07;
constexpr uint8_t kFsG2000Dps = 0x04;
constexpr uint8_t kFsXl4G = 0x01;
// Sensitivities that go with the two full scales above (datasheet table 3).
constexpr float kGyroRadPerLsb = 70.0e-3f * static_cast<float>(M_PI) / 180.0f;
constexpr float kAccelGPerLsb = 0.122e-3f;

int16_t Le16(const uint8_t* p) {
  return static_cast<int16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}
}  // namespace

bool Lsm6dsv16x::Begin(int sck_pin, int miso_pin, int mosi_pin, int cs_pin, uint32_t spi_hz) {
  cs_pin_ = cs_pin;
  spi_hz_ = spi_hz;
  pinMode(cs_pin_, OUTPUT);
  digitalWrite(cs_pin_, HIGH);
  // CS is driven by hand, so the bus is told there is no hardware SS.
  SPI.begin(sck_pin, miso_pin, mosi_pin, -1);
  // SCK idles low after begin() and only moves to mode 3's idle-high when the
  // first transfer starts. If that happens with CS already low, the chip sees
  // one extra edge and the whole read shifts: on the bench the first WHO_AM_I
  // after a reset read 0x00. One transfer with CS high parks SCK first.
  SPI.beginTransaction(SPISettings(spi_hz_, MSBFIRST, SPI_MODE3));
  SPI.transfer(0x00);
  SPI.endTransaction();
  delay(20);  // power-on boot is ~10 ms

  who_am_i_ = ReadWhoAmI();
  if (who_am_i_ != kWhoAmI) return false;

  WriteRegister(kRegCtrl3, kCtrl3SwReset);
  for (int i = 0; i < 50 && (ReadRegister(kRegCtrl3) & kCtrl3SwReset) != 0; ++i) delay(1);
  delay(5);

  // SPI only: stop the I2C front end from ever reacting to SCK/SDI edges.
  WriteRegister(kRegIfCfg, kIfCfgI2cI3cDisable);
  WriteRegister(kRegCtrl3, kCtrl3Bdu | kCtrl3IfInc);
  WriteRegister(kRegCtrl6, kFsG2000Dps);
  WriteRegister(kRegCtrl8, kFsXl4G);
  WriteRegister(kRegCtrl1, kOdr240Hz);
  WriteRegister(kRegCtrl2, kOdr240Hz);

  // Read the configuration back: a write that did not land means MOSI is bad
  // even though MISO (WHO_AM_I) is fine.
  return ReadRegister(kRegCtrl1) == kOdr240Hz && ReadRegister(kRegCtrl2) == kOdr240Hz &&
         ReadRegister(kRegCtrl6) == kFsG2000Dps && ReadRegister(kRegCtrl8) == kFsXl4G;
}

uint8_t Lsm6dsv16x::ReadWhoAmI() { return ReadRegister(kRegWhoAmI); }

bool Lsm6dsv16x::DataReady() { return (ReadRegister(kRegStatus) & kStatusGda) != 0; }

void Lsm6dsv16x::Read(Sample* out) {
  uint8_t bytes[12];
  ReadRegisters(kRegOutxLG, bytes, sizeof(bytes));
  for (int i = 0; i < 3; ++i) {
    out->gyro_rad_s[i] = Le16(bytes + 2 * i) * kGyroRadPerLsb;
    out->accel_g[i] = Le16(bytes + 6 + 2 * i) * kAccelGPerLsb;
  }
}

float Lsm6dsv16x::ReadTemperatureC() {
  uint8_t bytes[2];
  ReadRegisters(kRegOutTempL, bytes, sizeof(bytes));
  return 25.0f + Le16(bytes) / 256.0f;
}

uint8_t Lsm6dsv16x::ReadRegister(uint8_t reg) {
  uint8_t value = 0;
  ReadRegisters(reg, &value, 1);
  return value;
}

void Lsm6dsv16x::ReadRegisters(uint8_t reg, uint8_t* out, uint8_t count) {
  SPI.beginTransaction(SPISettings(spi_hz_, MSBFIRST, SPI_MODE3));
  digitalWrite(cs_pin_, LOW);
  SPI.transfer(reg | kSpiRead);
  for (uint8_t i = 0; i < count; ++i) out[i] = SPI.transfer(0x00);
  digitalWrite(cs_pin_, HIGH);
  SPI.endTransaction();
}

void Lsm6dsv16x::WriteRegister(uint8_t reg, uint8_t value) {
  SPI.beginTransaction(SPISettings(spi_hz_, MSBFIRST, SPI_MODE3));
  digitalWrite(cs_pin_, LOW);
  SPI.transfer(reg & ~kSpiRead);
  SPI.transfer(value);
  digitalWrite(cs_pin_, HIGH);
  SPI.endTransaction();
}

}  // namespace ostr
