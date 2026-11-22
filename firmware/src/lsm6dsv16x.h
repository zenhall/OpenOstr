// LSM6DSV16X 6-axis IMU over 4-wire SPI: raw gyro + accel, nothing else.
//
// No FIFO, no interrupts, no on-chip fusion (SFLP): the caller polls
// DataReady() and integrates the samples itself (mahony.h). That keeps every
// register this driver touches visible in one file while the wiring and the
// axes are still being checked. docs/07-biped-10dof-bom.md §2.

#pragma once

#include <stdint.h>

namespace ostr {

class Lsm6dsv16x {
 public:
  static constexpr uint8_t kWhoAmI = 0x70;

  struct Sample {
    float gyro_rad_s[3];  // chip axes, right-handed
    float accel_g[3];     // includes gravity: +1 g on the axis pointing up
  };

  // Brings up the SPI bus, checks WHO_AM_I, resets the chip and configures
  // 240 Hz / +-4 g / +-2000 dps. Returns false if WHO_AM_I does not match; the
  // byte actually read is left in who_am_i() for the wiring diagnosis.
  bool Begin(int sck_pin, int miso_pin, int mosi_pin, int cs_pin, uint32_t spi_hz);

  // WHO_AM_I without touching the configuration. 0x00 or 0xFF usually means
  // the chip is not answering at all (MISO stuck low / floating high).
  uint8_t ReadWhoAmI();

  // True when a gyro sample newer than the last Read() is available.
  bool DataReady();

  // Gyro and accel in one burst. Block data update is on, so the two cannot
  // come from different output periods.
  void Read(Sample* out);

  // Die temperature in deg C (256 LSB/deg C around 25 deg C).
  float ReadTemperatureC();

  uint8_t who_am_i() const { return who_am_i_; }

 private:
  uint8_t ReadRegister(uint8_t reg);
  void ReadRegisters(uint8_t reg, uint8_t* out, uint8_t count);
  void WriteRegister(uint8_t reg, uint8_t value);

  int cs_pin_ = -1;
  uint32_t spi_hz_ = 1000000;
  uint8_t who_am_i_ = 0;
};

}  // namespace ostr
