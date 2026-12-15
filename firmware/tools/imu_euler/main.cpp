// Bench tool: LSM6DSV16X -> Mahony -> Euler angles as plain text on USB serial.
//
// Not the robot firmware: it speaks text, not the binary protocol, and never
// touches the servo bus. Build and flash with
//
//   pio run -d firmware -e imu_euler -t upload
//   pio device monitor -d firmware -e imu_euler
//
// Keep the IMU still for the first second (gyro bias). Keys on the monitor:
//   c  re-measure gyro bias (keep still)
//   z  zero yaw (roll/pitch re-taken from gravity)
//   i  print the header, WHO_AM_I and die temperature again

#include <Arduino.h>
#include <math.h>
#include <stdio.h>

#include "board_config.h"
#include "lsm6dsv16x.h"
#include "mahony.h"

namespace {

using namespace ostr;

constexpr float kRadToDeg = 180.0f / static_cast<float>(M_PI);
constexpr uint32_t kPrintPeriodUs = 20000;  // 50 lines/s
constexpr int kBiasSamples = 240;           // 1 s at 240 Hz
// Peak-to-peak gyro spread that still counts as "held still" during the bias
// measurement. Noise at +-2000 dps is well under 1 dps; a hand on the board is
// several.
constexpr float kStillSpreadRadS = 2.0f / kRadToDeg;

Lsm6dsv16x g_imu;
Mahony g_filter;
float g_gyro_bias[3] = {0, 0, 0};
Lsm6dsv16x::Sample g_last{};
uint32_t g_last_sample_us = 0;
uint32_t g_next_print_us = 0;
uint32_t g_rate_window_start_us = 0;
uint32_t g_rate_count = 0;
uint32_t g_rate_hz = 0;

void ReadBlocking(Lsm6dsv16x::Sample* s) {
  const uint32_t start = millis();
  while (!g_imu.DataReady()) {
    if (millis() - start > 100) {
      Serial.println("! no new sample for 100 ms (STATUS_REG.GDA never set)");
      return;
    }
  }
  g_imu.Read(s);
}

void PrintWiringHint(uint8_t who) {
  Serial.printf("! WHO_AM_I = 0x%02X, expected 0x%02X. ", who, Lsm6dsv16x::kWhoAmI);
  if (who == 0x00) {
    Serial.println("MISO stuck low: check 3.3V/GND to the module, MISO->SDO, CS.");
  } else if (who == 0xFF) {
    Serial.println("MISO floating high: chip not selected or not powered, check CS and SDO.");
  } else {
    Serial.println("Something answers but not as LSM6DSV16X: swapped MOSI/MISO, SCK, or another chip.");
  }
}

// The gyro's first samples after power-up are a settling transient, not
// motion: on the bench they spread 14.7 dps on a board lying still.
void DiscardSettling() {
  Lsm6dsv16x::Sample s{};
  const uint32_t start = millis();
  while (millis() - start < 200) ReadBlocking(&s);
}

// Averages the gyro over one still second. Returns false if the board moved.
bool CalibrateBias() {
  Serial.println("# gyro bias: keep the IMU still for 1 s ...");
  float sum[3] = {0, 0, 0}, lo[3], hi[3], acc[3] = {0, 0, 0};
  for (int k = 0; k < 3; ++k) {
    lo[k] = INFINITY;
    hi[k] = -INFINITY;
  }
  Lsm6dsv16x::Sample s{};
  for (int i = 0; i < kBiasSamples; ++i) {
    ReadBlocking(&s);
    for (int k = 0; k < 3; ++k) {
      sum[k] += s.gyro_rad_s[k];
      acc[k] += s.accel_g[k];
      lo[k] = fminf(lo[k], s.gyro_rad_s[k]);
      hi[k] = fmaxf(hi[k], s.gyro_rad_s[k]);
    }
  }
  float spread = 0;
  for (int k = 0; k < 3; ++k) spread = fmaxf(spread, hi[k] - lo[k]);
  if (spread > kStillSpreadRadS) {
    Serial.printf("! moved during bias (spread %.2f dps), retrying\n", spread * kRadToDeg);
    return false;
  }
  for (int k = 0; k < 3; ++k) {
    g_gyro_bias[k] = sum[k] / kBiasSamples;
    acc[k] /= kBiasSamples;
  }
  Serial.printf("# gyro bias [dps] %.3f %.3f %.3f  (spread %.2f dps)\n",
                g_gyro_bias[0] * kRadToDeg, g_gyro_bias[1] * kRadToDeg,
                g_gyro_bias[2] * kRadToDeg, spread * kRadToDeg);
  Serial.printf("# accel [g] %.3f %.3f %.3f  |a| = %.3f g\n", acc[0], acc[1], acc[2],
                sqrtf(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]));
  g_filter.InitFromAccel(acc);
  g_last = s;
  g_last_sample_us = micros();
  return true;
}

void PrintHeader() {
  Serial.printf("# imu_euler: LSM6DSV16X on SPI  SCK=%d MOSI=%d MISO=%d CS=%d  %lu Hz\n",
                kImuSckPin, kImuMosiPin, kImuMisoPin, kImuCsPin,
                static_cast<unsigned long>(kImuSpiHz));
#ifdef BOARD_HAS_PSRAM
  Serial.printf("# PSRAM %lu bytes (%s)\n", static_cast<unsigned long>(ESP.getPsramSize()),
                psramFound() ? "found" : "NOT found");
#endif
}

void PrintImuInfo() {
  const uint8_t who = g_imu.ReadWhoAmI();
  Serial.printf("# WHO_AM_I 0x%02X %s, 240 Hz, +-4 g, +-2000 dps, die %.1f C\n", who,
                who == Lsm6dsv16x::kWhoAmI ? "ok" : "MISMATCH", g_imu.ReadTemperatureC());
}

void HandleKeys() {
  while (Serial.available() > 0) {
    const int c = Serial.read();
    if (c == 'c') {
      while (!CalibrateBias()) {
      }
    } else if (c == 'i') {  // header again: on native USB the boot lines are lost while the port re-enumerates
      PrintHeader();
      PrintImuInfo();
    } else if (c == 'z') {
      g_filter.InitFromAccel(g_last.accel_g);
      Serial.println("# yaw zeroed");
    }
  }
}

}  // namespace

void setup() {
  Serial.begin(kUsbBaud);
  delay(200);
  Serial.println();
  PrintHeader();

  // Keep retrying, so a wire can be fixed without re-flashing.
  while (!g_imu.Begin(kImuSckPin, kImuMisoPin, kImuMosiPin, kImuCsPin, kImuSpiHz)) {
    if (g_imu.who_am_i() != Lsm6dsv16x::kWhoAmI) {
      PrintWiringHint(g_imu.who_am_i());
    } else {
      Serial.println("! WHO_AM_I ok but config read-back differs: check MOSI->SDA/SDI.");
    }
    delay(1000);
  }
  PrintImuInfo();

  DiscardSettling();
  while (!CalibrateBias()) {
  }
  Serial.println("# roll pitch yaw [deg] (Z-Y-X, chip axes) | |a| [g] | sample rate");
  g_next_print_us = micros();
  g_rate_window_start_us = micros();
}

void loop() {
  HandleKeys();

  if (g_imu.DataReady()) {
    g_imu.Read(&g_last);
    const uint32_t now = micros();
    float dt = (now - g_last_sample_us) * 1e-6f;
    g_last_sample_us = now;
    if (dt > 0.02f) dt = 0.02f;  // after a pause (printing, key handling)

    float gyro[3];
    for (int k = 0; k < 3; ++k) gyro[k] = g_last.gyro_rad_s[k] - g_gyro_bias[k];
    g_filter.Update(gyro, g_last.accel_g, dt);
    ++g_rate_count;
  }

  const uint32_t now = micros();
  if (now - g_rate_window_start_us >= 1000000) {
    g_rate_hz = g_rate_count;
    g_rate_count = 0;
    g_rate_window_start_us = now;
  }
  if (static_cast<int32_t>(now - g_next_print_us) >= 0) {
    g_next_print_us += kPrintPeriodUs;
    float roll, pitch, yaw;
    g_filter.Euler(&roll, &pitch, &yaw);
    const float* a = g_last.accel_g;
    Serial.printf("roll %8.2f  pitch %8.2f  yaw %8.2f  | |a| %.3f%s | %lu Hz\n",
                  roll * kRadToDeg, pitch * kRadToDeg, yaw * kRadToDeg,
                  sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]),
                  g_filter.last_accel_used() ? " " : "*",
                  static_cast<unsigned long>(g_rate_hz));
  }
}
