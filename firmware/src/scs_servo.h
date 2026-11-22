// Minimal Feetech SCS-series bus driver for one SC0043, via URT2 on UART2.
//
// Only the five transactions stage 1 needs: ping, read present position, read
// voltage/temperature, write goal position, torque enable/disable. No library
// dependency, so the register table and byte order stay visible in one place.
//
// VERIFIED on the bench 2026-09-19 against this actual servo, over the URT2's
// own USB port (scripts/probe_servo.py, docs/results/2026-09-19-sc0043-identification.md):
// it answers at 500000 baud as ID 1, the register addresses below all read back
// coherent values, and kBigEndian16 = true is correct. The byte order was not
// taken on faith: under big-endian the angle limits read 20/1003 and the torque
// cap 1000, and PRESENT_POSITION tracks a hand-turned horn smoothly, while the
// little-endian reading of the same bytes is noise (63744, 3584, 65027, ...).
//
// Still unverified: PRESENT_VOLTAGE reads 0 while every other register is sane
// (see ReadHealth below).
//
// The pendulum's driver only. The biped (robot v13) runs EM-2030s, which speak the
// same packets with their own table: em3_bus.h.

#pragma once

#include <stdint.h>

class HardwareSerial;

namespace ostr {

namespace scs {
constexpr uint8_t kInstPing = 0x01;
constexpr uint8_t kInstRead = 0x02;
constexpr uint8_t kInstWrite = 0x03;

constexpr uint8_t kRegMinAngleLimit = 9;
constexpr uint8_t kRegMaxAngleLimit = 11;
constexpr uint8_t kRegMaxTorque = 16;

constexpr uint8_t kRegTorqueEnable = 40;
constexpr uint8_t kRegGoalPosition = 42;  // pos(2), time(2), speed(2)
constexpr uint8_t kRegPresentPosition = 56;
constexpr uint8_t kRegPresentLoad = 60;   // load(2), voltage(1), temperature(1)

constexpr bool kBigEndian16 = true;  // SCS series puts the high byte first
}  // namespace scs

struct ServoStatus {
  uint16_t position_counts = 0;
  uint8_t voltage_dv = 0;  // 0.1 V units
  uint8_t temperature_c = 0;
};

class ScsServo {
 public:
  void Begin(HardwareSerial* port, uint8_t id, uint32_t reply_timeout_us);

  bool Ping();
  bool ReadPosition(uint16_t* counts);
  // Temperature is verified good; voltage read back 0 on the bench with the
  // servo running off the URT2's USB alone, so treat servo_volt_dv as
  // unconfirmed until it has been re-read with the separate 5V supply wired.
  bool ReadHealth(uint8_t* voltage_dv, uint8_t* temperature_c);
  bool WriteGoalPosition(uint16_t counts, uint16_t goal_time, uint16_t goal_speed);
  bool SetTorqueEnable(bool enable);

  uint32_t error_count() const { return error_count_; }
  uint8_t last_error_byte() const { return last_error_byte_; }

 private:
  bool Transact(uint8_t id, uint8_t instruction, const uint8_t* params, uint8_t param_count,
                uint8_t* reply, uint8_t reply_params);
  void Send(uint8_t id, uint8_t instruction, const uint8_t* params, uint8_t param_count);
  bool ReadByteWithTimeout(uint8_t* out);

  HardwareSerial* port_ = nullptr;
  uint8_t id_ = 1;
  uint32_t reply_timeout_us_ = 3000;
  uint32_t error_count_ = 0;
  uint8_t last_error_byte_ = 0;
};

}  // namespace ostr
