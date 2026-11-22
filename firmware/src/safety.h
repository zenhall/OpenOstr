// Local protection state machine: DISARMED -> ARMED -> FAULT.
//
// docs/04-mac-rl-training-plan.md §5.2: the ESP32 refuses to drive unless it
// was explicitly armed with healthy sensors, latches a fault on a sensor
// failure / out-of-limit angle / action timeout, and never re-arms itself
// after a reconnect. Stale and out-of-order actions are dropped and do *not*
// refresh the timeout.
//
// Pure logic with injected time: no Arduino headers, so the host test
// (scripts/test_firmware_native.sh) drives it directly.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "protocol.h"

namespace ostr {

struct SafetyConfig {
  // Radians; defaults mirror configs/pendulum.yaml limits.
  float theta_travel_rad = 0.7853982f;  // 45 deg, action clamp
  float theta_limit_rad = 0.8726646f;   // 50 deg, fault threshold
  float rate_limit_rad_s = 3.1415927f;  // 180 deg/s slew backstop
  // Microseconds.
  uint32_t action_timeout_us = 100000;   // §5.2: 100 ms without an accepted action
  uint32_t max_action_age_us = 40000;    // §5.1: referenced sample age budget
  uint32_t sample_timeout_us = 30000;    // a sample older than this is not valid
  uint32_t slew_dt_cap_us = 100000;      // cap on the dt used by the rate limiter
  uint8_t sensor_fail_limit = 5;         // consecutive failures before a fault
};

struct SensorSample {
  bool theta_ok = false;      // servo feedback read succeeded
  float theta_rad = 0.0f;     // arm angle from servo feedback, not the target
  uint32_t theta_t_us = 0;    // when that sample was taken
  bool alpha_ok = false;      // AS5600 read succeeded
  float alpha_rad = 0.0f;     // pendulum angle, 0 = upright
  uint32_t alpha_t_us = 0;
  bool magnet_ok = false;     // AS5600 STATUS reports a usable magnet
};

class SafetyController {
 public:
  explicit SafetyController(const SafetyConfig& config) : cfg_(config) {}

  void Begin(uint32_t now_us, uint16_t session_id);

  // Session handshake: new session id, disarmed, action history cleared.
  // A latched fault survives on purpose - reconnecting must not clear it.
  uint16_t OnHello(uint32_t now_us);

  AckCode OnCommand(const CommandFrame& cmd, uint32_t now_us);

  // Validates order, freshness and mode, then applies clamping + slew limiting.
  AckCode OnAction(const ActionFrame& action, uint32_t now_us);

  // Feed every sampling cycle, before building the state frame.
  void OnSample(const SensorSample& sample, uint32_t now_us);

  // Remember a state frame so a later action can reference its sequence.
  void RecordStateFrame(uint32_t seq, uint32_t t_us);

  void Fail(Fault fault);

  Mode mode() const { return mode_; }
  Fault fault() const { return fault_; }
  uint16_t session_id() const { return session_id_; }
  uint32_t last_action_seq() const { return last_action_seq_; }
  float target_rad() const { return target_rad_; }
  bool torque_should_be_on() const { return mode_ == Mode::kArmed; }
  bool theta_valid() const { return theta_valid_; }
  bool alpha_valid() const { return alpha_valid_; }
  float theta_rad() const { return theta_rad_; }
  float alpha_rad() const { return alpha_rad_; }
  uint32_t theta_age_us(uint32_t now_us) const { return now_us - theta_t_us_; }
  uint32_t alpha_age_us(uint32_t now_us) const { return now_us - alpha_t_us_; }

  // Flag bits for the outgoing state frame (torque bit is added by the caller,
  // which knows whether the servo actually acknowledged the torque write).
  uint8_t flags() const;

 private:
  static constexpr size_t kHistory = 16;  // 160 ms at 100 Hz

  bool LookupStateTime(uint32_t seq, uint32_t* t_us) const;

  SafetyConfig cfg_;
  Mode mode_ = Mode::kDisarmed;
  Fault fault_ = Fault::kNone;
  uint16_t session_id_ = 0;

  bool theta_valid_ = false;
  bool alpha_valid_ = false;
  bool magnet_ok_ = false;
  float theta_rad_ = 0.0f;
  float alpha_rad_ = 0.0f;
  uint32_t theta_t_us_ = 0;
  uint32_t alpha_t_us_ = 0;
  uint8_t theta_fail_count_ = 0;
  uint8_t alpha_fail_count_ = 0;
  uint8_t magnet_fail_count_ = 0;

  float target_rad_ = 0.0f;
  uint32_t target_t_us_ = 0;
  uint32_t last_action_seq_ = 0;
  bool have_action_ = false;
  uint32_t last_action_us_ = 0;
  bool action_rejected_ = false;
  bool slew_saturated_ = false;
  bool target_clamped_ = false;

  uint32_t hist_seq_[kHistory] = {};
  uint32_t hist_t_us_[kHistory] = {};
  size_t hist_next_ = 0;
};

}  // namespace ostr
