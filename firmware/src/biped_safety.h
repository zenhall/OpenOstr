// Protection state machine of the biped: DISARMED -> ARMED -> FAULT.
//
// The pendulum's SafetyController (safety.h) with one servo and one encoder,
// redone for up to 15 servo slots and an IMU. The rules it inherits unchanged:
//
// - it boots disarmed and only drives after an explicit ARM with healthy
//   sensors, starting from where every joint actually is;
// - a fault latches, is left only by CLEAR_FAULT, and survives HELLO;
// - stale, unknown-reference and out-of-order actions are dropped and do not
//   refresh the 100 ms action timeout;
// - sensor trouble faults only while armed.
//
// What is new: everything is in raw servo counts. The Mac owns the joint
// calibration and sends the count limits it trained against (BIPED_LIMITS) at
// the start of every session; ARM is refused until it has. On top of the
// limits: a per-joint rate limit, a measured-position margin, a tilt limit
// relative to the trunk's pose at ARM (the robot fell over: stop pushing), and
// IMU loss. The tilt check needs no IMU-to-trunk calibration, because it only
// compares the gravity direction with itself.
//
// The limits also give every slot its role for the session (protocol.h
// BipedLimitsFrame): driven slots follow the actions; held slots are walked from
// where they are at ARM to their hold count at hold_rate and kept there, whatever
// the actions say (robot v13's head while the policy drives the legs); off slots
// are never torqued, and nothing here looks at them.
//
// Pure logic with injected time, like safety.cpp: host-tested by
// scripts/test_firmware_native.sh.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "em3.h"
#include "protocol.h"

namespace ostr {

struct BipedSafetyConfig {
  // Slots that have a servo (kBipedServoIds[i] != 0); limits giving any other slot a
  // role are refused.
  uint16_t slot_mask = (1u << kBipedSlots) - 1;
  uint16_t count_max = em3::kCountMax;
  uint32_t action_timeout_us = 100000;   // 5 actions at 50 Hz
  // The state frame an action refers to may be this old when the action arrives.
  // At 50 Hz the newest frame is up to 20 ms old before the USB bridge adds its
  // own ~10 ms (docs/06 §2.5); the pendulum's 40 ms assumed 100 Hz frames.
  uint32_t max_action_age_us = 60000;
  uint32_t sample_timeout_us = 60000;    // a reading older than this is not valid
  uint32_t slew_dt_cap_us = 100000;
  uint8_t pos_fail_limit = 5;            // consecutive missed reads of one servo
  uint8_t imu_fail_limit = 25;           // cycles without a new IMU sample
  // A measured joint this far past its limit faults. The limits are the
  // policy's command range; the legs are pushed past them by the ground. A held
  // slot that has arrived at its hold count faults this far from it. 16 deg, as
  // biped10's 60 SC0043 counts were.
  uint16_t limit_margin_counts = 160;
  // Stall: a joint more than stall_error_counts off its target that moves at most
  // stall_move_counts per sample, for stall_time_us. The servo then pushes at full
  // torque against something -- a mechanical stop, a leg pinned under the robot --
  // which is how a gear was stripped on 2026-10-08 (docs/08).
  // OFF since 2026-10-19, the user's decision: the walk comes before protecting the
  // servos. At P = 15 the servo is a soft loop (~1 N*m/rad, full torque only ~12 deg
  // off; step tests, docs/results/2026-10-09-biped10-slow-walk.md section 11.5), so the
  // robot standing still already holds joints 3-5 deg off their targets, and a policy
  // that leads its targets by 25-45 deg (as microduck's does) trips the 4 deg rule.
  // EM-2030: 8 deg off, the setup tool's EM3 stall tolerance (its loop settles
  // looser than the SC0043's, whose rule was 4 deg).
  bool stall_fault = false;
  uint16_t stall_error_counts = 80;      // 8 deg
  uint16_t stall_move_counts = 5;        // per 20 ms sample, ~0.46 rad/s
  uint32_t stall_time_us = 500000;
};

// Per-run limits of the board's own runs (biped/main.cpp, md_modes.h; docs/results/2026-11-30-wifi-firmware.md §4).
// The default is what every host session and the WALK run get: unchanged. GETUP / TOPRONE / RECOVER start lying down
// and turn the trunk by more than 90 deg, so for them the tilt check is off (md_modes.h's phase time limits, fall
// count and servo guards stand in for it) and a measured joint is checked against the startup-ramp bounds (the limits
// widened by half their range each way) plus the margin for the whole run: a body lying on a leg pushes it there.
// The targets are still clamped to the normal limits once the startup ramp ends, as in training (--clamp-targets).
struct BipedRunLimits {
  bool tilt_check = true;
  bool expanded_margin = false;
};

struct BipedSample {
  bool pos_ok[kBipedSlots] = {};
  uint16_t pos[kBipedSlots] = {};
  uint32_t pos_t_us = 0;   // when the first slot of this cycle was read
  bool imu_ok = false;     // a fresh IMU estimate is available
  float gravity[3] = {0.0f, 0.0f, -1.0f};  // unit, chip axes
  uint32_t imu_t_us = 0;
};

class BipedSafety {
 public:
  explicit BipedSafety(const BipedSafetyConfig& config) : cfg_(config) {}

  void Begin(uint32_t now_us, uint16_t session_id);
  uint16_t OnHello(uint32_t now_us);
  // Only the onboard startup ramp uses the expanded drive bounds. Host ARM uses normal bounds.
  AckCode OnCommand(const CommandFrame& cmd, uint32_t now_us, bool startup_ramp = false);
  AckCode OnLimits(const BipedLimitsFrame& limits);
  AckCode OnAction(const BipedActionFrame& action, uint32_t now_us);
  void OnSample(const BipedSample& sample, uint32_t now_us);
  void RecordStateFrame(uint32_t seq, uint32_t t_us);
  void Fail(Fault fault, uint8_t joint = kNoJoint);
  // ARM's servo writes are done (biped/main.cpp ArmServos, an estimated 60-70 ms for 15): the
  // action timeout and the first slew step count from here, not from the ARM command.
  void ServosArmed(uint32_t now_us);

  Mode mode() const { return mode_; }
  Fault fault() const { return fault_; }
  uint8_t fault_joint() const { return fault_joint_; }
  uint16_t session_id() const { return session_id_; }
  uint32_t last_action_seq() const { return last_action_seq_; }
  bool torque_should_be_on() const { return mode_ == Mode::kArmed; }
  bool limits_set() const { return limits_set_; }
  uint16_t drive_mask() const { return drive_mask_; }
  uint16_t hold_mask() const { return hold_mask_; }
  // The slots that matter this session: driven and held once the limits are set,
  // every slot with a servo before that (monitoring).
  uint16_t active_mask() const;
  bool pos_valid(size_t j) const { return pos_valid_[j]; }
  bool all_pos_valid() const;  // every active slot
  bool imu_valid() const { return imu_valid_; }
  uint16_t pos(size_t j) const { return pos_[j]; }
  uint16_t pos_valid_mask() const;
  uint16_t drive_out_of_range_mask(bool startup_ramp = false) const;
  void FinishStartupRamp() { startup_ramp_ = false; }
  bool startup_ramp() const { return startup_ramp_; }
  // Not while armed (kRejectedArmed). HELLO and every BIPED_LIMITS put the default back.
  AckCode SetRunLimits(const BipedRunLimits& run);
  const BipedRunLimits& run_limits() const { return run_; }
  // Up from the trunk's pose at ARM, as the tilt check sees it: cos of the angle (1 = no tilt).
  float tilt_cos_from_arm() const;
  const uint16_t* targets() const { return target_; }
  // Bumped every time the targets change: the main loop writes the servos when
  // this moves, instead of comparing fifteen numbers.
  uint32_t target_version() const { return target_version_; }
  // Flag bits for the state frame. TORQUE_ON and IMU_CALIBRATED are added by
  // the caller, which knows whether the servos acknowledged and how the IMU is.
  uint8_t flags() const;

 private:
  static constexpr size_t kHistory = 16;  // 320 ms at 50 Hz

  bool LookupStateTime(uint32_t seq, uint32_t* t_us) const;
  int DriveLo(size_t slot, bool startup_ramp) const;
  int DriveHi(size_t slot, bool startup_ramp) const;

  BipedSafetyConfig cfg_;
  Mode mode_ = Mode::kDisarmed;
  Fault fault_ = Fault::kNone;
  uint8_t fault_joint_ = kNoJoint;
  uint16_t session_id_ = 0;

  bool limits_set_ = false;
  bool startup_ramp_ = false;
  uint16_t lo_[kBipedSlots] = {};
  uint16_t hi_[kBipedSlots] = {};
  uint16_t drive_mask_ = 0;
  uint16_t hold_mask_ = 0;
  float rate_counts_s_ = 0.0f;
  float hold_rate_counts_s_ = 0.0f;
  float tilt_cos_ = 0.5f;
  BipedRunLimits run_;

  bool pos_valid_[kBipedSlots] = {};
  uint16_t pos_[kBipedSlots] = {};
  uint32_t pos_t_us_[kBipedSlots] = {};
  uint8_t pos_fail_[kBipedSlots] = {};
  bool stalling_[kBipedSlots] = {};
  uint32_t stall_since_us_[kBipedSlots] = {};
  uint16_t stall_last_pos_[kBipedSlots] = {};
  bool imu_valid_ = false;
  uint32_t imu_t_us_ = 0;
  uint8_t imu_fail_ = 0;
  float gravity_[3] = {0.0f, 0.0f, -1.0f};
  float gravity_at_arm_[3] = {0.0f, 0.0f, -1.0f};

  uint16_t target_[kBipedSlots] = {};
  uint32_t target_version_ = 0;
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
