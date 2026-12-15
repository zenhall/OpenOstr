#include "biped_safety.h"

#include <math.h>

namespace ostr {
namespace {

// Unsigned subtraction: correct across the ~71.6 min wrap of micros().
inline uint32_t Elapsed(uint32_t now_us, uint32_t then_us) { return now_us - then_us; }

inline float Dot3(const float* a, const float* b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline bool Has(uint16_t mask, size_t j) { return (mask >> j) & 1u; }

// Largest step a target may take in dt_us at `rate` counts/s, at least one count.
inline int MaxStep(float rate, uint32_t dt_us) {
  const float step = rate * (static_cast<float>(dt_us) * 1e-6f);
  return step < 1.0f ? 1 : static_cast<int>(step);
}

constexpr uint16_t kAllSlots = (1u << kBipedSlots) - 1;

}  // namespace

void BipedSafety::Begin(uint32_t now_us, uint16_t session_id) {
  *this = BipedSafety(cfg_);
  session_id_ = session_id;
  for (size_t j = 0; j < kBipedSlots; ++j) pos_t_us_[j] = now_us;
  imu_t_us_ = now_us;
  target_t_us_ = now_us;
  last_action_us_ = now_us;
}

uint16_t BipedSafety::OnHello(uint32_t now_us) {
  ++session_id_;
  if (session_id_ == 0) session_id_ = 1;
  // A new session never drives and never inherits the old one's limits: the
  // host that connects now may carry a different calibration. A latched fault
  // stays latched (safety.cpp, TestHelloKeepsLatchedFault).
  if (mode_ != Mode::kFault) mode_ = Mode::kDisarmed;
  limits_set_ = false;
  startup_ramp_ = false;
  run_ = BipedRunLimits();
  drive_mask_ = hold_mask_ = 0;
  last_action_seq_ = 0;
  have_action_ = false;
  last_action_us_ = now_us;
  action_rejected_ = false;
  return session_id_;
}

void BipedSafety::Fail(Fault fault, uint8_t joint) {
  if (mode_ != Mode::kFault) {
    mode_ = Mode::kFault;
    fault_ = fault;
    fault_joint_ = joint;
  }
}

void BipedSafety::ServosArmed(uint32_t now_us) {
  if (mode_ != Mode::kArmed) return;
  target_t_us_ = now_us;
  last_action_us_ = now_us;
}

uint16_t BipedSafety::active_mask() const {
  return limits_set_ ? static_cast<uint16_t>(drive_mask_ | hold_mask_) : cfg_.slot_mask;
}

bool BipedSafety::all_pos_valid() const {
  const uint16_t active = active_mask();
  for (size_t j = 0; j < kBipedSlots; ++j) {
    if (Has(active, j) && !pos_valid_[j]) return false;
  }
  return true;
}

uint16_t BipedSafety::pos_valid_mask() const {
  uint16_t mask = 0;
  for (size_t j = 0; j < kBipedSlots; ++j) {
    if (pos_valid_[j]) mask |= static_cast<uint16_t>(1u << j);
  }
  return mask;
}

int BipedSafety::DriveLo(size_t j, bool startup_ramp) const {
  if (!startup_ramp) return lo_[j];
  const int expanded = lo_[j] - (hi_[j] - lo_[j] + 1) / 2;
  return expanded > 0 ? expanded : 0;
}

int BipedSafety::DriveHi(size_t j, bool startup_ramp) const {
  if (!startup_ramp) return hi_[j];
  const int expanded = hi_[j] + (hi_[j] - lo_[j] + 1) / 2;
  return expanded < cfg_.count_max ? expanded : cfg_.count_max;
}

uint16_t BipedSafety::drive_out_of_range_mask(bool startup_ramp) const {
  uint16_t mask = 0;
  for (size_t j = 0; j < kBipedSlots; ++j) {
    if (Has(drive_mask_, j) && (pos_[j] < DriveLo(j, startup_ramp) || pos_[j] > DriveHi(j, startup_ramp))) {
      mask |= static_cast<uint16_t>(1u << j);
    }
  }
  return mask;
}

AckCode BipedSafety::OnLimits(const BipedLimitsFrame& limits) {
  if (mode_ == Mode::kArmed) return AckCode::kRejectedArmed;
  const uint16_t drive = limits.drive_mask, hold = limits.hold_mask;
  const uint16_t roles = static_cast<uint16_t>(drive | hold);
  if ((drive & hold) != 0 || roles == 0 || (roles & ~cfg_.slot_mask & kAllSlots) != 0 ||
      (roles & ~kAllSlots) != 0) {
    return AckCode::kBadLimits;
  }
  for (size_t j = 0; j < kBipedSlots; ++j) {
    if (Has(drive, j) && (limits.lo[j] >= limits.hi[j] || limits.hi[j] > cfg_.count_max)) {
      return AckCode::kBadLimits;
    }
    if (Has(hold, j) && (limits.lo[j] != limits.hi[j] || limits.hi[j] > cfg_.count_max)) {
      return AckCode::kBadLimits;
    }
  }
  if (limits.rate_counts_s == 0 || limits.tilt_limit_cdeg == 0 ||
      limits.tilt_limit_cdeg > 9000 || (hold != 0 && limits.hold_rate_counts_s == 0)) {
    return AckCode::kBadLimits;
  }
  for (size_t j = 0; j < kBipedSlots; ++j) {
    lo_[j] = Has(roles, j) ? limits.lo[j] : 0;
    hi_[j] = Has(roles, j) ? limits.hi[j] : 0;
  }
  drive_mask_ = drive;
  hold_mask_ = hold;
  rate_counts_s_ = static_cast<float>(limits.rate_counts_s);
  hold_rate_counts_s_ = static_cast<float>(limits.hold_rate_counts_s);
  tilt_cos_ = cosf(static_cast<float>(limits.tilt_limit_cdeg) * 0.01f * 0.017453292f);
  limits_set_ = true;
  run_ = BipedRunLimits();
  return AckCode::kOk;
}

AckCode BipedSafety::SetRunLimits(const BipedRunLimits& run) {
  if (mode_ == Mode::kArmed) return AckCode::kRejectedArmed;
  run_ = run;
  return AckCode::kOk;
}

float BipedSafety::tilt_cos_from_arm() const { return Dot3(gravity_, gravity_at_arm_); }

AckCode BipedSafety::OnCommand(const CommandFrame& cmd, uint32_t now_us, bool startup_ramp) {
  switch (static_cast<Command>(cmd.command)) {
    case Command::kHello:
      OnHello(now_us);
      return AckCode::kOk;
    case Command::kPing:
      return AckCode::kOk;
    case Command::kDisarm:
      if (mode_ == Mode::kArmed) mode_ = Mode::kDisarmed;
      return AckCode::kOk;
    case Command::kClearFault:
      if (mode_ != Mode::kFault) return AckCode::kOk;
      mode_ = Mode::kDisarmed;
      fault_ = Fault::kNone;
      fault_joint_ = kNoJoint;
      for (size_t j = 0; j < kBipedSlots; ++j) pos_fail_[j] = 0;
      imu_fail_ = 0;
      return AckCode::kOk;
    case Command::kArm: {
      if (mode_ == Mode::kFault || fault_ != Fault::kNone) return AckCode::kFaultLatched;
      if (!limits_set_ || !all_pos_valid() || !imu_valid_) return AckCode::kRejectedNotArmed;
      // Every driven joint inside its limits: holding a joint that is outside would
      // mean commanding it to the limit, a jump nobody asked for. A held slot may be
      // anywhere: it is walked to its hold count at hold_rate.
      if (drive_out_of_range_mask(startup_ramp) != 0) return AckCode::kRejectedNotArmed;
      startup_ramp_ = startup_ramp;
      const uint16_t active = active_mask();
      for (size_t j = 0; j < kBipedSlots; ++j) {
        target_[j] = Has(active, j) ? pos_[j] : 0;
        stalling_[j] = false;
        stall_last_pos_[j] = pos_[j];
      }
      for (int i = 0; i < 3; ++i) gravity_at_arm_[i] = gravity_[i];
      ++target_version_;
      target_t_us_ = now_us;
      last_action_us_ = now_us;
      slew_saturated_ = target_clamped_ = false;
      mode_ = Mode::kArmed;
      return AckCode::kOk;
    }
    default:
      return AckCode::kUnknownType;
  }
}

void BipedSafety::RecordStateFrame(uint32_t seq, uint32_t t_us) {
  hist_seq_[hist_next_] = seq;
  hist_t_us_[hist_next_] = t_us;
  hist_next_ = (hist_next_ + 1) % kHistory;
}

bool BipedSafety::LookupStateTime(uint32_t seq, uint32_t* t_us) const {
  if (seq == 0) return false;
  for (size_t i = 0; i < kHistory; ++i) {
    if (hist_seq_[i] == seq) {
      *t_us = hist_t_us_[i];
      return true;
    }
  }
  return false;
}

AckCode BipedSafety::OnAction(const BipedActionFrame& action, uint32_t now_us) {
  if (have_action_ && action.seq <= last_action_seq_) {
    action_rejected_ = true;
    return AckCode::kRejectedOrder;
  }
  uint32_t ref_t_us = 0;
  if (!LookupStateTime(action.ref_state_seq, &ref_t_us)) {
    action_rejected_ = true;
    return AckCode::kRejectedUnknownRef;
  }
  if (Elapsed(now_us, ref_t_us) > cfg_.max_action_age_us) {
    action_rejected_ = true;
    return AckCode::kRejectedStale;
  }
  if (mode_ != Mode::kArmed) {
    action_rejected_ = true;
    return AckCode::kRejectedNotArmed;
  }

  uint32_t dt_us = Elapsed(now_us, target_t_us_);
  if (dt_us > cfg_.slew_dt_cap_us) dt_us = cfg_.slew_dt_cap_us;
  const int max_step = MaxStep(rate_counts_s_, dt_us);
  const int hold_step = MaxStep(hold_rate_counts_s_, dt_us);
  target_clamped_ = slew_saturated_ = false;
  for (size_t j = 0; j < kBipedSlots; ++j) {
    const int prev = target_[j];
    int want = prev;
    if (Has(drive_mask_, j)) {
      want = action.target[j];
      const int lo = DriveLo(j, startup_ramp_);
      const int hi = DriveHi(j, startup_ramp_);
      if (want < lo) {
        want = lo;
        target_clamped_ = true;
      } else if (want > hi) {
        want = hi;
        target_clamped_ = true;
      }
      if (want > prev + max_step) {
        want = prev + max_step;
        slew_saturated_ = true;
      } else if (want < prev - max_step) {
        want = prev - max_step;
        slew_saturated_ = true;
      }
    } else if (Has(hold_mask_, j)) {
      // Towards the hold count, whatever the action says for this slot.
      want = lo_[j];
      if (want > prev + hold_step) want = prev + hold_step;
      if (want < prev - hold_step) want = prev - hold_step;
    }
    target_[j] = static_cast<uint16_t>(want);
  }
  ++target_version_;
  target_t_us_ = now_us;
  last_action_seq_ = action.seq;
  have_action_ = true;
  last_action_us_ = now_us;
  action_rejected_ = false;
  return AckCode::kOk;
}

void BipedSafety::OnSample(const BipedSample& sample, uint32_t now_us) {
  for (size_t j = 0; j < kBipedSlots; ++j) {
    if (sample.pos_ok[j]) {
      pos_[j] = sample.pos[j];
      pos_t_us_[j] = sample.pos_t_us;
      pos_fail_[j] = 0;
    } else if (pos_fail_[j] < 255) {
      ++pos_fail_[j];
    }
    pos_valid_[j] =
        sample.pos_ok[j] || Elapsed(now_us, pos_t_us_[j]) <= cfg_.sample_timeout_us;
  }
  if (sample.imu_ok) {
    for (int i = 0; i < 3; ++i) gravity_[i] = sample.gravity[i];
    imu_t_us_ = sample.imu_t_us;
    imu_fail_ = 0;
  } else if (imu_fail_ < 255) {
    ++imu_fail_;
  }
  imu_valid_ = sample.imu_ok || Elapsed(now_us, imu_t_us_) <= cfg_.sample_timeout_us;

  if (mode_ != Mode::kArmed) return;

  const uint16_t active = active_mask();
  for (size_t j = 0; j < kBipedSlots; ++j) {
    if (Has(active, j) && pos_fail_[j] >= cfg_.pos_fail_limit) {
      Fail(Fault::kServoComm, static_cast<uint8_t>(j));
      return;
    }
  }
  if (imu_fail_ >= cfg_.imu_fail_limit) {
    Fail(Fault::kImu);
    return;
  }
  for (size_t j = 0; j < kBipedSlots; ++j) {
    if (!Has(active, j) || !pos_valid_[j]) continue;
    // A held slot counts once it has arrived: on its way it is wherever ARM found it.
    if (Has(hold_mask_, j) && target_[j] != lo_[j]) continue;
    const int p = pos_[j];
    const bool expanded = (startup_ramp_ || run_.expanded_margin) && Has(drive_mask_, j);
    if (p < DriveLo(j, expanded) - cfg_.limit_margin_counts ||
        p > DriveHi(j, expanded) + cfg_.limit_margin_counts) {
      Fail(Fault::kJointLimit, static_cast<uint8_t>(j));
      return;
    }
  }
  for (size_t j = 0; j < kBipedSlots && cfg_.stall_fault; ++j) {
    if (!Has(active, j) || !sample.pos_ok[j]) continue;  // a missed read says nothing about motion
    const int p = sample.pos[j];
    const int moved = p - static_cast<int>(stall_last_pos_[j]);
    const int err = static_cast<int>(target_[j]) - p;
    stall_last_pos_[j] = static_cast<uint16_t>(p);
    const bool stuck = (err > cfg_.stall_error_counts || err < -cfg_.stall_error_counts) &&
                       moved <= cfg_.stall_move_counts && moved >= -cfg_.stall_move_counts;
    if (!stuck) {
      stalling_[j] = false;
    } else if (!stalling_[j]) {
      stalling_[j] = true;
      stall_since_us_[j] = now_us;
    } else if (Elapsed(now_us, stall_since_us_[j]) > cfg_.stall_time_us) {
      Fail(Fault::kStall, static_cast<uint8_t>(j));
      return;
    }
  }
  if (run_.tilt_check && imu_valid_ && Dot3(gravity_, gravity_at_arm_) < tilt_cos_) {
    Fail(Fault::kTilt);
    return;
  }
  if (Elapsed(now_us, last_action_us_) > cfg_.action_timeout_us) {
    Fail(Fault::kActionTimeout);
  }
}

uint8_t BipedSafety::flags() const {
  uint8_t flags = 0;
  if (all_pos_valid()) flags |= kBipedFlagPosValid;
  if (imu_valid_) flags |= kBipedFlagImuValid;
  if (limits_set_) flags |= kBipedFlagLimitsSet;
  if (action_rejected_) flags |= kBipedFlagActionRejected;
  if (slew_saturated_) flags |= kBipedFlagSlewSaturated;
  if (target_clamped_) flags |= kBipedFlagTargetClamped;
  return flags;
}

}  // namespace ostr
