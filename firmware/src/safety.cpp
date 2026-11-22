#include "safety.h"

namespace ostr {
namespace {

inline float Clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

// All time comparisons go through unsigned subtraction so they stay correct
// across the ~71.6 minute wrap of the ESP32's 32-bit micros().
inline uint32_t Elapsed(uint32_t now_us, uint32_t then_us) { return now_us - then_us; }

}  // namespace

void SafetyController::Begin(uint32_t now_us, uint16_t session_id) {
  mode_ = Mode::kDisarmed;
  fault_ = Fault::kNone;
  session_id_ = session_id;
  theta_valid_ = alpha_valid_ = magnet_ok_ = false;
  theta_t_us_ = alpha_t_us_ = now_us;
  theta_fail_count_ = alpha_fail_count_ = magnet_fail_count_ = 0;
  target_rad_ = 0.0f;
  target_t_us_ = now_us;
  last_action_seq_ = 0;
  have_action_ = false;
  last_action_us_ = now_us;
  action_rejected_ = slew_saturated_ = target_clamped_ = false;
  for (size_t i = 0; i < kHistory; ++i) {
    hist_seq_[i] = 0;
    hist_t_us_[i] = 0;
  }
  hist_next_ = 0;
}

uint16_t SafetyController::OnHello(uint32_t now_us) {
  ++session_id_;
  if (session_id_ == 0) session_id_ = 1;  // 0 means "no session yet" on the host
  // A new session never drives: it disarms, but it must not lift a latched
  // fault -- FAULT is left only by an explicit CLEAR_FAULT, so reconnecting
  // cannot become a way to skip looking at the rig.
  if (mode_ != Mode::kFault) mode_ = Mode::kDisarmed;
  last_action_seq_ = 0;
  have_action_ = false;
  last_action_us_ = now_us;
  action_rejected_ = false;
  return session_id_;
}

void SafetyController::Fail(Fault fault) {
  if (mode_ != Mode::kFault) {
    mode_ = Mode::kFault;
    fault_ = fault;
  }
}

AckCode SafetyController::OnCommand(const CommandFrame& cmd, uint32_t now_us) {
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
      // Only from a standstill: the operator has to look at the rig first.
      if (mode_ != Mode::kFault) return AckCode::kOk;
      mode_ = Mode::kDisarmed;
      fault_ = Fault::kNone;
      theta_fail_count_ = alpha_fail_count_ = magnet_fail_count_ = 0;
      return AckCode::kOk;
    case Command::kArm:
      if (mode_ == Mode::kFault || fault_ != Fault::kNone) return AckCode::kFaultLatched;
      if (!theta_valid_ || !alpha_valid_) return AckCode::kRejectedNotArmed;
      if (theta_rad_ > cfg_.theta_limit_rad || theta_rad_ < -cfg_.theta_limit_rad) {
        return AckCode::kRejectedNotArmed;
      }
      // Start from where the arm actually is, so arming never commands a jump.
      target_rad_ = Clampf(theta_rad_, -cfg_.theta_travel_rad, cfg_.theta_travel_rad);
      target_t_us_ = now_us;
      last_action_us_ = now_us;
      mode_ = Mode::kArmed;
      return AckCode::kOk;
    default:
      return AckCode::kUnknownType;
  }
}

void SafetyController::RecordStateFrame(uint32_t seq, uint32_t t_us) {
  hist_seq_[hist_next_] = seq;
  hist_t_us_[hist_next_] = t_us;
  hist_next_ = (hist_next_ + 1) % kHistory;
}

bool SafetyController::LookupStateTime(uint32_t seq, uint32_t* t_us) const {
  if (seq == 0) return false;
  for (size_t i = 0; i < kHistory; ++i) {
    if (hist_seq_[i] == seq) {
      *t_us = hist_t_us_[i];
      return true;
    }
  }
  return false;
}

AckCode SafetyController::OnAction(const ActionFrame& action, uint32_t now_us) {
  // Order first: a replayed or reordered frame must not refresh the timeout,
  // and must not be judged on its (possibly fine) age.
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

  float requested = static_cast<float>(action.target_cdeg) * 0.01f * 0.017453292f;
  const float clamped =
      Clampf(requested, -cfg_.theta_travel_rad, cfg_.theta_travel_rad);
  target_clamped_ = (clamped != requested);

  // Rate limiting uses the real elapsed time, so this backstop does not fight
  // the Mac-side limiter when a frame is skipped.
  uint32_t dt_us = Elapsed(now_us, target_t_us_);
  if (dt_us > cfg_.slew_dt_cap_us) dt_us = cfg_.slew_dt_cap_us;
  const float max_step = cfg_.rate_limit_rad_s * (static_cast<float>(dt_us) * 1e-6f);
  const float lo = target_rad_ - max_step;
  const float hi = target_rad_ + max_step;
  const float limited = Clampf(clamped, lo, hi);
  slew_saturated_ = (limited != clamped);

  target_rad_ = limited;
  target_t_us_ = now_us;
  last_action_seq_ = action.seq;
  have_action_ = true;
  last_action_us_ = now_us;
  action_rejected_ = false;
  return AckCode::kOk;
}

void SafetyController::OnSample(const SensorSample& sample, uint32_t now_us) {
  if (sample.theta_ok) {
    theta_rad_ = sample.theta_rad;
    theta_t_us_ = sample.theta_t_us;
    theta_fail_count_ = 0;
  } else if (theta_fail_count_ < 255) {
    ++theta_fail_count_;
  }
  if (sample.alpha_ok) {
    alpha_rad_ = sample.alpha_rad;
    alpha_t_us_ = sample.alpha_t_us;
    alpha_fail_count_ = 0;
  } else if (alpha_fail_count_ < 255) {
    ++alpha_fail_count_;
  }
  magnet_ok_ = sample.magnet_ok;
  if (sample.magnet_ok) {
    magnet_fail_count_ = 0;
  } else if (magnet_fail_count_ < 255) {
    ++magnet_fail_count_;
  }

  theta_valid_ = sample.theta_ok || Elapsed(now_us, theta_t_us_) <= cfg_.sample_timeout_us;
  alpha_valid_ = (sample.alpha_ok || Elapsed(now_us, alpha_t_us_) <= cfg_.sample_timeout_us) &&
                 magnet_ok_;

  // Sensor trouble only *latches* a fault while armed. While disarmed the
  // torque is off and a missing magnet or a hand-moved arm is not a failure to
  // recover from -- it just keeps the rig invalid, and ARM refuses it. Without
  // this, a board powered up before the magnet is mounted would latch a fault
  // every boot and need a CLEAR_FAULT before anything could run.
  if (mode_ != Mode::kArmed) return;

  if (theta_fail_count_ >= cfg_.sensor_fail_limit) Fail(Fault::kServoComm);
  if (alpha_fail_count_ >= cfg_.sensor_fail_limit) Fail(Fault::kEncoder);
  if (magnet_fail_count_ >= cfg_.sensor_fail_limit) Fail(Fault::kEncoder);
  if (theta_valid_ &&
      (theta_rad_ > cfg_.theta_limit_rad || theta_rad_ < -cfg_.theta_limit_rad)) {
    Fail(Fault::kThetaLimit);
  }
  if (Elapsed(now_us, last_action_us_) > cfg_.action_timeout_us) {
    Fail(Fault::kActionTimeout);
  }
}

uint8_t SafetyController::flags() const {
  uint8_t flags = 0;
  if (theta_valid_) flags |= kFlagThetaValid;
  if (alpha_valid_) flags |= kFlagAlphaValid;
  if (magnet_ok_) flags |= kFlagMagnetOk;
  if (action_rejected_) flags |= kFlagActionRejected;
  if (slew_saturated_) flags |= kFlagSlewSaturated;
  if (target_clamped_) flags |= kFlagTargetClamped;
  return flags;
}

}  // namespace ostr
