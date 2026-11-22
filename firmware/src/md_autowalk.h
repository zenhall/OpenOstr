#pragma once

#include <stdint.h>

namespace ostr {

// BOOT is active-low. Require a stable release after boot before accepting a
// fresh press, so a held download button and contact bounce cannot start a run.
class MdBootButton {
 public:
  static constexpr uint32_t kDebounceUs = 50000;
  void Begin(uint32_t now, bool pressed) {
    raw_ = pressed;
    since_ = now;
    released_ = false;
  }
  bool Poll(uint32_t now, bool pressed) {
    if (pressed != raw_) { raw_ = pressed; since_ = now; }
    if (now - since_ < kDebounceUs) return false;
    if (!raw_) { released_ = true; return false; }
    if (!released_) return false;
    released_ = false;
    return true;
  }
 private:
  bool raw_ = true;
  bool released_ = false;
  uint32_t since_ = 0;
};

// One started run per boot. A rejected preflight returns to idle for a new press.
// A stop/fault after starting never restarts without a reset.
// All elapsed times are unsigned differences, including across micros() wrap.
class MdAutoWalk {
 public:
  enum class Phase { kIdle, kWait, kRamp, kStand, kWalk, kHold, kStopped };
  static constexpr uint32_t kDelayUs = 3000000;
  static constexpr uint32_t kRampUs = 1500000;
  static constexpr uint32_t kStandUs = 3000000;
  static constexpr uint32_t kStableUs = 1000000;
  static constexpr uint32_t kStandTimeoutUs = 10000000;
  static constexpr uint32_t kWalkUs = 5000000;
  static constexpr float kVx = 0.15f;

  void Begin(uint32_t now) { Enter(Phase::kIdle, now); }
  bool Press(uint32_t now) {
    if (phase_ != Phase::kIdle) return false;
    Enter(Phase::kWait, now);
    return true;
  }
  void Stop() { phase_ = Phase::kStopped; }
  Phase phase() const { return phase_; }
  bool running() const { return phase_ != Phase::kIdle && phase_ != Phase::kWait && phase_ != Phase::kStopped; }
  float vx() const { return phase_ == Phase::kWalk ? kVx : 0.0f; }
  float ramp(uint32_t now) const {
    const uint32_t age = now - since_;
    return age >= kRampUs ? 1.0f : static_cast<float>(age) / kRampUs;
  }
  // ready = sensors/calibration/upright before ARM, then still ARMED afterwards.
  void Tick(uint32_t now, bool ready, bool stable) {
    if (phase_ == Phase::kStopped || phase_ == Phase::kIdle) return;
    if (phase_ == Phase::kWait) {
      if (now - since_ < kDelayUs) return;
      if (!ready) { Enter(Phase::kIdle, now); return; }
      Enter(Phase::kRamp, now);
      return;
    }
    if (!ready) { Stop(); return; }
    const uint32_t age = now - since_;
    if (phase_ == Phase::kRamp && age >= kRampUs) Enter(Phase::kStand, now);
    else if (phase_ == Phase::kStand) {
      if (stable && !stable_) stable_since_ = now;
      stable_ = stable;
      if (age >= kStandUs && stable_ && now - stable_since_ >= kStableUs)
        Enter(Phase::kWalk, now);
      else if (age >= kStandTimeoutUs) Stop();
    } else if (phase_ == Phase::kWalk && age >= kWalkUs) Enter(Phase::kHold, now);
  }
  // ARM involves blocking servo readbacks; start the ramp after they finish.
  void Armed(uint32_t now) { if (phase_ == Phase::kRamp) since_ = now; }

 private:
  void Enter(Phase phase, uint32_t now) { phase_ = phase; since_ = now; stable_ = false; }
  Phase phase_ = Phase::kStopped;
  uint32_t since_ = 0;
  uint32_t stable_since_ = 0;
  bool stable_ = false;
};

}  // namespace ostr
