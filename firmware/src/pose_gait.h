// POSE's stepping rhythm with foot placement (docs/results/2026-12-08-hand-feedback-plan.md, section 7): on top of
// the held pose, no policy.
//
// Rhythm, open loop. Each leg has a phase in [0, 1) (left = f t, right = f t + 0.5, t from the moment the rhythm comes
// on) and a foot height
//     dz = -push_mm * bump(phase; 0.25, push_w) + lift_mm * bump(phase; 0.25 + lift_d, lift_w)      mm, + = leg shorter
// (bump: a raised cosine of total width w, in periods): the leg first pushes, then lifts. Both hip rolls sway by
// roll_deg * sin(2 pi f t - roll_ph). All of it grows from zero over ramp_ms.
//
// Foot placement, fore-aft, the only feedback. While a foot is up (asked at least half its lift up: the middle half
// of the lift's raised cosine, unless the push overlaps it) it is steered to
//     x = clamp(bias + kp * h * e + kd * (h / w0) * pitch_rate, +-x_max_mm)        mm, + = forward in the trunk's frame
// at up to kSlewMmS, and stays where it came down until its next lift. e = pitch - pitch0 (rad, + = leaning forward;
// pitch0 = the mean pitch over the second before the rhythm comes on), h = 107 mm (the CoM's height), w0 = 9.57 rad/s
// (sqrt(g / h)): kp = kd = 1 puts the foot under the capture point of a rigid inverted pendulum. bias steps by
// ki * h * e at every lift: the slow trim. Only lifts that begin once the ramp is done count (steer, step the trim):
// the ramp's small lifts may not clear the floor, and a foot that is in its lift window the moment the rhythm comes
// on is still on the floor; a foot on the floor is never steered (the silicone soles do not slide).
//
// The leg's hip pitch, knee and ankle offsets for (dz, x) come from pose_gait_table.h (the model's kinematics around
// the held pose; the sole stays parallel to the trunk). The phase is integer arithmetic (1e-6 periods from t_ms and
// the frequency in mHz), so ostrbot/pose_gait.py (the simulation's) makes the same decisions cycle for cycle;
// scripts/test_pose_gait_native.sh checks the two against each other.
//
// Pure logic, no Arduino.

#pragma once

#include <math.h>
#include <stdint.h>

#include "pose_gait_table.h"

namespace ostr {

struct PoseGaitParams {
  uint16_t f_mhz = 0;         // one leg's steps per second, mHz; 0 = no rhythm
  float push_mm = 0.0f;       // the leg extends by this much ...
  uint16_t push_w = 200;      // ... over this share of the period (permille), centred at its phase 0.25
  float lift_mm = 0.0f;       // then shortens by this much
  uint16_t lift_d = 200;      // the lift's centre, permille of the period after the push's
  uint16_t lift_w = 300;      // the lift's width, permille
  float roll_deg = 0.0f;      // both hip rolls: roll_deg * sin(2 pi f t - roll_ph_deg)
  uint16_t roll_ph_deg = 0;
  uint16_t ramp_ms = 1000;
  float kp = 0.0f;            // foot placement (see above)
  float kd = 0.0f;
  float ki = 0.0f;
  float x_max_mm = 0.0f;

  bool any() const {
    return f_mhz != 0 || push_mm != 0.0f || lift_mm != 0.0f || roll_deg != 0.0f || kp != 0.0f || kd != 0.0f ||
           ki != 0.0f || x_max_mm != 0.0f;
  }
};

class PoseGait {
 public:
  static constexpr int kJoints = 11;             // the policy's joints: L yaw roll pitch knee ankle, R the same, neck
  static constexpr uint32_t kRefFromMs = 2000;   // pitch0: the mean pitch from here ...
  static constexpr uint32_t kOnMs = 3000;        // ... until the rhythm comes on (both from the moment the pose is reached)
  static constexpr float kComMm = 107.0f;
  static constexpr float kW0 = 9.57f;
  static constexpr float kSlewMmS = 200.0f;      // how fast a foot in the air is moved fore-aft
  static constexpr uint32_t kCycle = 1000000u;   // one period in phase units
  // Limits. The table covers foot heights -8..+20 mm; 15 mm of lift is 33 deg of knee.
  static constexpr uint16_t kFMinMhz = 500;
  static constexpr uint16_t kFMaxMhz = 5000;
  static constexpr float kPushMaxMm = 6.0f;
  static constexpr float kLiftMaxMm = 15.0f;
  static constexpr uint16_t kWidthMin = 100;
  static constexpr uint16_t kWidthMax = 600;
  static constexpr uint16_t kLiftDelayMax = 500;
  static constexpr float kRollMaxDeg = 8.0f;
  static constexpr uint16_t kRampMinMs = 500;
  static constexpr uint16_t kRampMaxMs = 5000;
  static constexpr float kKMax = 3.0f;
  static constexpr float kKiMax = 1.0f;
  static constexpr float kXMaxMm = 15.0f;

  static bool Valid(const PoseGaitParams& p) {
    if (!isfinite(p.push_mm) || !isfinite(p.lift_mm) || !isfinite(p.roll_deg) || !isfinite(p.kp) || !isfinite(p.kd) ||
        !isfinite(p.ki) || !isfinite(p.x_max_mm)) {
      return false;
    }
    if (p.f_mhz < kFMinMhz || p.f_mhz > kFMaxMhz) return false;     // anything set needs the rhythm itself
    if (p.push_mm < 0.0f || p.push_mm > kPushMaxMm || p.lift_mm < 0.0f || p.lift_mm > kLiftMaxMm) return false;
    if (p.push_w < kWidthMin || p.push_w > kWidthMax || p.lift_w < kWidthMin || p.lift_w > kWidthMax) return false;
    if (p.lift_d > kLiftDelayMax || p.roll_ph_deg >= 360 || fabsf(p.roll_deg) > kRollMaxDeg) return false;
    if (p.ramp_ms < kRampMinMs || p.ramp_ms > kRampMaxMs) return false;
    if (fabsf(p.kp) > kKMax || fabsf(p.kd) > kKMax || fabsf(p.ki) > kKiMax) return false;
    if (p.x_max_mm < 0.0f || p.x_max_mm > kXMaxMm) return false;
    if ((p.kp != 0.0f || p.kd != 0.0f || p.ki != 0.0f) != (p.x_max_mm != 0.0f)) return false;   // gains need a range, and back
    return true;
  }

  // The table was made around one pose: the left leg's hip pitch, knee, ankle of the pose being held must be it.
  static bool PoseMatches(const float default_pose[kJoints]) {
    for (int k = 0; k < 3; ++k) {
      if (fabsf(default_pose[2 + k] - pose_gait_table::kPose[k]) > 2e-3f) return false;
      if (fabsf(default_pose[7 + k] + pose_gait_table::kPose[k]) > 2e-3f) return false;
    }
    return true;
  }

  void Reset(const PoseGaitParams& p) {
    p_ = p;
    on_ = just_on_ = false;
    swing_[0] = swing_[1] = live_[0] = live_[1] = false;
    pitch0_ = bias_ = 0.0f;
    dz_[0] = dz_[1] = x_[0] = x_[1] = 0.0f;
    ref_sum_ = 0.0f;
    ref_n_ = 0;
  }

  // One control cycle. t_ms: since the pose was reached; pitch rad, rate rad/s; dt_s: since the previous call (the
  // foot's slew). out: every joint's target offset, rad (zero before the rhythm comes on).
  void Step(uint32_t t_ms, float pitch, float rate, float dt_s, float out[kJoints]) {
    for (int j = 0; j < kJoints; ++j) out[j] = 0.0f;
    if (t_ms >= kRefFromMs && t_ms < kOnMs) {
      ref_sum_ += pitch;
      ++ref_n_;
    }
    just_on_ = false;
    if (p_.f_mhz == 0 || t_ms < kOnMs) return;
    if (!on_) {
      on_ = just_on_ = true;
      pitch0_ = ref_n_ > 0 ? ref_sum_ / static_cast<float>(ref_n_) : pitch;
    }
    const uint32_t tg = t_ms - kOnMs;
    const float amp = tg >= p_.ramp_ms ? 1.0f : static_cast<float>(tg) / static_cast<float>(p_.ramp_ms);
    const uint32_t ph = static_cast<uint32_t>((static_cast<uint64_t>(tg) * p_.f_mhz) % kCycle);
    const float e = pitch - pitch0_;
    const float dt = dt_s < 0.0f ? 0.0f : dt_s > 0.05f ? 0.05f : dt_s;
    const uint32_t lift_c = 250000u + 1000u * p_.lift_d;
    const uint32_t lift_w = 1000u * p_.lift_w;
    for (int s = 0; s < 2; ++s) {
      const uint32_t pl = (ph + (s ? kCycle / 2 : 0u)) % kCycle;
      dz_[s] = amp * (-p_.push_mm * Bump(pl, 250000u, 1000u * p_.push_w) + p_.lift_mm * Bump(pl, lift_c, lift_w));
      const uint32_t prog = (pl + kCycle + lift_w / 2 - lift_c) % kCycle;   // into this leg's lift
      if (prog < lift_w) {
        if (!swing_[s]) {   // a lift begins: it counts only with the rhythm at full size
          swing_[s] = true;
          live_[s] = tg >= p_.ramp_ms;
          if (live_[s]) bias_ = Clamp(bias_ + p_.ki * kComMm * e, p_.x_max_mm);
        }
        if (live_[s] && dz_[s] > 0.5f * p_.lift_mm) {
          const float to = Clamp(bias_ + p_.kp * kComMm * e + p_.kd * (kComMm / kW0) * rate, p_.x_max_mm);
          x_[s] += Clamp(to - x_[s], kSlewMmS * dt);
        }
      } else {
        swing_[s] = live_[s] = false;
      }
      Leg(dz_[s], x_[s], s, out);
    }
    const float roll = amp * p_.roll_deg * kRad *
                       sinf(6.283185307f * static_cast<float>(ph) * 1e-6f - static_cast<float>(p_.roll_ph_deg) * kRad);
    out[1] = out[6] = roll;
  }

  // A raised cosine of total width w centred at c; pl, c, w in 1e-6 periods.
  static float Bump(uint32_t pl, uint32_t c, uint32_t w) {
    const int32_t d = static_cast<int32_t>((pl + kCycle + kCycle / 2 - c) % kCycle) - static_cast<int32_t>(kCycle / 2);
    const int32_t half = static_cast<int32_t>(w / 2);
    if (d <= -half || d >= half) return 0.0f;
    return 0.5f * (1.0f + cosf(6.283185307f * static_cast<float>(d) / static_cast<float>(w)));
  }

  // One leg's hip pitch, knee, ankle offsets (rad) for the foot dz mm up and x mm forward; s: 0 left, 1 right.
  static void Leg(float dz, float x, int s, float out[kJoints]) {
    using namespace pose_gait_table;
    float u = (dz - kDzMin) / kDzStep;
    u = u < 0.0f ? 0.0f : u > static_cast<float>(kN - 1) ? static_cast<float>(kN - 1) : u;
    int i = static_cast<int>(u);
    if (i > kN - 2) i = kN - 2;
    const float fr = u - static_cast<float>(i);
    const float sign = s ? -1.0f : 1.0f;
    for (int k = 0; k < 3; ++k) {
      const float a = kLeg[i][k] + (kLeg[i + 1][k] - kLeg[i][k]) * fr;
      const float b = kLegDx[i][k] + (kLegDx[i + 1][k] - kLegDx[i][k]) * fr;
      out[(s ? 7 : 2) + k] = sign * (a + x * b);
    }
  }

  const PoseGaitParams& params() const { return p_; }
  bool just_on() const { return just_on_; }   // the rhythm came on in the last Step
  float pitch0() const { return pitch0_; }
  float bias() const { return bias_; }
  float dz(int s) const { return dz_[s]; }
  float x(int s) const { return x_[s]; }

 private:
  static constexpr float kRad = 0.01745329252f;
  static float Clamp(float v, float lim) { return v < -lim ? -lim : v > lim ? lim : v; }

  PoseGaitParams p_;
  bool on_ = false, just_on_ = false;
  bool swing_[2] = {false, false};   // in its lift window
  bool live_[2] = {false, false};    // ... and the lift counts (began after the ramp)
  float pitch0_ = 0.0f, bias_ = 0.0f;
  float dz_[2] = {0.0f, 0.0f}, x_[2] = {0.0f, 0.0f};
  float ref_sum_ = 0.0f;
  uint32_t ref_n_ = 0;
};

}  // namespace ostr
