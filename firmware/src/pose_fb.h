// POSE's standing feedback test (docs/results/2026-12-08-hand-feedback-plan.md): on top of the held pose, one pair
// of sagittal joints (the ankles, or the hip pitches) gets a target offset
//     u = clamp(-(kp * e + kd * pitch_rate), +-kOutMaxRad) + pulse          rad, + = pitches the trunk forward
// from the trunk's pitch (atan2(g_x, -g_z) of the gravity in the trunk frame, + = leaning forward) and its rate (the
// trunk frame's y rate: d(pitch)/dt). e = pitch - pitch0, pitch0 the mean pitch over the second before the feedback
// comes on; with hp_ms > 0, e = pitch - (its own first-order low-pass), so the proportional term has no static gain.
// The pulse is the repeatable disturbance: pulse_deg for pulse_ms on the same pair, from kPulseAtMs, alone or one
// every pulse_every_ms with alternating sign. Times count from the moment the pose is reached.
//
// A hand-set gain instead of a policy: what loop gain the real plant takes before its 1.8 Hz standing mode grows,
// for comparing with the simulators. ostrbot/pose_fb.py is the same law in Python (the simulation's);
// scripts/test_pose_fb_native.sh checks the two against each other.
//
// Pure logic, no Arduino.

#pragma once

#include <math.h>
#include <stdint.h>

namespace ostr {

struct PoseFbParams {
  float kp = 0.0f;              // rad of target per rad of pitch error; + = restoring (leaning forward moves the pair back)
  float kd = 0.0f;              // rad of target per rad/s of pitch rate, same sign
  uint8_t pair = 0;             // PoseFb::kAnkle / kHip
  uint16_t hp_ms = 0;           // > 0: kp acts on the pitch minus its low-pass of this time constant
  float pulse_deg = 0.0f;       // the first pulse; + = trunk forward
  uint16_t pulse_ms = 0;
  uint16_t pulse_every_ms = 0;  // 0: one pulse; else one every this long, alternating sign

  bool any() const {
    return kp != 0.0f || kd != 0.0f || pair != 0 || hp_ms != 0 || pulse_deg != 0.0f || pulse_ms != 0 ||
           pulse_every_ms != 0;
  }
};

class PoseFb {
 public:
  enum : uint8_t { kAnkle = 0, kHip = 1 };
  static constexpr uint32_t kRefFromMs = 2000;   // pitch0: the mean pitch from here ...
  static constexpr uint32_t kOnMs = 3000;        // ... until the feedback comes on
  static constexpr uint32_t kPulseAtMs = 5000;   // the first pulse
  // Limits. Sim, 2026-12-08: at P 16000 an ankle kp of 0.7 falls and kd 0.08 self-oscillates; +4 deg held on the
  // ankles leans the trunk 7-8 deg further, +8 deg falls.
  static constexpr float kKpMax = 1.5f;
  static constexpr float kKdMax = 0.15f;
  static constexpr float kOutMaxRad = 0.0523599f;  // 3 deg: the feedback's share of the offset
  static constexpr float kPulseMaxDeg = 4.0f;
  static constexpr uint16_t kPulseMaxMs = 200;
  static constexpr uint16_t kPulseEveryMinMs = 1000;
  static constexpr uint16_t kHpMinMs = 50;
  static constexpr uint16_t kHpMaxMs = 5000;

  static bool Valid(const PoseFbParams& p) {
    if (!isfinite(p.kp) || !isfinite(p.kd) || !isfinite(p.pulse_deg)) return false;
    if (fabsf(p.kp) > kKpMax || fabsf(p.kd) > kKdMax || p.pair > kHip) return false;
    if (p.hp_ms != 0 && (p.hp_ms < kHpMinMs || p.hp_ms > kHpMaxMs || p.kp == 0.0f)) return false;
    if ((p.pulse_deg != 0.0f) != (p.pulse_ms != 0)) return false;   // a pulse needs both its size and its length
    if (fabsf(p.pulse_deg) > kPulseMaxDeg || p.pulse_ms > kPulseMaxMs) return false;
    if (p.pulse_every_ms != 0 && (p.pulse_every_ms < kPulseEveryMinMs || p.pulse_ms == 0)) return false;
    return true;
  }

  void Reset(const PoseFbParams& p) {
    p_ = p;
    have_lp_ = on_ = just_on_ = false;
    lp_ = pitch0_ = fb_ = pulse_ = 0.0f;
    ref_sum_ = 0.0f;
    ref_n_ = 0;
  }

  // One control cycle. t_ms: since the pose was reached; pitch rad, rate rad/s; dt_s: since the previous call (the
  // low-pass's step). Returns the pair's target offset, rad.
  float Step(uint32_t t_ms, float pitch, float rate, float dt_s) {
    if (!have_lp_) {
      lp_ = pitch;
      have_lp_ = true;
    } else if (p_.hp_ms != 0) {
      float a = dt_s * 1000.0f / static_cast<float>(p_.hp_ms);
      a = a < 0.0f ? 0.0f : a > 1.0f ? 1.0f : a;
      lp_ += (pitch - lp_) * a;
    }
    if (t_ms >= kRefFromMs && t_ms < kOnMs) {
      ref_sum_ += pitch;
      ++ref_n_;
    }
    fb_ = 0.0f;
    just_on_ = false;
    if (t_ms >= kOnMs && (p_.kp != 0.0f || p_.kd != 0.0f)) {
      if (!on_) {
        on_ = just_on_ = true;
        pitch0_ = ref_n_ > 0 ? ref_sum_ / static_cast<float>(ref_n_) : pitch;
      }
      const float e = p_.hp_ms != 0 ? pitch - lp_ : pitch - pitch0_;
      const float u = -(p_.kp * e + p_.kd * rate);
      fb_ = u < -kOutMaxRad ? -kOutMaxRad : u > kOutMaxRad ? kOutMaxRad : u;
    }
    pulse_ = 0.0f;
    if (p_.pulse_ms != 0 && t_ms >= kPulseAtMs) {
      const uint32_t since = t_ms - kPulseAtMs;
      const uint32_t k = p_.pulse_every_ms != 0 ? since / p_.pulse_every_ms : 0;
      const uint32_t in = p_.pulse_every_ms != 0 ? since % p_.pulse_every_ms : since;
      if (in < p_.pulse_ms) pulse_ = (k % 2 == 0 ? 1.0f : -1.0f) * p_.pulse_deg * 0.01745329252f;
    }
    return fb_ + pulse_;
  }

  // The pair's two joints in the policy's joint order (left, right) and the sign of each one's target offset that
  // pitches the trunk forward: ankles +L -R, hip pitches -L +R (models/robot_v16_flat, runs/diag_1208_hand cal).
  static void Joints(uint8_t pair, int* left, int* right, float* sign_left, float* sign_right) {
    if (pair == kHip) {
      *left = 2, *right = 7, *sign_left = -1.0f, *sign_right = 1.0f;
    } else {
      *left = 4, *right = 9, *sign_left = 1.0f, *sign_right = -1.0f;
    }
  }

  const PoseFbParams& params() const { return p_; }
  bool just_on() const { return just_on_; }   // the feedback came on in the last Step
  float pitch0() const { return pitch0_; }
  float fb() const { return fb_; }
  float pulse() const { return pulse_; }

 private:
  PoseFbParams p_;
  bool have_lp_ = false, on_ = false, just_on_ = false;
  float lp_ = 0.0f, pitch0_ = 0.0f, fb_ = 0.0f, pulse_ = 0.0f;
  float ref_sum_ = 0.0f;
  uint32_t ref_n_ = 0;
};

}  // namespace ostr
