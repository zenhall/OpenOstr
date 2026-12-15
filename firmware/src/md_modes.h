// What the board runs on its own (env biped_onboard): the run kinds, their phases, which policy is active and when
// it switches. Pure logic with injected time and sensor summaries, no Arduino: host-tested by
// scripts/test_md_modes_native.sh. biped/main.cpp does the work the output asks for (ARM, ramp, the policy's
// weights into RAM, the hand-over blend, torque off) and feeds BipedSafety as before.
//
// Run kinds (ostrbot/protocol.py RunKind), docs/results/2026-11-30-wifi-firmware.md §3:
//   WALK     A: wait, ARM, ramp to A's default pose, stand until stable, walk (vx, wz) for walk_ms, then stand
//            (hold) until stopped. The BOOT button's run is WALK at vx 0.3 (0.15 until 2026-12-01) for 5 s: the same timing as the
//            2026-11-12 MdAutoWalk it replaces. Start gate: upright within 15 deg, still. BipedSafety's tilt check
//            from the pose at ARM stays on (the compiled limits: 45 deg).
//   GETUP    B alone, from face-down: ARM, ramp to B's default pose (what propped the trunk up on v14,
//            2026-11-27), B until upright, then A standing at zero command. Start gate: prone and still.
//   TOPRONE  C alone, from a fallen pose: ARM, blend from the measured joints into C, C until prone and still,
//            then torque off. Start gate: not upright (tilted more than 30 deg).
//   RECOVER  WALK, but a fall (tilt from vertical > 45 deg) hands over to C (or B when already prone), C -> B -> A
//            standing, at most kMaxAttempts falls per run. Starting fallen starts with C or B.
//   POSE     no policy: wait, ARM, ramp to A's default pose and hold those targets for walk_ms (at most
//            kPoseMaxMs), then torque off. For static measurements (the CoM rig, 2026-12-03). Start gate and tilt
//            check as WALK; the servo guards of B/C as well (it can stand for minutes). It alone may arm with
//            another P / D than the compiled ones (pose_p, pose_d), and it alone may carry the standing feedback
//            test (fb, pose_fb.h): a hand-set IMU pitch -> ankle / hip pitch gain and target pulses on top of the
//            held pose, from the moment the pose is reached. Or, instead of that test, the stepping rhythm with
//            foot placement (gait, pose_gait.h): push-then-lift leg lengths and a hip roll sway, the lifted foot
//            steered fore-aft from the IMU pitch.
// Switching rules, as runs/diag_1130_v16/chain.py: C -> B once prone (gravity along the trunk's forward axis
// > cos 25 deg) with trunk rates < 1 rad/s for 0.3 s; B -> A once upright for 0.5 s. The chain's "upright" is
// tilt < 15 deg and trunk height >= 0.9 x standing; the board has no height, so it takes the legs' pose instead:
// RMS over the ten leg joints of (q - B's default pose) < kUprightPoseRad.
//
// B/C phases have no tilt check (they start lying down and turn the trunk by more than 90 deg); instead a phase
// time limit, a cap on falls per run, and servo guards: temperature, supply voltage, and a stall-time guard
// (a joint far from its target for long: a stuck get-up pushing at full torque).

#pragma once

#include <math.h>
#include <stdint.h>

#include "pose_fb.h"
#include "pose_gait.h"

namespace ostr {

enum class MdRole : uint8_t { kNone = 0, kA = 1, kB = 2, kC = 3 };  // ostrbot/protocol.py PolicyRole
enum class MdRunKind : uint8_t { kNone = 0, kWalk = 1, kGetup = 2, kToprone = 3, kRecover = 4, kPose = 5 };
enum class MdSource : uint8_t { kBoot = 0, kWifi = 1, kUsb = 2 };

enum class MdPhase : uint8_t {
  kIdle = 0,      // nothing has run since boot (BOOT accepted only here)
  kWait = 1,      // start delay, torque off
  kRamp = 2,      // ARMED, ramping from the measured joints to the policy's default pose
  kStand = 3,     // A at zero command until stable
  kWalk = 4,      // A at the walk command
  kHold = 5,      // A at zero command, until stopped
  kToProne = 6,   // C
  kGetUp = 7,     // B
  kDone = 8,      // finished on its own, torque off
  kStopped = 9,   // stopped: command, fault, guard, time limit; torque off
  kPose = 10,     // POSE: A's default pose held, no policy
};

enum class MdReason : uint8_t {
  kNone = 0,
  kStart = 1,
  kPreflight = 2,        // start gate failed: back to idle / done, torque never came on
  kArmFailed = 3,
  kRampDone = 4,
  kStable = 5,
  kWalkDone = 6,
  kFall = 7,             // tilt from vertical past kFallCos while A ran
  kProne = 8,            // C reached prone and still
  kUpright = 9,          // B reached upright
  kPhaseTimeout = 10,
  kAttempts = 11,        // more than kMaxAttempts falls in one run
  kStopCmd = 12,
  kFault = 13,           // BipedSafety left ARMED (its fault, or a DISARM)
  kGuardTemp = 14,
  kGuardVolt = 15,
  kGuardStall = 16,
  kHostTakeover = 17,    // USB HELLO / DISARM
  kStandTimeout = 18,
  kCommand = 19,         // a new walk command
  kDeadman = 20,         // no keepalive: walk command dropped to zero
  kSensors = 21,         // IMU gone while running
  kPoseDone = 22,        // POSE held for its time
};

struct MdRunRequest {
  MdRunKind kind = MdRunKind::kWalk;
  float vx = 0.3f;   // the BOOT run's speed (0.15 until 2026-12-01, user)
  float wz = 0.0f;
  uint32_t walk_ms = 5000;   // POSE: how long the pose is held
  uint32_t delay_ms = 3000;
  uint32_t deadman_ms = 0;   // > 0: no keepalive for this long drops the walk command to zero (stand)
  // POSE only: the servos' position-loop P and D for this hold instead of the compiled ones (0: the compiled one).
  // For the rest band at another stiffness on the CoM rig (2026-12-08); every other run arms with the compiled gains.
  uint16_t pose_p = 0;
  uint16_t pose_d = 0;
  // POSE only: both legs turned about their hip pitch axes so the feet sit this much further forward under the trunk,
  // deg (+ = feet forward = the CoM further back over the soles, ~0.95 mm/deg on v17). Hip pitch and ankle change by
  // the same angle, so the soles keep their angle to the trunk: soles flat, the trunk is as level as in the pose
  // itself. 0 = A's pose as it is. For the CoM rig when A's pose tips forward (2026-12-10); not with the rhythm.
  float feet_fwd_deg = 0.0f;
  // POSE only: the neck pitch (policy joint 10) this much further back than in A's pose, deg (+ = head back = the
  // CoM further back, ~0.33 mm/deg on v17: 124 g above the pivot). For finding the neck angle that centres the CoM
  // over the soles (user, 2026-12-10), to become the default pose afterwards. 0 = A's pose as it is.
  float neck_back_deg = 0.0f;
  // POSE only: the standing feedback test on top of the hold (pose_fb.h); all zero = a plain hold.
  PoseFbParams fb;
  // POSE only, and not together with fb: the stepping rhythm with foot placement on top of the hold (pose_gait.h);
  // f_mhz 0 = none.
  PoseGaitParams gait;
  MdSource source = MdSource::kBoot;
};

// Summaries of this cycle's sample, computed by the caller.
struct MdModeInput {
  uint32_t now_us = 0;
  bool armed = false;        // BipedSafety ARMED and the servos took the torque
  bool imu_ok = false;
  float g[3] = {0.0f, 0.0f, -1.0f};  // unit gravity in the TRUNK frame
  float rate = 0.0f;         // |trunk angular rate|, rad/s
  float pose_err_b = 10.0f;  // RMS over the leg joints of q - B's default pose, rad
  bool preflight_ok = false; // calibration, IMU bias, every position valid, disarmed, no fault, joints in range
  uint8_t temp_max_c = 0;    // hottest driven servo
  float volt_min_v = 0.0f;   // lowest servo supply; 0 = not read
  uint16_t track_err_max = 0;  // largest |target - position| over the driven joints, counts
};

struct MdModeOutput {
  MdRole role = MdRole::kNone;  // the policy to run this cycle
  bool ramp = false;            // instead: targets = measured-at-ARM + ramp_alpha * (role's default - that)
  float ramp_alpha = 0.0f;
  float cmd[3] = {0.0f, 0.0f, 0.0f};
  bool arm = false;             // ARM now (expanded = the startup-ramp bounds), then call Armed()
  bool arm_expanded = false;
  bool disarm = false;          // torque off now
  bool handover = false;        // `role` starts this cycle: weights to RAM, blend from the current targets
  bool reset = false;           // the policy starts afresh from this sample (after a ramp, at walk onset):
                                // last action 0, joint speed from here, no blend (as 2026-11-12)
  bool ramp_done = false;       // the ramp ended this cycle: BipedSafety drops the startup-ramp bounds
};

class MdModes {
 public:
  // Limits (docs/results/2026-11-30-wifi-firmware.md §4 lists them).
  static constexpr uint32_t kRampUs = 1500000;          // WALK/RECOVER ramp to A's pose (as 2026-11-12)
  static constexpr uint32_t kRampBUs = 1500000;         // GETUP ramp to B's pose
  static constexpr uint32_t kStandUs = 3000000;
  static constexpr uint32_t kStableUs = 1000000;
  static constexpr uint32_t kStandTimeoutUs = 10000000;
  static constexpr uint32_t kToProneMaxUs = 6000000;    // C (chain: prone within 4 s in 20-22/24)
  static constexpr uint32_t kGetUpMaxUs = 6000000;      // B (chain: up within 3 s)
  static constexpr uint32_t kProneHoldUs = 300000;      // chain: 15 cycles
  static constexpr uint32_t kUprightHoldUs = 500000;    // chain: 25 cycles
  static constexpr int kMaxAttempts = 3;                // falls handled per RECOVER run
  static constexpr uint32_t kWalkMaxMs = 60000;
  static constexpr uint32_t kPoseMaxMs = 600000;        // POSE: 10 min
  // POSE gains: P between the lowest tried on the robot (4000, 2026-11-08) and em3::kPGain; D at most twice the
  // compiled 600 (nothing above 600 has been run).
  static constexpr uint16_t kPosePMin = 4000;
  static constexpr uint16_t kPosePMax = 24000;
  static constexpr uint16_t kPoseDMax = 1200;
  static constexpr float kPoseFeetFwdMaxDeg = 10.0f;   // POSE feet_fwd_deg: ~9.5 mm of CoM on v17
  static constexpr float kPoseNeckBackMaxDeg = 28.0f;  // POSE neck_back_deg: the neck's compiled limits are +-28.5
  static constexpr uint32_t kDelayMaxMs = 10000;
  static constexpr float kVxMax = 0.3f;                 // m/s, both signs
  static constexpr float kWzMax = 1.0f;                 // rad/s
  static constexpr float kUprightCos = 0.9659258f;      // 15 deg from vertical
  static constexpr float kNotUprightCos = 0.8660254f;   // TOPRONE gate: more than 30 deg from vertical
  static constexpr float kFallCos = 0.7071068f;         // 45 deg from vertical
  static constexpr float kProneCos = 0.9063078f;        // cos 25 deg, v16_toprone_env.PRONE_COS
  static constexpr float kStillRate = 1.0f;             // rad/s, chain
  static constexpr float kStableRate = 0.5f;            // rad/s: speed2 < 0.25 as in 2026-11-12
  static constexpr float kUprightPoseRad = 0.4f;
  static constexpr uint8_t kGuardTempC = 65;
  static constexpr float kGuardVoltV = 6.0f;
  static constexpr uint32_t kGuardVoltUs = 1000000;
  static constexpr uint16_t kGuardStallCounts = 200;    // 20 deg (10 counts/deg)
  static constexpr uint32_t kGuardStallUs = 2000000;

  // A request out of range is refused (false), nothing changes. Accepted from idle, done or stopped; BOOT only from
  // idle (one BOOT run per reset, as before).
  static bool Valid(const MdRunRequest& r) {
    if (r.kind == MdRunKind::kNone || static_cast<uint8_t>(r.kind) > 5) return false;
    if (!isfinite(r.vx) || !isfinite(r.wz) || fabsf(r.vx) > kVxMax || fabsf(r.wz) > kWzMax) return false;
    if (r.kind == MdRunKind::kPose ? (r.walk_ms == 0 || r.walk_ms > kPoseMaxMs) : r.walk_ms > kWalkMaxMs) return false;
    if (!PoseGainsValid(r) || !PoseFbValid(r) || !PoseGaitValid(r) || !PoseFeetValid(r) ||
        !PoseNeckValid(r)) return false;
    return r.delay_ms <= kDelayMaxMs && r.deadman_ms <= 60000;
  }
  // neck_back_deg: none, or a POSE's within +-kPoseNeckBackMaxDeg (with the rhythm too: its table is for the legs).
  static bool PoseNeckValid(const MdRunRequest& r) {
    if (r.neck_back_deg == 0.0f) return true;
    return r.kind == MdRunKind::kPose && isfinite(r.neck_back_deg) && fabsf(r.neck_back_deg) <= kPoseNeckBackMaxDeg;
  }
  // feet_fwd_deg: none, or a POSE's within +-kPoseFeetFwdMaxDeg, and not under the rhythm (its leg table is for the pose).
  static bool PoseFeetValid(const MdRunRequest& r) {
    if (r.feet_fwd_deg == 0.0f) return true;
    return r.kind == MdRunKind::kPose && isfinite(r.feet_fwd_deg) && fabsf(r.feet_fwd_deg) <= kPoseFeetFwdMaxDeg &&
           !r.gait.any();
  }
  // pose_p / pose_d: none, or a POSE's within the range above.
  static bool PoseGainsValid(const MdRunRequest& r) {
    if (r.pose_p == 0 && r.pose_d == 0) return true;
    if (r.kind != MdRunKind::kPose) return false;
    if (r.pose_p != 0 && (r.pose_p < kPosePMin || r.pose_p > kPosePMax)) return false;
    return r.pose_d <= kPoseDMax;
  }
  // fb: none, or a POSE's within pose_fb.h's limits.
  static bool PoseFbValid(const MdRunRequest& r) {
    if (!r.fb.any()) return true;
    return r.kind == MdRunKind::kPose && PoseFb::Valid(r.fb);
  }
  // gait: none, or a POSE's within pose_gait.h's limits, and not on top of the feedback test.
  static bool PoseGaitValid(const MdRunRequest& r) {
    if (!r.gait.any()) return true;
    return r.kind == MdRunKind::kPose && !r.fb.any() && PoseGait::Valid(r.gait);
  }
  // The run log keeps only the first seconds of a hold that can last for minutes: a WALK's final stand and a plain
  // POSE. A POSE with the feedback test or the stepping rhythm is the measurement itself: recorded to its end (or to
  // the log's capacity).
  static bool LogCutsHold(const MdRunRequest& r, MdPhase phase) {
    if (phase == MdPhase::kPose) return !r.fb.any() && !r.gait.any();
    return r.kind == MdRunKind::kWalk && phase == MdPhase::kHold;
  }
  bool Start(const MdRunRequest& r, uint32_t now) {
    if (!Valid(r)) return false;
    if (r.source == MdSource::kBoot ? phase_ != MdPhase::kIdle
                                    : !(phase_ == MdPhase::kIdle || phase_ == MdPhase::kDone ||
                                        phase_ == MdPhase::kStopped)) {
      return false;
    }
    req_ = r;
    attempts_ = 0;
    role_ = MdRole::kNone;
    keepalive_ = now;
    Enter(MdPhase::kWait, now, MdReason::kStart);
    return true;
  }
  // Stop at once (torque off), from any running phase. Returns whether anything was running.
  bool Stop(MdReason why) {
    if (!running() && phase_ != MdPhase::kWait) return false;
    stop_pending_ = true;
    pending_reason_ = why;
    return true;
  }
  // A new walk command while A stands or walks (WALK / RECOVER): walks walk_ms from now. Else refused.
  bool Command(float vx, float wz, uint32_t walk_ms, uint32_t now) {
    if (!isfinite(vx) || !isfinite(wz) || fabsf(vx) > kVxMax || fabsf(wz) > kWzMax || walk_ms > kWalkMaxMs) return false;
    if (role_ != MdRole::kA || !(phase_ == MdPhase::kStand || phase_ == MdPhase::kWalk || phase_ == MdPhase::kHold)) {
      return false;
    }
    req_.vx = vx;
    req_.wz = wz;
    req_.walk_ms = walk_ms;
    keepalive_ = now;
    if (phase_ != MdPhase::kStand) Enter(walk_ms > 0 ? MdPhase::kWalk : MdPhase::kHold, now, MdReason::kCommand);
    walked_ = false;
    return true;
  }
  void Keepalive(uint32_t now) { keepalive_ = now; }
  void Armed(uint32_t now) {  // ARM's blocking servo writes are done: the ramp counts from here
    if (phase_ == MdPhase::kRamp) since_ = now;
    phase_start_ = now;
  }

  MdModeOutput Tick(const MdModeInput& in) {
    MdModeOutput out;
    const uint32_t now = in.now_us;
    if (stop_pending_) {
      stop_pending_ = false;
      out.disarm = true;
      role_ = MdRole::kNone;
      Enter(MdPhase::kStopped, now, pending_reason_);
      return out;
    }
    const float up = -in.g[2];
    const bool upright = up > kUprightCos;
    const bool prone = in.g[0] > kProneCos;
    switch (phase_) {
      case MdPhase::kIdle:
      case MdPhase::kDone:
      case MdPhase::kStopped:
        return out;
      case MdPhase::kWait: {
        if (now - since_ < req_.delay_ms * 1000u) return out;
        const bool still = in.rate < kStableRate;
        MdPhase next = MdPhase::kIdle;
        bool ok = in.preflight_ok && in.imu_ok;
        switch (req_.kind) {
          case MdRunKind::kWalk:
          case MdRunKind::kPose:
            ok = ok && upright && still;
            next = MdPhase::kRamp;
            break;
          case MdRunKind::kGetup:
            ok = ok && prone && in.rate < kStillRate;
            next = MdPhase::kRamp;
            break;
          case MdRunKind::kToprone:
            ok = ok && up < kNotUprightCos;
            next = MdPhase::kToProne;
            break;
          case MdRunKind::kRecover:
            next = upright && still ? MdPhase::kRamp : prone ? MdPhase::kGetUp : MdPhase::kToProne;
            break;
          default:
            ok = false;
        }
        if (!ok) {
          Enter(req_.source == MdSource::kBoot ? MdPhase::kIdle : MdPhase::kDone, now, MdReason::kPreflight);
          return out;
        }
        out.arm = true;
        out.arm_expanded = true;  // the startup ramp's bounds, as 2026-11-12 (BipedSafety drops them after)
        if (next == MdPhase::kRamp) {
          role_ = req_.kind == MdRunKind::kGetup ? MdRole::kB : MdRole::kA;
        } else {
          role_ = next == MdPhase::kGetUp ? MdRole::kB : MdRole::kC;
          out.handover = true;  // blend from the measured joints
        }
        Enter(next, now, MdReason::kStart);
        out.role = role_;
        out.ramp = next == MdPhase::kRamp;
        return out;
      }
      default:
        break;
    }
    // Running (ARMED expected from here on).
    if (!in.armed) {
      role_ = MdRole::kNone;
      out.disarm = true;
      Enter(MdPhase::kStopped, now, MdReason::kFault);
      return out;
    }
    if (!in.imu_ok) {  // as 2026-11-12: a cycle without an IMU sample ends the run
      role_ = MdRole::kNone;
      out.disarm = true;
      Enter(MdPhase::kStopped, now, MdReason::kSensors);
      return out;
    }
    const uint32_t age = now - since_;
    MdRole next_role = role_;
    switch (phase_) {
      case MdPhase::kRamp: {
        const uint32_t ramp_us = role_ == MdRole::kB ? kRampBUs : kRampUs;
        if (role_ == MdRole::kB ? Guard(in, &out) : FallCheck(in, up, &next_role, &out)) return out;
        if (age >= ramp_us && req_.kind == MdRunKind::kPose) {
          Enter(MdPhase::kPose, now, MdReason::kRampDone);
          out.role = role_;
          out.ramp = true;  // the pose itself from here on
          out.ramp_alpha = 1.0f;
          out.ramp_done = true;
          return out;
        }
        if (age >= ramp_us) {
          Enter(role_ == MdRole::kB ? MdPhase::kGetUp : MdPhase::kStand, now, MdReason::kRampDone);
          out.role = role_;
          out.reset = true;
          out.ramp_done = true;
          return out;
        }
        out.role = role_;
        out.ramp = true;
        out.ramp_alpha = static_cast<float>(age) / static_cast<float>(ramp_us);
        return out;
      }
      case MdPhase::kStand:
        if (FallCheck(in, up, &next_role, &out)) return out;
        if (in.rate < kStableRate && upright) {
          if (!stable_) stable_since_ = now;
          stable_ = true;
        } else {
          stable_ = false;
        }
        if (age >= kStandUs && stable_ && now - stable_since_ >= kStableUs) {
          const bool walk = req_.walk_ms > 0 && !walked_;
          // 2026-11-12: restart the last-action feedback at walking onset, joint speed from this sample.
          out.reset = walk;
          Enter(walk ? MdPhase::kWalk : MdPhase::kHold, now, MdReason::kStable);
        } else if (age >= kStandTimeoutUs) {
          role_ = MdRole::kNone;
          out.disarm = true;
          Enter(MdPhase::kStopped, now, MdReason::kStandTimeout);
          return out;
        }
        break;
      case MdPhase::kWalk:
        if (FallCheck(in, up, &next_role, &out)) return out;
        if (req_.deadman_ms > 0 && now - keepalive_ > req_.deadman_ms * 1000u) {
          Enter(MdPhase::kHold, now, MdReason::kDeadman);
        } else if (age >= req_.walk_ms * 1000u) {
          walked_ = true;
          Enter(MdPhase::kHold, now, MdReason::kWalkDone);
        }
        break;
      case MdPhase::kHold:
        if (FallCheck(in, up, &next_role, &out)) return out;
        break;
      case MdPhase::kPose:
        if (Guard(in, &out)) return out;
        if (age >= req_.walk_ms * 1000u) {
          role_ = MdRole::kNone;
          out.disarm = true;
          Enter(MdPhase::kDone, now, MdReason::kPoseDone);
          return out;
        }
        out.role = role_;
        out.ramp = true;
        out.ramp_alpha = 1.0f;
        return out;
      case MdPhase::kToProne:
        if (Guard(in, &out)) return out;
        if (Hold(prone && in.rate < kStillRate, now, kProneHoldUs)) {
          if (req_.kind == MdRunKind::kToprone) {
            role_ = MdRole::kNone;
            out.disarm = true;
            Enter(MdPhase::kDone, now, MdReason::kProne);
            return out;
          }
          role_ = MdRole::kB;
          out.handover = true;
          Enter(MdPhase::kGetUp, now, MdReason::kProne);
        } else if (age >= kToProneMaxUs) {
          role_ = MdRole::kNone;
          out.disarm = true;
          Enter(MdPhase::kStopped, now, MdReason::kPhaseTimeout);
          return out;
        }
        break;
      case MdPhase::kGetUp:
        if (Guard(in, &out)) return out;
        if (Hold(upright && in.pose_err_b < kUprightPoseRad, now, kUprightHoldUs)) {
          role_ = MdRole::kA;
          out.handover = true;
          Enter(MdPhase::kHold, now, MdReason::kUpright);
        } else if (age >= kGetUpMaxUs) {
          if (req_.kind != MdRunKind::kRecover || ++attempts_ > kMaxAttempts) {
            role_ = MdRole::kNone;
            out.disarm = true;
            Enter(MdPhase::kStopped, now, req_.kind == MdRunKind::kRecover ? MdReason::kAttempts
                                                                           : MdReason::kPhaseTimeout);
            return out;
          }
          role_ = prone ? MdRole::kB : MdRole::kC;
          out.handover = true;
          Enter(prone ? MdPhase::kGetUp : MdPhase::kToProne, now, MdReason::kPhaseTimeout);
        }
        break;
      default:
        break;
    }
    out.role = role_;
    SetCmd(&out);
    return out;
  }

  MdPhase phase() const { return phase_; }
  MdRole role() const { return role_; }
  MdReason reason() const { return reason_; }
  const MdRunRequest& request() const { return req_; }
  int attempts() const { return attempts_; }
  bool running() const {
    return phase_ != MdPhase::kIdle && phase_ != MdPhase::kWait && phase_ != MdPhase::kDone &&
           phase_ != MdPhase::kStopped;
  }
  bool active() const { return running() || phase_ == MdPhase::kWait; }
  // A running POSE's neck_back / feet_fwd changed while it holds (keyboard tuning on the CoM rig, user 2026-12-10):
  // the same limits as at the start; the firmware slews to the new values. False (nothing changed): no POSE running,
  // or out of limits.
  bool AdjustPose(float neck_back_deg, float feet_fwd_deg) {
    if (!running() || req_.kind != MdRunKind::kPose) return false;
    MdRunRequest r = req_;
    r.neck_back_deg = neck_back_deg;
    r.feet_fwd_deg = feet_fwd_deg;
    if (!PoseNeckValid(r) || !PoseFeetValid(r)) return false;
    req_ = r;
    return true;
  }
  // The phase, role or reason changed in the last Tick / Start / Command: report a BIPED_MODE.
  bool TakeChanged() {
    const bool c = changed_;
    changed_ = false;
    return c;
  }
  uint32_t phase_age_us(uint32_t now) const { return now - since_; }

 private:
  void Enter(MdPhase p, uint32_t now, MdReason why) {
    if (p == MdPhase::kWait) walked_ = false;
    phase_ = p;
    reason_ = why;
    since_ = now;
    phase_start_ = now;
    stable_ = false;
    hold_ = false;
    vguard_ = sguard_ = false;
    changed_ = true;
  }
  void SetCmd(MdModeOutput* out) const {
    if (phase_ == MdPhase::kWalk) {
      out->cmd[0] = req_.vx;
      out->cmd[2] = req_.wz;
    }
  }
  // Condition held continuously for `need` us.
  bool Hold(bool cond, uint32_t now, uint32_t need) {
    if (!cond) {
      hold_ = false;
      return false;
    }
    if (!hold_) {
      hold_ = true;
      hold_since_ = now;
    }
    return now - hold_since_ >= need;
  }
  // A while A runs. WALK / POSE / GETUP: a fall is BipedSafety's (WALK, POSE: its tilt check) or stops the run
  // (GETUP's A runs without one); RECOVER: hand over to C, or B when already prone.
  bool FallCheck(const MdModeInput& in, float up, MdRole* next, MdModeOutput* out) {
    (void)next;
    if (up >= kFallCos) return false;
    if (req_.kind == MdRunKind::kWalk || req_.kind == MdRunKind::kPose) return false;  // BipedSafety's tilt fault
    if (req_.kind != MdRunKind::kRecover || ++attempts_ > kMaxAttempts) {
      role_ = MdRole::kNone;
      out->disarm = true;
      Enter(MdPhase::kStopped, in.now_us, req_.kind == MdRunKind::kRecover ? MdReason::kAttempts : MdReason::kFall);
      return true;
    }
    const bool prone = in.g[0] > kProneCos;
    role_ = prone ? MdRole::kB : MdRole::kC;
    out->role = role_;
    out->handover = true;
    Enter(prone ? MdPhase::kGetUp : MdPhase::kToProne, in.now_us, MdReason::kFall);
    return true;
  }
  // The B/C servo guards. True: stopped (out->disarm set).
  bool Guard(const MdModeInput& in, MdModeOutput* out) {
    MdReason why = MdReason::kNone;
    if (in.temp_max_c >= kGuardTempC) why = MdReason::kGuardTemp;
    const bool low = in.volt_min_v > 0.0f && in.volt_min_v < kGuardVoltV;
    if (!low) {
      vguard_ = false;
    } else if (!vguard_) {
      vguard_ = true;
      vguard_since_ = in.now_us;
    } else if (in.now_us - vguard_since_ >= kGuardVoltUs) {
      why = MdReason::kGuardVolt;
    }
    if (in.track_err_max <= kGuardStallCounts) {
      sguard_ = false;
    } else if (!sguard_) {
      sguard_ = true;
      sguard_since_ = in.now_us;
    } else if (in.now_us - sguard_since_ >= kGuardStallUs) {
      why = MdReason::kGuardStall;
    }
    if (why == MdReason::kNone) return false;
    role_ = MdRole::kNone;
    out->disarm = true;
    out->role = MdRole::kNone;
    Enter(MdPhase::kStopped, in.now_us, why);
    return true;
  }

  MdRunRequest req_;
  MdPhase phase_ = MdPhase::kIdle;
  MdRole role_ = MdRole::kNone;
  MdReason reason_ = MdReason::kNone;
  MdReason pending_reason_ = MdReason::kNone;
  bool stop_pending_ = false;
  uint32_t since_ = 0;
  uint32_t phase_start_ = 0;
  bool stable_ = false;
  uint32_t stable_since_ = 0;
  bool hold_ = false;
  uint32_t hold_since_ = 0;
  bool vguard_ = false, sguard_ = false;
  uint32_t vguard_since_ = 0, sguard_since_ = 0;
  int attempts_ = 0;
  bool walked_ = false;
  uint32_t keepalive_ = 0;
  bool changed_ = false;
};

}  // namespace ostr
