// Native test of the on-board run modes (firmware/src/md_modes.h): the WALK sequence keeps the 2026-11-12 BOOT
// run's timing, the start gates, the C -> B -> A switching of runs/diag_1130_v16/chain.py, the per-mode limits
// (phase time limits, fall count, servo guards), stop, faults, commands and micros() wrap.
// Run with scripts/test_md_modes_native.sh.

#include <math.h>
#include <stdio.h>

#include "md_modes.h"

using namespace ostr;
using P = MdPhase;

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    ++g_checks;                                                        \
    if (!(cond)) {                                                     \
      ++g_failures;                                                    \
      printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);           \
    }                                                                  \
  } while (0)

constexpr uint32_t kMs = 1000;

MdModeInput Upright(uint32_t t, bool armed = true) {
  MdModeInput in;
  in.now_us = t;
  in.armed = armed;
  in.imu_ok = true;
  in.g[0] = in.g[1] = 0.0f;
  in.g[2] = -1.0f;
  in.rate = 0.0f;
  in.pose_err_b = 0.1f;
  in.preflight_ok = true;
  in.temp_max_c = 40;
  in.volt_min_v = 7.4f;
  return in;
}

MdModeInput Prone(uint32_t t, bool armed = true) {
  MdModeInput in = Upright(t, armed);
  in.g[0] = 1.0f;  // gravity along the trunk's forward axis: lying on the face
  in.g[2] = 0.0f;
  in.pose_err_b = 1.0f;
  return in;
}

MdModeInput OnSide(uint32_t t, bool armed = true) {
  MdModeInput in = Upright(t, armed);
  in.g[1] = 1.0f;
  in.g[2] = 0.0f;
  in.pose_err_b = 1.0f;
  return in;
}

MdRunRequest Req(MdRunKind kind, MdSource source = MdSource::kWifi, uint32_t delay_ms = 0) {
  MdRunRequest r;
  r.kind = kind;
  r.source = source;
  r.delay_ms = delay_ms;
  return r;
}

// Ticks every 20 ms from t0 to t1 (exclusive) with `make(t)`, returns the last output.
template <typename F>
MdModeOutput Run(MdModes& m, uint32_t t0, uint32_t t1, F make) {
  MdModeOutput out;
  for (uint32_t t = t0; t - t0 < t1 - t0; t += 20 * kMs) out = m.Tick(make(t));
  return out;
}

void BootWalkSequence(uint32_t boot) {
  // The BOOT run: same timing as MdAutoWalk (2026-11-12): 3 s, ramp 1.5 s, stand >= 3 s with 1 s stable,
  // walk 0.3 m/s for 5 s, then stand until stopped.
  MdModes m;
  MdRunRequest r;  // defaults: WALK, 0.3 m/s, 5 s, 3 s delay, BOOT
  CHECK(m.Start(r, boot));
  CHECK(m.phase() == P::kWait);
  MdModeOutput o = m.Tick(Upright(boot + 2999999, false));
  CHECK(m.phase() == P::kWait && !o.arm);
  o = m.Tick(Upright(boot + 3000000, false));
  CHECK(m.phase() == P::kRamp && o.arm && o.arm_expanded && o.ramp && o.role == MdRole::kA);
  m.Armed(boot + 3100000);
  o = m.Tick(Upright(boot + 3100000));
  CHECK(o.ramp && o.ramp_alpha == 0.0f);
  o = m.Tick(Upright(boot + 3850000));
  CHECK(o.ramp && fabsf(o.ramp_alpha - 0.5f) < 1e-6f);
  o = m.Tick(Upright(boot + 4599999));
  CHECK(m.phase() == P::kRamp);
  o = m.Tick(Upright(boot + 4600000));
  CHECK(m.phase() == P::kStand && o.reset && o.ramp_done && !o.ramp && o.cmd[0] == 0.0f);
  m.Tick(Upright(boot + 4620000));
  o = m.Tick(Upright(boot + 7599999));
  CHECK(m.phase() == P::kStand);
  o = m.Tick(Upright(boot + 7600000));
  CHECK(m.phase() == P::kWalk && o.reset && o.cmd[0] == 0.3f && o.role == MdRole::kA);
  MdModeInput moving = Upright(boot + 12599999);
  moving.rate = 2.0f;
  o = m.Tick(moving);
  CHECK(m.phase() == P::kWalk && o.cmd[0] == 0.3f);
  moving.now_us = boot + 12600000;
  o = m.Tick(moving);
  CHECK(m.phase() == P::kHold && o.cmd[0] == 0.0f && o.role == MdRole::kA);
  o = m.Tick(Upright(boot + 90000000));
  CHECK(m.phase() == P::kHold && !o.disarm);
  // A WALK run leaves falls to BipedSafety's tilt check (unchanged): the mode machine does not act on them.
  o = m.Tick(OnSide(boot + 90020000));
  CHECK(m.phase() == P::kHold && !o.disarm);
  MdModeInput no_imu = Upright(boot + 90040000);
  no_imu.imu_ok = false;
  o = m.Tick(no_imu);
  CHECK(m.phase() == P::kStopped && o.disarm && m.reason() == MdReason::kSensors);
  CHECK(!m.Start(r, boot + 95000000));  // BOOT: one run per reset
  CHECK(m.Start(Req(MdRunKind::kWalk), boot + 95000000));  // an authenticated WiFi start may run again
}

void BootRetryAndStability() {
  MdModes m;
  MdRunRequest r;
  CHECK(m.Start(r, 0));
  CHECK(!m.Start(r, 1000));  // no restarting the countdown
  MdModeInput bad = Upright(3000000, false);
  bad.preflight_ok = false;
  MdModeOutput o = m.Tick(bad);
  CHECK(m.phase() == P::kIdle && !o.arm && m.reason() == MdReason::kPreflight);
  o = m.Tick(Upright(4000000, false));
  CHECK(m.phase() == P::kIdle && !o.arm);  // becoming ready must not start on its own
  CHECK(m.Start(r, 5000000));
  m.Tick(Upright(7999999, false));
  CHECK(m.phase() == P::kWait);
  o = m.Tick(Upright(8000000, false));
  CHECK(m.phase() == P::kRamp && o.arm);  // explicit retry works without reset
  // Tilted 20 deg at the end of the countdown: refused (the 15 deg start gate).
  MdModes t;
  CHECK(t.Start(r, 0));
  MdModeInput tilt = Upright(3000000, false);
  tilt.g[0] = sinf(20.0f * 0.0174533f);
  tilt.g[2] = -cosf(20.0f * 0.0174533f);
  t.Tick(tilt);
  CHECK(t.phase() == P::kIdle);
  // Moving at the end of the countdown: refused.
  MdModes mv;
  CHECK(mv.Start(r, 0));
  MdModeInput moving = Upright(3000000, false);
  moving.rate = 0.6f;
  mv.Tick(moving);
  CHECK(mv.phase() == P::kIdle);
  // Interrupted stability window, then the stand timeout.
  MdModes s;
  CHECK(s.Start(r, 0));
  s.Tick(Upright(3000000, false));
  s.Armed(3000000);
  s.Tick(Upright(4500000));
  CHECK(s.phase() == P::kStand);
  MdModeInput rock = Upright(7500000);
  rock.rate = 1.0f;
  s.Tick(Upright(7400000));
  s.Tick(rock);
  s.Tick(Upright(7600000));
  s.Tick(Upright(8599999));
  CHECK(s.phase() == P::kStand);
  s.Tick(Upright(8600000));
  CHECK(s.phase() == P::kWalk);
  MdModes never;
  CHECK(never.Start(r, 0));
  never.Tick(Upright(3000000, false));
  never.Armed(3000000);
  never.Tick(Upright(4500000));
  rock.now_us = 14499999;
  never.Tick(rock);
  CHECK(never.phase() == P::kStand);
  rock.now_us = 14500000;
  o = never.Tick(rock);
  CHECK(never.phase() == P::kStopped && o.disarm && never.reason() == MdReason::kStandTimeout);
}

void StopAndFault() {
  MdModes m;
  CHECK(!m.Stop(MdReason::kStopCmd));  // nothing running
  CHECK(m.Start(Req(MdRunKind::kWalk, MdSource::kWifi, 3000), 0));
  CHECK(m.Stop(MdReason::kHostTakeover));  // during the countdown
  MdModeOutput o = m.Tick(Upright(20000, false));
  CHECK(m.phase() == P::kStopped && o.disarm && m.reason() == MdReason::kHostTakeover);
  CHECK(m.TakeChanged());
  CHECK(!m.TakeChanged());
  CHECK(m.Start(Req(MdRunKind::kWalk), 100000));
  m.Tick(Upright(100000, false));
  m.Armed(100000);
  CHECK(m.phase() == P::kRamp);
  o = m.Tick(Upright(120000, false));  // BipedSafety left ARMED (a fault or a DISARM)
  CHECK(m.phase() == P::kStopped && o.disarm && m.reason() == MdReason::kFault);
  // A stop acts on the next tick, whatever the phase.
  CHECK(m.Start(Req(MdRunKind::kWalk), 200000));
  m.Tick(Upright(200000, false));
  m.Armed(200000);
  m.Tick(Upright(1800000));
  CHECK(m.phase() == P::kStand);
  CHECK(m.Stop(MdReason::kStopCmd));
  o = m.Tick(Upright(1820000));
  CHECK(o.disarm && o.role == MdRole::kNone && m.phase() == P::kStopped);
}

void Commands() {
  MdModes m;
  MdRunRequest r = Req(MdRunKind::kWalk);
  r.walk_ms = 0;  // stand only
  r.deadman_ms = 1000;
  CHECK(m.Start(r, 0));
  m.Tick(Upright(0, false));
  m.Armed(0);
  m.Tick(Upright(1500000));
  m.Tick(Upright(1520000));
  CHECK(m.phase() == P::kStand);
  CHECK(!m.Command(0.5f, 0.0f, 1000, 1600000));   // too fast
  CHECK(!m.Command(NAN, 0.0f, 1000, 1600000));
  m.Tick(Upright(4600000));
  CHECK(m.phase() == P::kHold);  // walk_ms 0: stand straight to hold
  CHECK(m.Command(0.1f, 0.2f, 2000, 5000000));
  MdModeOutput o = m.Tick(Upright(5020000));
  CHECK(m.phase() == P::kWalk && o.cmd[0] == 0.1f && fabsf(o.cmd[2] - 0.2f) < 1e-6f);
  o = m.Tick(Upright(5900000));
  CHECK(m.phase() == P::kWalk);
  m.Keepalive(5900000);
  o = m.Tick(Upright(6800000));
  CHECK(m.phase() == P::kWalk);
  o = m.Tick(Upright(6900001));  // > 1 s since the last keepalive
  CHECK(m.phase() == P::kHold && m.reason() == MdReason::kDeadman && o.cmd[0] == 0.0f && !o.disarm);
  CHECK(m.Command(-0.1f, 0.0f, 500, 7000000));
  m.Tick(Upright(7020000));
  o = m.Tick(Upright(7500000));
  CHECK(m.phase() == P::kHold && m.reason() == MdReason::kWalkDone);
  MdRunRequest bad = Req(MdRunKind::kWalk);
  bad.walk_ms = 61000;
  CHECK(!MdModes::Valid(bad));
  bad = Req(MdRunKind::kNone);
  CHECK(!MdModes::Valid(bad));
  CHECK(!m.Start(Req(MdRunKind::kWalk), 8000000));  // already running
}

void Getup() {
  MdModes m;
  // Gate: prone and still. On a side: refused.
  CHECK(m.Start(Req(MdRunKind::kGetup), 0));
  m.Tick(OnSide(0, false));
  CHECK(m.phase() == P::kDone && m.reason() == MdReason::kPreflight);
  CHECK(m.Start(Req(MdRunKind::kGetup), 100000));
  MdModeOutput o = m.Tick(Prone(100000, false));
  CHECK(m.phase() == P::kRamp && o.arm && o.arm_expanded && o.ramp && o.role == MdRole::kB);
  m.Armed(100000);
  o = m.Tick(Prone(1600000));
  CHECK(m.phase() == P::kGetUp && o.role == MdRole::kB && o.reset && o.ramp_done && o.cmd[0] == 0.0f);
  // Upright by tilt but legs folded (crouch): not yet. Then upright for 0.5 s -> A standing, handed over.
  MdModeInput crouch = Upright(1700000);
  crouch.pose_err_b = 0.6f;
  m.Tick(crouch);
  for (uint32_t t = 1720000; t < 2220000; t += 20000) {
    o = m.Tick(Upright(t));
    CHECK(m.phase() == P::kGetUp);
  }
  o = m.Tick(Upright(2220000));
  CHECK(m.phase() == P::kHold && o.role == MdRole::kA && o.handover && m.reason() == MdReason::kUpright);
  // GETUP's A has no tilt check of BipedSafety: a fall stops the run.
  o = m.Tick(OnSide(2240000));
  CHECK(m.phase() == P::kStopped && o.disarm && m.reason() == MdReason::kFall);
  // Timeout: B never gets up within 6 s.
  MdModes t;
  CHECK(t.Start(Req(MdRunKind::kGetup), 0));
  t.Tick(Prone(0, false));
  t.Armed(0);
  t.Tick(Prone(1500000));
  o = Run(t, 1520000, 7500000, [](uint32_t tt) { return Prone(tt); });
  CHECK(t.phase() == P::kGetUp);
  o = t.Tick(Prone(7500000));
  CHECK(t.phase() == P::kStopped && o.disarm && t.reason() == MdReason::kPhaseTimeout);
}

void Toprone() {
  MdModes m;
  CHECK(m.Start(Req(MdRunKind::kToprone), 0));
  m.Tick(Upright(0, false));  // standing: refused
  CHECK(m.phase() == P::kDone && m.reason() == MdReason::kPreflight);
  CHECK(m.Start(Req(MdRunKind::kToprone), 100000));
  MdModeOutput o = m.Tick(OnSide(100000, false));
  CHECK(m.phase() == P::kToProne && o.arm && o.arm_expanded && o.handover && !o.ramp && o.role == MdRole::kC);
  m.Armed(100000);
  // Prone but still rolling: not yet; then 0.3 s prone and still -> done, torque off.
  MdModeInput rolling = Prone(500000);
  rolling.rate = 1.5f;
  m.Tick(rolling);
  for (uint32_t t = 520000; t < 820000; t += 20000) {
    o = m.Tick(Prone(t));
    CHECK(m.phase() == P::kToProne && o.role == MdRole::kC);
  }
  o = m.Tick(Prone(820000));
  CHECK(m.phase() == P::kDone && o.disarm && m.reason() == MdReason::kProne);
  // Timeout.
  CHECK(m.Start(Req(MdRunKind::kToprone), 1000000));
  m.Tick(OnSide(1000000, false));
  m.Armed(1000000);
  Run(m, 1020000, 7000000, [](uint32_t t) { return OnSide(t); });
  CHECK(m.phase() == P::kToProne);
  o = m.Tick(OnSide(7000000));
  CHECK(m.phase() == P::kStopped && m.reason() == MdReason::kPhaseTimeout && o.disarm);
}

void Recover() {
  MdModes m;
  MdRunRequest r = Req(MdRunKind::kRecover);
  r.walk_ms = 2000;
  CHECK(m.Start(r, 0));
  MdModeOutput o = m.Tick(Upright(0, false));
  CHECK(m.phase() == P::kRamp && o.role == MdRole::kA);
  m.Armed(0);
  m.Tick(Upright(1500000));
  m.Tick(Upright(1520000));
  m.Tick(Upright(4520000));
  CHECK(m.phase() == P::kWalk);
  // Falls onto its side: C takes over (handover), no torque off.
  o = m.Tick(OnSide(5000000));
  CHECK(m.phase() == P::kToProne && o.role == MdRole::kC && o.handover && !o.disarm && m.attempts() == 1);
  o = Run(m, 5020000, 5500000, [](uint32_t t) { return OnSide(t); });
  CHECK(o.role == MdRole::kC && !o.handover);
  // Prone and still for 0.3 s: B.
  Run(m, 5500000, 5800000, [](uint32_t t) { return Prone(t); });
  o = m.Tick(Prone(5800000));
  CHECK(m.phase() == P::kGetUp && o.role == MdRole::kB && o.handover);
  Run(m, 5820000, 6320000, [](uint32_t t) { return Upright(t); });
  CHECK(m.phase() == P::kGetUp);
  o = m.Tick(Upright(6320000));
  CHECK(m.phase() == P::kHold && o.role == MdRole::kA && o.handover && o.cmd[0] == 0.0f);
  // Falls face-down: straight to B.
  o = m.Tick(Prone(7000000));
  CHECK(m.phase() == P::kGetUp && o.role == MdRole::kB && m.attempts() == 2);
  // B fails within 6 s, lying on a side then: C again (an attempt).
  Run(m, 7020000, 13000000, [](uint32_t t) { return Prone(t); });
  o = m.Tick(OnSide(13020000));
  CHECK(m.phase() == P::kToProne && o.role == MdRole::kC && m.attempts() == 3);
  Run(m, 13040000, 13360000, [](uint32_t t) { return Prone(t); });
  CHECK(m.phase() == P::kGetUp);
  // ... and once more: the fourth fall ends the run.
  Run(m, 13380000, 19400000, [](uint32_t t) { return Prone(t); });
  CHECK(m.phase() == P::kStopped && m.reason() == MdReason::kAttempts);
  // Starting fallen: prone -> B at once (blend from the measured joints, no ramp), else C.
  MdModes p;
  CHECK(p.Start(Req(MdRunKind::kRecover), 0));
  o = p.Tick(Prone(0, false));
  CHECK(p.phase() == P::kGetUp && o.arm && o.handover && !o.ramp && o.role == MdRole::kB);
  MdModes s;
  CHECK(s.Start(Req(MdRunKind::kRecover), 0));
  o = s.Tick(OnSide(0, false));
  CHECK(s.phase() == P::kToProne && o.arm && o.role == MdRole::kC);
}

void Guards() {
  // Temperature: at once.
  MdModes m;
  CHECK(m.Start(Req(MdRunKind::kToprone), 0));
  m.Tick(OnSide(0, false));
  m.Armed(0);
  MdModeInput hot = OnSide(20000);
  hot.temp_max_c = 65;
  MdModeOutput o = m.Tick(hot);
  CHECK(m.phase() == P::kStopped && o.disarm && m.reason() == MdReason::kGuardTemp);
  // Voltage: below 6.0 V for 1 s (a dip does not stop it).
  CHECK(m.Start(Req(MdRunKind::kToprone), 100000));
  m.Tick(OnSide(100000, false));
  m.Armed(100000);
  MdModeInput low = OnSide(120000);
  low.volt_min_v = 5.8f;
  m.Tick(low);
  m.Tick(OnSide(140000));
  low.now_us = 160000;
  m.Tick(low);
  low.now_us = 1159999;
  m.Tick(low);
  CHECK(m.phase() == P::kToProne);
  low.now_us = 1160000;
  o = m.Tick(low);
  CHECK(m.phase() == P::kStopped && m.reason() == MdReason::kGuardVolt);
  // Unread voltage (0) is not low.
  CHECK(m.Start(Req(MdRunKind::kToprone), 2000000));
  m.Tick(OnSide(2000000, false));
  m.Armed(2000000);
  MdModeInput unread = OnSide(2020000);
  unread.volt_min_v = 0.0f;
  m.Tick(unread);
  unread.now_us = 4000000;
  m.Tick(unread);
  CHECK(m.phase() == P::kToProne);
  // Stall: a joint more than 20 deg off its target for 2 s.
  MdModeInput stuck = OnSide(4020000);
  stuck.track_err_max = 201;
  m.Tick(stuck);
  stuck.now_us = 6019999;
  m.Tick(stuck);
  CHECK(m.phase() == P::kToProne);
  stuck.now_us = 6020000;
  o = m.Tick(stuck);
  CHECK(m.phase() == P::kStopped && m.reason() == MdReason::kGuardStall && o.disarm);
  // The guards also cover B's ramp in GETUP, not A (WALK unchanged).
  MdModes g;
  CHECK(g.Start(Req(MdRunKind::kGetup), 0));
  g.Tick(Prone(0, false));
  g.Armed(0);
  MdModeInput hot_b = Prone(20000);
  hot_b.temp_max_c = 70;
  g.Tick(hot_b);
  CHECK(g.phase() == P::kStopped && g.reason() == MdReason::kGuardTemp);
  MdModes w;
  CHECK(w.Start(Req(MdRunKind::kWalk), 0));
  w.Tick(Upright(0, false));
  w.Armed(0);
  MdModeInput hot_a = Upright(20000);
  hot_a.temp_max_c = 70;
  w.Tick(hot_a);
  CHECK(w.phase() == P::kRamp);
}

void Pose() {
  // POSE: gate as WALK, ramp to A's pose, then that pose (ramp output at alpha 1, no policy) until its time is up.
  MdRunRequest r = Req(MdRunKind::kPose);
  r.walk_ms = 0;
  CHECK(!MdModes::Valid(r));
  r.walk_ms = MdModes::kPoseMaxMs + 1;
  CHECK(!MdModes::Valid(r));
  r.walk_ms = MdModes::kPoseMaxMs;  // longer than a WALK may be
  CHECK(MdModes::Valid(r));
  r.walk_ms = 20000;
  {
    // Its own servo gains: P and D each optional (0 = the compiled one), inside the range, and for POSE only.
    MdRunRequest g = r;
    g.pose_p = 16000;
    CHECK(MdModes::Valid(g));
    g.pose_d = 600;
    CHECK(MdModes::Valid(g));
    g.pose_p = 0;  // D alone
    CHECK(MdModes::Valid(g));
    g.pose_d = MdModes::kPoseDMax + 1;
    CHECK(!MdModes::Valid(g));
    g.pose_d = 0;
    g.pose_p = MdModes::kPosePMin - 1;
    CHECK(!MdModes::Valid(g));
    g.pose_p = MdModes::kPosePMax + 1;
    CHECK(!MdModes::Valid(g));
    g.pose_p = MdModes::kPosePMin;
    CHECK(MdModes::Valid(g));
    g.pose_p = MdModes::kPosePMax;
    CHECK(MdModes::Valid(g));
    const MdRunKind others[] = {MdRunKind::kWalk, MdRunKind::kGetup, MdRunKind::kToprone, MdRunKind::kRecover};
    for (MdRunKind k : others) {
      MdRunRequest w = Req(k);
      CHECK(MdModes::Valid(w));
      w.pose_p = 16000;
      CHECK(!MdModes::Valid(w));
      w.pose_p = 0;
      w.pose_d = 600;
      CHECK(!MdModes::Valid(w));
    }
    MdModes m;
    CHECK(m.Start(g, 0) && m.request().pose_p == MdModes::kPosePMax);  // the request the firmware arms from
  }
  {
    // feet_fwd (2026-12-10): the legs turned about the hips; POSE only, within +-10 deg, finite, not with the rhythm;
    // with its own gains and with the feedback test it goes.
    MdRunRequest f = r;
    f.feet_fwd_deg = 7.5f;
    CHECK(MdModes::Valid(f) && MdModes::PoseFeetValid(f));
    f.feet_fwd_deg = -MdModes::kPoseFeetFwdMaxDeg;
    CHECK(MdModes::Valid(f));
    f.feet_fwd_deg = MdModes::kPoseFeetFwdMaxDeg + 0.1f;
    CHECK(!MdModes::Valid(f) && !MdModes::PoseFeetValid(f));
    f.feet_fwd_deg = NAN;
    CHECK(!MdModes::Valid(f));
    f.feet_fwd_deg = 7.5f;
    f.pose_p = 16000;
    f.pose_d = 600;
    f.fb.kp = 0.3f;
    CHECK(MdModes::Valid(f));
    f.fb = PoseFbParams();
    f.gait.f_mhz = 3000;
    f.gait.push_mm = 2.0f;
    f.gait.lift_mm = 4.0f;
    CHECK(MdModes::PoseGaitValid(f) && !MdModes::PoseFeetValid(f) && !MdModes::Valid(f));
    const MdRunKind others[] = {MdRunKind::kWalk, MdRunKind::kGetup, MdRunKind::kToprone, MdRunKind::kRecover};
    for (MdRunKind k : others) {
      MdRunRequest w = Req(k);
      w.feet_fwd_deg = 3.0f;
      CHECK(!MdModes::Valid(w) && !MdModes::PoseFeetValid(w));
    }
    MdModes m;
    f.gait = PoseGaitParams();
    CHECK(m.Start(f, 0) && m.request().feet_fwd_deg == 7.5f);  // the request the firmware turns the legs by
  }
  {
    // neck_back (2026-12-10): the neck pitch further back; POSE only, within +-28 deg, finite; with feet_fwd, the
    // gains, the feedback test and the rhythm (all of those move the legs only).
    MdRunRequest f = r;
    f.neck_back_deg = 20.0f;
    CHECK(MdModes::Valid(f) && MdModes::PoseNeckValid(f));
    f.neck_back_deg = -MdModes::kPoseNeckBackMaxDeg;
    CHECK(MdModes::Valid(f));
    f.neck_back_deg = MdModes::kPoseNeckBackMaxDeg + 0.1f;
    CHECK(!MdModes::Valid(f) && !MdModes::PoseNeckValid(f));
    f.neck_back_deg = NAN;
    CHECK(!MdModes::Valid(f) && !MdModes::PoseNeckValid(f));
    f.neck_back_deg = 20.0f;
    f.feet_fwd_deg = 3.0f;
    f.pose_p = 16000;
    f.pose_d = 600;
    CHECK(MdModes::Valid(f));
    f.feet_fwd_deg = 0.0f;
    f.gait.f_mhz = 3000;
    f.gait.push_mm = 2.0f;
    f.gait.lift_mm = 4.0f;
    CHECK(MdModes::PoseGaitValid(f) && MdModes::PoseNeckValid(f) && MdModes::Valid(f));
    f.gait = PoseGaitParams();
    const MdRunKind others[] = {MdRunKind::kWalk, MdRunKind::kGetup, MdRunKind::kToprone, MdRunKind::kRecover};
    for (MdRunKind k : others) {
      MdRunRequest w = Req(k);
      w.neck_back_deg = 5.0f;
      CHECK(!MdModes::Valid(w) && !MdModes::PoseNeckValid(w));
    }
    MdModes m;
    CHECK(m.Start(f, 0) && m.request().neck_back_deg == 20.0f);  // the request the firmware turns the neck by
    // Live adjustment (/pose_adjust): only once the POSE runs, within the same limits; a refused one changes nothing.
    CHECK(!m.AdjustPose(10.0f, 2.0f));          // waiting for its start delay: not running yet
    m.Tick(Upright(0, false));
    m.Armed(0);
    m.Tick(Upright(20 * kMs));
    CHECK(m.running() && m.AdjustPose(10.0f, 2.0f));
    CHECK(m.request().neck_back_deg == 10.0f && m.request().feet_fwd_deg == 2.0f);
    CHECK(!m.AdjustPose(MdModes::kPoseNeckBackMaxDeg + 0.1f, 0.0f) && !m.AdjustPose(0.0f, NAN) &&
          !m.AdjustPose(0.0f, MdModes::kPoseFeetFwdMaxDeg + 0.1f));
    CHECK(m.request().neck_back_deg == 10.0f && m.request().feet_fwd_deg == 2.0f);
    CHECK(m.AdjustPose(-MdModes::kPoseNeckBackMaxDeg, -MdModes::kPoseFeetFwdMaxDeg));
    m.Stop(MdReason::kStopCmd);
    m.Tick(Upright(40 * kMs));   // the stop takes effect at the next cycle
    CHECK(!m.running() && !m.AdjustPose(0.0f, 0.0f));
    MdModes w;
    MdRunRequest wr = Req(MdRunKind::kWalk);
    CHECK(w.Start(wr, 0));
    w.Tick(Upright(0, false));
    w.Armed(0);
    w.Tick(Upright(20 * kMs));
    CHECK(w.running() && !w.AdjustPose(5.0f, 0.0f));   // a WALK has no pose to adjust
  }
  {
    // The standing feedback test (pose_fb.h): inside its limits, and for POSE only.
    MdRunRequest f = r;
    f.fb.kp = 0.3f;
    f.fb.pulse_deg = 4.0f;
    f.fb.pulse_ms = 100;
    f.fb.pulse_every_ms = 4000;
    CHECK(MdModes::Valid(f));
    f.fb.kp = PoseFb::kKpMax + 0.1f;
    CHECK(!MdModes::Valid(f));
    f.fb.kp = 0.3f;
    f.fb.pulse_ms = PoseFb::kPulseMaxMs + 1;
    CHECK(!MdModes::Valid(f));
    f.fb.pulse_ms = 100;
    f.fb.pair = PoseFb::kHip;
    f.pose_p = 16000;  // together with its own servo gains
    CHECK(MdModes::Valid(f));
    const MdRunKind others[] = {MdRunKind::kWalk, MdRunKind::kGetup, MdRunKind::kToprone, MdRunKind::kRecover};
    for (MdRunKind k : others) {
      MdRunRequest w = Req(k);
      w.fb.kp = 0.3f;
      CHECK(!MdModes::Valid(w));
      w.fb = PoseFbParams();
      w.fb.pulse_deg = 4.0f;
      w.fb.pulse_ms = 100;
      CHECK(!MdModes::Valid(w));
      w.fb = PoseFbParams();
      w.fb.pair = PoseFb::kHip;  // even a bare pair choice
      CHECK(!MdModes::Valid(w));
    }
    // The run log: a plain POSE's hold and a WALK's final stand are cut short, a feedback POSE is recorded whole.
    CHECK(MdModes::LogCutsHold(r, MdPhase::kPose));
    CHECK(!MdModes::LogCutsHold(f, MdPhase::kPose));
    CHECK(!MdModes::LogCutsHold(f, MdPhase::kRamp) && !MdModes::LogCutsHold(r, MdPhase::kRamp));
    CHECK(MdModes::LogCutsHold(Req(MdRunKind::kWalk), MdPhase::kHold));
    CHECK(!MdModes::LogCutsHold(Req(MdRunKind::kWalk), MdPhase::kWalk));
    CHECK(!MdModes::LogCutsHold(Req(MdRunKind::kGetup), MdPhase::kHold));
    {
      MdRunRequest pulse_only = r;  // the direction check: pulses, no gain
      pulse_only.fb.pulse_deg = -2.0f;
      pulse_only.fb.pulse_ms = 100;
      CHECK(!MdModes::LogCutsHold(pulse_only, MdPhase::kPose));
    }
    MdModes m;
    CHECK(m.Start(f, 0) && m.request().fb.kp == 0.3f && m.request().fb.pair == PoseFb::kHip);
    // The phase the feedback's clock counts from: kPose, entered when the ramp ends.
    m.Tick(Upright(0, false));
    m.Armed(0);
    MdModeOutput o = m.Tick(Upright(MdModes::kRampUs));
    CHECK(m.phase() == P::kPose && o.ramp && o.ramp_alpha == 1.0f && m.phase_age_us(MdModes::kRampUs) == 0);
    o = m.Tick(Upright(MdModes::kRampUs + 20 * kMs));
    CHECK(m.phase() == P::kPose && o.ramp && m.phase_age_us(MdModes::kRampUs + 20 * kMs) == 20 * kMs);
  }
  {
    // The stepping rhythm with foot placement (pose_gait.h): inside its limits, POSE only, never with fb.
    MdRunRequest g = r;
    g.gait.f_mhz = 3000;
    g.gait.push_mm = 2.0f;
    g.gait.lift_mm = 4.0f;
    CHECK(MdModes::Valid(g) && MdModes::PoseGaitValid(g));
    g.gait.kp = 0.3f;
    g.gait.kd = 0.3f;
    g.gait.x_max_mm = 12.0f;
    g.pose_p = 16000;  // together with its own servo gains
    g.pose_d = 600;
    CHECK(MdModes::Valid(g));
    g.gait.lift_mm = PoseGait::kLiftMaxMm + 0.1f;
    CHECK(!MdModes::Valid(g) && !MdModes::PoseGaitValid(g));
    g.gait.lift_mm = 4.0f;
    g.gait.kp = PoseGait::kKMax + 0.1f;
    CHECK(!MdModes::Valid(g));
    g.gait.kp = 0.3f;
    g.gait.x_max_mm = 0.0f;  // gains without a range
    CHECK(!MdModes::Valid(g));
    g.gait.x_max_mm = 12.0f;
    {
      MdRunRequest no_f = g;  // a size without the rhythm itself
      no_f.gait.f_mhz = 0;
      CHECK(!MdModes::Valid(no_f));
    }
    {
      MdRunRequest both = g;  // the rhythm on top of the feedback test: refused
      both.fb.kp = 0.3f;
      CHECK(PoseFb::Valid(both.fb) && !MdModes::Valid(both) && !MdModes::PoseGaitValid(both));
      both.fb = PoseFbParams();
      both.fb.pulse_deg = -2.0f;
      both.fb.pulse_ms = 100;
      CHECK(!MdModes::Valid(both));
    }
    const MdRunKind others[] = {MdRunKind::kWalk, MdRunKind::kGetup, MdRunKind::kToprone, MdRunKind::kRecover};
    for (MdRunKind k : others) {
      MdRunRequest w = Req(k);
      w.gait = g.gait;
      CHECK(!MdModes::Valid(w) && !MdModes::PoseGaitValid(w));
      w.gait = PoseGaitParams();
      w.gait.f_mhz = 3000;  // even the bare frequency
      CHECK(!MdModes::Valid(w));
      w.gait = PoseGaitParams();
      CHECK(MdModes::Valid(w));
    }
    // The run log: a POSE with the rhythm is recorded whole, open loop or not.
    CHECK(!MdModes::LogCutsHold(g, MdPhase::kPose));
    {
      MdRunRequest open = r;
      open.gait.f_mhz = 2500;
      open.gait.lift_mm = 3.0f;
      CHECK(MdModes::Valid(open) && !MdModes::LogCutsHold(open, MdPhase::kPose));
    }
    CHECK(!MdModes::LogCutsHold(g, MdPhase::kRamp));
    MdModes m;
    CHECK(m.Start(g, 0) && m.request().gait.f_mhz == 3000 && m.request().gait.kp == 0.3f &&
          m.request().gait.x_max_mm == 12.0f && !m.request().fb.any());
  }
  {
    MdModes g;  // lying down: refused at the gate, torque never on
    CHECK(g.Start(r, 0));
    MdModeOutput o = g.Tick(Prone(0, false));
    CHECK(g.phase() == P::kDone && g.reason() == MdReason::kPreflight && !o.arm);
  }
  MdModes m;
  CHECK(m.Start(r, 0));
  MdModeOutput o = m.Tick(Upright(0, false));
  CHECK(m.phase() == P::kRamp && o.arm && o.arm_expanded && o.ramp && o.role == MdRole::kA && !o.handover);
  m.Armed(0);
  o = m.Tick(Upright(750000));
  CHECK(o.ramp && fabsf(o.ramp_alpha - 0.5f) < 1e-3f && !o.ramp_done);
  o = m.Tick(Upright(1500000));
  CHECK(m.phase() == P::kPose && o.ramp && o.ramp_alpha == 1.0f && o.ramp_done && o.role == MdRole::kA && !o.reset);
  o = Run(m, 1520000, 21480000, [](uint32_t t) { return Upright(t); });
  CHECK(m.phase() == P::kPose && m.running() && o.ramp && o.ramp_alpha == 1.0f && !o.ramp_done &&
        o.role == MdRole::kA && o.cmd[0] == 0.0f);
  CHECK(!m.Command(0.1f, 0.0f, 1000, 21480000));  // no policy to command
  // Tilted past 45 deg: BipedSafety's tilt fault ends it (as WALK); the machine itself keeps the pose.
  MdModeInput tilted = Upright(21480000);
  tilted.g[0] = 0.8f;
  tilted.g[2] = -0.6f;
  o = m.Tick(tilted);
  CHECK(m.phase() == P::kPose && !o.disarm);
  o = m.Tick(Upright(21500000));
  CHECK(m.phase() == P::kDone && m.reason() == MdReason::kPoseDone && o.disarm && m.role() == MdRole::kNone);
  // Stop and the servo guards.
  MdModes s;
  CHECK(s.Start(r, 0));
  s.Tick(Upright(0, false));
  s.Armed(0);
  s.Tick(Upright(1500000));
  MdModeInput hot = Upright(1520000);
  hot.temp_max_c = MdModes::kGuardTempC;
  o = s.Tick(hot);
  CHECK(s.phase() == P::kStopped && s.reason() == MdReason::kGuardTemp && o.disarm);
  CHECK(s.Start(r, 2000000));
  s.Tick(Upright(2000000, false));
  s.Armed(2000000);
  s.Tick(Upright(3500000));
  CHECK(s.phase() == P::kPose && s.Stop(MdReason::kStopCmd));
  o = s.Tick(Upright(3520000));
  CHECK(s.phase() == P::kStopped && s.reason() == MdReason::kStopCmd && o.disarm);
}

}  // namespace

int main() {
  BootWalkSequence(0);
  BootWalkSequence(0xFFFF0000u);  // micros() wraps during the run
  BootRetryAndStability();
  StopAndFault();
  Commands();
  Getup();
  Toprone();
  Recover();
  Guards();
  Pose();
  printf("md_modes: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
