#include <assert.h>
#include <stdio.h>
#include "md_autowalk.h"
#include "md_robot_setup.h"
#include "md_policy_weights.h"
#include "biped_safety.h"

using namespace ostr;
using Phase = MdAutoWalk::Phase;

void Sequence(uint32_t boot) {
  MdAutoWalk run;
  run.Begin(boot);
  assert(run.Press(boot));
  run.Tick(boot + 2999999, true, true);
  assert(run.phase() == Phase::kWait);
  run.Tick(boot + 3000000, true, true);
  assert(run.phase() == Phase::kRamp);
  run.Armed(boot + 3100000);
  assert(run.ramp(boot + 3100000) == 0);
  run.Tick(boot + 4599999, true, true);
  assert(run.phase() == Phase::kRamp);
  run.Tick(boot + 4600000, true, true);
  assert(run.phase() == Phase::kStand && run.vx() == 0);
  run.Tick(boot + 4620000, true, true);
  run.Tick(boot + 7599999, true, true);
  assert(run.phase() == Phase::kStand);
  run.Tick(boot + 7600000, true, true);
  assert(run.phase() == Phase::kWalk && run.vx() == 0.15f);
  run.Tick(boot + 12599999, true, false);
  assert(run.phase() == Phase::kWalk);
  run.Tick(boot + 12600000, true, false);
  assert(run.phase() == Phase::kHold && run.vx() == 0);
  run.Tick(boot + 90000000, true, true);
  assert(run.phase() == Phase::kHold);
  run.Tick(boot + 90020000, false, true);
  assert(run.phase() == Phase::kStopped);
  run.Tick(boot + 95000000, true, true);
  assert(run.phase() == Phase::kStopped);  // sensor recovery cannot restart
}

void Button(uint32_t boot) {
  MdBootButton button;
  button.Begin(boot, true);  // BOOT still held after flashing
  assert(!button.Poll(boot + 1000000, true));
  assert(!button.Poll(boot + 1100000, false));
  assert(!button.Poll(boot + 1149999, false));
  assert(!button.Poll(boot + 1150000, false));  // release arms the button, does not start
  assert(!button.Poll(boot + 1200000, true));
  assert(!button.Poll(boot + 1210000, false));  // contact bounce
  assert(!button.Poll(boot + 1220000, true));
  assert(!button.Poll(boot + 1269999, true));
  assert(button.Poll(boot + 1270000, true));
  assert(!button.Poll(boot + 1300000, true));  // held button fires once
  assert(!button.Poll(boot + 2000000, true));

  button.Begin(boot, false);  // ordinary power-on with BOOT released
  assert(!button.Poll(boot + 50000, false));
  assert(!button.Poll(boot + 100000, true));
  assert(button.Poll(boot + 150000, true));
}

int main() {
  Button(0);
  Button(0xFFFF0000u);
  MdAutoWalk idle;
  idle.Begin(0);
  idle.Tick(3000000, true, true);
  idle.Tick(60000000, true, true);
  assert(idle.phase() == Phase::kIdle && !idle.running());
  assert(idle.Press(60000000));
  assert(!idle.Press(61000000));  // cannot restart countdown with another press
  idle.Tick(62999999, true, true);
  assert(idle.phase() == Phase::kWait);
  idle.Tick(63000000, true, true);
  assert(idle.phase() == Phase::kRamp);
  idle.Stop();
  assert(!idle.Press(64000000));

  Sequence(0);
  Sequence(0xFFFF0000u);  // micros() wraps during countdown
  MdAutoWalk run;
  run.Begin(0);
  assert(run.Press(0));
  run.Tick(3000000, false, true);
  assert(run.phase() == Phase::kIdle);  // calibration not ready: allow another press
  run.Tick(4000000, true, true);
  assert(run.phase() == Phase::kIdle);  // becoming ready must not start automatically
  assert(run.Press(5000000));
  run.Tick(7999999, true, true);
  assert(run.phase() == Phase::kWait);
  run.Tick(8000000, true, true);
  assert(run.phase() == Phase::kRamp);  // explicit retry succeeds without reset
  run.Begin(0);
  assert(run.Press(0));
  run.Stop();  // explicit host takeover/disarm during countdown
  run.Tick(3000000, true, true);
  assert(run.phase() == Phase::kStopped);
  run.Begin(0);
  assert(run.Press(0));
  run.Tick(3000000, true, true);
  run.Tick(4500000, true, false);
  run.Tick(7500000, true, true);
  run.Tick(8000000, true, false);  // interrupted stability window
  run.Tick(8100000, true, true);
  run.Tick(9000000, true, true);
  assert(run.phase() == Phase::kStand);
  run.Tick(9100000, true, true);
  assert(run.phase() == Phase::kWalk);
  run.Begin(0);
  assert(run.Press(0));
  run.Tick(3000000, true, true);
  run.Tick(4500000, true, false);
  run.Tick(14500000, true, false);
  assert(run.phase() == Phase::kStopped);  // never walks without stable stance

  // The frozen calibration must match the actual exported weights and safety limits.
  MdOnboard md(&MdPolicyNet());
  assert(md.Setup(MdRobotSetup()) == AckCode::kOk);
  BipedSafety safety{BipedSafetyConfig()};
  safety.Begin(0, 1);
  const auto limits = MdRobotLimits();
  assert(safety.OnLimits(limits) == AckCode::kOk);
  float zero[kMdJoints] = {};
  uint16_t target[kBipedSlots] = {};
  md.Targets(zero, target);
  for (size_t j = 0; j < kBipedSlots; ++j) {
    if (limits.drive_mask & (1u << j)) assert(target[j] >= limits.lo[j] && target[j] <= limits.hi[j]);
  }
  const auto gains = MdRobotGains();
  assert(gains.p == 8000 && gains.d == 600 && gains.acc == 0 && gains.dec == 0);
  puts("autowalk: BOOT debounce/release, idle, sequence, wrap, cancellation, stability, calibration PASS");
}
