#include <assert.h>
#include <stdio.h>
#include "md_autowalk.h"
#include "md_robot_setup.h"
#include "md_policies.h"
#include "biped_safety.h"

using namespace ostr;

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
  // The BOOT run's sequence is md_modes.h's WALK now: scripts/test_md_modes_native.sh checks its timing.

  // The frozen calibration must match the actual exported weights and safety limits, for every policy built in:
  // each one's default pose inside the drive limits, the setup accepted for A (and, with its id, for B and C).
  MdOnboard md(&MdPolicyNet());
  assert(md.Setup(MdRobotSetup()) == AckCode::kOk);
  BipedSafety safety{BipedSafetyConfig()};
  safety.Begin(0, 1);
  const auto limits = MdRobotLimits();
  assert(safety.OnLimits(limits) == AckCode::kOk);
  int roles = 0;
  for (uint8_t r = 1; r <= 3; ++r) {
    const MdNet* net = MdOnboardNet(r);
    if (net == nullptr) continue;
    ++roles;
    MdOnboard m(net);
    BipedPolicySetupFrame s = MdRobotSetup();
    s.policy_id = net->policy_id;
    assert(m.Setup(s) == AckCode::kOk);
    float zero[kMdJoints] = {};
    uint16_t target[kBipedSlots] = {};
    m.Targets(zero, target);
    for (size_t j = 0; j < kBipedSlots; ++j) {
      if (limits.drive_mask & (1u << j)) assert(target[j] >= limits.lo[j] && target[j] <= limits.hi[j]);
    }
    assert(net->action_scale == MdPolicyNet().action_scale);
  }
  // The gains every board run arms with are policy A's own (its meta, firmware/onboard/md_policies.json):
  // scripts/test_md_autowalk_native.sh passes that P as EXPECT_P. P 8000, or P 16000 since 2026-12-08 (the first
  // policy trained on the P 16000 plant); D 600 and no acceleration profile in both.
#ifndef EXPECT_P
#define EXPECT_P 8000
#endif
  const auto gains = MdRobotGains();
  assert(EXPECT_P == 8000 || EXPECT_P == 16000);
  assert(gains.p == EXPECT_P && gains.d == 600 && gains.acc == 0 && gains.dec == 0);
  printf("autowalk: BOOT debounce/release, wrap; compiled calibration vs %d policies PASS\n", roles);
}
