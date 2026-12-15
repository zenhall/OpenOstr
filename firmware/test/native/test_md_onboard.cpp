// Native parity test of the on-board policy (firmware/src/md_onboard.*): the C++ observation, network and targets
// against the Python reference, from vectors.txt written by scripts/md_onboard_vectors.py, with that run's
// md_policies.h (A, and B and C when given) on the include path. Run with scripts/test_md_onboard_native.sh.
//
//   ROLE:  another policy takes over (set_net + Handover), as the recovery mode does: its own default pose and last
//          action, the joint speed continuing.
//
//   SETUP: BIPED_POLICY_SETUP is accepted, and refused for another policy id or a bad calibration.
//   STEP:  raw counts / chip gyro / chip gravity / dt / command in -> MdController's observation, the board net's
//          action and the target counts out, as scripts/run_md.py computes them on the Mac.
//   OBS:   recorded robot observations through the net alone.
// Prints the largest differences, in degrees of joint target, from the Python reference of the same quantized net
// (this code's arithmetic) and from the float policy (the quantization).

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <chrono>
#include <vector>

#include "md_onboard.h"
#include "md_policies.h"

using namespace ostr;

namespace {

int g_checks = 0;
int g_failures = 0;

void Check(bool ok, const char* what, int line_no) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    if (g_failures <= 20) printf("FAIL  %s (vectors line %d)\n", what, line_no);
  }
}

constexpr float kRadToDeg = 57.29577951f;

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s vectors.txt\n", argv[0]);
    return 2;
  }
  FILE* f = fopen(argv[1], "r");
  if (f == nullptr) {
    perror(argv[1]);
    return 2;
  }
  // The board copies the weights into RAM when it can: run the copies, they must give the same numbers. One
  // buffer per role here; the board reuses one internal buffer and copies at each hand-over (same bytes).
  std::vector<uint8_t> ram[4];
  MdNet ram_net[4];
  for (uint8_t r = 1; r <= 3; ++r) {
    const MdNet* net = MdOnboardNet(r);
    if (net == nullptr) continue;
    ram[r].resize(MdNetBytes(*net) + 4);
    uint8_t* aligned = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(ram[r].data()) + 3u) & ~uintptr_t{3});
    MdNetToRam(*net, aligned, &ram_net[r]);
    printf("role %u: weights %zu bytes, policy id 0x%08X\n", r, MdNetBytes(*net), net->policy_id);
  }
  const MdNet& flash_net = MdPolicyNet();
  MdOnboard md(&ram_net[1]);
  int handovers = 0;

  char tag[16];
  int line_no = 0;
  int steps = 0, recorded = 0;
  float obs_err = 0.0f, act_err = 0.0f, quant_err = 0.0f, rec_err = 0.0f, rec_quant = 0.0f;
  int target_off = 0;
  double infer_s = 0.0;
  int infers = 0;
  while (fscanf(f, "%15s", tag) == 1) {
    ++line_no;
    if (strcmp(tag, "SETUP") == 0) {
      BipedPolicySetupFrame s;
      unsigned long id = 0;
      int sign[kMdJoints], slot[kMdJoints];
      if (fscanf(f, "%lu %f", &id, &s.counts_per_rad) != 2) return 2;
      s.policy_id = static_cast<uint32_t>(id);
      for (size_t j = 0; j < kMdJoints; ++j) fscanf(f, "%f", &s.zero[j]);
      for (size_t j = 0; j < kMdJoints; ++j) fscanf(f, "%d", &sign[j]);
      for (size_t j = 0; j < kMdJoints; ++j) fscanf(f, "%d", &slot[j]);
      for (int k = 0; k < 9; ++k) fscanf(f, "%f", &s.mount[k]);
      for (size_t j = 0; j < kMdJoints; ++j) {
        s.sign[j] = static_cast<int8_t>(sign[j]);
        s.slot[j] = static_cast<uint8_t>(slot[j]);
      }
      BipedPolicySetupFrame bad = s;
      bad.policy_id ^= 1u;
      Check(md.Setup(bad) == AckCode::kBadPolicy, "another policy id is refused", line_no);
      bad = s;
      bad.sign[3] = 0;
      Check(md.Setup(bad) == AckCode::kBadPolicy, "sign 0 is refused", line_no);
      bad = s;
      bad.slot[4] = bad.slot[5];
      Check(md.Setup(bad) == AckCode::kBadPolicy, "a slot used twice is refused", line_no);
      bad = s;
      bad.mount[0] *= 2.0f;
      Check(md.Setup(bad) == AckCode::kBadPolicy, "a mount that is no rotation is refused", line_no);
      Check(!md.have_setup(), "no setup after refusals", line_no);
      Check(md.Setup(s) == AckCode::kOk, "the setup is accepted", line_no);
    } else if (strcmp(tag, "ROLE") == 0) {
      unsigned r = 0;
      if (fscanf(f, "%u", &r) != 1 || r < 1 || r > 3 || MdOnboardNet(static_cast<uint8_t>(r)) == nullptr) return 2;
      md.set_net(&ram_net[r]);
      md.Handover();
      ++handovers;
    } else if (strcmp(tag, "STEP") == 0) {
      int reset = 0;
      unsigned counts_in[kBipedSlots];
      uint16_t counts[kBipedSlots];
      float gyro[3], grav[3], dt, cmd[3], want_obs[kMdObs], want_act[kMdJoints], float_act[kMdJoints];
      int want_target[kMdJoints];
      fscanf(f, "%d", &reset);
      for (size_t j = 0; j < kBipedSlots; ++j) {
        fscanf(f, "%u", &counts_in[j]);
        counts[j] = static_cast<uint16_t>(counts_in[j]);
      }
      for (int k = 0; k < 3; ++k) fscanf(f, "%f", &gyro[k]);
      for (int k = 0; k < 3; ++k) fscanf(f, "%f", &grav[k]);
      fscanf(f, "%f", &dt);
      for (int k = 0; k < 3; ++k) fscanf(f, "%f", &cmd[k]);
      for (size_t k = 0; k < kMdObs; ++k) fscanf(f, "%f", &want_obs[k]);
      for (size_t j = 0; j < kMdJoints; ++j) fscanf(f, "%f", &want_act[j]);
      for (size_t j = 0; j < kMdJoints; ++j) fscanf(f, "%f", &float_act[j]);
      for (size_t j = 0; j < kMdJoints; ++j) fscanf(f, "%d", &want_target[j]);
      if (reset) md.Reset(counts);
      float obs[kMdObs], act[kMdJoints];
      md.Observe(counts, gyro, grav, dt, cmd, obs);
      for (size_t k = 0; k < kMdObs; ++k) {
        // Joint speed is a difference of angles over 20 ms: float32 angles give ~1e-4 rad/s.
        const float tol = (k >= 6 + kMdJoints && k < 6 + 2 * kMdJoints) ? 2e-3f : 2e-5f;
        const float e = fabsf(obs[k] - want_obs[k]);
        if (k < 6 + kMdJoints || k >= 6 + 2 * kMdJoints) obs_err = fmaxf(obs_err, e);
        Check(e <= tol, "observation matches MdController.observation", line_no);
      }
      const auto t0 = std::chrono::steady_clock::now();
      md.Act(obs, act);
      infer_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      ++infers;
      uint16_t target[kBipedSlots] = {};
      md.Targets(act, target);
      const uint8_t* slots = md.setup().slot;
      for (size_t j = 0; j < kMdJoints; ++j) {
        act_err = fmaxf(act_err, fabsf(act[j] - want_act[j]));
        quant_err = fmaxf(quant_err, fabsf(act[j] - float_act[j]));
        Check(fabsf(act[j] - want_act[j]) < 1e-4f, "action matches the Python reference net", line_no);
        const int off = abs(static_cast<int>(target[slots[j]]) - want_target[j]);
        if (off > 0) ++target_off;
        Check(off <= 1, "target counts match JointMap.counts_from_q", line_no);
      }
      ++steps;
    } else if (strcmp(tag, "OBS") == 0) {
      float obs[kMdObs], want_act[kMdJoints], float_act[kMdJoints], act[kMdJoints];
      unsigned role = 0;
      if (fscanf(f, "%u", &role) != 1 || role < 1 || role > 3 || MdOnboardNet(static_cast<uint8_t>(role)) == nullptr) {
        return 2;
      }
      const MdNet& rnet = ram_net[role];
      const MdNet& fnet = *MdOnboardNet(static_cast<uint8_t>(role));
      for (size_t k = 0; k < kMdObs; ++k) fscanf(f, "%f", &obs[k]);
      for (size_t j = 0; j < kMdJoints; ++j) fscanf(f, "%f", &want_act[j]);
      for (size_t j = 0; j < kMdJoints; ++j) fscanf(f, "%f", &float_act[j]);
      MdForward(rnet, obs, act);
      float flash_act[kMdJoints];
      MdForward(fnet, obs, flash_act);
      for (size_t j = 0; j < kMdJoints; ++j) {
        rec_err = fmaxf(rec_err, fabsf(act[j] - want_act[j]));
        rec_quant = fmaxf(rec_quant, fabsf(act[j] - float_act[j]));
        Check(fabsf(act[j] - want_act[j]) < 1e-4f, "recorded observation: action matches the reference", line_no);
        Check(act[j] == flash_act[j], "RAM copy computes the same as the flash weights", line_no);
      }
      ++recorded;
    } else {
      printf("unknown line '%s' at %d\n", tag, line_no);
      return 2;
    }
  }
  fclose(f);
  Check(steps > 0 && recorded > 0, "vectors had steps and recorded observations", line_no);
  printf("policy switches %d (first policy included); A id 0x%08X\n", handovers, flash_net.policy_id);
  printf("steps %d: observation max error %.2g (angles, gravity, rates, actions), action vs reference %.3g deg,"
         " targets off by one count %d times\n", steps, obs_err, act_err * kRadToDeg, target_off);
  printf("recorded %d: action vs reference %.3g deg\n", recorded, rec_err * kRadToDeg);
  printf("quantization (vs float policy): steps %.3f deg, recorded %.3f deg max\n", quant_err * kRadToDeg,
         rec_quant * kRadToDeg);
  printf("host forward pass %.1f us mean\n", 1e6 * infer_s / (infers > 0 ? infers : 1));
  printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
