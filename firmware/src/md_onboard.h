// The md walking policy on the ESP32-S3 (env biped_onboard): ostrbot/md_policy.py's MdController in C++.
//
// Every 20 ms, from the sweep's servo counts and the IMU: the 42-value observation (trunk rate 3, gravity in the
// trunk 3, q - default 11, joint speed 11 as the difference of the last two encoder readings over their time step,
// last action 11, command vx vy wz 3), the MLP 42 -> 512 -> 256 -> 128 -> 11 (ELU), and the joint targets
// default + action_scale * action, in servo counts per slot. What goes out is an ordinary BipedActionFrame through
// BipedSafety (limits, rate limit, tilt, timeout): nothing here bypasses it.
//
// The weights come from scripts/export_md_onboard.py (ostrbot/md_onboard.py has the format and the reasons): fp16
// for layers 0, 2, 3 (layer 0 with the observation normalizer folded in), int8 with a float scale per output row for
// layer 1. The calibration the Mac keeps (servo zero/sign/slot, counts per radian, IMU mount) arrives per session in
// BIPED_POLICY_SETUP, so re-calibrating needs no reflash; a different policy does.
//
// Pure logic, no Arduino: host-tested by scripts/test_md_onboard_native.sh against the Python reference.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "protocol.h"

namespace ostr {

enum class MdLayerKind : uint8_t { kF16 = 0, kI8 = 1 };

struct MdLayer {
  MdLayerKind kind;
  uint16_t in;
  uint16_t out;
  const void* w;       // kF16: uint16_t fp16 bits [out][in]; kI8: int8_t [out][in]
  const float* scale;  // kI8: per output row; kF16: null
  const float* b;      // [out]
};

constexpr size_t kMdLayers = 4;
constexpr size_t kMdMaxWidth = 512;

struct MdNet {
  MdLayer layers[kMdLayers];
  uint32_t policy_id;  // sha256[:4] of the policy_N.npz it came from (ostrbot/md_onboard.py policy_id)
  float default_pose[kMdJoints];
  float action_scale;
};

// fp16 bits -> float: normals and zero (the exporter flushes subnormals; no inf/NaN in weights).
inline float HalfToFloat(uint16_t h) {
  const uint32_t em = h & 0x7FFFu;
  const uint32_t bits = ((static_cast<uint32_t>(h) & 0x8000u) << 16) | (em != 0 ? (em << 13) + 0x38000000u : 0u);
  float f;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
}

// The forward pass alone. `net`'s weight pointers may point into flash or RAM.
void MdForward(const MdNet& net, const float obs[kMdObs], float action[kMdJoints]);

// Bytes of weights, scales and biases: what MdNetToRam copies.
size_t MdNetBytes(const MdNet& net);

// Copies every weight array of `src` into `buf` (MdNetBytes(src) bytes, 4-byte aligned) and points `dst` at the
// copies. Run from internal RAM, the forward pass does not wait on the flash cache.
void MdNetToRam(const MdNet& src, uint8_t* buf, MdNet* dst);

// The same for the layers in `mask` (bit i: layer i) only; the others keep pointing where `src`'s do. Bytes:
// MdNetBytesMasked. 2026-12-01: WiFi needs internal RAM, so the board keeps only the layers that gain most there.
size_t MdNetBytesMasked(const MdNet& net, uint8_t mask);
void MdNetPlace(const MdNet& src, uint8_t* buf, uint8_t mask, MdNet* dst);

class MdOnboard {
 public:
  explicit MdOnboard(const MdNet* net) : net_(net) {}

  void set_net(const MdNet* net) { net_ = net; }
  const MdNet& net() const { return *net_; }

  // kOk, or kBadPolicy: another policy, a sign not +-1, a slot out of range or used twice, counts per radian not
  // positive, a mount that is not a rotation.
  AckCode Setup(const BipedPolicySetupFrame& setup);
  void ClearSetup() { have_setup_ = false; }
  bool have_setup() const { return have_setup_; }
  const BipedPolicySetupFrame& setup() const { return setup_; }

  // A run starts: last action 0, joint speed from here (MdController.reset).
  void Reset(const uint16_t counts[kBipedSlots]);
  // Another policy takes over (md_modes.h, runs/diag_1130_v16/chain.py): set_net() to it, then this: its own last
  // action starts at 0, the joint speed keeps its previous reading (the chain's comes from the simulator, continuous).
  void Handover() {
    for (size_t j = 0; j < kMdJoints; ++j) last_action_[j] = 0.0f;
  }

  // Joint angles (rad, policy order) from slot counts: sign * wrapped(counts - zero) / counts_per_rad.
  void JointAngles(const uint16_t counts[kBipedSlots], float q[kMdJoints]) const;

  // MdController.observation: also takes `q` as the next step's previous reading. dt_s <= 0: joint speed 0.
  // gyro_chip in rad/s and gravity_chip (any length) in the IMU chip's axes; cmd = vx, vy, wz.
  void Observe(const uint16_t counts[kBipedSlots], const float gyro_chip[3], const float gravity_chip[3],
               float dt_s, const float cmd[3], float obs[kMdObs]);

  // The network, then last action = action (MdController.step).
  void Act(const float obs[kMdObs], float action[kMdJoints]);

  // default + action_scale * action, in counts, into the policy joints' slots of `target` (others untouched).
  void Targets(const float action[kMdJoints], uint16_t target[kBipedSlots]) const;

 private:
  const MdNet* net_;
  BipedPolicySetupFrame setup_;
  bool have_setup_ = false;
  bool have_prev_ = false;
  float q_prev_[kMdJoints] = {};
  float last_action_[kMdJoints] = {};
};

}  // namespace ostr
