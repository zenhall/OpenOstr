#include "md_onboard.h"

#include <math.h>
#include <string.h>

#include "em3.h"

// The Arduino build compiles with -Os; the forward pass is the one hot loop in the firmware.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O2")
#endif

namespace ostr {
namespace {

constexpr float kCountsPerTurn = 3600.0f;  // ostrbot/servo_setup.py EM3.counts: the wrap of q_from_counts

inline float Elu(float x) { return x > 0.0f ? x : expm1f(x); }

void LayerF16(const MdLayer& l, const float* x, float* y) {
  const uint16_t* w = static_cast<const uint16_t*>(l.w);
  for (int r = 0; r < l.out; ++r) {
    const uint16_t* row = w + static_cast<size_t>(r) * l.in;
    float acc0 = 0.0f, acc1 = 0.0f;
    int c = 0;
    for (; c + 1 < l.in; c += 2) {
      acc0 += HalfToFloat(row[c]) * x[c];
      acc1 += HalfToFloat(row[c + 1]) * x[c + 1];
    }
    for (; c < l.in; ++c) acc0 += HalfToFloat(row[c]) * x[c];
    y[r] = acc0 + acc1 + l.b[r];
  }
}

void LayerI8(const MdLayer& l, const float* x, float* y) {
  const int8_t* w = static_cast<const int8_t*>(l.w);
  for (int r = 0; r < l.out; ++r) {
    const int8_t* row = w + static_cast<size_t>(r) * l.in;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int c = 0;
    for (; c + 3 < l.in; c += 4) {
      acc0 += static_cast<float>(row[c]) * x[c];
      acc1 += static_cast<float>(row[c + 1]) * x[c + 1];
      acc2 += static_cast<float>(row[c + 2]) * x[c + 2];
      acc3 += static_cast<float>(row[c + 3]) * x[c + 3];
    }
    for (; c < l.in; ++c) acc0 += static_cast<float>(row[c]) * x[c];
    y[r] = l.scale[r] * ((acc0 + acc1) + (acc2 + acc3)) + l.b[r];
  }
}

size_t WeightBytes(const MdLayer& l) {
  return static_cast<size_t>(l.in) * l.out * (l.kind == MdLayerKind::kF16 ? 2 : 1);
}

size_t Align4(size_t n) { return (n + 3u) & ~static_cast<size_t>(3u); }

}  // namespace

void MdForward(const MdNet& net, const float obs[kMdObs], float action[kMdJoints]) {
  static float a[kMdMaxWidth];
  static float b[kMdMaxWidth];
  const float* x = obs;
  for (size_t i = 0; i < kMdLayers; ++i) {
    const MdLayer& l = net.layers[i];
    float* y = (i == kMdLayers - 1) ? action : ((i % 2 == 0) ? a : b);
    if (l.kind == MdLayerKind::kF16) {
      LayerF16(l, x, y);
    } else {
      LayerI8(l, x, y);
    }
    if (i < kMdLayers - 1) {
      for (int r = 0; r < l.out; ++r) y[r] = Elu(y[r]);
    }
    x = y;
  }
}

size_t MdNetBytesMasked(const MdNet& net, uint8_t mask) {
  size_t n = 0;
  for (size_t i = 0; i < kMdLayers; ++i) {
    if (!((mask >> i) & 1u)) continue;
    const MdLayer& l = net.layers[i];
    n += Align4(WeightBytes(l)) + 4u * l.out;
    if (l.scale != nullptr) n += 4u * l.out;
  }
  return n;
}

size_t MdNetBytes(const MdNet& net) { return MdNetBytesMasked(net, 0x0F); }

void MdNetPlace(const MdNet& src, uint8_t* buf, uint8_t mask, MdNet* dst) {
  *dst = src;
  uint8_t* p = buf;
  for (size_t i = 0; i < kMdLayers; ++i) {
    if (!((mask >> i) & 1u)) continue;
    const MdLayer& l = src.layers[i];
    MdLayer& d = dst->layers[i];
    const size_t wb = WeightBytes(l);
    memcpy(p, l.w, wb);
    d.w = p;
    p += Align4(wb);
    memcpy(p, l.b, 4u * l.out);
    d.b = reinterpret_cast<const float*>(p);
    p += 4u * l.out;
    if (l.scale != nullptr) {
      memcpy(p, l.scale, 4u * l.out);
      d.scale = reinterpret_cast<const float*>(p);
      p += 4u * l.out;
    }
  }
}

void MdNetToRam(const MdNet& src, uint8_t* buf, MdNet* dst) { MdNetPlace(src, buf, 0x0F, dst); }

AckCode MdOnboard::Setup(const BipedPolicySetupFrame& s) {
  if (s.policy_id != net_->policy_id) return AckCode::kBadPolicy;
  if (!(s.counts_per_rad > 0.0f) || !isfinite(s.counts_per_rad)) return AckCode::kBadPolicy;
  uint16_t used = 0;
  for (size_t j = 0; j < kMdJoints; ++j) {
    if (s.sign[j] != 1 && s.sign[j] != -1) return AckCode::kBadPolicy;
    if (s.slot[j] >= kBipedSlots || ((used >> s.slot[j]) & 1u)) return AckCode::kBadPolicy;
    used = static_cast<uint16_t>(used | (1u << s.slot[j]));
    if (!isfinite(s.zero[j]) || s.zero[j] < 0.0f || s.zero[j] > em3::kCountMax) return AckCode::kBadPolicy;
  }
  // Rows of a rotation: unit length, orthogonal.
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      float dot = 0.0f;
      for (int k = 0; k < 3; ++k) dot += s.mount[3 * r + k] * s.mount[3 * c + k];
      if (!isfinite(dot) || fabsf(dot - (r == c ? 1.0f : 0.0f)) > 1e-2f) return AckCode::kBadPolicy;
    }
  }
  setup_ = s;
  have_setup_ = true;
  have_prev_ = false;
  return AckCode::kOk;
}

void MdOnboard::JointAngles(const uint16_t counts[kBipedSlots], float q[kMdJoints]) const {
  for (size_t j = 0; j < kMdJoints; ++j) {
    float d = static_cast<float>(counts[setup_.slot[j]]) - setup_.zero[j];
    d -= kCountsPerTurn * floorf(d / kCountsPerTurn);  // Python's % : 0 <= d < 3600
    if (d > kCountsPerTurn * 0.5f) d -= kCountsPerTurn;
    q[j] = static_cast<float>(setup_.sign[j]) * d / setup_.counts_per_rad;
  }
}

void MdOnboard::Reset(const uint16_t counts[kBipedSlots]) {
  JointAngles(counts, q_prev_);
  have_prev_ = true;
  for (size_t j = 0; j < kMdJoints; ++j) last_action_[j] = 0.0f;
}

void MdOnboard::Observe(const uint16_t counts[kBipedSlots], const float gyro_chip[3], const float gravity_chip[3],
                        float dt_s, const float cmd[3], float obs[kMdObs]) {
  const float* R = setup_.mount;
  float g[3];
  for (int r = 0; r < 3; ++r) {
    obs[r] = R[3 * r] * gyro_chip[0] + R[3 * r + 1] * gyro_chip[1] + R[3 * r + 2] * gyro_chip[2];
    g[r] = R[3 * r] * gravity_chip[0] + R[3 * r + 1] * gravity_chip[1] + R[3 * r + 2] * gravity_chip[2];
  }
  const float n = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
  if (n > 0.0f) {
    for (int r = 0; r < 3; ++r) obs[3 + r] = g[r] / n;
  } else {
    obs[3] = obs[4] = 0.0f;
    obs[5] = -1.0f;
  }
  float q[kMdJoints];
  JointAngles(counts, q);
  const bool speed = have_prev_ && dt_s > 0.0f;
  for (size_t j = 0; j < kMdJoints; ++j) {
    obs[6 + j] = q[j] - net_->default_pose[j];
    obs[6 + kMdJoints + j] = speed ? (q[j] - q_prev_[j]) / dt_s : 0.0f;
    obs[6 + 2 * kMdJoints + j] = last_action_[j];
    q_prev_[j] = q[j];
  }
  have_prev_ = true;
  for (int k = 0; k < 3; ++k) obs[6 + 3 * kMdJoints + k] = cmd[k];
}

void MdOnboard::Act(const float obs[kMdObs], float action[kMdJoints]) {
  MdForward(*net_, obs, action);
  for (size_t j = 0; j < kMdJoints; ++j) last_action_[j] = action[j];
}

void MdOnboard::Targets(const float action[kMdJoints], uint16_t target[kBipedSlots]) const {
  for (size_t j = 0; j < kMdJoints; ++j) {
    const float q = net_->default_pose[j] + net_->action_scale * action[j];
    float c = setup_.zero[j] + static_cast<float>(setup_.sign[j]) * q * setup_.counts_per_rad;
    if (!isfinite(c)) c = setup_.zero[j];
    long counts = lroundf(c);
    if (counts < 0) counts = 0;
    if (counts > em3::kCountMax) counts = em3::kCountMax;
    target[setup_.slot[j]] = static_cast<uint16_t>(counts);
  }
}

}  // namespace ostr
