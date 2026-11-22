#include "gyro_bias.h"

namespace ostr {

void GyroBias::Start() {
  active_ = true;
  rejected_ = 0;
  ResetWindow();
}

void GyroBias::ResetWindow() {
  count_ = 0;
  for (int k = 0; k < 3; ++k) {
    sum_[k] = 0.0f;
    lo_[k] = 1e9f;
    hi_[k] = -1e9f;
  }
}

bool GyroBias::Feed(const float gyro_rad_s[3]) {
  if (!active_) return false;
  for (int k = 0; k < 3; ++k) {
    const float g = gyro_rad_s[k];
    sum_[k] += g;
    if (g < lo_[k]) lo_[k] = g;
    if (g > hi_[k]) hi_[k] = g;
  }
  if (++count_ < samples_) return false;

  float spread = 0.0f;
  for (int k = 0; k < 3; ++k) {
    const float s = hi_[k] - lo_[k];
    if (s > spread) spread = s;
  }
  last_spread_ = spread;
  if (spread > max_spread_) {
    ++rejected_;
    ResetWindow();
    return false;
  }
  for (int k = 0; k < 3; ++k) bias_[k] = sum_[k] / static_cast<float>(count_);
  calibrated_ = true;
  active_ = false;
  return true;
}

}  // namespace ostr
