// Gyro bias from a still second, without blocking the control loop.
//
// imu_euler (firmware/tools) measures the bias once at boot and simply blocks
// until the board is still. The robot cannot: it may be in someone's hands when
// it powers up, and the 50 Hz state stream and the watchdog must keep running.
// So samples are collected in windows of one second; a window whose spread
// stays under the threshold on every axis is taken as "still" and its mean
// becomes the bias, and a window that moved is thrown away and the next one
// starts. Feed it while disarmed only -- a walking robot is never still.
//
// Until the first window is accepted the bias is zero, which the LSM6DSV16X
// leaves at well under 1 deg/s; the walking policy is trained with 0.02 rad/s
// of residual bias, so this is a refinement, not a precondition for ARM.
//
// No Arduino headers: host-tested by scripts/test_firmware_native.sh.

#pragma once

namespace ostr {

class GyroBias {
 public:
  // 240 samples = 1 s at the driver's 240 Hz. The spread threshold is the
  // imu_euler tool's 2 deg/s peak-to-peak.
  explicit GyroBias(int samples = 240, float max_spread_rad_s = 0.0349f)
      : samples_(samples), max_spread_(max_spread_rad_s) {}

  void Start();
  void Stop() { active_ = false; }
  bool active() const { return active_; }

  // One raw gyro sample, rad/s. Returns true when this sample completed a
  // still window: bias() has just been updated and the search has stopped.
  bool Feed(const float gyro_rad_s[3]);

  const float* bias() const { return bias_; }
  bool calibrated() const { return calibrated_; }
  float last_spread() const { return last_spread_; }
  int rejected_windows() const { return rejected_; }

 private:
  void ResetWindow();

  int samples_;
  float max_spread_;
  bool active_ = false;
  bool calibrated_ = false;
  float bias_[3] = {0.0f, 0.0f, 0.0f};
  int count_ = 0;
  float sum_[3] = {0.0f, 0.0f, 0.0f};
  float lo_[3] = {0.0f, 0.0f, 0.0f};
  float hi_[3] = {0.0f, 0.0f, 0.0f};
  float last_spread_ = 0.0f;
  int rejected_ = 0;
};

}  // namespace ostr
