#include "mahony.h"

#include <math.h>

namespace ostr {
namespace {
void Normalize(float q[4]) {
  const float n = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (n <= 0.0f) {
    q[0] = 1.0f;
    q[1] = q[2] = q[3] = 0.0f;
    return;
  }
  for (int i = 0; i < 4; ++i) q[i] /= n;
}
}  // namespace

void Mahony::InitFromAccel(const float accel_g[3]) {
  const float ax = accel_g[0], ay = accel_g[1], az = accel_g[2];
  // At rest the accelerometer reads +1 g along world-up, expressed in chip
  // axes: (-sin p, sin r cos p, cos r cos p) for Z-Y-X angles.
  const float roll = atan2f(ay, az);
  const float pitch = atan2f(-ax, sqrtf(ay * ay + az * az));
  const float cr = cosf(roll * 0.5f), sr = sinf(roll * 0.5f);
  const float cp = cosf(pitch * 0.5f), sp = sinf(pitch * 0.5f);
  q_[0] = cr * cp;
  q_[1] = sr * cp;
  q_[2] = cr * sp;
  q_[3] = -sr * sp;
  Normalize(q_);
}

void Mahony::Update(const float gyro_rad_s[3], const float accel_g[3], float dt_s) {
  float gx = gyro_rad_s[0], gy = gyro_rad_s[1], gz = gyro_rad_s[2];
  const float w = q_[0], x = q_[1], y = q_[2], z = q_[3];

  const float an = sqrtf(accel_g[0] * accel_g[0] + accel_g[1] * accel_g[1] +
                         accel_g[2] * accel_g[2]);
  last_accel_used_ = fabsf(an - 1.0f) < accel_gate_g_;
  if (last_accel_used_) {
    const float ax = accel_g[0] / an, ay = accel_g[1] / an, az = accel_g[2] / an;
    // World-up as the current estimate sees it, in chip axes (R^T * z).
    const float vx = 2.0f * (x * z - w * y);
    const float vy = 2.0f * (w * x + y * z);
    const float vz = w * w - x * x - y * y + z * z;
    // Rotation that would carry the estimate onto the measurement.
    gx += kp_ * (ay * vz - az * vy);
    gy += kp_ * (az * vx - ax * vz);
    gz += kp_ * (ax * vy - ay * vx);
  }

  // q_dot = 0.5 * q (x) (0, g)
  const float h = 0.5f * dt_s;
  q_[0] = w + h * (-x * gx - y * gy - z * gz);
  q_[1] = x + h * (w * gx + y * gz - z * gy);
  q_[2] = y + h * (w * gy - x * gz + z * gx);
  q_[3] = z + h * (w * gz + x * gy - y * gx);
  Normalize(q_);
}

void Mahony::Euler(float* roll, float* pitch, float* yaw) const {
  const float w = q_[0], x = q_[1], y = q_[2], z = q_[3];
  *roll = atan2f(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
  float s = 2.0f * (w * y - z * x);
  s = s > 1.0f ? 1.0f : (s < -1.0f ? -1.0f : s);
  *pitch = asinf(s);
  *yaw = atan2f(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
}

}  // namespace ostr
