// Mahony complementary filter, 6-axis (gyro + accel), no magnetometer.
//
// Gyro is integrated into a quaternion; the accelerometer's gravity direction
// pulls roll and pitch back with gain kp. Yaw has nothing to pull it back, so
// it drifts at whatever gyro bias is left after the startup calibration.
//
// No Arduino headers: host-testable like protocol.cpp and safety.cpp.

#pragma once

namespace ostr {

class Mahony {
 public:
  // kp: rad/s of correction per unit of gravity-direction error.
  // accel_gate_g: the accelerometer is only trusted while |a| is within this
  // much of 1 g, so a jolt or a footstrike does not tilt the estimate.
  explicit Mahony(float kp = 1.0f, float accel_gate_g = 0.15f)
      : kp_(kp), accel_gate_g_(accel_gate_g) {}

  // Sets roll and pitch straight from gravity, yaw = 0, so the filter starts
  // converged instead of spending seconds swinging in from identity.
  void InitFromAccel(const float accel_g[3]);

  void Update(const float gyro_rad_s[3], const float accel_g[3], float dt_s);

  // Z-Y-X (yaw, pitch, roll) Euler angles in rad, chip axes. Pitch is limited
  // to +-90 deg; near it, roll and yaw are ill-defined (gimbal lock).
  void Euler(float* roll, float* pitch, float* yaw) const;

  // w, x, y, z; rotates chip-frame vectors into the world frame (z up).
  const float* quaternion() const { return q_; }

  bool last_accel_used() const { return last_accel_used_; }

 private:
  float kp_;
  float accel_gate_g_;
  float q_[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  bool last_accel_used_ = false;
};

}  // namespace ostr
