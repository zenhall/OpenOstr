// USB serial framing, mirror of ostrbot/protocol.py.
//
// Two firmwares share it: the stage-1 pendulum (src/main.cpp) speaks
// STATE/ACTION, the biped (biped/main.cpp, robot v13 on EM-2030s)
// BIPED_STATE/BIPED_ACTION/BIPED_LIMITS/BIPED_GAINS/BIPED_SERVO_GAINS; COMMAND, ACK
// and LOG are common.
// The decoder accepts both inbound sets and each firmware rejects the other's.
//
// The wire layout is defined in the Python module; this file must match it
// byte for byte. firmware/test/native/golden_frames.h is generated from the
// Python encoder by scripts/gen_protocol_golden.py and decoded by both test
// suites, so a change on one side fails the other side's tests.
//
// Deliberately free of Arduino/ESP-IDF headers: it compiles and is tested on
// the host (scripts/test_firmware_native.sh).

#pragma once

#include <stddef.h>
#include <stdint.h>

namespace ostr {

constexpr uint8_t kProtocolVersion = 1;
constexpr uint8_t kMagic0 = 0xA5;
constexpr uint8_t kMagic1 = 0x5A;

constexpr size_t kHeaderSize = 5;  // magic(2) + version + type + payload_len
constexpr size_t kCrcSize = 2;
constexpr size_t kFrameOverhead = kHeaderSize + kCrcSize;

constexpr size_t kStatePayloadSize = 29;
constexpr size_t kActionPayloadSize = 11;
constexpr size_t kCommandPayloadSize = 6;
constexpr size_t kAckPayloadSize = 8;
constexpr size_t kLogTextMax = 48;
// The biped frames carry one value per servo slot: slot i is the servo
// kBipedServoIds[i] (board_config.h). Not every slot is a joint the policy drives;
// BIPED_LIMITS says what each one does this session.
constexpr size_t kBipedSlots = 15;
constexpr size_t kBipedStatePayloadSize = 160;
constexpr size_t kBipedActionPayloadSize = 39;
constexpr size_t kBipedLimitsPayloadSize = 74;
constexpr size_t kBipedGainsPayloadSize = 13;
constexpr size_t kBipedServoGainsPayloadSize = 25;
constexpr size_t kBipedServoVelPayloadSize = 34;
// The on-board policy (env biped_onboard): 11 joints, 42 observations.
constexpr size_t kMdJoints = 11;
constexpr size_t kMdObs = 42;
constexpr size_t kBipedPolicySetupPayloadSize = 8 + 4 * kMdJoints + 2 * kMdJoints + 4 + 36;  // 114
constexpr size_t kBipedPolicyCmdPayloadSize = 17;
constexpr size_t kBipedPolicyPayloadSize = 14 + 4 * kMdObs + 4 * kMdJoints;  // 226
constexpr size_t kBipedModePayloadSize = 27;
constexpr size_t kNetConfigValueMax = 64;
constexpr size_t kNetConfigPayloadSize = 6 + kNetConfigValueMax;  // 70

constexpr size_t kStateFrameSize = kStatePayloadSize + kFrameOverhead;    // 36
constexpr size_t kActionFrameSize = kActionPayloadSize + kFrameOverhead;  // 18
constexpr size_t kAckFrameSize = kAckPayloadSize + kFrameOverhead;        // 15
constexpr size_t kBipedStateFrameSize = kBipedStatePayloadSize + kFrameOverhead;    // 167
constexpr size_t kBipedActionFrameSize = kBipedActionPayloadSize + kFrameOverhead;  // 46
constexpr size_t kBipedLimitsFrameSize = kBipedLimitsPayloadSize + kFrameOverhead;  // 81
constexpr size_t kBipedGainsFrameSize = kBipedGainsPayloadSize + kFrameOverhead;    // 20
constexpr size_t kBipedServoGainsFrameSize = kBipedServoGainsPayloadSize + kFrameOverhead;  // 32
constexpr size_t kBipedServoVelFrameSize = kBipedServoVelPayloadSize + kFrameOverhead;      // 41
constexpr size_t kBipedPolicySetupFrameSize = kBipedPolicySetupPayloadSize + kFrameOverhead;
constexpr size_t kBipedPolicyCmdFrameSize = kBipedPolicyCmdPayloadSize + kFrameOverhead;
constexpr size_t kBipedPolicyFrameSize = kBipedPolicyPayloadSize + kFrameOverhead;
constexpr size_t kBipedModeFrameSize = kBipedModePayloadSize + kFrameOverhead;
constexpr size_t kNetConfigFrameSize = kNetConfigPayloadSize + kFrameOverhead;
// Largest frame either direction (the on-board policy's report); sizes the TX
// buffer and, times four, the decoder's.
constexpr size_t kMaxFrameSize = kBipedPolicyFrameSize;
static_assert(kBipedPolicyPayloadSize <= 255, "payload length is one byte");
static_assert(kBipedStateFrameSize <= kMaxFrameSize, "state frame larger than the max");
static_assert(kLogTextMax + 1 + kFrameOverhead <= kMaxFrameSize, "log frame too large");

// docs/04-mac-rl-training-plan.md §5.1 budgets.
static_assert(kStateFrameSize <= 48, "state frame exceeds the 48-byte budget");
static_assert(kActionFrameSize <= 32, "action frame exceeds the 32-byte budget");

constexpr int16_t kCdegMin = -32768;
constexpr int16_t kCdegMax = 32767;
constexpr uint16_t kAgeUsMax = 65535;
constexpr uint16_t kReadUsNone = 0xFFFF;  // BipedStateFrame::read_us: not read

enum class MsgType : uint8_t {
  kState = 0x01,
  kAction = 0x02,
  kCommand = 0x03,
  kAck = 0x04,
  kLog = 0x05,
  kBipedState = 0x06,
  kBipedAction = 0x07,
  kBipedLimits = 0x08,
  kBipedGains = 0x09,
  kBipedServoGains = 0x0A,
  kBipedServoVel = 0x0B,    // ESP32 -> Mac, only the biped_md build
  kBipedPolicySetup = 0x0C,  // Mac -> ESP32, biped_onboard: calibration for the on-board policy
  kBipedPolicyCmd = 0x0D,    // Mac -> ESP32, biped_onboard: run/stop/shadow + velocity command
  kBipedPolicy = 0x0E,       // ESP32 -> Mac, biped_onboard: one cycle's observation and action
  kBipedMode = 0x0F,         // ESP32 -> Mac, biped_onboard: run / phase / active policy changed (run log too)
  kNetConfig = 0x10,         // Mac -> ESP32, biped_onboard: one WiFi/auth setting into NVS, disarmed only
};

enum class Mode : uint8_t {
  kDisarmed = 0,
  kArmed = 1,
  kFault = 2,
};

enum class Fault : uint8_t {
  kNone = 0,
  kActionTimeout = 1,
  kEncoder = 2,
  kServoComm = 3,
  kThetaLimit = 4,
  kSensorRange = 5,
  kInternal = 6,
  kImu = 7,         // biped: IMU stopped delivering samples
  kTilt = 8,        // biped: trunk tilted past the limit from its pose at ARM
  kJointLimit = 9,  // biped: a measured joint outside its limits plus margin
  kStall = 10,      // biped: a joint held off its target without moving (pushing into a stop)
  kServoConfig = 11,  // biped: ARM could not set or verify a servo's gain / mode
};

enum class Command : uint8_t {
  kArm = 1,
  kDisarm = 2,
  kClearFault = 3,
  kPing = 4,
  kHello = 5,
  kServoSelfTest = 6,
  kImuCalibrate = 7,  // biped: re-measure the gyro bias, robot held still
  kReadGains = 8,     // biped: one BIPED_SERVO_GAINS per servo, then the ACK; disarmed only
  kReadRunLog = 9,    // onboard: ACK, 12-byte little-endian header, then stored wire frames
};

enum class AckCode : uint8_t {
  kOk = 0,
  kBadVersion = 1,
  kUnknownType = 2,
  kBadLength = 3,
  kRejectedStale = 4,
  kRejectedOrder = 5,
  kRejectedNotArmed = 6,
  kRejectedUnknownRef = 7,
  kRejectedSession = 8,
  kFaultLatched = 9,
  kRejectedArmed = 10,  // biped: not allowed while armed (limits upload)
  kBadLimits = 11,      // biped: empty or out-of-range joint limits, or bad slot roles
  kBadPolicy = 12,      // biped_onboard: another policy than the flashed one, bad setup, no setup
};

// BipedPolicyCmdFrame::run, ostrbot/protocol.py PolicyRun.
enum class PolicyRun : uint8_t { kOff = 0, kLive = 1, kShadow = 2 };
// BipedPolicyFrame::status bits, ostrbot/protocol.py PolicyStatus.
constexpr uint8_t kPolicyNoSetup = 1 << 0;
constexpr uint8_t kPolicyNotArmed = 1 << 1;
constexpr uint8_t kPolicyCmdStale = 1 << 2;
constexpr uint8_t kPolicySensors = 1 << 3;
constexpr uint8_t kPolicyRejected = 1 << 4;
constexpr uint8_t kPolicyFromRam = 1 << 5;

// StateFlag bits (uint8 on the wire).
constexpr uint8_t kFlagThetaValid = 1 << 0;
constexpr uint8_t kFlagAlphaValid = 1 << 1;
constexpr uint8_t kFlagTorqueOn = 1 << 2;
constexpr uint8_t kFlagMagnetOk = 1 << 3;
constexpr uint8_t kFlagActionRejected = 1 << 4;
constexpr uint8_t kFlagSlewSaturated = 1 << 5;
constexpr uint8_t kFlagTargetClamped = 1 << 6;

// BipedFlag bits (uint8 on the wire), ostrbot/protocol.py BipedFlag.
constexpr uint8_t kBipedFlagPosValid = 1 << 0;
constexpr uint8_t kBipedFlagImuValid = 1 << 1;
constexpr uint8_t kBipedFlagTorqueOn = 1 << 2;
constexpr uint8_t kBipedFlagLimitsSet = 1 << 3;
constexpr uint8_t kBipedFlagActionRejected = 1 << 4;
constexpr uint8_t kBipedFlagSlewSaturated = 1 << 5;
constexpr uint8_t kBipedFlagTargetClamped = 1 << 6;
constexpr uint8_t kBipedFlagImuCalibrated = 1 << 7;

// BIPED_GAINS: "the servo's baseline" (em3::kKeep16 / kKeep8).
constexpr uint16_t kGainKeep16 = 0xFFFF;
constexpr uint8_t kGainKeep8 = 0xFF;

// BipedServoGainsFrame::flags, ostrbot/protocol.py ServoGainsFlag.
constexpr uint8_t kServoGainsRead = 1 << 0;    // p..dec were read off the servo
constexpr uint8_t kServoGainsBase = 1 << 1;    // base_* are known
constexpr uint8_t kServoGainsFresh = 1 << 2;   // ... read at boot off a servo just powered up
constexpr uint8_t kServoGainsStored = 1 << 3;  // ... kept in the ESP32's flash: the servo still
                                               // had an earlier session's RAM at boot
constexpr uint8_t kServoGainsArm = 1 << 4;     // ARM's: written and read back

constexpr float kGravityScale = 10000.0f;  // unit vector -> int16
constexpr float kGyroScale = 1000.0f;      // rad/s -> mrad/s
constexpr uint8_t kNoJoint = 0xFF;

enum class LogLevel : uint8_t { kInfo = 0, kWarn = 1, kError = 2 };

struct StateFrame {
  uint32_t seq = 0;
  uint32_t t_us = 0;
  uint16_t session_id = 0;
  int16_t theta_cdeg = 0;
  uint16_t theta_age_us = 0;
  int16_t alpha_cdeg = 0;
  uint16_t alpha_age_us = 0;
  int16_t target_cdeg = 0;
  uint32_t action_seq = 0;
  uint8_t flags = 0;
  uint8_t mode = static_cast<uint8_t>(Mode::kDisarmed);
  uint8_t fault = static_cast<uint8_t>(Fault::kNone);
  uint8_t servo_temp_c = 0;
  uint8_t servo_volt_dv = 0;
};

struct ActionFrame {
  uint32_t seq = 0;
  uint32_t ref_state_seq = 0;
  int16_t target_cdeg = 0;
  uint8_t flags = 0;
};

struct CommandFrame {
  uint32_t seq = 0;
  uint8_t command = 0;
  uint8_t arg = 0;
};

struct AckFrame {
  uint32_t ack_seq = 0;
  uint8_t ref_type = 0;
  uint8_t code = 0;
  uint16_t detail = 0;
};

// Biped frames: positions and targets are raw servo counts, one per slot, gravity/gyro
// are in the IMU chip's axes. Field names match ostrbot/protocol.py one for one.
struct BipedStateFrame {
  uint32_t seq = 0;
  uint32_t t_us = 0;
  uint16_t session_id = 0;
  uint16_t pos[kBipedSlots] = {};
  uint16_t pos_valid = 0;   // bit i: slot i read this cycle
  uint16_t pos_age_us = 0;  // age of the first read of the cycle
  int16_t gravity[3] = {};  // unit vector (down) * kGravityScale
  int16_t gyro[3] = {};     // mrad/s, bias removed, mean over the cycle
  uint16_t imu_age_us = 0;
  uint16_t target[kBipedSlots] = {};
  uint32_t action_seq = 0;
  uint8_t flags = 0;
  uint8_t mode = static_cast<uint8_t>(Mode::kDisarmed);
  uint8_t fault = static_cast<uint8_t>(Fault::kNone);
  uint8_t fault_joint = kNoJoint;  // the slot the fault is about
  uint8_t temp_c[kBipedSlots] = {};
  uint8_t volt_dv = 0;
  // Timing, on the firmware's clock (docs/09-biped-firmware.md §5). The sweep
  // started at t_us - pos_age_us.
  uint32_t goal_t_us = 0;      // the goal write that put target[] on the bus had left
                               // the UART; 0: none yet
  uint16_t goal_wait_us = 0;   // from the USB read that brought its action to then
  uint16_t read_us[kBipedSlots] = {};  // slot i's status read sent, after the sweep
                                       // started; kReadUsNone: not read
  uint16_t cycle_us = 0;       // since the previous sweep started
  uint16_t bus_us = 0;         // this sweep, in status reads (and the waits after a
                               // goal SYNC WRITE before one, em3::kQuietAfterUnansweredUs)
  uint16_t imu_us = 0;         // ... in IMU polls between them
  uint16_t host_us = 0;        // ... serving the Mac between them (actions, goal writes)
  uint16_t gain_us = 0;        // the armed P readback after the previous state frame
  uint16_t tx_us = 0;          // encoding and queueing the previous state frame
};

// Only the slots BIPED_LIMITS marks as driven take their target from here.
struct BipedActionFrame {
  uint32_t seq = 0;
  uint32_t ref_state_seq = 0;
  uint16_t target[kBipedSlots] = {};
  uint8_t flags = 0;
};

// Each slot is driven (bit set in drive_mask: follows BIPED_ACTION within lo..hi),
// held (bit in hold_mask: lo == hi is the count it is held at, approached at
// hold_rate_counts_s from wherever it is at ARM, whatever the actions say) or off
// (neither: never torqued, and not read while the limits are set).
struct BipedLimitsFrame {
  uint32_t seq = 0;
  uint16_t lo[kBipedSlots] = {};
  uint16_t hi[kBipedSlots] = {};
  uint16_t rate_counts_s = 0;
  uint16_t tilt_limit_cdeg = 0;
  uint16_t drive_mask = 0;
  uint16_t hold_mask = 0;
  uint16_t hold_rate_counts_s = 0;
};

// The EM-2030 gains for the session's ARM, every driven and held slot alike.
// kGainKeep16 / kGainKeep8: the servo's baseline. Until one is accepted, and again
// after HELLO: P 24000 and the baseline. Accepted while disarmed only.
struct BipedGainsFrame {
  uint32_t seq = 0;
  uint16_t p = 0;
  uint16_t i = 0;
  uint16_t d = 0;
  uint8_t deadband = 0;  // x 0.1 deg, CW and CCW
  uint8_t acc = 0;       // x 50 deg/s^2
  uint8_t dec = 0;
};

// One servo's gains: what it has (READ_GAINS) or what ARM set and read back, and its
// baseline, which a session that leaves a value at kGainKeep* gets.
struct BipedServoGainsFrame {
  uint8_t slot = 0;
  uint8_t servo_id = 0;
  uint8_t flags = 0;  // kServoGains*
  uint16_t p = 0;
  uint16_t i = 0;
  uint16_t d = 0;
  uint8_t deadband_cw = 0;
  uint8_t deadband_ccw = 0;
  uint8_t punch = 0;
  uint8_t acc = 0;
  uint8_t dec = 0;
  uint16_t base_p = 0;
  uint16_t base_i = 0;
  uint16_t base_d = 0;
  uint8_t base_deadband_cw = 0;
  uint8_t base_deadband_ccw = 0;
  uint8_t base_punch = 0;
  uint8_t base_acc = 0;
  uint8_t base_dec = 0;
};

// The on-board policy (ostrbot/protocol.py has the field documentation). Per policy
// joint, in the policy's order: servo zero (counts), sign, frame slot.
struct BipedPolicySetupFrame {
  uint32_t seq = 0;
  uint32_t policy_id = 0;
  float zero[kMdJoints] = {};
  int8_t sign[kMdJoints] = {};
  uint8_t slot[kMdJoints] = {};
  float counts_per_rad = 0.0f;
  float mount[9] = {};  // IMU chip -> trunk, row-major
};

struct BipedPolicyCmdFrame {
  uint32_t seq = 0;
  uint8_t run = 0;  // PolicyRun
  float vx = 0.0f;
  float vy = 0.0f;
  float wz = 0.0f;
};

// ostrbot/protocol.py BipedModeFrame (RunKind / PolicyRole / RunSource; phase and reason: md_modes.h).
struct BipedModeFrame {
  uint32_t seq = 0;
  uint32_t t_us = 0;
  uint8_t run = 0;
  uint8_t phase = 0;
  uint8_t role = 0;
  uint8_t reason = 0;
  uint32_t policy_id = 0;
  float vx = 0.0f;
  float wz = 0.0f;
  uint16_t duration_ms = 0;
  uint8_t source = 0;
};

// ostrbot/protocol.py NetConfigFrame / NetKey.
enum class NetKey : uint8_t {
  kErase = 0, kSsid = 1, kPassword = 2, kToken = 3, kHostname = 4, kApPassword = 5, kWifiMode = 6, kApply = 7,
};
struct NetConfigFrame {
  uint32_t seq = 0;
  uint8_t key = 0;
  uint8_t len = 0;
  uint8_t value[kNetConfigValueMax] = {};
};

struct BipedPolicyFrame {
  uint32_t seq = 0;  // the BIPED_STATE whose sample it used
  uint32_t policy_id = 0;
  uint8_t run = 0;
  uint8_t status = 0;
  uint16_t infer_us = 0;
  uint16_t dt_us = 0;
  float obs[kMdObs] = {};
  float action[kMdJoints] = {};
};

// One decoded inbound frame. Only the member matching `type` is meaningful.
struct Incoming {
  MsgType type = MsgType::kAction;
  ActionFrame action;
  CommandFrame command;
  BipedActionFrame biped_action;
  BipedLimitsFrame limits;
  BipedGainsFrame gains;
  BipedPolicySetupFrame policy_setup;
  BipedPolicyCmdFrame policy_cmd;
  NetConfigFrame net_config;
};

uint16_t Crc16Ccitt(const uint8_t* data, size_t len);

// Encoders return the number of bytes written, or 0 if `cap` is too small.
size_t EncodeState(const StateFrame& frame, uint8_t* out, size_t cap);
size_t EncodeAck(const AckFrame& frame, uint8_t* out, size_t cap);
size_t EncodeAction(const ActionFrame& frame, uint8_t* out, size_t cap);
size_t EncodeLog(LogLevel level, const char* text, uint8_t* out, size_t cap);
size_t EncodeBipedState(const BipedStateFrame& frame, uint8_t* out, size_t cap);
size_t EncodeBipedAction(const BipedActionFrame& frame, uint8_t* out, size_t cap);
size_t EncodeBipedLimits(const BipedLimitsFrame& frame, uint8_t* out, size_t cap);
size_t EncodeBipedGains(const BipedGainsFrame& frame, uint8_t* out, size_t cap);
size_t EncodeBipedServoGains(const BipedServoGainsFrame& frame, uint8_t* out, size_t cap);

// The servos' velocity registers as read in one sweep, raw, one per slot (0 where not read). Sent after
// the BIPED_STATE with the same seq, only by the biped_md build. Nothing in the firmware or the policy
// uses them: they are logged to check the register against the encoder difference.
struct BipedServoVelFrame {
  uint32_t seq = 0;
  uint16_t vel[kBipedSlots] = {};
};

size_t EncodeBipedServoVel(const BipedServoVelFrame& frame, uint8_t* out, size_t cap);
size_t EncodeBipedPolicySetup(const BipedPolicySetupFrame& frame, uint8_t* out, size_t cap);
size_t EncodeBipedPolicyCmd(const BipedPolicyCmdFrame& frame, uint8_t* out, size_t cap);
size_t EncodeBipedPolicy(const BipedPolicyFrame& frame, uint8_t* out, size_t cap);
size_t EncodeBipedMode(const BipedModeFrame& frame, uint8_t* out, size_t cap);
size_t EncodeNetConfig(const NetConfigFrame& frame, uint8_t* out, size_t cap);

struct DecoderStats {
  uint32_t frames = 0;
  uint32_t crc_errors = 0;
  uint32_t version_errors = 0;
  uint32_t type_errors = 0;
  uint32_t payload_errors = 0;
  uint32_t bytes_discarded = 0;
};

// Resynchronising stream decoder with the same rules as the Python side:
// a bad CRC drops one byte and rescans; a framed-but-unusable message is
// dropped whole. No dynamic allocation.
class FrameDecoder {
 public:
  void Reset();
  void Feed(const uint8_t* data, size_t len);
  void FeedByte(uint8_t byte) { Feed(&byte, 1); }
  // Pops the next decoded frame, if any. Call until it returns false.
  bool Next(Incoming* out);

  const DecoderStats& stats() const { return stats_; }

 private:
  void DropFront(size_t n);

  static constexpr size_t kBufSize = 4 * kMaxFrameSize;
  uint8_t buf_[kBufSize] = {};
  size_t len_ = 0;
  DecoderStats stats_;
};

}  // namespace ostr
