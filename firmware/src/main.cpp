// ESP32 node for the stage-1 rotary pendulum.
//
// One job: sample theta (SC0043 feedback) and alpha (AS5600) at 100 Hz, report
// them to the Mac over USB, execute the targets the Mac sends back, and cut the
// torque on its own when anything goes wrong. The policy runs on the Mac
// (docs/04-mac-rl-training-plan.md §5); nothing here knows about it.
//
// Everything that decides whether the servo may move lives in SafetyController
// (safety.cpp) and everything that touches the wire lives in protocol.cpp, both
// of which are host-testable: scripts/test_firmware_native.sh.

#include <Arduino.h>
#include <esp_log.h>
#include <stdio.h>
#include <esp_task_wdt.h>
#include <math.h>

#include "as5600.h"
#include "board_config.h"
#include "protocol.h"
#include "safety.h"
#include "scs_servo.h"

namespace {

using namespace ostr;

SafetyConfig MakeSafetyConfig() {
  SafetyConfig cfg;
  // Mirrors configs/pendulum.yaml: theta_travel_deg / theta_limit_deg /
  // rate_limit_deg_s. Keep the two in step - a policy trained against one set
  // of limits must not meet firmware enforcing another.
  cfg.theta_travel_rad = 45.0f * static_cast<float>(M_PI) / 180.0f;
  cfg.theta_limit_rad = 50.0f * static_cast<float>(M_PI) / 180.0f;
  // 180 deg/s was the balance policy's own limiter, copied here as a backstop.
  // Swing-up needs more: at candidate E's 0.65 s pendulum period the arm has to
  // cross its travel inside one half-period to pump at resonance, which is
  // ~270 deg/s, and the measured loaded cruise is 2741 counts/s = 720 deg/s
  // (docs/results/2026-09-19-swingup-bench-attempt.md §4). 540 deg/s leaves the
  // pump room while still refusing a runaway command; the host-side limiter in
  // ostrbot/swingup.py is what each task actually runs at, and the +-45 deg
  // travel clamp below is untouched.
  cfg.rate_limit_rad_s = 540.0f * static_cast<float>(M_PI) / 180.0f;
  return cfg;
}

SafetyController g_safety(MakeSafetyConfig());
FrameDecoder g_decoder;
As5600 g_encoder;
ScsServo g_servo;

uint32_t g_state_seq = 0;
bool g_torque_on = false;
bool g_torque_write_pending = false;
float g_last_written_target = NAN;
uint8_t g_servo_volt_dv = 0;
uint8_t g_servo_temp_c = 0;
Fault g_reported_fault = Fault::kNone;
uint32_t g_next_sample_us = 0;
uint32_t g_next_slow_us = 0;

// Servo position plausibility. The measured unloaded top speed is 2906
// counts/s (docs/results/2026-09-19-sc0043-identification.md §7), about 29
// counts per 10ms cycle. A step implying more than twice that is not motion,
// so the sample is dropped instead of reaching the observation: a bogus theta
// is worse than a missing one, because the policy would act on it and the
// safety limit would fault on it. On 2026-09-20 one self-test reported a
// position of count 0, a 226-count jump, which never reproduced; this is what
// would have caught it.
constexpr float kMaxCountsPerSecond = 6000.0f;  // ~2x the measured maximum
uint16_t g_last_counts = 0;
uint32_t g_last_counts_t_us = 0;
bool g_have_last_counts = false;
uint32_t g_implausible_counts = 0;

bool PlausiblePositionStep(uint16_t counts, uint32_t t_us) {
  if (!g_have_last_counts) return true;
  const uint32_t dt_us = t_us - g_last_counts_t_us;
  // After a long gap there is no basis to judge; accept and re-baseline.
  if (dt_us > 200000) return true;
  const int delta = static_cast<int>(counts) - static_cast<int>(g_last_counts);
  const int magnitude = delta < 0 ? -delta : delta;
  const float allowed = kMaxCountsPerSecond * (static_cast<float>(dt_us) * 1e-6f) + 4.0f;
  return static_cast<float>(magnitude) <= allowed;
}
uint8_t g_slow_ticks = 0;

// ML set: the field is too weak for the AGC but the angle still comes out.
// It does not block arming (as5600.h explains why), so the only thing left to
// do about it is keep saying so once a second.
bool g_magnet_weak = false;

uint8_t g_tx[kMaxFrameSize];

float WrapToPi(float angle) {
  const float two_pi = 2.0f * static_cast<float>(M_PI);
  angle = fmodf(angle + static_cast<float>(M_PI), two_pi);
  if (angle <= 0.0f) angle += two_pi;
  return angle - static_cast<float>(M_PI);
}

int16_t RadToCdeg(float angle_rad) {
  if (!isfinite(angle_rad)) return 0;
  const float cdeg = angle_rad * (180.0f / static_cast<float>(M_PI)) * 100.0f;
  if (cdeg > static_cast<float>(kCdegMax)) return kCdegMax;
  if (cdeg < static_cast<float>(kCdegMin)) return kCdegMin;
  return static_cast<int16_t>(lroundf(cdeg));
}

uint16_t AgeUs(uint32_t now_us, uint32_t then_us) {
  const uint32_t age = now_us - then_us;
  return age > kAgeUsMax ? kAgeUsMax : static_cast<uint16_t>(age);
}

float ThetaFromCounts(uint16_t counts) {
  const float delta = static_cast<float>(static_cast<int32_t>(counts) -
                                         static_cast<int32_t>(kServoZeroCount));
  const float deg = kServoDirection * delta / kServoCountsPerDeg;
  return deg * static_cast<float>(M_PI) / 180.0f;
}

uint16_t CountsFromTheta(float theta_rad) {
  const float deg = theta_rad * 180.0f / static_cast<float>(M_PI);
  const float counts =
      static_cast<float>(kServoZeroCount) + kServoDirection * deg * kServoCountsPerDeg;
  const long clamped = lroundf(counts);
  if (clamped < 0) return 0;
  if (clamped > static_cast<long>(kServoCountsPerRev) - 1) {
    return static_cast<uint16_t>(kServoCountsPerRev) - 1;
  }
  return static_cast<uint16_t>(clamped);
}

float AlphaFromRaw(uint16_t raw) {
  const float raw_rad = static_cast<float>(raw) * (2.0f * static_cast<float>(M_PI) / 4096.0f);
  return WrapToPi(kEncoderDirection * raw_rad - kEncoderZeroRad);
}

void SendFrame(size_t len) {
  if (len > 0) Serial.write(g_tx, len);
}

void SendAck(uint32_t ack_seq, MsgType ref_type, AckCode code, uint16_t detail = 0) {
  AckFrame ack;
  ack.ack_seq = ack_seq;
  ack.ref_type = static_cast<uint8_t>(ref_type);
  ack.code = static_cast<uint8_t>(code);
  ack.detail = detail;
  SendFrame(EncodeAck(ack, g_tx, sizeof(g_tx)));
}

void SendLog(LogLevel level, const char* text) {
  SendFrame(EncodeLog(level, text, g_tx, sizeof(g_tx)));
}

// Sends the torque state to the servo, skipping the write when the servo is
// already known to be in that state. `force` bypasses that cache, which boot
// needs: the firmware has never spoken to the servo yet, so its cached flag
// describes hardware it has not set. The torque register lives in the servo's
// SRAM and the ESP32 reboots independently of the servo's supply -- flashing
// the board does not power-cycle the servo -- so a previous session's torque
// enable and goal position survive into a firmware that assumes neither.
void ApplyTorque(bool want_on, bool force = false) {
  if (!force && want_on == g_torque_on && !g_torque_write_pending) return;
  if (g_servo.SetTorqueEnable(want_on)) {
    g_torque_on = want_on;
    g_torque_write_pending = false;
    if (!want_on) g_last_written_target = NAN;
  } else {
    // Keep retrying every cycle: failing to *disable* is the dangerous
    // direction, and docs/01 §5 is explicit that the physical power switch is
    // the real backstop when the bus itself is gone.
    g_torque_write_pending = true;
  }
}

// --- servo bus self-test -------------------------------------------------
// A bench diagnostic that sits deliberately outside the control path.
//
// Arming is normally the only thing that makes the firmware *write* to the
// servo, and arming requires a healthy AS5600. That makes "can the ESP32 drive
// the servo?" depend on the magnet being seated, which is a circular
// dependency during bring-up: on 2026-09-20 the servo read perfectly
// (THETA_VALID, 632us replies) while the magnet was still too far, so the
// write path had never once been exercised.
//
// So this runs while DISARMED, moves a bounded +-kSelfTestCounts around
// wherever the arm already sits, slowly, and always drops the torque when it
// ends. It does not consult SafetyController's sensor gate, because the
// pendulum angle has nothing to do with whether the servo bus works. It is a
// state machine rather than a blocking sequence: the 100Hz loop has to keep
// running, and a two-second blocking move would starve the task watchdog.
constexpr int kSelfTestCounts = 40;         // ~10 deg at the nominal scale
constexpr uint16_t kSelfTestSpeed = 150;    // counts/s, deliberately slow
constexpr uint32_t kSelfTestStepTimeoutUs = 1200000;
constexpr uint16_t kSelfTestMinBase = 100;  // stay clear of the travel ends
constexpr uint16_t kSelfTestMaxBase = 920;

struct SelfTest {
  bool active = false;
  uint8_t step = 0;  // 0 = set up, 1..4 = the four moves
  bool issued = false;
  uint8_t reached = 0;
  uint16_t base = 0;
  int amplitude = kSelfTestCounts;  // counts, from the command's arg byte
  uint32_t step_started_us = 0;
};
SelfTest g_selftest;

void SelfTestEnd(LogLevel level, const char* text) {
  ApplyTorque(false);
  g_selftest.active = false;
  g_selftest.issued = false;
  SendLog(level, text);
}

AckCode SelfTestBegin(uint32_t now_us, uint8_t amplitude_arg) {
  if (g_safety.fault() != Fault::kNone) return AckCode::kFaultLatched;
  if (g_safety.mode() != Mode::kDisarmed) return AckCode::kRejectedNotArmed;
  if (g_selftest.active) return AckCode::kOk;
  g_selftest = SelfTest();
  g_selftest.active = true;
  // arg 0 keeps the default; anything else sets the amplitude in counts so a
  // suspicious result can be re-run small instead of at full size.
  if (amplitude_arg > 0) g_selftest.amplitude = amplitude_arg;
  g_selftest.step_started_us = now_us;
  char text[kLogTextMax + 1];
  snprintf(text, sizeof(text), "selftest: start, +-%d counts",
           g_selftest.amplitude);
  SendLog(LogLevel::kInfo, text);
  return AckCode::kOk;
}

void SelfTestTick(uint16_t counts, bool counts_ok, uint32_t now_us) {
  if (!counts_ok) {
    if (now_us - g_selftest.step_started_us > kSelfTestStepTimeoutUs) {
      SelfTestEnd(LogLevel::kError, "selftest: servo stopped answering");
    }
    return;
  }

  if (g_selftest.step == 0) {
    if (counts < kSelfTestMinBase || counts > kSelfTestMaxBase) {
      SelfTestEnd(LogLevel::kError, "selftest: arm too near the travel end");
      return;
    }
    g_selftest.base = counts;
    if (!g_servo.WriteGoalPosition(counts, 0, kSelfTestSpeed)) {
      SelfTestEnd(LogLevel::kError, "selftest: goal write not acknowledged");
      return;
    }
    // Goal equals the present position before the torque goes on, the same
    // no-jump ordering SafetyController::OnCommand(kArm) uses.
    ApplyTorque(true);
    if (!g_torque_on) {
      SelfTestEnd(LogLevel::kError, "selftest: torque enable failed");
      return;
    }
    g_selftest.step = 1;
    g_selftest.issued = false;
    g_selftest.step_started_us = now_us;
    return;
  }

  const int index = g_selftest.step - 1;
  const int sign[4] = {+1, 0, -1, 0};
  const int desired =
      static_cast<int>(g_selftest.base) + sign[index] * g_selftest.amplitude;
  if (!g_selftest.issued) {
    if (!g_servo.WriteGoalPosition(static_cast<uint16_t>(desired), 0, kSelfTestSpeed)) {
      SelfTestEnd(LogLevel::kError, "selftest: goal write not acknowledged");
      return;
    }
    g_selftest.issued = true;
    g_selftest.step_started_us = now_us;
    return;
  }

  const int error = static_cast<int>(counts) - desired;
  const int magnitude = error < 0 ? -error : error;
  if (magnitude <= 3) {
    ++g_selftest.reached;
  } else if (now_us - g_selftest.step_started_us <= kSelfTestStepTimeoutUs) {
    return;  // still on its way
  }

  ++g_selftest.step;
  g_selftest.issued = false;
  g_selftest.step_started_us = now_us;
  if (g_selftest.step > 4) {
    char text[kLogTextMax + 1];
    snprintf(text, sizeof(text), "selftest: %u/4 reached, base %u +-%d",
             static_cast<unsigned>(g_selftest.reached),
             static_cast<unsigned>(g_selftest.base), g_selftest.amplitude);
    SelfTestEnd(g_selftest.reached == 4 ? LogLevel::kInfo : LogLevel::kWarn, text);
  }
}

void HandleIncoming(const Incoming& frame, uint32_t now_us) {
  if (frame.type == MsgType::kAction) {
    const AckCode code = g_safety.OnAction(frame.action, now_us);
    // Accepted actions are reported through the state frame's action_seq, so
    // only rejections are worth a frame of their own at 50 Hz.
    if (code != AckCode::kOk) {
      SendAck(frame.action.seq, MsgType::kAction, code);
    }
    return;
  }
  if (frame.type == MsgType::kCommand) {
    const Command command = static_cast<Command>(frame.command.command);
    if (command == Command::kServoSelfTest) {
      SendAck(frame.command.seq, MsgType::kCommand,
              SelfTestBegin(now_us, frame.command.arg), g_safety.session_id());
      return;
    }
    // The self-test owns the servo while it runs: arming on top of it would
    // leave two writers fighting over the goal register.
    if (g_selftest.active) {
      if (command == Command::kArm) {
        SendAck(frame.command.seq, MsgType::kCommand, AckCode::kRejectedNotArmed,
                g_safety.session_id());
        return;
      }
      SelfTestEnd(LogLevel::kWarn, "selftest: cancelled by command");
    }
    const AckCode code = g_safety.OnCommand(frame.command, now_us);
    const uint16_t detail =
        static_cast<uint16_t>(g_safety.session_id());
    SendAck(frame.command.seq, MsgType::kCommand, code, detail);
    if (static_cast<Command>(frame.command.command) == Command::kHello) {
      g_decoder.Reset();  // drop whatever was mid-frame in the old session
    }
    if (!g_safety.torque_should_be_on()) ApplyTorque(false);
  }
}

// Once a second, and only while the magnet is not fully healthy, say *why*:
// the state frame's MAGNET_OK is one bit, and "no magnet", "too far" and "too
// close" need different fixes at the bench (docs/01 §4.3 step 3). "Too far"
// (ML) no longer blocks arming, so this warning is the only trace a degraded
// magnet leaves in an otherwise normal run - which is exactly when it matters.
// A healthy rig is silent, so this never costs the armed loop anything.
void ReportEncoderDiagnostics() {
  if ((g_safety.flags() & kFlagMagnetOk) != 0 && !g_magnet_weak) {
    g_slow_ticks = 0;
    return;
  }
  if (++g_slow_ticks < 5) return;  // the slow loop runs at 5 Hz; report at 1 Hz
  g_slow_ticks = 0;

  uint8_t status = 0;
  uint8_t agc = 0;
  uint16_t magnitude = 0;
  char text[kLogTextMax + 1];
  if (!g_encoder.ReadDiagnostics(&status, &agc, &magnitude)) {
    SendLog(LogLevel::kError, "as5600 i2c read failed");
    return;
  }
  snprintf(text, sizeof(text), "as5600 st=%02X %s%s%s agc=%u mag=%u", status,
           (status & 0x20) ? "MD" : "--", (status & 0x10) ? "ML" : "--",
           (status & 0x08) ? "MH" : "--", agc, magnitude);
  SendLog(LogLevel::kWarn, text);
}

void PumpSerial(uint32_t now_us) {
  uint8_t buf[64];
  int available = Serial.available();
  while (available > 0) {
    const size_t take = available > static_cast<int>(sizeof(buf))
                            ? sizeof(buf)
                            : static_cast<size_t>(available);
    const size_t got = Serial.readBytes(buf, take);
    if (got == 0) break;
    g_decoder.Feed(buf, got);
    available -= static_cast<int>(got);
  }
  Incoming frame;
  while (g_decoder.Next(&frame)) HandleIncoming(frame, now_us);
}

void SampleAndReport(uint32_t now_us) {
  SensorSample sample;

  uint16_t raw = 0;
  const uint32_t alpha_t = micros();
  if (g_encoder.ReadRaw(&raw)) {
    sample.alpha_ok = true;
    sample.alpha_rad = AlphaFromRaw(raw);
    sample.alpha_t_us = alpha_t;
  }
  bool magnet_usable = false;
  bool magnet_weak = false;
  if (g_encoder.ReadMagnetStatus(&magnet_usable, &magnet_weak)) {
    sample.magnet_ok = magnet_usable;
    g_magnet_weak = magnet_weak;
  }

  uint16_t counts = 0;
  const uint32_t theta_t = micros();
  if (g_servo.ReadPosition(&counts)) {
    if (PlausiblePositionStep(counts, theta_t)) {
      sample.theta_ok = true;
      sample.theta_rad = ThetaFromCounts(counts);
      sample.theta_t_us = theta_t;
      g_last_counts = counts;
      g_last_counts_t_us = theta_t;
      g_have_last_counts = true;
    } else {
      ++g_implausible_counts;
      char text[kLogTextMax + 1];
      snprintf(text, sizeof(text), "servo jump %u->%u rejected (n=%u)",
               static_cast<unsigned>(g_last_counts), static_cast<unsigned>(counts),
               static_cast<unsigned>(g_implausible_counts));
      SendLog(LogLevel::kError, text);
      // Re-baseline on the new reading so a genuine re-zero is not rejected
      // forever; the sample itself is still discarded.
      g_last_counts = counts;
      g_last_counts_t_us = theta_t;
    }
  }

  g_safety.OnSample(sample, now_us);

  if (g_selftest.active) {
    SelfTestTick(counts, sample.theta_ok, now_us);
  } else {
    ApplyTorque(g_safety.torque_should_be_on());
    // Both conditions matter. `g_torque_on` alone is not enough: a failed
    // torque disable leaves it true while DISARMED, and target_rad() is 0 then,
    // so the firmware would command CountsFromTheta(0) = the centre count --
    // an absolute move to mid-travel from wherever the arm happens to sit,
    // with nothing armed and nobody expecting motion.
    if (g_torque_on && g_safety.mode() == Mode::kArmed) {
      const float target = g_safety.target_rad();
      if (!(target == g_last_written_target)) {  // NAN-safe: writes once armed
        if (g_servo.WriteGoalPosition(CountsFromTheta(target), kServoGoalTime,
                                      kServoGoalSpeed)) {
          g_last_written_target = target;
        }
      }
    }
  }

  if (g_safety.fault() != g_reported_fault) {
    g_reported_fault = g_safety.fault();
    if (g_reported_fault != Fault::kNone) {
      SendLog(LogLevel::kError, "fault latched");
    }
  }

  const uint32_t t_us = micros();
  StateFrame state;
  state.seq = ++g_state_seq;
  state.t_us = t_us;
  state.session_id = g_safety.session_id();
  state.theta_cdeg = RadToCdeg(g_safety.theta_rad());
  state.theta_age_us = AgeUs(t_us, theta_t);
  state.alpha_cdeg = RadToCdeg(g_safety.alpha_rad());
  state.alpha_age_us = AgeUs(t_us, alpha_t);
  state.target_cdeg = RadToCdeg(g_safety.target_rad());
  state.action_seq = g_safety.last_action_seq();
  state.flags = g_safety.flags();
  if (g_torque_on) state.flags |= kFlagTorqueOn;
  state.mode = static_cast<uint8_t>(g_safety.mode());
  state.fault = static_cast<uint8_t>(g_safety.fault());
  state.servo_temp_c = g_servo_temp_c;
  state.servo_volt_dv = g_servo_volt_dv;

  g_safety.RecordStateFrame(state.seq, t_us);
  SendFrame(EncodeState(state, g_tx, sizeof(g_tx)));
}

}  // namespace

void setup() {
  Serial.begin(kUsbBaud);
  Serial.setTimeout(0);

  // Nothing but frames may go out on this port (docs/04 §5.1). The Arduino
  // core does not agree by default: with no AS5600 attached, Wire.cpp's log_e
  // wrote ~160 bytes of "[E][Wire.cpp:499] requestFrom(): ... Error -1" per
  // 100Hz cycle straight into the control stream (16 kB/s of it, measured
  // 2026-09-19). The decoder resynchronised through all of it without losing a
  // frame, but the bytes still cost bandwidth and hide real problems, so the
  // log path is cut at both ends: CORE_DEBUG_LEVEL=0 removes the calls at
  // compile time (platformio.ini) and these two unhook whatever is left.
  Serial.setDebugOutput(false);
  esp_log_level_set("*", ESP_LOG_NONE);

  Serial2.begin(kServoBaud, SERIAL_8N1, kServoRxPin, kServoTxPin);
  Serial2.setTimeout(0);
  g_servo.Begin(&Serial2, kServoId, kServoReplyTimeoutUs);

  g_encoder.Begin(kEncoderSdaPin, kEncoderSclPin, kEncoderI2cHz, kEncoderAddress);

  // Boot disarmed with the torque off, whatever the servo was doing before --
  // and actually say so on the bus rather than assuming it.
  g_safety.Begin(micros(), 1);
  ApplyTorque(false, /*force=*/true);

  esp_task_wdt_init(kWatchdogTimeoutMs / 1000 + 1, true);
  esp_task_wdt_add(nullptr);

  g_next_sample_us = micros();
  g_next_slow_us = micros();
  SendLog(LogLevel::kInfo, "ostrbot esp32 ready");
}

void loop() {
  const uint32_t now = micros();
  PumpSerial(now);

  if (static_cast<int32_t>(now - g_next_sample_us) >= 0) {
    g_next_sample_us += kSamplePeriodUs;
    // If a cycle was missed (bus retry, long write), resynchronise instead of
    // sprinting through a backlog of stale samples.
    if (static_cast<int32_t>(now - g_next_sample_us) >= 0) {
      g_next_sample_us = now + kSamplePeriodUs;
    }
    SampleAndReport(now);
  }

  if (static_cast<int32_t>(now - g_next_slow_us) >= 0) {
    g_next_slow_us = now + kSlowPeriodUs;
    uint8_t volt = 0;
    uint8_t temp = 0;
    if (g_servo.ReadHealth(&volt, &temp)) {
      g_servo_volt_dv = volt;
      g_servo_temp_c = temp;
    }
    ReportEncoderDiagnostics();
  }

  esp_task_wdt_reset();
}
