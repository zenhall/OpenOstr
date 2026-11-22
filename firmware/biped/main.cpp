// ESP32 node for the biped: robot v13 on up to 15 EM-2030s (env biped, the default).
// The last firmware for the SC0043 biped10 is 3338d20.
//
// The pendulum firmware (src/main.cpp) with the AS5600 swapped for the
// LSM6DSV16X and one servo for up to fifteen. Same job split: sample, report to
// the Mac, execute the targets the Mac sends back, cut the torque on its own when
// anything goes wrong. In env biped the policy runs on the Mac; biped_onboard
// adds local inference and the standalone reset/stand/walk/stand sequence.
//
// Every 20 ms: read the servos in use (position, voltage, temperature), take the
// IMU's gravity estimate, run BipedSafety, send one BIPED_STATE frame. In
// between, and between any two servo reads: integrate every IMU sample (240 Hz)
// into the Mahony filter, and write the servos the moment an accepted
// BIPED_ACTION arrives rather than at the next sample (the pendulum loop paid
// ~10 ms for that) or after the sweep (2026-11-02: up to a cycle). The state frame
// says when its goals went out and where the cycle's time went (docs/09 §5).
//
// The wire carries raw servo counts, one per slot of board_config.h's
// kBipedServoIds; the Mac does the calibration, and its BIPED_LIMITS say which
// slots the policy drives (robot v13: the legs, and the neck with the neck
// policy), which are held at their zero count (the rest of the head) and which
// are left alone. What the firmware enforces (BipedSafety): the count limits the
// Mac uploads per session, a rate limit, a margin on the measured joints, the
// tilt from the pose at ARM, the 100 ms action timeout, servo and IMU loss.
//
// The EM-2030s' position loop is the session's: P, I, D, deadband and the mode-1
// acceleration from the Mac's BIPED_GAINS, written at ARM to every driven and held
// servo and read back. What a session leaves unset is the servo's baseline (I, D,
// deadband, acc/dec as they were before any session) and P 24000, what the policies
// were trained with (factory 6000). The boot puts the same defaults on every servo,
// and the armed loop keeps checking the gains. All of it in RAM, FLASH_SWITCH 0.
//
//   pio run -d firmware -e biped -t upload
//   python scripts/run_biped.py --port /dev/cu.usbserial-XXXX monitor
//
// Env biped_onboard (BIPED_ONBOARD) adds the md walking policy on the board itself (src/md_onboard.h,
// docs/results/2026-11-12-onboard-policy.md): the Mac sends the calibration once (BIPED_POLICY_SETUP) and then only
// run/stop and the velocity command every cycle (BIPED_POLICY_CMD); right after each sweep the board builds the
// observation, runs the network and puts the targets through BipedSafety like a host action, then writes them.
// BIPED_AUTOSTART supplies compiled calibration/gains and one BOOT-triggered run per reset.
// HELLO or DISARM cancels that run and restores host control. ARM/limits use BipedSafety.

#include <Arduino.h>
#include <Preferences.h>
#include <esp_log.h>
#include <esp_task_wdt.h>
#include <math.h>
#include <stdio.h>

#include "biped_safety.h"
#include "board_config.h"
#include "em3.h"
#include "gyro_bias.h"
#include "lsm6dsv16x.h"
#include "mahony.h"
#include "protocol.h"
#include "em3_bus.h"
#ifdef BIPED_ONBOARD
#include <esp_heap_caps.h>

#include "md_onboard.h"
#include "md_policy_weights.h"  // scripts/export_md_onboard.py
#ifdef BIPED_AUTOSTART
#include "md_autowalk.h"
#include "md_run_log.h"
#include "md_robot_setup.h"  // scripts/export_md_autostart.py
#endif
#endif

namespace {

using namespace ostr;

constexpr size_t kJ = kBipedSlots;
BipedSafetyConfig SafetyConfig() {
  BipedSafetyConfig cfg;
  cfg.slot_mask = kBipedSlotMask;
  return cfg;
}

BipedSafety g_safety{SafetyConfig()};
FrameDecoder g_decoder;
Em3Bus g_bus;
Lsm6dsv16x g_imu;
Mahony g_filter(kImuMahonyKp, kImuAccelGateG);
GyroBias g_bias;

// ---- IMU ------------------------------------------------------------------
bool g_imu_present = false;
bool g_filter_ready = false;
float g_gyro[3] = {0.0f, 0.0f, 0.0f};  // newest sample, bias removed, chip axes
// Integral of the gyro since the last state frame. The frame carries the mean
// rate over the cycle, not the newest sample: one 240 Hz sample per 20 ms
// aliases the rocking and the footfalls, and the Mac integrates heading from it.
float g_gyro_sum[3] = {0.0f, 0.0f, 0.0f};
float g_gyro_sum_s = 0.0f;
uint32_t g_imu_last_us = 0;
uint32_t g_imu_retry_us = 0;
constexpr uint32_t kImuRetryUs = 1000000;
constexpr uint32_t kImuFreshUs = 20000;  // ~5 samples at 240 Hz

// ---- servos ---------------------------------------------------------------
bool g_torque_on = false;       // every servo armed acknowledged torque on
uint16_t g_present = 0;         // bit j: slot j's servo answered at boot
uint16_t g_torqued = 0;         // bit j: slot j was torqued by the last ARM
uint16_t g_torque_off_pending = 0;  // bit j: servo j has not acknowledged torque off
uint32_t g_written_version = 0;
uint8_t g_temp[kJ] = {};
uint8_t g_volt[kJ] = {};
uint8_t g_alarm_logged[kJ] = {};  // EM3 alarm byte last logged per slot
// Since ARM, per slot: status reads that went unanswered (retried at once), and those
// whose retry did not answer either (or that were not retried). Logged when the torque
// goes off.
uint32_t g_read_missed[kJ] = {};
uint32_t g_read_lost[kJ] = {};
uint16_t g_read_failed = 0;     // bit j: slot j's last status read got no answer
uint32_t g_write_failures = 0;
size_t g_gain_check = 0;        // next slot whose P gain is read back while armed
uint16_t g_slow_answer = 0;     // bit j: slot j's servo kept the factory RETURN_DELAY

// ---- gains ------------------------------------------------------------------
// A servo's baseline is what it had before any session changed it: a session gets
// it for every value its BIPED_GAINS leaves at kGainKeep*. The ESP32 reboots without
// the servos (a flash, its reset button, the watchdog, a port open where the bridge
// resets it), and they, powered on their own, keep their RAM: a boot can read the
// baseline off a servo only if it has just powered up (its RETURN_DELAY not ours
// yet). The boot keeps it in the ESP32's flash (NVS) by servo ID, for the boots that
// find a servo still holding an earlier session's gains.
static_assert(em3::kKeep16 == kGainKeep16 && em3::kKeep8 == kGainKeep8, "keep sentinels");
em3::Gains g_base[kJ];
uint16_t g_have_base = 0;     // bit j: g_base[j] is known
uint16_t g_base_fresh = 0;    // ... read off a servo that had just powered up
uint16_t g_base_stored = 0;   // ... taken from NVS
em3::GainRequest g_request;   // this session's BIPED_GAINS; the defaults until one comes
em3::Gains g_effective[kJ];   // what the last ARM set, read back
Preferences g_prefs;
bool g_prefs_ok = false;

// Position plausibility, per slot, as in src/main.cpp: a step implying more than
// ~2x the unloaded top speed between two reads is a bad reading (em3::kMaxCountsPerS).
uint16_t g_last_counts[kJ] = {};
uint32_t g_last_counts_t[kJ] = {};
bool g_have_counts[kJ] = {};

// ---- link -----------------------------------------------------------------
uint32_t g_state_seq = 0;
Fault g_reported_fault = Fault::kNone;
uint32_t g_next_sample_us = 0;
uint8_t g_tx[kMaxFrameSize];
// LOG frames share the 460800 baud link with the 50 Hz state stream; a
// misbehaving bus must not be able to flood it. Token bucket, 10 per second.
float g_log_tokens = 10.0f;
uint32_t g_log_refill_us = 0;
uint32_t g_logs_dropped = 0;
// Mid-sweep only actions are acted on; the first other frame waits here for the
// sweep to end, and everything behind it in the decoder with it.
Incoming g_deferred;
bool g_have_deferred = false;

#ifdef BIPED_ONBOARD
// ---- the on-board policy ------------------------------------------------------
MdNet g_ram_net;                   // the weights copied into internal RAM, when they fit
bool g_md_in_ram = false;
MdOnboard g_md(&MdPolicyNet());
uint8_t g_md_cmd_run = 0;          // PolicyRun of the newest BIPED_POLICY_CMD
uint8_t g_md_active = 0;           // the run in effect: starts on a change of g_md_cmd_run, ends on stop, a
                                   // stale command, or (LIVE) leaving ARMED -- and only a new change restarts it
bool g_md_reset = false;           // the active run needs its first step (MdOnboard::Reset)
float g_md_cmd[3] = {0.0f, 0.0f, 0.0f};
uint32_t g_md_cmd_us = 0;
bool g_md_have_cmd = false;
constexpr uint32_t kMdCmdTimeoutUs = 100000;
uint32_t g_md_prev_sweep_us = 0;
bool g_md_have_prev_sweep = false;
uint32_t g_md_action_seq = 0;
bool g_md_report = false;          // g_md_frame is this cycle's, send it after the state frame
BipedPolicyFrame g_md_frame;
#ifdef BIPED_AUTOSTART
MdAutoWalk g_auto;
MdBootButton g_boot_button;
MdRunLog g_run_log;
uint16_t g_auto_start[kBipedSlots] = {};
#endif
#endif

// ---- timing (the state frame's, docs/09 §5) ---------------------------------
uint32_t g_rx_us = 0;           // the USB read that brought the newest bytes
uint32_t g_action_rx_us = 0;    // ... that completed the action being applied
uint32_t g_goal_t_us = 0;       // the last goal write had left the UART
uint16_t g_goal_wait_us = 0;    // g_action_rx_us to g_goal_t_us
uint32_t g_sweep_us = 0;        // the last sweep's start
bool g_have_sweep = false;
uint16_t g_tx_us = 0;           // encoding and queueing the last state frame
uint16_t g_gain_us = 0;         // the gain readback after it

void SendFrame(size_t len) {
#ifdef BIPED_AUTOSTART
  if (len > 0) g_run_log.Append(g_tx, len);
#endif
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
  const uint32_t now = micros();
  g_log_tokens += static_cast<float>(now - g_log_refill_us) * 1e-5f;  // 10 per second
  if (g_log_tokens > 10.0f) g_log_tokens = 10.0f;
  g_log_refill_us = now;
  if (g_log_tokens < 1.0f) {
    ++g_logs_dropped;
    return;
  }
  g_log_tokens -= 1.0f;
  SendFrame(EncodeLog(level, text, g_tx, sizeof(g_tx)));
}

// The boot's bus summary: the host must see it whatever the lines before it used
// up. Once per boot, so it bypasses the bucket.
void SendLogAlways(LogLevel level, const char* text) {
  SendFrame(EncodeLog(level, text, g_tx, sizeof(g_tx)));
}

int16_t ToI16(float v) {
  if (!isfinite(v)) return 0;
  if (v > 32767.0f) return 32767;
  if (v < -32768.0f) return -32768;
  return static_cast<int16_t>(lroundf(v));
}

uint16_t AgeUs(uint32_t now_us, uint32_t then_us) {
  const uint32_t age = now_us - then_us;
  return age > kAgeUsMax ? kAgeUsMax : static_cast<uint16_t>(age);
}

// ---- IMU ------------------------------------------------------------------

bool StartImu() {
  g_imu_present = g_imu.Begin(kImuSckPin, kImuMisoPin, kImuMosiPin, kImuCsPin, kImuSpiHz);
  g_filter_ready = false;
  if (!g_imu_present) return false;
  // The first ~200 ms after power-up are a gyro settling transient (imu_euler,
  // 2026-10-06: 14.7 dps spread on a board lying still); do not let it into
  // either the filter or the bias.
  const uint32_t start = millis();
  Lsm6dsv16x::Sample s{};
  while (millis() - start < 200) {
    if (g_imu.DataReady()) g_imu.Read(&s);
  }
  g_bias.Start();
  return true;
}

void PollImu() {
  if (!g_imu_present || !g_imu.DataReady()) return;
  Lsm6dsv16x::Sample s{};
  g_imu.Read(&s);
  const uint32_t now = micros();

  // Only search for the bias while nothing is driving: a walking robot is
  // never still, and a window that happens to look still mid-gait is wrong.
  if (g_bias.active() && g_safety.mode() != Mode::kArmed && g_bias.Feed(s.gyro_rad_s)) {
    const float* b = g_bias.bias();
    char text[kLogTextMax + 1];
    snprintf(text, sizeof(text), "imu bias mdps %d %d %d spread %d",
             static_cast<int>(b[0] * 57295.8f), static_cast<int>(b[1] * 57295.8f),
             static_cast<int>(b[2] * 57295.8f), static_cast<int>(g_bias.last_spread() * 57295.8f));
    SendLog(LogLevel::kInfo, text);
  }
  const float* bias = g_bias.bias();
  for (int k = 0; k < 3; ++k) g_gyro[k] = s.gyro_rad_s[k] - bias[k];

  if (!g_filter_ready) {
    g_filter.InitFromAccel(s.accel_g);
    g_filter_ready = true;
  } else {
    float dt = static_cast<float>(now - g_imu_last_us) * 1e-6f;
    if (dt > 0.02f) dt = 0.02f;  // after a stall (boot, a long bus timeout)
    g_filter.Update(g_gyro, s.accel_g, dt);
    for (int k = 0; k < 3; ++k) g_gyro_sum[k] += g_gyro[k] * dt;
    g_gyro_sum_s += dt;
  }
  g_imu_last_us = now;
}

// Gravity (down) in chip axes from the filter's quaternion: -(R^T z).
void GravityChip(float out[3]) {
  const float* q = g_filter.quaternion();
  const float w = q[0], x = q[1], y = q[2], z = q[3];
  out[0] = -2.0f * (x * z - w * y);
  out[1] = -2.0f * (w * x + y * z);
  out[2] = -(w * w - x * x - y * y + z * z);
}

// ---- servos ---------------------------------------------------------------

// One line for every servo of `mask` that showed `what`, so that a boot with all 15
// servos in the same state stays inside the log budget.
void LogIds(LogLevel level, const char* what, uint16_t mask) {
  if (mask == 0) return;
  char ids[kLogTextMax + 1];
  em3::FormatIds(kBipedServoIds, kJ, mask, ids, sizeof(ids));
  char text[96];  // EncodeLog keeps the first kLogTextMax characters
  snprintf(text, sizeof(text), "%s %s", what, ids);
  SendLog(level, text);
}

inline bool Has(uint16_t mask, size_t j) { return (mask >> j) & 1u; }

// LogIds for each value `key(j)` takes over the slots in `mask`, at most three lines;
// `label(j, text, len)` writes the line's start for the slots alike to j.
template <typename Key, typename Label>
void LogGroups(LogLevel level, uint16_t mask, Key key, Label label) {
  for (int line = 0; line < 3 && mask != 0; ++line) {
    size_t first = 0;
    while (!Has(mask, first)) ++first;
    uint16_t same = 0;
    for (size_t j = first; j < kJ; ++j) {
      if (Has(mask, j) && key(j) == key(first)) same |= static_cast<uint16_t>(1u << j);
    }
    mask &= static_cast<uint16_t>(~same);
    char what[40];
    label(first, what, sizeof(what));
    LogIds(level, what, same);
  }
}

// " P 24000" or, where the slots of `mask` differ, " P 6000-24000".
void AppendRange(char* text, size_t cap, const char* name, uint16_t mask,
                 uint16_t (*get)(const em3::Gains&)) {
  int lo = -1, hi = -1;
  for (size_t j = 0; j < kJ; ++j) {
    if (!Has(mask, j)) continue;
    const int v = get(g_effective[j]);
    if (lo < 0 || v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const size_t used = strlen(text);
  if (lo == hi) {
    snprintf(text + used, cap - used, " %s %d", name, lo);
  } else {
    snprintf(text + used, cap - used, " %s %d-%d", name, lo, hi);
  }
}

// ---- gains baseline in NVS ----------------------------------------------------

bool LoadBase(uint8_t id, em3::Gains* gains) {
  if (!g_prefs_ok) return false;
  char key[8];
  snprintf(key, sizeof(key), "id%u", id);
  uint8_t bytes[em3::kStoredGainsLen];
  if (g_prefs.getBytes(key, bytes, sizeof(bytes)) != sizeof(bytes)) return false;
  em3::UnpackGains(bytes, gains);
  return true;
}

void SaveBase(uint8_t id, const em3::Gains& gains) {
  if (!g_prefs_ok) return;
  char key[8];
  snprintf(key, sizeof(key), "id%u", id);
  uint8_t bytes[em3::kStoredGainsLen];
  em3::PackGains(gains, bytes);
  g_prefs.putBytes(key, bytes, sizeof(bytes));
}

// One BIPED_SERVO_GAINS: slot j's gains `now` (null: not read) and its baseline.
void SendServoGains(size_t j, const em3::Gains* now, uint8_t flags) {
  BipedServoGainsFrame f;
  f.slot = static_cast<uint8_t>(j);
  f.servo_id = kBipedServoIds[j];
  if (now != nullptr) {
    flags |= kServoGainsRead;
    f.p = now->p;
    f.i = now->i;
    f.d = now->d;
    f.deadband_cw = now->deadband_cw;
    f.deadband_ccw = now->deadband_ccw;
    f.punch = now->punch;
    f.acc = now->acc;
    f.dec = now->dec;
  }
  if (Has(g_have_base, j)) {
    const em3::Gains& b = g_base[j];
    flags |= kServoGainsBase;
    if (Has(g_base_fresh, j)) flags |= kServoGainsFresh;
    if (Has(g_base_stored, j)) flags |= kServoGainsStored;
    f.base_p = b.p;
    f.base_i = b.i;
    f.base_d = b.d;
    f.base_deadband_cw = b.deadband_cw;
    f.base_deadband_ccw = b.deadband_ccw;
    f.base_punch = b.punch;
    f.base_acc = b.acc;
    f.base_dec = b.dec;
  }
  f.flags = flags;
  SendFrame(EncodeBipedServoGains(f, g_tx, sizeof(g_tx)));
}

// Torque off, first to everyone at once (one unanswered broadcast, so a servo
// that has gone deaf to its own ID still hears it), then one by one with
// acknowledgement to the slots in `mask`: those that were torqued, or at boot those
// that answered. A servo that does not acknowledge stays in the pending mask and is
// retried every cycle: failing to *disable* is the dangerous direction. With the
// bus itself gone nothing gets through, and the power switch is the real backstop
// (docs/01 §5).
void TorqueOffAll(uint16_t mask) {
  g_bus.BroadcastTorque(false);
  uint16_t pending = 0;
  for (size_t j = 0; j < kJ; ++j) {
    if (!Has(mask, j) || kBipedServoIds[j] == 0) continue;
    if (!g_bus.SetTorque(kBipedServoIds[j], false)) pending |= static_cast<uint16_t>(1u << j);
  }
  g_torque_off_pending = pending;
  g_torque_on = false;
}

void RetryTorqueOff() {
  if (g_torque_off_pending == 0) return;
  uint16_t pending = 0;
  for (size_t j = 0; j < kJ; ++j) {
    if (!Has(g_torque_off_pending, j)) continue;
    if (!g_bus.SetTorque(kBipedServoIds[j], false)) pending |= static_cast<uint16_t>(1u << j);
  }
  g_torque_off_pending = pending;
}

// The torque off at the end of an armed session (DISARM, HELLO, a fault), and the
// session's unanswered status reads, a line or two.
void EndSession() {
  TorqueOffAll(g_torqued);
  char text[kLogTextMax + 1];
  size_t from = 0;
  bool any = false;
  for (int line = 0; line < 3 && from < kJ; ++line) {
    const int head = snprintf(text, sizeof(text), "%s", line == 0 ? "missed reads:" : "  +");
    if (em3::FormatMisses(kBipedServoIds, g_read_missed, g_read_lost, kJ, &from, text + head,
                          sizeof(text) - head) == 0) {
      break;
    }
    any = true;
    SendLog(LogLevel::kWarn, text);
  }
  if (!any) SendLog(LogLevel::kInfo, "missed reads: none");
}

// RETURN_DELAY em3::kReturnDelay, best effort: a servo that does not read back at it
// gets the factory delay again (that write reaches it, whether or not its answer
// gets back) and stays in g_slow_answer, which the boot and ARM log.
void SetReturnDelay(size_t j) {
  const uint8_t id = kBipedServoIds[j];
  const uint16_t bit = static_cast<uint16_t>(1u << j);
  uint8_t delay = 0;
  if (!g_bus.ReadU8(id, em3::kRegReturnDelay, &delay)) {
    g_slow_answer |= bit;
    return;
  }
  if (delay == em3::kReturnDelay) {
    g_slow_answer &= static_cast<uint16_t>(~bit);
    return;
  }
  g_bus.WriteU8(id, em3::kRegReturnDelay, em3::kReturnDelay);  // answered at the new delay
  bool ok = false;
  for (int attempt = 0; attempt < 3 && !ok; ++attempt) {
    ok = g_bus.ReadU8(id, em3::kRegReturnDelay, &delay) && delay == em3::kReturnDelay;
  }
  if (ok) {
    g_slow_answer &= static_cast<uint16_t>(~bit);
  } else {
    g_bus.WriteU8(id, em3::kRegReturnDelay, em3::kReturnDelayFactory);
    g_slow_answer |= bit;
  }
}

// What the firmware runs every servo at: velocity-based position mode, the session's
// gains (em3::Resolve of g_request on the baseline; at boot, the defaults), then the
// short RETURN_DELAY. Everything below FLASH_SWITCH is a flash-area write, kept over
// a power cycle while the switch is on, so the switch is put to 0 first (it is RAM
// itself) and these settings are RAM only, gone at power-off. Each is written only
// where it differs, and read back. The mode may only change with the torque off, so
// this runs before the torque comes on. The acceleration is not written here but
// with ARM's goal (it sits in the goal's registers): `want` gets the value for it.
bool ConfigureServo(size_t j, em3::Gains* want, char* why, size_t why_len) {
  const uint8_t id = kBipedServoIds[j];
  uint8_t settings[em3::kSettingsLen] = {};  // the gain block .. FLASH_SWITCH
  uint8_t acc_dec[2] = {};
  if (!g_bus.Read(id, em3::kRegCwDeadband, settings, em3::kSettingsLen) ||
      !g_bus.Read(id, em3::kRegTargetAcc, acc_dec, 2)) {
    snprintf(why, why_len, "servo %u: settings not read", id);
    return false;
  }
  uint8_t flash = settings[em3::kRegFlashSwitch - em3::kRegCwDeadband];
  if (flash != 0 && (!g_bus.WriteU8(id, em3::kRegFlashSwitch, 0) ||
                     !g_bus.ReadU8(id, em3::kRegFlashSwitch, &flash) || flash != 0)) {
    snprintf(why, why_len, "servo %u: FLASH_SWITCH %u, not 0", id, flash);
    return false;
  }
  uint8_t mode = settings[em3::kRegControlMode - em3::kRegCwDeadband];
  if (mode != em3::kModeVelocityPosition &&
      (!g_bus.SetTorque(id, false) ||
       !g_bus.WriteU8(id, em3::kRegControlMode, em3::kModeVelocityPosition) ||
       !g_bus.ReadU8(id, em3::kRegControlMode, &mode) || mode != em3::kModeVelocityPosition)) {
    snprintf(why, why_len, "servo %u: mode %u, not %u", id, mode, em3::kModeVelocityPosition);
    return false;
  }
  // A servo the boot did not see has no baseline: what it has now stands in for it.
  em3::Gains now;
  em3::ParseGainBlock(settings, &now);
  now.acc = acc_dec[0];
  now.dec = acc_dec[1];
  *want = em3::Resolve(g_request, Has(g_have_base, j) ? g_base[j] : now);
  uint8_t block[em3::kGainBlockLen];
  em3::EncodeGainBlock(*want, block);
  if (memcmp(block, settings, sizeof(block)) != 0) {
    uint8_t back[em3::kGainBlockLen] = {};
    if (!g_bus.Write(id, em3::kRegCwDeadband, block, sizeof(block)) ||
        !g_bus.Read(id, em3::kRegCwDeadband, back, sizeof(back)) ||
        memcmp(back, block, sizeof(block)) != 0) {
      em3::ParseGainBlock(back, &now);
      snprintf(why, why_len, "servo %u gains not set: P %u want %u", id, now.p, want->p);
      return false;
    }
  }
  SetReturnDelay(j);
  return true;
}

// After BipedSafety accepted ARM, for every driven and held slot: the gains and
// mode set and checked (a servo powered up after the ESP32 booted has the factory
// gains), then its goal set to where it is, with the model's full speed (the policy
// was trained against it; biped_servo_setup.py leaves a slow speed in RAM) and the
// session's acceleration, then torque on, then the acceleration read back. Every
// write is acknowledged. Goal first, so the torque never comes on towards a stale
// goal from an earlier session. Off slots are not touched. The Mac gets one
// BIPED_SERVO_GAINS per servo armed and a log line of the gains in effect.
bool ArmServos() {
  const uint16_t active = g_safety.active_mask();
  const uint16_t* target = g_safety.targets();
  char text[kLogTextMax + 1];
  em3::Gains want[kJ];
  for (size_t j = 0; j < kJ; ++j) {
    if (!Has(active, j)) continue;
    bool ok = false;
    for (int attempt = 0; attempt < 3 && !ok; ++attempt) {
      ok = ConfigureServo(j, &want[j], text, sizeof(text));
    }
    if (!ok) {
      g_safety.Fail(Fault::kServoConfig, static_cast<uint8_t>(j));
      TorqueOffAll(active);
      SendLog(LogLevel::kError, text);
      return false;
    }
  }
  for (size_t j = 0; j < kJ; ++j) {
    if (!Has(active, j)) continue;
    const uint8_t id = kBipedServoIds[j];
    bool acked = false, set = false;
    uint8_t acc_dec[2] = {};
    for (int attempt = 0; attempt < 3 && !set; ++attempt) {
      acked = g_bus.WriteArmGoal(id, target[j], want[j].acc, want[j].dec) &&
              g_bus.SetTorque(id, true) && g_bus.Read(id, em3::kRegTargetAcc, acc_dec, 2);
      set = acked && acc_dec[0] == want[j].acc && acc_dec[1] == want[j].dec;
    }
    if (!set) {
      g_safety.Fail(acked ? Fault::kServoConfig : Fault::kServoComm, static_cast<uint8_t>(j));
      TorqueOffAll(active);
      if (acked) {
        snprintf(text, sizeof(text), "arm: servo %u acc/dec %u/%u, not %u/%u", id, acc_dec[0],
                 acc_dec[1], want[j].acc, want[j].dec);
      } else {
        snprintf(text, sizeof(text), "arm: servo %u (slot %u) did not ack", id,
                 static_cast<unsigned>(j));
      }
      SendLog(LogLevel::kError, text);
      return false;
    }
    g_effective[j] = want[j];
  }
  g_torqued = active;
  g_torque_on = true;
  g_torque_off_pending = 0;
  g_written_version = g_safety.target_version();
  g_goal_t_us = micros();
  g_goal_wait_us = 0;
  g_safety.ServosArmed(g_goal_t_us);
  memset(g_read_missed, 0, sizeof(g_read_missed));
  memset(g_read_lost, 0, sizeof(g_read_lost));
  for (size_t j = 0; j < kJ; ++j) {
    if (Has(active, j)) SendServoGains(j, &g_effective[j], kServoGainsArm);
  }
  snprintf(text, sizeof(text), "arm:");
  AppendRange(text, sizeof(text), "P", active, [](const em3::Gains& g) { return g.p; });
  AppendRange(text, sizeof(text), "I", active, [](const em3::Gains& g) { return g.i; });
  AppendRange(text, sizeof(text), "D", active, [](const em3::Gains& g) { return g.d; });
  AppendRange(text, sizeof(text), "db", active,
              [](const em3::Gains& g) { return static_cast<uint16_t>(g.deadband_cw); });
  AppendRange(text, sizeof(text), "acc", active,
              [](const em3::Gains& g) { return static_cast<uint16_t>(g.acc); });
  AppendRange(text, sizeof(text), "dec", active,
              [](const em3::Gains& g) { return static_cast<uint16_t>(g.dec); });
  SendLog(LogLevel::kInfo, text);
  LogIds(LogLevel::kWarn, "return delay not set:", g_slow_answer & active);
  return true;
}

void WriteTargetsIfChanged() {
  if (!g_torque_on || g_safety.mode() != Mode::kArmed) return;
  if (g_safety.target_version() == g_written_version) return;
  const uint16_t* target = g_safety.targets();
  uint8_t ids[kJ];
  uint16_t counts[kJ];
  uint8_t n = 0;
  for (size_t j = 0; j < kJ; ++j) {
    if (!Has(g_torqued, j)) continue;
    ids[n] = kBipedServoIds[j];
    counts[n] = target[j];
    ++n;
  }
  if (kBipedSyncWrite) {
    g_bus.SyncWriteGoalPositions(ids, counts, n);
  } else {
    for (uint8_t i = 0; i < n; ++i) {
      if (!g_bus.WriteWord(ids[i], em3::kRegTargetPosition, counts[i])) ++g_write_failures;
    }
  }
  g_written_version = g_safety.target_version();
  // The write returns once the packet has left the UART (Em3Bus flushes), and a
  // servo takes the goal at the packet's checksum: that is when the goal applies.
  g_goal_t_us = micros();
  g_goal_wait_us = AgeUs(g_goal_t_us, g_action_rx_us);
}

// While armed, one torqued servo per cycle has its gain block read back: a servo
// that browned out and reset comes back with its flash gains (P 6000), and the next
// goal write switches its torque on again, so nothing else would notice. Put back to
// what ARM set and logged. Its acceleration is not checked (it sits in the goal's
// registers, and the goal is SYNC WRITE's).
void CheckGainWhileArmed() {
  if (!g_torque_on || g_torqued == 0) return;
  for (size_t k = 0; k < kJ; ++k) {
    g_gain_check = (g_gain_check + 1) % kJ;
    if (Has(g_torqued, g_gain_check)) break;
  }
  const size_t j = g_gain_check;
  const uint8_t id = kBipedServoIds[j];
  uint8_t block[em3::kGainBlockLen], want[em3::kGainBlockLen];
  em3::EncodeGainBlock(g_effective[j], want);
  if (!g_bus.Read(id, em3::kRegCwDeadband, block, sizeof(block)) ||
      memcmp(block, want, sizeof(block)) == 0) {
    return;
  }
  em3::Gains seen;
  em3::ParseGainBlock(block, &seen);
  const bool fixed = g_bus.Write(id, em3::kRegCwDeadband, want, sizeof(want));
  char text[kLogTextMax + 1];
  snprintf(text, sizeof(text), "servo %u P %u D %u (reset?) %s", id, seen.p, seen.d,
           fixed ? "rewritten" : "write failed");
  SendLog(LogLevel::kError, text);
}

bool PlausibleStep(size_t j, uint16_t counts, uint32_t t_us) {
  if (!g_have_counts[j]) return true;
  const uint32_t dt_us = t_us - g_last_counts_t[j];
  if (dt_us > 200000) return true;
  const int delta = static_cast<int>(counts) - static_cast<int>(g_last_counts[j]);
  const int magnitude = delta < 0 ? -delta : delta;
  return static_cast<float>(magnitude) <=
         em3::kMaxCountsPerS * (static_cast<float>(dt_us) * 1e-6f) + 4.0f;
}

// Boot-time look at the bus: who answers, and whether biped_servo_setup.py left
// anything behind. It lowers the torque cap (TARGET_CURRENT, RAM only) during its
// calib stage and restores it on exit; a crash in between leaves a robot at reduced
// strength. This is also where each servo's gains baseline is settled (see g_base)
// and the default gains set (ConfigureServo), as early as possible, with the short
// RETURN_DELAY; ARM sets the session's. Each finding is one line listing the servos
// that show it, then the summary, which always goes out.
void CheckBus() {
  uint16_t missing = 0, capped = 0, flash = 0, limited = 0, unconfigured = 0, read = 0;
  uint16_t restored = 0;
  em3::Gains boot[kJ];
  int slots = 0, answered = 0, configured = 0;
  char why[kLogTextMax + 1] = "";  // the first servo ConfigureServo failed on
  for (size_t j = 0; j < kJ; ++j) {
    const uint8_t id = kBipedServoIds[j];
    if (id == 0) continue;
    ++slots;
    const uint16_t bit = static_cast<uint16_t>(1u << j);
    bool ok = false;
    for (int attempt = 0; attempt < 3 && !ok; ++attempt) ok = g_bus.Ping(id);
    if (!ok) {
      missing |= bit;
      continue;
    }
    g_present |= bit;
    ++answered;
    uint16_t lo = 0, hi = 0, cap = 0, limit = 0;
    if (g_bus.ReadWord(id, em3::kRegTargetCurrent, &cap) &&
        g_bus.ReadWord(id, em3::kRegMaxCurrent, &limit) && cap < limit) {
      capped |= bit;
    }
    uint8_t flash_switch = 0;
    if (g_bus.ReadU8(id, em3::kRegFlashSwitch, &flash_switch) && flash_switch != 0) {
      flash |= bit;
    }
    if (g_bus.ReadWord(id, em3::kRegMinAngleLimit, &lo) &&
        g_bus.ReadWord(id, em3::kRegMaxAngleLimit, &hi) && (lo > 0 || hi < em3::kCountMax)) {
      limited |= bit;
    }
    // The baseline, before anything here writes: a servo that answers at the factory
    // RETURN_DELAY has powered up since a boot last set ours, so its RAM is its flash.
    uint8_t delay = 0;
    const bool fresh = g_bus.ReadU8(id, em3::kRegReturnDelay, &delay) && delay != em3::kReturnDelay;
    if (g_bus.ReadGains(id, &boot[j])) {
      read |= bit;
      em3::Gains stored;
      const bool have_stored = LoadBase(id, &stored);
      if (!fresh && have_stored) {
        g_base[j] = stored;
        g_base_stored |= bit;
        // The gain block ConfigureServo is about to write (acc/dec go on at ARM).
        uint8_t was[em3::kGainBlockLen], will[em3::kGainBlockLen];
        em3::EncodeGainBlock(boot[j], was);
        em3::EncodeGainBlock(em3::Resolve(em3::GainRequest(), stored), will);
        if (memcmp(was, will, sizeof(was)) != 0) restored |= bit;
      } else {
        g_base[j] = boot[j];
        if (fresh) g_base_fresh |= bit;
        if (!have_stored || stored != boot[j]) SaveBase(id, boot[j]);
      }
      g_have_base |= bit;
    }
    char text[kLogTextMax + 1];
    em3::Gains want;
    if (ConfigureServo(j, &want, text, sizeof(text))) {
      ++configured;
    } else {
      if (unconfigured == 0) memcpy(why, text, sizeof(why));
      unconfigured |= bit;
    }
  }
  LogIds(LogLevel::kWarn, "no answer:", missing);
  LogIds(LogLevel::kWarn, "current cap < max:", capped);
  LogIds(LogLevel::kWarn, "FLASH_SWITCH on:", flash);
  LogIds(LogLevel::kInfo, "angle limits set:", limited);
  if (unconfigured != 0) {
    SendLog(LogLevel::kError, why);
    LogIds(LogLevel::kError, "mode/gains not set:", unconfigured);
  }
  LogIds(LogLevel::kWarn, "return delay not set:", g_slow_answer & g_present & ~unconfigured);
  // What the servos had at boot, before the defaults went on: one line per value seen.
  LogGroups(
      LogLevel::kInfo, read,
      [&](size_t j) {
        return (static_cast<uint64_t>(boot[j].p) << 32) | (static_cast<uint64_t>(boot[j].i) << 16) |
               boot[j].d;
      },
      [&](size_t j, char* out, size_t len) {
        snprintf(out, len, "P/I/D %u/%u/%u:", boot[j].p, boot[j].i, boot[j].d);
      });
  LogGroups(
      LogLevel::kInfo, read,
      [&](size_t j) {
        return (boot[j].deadband_cw << 16) | (boot[j].deadband_ccw << 8) | boot[j].punch;
      },
      [&](size_t j, char* out, size_t len) {
        snprintf(out, len, "deadband %u/%u punch %u:", boot[j].deadband_cw,
                 boot[j].deadband_ccw, boot[j].punch);
      });
  LogGroups(
      LogLevel::kInfo, read, [&](size_t j) { return (boot[j].acc << 8) | boot[j].dec; },
      [&](size_t j, char* out, size_t len) {
        snprintf(out, len, "acc/dec %u/%u:", boot[j].acc, boot[j].dec);
      });
  LogIds(LogLevel::kInfo, "baseline from NVS:", g_base_stored);
  LogIds(LogLevel::kInfo, "an earlier session's gains undone:", restored & ~unconfigured);
  LogIds(LogLevel::kWarn, "baseline from RAM, not just powered:",
         g_have_base & ~g_base_fresh & ~g_base_stored);
  char text[96];  // EncodeLog keeps the first kLogTextMax characters
  snprintf(text, sizeof(text), "bus: %d/%d EM-2030 answer, %d at P %u", answered, slots,
           configured, em3::kPGain);
  SendLogAlways(missing == 0 ? LogLevel::kInfo : LogLevel::kWarn, text);
}

// READ_GAINS: every slot with a servo, as it is now (disarmed: nothing is written).
void ReportGains() {
  for (size_t j = 0; j < kJ; ++j) {
    if (kBipedServoIds[j] == 0) continue;
    em3::Gains now;
    const bool ok = g_bus.ReadGains(kBipedServoIds[j], &now);
    SendServoGains(j, ok ? &now : nullptr, 0);
  }
}

// ---- protocol -------------------------------------------------------------

void HandleIncoming(const Incoming& frame, uint32_t now_us) {
#ifdef BIPED_AUTOSTART
  if (frame.type == MsgType::kCommand &&
      frame.command.command == static_cast<uint8_t>(Command::kReadRunLog)) {
    const bool safe = g_safety.mode() != Mode::kArmed && !g_torque_on && g_torque_off_pending == 0;
    const bool started = safe && g_run_log.StartExport();
    SendAck(frame.command.seq, MsgType::kCommand, started ? AckCode::kOk : AckCode::kRejectedNotArmed);
    if (started) {
      const uint32_t header[] = {g_run_log.length(), g_run_log.crc(), g_run_log.truncated() ? 1u : 0u};
      Serial.write(reinterpret_cast<const uint8_t*>(header), sizeof(header));
    }
    return;
  }
  if (g_run_log.busy() && frame.type == MsgType::kCommand &&
      frame.command.command == static_cast<uint8_t>(Command::kArm)) {
    SendAck(frame.command.seq, MsgType::kCommand, AckCode::kRejectedNotArmed);
    return;
  }
  if (frame.type == MsgType::kCommand &&
      (frame.command.command == static_cast<uint8_t>(Command::kHello) ||
       frame.command.command == static_cast<uint8_t>(Command::kDisarm))) {
    g_auto.Stop();
    g_md_active = g_md_cmd_run = 0;
    g_md_have_cmd = false;
  } else if (g_auto.phase() != MdAutoWalk::Phase::kStopped) {
    // Ownership stays on the board until HELLO or DISARM. No mixing host actions
    // with the ramp or automatic run, and no changing calibration during countdown.
    if (frame.type != MsgType::kCommand ||
        frame.command.command != static_cast<uint8_t>(Command::kPing)) return;
  }
#endif
  switch (frame.type) {
    case MsgType::kBipedAction: {
      const AckCode code = g_safety.OnAction(frame.biped_action, now_us);
      if (code == AckCode::kOk) {
        g_action_rx_us = g_rx_us;
        WriteTargetsIfChanged();
      } else {
        SendAck(frame.biped_action.seq, MsgType::kBipedAction, code);
      }
      return;
    }
    case MsgType::kBipedLimits:
      SendAck(frame.limits.seq, MsgType::kBipedLimits, g_safety.OnLimits(frame.limits),
              g_safety.session_id());
      return;
    case MsgType::kBipedGains: {
      // For the next ARM; one already armed keeps what it set.
      AckCode code = AckCode::kOk;
      if (g_safety.mode() == Mode::kArmed) {
        code = AckCode::kRejectedArmed;
      } else {
        g_request.p = frame.gains.p;
        g_request.i = frame.gains.i;
        g_request.d = frame.gains.d;
        g_request.deadband = frame.gains.deadband;
        g_request.acc = frame.gains.acc;
        g_request.dec = frame.gains.dec;
      }
      SendAck(frame.gains.seq, MsgType::kBipedGains, code, g_safety.session_id());
      return;
    }
#ifdef BIPED_ONBOARD
    case MsgType::kBipedPolicySetup: {
      // The calibration for the on-board policy; not while armed (it would change a running policy's joints).
      AckCode code = AckCode::kRejectedArmed;
      if (g_safety.mode() != Mode::kArmed) code = g_md.Setup(frame.policy_setup);
      SendAck(frame.policy_setup.seq, MsgType::kBipedPolicySetup, code, g_safety.session_id());
      return;
    }
    case MsgType::kBipedPolicyCmd: {
      const BipedPolicyCmdFrame& c = frame.policy_cmd;
      const uint8_t run = c.run <= static_cast<uint8_t>(PolicyRun::kShadow) ? c.run : 0;
      if (!g_md_have_cmd || run != g_md_cmd_run) {
        g_md_active = run;
        g_md_reset = true;
      }
      g_md_cmd_run = run;
      g_md_cmd[0] = isfinite(c.vx) ? c.vx : 0.0f;
      g_md_cmd[1] = isfinite(c.vy) ? c.vy : 0.0f;
      g_md_cmd[2] = isfinite(c.wz) ? c.wz : 0.0f;
      g_md_cmd_us = now_us;
      g_md_have_cmd = true;
      return;
    }
#else
    case MsgType::kBipedPolicySetup:
      // Not the biped_onboard build.
      SendAck(frame.policy_setup.seq, MsgType::kBipedPolicySetup, AckCode::kUnknownType);
      return;
#endif
    case MsgType::kAction:
      // A pendulum host script talking to the biped.
      SendAck(frame.action.seq, MsgType::kAction, AckCode::kUnknownType);
      return;
    case MsgType::kCommand:
      break;
    default:
      return;
  }

  const CommandFrame& cmd = frame.command;
  const Command command = static_cast<Command>(cmd.command);
  if (command == Command::kImuCalibrate) {
    AckCode code = AckCode::kOk;
    if (g_safety.mode() == Mode::kArmed) {
      code = AckCode::kRejectedArmed;
    } else if (!g_imu_present) {
      code = AckCode::kRejectedNotArmed;
    } else {
      g_bias.Start();
      SendLog(LogLevel::kInfo, "imu bias: hold still");
    }
    SendAck(cmd.seq, MsgType::kCommand, code, g_safety.session_id());
    return;
  }
  if (command == Command::kServoSelfTest) {
    SendAck(cmd.seq, MsgType::kCommand, AckCode::kUnknownType, g_safety.session_id());
    return;
  }
  if (command == Command::kReadGains) {
    const bool armed = g_safety.mode() == Mode::kArmed;
    if (!armed) ReportGains();
    SendAck(cmd.seq, MsgType::kCommand, armed ? AckCode::kRejectedArmed : AckCode::kOk,
            g_safety.session_id());
    return;
  }

  AckCode code = g_safety.OnCommand(cmd, now_us);
  if (command == Command::kArm && code == AckCode::kOk && !ArmServos()) {
    code = AckCode::kFaultLatched;
  }
  // Torque off (DISARM, HELLO) before the ACK: the ACK then means it is off, and the
  // session's log lines reach a host that stops reading at the ACK.
  if (!g_safety.torque_should_be_on() && g_torque_on) EndSession();
  SendAck(cmd.seq, MsgType::kCommand, code, g_safety.session_id());
  if (command == Command::kHello) {
    g_decoder.Reset();
    g_request = em3::GainRequest();  // a new session starts from the defaults
#ifdef BIPED_ONBOARD
    g_md.ClearSetup();
    g_md_active = g_md_cmd_run = 0;
    g_md_have_cmd = false;
#endif
  }
}

// Takes what the Mac sent and acts on it. Between two servo reads (`actions_only`)
// an action is applied at once; anything else (ARM, DISARM, LIMITS, HELLO: they use
// the bus or change what the sweep reads) waits for the end of the sweep, and every
// frame behind it with it, so the order is kept.
void PumpSerial(bool actions_only) {
  if (g_have_deferred) {
    if (actions_only) return;
    g_have_deferred = false;
    HandleIncoming(g_deferred, micros());
#ifdef BIPED_AUTOSTART
    if (g_run_log.exporting()) return;
#endif
  }
  uint8_t buf[64];
  for (;;) {
    Incoming frame;
    while (g_decoder.Next(&frame)) {
      if (actions_only && frame.type != MsgType::kBipedAction &&
          frame.type != MsgType::kBipedPolicyCmd) {
        g_deferred = frame;
        g_have_deferred = true;
        return;
      }
      HandleIncoming(frame, micros());
#ifdef BIPED_AUTOSTART
      if (g_run_log.exporting()) return;
#endif
    }
    const int available = Serial.available();
    if (available <= 0) return;
    const size_t take = available > static_cast<int>(sizeof(buf))
                            ? sizeof(buf)
                            : static_cast<size_t>(available);
    const size_t got = Serial.readBytes(buf, take);
    if (got == 0) return;
    g_rx_us = micros();
    g_decoder.Feed(buf, got);
  }
}

// An EM3 in alarm answers a read with its error byte only: say which servo and
// what, once per change (switching the torque clears the bits).
void LogAlarm(size_t j, uint32_t alarms_before) {
  const uint8_t alarm = g_bus.alarm_count() != alarms_before ? g_bus.last_alarm() : 0;
  if (alarm == g_alarm_logged[j]) return;
  g_alarm_logged[j] = alarm;
  if (alarm == 0) return;
  char text[kLogTextMax + 1];
  snprintf(text, sizeof(text), "servo %u alarm 0x%02X%s%s%s", kBipedServoIds[j], alarm,
           (alarm & 0x01) ? " voltage" : "", (alarm & 0x04) ? " heat" : "",
           (alarm & 0x20) ? " stall" : "");
  SendLog(LogLevel::kError, text);
}

#ifdef BIPED_ONBOARD
#ifdef BIPED_AUTOSTART
void StopAuto() {
  g_auto.Stop();
  g_md_active = g_md_cmd_run = 0;
  CommandFrame off;
  off.command = static_cast<uint8_t>(Command::kDisarm);
  g_safety.OnCommand(off, micros());
  if (g_torque_on) EndSession();
  SendLogAlways(LogLevel::kWarn, "auto stopped; reset to retry");
}

void AutoStep(const BipedSample& sample, const float gravity[3], const float rate[3]) {
  using Phase = MdAutoWalk::Phase;
  const Phase before = g_auto.phase();
  if (before == Phase::kStopped || before == Phase::kIdle) return;
  float trunk[3] = {}, speed2 = 0.0f;
  const auto& setup = g_md.setup();
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) trunk[r] += setup.mount[3 * r + c] * gravity[c];
    speed2 += rate[r] * rate[r];
  }
  // Upright within 15 degrees, with little angular motion for one second.
  const bool stable = trunk[2] < -0.9659258f && speed2 < 0.25f;
  const uint16_t outside = before == Phase::kWait ? g_safety.drive_out_of_range_mask(true) : 0;
  const bool ready = before == Phase::kWait
      ? g_md.have_setup() && g_bias.calibrated() && sample.imu_ok && stable &&
        g_safety.mode() == Mode::kDisarmed && g_safety.all_pos_valid() && outside == 0 && g_state_seq != 0
      : g_safety.mode() == Mode::kArmed && sample.imu_ok;
  uint32_t now = micros();
  g_auto.Tick(now, ready, stable);
  const Phase phase = g_auto.phase();
  if (phase == Phase::kIdle) {
    // A failed preflight has not enabled torque. Let the user correct the
    // condition and make a new, explicit press instead of requiring a reset.
    if (!g_md.have_setup()) SendLogAlways(LogLevel::kWarn, "auto blocked: policy setup missing");
    if (!g_bias.calibrated()) SendLogAlways(LogLevel::kWarn, "auto blocked: IMU bias; hold still");
    if (!sample.imu_ok) SendLogAlways(LogLevel::kWarn, "auto blocked: IMU sample missing");
    if (!(trunk[2] < -0.9659258f)) SendLogAlways(LogLevel::kWarn, "auto blocked: trunk tilt >=15deg");
    if (!(speed2 < 0.25f)) SendLogAlways(LogLevel::kWarn, "auto blocked: robot moving");
    if (!g_safety.all_pos_valid()) SendLogAlways(LogLevel::kWarn, "auto blocked: servo reading missing");
    for (size_t j = 0; j < kJ; ++j) {
      if (!Has(outside, j) || !g_safety.pos_valid(j)) continue;
      char text[kLogTextMax + 1];
      snprintf(text, sizeof(text), "auto blocked: servo %u pos %u out of range",
               kBipedServoIds[j], g_safety.pos(j));
      SendLogAlways(LogLevel::kWarn, text);
    }
    if (g_safety.mode() != Mode::kDisarmed) SendLogAlways(LogLevel::kWarn, "auto blocked: not disarmed / fault");
    if (g_state_seq == 0) SendLogAlways(LogLevel::kWarn, "auto blocked: no reference frame");
    SendLogAlways(LogLevel::kInfo, "auto: idle; fix cause, press BOOT again");
    return;
  }
  if (phase == Phase::kStopped) { StopAuto(); return; }
  if (phase == Phase::kWait) return;
  if (before == Phase::kWait) {
    CommandFrame arm;
    arm.command = static_cast<uint8_t>(Command::kArm);
    if (g_safety.OnCommand(arm, now, true) != AckCode::kOk || !ArmServos()) {
      StopAuto();
      return;
    }
    for (size_t j = 0; j < kJ; ++j) g_auto_start[j] = g_safety.pos(j);
    g_auto.Armed(micros());
    SendLogAlways(LogLevel::kInfo, "auto: ramp to default pose");
    return;  // publish a fresh reference frame after the ARM readbacks
  }
  if (phase == Phase::kRamp) {
    BipedActionFrame action;
    action.seq = g_safety.last_action_seq() + 1;
    action.ref_state_seq = g_state_seq;
    float zero[kMdJoints] = {};
    memcpy(action.target, g_safety.targets(), sizeof(action.target));
    g_md.Targets(zero, action.target);
    const float a = g_auto.ramp(now);
    for (size_t j = 0; j < kJ; ++j)
      action.target[j] = static_cast<uint16_t>(lroundf(g_auto_start[j] + a *
          (static_cast<float>(action.target[j]) - g_auto_start[j])));
    if (g_safety.OnAction(action, now) != AckCode::kOk) { StopAuto(); return; }
    g_action_rx_us = now;
    return;
  }
  if (phase != before) {
    if (phase == Phase::kStand) {
      g_safety.FinishStartupRamp();
      g_md_active = g_md_cmd_run = static_cast<uint8_t>(PolicyRun::kLive);
      g_md_reset = true;
      SendLogAlways(LogLevel::kInfo, "auto: zero velocity; settle >=3s");
    } else if (phase == Phase::kWalk) {
      // Hardware comparison: X1 can remain in a standing equilibrium after
      // zero-command settling. Restart its last-action feedback at walking onset,
      // and reset q_prev to this sample to avoid an artificial velocity spike.
      g_md_reset = true;
      SendLogAlways(LogLevel::kInfo, "auto: walk vx=0.15 for 5s; policy reset");
    } else if (phase == Phase::kHold) {
      SendLogAlways(LogLevel::kInfo, "auto: walk done; stand at vx=0");
    }
  }
  g_md_cmd[0] = g_auto.vx();
  g_md_cmd[1] = g_md_cmd[2] = 0.0f;
  g_md_cmd_us = now;
  g_md_have_cmd = true;
}
#endif

// After the sweep: the policy's step from this sample (`rate`: the cycle's mean gyro, chip axes), and in a LIVE run
// its targets through BipedSafety as an action of the board's own. The caller writes them right after.
void RunPolicy(const BipedSample& sample, const float gravity[3], const float rate[3], uint32_t sweep_us) {
  g_md_report = false;
  const uint32_t now = micros();
  const float dt = g_md_have_prev_sweep ? static_cast<float>(sweep_us - g_md_prev_sweep_us) * 1e-6f : 0.0f;
  g_md_prev_sweep_us = sweep_us;
  g_md_have_prev_sweep = true;
  if (g_md_active == 0) return;
  uint8_t status = g_md_in_ram ? kPolicyFromRam : 0;
  if (now - g_md_cmd_us > kMdCmdTimeoutUs) {
    status |= kPolicyCmdStale;  // the Mac is gone: stop; a LIVE run then ends in the action timeout
    g_md_active = 0;
  }
  const bool live = g_md_active == static_cast<uint8_t>(PolicyRun::kLive);
  if (live && g_safety.mode() != Mode::kArmed) {
    status |= kPolicyNotArmed;  // never applied; ends the run (a new LIVE command restarts it)
    g_md_active = 0;
  }
  if (!g_md.have_setup()) status |= kPolicyNoSetup;
  if (!sample.imu_ok) status |= kPolicySensors;
  g_md_frame.run = g_md_active;
  g_md_frame.status = status;
  g_md_frame.policy_id = g_md.net().policy_id;
  g_md_report = true;
  if (g_md_active == 0 || !g_md.have_setup()) return;
  uint16_t counts[kJ];
  for (size_t j = 0; j < kJ; ++j) counts[j] = g_safety.pos(j);
  if (g_md_reset) {
    g_md.Reset(counts);
    g_md_reset = false;
  }
  g_md.Observe(counts, rate, gravity, dt, g_md_cmd, g_md_frame.obs);
  const uint32_t t0 = micros();
  g_md.Act(g_md_frame.obs, g_md_frame.action);
  g_md_frame.infer_us = AgeUs(micros(), t0);
  g_md_frame.dt_us = static_cast<uint16_t>(dt * 1e6f > 65535.0f ? 65535 : dt * 1e6f);
  if (!live || (status & kPolicySensors) != 0 || g_state_seq == 0) return;
  BipedActionFrame action;
  action.seq = g_safety.last_action_seq() + 1;  // after the Mac's ramp; the Mac sends none while this runs
  if (action.seq <= g_md_action_seq) action.seq = g_md_action_seq + 1;
  g_md_action_seq = action.seq;
  action.ref_state_seq = g_state_seq;  // the previous frame: sample age is measured from it, ~20 ms
  memcpy(action.target, g_safety.targets(), sizeof(action.target));
  g_md.Targets(g_md_frame.action, action.target);
  const uint32_t t_apply = micros();
  if (g_safety.OnAction(action, t_apply) == AckCode::kOk) {
    g_action_rx_us = now;  // goal_wait_us: from the end of the sweep, inference included
  } else {
    g_md_frame.status |= kPolicyRejected;
  }
}

// Prefer internal RAM, then PSRAM, then flash. Boot logs report memory and inference timing.
void StartPolicy() {
  const MdNet& flash = MdPolicyNet();
  const size_t bytes = MdNetBytes(flash);
  float obs[kMdObs] = {}, act[kMdJoints];
  uint32_t t0 = micros();
  MdForward(flash, obs, act);
  const uint32_t flash_us = micros() - t0;
  const size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  uint8_t* buf = static_cast<uint8_t*>(heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  const char* memory = "internal";
  if (buf == nullptr && psramFound()) {
    buf = static_cast<uint8_t*>(heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    memory = "psram";
  }
  uint32_t ram_us = 0;
  if (buf != nullptr) {
    MdNetToRam(flash, buf, &g_ram_net);
    g_md.set_net(&g_ram_net);
    g_md_in_ram = true;
    t0 = micros();
    MdForward(g_ram_net, obs, act);
    ram_us = micros() - t0;
  }
  char text[kLogTextMax + 1];
  snprintf(text, sizeof(text), "md %08lX %uKB %s blk %uKB", static_cast<unsigned long>(flash.policy_id),
           static_cast<unsigned>(bytes / 1024), g_md_in_ram ? memory : "FLASH", static_cast<unsigned>(largest / 1024));
  SendLogAlways(LogLevel::kInfo, text);
  snprintf(text, sizeof(text), "md infer flash %lu us ram %lu us", static_cast<unsigned long>(flash_us),
           static_cast<unsigned long>(ram_us));
  SendLogAlways(LogLevel::kInfo, text);
  snprintf(text, sizeof(text), "psram %uKB free %uKB", static_cast<unsigned>(ESP.getPsramSize() / 1024),
           static_cast<unsigned>(ESP.getFreePsram() / 1024));
  SendLogAlways(LogLevel::kInfo, text);
#ifdef BIPED_AUTOSTART
  if (g_md.Setup(MdRobotSetup()) != AckCode::kOk ||
      g_safety.OnLimits(MdRobotLimits()) != AckCode::kOk) {
    StopAuto();
    SendLogAlways(LogLevel::kError, "auto: invalid compiled calibration");
  } else {
    g_request = MdRobotGains();
    SendLogAlways(LogLevel::kInfo, "auto: idle; press BOOT to start in 3s");
  }
#endif
}
#endif

void SampleAndReport() {
  BipedSample sample;
#ifdef BIPED_SERVO_VEL
  BipedServoVelFrame vel_frame;  // biped_md: the velocity registers of this sweep
  uint16_t* const vel_out = vel_frame.vel;
#else
  uint16_t* const vel_out = nullptr;
#endif
  const uint32_t start = micros();
  sample.pos_t_us = start;
  BipedStateFrame state;
  state.cycle_us = g_have_sweep ? AgeUs(start, g_sweep_us) : 0;
  g_sweep_us = start;
  g_have_sweep = true;
  for (size_t j = 0; j < kJ; ++j) state.read_us[j] = kReadUsNone;
  uint32_t bus_us = 0, imu_us = 0, host_us = 0;
  uint8_t volt_min = 0;
  // Only the slots in use: before the limits every slot with a servo (monitoring),
  // after them the driven and held ones; an off slot is left alone.
  const uint16_t read = g_safety.active_mask();
  for (size_t j = 0; j < kJ; ++j) {
    if (!Has(read, j) || kBipedServoIds[j] == 0) continue;
    uint16_t counts = 0;
    uint8_t volt = 0, temp = 0;
    // A request right after a goal SYNC WRITE goes unanswered: wait that out here
    // (em3::kQuietAfterUnansweredUs), so read_us is when the request really goes out.
    const uint32_t t_wait = micros();
    g_bus.WaitQuiet();
    uint32_t t = micros();
    state.read_us[j] = AgeUs(t, start);
    const uint32_t alarms = g_bus.alarm_count();
    bool ok = g_bus.ReadStatus(kBipedServoIds[j], &counts, &volt, &temp, vel_out ? vel_out + j : nullptr);
    const uint16_t bit = static_cast<uint16_t>(1u << j);
    if (!ok && g_bus.alarm_count() == alarms) {
      // No answer: once more, at once, so that one lost reply does not cost the
      // cycle's position. Not for a servo in alarm (it answers the same again) or one
      // that did not answer last cycle either (unpowered: a second 1.5 ms timeout).
      ++g_read_missed[j];
      if (!Has(g_read_failed, j)) {
        t = micros();
        state.read_us[j] = AgeUs(t, start);
        ok = g_bus.ReadStatus(kBipedServoIds[j], &counts, &volt, &temp, vel_out ? vel_out + j : nullptr);
      }
      if (!ok) ++g_read_lost[j];
    }
    g_read_failed = static_cast<uint16_t>(ok ? g_read_failed & ~bit : g_read_failed | bit);
    LogAlarm(j, alarms);
    if (ok) {
      g_temp[j] = temp;
      g_volt[j] = volt;
      if (volt > 0 && (volt_min == 0 || volt < volt_min)) volt_min = volt;
      if (PlausibleStep(j, counts, t)) {
        sample.pos_ok[j] = true;
        sample.pos[j] = counts;
      } else {
        char text[kLogTextMax + 1];
        snprintf(text, sizeof(text), "slot %u jump %u->%u rejected", static_cast<unsigned>(j),
                 g_last_counts[j], counts);
        SendLog(LogLevel::kError, text);
      }
      // Re-baseline either way, so a genuine jump is not rejected forever.
      g_last_counts[j] = counts;
      g_last_counts_t[j] = t;
      g_have_counts[j] = true;
    }
    // Keep the filter fed through the bus reads, and take any action the Mac sent.
    const uint32_t t_read = micros();
    bus_us += t_read - t_wait;
    PollImu();
    const uint32_t t_imu = micros();
    imu_us += t_imu - t_read;
    PumpSerial(true);
    host_us += micros() - t_imu;
  }

  const uint32_t now = micros();
  float gravity[3] = {0.0f, 0.0f, -1.0f};
  if (g_imu_present && g_filter_ready && now - g_imu_last_us <= kImuFreshUs) {
    GravityChip(gravity);
    sample.imu_ok = true;
    sample.imu_t_us = g_imu_last_us;
    for (int k = 0; k < 3; ++k) sample.gravity[k] = gravity[k];
  }
  // The cycle's mean rate: the state frame's gyro, and the on-board policy's.
  float rate[3];
  for (int k = 0; k < 3; ++k) {
    rate[k] = g_gyro_sum_s > 0.0f ? g_gyro_sum[k] / g_gyro_sum_s : g_gyro[k];
    g_gyro_sum[k] = 0.0f;
  }
  g_gyro_sum_s = 0.0f;

  g_safety.OnSample(sample, now);
  if (!g_safety.torque_should_be_on() && g_torque_on) EndSession();
  RetryTorqueOff();
#ifdef BIPED_ONBOARD
#ifdef BIPED_AUTOSTART
  AutoStep(sample, gravity, rate);
#endif
  RunPolicy(sample, gravity, rate, start);
#endif
  WriteTargetsIfChanged();

  if (g_safety.fault() != g_reported_fault) {
    g_reported_fault = g_safety.fault();
    if (g_reported_fault != Fault::kNone) {
      char text[kLogTextMax + 1];
      snprintf(text, sizeof(text), "fault %u slot %u", static_cast<unsigned>(g_reported_fault),
               static_cast<unsigned>(g_safety.fault_joint()));
      SendLog(LogLevel::kError, text);
    }
  }

  const uint32_t t_us = micros();
  state.seq = ++g_state_seq;
  state.t_us = t_us;
  state.session_id = g_safety.session_id();
  uint16_t read_mask = 0;
  for (size_t j = 0; j < kJ; ++j) {
    state.pos[j] = g_safety.pos(j);
    if (sample.pos_ok[j]) read_mask |= static_cast<uint16_t>(1u << j);
    state.target[j] = g_safety.targets()[j];
    state.temp_c[j] = g_temp[j];
  }
  state.pos_valid = read_mask;
  state.pos_age_us = AgeUs(t_us, sample.pos_t_us);
  for (int k = 0; k < 3; ++k) {
    state.gravity[k] = ToI16(gravity[k] * kGravityScale);
    state.gyro[k] = ToI16(rate[k] * kGyroScale);
  }
  state.imu_age_us = AgeUs(t_us, g_imu_last_us);
  state.action_seq = g_safety.last_action_seq();
  state.flags = g_safety.flags();
  if (g_torque_on) state.flags |= kBipedFlagTorqueOn;
  if (g_bias.calibrated()) state.flags |= kBipedFlagImuCalibrated;
  state.mode = static_cast<uint8_t>(g_safety.mode());
  state.fault = static_cast<uint8_t>(g_safety.fault());
  state.fault_joint = g_safety.fault_joint();
  state.volt_dv = volt_min;
  state.goal_t_us = g_goal_t_us;
  state.goal_wait_us = g_goal_wait_us;
  state.bus_us = bus_us > kAgeUsMax ? kAgeUsMax : static_cast<uint16_t>(bus_us);
  state.imu_us = imu_us > kAgeUsMax ? kAgeUsMax : static_cast<uint16_t>(imu_us);
  state.host_us = host_us > kAgeUsMax ? kAgeUsMax : static_cast<uint16_t>(host_us);
  state.gain_us = g_gain_us;
  state.tx_us = g_tx_us;

  g_safety.RecordStateFrame(state.seq, t_us);
  const uint32_t t_tx = micros();
  SendFrame(EncodeBipedState(state, g_tx, sizeof(g_tx)));
#ifdef BIPED_SERVO_VEL
  vel_frame.seq = state.seq;
  SendFrame(EncodeBipedServoVel(vel_frame, g_tx, sizeof(g_tx)));
#endif
#ifdef BIPED_ONBOARD
  if (g_md_report) {
    g_md_frame.seq = state.seq;
    SendFrame(EncodeBipedPolicy(g_md_frame, g_tx, sizeof(g_tx)));
  }
#endif
  // The gain readback after the frame, not before it: the Mac's next action is
  // computed from this frame.
  const uint32_t t_gain = micros();
  g_tx_us = AgeUs(t_gain, t_tx);
  CheckGainWhileArmed();
  g_gain_us = AgeUs(micros(), t_gain);
}

}  // namespace

void setup() {
#ifdef BIPED_AUTOSTART
  pinMode(kPolicyBootPin, INPUT_PULLUP);
  g_auto.Begin(micros());
  g_boot_button.Begin(micros(), digitalRead(kPolicyBootPin) == LOW);
#endif
  // Room for a burst of host frames while the loop is busy on the servo bus,
  // and for a state frame plus a log without Serial.write() blocking.
  Serial.setRxBufferSize(1024);
  Serial.setTxBufferSize(1024);
  Serial.begin(kUsbBaud);
  Serial.setTimeout(0);
  // Binary frames only on this port (src/main.cpp explains the two hooks).
  Serial.setDebugOutput(false);
  esp_log_level_set("*", ESP_LOG_NONE);

  Serial2.begin(em3::kBaud, SERIAL_8N1, kServoRxPin, kServoTxPin);
  Serial2.setTimeout(0);
  g_bus.Begin(&Serial2, kBipedServoReplyTimeoutUs);

  // Boot disarmed with the torque off, whatever the servos were doing: they are
  // powered separately and keep their torque and goal across an ESP32 reset.
  g_safety.Begin(micros(), 1);
  g_bus.BroadcastTorque(false);

  SendLog(LogLevel::kInfo, "ostrbot biped esp32 ready (v13, EM-2030)");
  g_prefs_ok = g_prefs.begin("em3base", false);
  if (!g_prefs_ok) SendLog(LogLevel::kWarn, "nvs: gains baseline not kept");
  CheckBus();
  TorqueOffAll(g_present);
  if (!StartImu()) {
    char text[kLogTextMax + 1];
    snprintf(text, sizeof(text), "imu: WHO_AM_I 0x%02X, expected 0x%02X", g_imu.who_am_i(),
             Lsm6dsv16x::kWhoAmI);
    SendLog(LogLevel::kError, text);
  }
  g_imu_retry_us = micros() + kImuRetryUs;
#ifdef BIPED_ONBOARD
  StartPolicy();
#endif
#ifdef BIPED_AUTOSTART
  if (!g_run_log.Begin()) SendLogAlways(LogLevel::kWarn, "run log unavailable: flash or PSRAM");
#endif

  esp_task_wdt_init(kWatchdogTimeoutMs / 1000 + 1, true);
  esp_task_wdt_add(nullptr);
  g_next_sample_us = micros();
}

void loop() {
  const uint32_t now = micros();
#ifdef BIPED_AUTOSTART
  if (g_run_log.exporting()) {
    uint8_t chunk[128];
    const int available = Serial.availableForWrite();
    if (available > 0) {
      const size_t capacity = static_cast<size_t>(available) < sizeof(chunk)
                                  ? static_cast<size_t>(available) : sizeof(chunk);
      const size_t count = g_run_log.ReadExport(chunk, capacity);
      if (count != 0) Serial.write(chunk, count);
    }
    esp_task_wdt_reset();
    // Leave time for the CH340 to drain each burst before sending more.
    delay(8);
    return;
  }
#endif
  PumpSerial(false);
#ifdef BIPED_AUTOSTART
  if (g_run_log.exporting()) return;
  const bool pressed = digitalRead(kPolicyBootPin) == LOW;
  if (g_boot_button.Poll(micros(), pressed)) {
    if (g_run_log.busy() || g_run_log.preparing()) {
      SendLogAlways(LogLevel::kInfo, "run log busy; try BOOT again shortly");
    } else if (g_auto.Press(micros())) {
      if (!g_run_log.Start()) SendLogAlways(LogLevel::kWarn, "run log not recording");
      SendLogAlways(LogLevel::kInfo, "auto: BOOT pressed; starting in 3s");
    } else {
      char text[kLogTextMax + 1];
      snprintf(text, sizeof(text), "auto: BOOT ignored, phase %u", static_cast<unsigned>(g_auto.phase()));
      SendLogAlways(LogLevel::kInfo, text);
    }
  }
#endif
  PollImu();

  if (static_cast<int32_t>(now - g_next_sample_us) >= 0) {
    g_next_sample_us += kBipedSamplePeriodUs;
    // Missed a cycle (bus timeouts): resynchronise, do not sprint a backlog.
    if (static_cast<int32_t>(now - g_next_sample_us) >= 0) {
      g_next_sample_us = now + kBipedSamplePeriodUs;
    }
    SampleAndReport();
#ifdef BIPED_AUTOSTART
    const auto phase = g_auto.phase();
    if (g_run_log.recording() && (phase == MdAutoWalk::Phase::kHold ||
        (!g_torque_on && (phase == MdAutoWalk::Phase::kIdle || phase == MdAutoWalk::Phase::kStopped)))) {
      g_run_log.Finish();
    }
    if (g_run_log.preparing() && g_safety.mode() != Mode::kArmed && !g_torque_on &&
        g_torque_off_pending == 0) {
      g_run_log.PrepareStep();
      if (!g_run_log.preparing()) SendLogAlways(LogLevel::kInfo, "run log preparation finished");
    }
#endif
  }

#ifdef BIPED_AUTOSTART
  // The flash slot is pre-erased. Budget one page program in the time left
  // before the next sample, with sensor/serial polling between pages.
  if (g_run_log.saving() && static_cast<int32_t>(g_next_sample_us - micros()) >= 2000) {
    const auto result = g_run_log.SaveStep();
    if (result == MdRunLog::Save::kSaved) SendLogAlways(LogLevel::kInfo, "run log saved");
    if (result == MdRunLog::Save::kFailed) SendLogAlways(LogLevel::kError, "run log flash write failed");
  }
#endif

  // An IMU that failed at boot (loose wire) is retried while nothing drives.
  if (!g_imu_present && g_safety.mode() != Mode::kArmed &&
      static_cast<int32_t>(now - g_imu_retry_us) >= 0) {
    g_imu_retry_us = now + kImuRetryUs;
    if (StartImu()) SendLog(LogLevel::kInfo, "imu: found");
  }

  esp_task_wdt_reset();
}
