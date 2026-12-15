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
//
// 2026-11-30 (docs/results/2026-11-30-wifi-firmware.md): the board's own runs are md_modes.h's (WALK = the BOOT run,
// GETUP = B, TOPRONE = C, RECOVER = A with C -> B -> A after a fall), started by BOOT or over WiFi; A, B and C are
// all compiled in (md_policies.h) and the active one is copied into internal RAM at each hand-over, with the targets
// blended over kBlendCycles. WiFi (net_server.cpp, core 0) reaches this loop only through net_bridge.h: a command
// queue drained here without blocking, a status snapshot copied out every cycle, and the DISARM flag checked at the
// top of every loop() and right after every sweep. Runs are logged into a ring of records (md_run_log.h).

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
#ifdef OSTR_BOARD_V1
#if !ARDUINO_USB_MODE || !ARDUINO_USB_CDC_ON_BOOT
#error "OSTR_BOARD_V1 talks over the S3's native USB: build with -DARDUINO_USB_MODE=1 -DARDUINO_USB_CDC_ON_BOOT=1"
#endif
#ifdef OSTR_BUS_RTS_DIR
#include <driver/uart.h>
#endif
#endif
#ifdef BIPED_ONBOARD
#include <esp_heap_caps.h>

#include "md_onboard.h"
#include "md_policies.h"  // scripts/export_md_onboard.py --a/--b/--c
#ifdef BIPED_AUTOSTART
#include <esp_app_format.h>
#include <esp_ota_ops.h>
#include <esp_random.h>
#include <freertos/queue.h>
#include <freertos/semphr.h>

#include <atomic>

#include "md_autowalk.h"   // MdBootButton
#include "md_flash_esp.h"
#include "md_modes.h"
#include "md_run_log.h"
#include "md_robot_setup.h"  // scripts/export_md_autostart.py
#include "net_bridge.h"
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

#ifdef OSTR_BOARD_V1
// ---- controller board v1 (board_config.h) ------------------------------------
// Serial is the S3's USB-Serial-JTAG (HWCDC). Its queue drains only while a host reads the port: with no
// host (board runs on the battery, or the cable in a Mac with the port closed) a full queue would make
// HWCDC::write() wait up to 100 ms per call once a host has been seen since boot (the core's default after
// the first connect). setup() sets that wait to 0 and SendFrame() queues whole frames or none.
uint32_t g_usb_tx_dropped = 0;  // frames not queued since boot: no room (no host reading)
float g_vbat_v = 0.0f;          // battery at the board (GPIO1 divider), filtered; 0 before the first read
float g_vbat_min_v = 0.0f;      // lowest g_vbat_v since the stats reset
uint32_t g_vbat_next_us = 0;
constexpr uint32_t kVbatPeriodUs = 100000;  // 10 Hz, only in slack before the next sweep
constexpr uint32_t kVbatSlackUs = 500;      // one ADC read takes tens of us
bool g_led_on = false;
// The host's OTA check (scripts/ostrbot_wifi.py ota) looks for this text in the image; the boot log prints it.
#define OSTR_BOARD_TAG "OSTRBOT_BOARD=ostr_v1;"
#endif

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
MdModes g_modes;
PoseFb g_pose_fb;                  // a POSE's standing feedback test (pose_fb.h); reset at every run's start
uint32_t g_pose_fb_us = 0;         // its previous step, for the low-pass's dt
bool g_pose_fb_stepped = false;
PoseGait g_pose_gait;              // a POSE's stepping rhythm with foot placement (pose_gait.h); reset at every run's start
uint32_t g_pose_gait_us = 0;       // its previous step, for the foot's slew
bool g_pose_gait_stepped = false;
MdBootButton g_boot_button;
MdRunLog g_run_log;
EspMdFlash g_log_flash;
uint16_t g_auto_start[kBipedSlots] = {};
// The board owns the robot from boot and from every board run's start until a USB HELLO / DISARM; then a host does.
bool g_board_owns = true;
uint32_t g_usb_rx_us = 0;          // the last USB frame that was not a PING
bool g_usb_seen = false;
constexpr uint32_t kUsbActiveUs = 2000000;
// Policies: per role (1 A, 2 B, 3 C) the source (a PSRAM copy, else flash), and the one internal-RAM buffer the
// active one runs from.
const MdNet* g_src_net[4] = {};
MdNet g_psram_net[4];
uint8_t* g_ram_buf = nullptr;
uint8_t g_ram_mask = 0;  // layers of the active policy in internal RAM (bit i: layer i)
uint8_t g_loaded_role = 0;
uint8_t g_policy_mem = 2;
uint16_t g_copy_us = 0;
bool g_skip_infer = false;         // the weights were copied this cycle: observe, hold the targets, no inference
uint16_t g_infer_max_us = 0;
// Hand-over blend: the targets go from where they were to the new policy's over kBlendCycles (0.2 s).
constexpr int kBlendCycles = 10;
uint16_t g_blend_from[kBipedSlots] = {};
int g_blend_k = -1;                // -1: no blend
bool g_blend_startup = false;      // the run started with this blend (fallen start): drop the startup bounds after
uint8_t g_logged_role = 0;
uint32_t g_hold_log_us = 0;
constexpr uint32_t kHoldLogUs = 5000000;  // a WALK run's log keeps 5 s of the final stand
// WiFi bridge (net_bridge.h).
std::atomic<bool> g_net_disarm{false};
QueueHandle_t g_cmd_q = nullptr;
SemaphoreHandle_t g_reply_sem = nullptr;
SemaphoreHandle_t g_submit_mutex = nullptr;
struct CmdEnvelope {
  NetCmd cmd;
  uint32_t gen;
};
NetReply g_reply;
volatile uint32_t g_reply_gen = 0;
uint32_t g_submit_gen = 0;
portMUX_TYPE g_status_mux = portMUX_INITIALIZER_UNLOCKED;
NetStatus g_status;
NetStatus g_stats;                 // the timing counters, kept here, copied into g_status
uint32_t g_loop_prev_us = 0;
uint32_t g_boot_id = 0;
char g_build_id[64] = "";
bool g_ota_active = false;
bool g_ota_pending = false;        // this image boots for the first time after an OTA: not yet marked valid
bool g_ota_bench = false;          // ... and may be marked valid without servo answers (ota --bench)
uint32_t g_healthy_cycles = 0;
Preferences g_net_prefs;
void ModesStep(const BipedSample& sample, const float gravity[3], const float rate[3]);
void NoteCycle(uint32_t cycle_us, uint32_t sweep_us);
void DoNetDisarm();
void PublishStatus(const float gravity[3], bool imu_ok, uint16_t pos_valid, uint8_t volt_min);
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
#ifdef OSTR_BOARD_V1
  if (len > 0) {
    if (Serial.availableForWrite() >= static_cast<int>(len)) {
      Serial.write(g_tx, len);
    } else {
      ++g_usb_tx_dropped;
    }
  }
#else
  if (len > 0) Serial.write(g_tx, len);
#endif
}

#ifdef OSTR_BOARD_V1
// Between sweeps: the status LED (lit with torque on, else a 1 Hz blink while the loop runs) and, at 10 Hz and
// only with time to spare before the next sweep, one battery reading.
void BoardIdle() {
  const bool led = g_torque_on || ((millis() / 500) & 1u) != 0;
  if (led != g_led_on) {
    g_led_on = led;
    digitalWrite(kStatusLedPin, led ? HIGH : LOW);
  }
  const uint32_t t = micros();
  if (static_cast<int32_t>(t - g_vbat_next_us) < 0 || static_cast<int32_t>(g_next_sample_us - t) < static_cast<int32_t>(kVbatSlackUs)) {
    return;
  }
  g_vbat_next_us = t + kVbatPeriodUs;
  const float v = static_cast<float>(analogReadMilliVolts(kVbatSensePin)) * 1e-3f * kVbatDivider;
  g_vbat_v = g_vbat_v == 0.0f ? v : g_vbat_v + 0.3f * (v - g_vbat_v);  // ~0.3 s time constant at 10 Hz
  if (g_vbat_min_v == 0.0f || g_vbat_v < g_vbat_min_v) g_vbat_min_v = g_vbat_v;
}
#endif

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

#ifdef BIPED_AUTOSTART
void LoadRole(uint8_t role);
bool RestoreCompiledSetup();

// NET_CONFIG over USB (scripts/wifi_provision.py): one setting into NVS, never sent back. Disarmed only.
void HandleNetConfig(const NetConfigFrame& f) {
  AckCode code = AckCode::kOk;
  const NetKey key = static_cast<NetKey>(f.key);
  if (g_safety.mode() == Mode::kArmed || g_torque_on || g_modes.active()) {
    code = AckCode::kRejectedArmed;
  } else if (!g_net_prefs.begin("ostrnet", false)) {
    code = AckCode::kBadLength;
  } else {
    char text[kNetConfigValueMax + 1] = {};
    memcpy(text, f.value, f.len);
    switch (key) {
      case NetKey::kErase: g_net_prefs.clear(); break;
      case NetKey::kSsid: g_net_prefs.putString("ssid", text); break;
      case NetKey::kPassword: g_net_prefs.putString("pass", text); break;
      case NetKey::kHostname: g_net_prefs.putString("host", text); break;
      case NetKey::kApPassword:
        if (f.len != 0 && f.len < 8) code = AckCode::kBadLength;  // WPA2 needs 8
        else g_net_prefs.putString("appass", text);
        break;
      case NetKey::kWifiMode: g_net_prefs.putString("mode", text); break;
      case NetKey::kToken:
        if (f.len != 32) code = AckCode::kBadLength;
        else g_net_prefs.putBytes("token", f.value, 32);
        break;
      case NetKey::kApply: break;
      default: code = AckCode::kUnknownType;
    }
    g_net_prefs.end();
    if (key == NetKey::kApply && code == AckCode::kOk) NetRequestApply();
  }
  SendAck(f.seq, MsgType::kNetConfig, code, f.key);
}
#endif

void HandleIncoming(const Incoming& frame, uint32_t now_us) {
#ifdef BIPED_AUTOSTART
  const bool is_cmd = frame.type == MsgType::kCommand;
  const uint8_t cmd_code = is_cmd ? frame.command.command : 0;
  if (!(is_cmd && cmd_code == static_cast<uint8_t>(Command::kPing))) {
    g_usb_rx_us = now_us;
    g_usb_seen = true;
  }
  if (is_cmd && cmd_code == static_cast<uint8_t>(Command::kReadRunLog)) {
    const bool safe = g_safety.mode() != Mode::kArmed && !g_torque_on && g_torque_off_pending == 0 &&
                      !g_modes.active() && !g_ota_active;
    const bool started = safe && g_run_log.StartExport();
    SendAck(frame.command.seq, MsgType::kCommand, started ? AckCode::kOk : AckCode::kRejectedNotArmed);
    if (started) {
      const uint32_t header[] = {g_run_log.length(), g_run_log.crc(), g_run_log.truncated() ? 1u : 0u};
      Serial.write(reinterpret_cast<const uint8_t*>(header), sizeof(header));
    }
    return;
  }
  if (frame.type == MsgType::kNetConfig) {
    HandleNetConfig(frame.net_config);
    return;
  }
  if ((g_run_log.busy() || g_ota_active) && is_cmd && cmd_code == static_cast<uint8_t>(Command::kArm)) {
    SendAck(frame.command.seq, MsgType::kCommand, AckCode::kRejectedNotArmed);
    return;
  }
  if (is_cmd && (cmd_code == static_cast<uint8_t>(Command::kHello) ||
                 cmd_code == static_cast<uint8_t>(Command::kDisarm))) {
    // The host takes over: a board run stops at once (its torque goes off with the command below).
    if (g_modes.active()) g_modes.Stop(MdReason::kHostTakeover);
    g_board_owns = false;
    g_md_active = g_md_cmd_run = 0;
    g_md_have_cmd = false;
    g_blend_k = -1;
  } else if (g_board_owns || g_modes.active()) {
    // Ownership stays on the board until HELLO or DISARM. No mixing host actions with a board run, and no
    // changing calibration during its countdown.
    if (!is_cmd || cmd_code != static_cast<uint8_t>(Command::kPing)) return;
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
#ifdef BIPED_AUTOSTART
    if (g_safety.mode() != Mode::kArmed) LoadRole(1);  // a host's BIPED_POLICY_SETUP names A
#endif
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
const char* PhaseName(MdPhase p) {
  static const char* const kNames[] = {"idle", "wait", "ramp", "stand", "walk", "hold", "toprone", "getup",
                                       "done", "stopped", "pose"};
  const unsigned i = static_cast<unsigned>(p);
  return i < sizeof(kNames) / sizeof(kNames[0]) ? kNames[i] : "?";
}

// The policy of `role` into the internal-RAM buffer (or, without one, run from its source), ~3-6 ms.
void LoadRole(uint8_t role) {
  if (role < 1 || role > 3 || g_src_net[role] == nullptr || role == g_loaded_role) return;
  const uint32_t t0 = micros();
  if (g_ram_buf != nullptr) {
    MdNetPlace(*g_src_net[role], g_ram_buf, g_ram_mask, &g_ram_net);
    g_md.set_net(&g_ram_net);
  } else {
    g_md.set_net(g_src_net[role]);
  }
  g_copy_us = AgeUs(micros(), t0);
  g_loaded_role = role;
}

// The calibration, limits and gains compiled in, for a board run after a USB session dropped them. Disarmed only.
bool RestoreCompiledSetup() {
  if (g_safety.mode() == Mode::kArmed) return false;
  LoadRole(1);
  if (g_md.Setup(MdRobotSetup()) != AckCode::kOk || g_safety.OnLimits(MdRobotLimits()) != AckCode::kOk) return false;
  g_request = MdRobotGains();
  return true;
}

// The trunk's gravity (unit, trunk axes) from the chip's, through the compiled IMU mount.
void TrunkGravity(const float chip[3], float out[3]) {
  static const BipedPolicySetupFrame kSetup = MdRobotSetup();
  const float* R = kSetup.mount;
  float n = 0.0f;
  for (int r = 0; r < 3; ++r) {
    out[r] = R[3 * r] * chip[0] + R[3 * r + 1] * chip[1] + R[3 * r + 2] * chip[2];
    n += out[r] * out[r];
  }
  n = sqrtf(n);
  if (n > 0.0f) {
    for (int r = 0; r < 3; ++r) out[r] /= n;
  } else {
    out[0] = out[1] = 0.0f;
    out[2] = -1.0f;
  }
}

MdModeInput BuildModeInput(const BipedSample& sample, const float gravity[3], const float rate[3]) {
  MdModeInput in;
  in.now_us = micros();
  in.armed = g_safety.mode() == Mode::kArmed && g_torque_on;
  in.imu_ok = sample.imu_ok;
  TrunkGravity(gravity, in.g);
  in.rate = sqrtf(rate[0] * rate[0] + rate[1] * rate[1] + rate[2] * rate[2]);
  if (g_md.have_setup()) {
    uint16_t counts[kJ];
    for (size_t j = 0; j < kJ; ++j) counts[j] = g_safety.pos(j);
    float q[kMdJoints];
    g_md.JointAngles(counts, q);
    const MdNet* b = g_src_net[2] != nullptr ? g_src_net[2] : g_src_net[1];
    float sum = 0.0f;
    for (size_t j = 0; j < 10; ++j) {
      const float d = q[j] - b->default_pose[j];
      sum += d * d;
    }
    in.pose_err_b = sqrtf(sum / 10.0f);
  }
  in.preflight_ok = g_md.have_setup() && g_bias.calibrated() && g_safety.mode() == Mode::kDisarmed &&
                    g_safety.limits_set() && g_safety.all_pos_valid() && g_safety.drive_out_of_range_mask(true) == 0 &&
                    g_state_seq != 0 && !g_ota_active;
  const uint16_t drive = g_safety.drive_mask();
  uint8_t vmin = 0;
  for (size_t j = 0; j < kJ; ++j) {
    if (!Has(drive, j)) continue;
    if (g_temp[j] > in.temp_max_c) in.temp_max_c = g_temp[j];
    if (g_volt[j] > 0 && (vmin == 0 || g_volt[j] < vmin)) vmin = g_volt[j];
    if (g_safety.pos_valid(j)) {
      const int e = static_cast<int>(g_safety.targets()[j]) - static_cast<int>(g_safety.pos(j));
      const uint16_t ae = static_cast<uint16_t>(e < 0 ? -e : e);
      if (ae > in.track_err_max) in.track_err_max = ae;
    }
  }
  in.volt_min_v = 0.1f * vmin;
  return in;
}

// Torque off at the end of a board run (its stop, a guard, a time limit, done).
void EndRun() {
  g_md_active = g_md_cmd_run = 0;
  g_blend_k = -1;
  g_blend_startup = false;
  if (g_safety.mode() == Mode::kArmed) {
    CommandFrame off;
    off.command = static_cast<uint8_t>(Command::kDisarm);
    g_safety.OnCommand(off, micros());
  }
  if (g_torque_on) EndSession();
}

void SendModeFrame() {
  BipedModeFrame f;
  f.seq = g_state_seq;
  f.t_us = micros();
  f.run = static_cast<uint8_t>(g_modes.request().kind);
  f.phase = static_cast<uint8_t>(g_modes.phase());
  f.role = static_cast<uint8_t>(g_modes.role());
  f.reason = static_cast<uint8_t>(g_modes.reason());
  f.policy_id = f.role != 0 && g_src_net[f.role] != nullptr ? g_src_net[f.role]->policy_id : 0;
  f.vx = g_modes.request().vx;
  f.wz = g_modes.request().wz;
  f.duration_ms = static_cast<uint16_t>(g_modes.request().walk_ms > 65535 ? 65535 : g_modes.request().walk_ms);
  f.source = static_cast<uint8_t>(g_modes.request().source);
  SendFrame(EncodeBipedMode(f, g_tx, sizeof(g_tx)));
  char text[kLogTextMax + 1];
  snprintf(text, sizeof(text), "run %u %s role %u reason %u att %d", f.run, PhaseName(g_modes.phase()), f.role,
           f.reason, g_modes.attempts());
  SendLogAlways(LogLevel::kInfo, text);
}

// Which policies a run kind needs, all compiled in.
bool HaveRoles(MdRunKind kind) {
  switch (kind) {
    case MdRunKind::kWalk:
    case MdRunKind::kPose: return g_src_net[1] != nullptr;  // POSE holds A's default pose
    case MdRunKind::kGetup: return g_src_net[1] != nullptr && g_src_net[2] != nullptr;
    case MdRunKind::kToprone: return g_src_net[3] != nullptr;
    case MdRunKind::kRecover: return g_src_net[1] && g_src_net[2] && g_src_net[3];
    default: return false;
  }
}

// Starts a board run (BOOT or WiFi). Refusal reasons go into `why`. While the log's space is still being erased the
// start is refused (as BOOT was since 2026-11-12); with the log full (unseen runs in the way) only `allow_unlogged`
// runs, unrecorded (BOOT always: it has no other way to say so; WiFi with nolog=1).
bool StartRun(const MdRunRequest& r, char* why, size_t why_len, bool allow_unlogged) {
  const uint32_t now = micros();
  if (!MdModes::Valid(r)) return snprintf(why, why_len, "bad request"), false;
  if (!HaveRoles(r.kind)) return snprintf(why, why_len, "policy not built in"), false;
  if (g_ota_active) return snprintf(why, why_len, "ota in progress"), false;
  if (g_run_log.saving() || g_run_log.exporting() || (g_run_log.ok() && g_run_log.preparing() && !g_run_log.full())) {
    return snprintf(why, why_len, "run log busy (saving/erasing); retry in a few s"), false;
  }
  if (g_run_log.full() && !allow_unlogged) {
    return snprintf(why, why_len, "run log full: list/download runs first, or nolog=1"), false;
  }
  if (g_safety.mode() == Mode::kFault) return snprintf(why, why_len, "fault latched; clear it first"), false;
  if (g_safety.mode() == Mode::kArmed || g_torque_on) return snprintf(why, why_len, "armed"), false;
  if (g_usb_seen && now - g_usb_rx_us < kUsbActiveUs) return snprintf(why, why_len, "usb host active"), false;
  if (g_modes.active()) return snprintf(why, why_len, "a run is active"), false;
  if (!g_board_owns || !g_md.have_setup() || !g_safety.limits_set()) {
    if (!RestoreCompiledSetup()) return snprintf(why, why_len, "compiled setup refused"), false;
  }
  // The rhythm's leg table was made around one pose: the pose this build holds (A's default pose) must be it.
  if (r.gait.any() && !(g_src_net[1] && PoseGait::PoseMatches(g_src_net[1]->default_pose))) {
    return snprintf(why, why_len, "gait: the leg table is for another pose"), false;
  }
  if (!g_modes.Start(r, now)) return snprintf(why, why_len, "refused in phase %s", PhaseName(g_modes.phase())), false;
  g_board_owns = true;
  // Every board run arms with the compiled gains; a POSE may bring its own P / D for that one hold.
  g_request = MdRobotGains();
  if (r.kind == MdRunKind::kPose) {
    if (r.pose_p != 0) g_request.p = r.pose_p;
    if (r.pose_d != 0) g_request.d = r.pose_d;
    if (r.pose_p != 0 || r.pose_d != 0) {
      char text[kLogTextMax + 1];
      snprintf(text, sizeof(text), "pose: this hold arms with P %u D %u", g_request.p, g_request.d);
      SendLogAlways(LogLevel::kWarn, text);
    }
    if (r.feet_fwd_deg != 0.0f) {
      char text[kLogTextMax + 1];
      snprintf(text, sizeof(text), "pose: feet %+.1f deg forward (hips+ankles)", static_cast<double>(r.feet_fwd_deg));
      SendLogAlways(LogLevel::kWarn, text);
    }
    if (r.neck_back_deg != 0.0f) {
      char text[kLogTextMax + 1];
      snprintf(text, sizeof(text), "pose: neck %+.1f deg back", static_cast<double>(r.neck_back_deg));
      SendLogAlways(LogLevel::kWarn, text);
    }
  }
  // The standing feedback test rides on a POSE only (MdModes::Valid); every run starts it afresh, off unless asked.
  g_pose_fb.Reset(r.fb);
  g_pose_fb_stepped = false;
  g_pose_gait.Reset(r.gait);   // the stepping rhythm: the same, and never together with the feedback test
  g_pose_gait_stepped = false;
  const uint32_t ids[3] = {g_src_net[1] ? g_src_net[1]->policy_id : 0, g_src_net[2] ? g_src_net[2]->policy_id : 0,
                           g_src_net[3] ? g_src_net[3]->policy_id : 0};
  if (!g_run_log.Start(static_cast<uint8_t>(r.kind), static_cast<uint8_t>(r.source), millis(), ids)) {
    SendLogAlways(LogLevel::kWarn, g_run_log.full() ? "run log FULL: list/download runs; not recording"
                                                    : "run log not ready: not recording");
  }
  if (r.fb.any()) {  // after the record has started: the test's parameters belong in it (scripts/pose_fb_log.py)
    char text[kLogTextMax + 1];
    snprintf(text, sizeof(text), "pose fb: %s kp %+.3f kd %+.4f hp %u ms", r.fb.pair == PoseFb::kHip ? "hip" : "ankle",
             static_cast<double>(r.fb.kp), static_cast<double>(r.fb.kd), r.fb.hp_ms);
    SendLogAlways(LogLevel::kWarn, text);
    snprintf(text, sizeof(text), "pose fb: pulse %+.2f deg %u ms every %u", static_cast<double>(r.fb.pulse_deg),
             r.fb.pulse_ms, r.fb.pulse_every_ms);
    SendLogAlways(LogLevel::kWarn, text);
  }
  if (r.gait.any()) {  // the rhythm's parameters, in the record (lines of at most kLogTextMax characters)
    const PoseGaitParams& g = r.gait;
    char text[kLogTextMax + 1];
    snprintf(text, sizeof(text), "pose gait: f %u push %.2f lift %.2f", g.f_mhz, static_cast<double>(g.push_mm),
             static_cast<double>(g.lift_mm));
    SendLogAlways(LogLevel::kWarn, text);
    snprintf(text, sizeof(text), "pose gait: w %u d %u w %u ramp %u", g.push_w, g.lift_d, g.lift_w, g.ramp_ms);
    SendLogAlways(LogLevel::kWarn, text);
    snprintf(text, sizeof(text), "pose gait: roll %+.2f ph %u", static_cast<double>(g.roll_deg), g.roll_ph_deg);
    SendLogAlways(LogLevel::kWarn, text);
    snprintf(text, sizeof(text), "pose step: kp %+.2f kd %+.2f ki %+.2f x %.1f", static_cast<double>(g.kp),
             static_cast<double>(g.kd), static_cast<double>(g.ki), static_cast<double>(g.x_max_mm));
    SendLogAlways(LogLevel::kWarn, text);
  }
  g_logged_role = 0;
  g_hold_log_us = 0;
  return true;
}

// A POSE with the standing feedback test, once the pose is reached: this cycle's offset as an action of the held
// policy's (rad around its default pose over its action scale), so MdOnboard::Targets turns it into counts the same
// way as a policy's output. The trunk's pitch and pitch rate are the policy's own observation of them: gravity and
// the cycle's mean gyro through the IMU mount.
void PoseFbAction(const float gravity[3], const float rate[3], uint32_t now, float action[kMdJoints]) {
  float g[3];
  TrunkGravity(gravity, g);
  static const BipedPolicySetupFrame kSetup = MdRobotSetup();
  const float* R = kSetup.mount;
  const float pitch = atan2f(g[0], -g[2]);
  const float pitch_rate = R[3] * rate[0] + R[4] * rate[1] + R[5] * rate[2];
  const float dt = g_pose_fb_stepped ? static_cast<float>(now - g_pose_fb_us) * 1e-6f : 0.02f;
  g_pose_fb_us = now;
  g_pose_fb_stepped = true;
  const float u = g_pose_fb.Step(g_modes.phase_age_us(now) / 1000u, pitch, pitch_rate, dt);
  if (g_pose_fb.just_on()) {
    char text[kLogTextMax + 1];
    snprintf(text, sizeof(text), "pose fb on: pitch0 %+.2f deg", static_cast<double>(g_pose_fb.pitch0() * 57.29578f));
    SendLogAlways(LogLevel::kInfo, text);
  }
  const float scale = g_md.net().action_scale;
  if (!(scale > 0.0f) || !isfinite(u)) return;
  int left, right;
  float sign_left, sign_right;
  PoseFb::Joints(g_pose_fb.params().pair, &left, &right, &sign_left, &sign_right);
  action[left] = sign_left * u / scale;
  action[right] = sign_right * u / scale;
}

// A POSE's feet_fwd (MdRunRequest, 2026-12-10), through the ramp and the hold: both legs turned about the hip pitch
// axes, each hip pitch and its ankle by the same angle, so the soles keep their angle to the trunk. ADDED to the
// action (the feedback test assigns its pair's entries, so this goes after it). Policy joint order (md_onboard.h):
// left hip yaw, roll, pitch (2), knee, ankle (4), then the right leg (7, 9); the legs mirror each other, so "feet
// forward" turns each hip pitch towards zero and its ankle by the same angle the same way.
void PoseFeetAction(float feet_fwd_deg, float action[kMdJoints]) {
  const float scale = g_md.net().action_scale;
  const float x = feet_fwd_deg * 0.017453293f;
  if (!(scale > 0.0f) || !isfinite(x)) return;
  const float* pose = g_md.net().default_pose;
  const float left = (pose[2] >= 0.0f ? -x : x) / scale, right = (pose[7] >= 0.0f ? -x : x) / scale;
  action[2] += left;
  action[4] += left;
  action[7] += right;
  action[9] += right;
}

// A POSE's neck_back (MdRunRequest, 2026-12-10), through the ramp and the hold: the neck pitch (policy joint 10;
// negative neck_pitch = head back in the v17 model) moved back by that angle, ADDED like PoseFeetAction's.
void PoseNeckAction(float neck_back_deg, float action[kMdJoints]) {
  const float scale = g_md.net().action_scale;
  const float x = neck_back_deg * 0.017453293f;
  if (!(scale > 0.0f) || !isfinite(x)) return;
  action[10] -= x / scale;
}

// The neck_back / feet_fwd a POSE holds now: the request's at ARM, then slewed towards the request each cycle, so a
// /pose_adjust during the hold (keyboard tuning on the rig, 2026-12-10) moves the joints at 10 deg/s, not in a step.
float g_pose_neck_now = 0.0f, g_pose_feet_now = 0.0f;
constexpr float kPoseAdjStepDeg = 0.2f;   // per 20 ms cycle: 10 deg/s

float SlewTo(float now, float target, float step) {
  return target > now + step ? now + step : target < now - step ? now - step : target;
}

// A POSE with the stepping rhythm, once the pose is reached: this cycle's joint offsets as an action, as
// PoseFbAction's; the same pitch and pitch rate.
void PoseGaitAction(const float gravity[3], const float rate[3], uint32_t now, float action[kMdJoints]) {
  float g[3];
  TrunkGravity(gravity, g);
  static const BipedPolicySetupFrame kSetup = MdRobotSetup();
  const float* R = kSetup.mount;
  const float pitch = atan2f(g[0], -g[2]);
  const float pitch_rate = R[3] * rate[0] + R[4] * rate[1] + R[5] * rate[2];
  const float dt = g_pose_gait_stepped ? static_cast<float>(now - g_pose_gait_us) * 1e-6f : 0.02f;
  g_pose_gait_us = now;
  g_pose_gait_stepped = true;
  float offs[PoseGait::kJoints];
  g_pose_gait.Step(g_modes.phase_age_us(now) / 1000u, pitch, pitch_rate, dt, offs);
  if (g_pose_gait.just_on()) {
    char text[kLogTextMax + 1];
    snprintf(text, sizeof(text), "pose gait on: pitch0 %+.2f deg", static_cast<double>(g_pose_gait.pitch0() * 57.29578f));
    SendLogAlways(LogLevel::kInfo, text);
  }
  const float scale = g_md.net().action_scale;
  if (!(scale > 0.0f)) return;
  for (size_t j = 0; j < kMdJoints && j < static_cast<size_t>(PoseGait::kJoints); ++j) {
    if (isfinite(offs[j])) action[j] = offs[j] / scale;
  }
}

// The run's step after the sweep: the mode machine's output turned into ARM, ramp, hand-over, command, torque off.
void ModesStep(const BipedSample& sample, const float gravity[3], const float rate[3]) {
  const MdPhase before = g_modes.phase();
  const MdModeInput in = BuildModeInput(sample, gravity, rate);
  const MdModeOutput out = g_modes.Tick(in);
  const uint32_t now = in.now_us;
  if (g_modes.TakeChanged()) {
    SendModeFrame();
    if (before == MdPhase::kWait && g_modes.reason() == MdReason::kPreflight) {
      // A failed start gate never enabled torque: say why, a new start can follow.
      if (!g_md.have_setup()) SendLogAlways(LogLevel::kWarn, "run blocked: policy setup missing");
      if (!g_bias.calibrated()) SendLogAlways(LogLevel::kWarn, "run blocked: IMU bias; hold still");
      if (!sample.imu_ok) SendLogAlways(LogLevel::kWarn, "run blocked: IMU sample missing");
      if (in.rate >= MdModes::kStableRate) SendLogAlways(LogLevel::kWarn, "run blocked: robot moving");
      if (!g_safety.all_pos_valid()) SendLogAlways(LogLevel::kWarn, "run blocked: servo reading missing");
      const uint16_t outside = g_safety.drive_out_of_range_mask(true);
      for (size_t j = 0; j < kJ; ++j) {
        if (!Has(outside, j) || !g_safety.pos_valid(j)) continue;
        char text[kLogTextMax + 1];
        snprintf(text, sizeof(text), "run blocked: servo %u pos %u out of range", kBipedServoIds[j], g_safety.pos(j));
        SendLogAlways(LogLevel::kWarn, text);
      }
      if (g_safety.mode() != Mode::kDisarmed) SendLogAlways(LogLevel::kWarn, "run blocked: not disarmed / fault");
      char text[kLogTextMax + 1];
      snprintf(text, sizeof(text), "run blocked: kind %u tilt %d deg; fix, start again",
               static_cast<unsigned>(g_modes.request().kind), static_cast<int>(acosf(fmaxf(-1.0f, fminf(1.0f, -in.g[2]))) * 57.3f));
      SendLogAlways(LogLevel::kInfo, text);
    }
  }
  if (out.disarm) {
    EndRun();
    return;
  }
  if (out.arm) {
    BipedRunLimits run;
    if (g_modes.request().kind != MdRunKind::kWalk && g_modes.request().kind != MdRunKind::kPose) {
      run.tilt_check = false;     // B / C turn the trunk past 90 deg; md_modes.h's limits and guards instead
      run.expanded_margin = true;
    }
    LoadRole(static_cast<uint8_t>(out.role));
    CommandFrame arm;
    arm.command = static_cast<uint8_t>(Command::kArm);
    if (g_safety.SetRunLimits(run) != AckCode::kOk || g_safety.OnCommand(arm, now, out.arm_expanded) != AckCode::kOk ||
        !ArmServos()) {
      SendLogAlways(LogLevel::kError, "run: ARM refused");
      g_modes.Stop(MdReason::kArmFailed);
      EndRun();
      return;
    }
    for (size_t j = 0; j < kJ; ++j) g_auto_start[j] = g_safety.pos(j);
    g_pose_neck_now = g_modes.request().neck_back_deg;   // the ramp heads straight for the requested pose
    g_pose_feet_now = g_modes.request().feet_fwd_deg;
    g_modes.Armed(micros());
    g_md_reset = true;
    if (out.handover) {  // a fallen start: the policy from the next cycle, blended in from the measured joints
      memcpy(g_blend_from, g_safety.targets(), sizeof(g_blend_from));
      g_blend_k = 0;
      g_blend_startup = true;
    }
    return;  // publish a fresh reference frame after the ARM readbacks (an action now would be stale)
  }
  if (!g_modes.running()) {
    g_md_active = 0;
    return;
  }
  const uint8_t role = static_cast<uint8_t>(out.role);
  if (role != g_logged_role) {
    g_run_log.NoteRole(role);
    g_logged_role = role;
  }
  if (out.ramp_done) g_safety.FinishStartupRamp();
  if (out.ramp) {  // the ramp to the role's default pose; POSE stays there (alpha 1)
    LoadRole(role);
    BipedActionFrame action;
    action.seq = g_safety.last_action_seq() + 1;
    action.ref_state_seq = g_state_seq;
    float offset[kMdJoints] = {};   // none: the pose itself; a POSE's feedback test adds its pair's
    if (g_modes.phase() == MdPhase::kPose && g_pose_fb.params().any()) PoseFbAction(gravity, rate, now, offset);
    if (g_modes.phase() == MdPhase::kPose && g_pose_gait.params().any()) PoseGaitAction(gravity, rate, now, offset);
    if (g_modes.request().kind == MdRunKind::kPose) {
      g_pose_neck_now = SlewTo(g_pose_neck_now, g_modes.request().neck_back_deg, kPoseAdjStepDeg);
      g_pose_feet_now = SlewTo(g_pose_feet_now, g_modes.request().feet_fwd_deg, kPoseAdjStepDeg);
      if (g_pose_feet_now != 0.0f) PoseFeetAction(g_pose_feet_now, offset);
      if (g_pose_neck_now != 0.0f) PoseNeckAction(g_pose_neck_now, offset);
    }
    memcpy(action.target, g_safety.targets(), sizeof(action.target));
    g_md.Targets(offset, action.target);
    const float a = out.ramp_alpha;
    for (size_t j = 0; j < kJ; ++j)
      action.target[j] = static_cast<uint16_t>(lroundf(g_auto_start[j] + a *
          (static_cast<float>(action.target[j]) - g_auto_start[j])));
    if (g_safety.OnAction(action, now) != AckCode::kOk) {
      g_modes.Stop(MdReason::kFault);
      return;
    }
    g_action_rx_us = now;
    g_md_active = 0;
    return;
  }
  if (out.reset) g_md_reset = true;
  if (out.handover) {
    if (role != g_loaded_role) {
      LoadRole(role);
      g_skip_infer = true;  // the copy took this cycle's inference time
    }
    g_md.Handover();
    memcpy(g_blend_from, g_safety.targets(), sizeof(g_blend_from));
    g_blend_k = 0;
  }
  g_md_active = g_md_cmd_run = role != 0 ? static_cast<uint8_t>(PolicyRun::kLive) : 0;
  g_md_cmd[0] = out.cmd[0];
  g_md_cmd[1] = out.cmd[1];
  g_md_cmd[2] = out.cmd[2];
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
  g_md_frame.dt_us = static_cast<uint16_t>(dt * 1e6f > 65535.0f ? 65535 : dt * 1e6f);
#ifdef BIPED_AUTOSTART
  // The cycle the weights were copied into RAM: observed (the joint speed keeps its reading), no inference, the
  // targets held (an action all the same: the 100 ms action timeout stays fresh).
  const bool skip = g_skip_infer;
  g_skip_infer = false;
  if (skip) {
    memset(g_md_frame.action, 0, sizeof(g_md_frame.action));
    g_md_frame.infer_us = 0;
  }
#else
  const bool skip = false;
#endif
  if (!skip) {
    const uint32_t t0 = micros();
    g_md.Act(g_md_frame.obs, g_md_frame.action);
    g_md_frame.infer_us = AgeUs(micros(), t0);
#ifdef BIPED_AUTOSTART
    if (g_md_frame.infer_us > g_infer_max_us) g_infer_max_us = g_md_frame.infer_us;
#endif
  }
  if (!live || (status & kPolicySensors) != 0 || g_state_seq == 0) return;
  BipedActionFrame action;
  action.seq = g_safety.last_action_seq() + 1;  // after the Mac's ramp; the Mac sends none while this runs
  if (action.seq <= g_md_action_seq) action.seq = g_md_action_seq + 1;
  g_md_action_seq = action.seq;
  action.ref_state_seq = g_state_seq;  // the previous frame: sample age is measured from it, ~20 ms
  memcpy(action.target, g_safety.targets(), sizeof(action.target));
  if (!skip) g_md.Targets(g_md_frame.action, action.target);
#ifdef BIPED_AUTOSTART
  // Hand-over: from the targets at the switch to the new policy's, linearly over kBlendCycles (the policies have
  // their own default poses; no jump). Only the policy joints' slots: held slots are BipedSafety's.
  if (g_blend_k >= 0 && !skip) {
    const float a = static_cast<float>(g_blend_k + 1) / kBlendCycles;
    const uint8_t* slot = g_md.setup().slot;
    for (size_t j = 0; j < kMdJoints; ++j) {
      const size_t k = slot[j];
      action.target[k] = static_cast<uint16_t>(lroundf(g_blend_from[k] + a * (static_cast<float>(action.target[k]) -
                                                                                  g_blend_from[k])));
    }
    if (++g_blend_k >= kBlendCycles) {
      g_blend_k = -1;
      if (g_blend_startup) {
        g_safety.FinishStartupRamp();  // the measured start is behind: targets within the normal limits again
        g_blend_startup = false;
      }
    }
  }
#endif
  const uint32_t t_apply = micros();
  if (g_safety.OnAction(action, t_apply) == AckCode::kOk) {
    g_action_rx_us = now;  // goal_wait_us: from the end of the sweep, inference included
  } else {
    g_md_frame.status |= kPolicyRejected;
  }
}

#ifdef BIPED_AUTOSTART

// Policies (md_policies.h): every role gets a PSRAM copy (else runs from flash). Then the WiFi driver takes its
// internal RAM (NetStart / NetWaitDriver), and only after that PlacePolicies gives the active policy as many of its
// layers in internal RAM as fit with kWifiReserve left over, the biggest gain first (2026-12-01 on the board: all in
// internal RAM 7.5 ms, layers 1+2 8.0 ms, layer 1 8.8 ms, all in PSRAM 10.3 ms; all four left WiFi 42 KB and its
// driver did not start).
constexpr size_t kWifiReserve = 72 * 1024;

void StartPolicy() {
  for (uint8_t r = 1; r <= 3; ++r) {
    const MdNet* net = MdOnboardNet(r);
    if (net == nullptr) continue;
    g_src_net[r] = net;
    if (psramFound()) {
      uint8_t* buf = static_cast<uint8_t*>(heap_caps_malloc(MdNetBytes(*net), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
      if (buf != nullptr) {
        MdNetToRam(*net, buf, &g_psram_net[r]);
        g_src_net[r] = &g_psram_net[r];
      }
    }
  }
  g_md.set_net(g_src_net[1]);
  g_loaded_role = 1;
  char text[kLogTextMax + 1];
  for (uint8_t r = 1; r <= 3; ++r) {
    if (g_src_net[r] == nullptr) continue;
    snprintf(text, sizeof(text), "md %c %08lX %uKB%s", "?ABC"[r], static_cast<unsigned long>(g_src_net[r]->policy_id),
             static_cast<unsigned>(MdNetBytes(*g_src_net[r]) / 1024), g_src_net[r] == &g_psram_net[r] ? " psram" : " flash");
    SendLogAlways(LogLevel::kInfo, text);
  }
}

void PlacePolicies(bool wifi_up) {
  static const uint8_t kMasks[] = {0x0F, 0x06, 0x02, 0x00};  // all; layers 1+2; layer 1; none
  const size_t free_int = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  const size_t block = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  for (uint8_t m : kMasks) {
    size_t need = 0;
    for (uint8_t r = 1; r <= 3; ++r) {
      if (g_src_net[r] != nullptr && MdNetBytesMasked(*g_src_net[r], m) > need) need = MdNetBytesMasked(*g_src_net[r], m);
    }
    if (m == 0 || need > block || free_int < need + kWifiReserve) continue;
    g_ram_buf = static_cast<uint8_t*>(heap_caps_malloc(need, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    if (g_ram_buf != nullptr) {
      g_ram_mask = m;
      break;
    }
  }
  g_policy_mem = g_ram_mask == 0x0F ? 0 : g_ram_mask != 0 ? 1 : (g_src_net[1] == &g_psram_net[1] ? 1 : 2);
  g_loaded_role = 0;
  LoadRole(1);
  g_md_in_ram = g_ram_mask != 0;
  float obs[kMdObs] = {}, act[kMdJoints];
  uint32_t t0 = micros();
  MdForward(g_md.net(), obs, act);
  const uint32_t us = micros() - t0;
  char text[kLogTextMax + 1];
  snprintf(text, sizeof(text), "md layers int 0x%X infer %lu us copy %u us", g_ram_mask, static_cast<unsigned long>(us),
           g_copy_us);
  SendLogAlways(LogLevel::kInfo, text);
  snprintf(text, sizeof(text), "int free %uKB->%uKB wifi %s", static_cast<unsigned>(free_int / 1024),
           static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024), wifi_up ? "up" : "DOWN");
  SendLogAlways(LogLevel::kInfo, text);
  if (!RestoreCompiledSetup()) {
    SendLogAlways(LogLevel::kError, "auto: invalid compiled calibration");
  } else {
    SendLogAlways(LogLevel::kInfo, "auto: idle; press BOOT to start in 3s");
  }
}
#else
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
}
#endif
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
#ifdef BIPED_AUTOSTART
      ++g_stats.read_missed;
#endif
      if (!Has(g_read_failed, j)) {
        t = micros();
        state.read_us[j] = AgeUs(t, start);
        ok = g_bus.ReadStatus(kBipedServoIds[j], &counts, &volt, &temp, vel_out ? vel_out + j : nullptr);
      }
      if (!ok) {
        ++g_read_lost[j];
#ifdef BIPED_AUTOSTART
        ++g_stats.read_lost;
#endif
      }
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
  NoteCycle(state.cycle_us, now - start);
  // A WiFi DISARM that arrived during the sweep acts here, before anything is computed from it.
  if (g_net_disarm.load()) DoNetDisarm();
  ModesStep(sample, gravity, rate);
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
#ifdef BIPED_AUTOSTART
  PublishStatus(gravity, sample.imu_ok, read_mask, volt_min);
#endif
}

#ifdef BIPED_AUTOSTART
// ---- WiFi bridge, control-task side ---------------------------------------------

// The OTA image boots for the first time: marked valid once the control loop has run 5 s with the IMU and the servo
// bus up (at least one servo answered at boot; with `ota --bench` that one is waived); else after 60 s, or at any
// reboot before that, the bootloader goes back to the previous image.
void OtaHealth(bool imu_ok) {
  if (!g_ota_pending) return;
  const bool healthy = g_imu_present && imu_ok && (g_present != 0 || g_ota_bench);
  g_healthy_cycles = healthy ? g_healthy_cycles + 1 : 0;
  if (g_healthy_cycles >= 250) {
    const esp_err_t err = esp_ota_mark_app_valid_cancel_rollback();
    g_ota_pending = false;
    SendLogAlways(err == ESP_OK ? LogLevel::kInfo : LogLevel::kError,
                  err == ESP_OK ? "ota: new image marked valid" : "ota: mark valid failed");
    if (g_net_prefs.begin("ostrnet", false)) {
      g_net_prefs.remove("otabench");
      g_net_prefs.end();
    }
  } else if (millis() > 60000 && g_safety.mode() != Mode::kArmed) {
    SendLogAlways(LogLevel::kError, "ota: not healthy in 60 s: rolling back");
    delay(50);
    esp_ota_mark_app_invalid_rollback_and_reboot();
  }
}

void NoteCycle(uint32_t cycle_us, uint32_t sweep_us) {
  NetStatus& st = g_stats;
  if (cycle_us == 0) return;
  if (st.cycles == 0 || cycle_us < st.cycle_min_us) st.cycle_min_us = cycle_us;
  if (cycle_us > st.cycle_max_us) st.cycle_max_us = cycle_us;
  ++st.cycles;
  st.cycle_sum_us += cycle_us;
  st.cycle_sq_sum += static_cast<uint64_t>(cycle_us) * cycle_us;
  if (cycle_us > 21000) ++st.cycle_over_21ms;
  if (cycle_us > 25000) ++st.cycle_over_25ms;
  if (cycle_us > 40000) ++st.cycle_over_40ms;
  if (sweep_us > st.sweep_max_us) st.sweep_max_us = sweep_us;
}

void ResetStats() {
  g_stats = NetStatus();
  g_stats.stats_since_ms = millis();
  g_infer_max_us = 0;
#ifdef OSTR_BOARD_V1
  g_vbat_min_v = g_vbat_v;
#endif
}

void PublishStatus(const float gravity[3], bool imu_ok, uint16_t pos_valid, uint8_t volt_min) {
  NetStatus st = g_stats;
  st.uptime_ms = millis();
  st.state_seq = g_state_seq;
  st.safety_mode = static_cast<uint8_t>(g_safety.mode());
  st.fault = static_cast<uint8_t>(g_safety.fault());
  st.fault_joint = g_safety.fault_joint();
  st.torque_on = g_torque_on;
  st.limits_set = g_safety.limits_set();
  st.imu_ok = imu_ok;
  st.imu_calibrated = g_bias.calibrated();
  st.board_owns = g_board_owns;
  st.usb_active = g_usb_seen && micros() - g_usb_rx_us < kUsbActiveUs;
  st.pos_valid = pos_valid;
  for (size_t j = 0; j < kJ; ++j) {
    st.pos[j] = g_safety.pos(j);
    st.target[j] = g_safety.targets()[j];
  }
  st.run_kind = static_cast<uint8_t>(g_modes.request().kind);
  st.phase = static_cast<uint8_t>(g_modes.phase());
  st.role = static_cast<uint8_t>(g_modes.role());
  st.reason = static_cast<uint8_t>(g_modes.reason());
  st.source = static_cast<uint8_t>(g_modes.request().source);
  st.attempts = static_cast<uint8_t>(g_modes.attempts());
  st.vx = g_modes.request().vx;
  st.wz = g_modes.request().wz;
  st.walk_ms = g_modes.request().walk_ms;
  st.feet_fwd = g_modes.request().feet_fwd_deg;
  st.neck_back = g_modes.request().neck_back_deg;
  float g[3];
  TrunkGravity(gravity, g);
  st.tilt_deg = acosf(fmaxf(-1.0f, fminf(1.0f, -g[2]))) * 57.29578f;
  st.roll_deg = atan2f(-g[1], -g[2]) * 57.29578f;
  st.pitch_deg = atan2f(g[0], -g[2]) * 57.29578f;
  st.volt_min_v = 0.1f * volt_min;
#ifdef OSTR_BOARD_V1
  st.vbat_v = g_vbat_v;
  st.vbat_min_v = g_vbat_min_v;
  st.usb_tx_dropped = g_usb_tx_dropped;
#endif
  st.gain_p_min = st.gain_p_max = st.gain_d_min = st.gain_d_max = 0;
  if (g_torque_on) {
    bool first = true;
    for (size_t j = 0; j < kJ; ++j) {
      if (!Has(g_torqued, j)) continue;
      const em3::Gains& e = g_effective[j];
      if (first || e.p < st.gain_p_min) st.gain_p_min = e.p;
      if (first || e.p > st.gain_p_max) st.gain_p_max = e.p;
      if (first || e.d < st.gain_d_min) st.gain_d_min = e.d;
      if (first || e.d > st.gain_d_max) st.gain_d_max = e.d;
      first = false;
    }
  }
  for (size_t j = 0; j < kJ; ++j) {
    if (Has(g_present, j) && g_temp[j] > st.temp_max_c) st.temp_max_c = g_temp[j];
  }
  st.policies = 0;
  for (uint8_t r = 1; r <= 3; ++r) {
    st.policy_id[r - 1] = g_src_net[r] != nullptr ? g_src_net[r]->policy_id : 0;
    if (g_src_net[r] != nullptr) st.policies |= static_cast<uint8_t>(1u << r);
  }
  st.policy_mem = g_policy_mem;
  st.infer_us = g_md_frame.infer_us;
  st.infer_max_us = g_infer_max_us;
  st.copy_us = g_copy_us;
  st.log_ok = g_run_log.ok();
  st.log_recording = g_run_log.recording();
  st.log_saving = g_run_log.saving();
  st.log_preparing = g_run_log.preparing() && !g_run_log.full();
  st.log_full = g_run_log.full();
  st.log_records = static_cast<uint32_t>(g_run_log.record_count());
  st.log_last_seq = g_run_log.last_saved_seq();
  st.log_free_kb = g_run_log.space_free_sectors() * 4;
  st.ota_active = g_ota_active;
  st.ota_pending_verify = g_ota_pending;
  st.write_failures = g_write_failures;
  st.alarms = g_bus.alarm_count();
  portENTER_CRITICAL(&g_status_mux);
  g_status = st;
  portEXIT_CRITICAL(&g_status_mux);
}

// DISARM over WiFi: the run stops and the torque goes off now, whatever owns the robot (USB session included).
void DoNetDisarm() {
  g_net_disarm.store(false);
  const bool was = g_modes.active() || g_torque_on;
  if (g_modes.active()) g_modes.Stop(MdReason::kStopCmd);
  EndRun();
  if (g_modes.active()) {  // the machine's own record of it, now (Tick sees the pending stop)
    MdModeInput in;
    in.now_us = micros();
    g_modes.Tick(in);
  }
  if (g_modes.TakeChanged()) SendModeFrame();
  if (was) SendLogAlways(LogLevel::kWarn, "wifi: DISARM");
}

void HandleNetCmd(const NetCmd& c, NetReply* r) {
  r->code = 0;
  r->text[0] = '\0';
  switch (c.type) {
    case NetCmdType::kStart: {
      MdRunRequest req = c.req;
      req.source = MdSource::kWifi;
      if (!StartRun(req, r->text, sizeof(r->text), c.nolog)) r->code = 409;
      else snprintf(r->text, sizeof(r->text), "started; %u ms delay", static_cast<unsigned>(req.delay_ms));
      return;
    }
    case NetCmdType::kStop:
      if (!g_modes.Stop(MdReason::kStopCmd)) snprintf(r->text, sizeof(r->text), "nothing running");
      return;
    case NetCmdType::kWalk:
      if (!g_modes.Command(c.vx, c.wz, c.walk_ms, micros())) {
        r->code = 409;
        snprintf(r->text, sizeof(r->text), "no A standing/walking (phase %s) or out of range", PhaseName(g_modes.phase()));
      } else if (g_modes.TakeChanged()) {
        SendModeFrame();
      }
      return;
    case NetCmdType::kKeepalive:
      g_modes.Keepalive(micros());
      return;
    case NetCmdType::kClearFault: {
      if (g_modes.active()) {
        r->code = 409;
        snprintf(r->text, sizeof(r->text), "a run is active");
        return;
      }
      CommandFrame cf;
      cf.command = static_cast<uint8_t>(Command::kClearFault);
      g_safety.OnCommand(cf, micros());
      snprintf(r->text, sizeof(r->text), "mode %u", static_cast<unsigned>(g_safety.mode()));
      return;
    }
    case NetCmdType::kImuCalibrate:
      if (g_safety.mode() == Mode::kArmed || !g_imu_present) {
        r->code = 409;
        snprintf(r->text, sizeof(r->text), "armed or no IMU");
      } else {
        g_bias.Start();
        SendLog(LogLevel::kInfo, "imu bias: hold still");
      }
      return;
    case NetCmdType::kStatsReset:
      ResetStats();
      return;
    case NetCmdType::kPoseAdjust:
      if (!g_modes.AdjustPose(c.req.neck_back_deg, c.req.feet_fwd_deg)) {
        r->code = 409;
        snprintf(r->text, sizeof(r->text), "no POSE running (phase %s), or neck |deg| > 28 / feet > 10",
                 PhaseName(g_modes.phase()));
      } else {
        snprintf(r->text, sizeof(r->text), "pose: neck %+.1f back, feet %+.1f fwd",
                 static_cast<double>(c.req.neck_back_deg), static_cast<double>(c.req.feet_fwd_deg));
        SendLogAlways(LogLevel::kInfo, r->text);
      }
      return;
    case NetCmdType::kOtaBegin: {
      const bool usb = g_usb_seen && micros() - g_usb_rx_us < kUsbActiveUs;
      if (g_safety.mode() == Mode::kArmed || g_torque_on || g_torque_off_pending != 0 || g_modes.active() ||
          g_run_log.recording() || g_run_log.saving() || g_run_log.exporting() || usb || g_ota_active) {
        r->code = 409;
        snprintf(r->text, sizeof(r->text), "not now: armed, run, log save, usb host or ota busy");
      } else {
        g_ota_active = true;
        SendLogAlways(LogLevel::kWarn, "ota: receiving image; runs blocked");
      }
      return;
    }
    case NetCmdType::kOtaEnd:
      g_ota_active = false;
      return;
  }
  r->code = 400;
}

void PumpNet() {
  if (g_cmd_q == nullptr) return;
  char line[kLogTextMax + 1];
  if (NetTakeLog(line, sizeof(line))) SendLogAlways(LogLevel::kInfo, line);
  CmdEnvelope env;
  while (xQueueReceive(g_cmd_q, &env, 0) == pdTRUE) {
    NetReply r;
    HandleNetCmd(env.cmd, &r);
    g_reply = r;
    g_reply_gen = env.gen;
    xSemaphoreGive(g_reply_sem);
  }
}
#endif

}  // namespace

#ifdef BIPED_AUTOSTART
// Arduino's initArduino() would mark a new OTA image valid at boot (esp32-hal-misc.c); this firmware does it itself
// once healthy (OtaHealth).
extern "C" bool verifyRollbackLater() { return true; }

namespace ostr {

bool NetSubmit(const NetCmd& cmd, NetReply* reply, uint32_t timeout_ms) {
  if (g_cmd_q == nullptr || xSemaphoreTake(g_submit_mutex, pdMS_TO_TICKS(timeout_ms)) != pdTRUE) return false;
  CmdEnvelope env;
  env.cmd = cmd;
  env.gen = ++g_submit_gen;
  xSemaphoreTake(g_reply_sem, 0);  // a stale give from a reply that came after its timeout
  bool ok = xQueueSend(g_cmd_q, &env, pdMS_TO_TICKS(timeout_ms)) == pdTRUE &&
            xSemaphoreTake(g_reply_sem, pdMS_TO_TICKS(timeout_ms)) == pdTRUE && g_reply_gen == env.gen;
  if (ok) *reply = g_reply;
  xSemaphoreGive(g_submit_mutex);
  return ok;
}

void NetRequestDisarm() { g_net_disarm.store(true); }

void NetGetStatus(NetStatus* out) {
  portENTER_CRITICAL(&g_status_mux);
  *out = g_status;
  portEXIT_CRITICAL(&g_status_mux);
}

MdRunLog& NetRunLog() { return g_run_log; }
const char* NetBuildId() { return g_build_id; }
uint32_t NetBootId() { return g_boot_id; }

}  // namespace ostr
#endif

void setup() {
#ifdef BIPED_AUTOSTART
  pinMode(kPolicyBootPin, INPUT_PULLUP);
  g_boot_button.Begin(micros(), digitalRead(kPolicyBootPin) == LOW);
  g_boot_id = esp_random();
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
#ifdef OSTR_BOARD_V1
  // Never wait on a USB host (see g_usb_tx_dropped); explicitly set, so the core keeps 0 after a host connects.
  Serial.setTxTimeoutMs(0);
  pinMode(kStatusLedPin, OUTPUT);
  digitalWrite(kStatusLedPin, LOW);
  analogSetPinAttenuation(kVbatSensePin, ADC_11db);  // 0..~3.1 V in; 8.4 V reads 2.08 V
  g_vbat_v = static_cast<float>(analogReadMilliVolts(kVbatSensePin)) * 1e-3f * kVbatDivider;  // also sets up the ADC calibration
  g_vbat_min_v = g_vbat_v;
#endif

  Serial2.begin(em3::kBaud, SERIAL_8N1, kServoRxPin, kServoTxPin);
  Serial2.setTimeout(0);
#ifdef OSTR_BUS_RTS_DIR
  // Way B of the board's bus interface (R19 fitted instead of R18): GPIO16 = RTS = nDIR, low while sending. In
  // RS485 half-duplex mode the driver raises RTS for a send, hence the inversion. NOT tried on hardware: check
  // with em3_scan's bus diagnosis (`d`) before a run.
  Serial2.setPins(kServoRxPin, kServoTxPin, -1, kServoDirPin);
  Serial2.setMode(UART_MODE_RS485_HALF_DUPLEX);
  uart_set_line_inverse(UART_NUM_2, UART_SIGNAL_RTS_INV);
#endif
  g_bus.Begin(&Serial2, kBipedServoReplyTimeoutUs);

  // Boot disarmed with the torque off, whatever the servos were doing: they are
  // powered separately and keep their torque and goal across an ESP32 reset.
  g_safety.Begin(micros(), 1);
  g_bus.BroadcastTorque(false);

  SendLog(LogLevel::kInfo, "ostrbot biped esp32 ready (v13, EM-2030)");
#ifdef OSTR_BOARD_V1
  {
    char text[kLogTextMax + 1];
    snprintf(text, sizeof(text), OSTR_BOARD_TAG " battery %.2f V", g_vbat_v);
    SendLog(LogLevel::kInfo, text);
  }
#endif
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
  {
    uint8_t* capture = static_cast<uint8_t*>(heap_caps_malloc(MdRunLog::kCapacity, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!g_log_flash.Begin() || !g_run_log.Begin(&g_log_flash, capture, g_boot_id)) {
      SendLogAlways(LogLevel::kWarn, "run log unavailable: mdlog partition or PSRAM");
    } else {
      char text[kLogTextMax + 1];
      snprintf(text, sizeof(text), "run log: %u runs kept, newest #%lu%s", static_cast<unsigned>(g_run_log.record_count()),
               static_cast<unsigned long>(g_run_log.record_count() ? g_run_log.last_saved_seq() : 0),
               g_run_log.full() ? ", FULL" : "");
      SendLogAlways(LogLevel::kInfo, text);
    }
    // Build id: the commit (+ = uncommitted changes), the build time, the running image's SHA-256 prefix.
    uint8_t sha[32] = {};
    const esp_partition_t* running = esp_ota_get_running_partition();
    esp_partition_get_sha256(running, sha);
#ifndef OSTR_GIT
#define OSTR_GIT "unknown"
#endif
    snprintf(g_build_id, sizeof(g_build_id), "%s %s %s img %02x%02x%02x%02x%02x%02x%02x%02x %s", OSTR_GIT, __DATE__,
             __TIME__, sha[0], sha[1], sha[2], sha[3], sha[4], sha[5], sha[6], sha[7], running ? running->label : "?");
    SendLogAlways(LogLevel::kInfo, g_build_id);
    esp_ota_img_states_t state;
    if (running != nullptr && esp_ota_get_state_partition(running, &state) == ESP_OK &&
        state == ESP_OTA_IMG_PENDING_VERIFY) {
      g_ota_pending = true;
      if (g_net_prefs.begin("ostrnet", true)) {
        g_ota_bench = g_net_prefs.getBool("otabench", false);
        g_net_prefs.end();
      }
      SendLogAlways(LogLevel::kWarn, g_ota_bench ? "ota: new image on trial (bench: servos waived)"
                                                 : "ota: new image on trial; valid after 5 s healthy");
    }
    g_stats.stats_since_ms = millis();
    g_cmd_q = xQueueCreate(1, sizeof(CmdEnvelope));
    g_reply_sem = xSemaphoreCreateBinary();
    g_submit_mutex = xSemaphoreCreateMutex();
    NetStart();  // the WiFi driver first, then what internal RAM is left goes to the policy
    PlacePolicies(NetWaitDriver(3000));
  }
#endif

  esp_task_wdt_init(kWatchdogTimeoutMs / 1000 + 1, true);
  esp_task_wdt_add(nullptr);
  g_next_sample_us = micros();
}

void loop() {
  const uint32_t now = micros();
#ifdef BIPED_AUTOSTART
  if (g_loop_prev_us != 0 && now - g_loop_prev_us > g_stats.loop_gap_max_us) g_stats.loop_gap_max_us = now - g_loop_prev_us;
  g_loop_prev_us = now;
  if (g_net_disarm.load()) DoNetDisarm();
  if (g_run_log.exporting()) {
#ifdef OSTR_BOARD_V1
    uint8_t chunk[512];  // native USB drains ~1 MB/s while the host reads
#else
    uint8_t chunk[128];
#endif
    const int available = Serial.availableForWrite();
    if (available > 0) {
      const size_t capacity = static_cast<size_t>(available) < sizeof(chunk)
                                  ? static_cast<size_t>(available) : sizeof(chunk);
      const size_t count = g_run_log.ReadExport(chunk, capacity);
      if (count != 0) Serial.write(chunk, count);
    }
    esp_task_wdt_reset();
#ifdef OSTR_BOARD_V1
    delay(1);  // let the USB interrupt move the queue to the host
#else
    // Leave time for the CH340 to drain each burst before sending more.
    delay(8);
#endif
    g_loop_prev_us = 0;
    return;
  }
#endif
  PumpSerial(false);
#ifdef BIPED_AUTOSTART
  if (g_run_log.exporting()) return;
  PumpNet();
  const bool pressed = digitalRead(kPolicyBootPin) == LOW;
  if (g_boot_button.Poll(micros(), pressed)) {
    MdRunRequest boot;  // WALK at 0.3 m/s (0.15 until 2026-12-01) for 5 s after 3 s
    boot.source = MdSource::kBoot;
    char why[64] = "";
    if (g_modes.phase() != MdPhase::kIdle) {
      char text[kLogTextMax + 1];
      snprintf(text, sizeof(text), "auto: BOOT ignored, phase %s", PhaseName(g_modes.phase()));
      SendLogAlways(LogLevel::kInfo, text);
    } else if (!StartRun(boot, why, sizeof(why), true)) {
      char text[kLogTextMax + 1];
      snprintf(text, sizeof(text), "auto: BOOT refused: %s", why);
      SendLogAlways(LogLevel::kInfo, text);
    } else {
      SendLogAlways(LogLevel::kInfo, "auto: BOOT pressed; starting in 3s");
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
    OtaHealth(g_filter_ready && micros() - g_imu_last_us <= kImuFreshUs);
    // The run's log ends with the run, or 5 s into a WALK run's final stand (the stand can last for ever) or into
    // a plain POSE run's hold (minutes; /status has the joints for those). A POSE with the feedback test or the
    // stepping rhythm is recorded whole (MdModes::LogCutsHold); past the log's capacity the record is marked truncated.
    if (g_run_log.recording()) {
      const MdPhase phase = g_modes.phase();
      const bool walk_hold = MdModes::LogCutsHold(g_modes.request(), phase);
      if (walk_hold && g_hold_log_us == 0) g_hold_log_us = micros() | 1u;
      if ((!g_modes.active() && !g_torque_on) || (walk_hold && micros() - g_hold_log_us >= kHoldLogUs)) {
        g_run_log.Finish();
      }
    }
    const bool idle = g_safety.mode() != Mode::kArmed && !g_torque_on && g_torque_off_pending == 0 &&
                      !g_modes.active() && !g_ota_active;
    if (idle && g_run_log.preparing()) {
      const bool was_full = g_run_log.full();
      g_run_log.PrepareStep();
      if (g_run_log.ready() && !g_run_log.recording()) {
        static bool said = false;
        if (!said || was_full) SendLogAlways(LogLevel::kInfo, "run log ready for the next run");
        said = true;
      }
    }
#endif
  }

#ifdef BIPED_AUTOSTART
  // The flash space is pre-erased. Budget one page program in the time left before the next sample, with
  // sensor/serial polling between pages; a pending state-word write (listed / downloaded / deleted) likewise, and
  // only while disarmed.
  if (g_run_log.saving() && static_cast<int32_t>(g_next_sample_us - micros()) >= 2000) {
    const auto result = g_run_log.SaveStep();
    if (result == MdRunLog::Save::kSaved) {
      char text[kLogTextMax + 1];
      snprintf(text, sizeof(text), "run log saved #%lu", static_cast<unsigned long>(g_run_log.last_saved_seq()));
      SendLogAlways(LogLevel::kInfo, text);
    }
    if (result == MdRunLog::Save::kFailed) SendLogAlways(LogLevel::kError, "run log flash write failed");
  } else if (!g_run_log.saving() && !g_run_log.recording() && g_safety.mode() != Mode::kArmed && !g_torque_on &&
             g_run_log.flags_pending() && static_cast<int32_t>(g_next_sample_us - micros()) >= 2000) {
    g_run_log.FlagStep();
  }
#endif

#ifdef OSTR_BOARD_V1
  BoardIdle();
#endif

  // An IMU that failed at boot (loose wire) is retried while nothing drives.
  if (!g_imu_present && g_safety.mode() != Mode::kArmed &&
      static_cast<int32_t>(now - g_imu_retry_us) >= 0) {
    g_imu_retry_us = now + kImuRetryUs;
    if (StartImu()) SendLog(LogLevel::kInfo, "imu: found");
  }

  esp_task_wdt_reset();
}
