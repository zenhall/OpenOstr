// What the control task (biped/main.cpp, Arduino loop on core 1) and the network task (net_server.cpp, core 0)
// share in env biped_onboard: a status snapshot the control task copies out every cycle, a one-slot command queue
// the control task drains without blocking, and the DISARM flag. Nothing else crosses: the network task never touches
// the servo bus, BipedSafety or the policy. docs/results/2026-11-30-wifi-firmware.md §1.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "md_modes.h"
#include "md_run_log.h"

namespace ostr {

struct NetStatus {
  uint32_t uptime_ms = 0;
  uint32_t state_seq = 0;
  uint8_t safety_mode = 0, fault = 0, fault_joint = 0xFF;
  bool torque_on = false, limits_set = false, imu_ok = false, imu_calibrated = false;
  bool board_owns = true;    // no USB HELLO since boot / the last board run
  bool usb_active = false;   // a USB host frame in the last 2 s
  uint16_t pos_valid = 0;
  uint16_t pos[15] = {}, target[15] = {};   // counts per bus slot, this cycle (target: BipedSafety's, 0 before ARM)
  uint8_t run_kind = 0, phase = 0, role = 0, reason = 0, source = 0, attempts = 0;
  float vx = 0.0f, wz = 0.0f;
  uint32_t walk_ms = 0;
  float neck_back = 0.0f;  // ... and its neck_back_deg
  float feet_fwd = 0.0f;   // the run request's POSE feet_fwd_deg (0: none), so a host can check the board took it
  float tilt_deg = 0.0f, roll_deg = 0.0f, pitch_deg = 0.0f;  // trunk, from the IMU and its mount
  float volt_min_v = 0.0f;
  float vbat_v = 0.0f, vbat_min_v = 0.0f;   // controller board v1 only: battery at the board (GPIO1), min since the stats reset
  uint32_t usb_tx_dropped = 0;               // controller board v1 only: USB frames dropped (no host reading) since boot
  uint8_t temp_max_c = 0;
  uint16_t gain_p_min = 0, gain_p_max = 0, gain_d_min = 0, gain_d_max = 0;   // over the torqued servos; 0 with torque off
  uint32_t policy_id[3] = {};
  uint8_t policies = 0;            // bit r: role r built in
  uint8_t policy_mem = 0;          // 0 internal RAM, 1 PSRAM, 2 flash
  uint16_t infer_us = 0, infer_max_us = 0, copy_us = 0;
  bool log_ok = false, log_recording = false, log_saving = false, log_preparing = false, log_full = false;
  uint32_t log_records = 0, log_last_seq = 0, log_free_kb = 0;
  bool ota_active = false, ota_pending_verify = false;
  // Timing since the last stats reset: the sweep-to-sweep period, the sweep itself, the bus.
  uint32_t stats_since_ms = 0;
  uint32_t cycles = 0, cycle_min_us = 0, cycle_max_us = 0;
  uint64_t cycle_sum_us = 0, cycle_sq_sum = 0;   // mean and spread
  uint32_t cycle_over_21ms = 0, cycle_over_25ms = 0, cycle_over_40ms = 0;
  uint32_t sweep_max_us = 0, loop_gap_max_us = 0;
  uint32_t read_missed = 0, read_lost = 0, write_failures = 0, alarms = 0;
};

enum class NetCmdType : uint8_t {
  kStart = 1, kStop = 2, kWalk = 3, kKeepalive = 4, kClearFault = 5, kImuCalibrate = 6, kStatsReset = 7,
  kOtaBegin = 8, kOtaEnd = 9,
  kPoseAdjust = 10,   // a running POSE's neck_back / feet_fwd (req.neck_back_deg, req.feet_fwd_deg)
};

struct NetCmd {
  NetCmdType type = NetCmdType::kKeepalive;
  MdRunRequest req;
  float vx = 0.0f, wz = 0.0f;
  uint32_t walk_ms = 0;
  bool nolog = false;    // kStart: run even with the log full (unrecorded)
};

struct NetReply {
  int code = 0;          // 0 ok; else an HTTP status (409 busy/refused, 400 bad request, 503 not ready)
  char text[96] = "";
};

// Control-task side (biped/main.cpp), called from the network task.
bool NetSubmit(const NetCmd& cmd, NetReply* reply, uint32_t timeout_ms);
void NetRequestDisarm();
void NetGetStatus(NetStatus* out);
MdRunLog& NetRunLog();
const char* NetBuildId();      // git commit + build time + ELF sha prefix
uint32_t NetBootId();

// Network-task side (net_server.cpp).
void NetStart();                // reads the NVS settings, starts WiFi + mDNS + both HTTP servers on core 0
// Waits until the network task has initialised the WiFi driver (its internal RAM taken): call before handing the rest
// to the policy. False: timed out, or WiFi is off / failed.
bool NetWaitDriver(uint32_t timeout_ms);
void NetRequestApply();         // settings changed (NET_CONFIG APPLY): restart WiFi with them
// Short state for logs / status: "sta 192.168.1.23 -61dBm", "ap 192.168.4.1", "off", "connecting".
void NetDescribe(char* out, size_t n);
// A line the network task wants in the USB log (the control loop sends it: only it writes the serial port).
bool NetTakeLog(char* out, size_t n);

}  // namespace ostr
