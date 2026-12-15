// WiFi, mDNS and the two HTTP servers of env biped_onboard, all on core 0 (docs/results/2026-11-30-wifi-firmware.md).
//
//   port 80   GET  /status                      no auth: state, build, policies, log, timing (JSON)
//             POST /disarm                      no auth: torque off now, whatever runs (only ever makes it safer)
//             POST /run   kind=walk|getup|toprone|recover|pose&vx=&wz=&walk_ms=&delay_ms=&deadman_ms=
//                         kind=pose also takes p= and d=: the servo gains of that hold (default: compiled),
//                         and the standing feedback test (pose_fb.h): fb_kp= fb_kd= fb_pair=0|1 (ankle|hip)
//                         fb_hp_ms= pulse_deg= pulse_ms= pulse_every_ms=
//                         or, instead of that test, the stepping rhythm with foot placement (pose_gait.h):
//                         g_f= (mHz) g_push= g_lift= (mm) g_pw= g_ld= g_lw= (permille) g_roll= (deg) g_rph= (deg)
//                         g_ramp= (ms) s_kp= s_kd= s_ki= s_x= (mm)
//                         and feet_fwd= (deg, not with the rhythm): both legs turned about the hips, feet forward;
//                         neck_back= (deg): the neck pitch further back
//             POST /stop  /walk (vx, wz, walk_ms)  /keepalive  /clear_fault  /imu_calibrate  /stats_reset
//   port 8080 GET  /logs                        the stored runs (newest first); they count as seen from now on
//             GET  /logs/<seq>                  one run's frames; X-Run-Length / X-Run-Crc32 / X-Run-Flags
//             POST /logs/<seq>/ack              the host checked the CRC: downloaded
//             POST /logs/<seq>/delete
//             POST /ota                         the .bin; X-Ota-Sha256 (hex, the whole file), X-Ota-Bench: 1|0
//
// Every request but /status and /disarm carries X-Ostr-Auth: "<counter>:<hex HMAC-SHA256(token, msg)>",
// msg = "<boot_id as 8 hex>|<counter>|<METHOD>|<uri with query>|<hex SHA-256 of the body>" (for /ota the declared
// X-Ota-Sha256, checked against the streamed image before it is booted). The counter must grow within a boot; the
// boot id changes every boot: no replay. The token (32 bytes) is in NVS, provisioned over USB
// (scripts/wifi_provision.py); without one, everything that needs auth is refused.
//
// Nothing here touches the servo bus, BipedSafety or the policy: commands go through net_bridge.h to the control loop,
// which acts on them at its next loop() pass (within a few ms; DISARM within one control period).

#include <Arduino.h>
#include <ESPmDNS.h>
#include <Preferences.h>
#include <WiFi.h>
#include <esp_heap_caps.h>
#include <esp_http_server.h>
#include <esp_ota_ops.h>
#include <esp_wifi.h>
#include <freertos/semphr.h>
#include <mbedtls/md.h>
#include <mbedtls/sha256.h>

#include <ctype.h>
#include <math.h>

#include <atomic>

#include "net_bridge.h"
#ifdef OSTR_BOARD_V1
#include <string.h>

#include "board_config.h"  // kBoardName
#endif

namespace ostr {
namespace {

constexpr uint32_t kStaTimeoutMs = 15000;
constexpr size_t kBodyMax = 512;

struct NetConfig {
  char ssid[33] = "";
  char pass[65] = "";
  char host[33] = "ostrbot";
  char appass[65] = "";
  char mode[8] = "sta+ap";
  uint8_t token[32] = {};
  bool have_token = false;
};

NetConfig g_cfg;
std::atomic<bool> g_apply{false};
portMUX_TYPE g_mux = portMUX_INITIALIZER_UNLOCKED;
char g_desc[64] = "starting";
uint64_t g_last_counter = 0;
httpd_handle_t g_ctl = nullptr;
httpd_handle_t g_bulk = nullptr;
// Lines for the USB log, taken by the control loop (NetTakeLog): a small queue, the diagnostics come in bursts.
constexpr int kLogQueue = 8;
char g_log_msg[kLogQueue][64] = {};
int g_log_head = 0, g_log_count = 0;
volatile int g_disc_reason = 0;  // the last STA disconnect reason (wifi_err_reason_t)

void SetDesc(const char* text) {
  portENTER_CRITICAL(&g_mux);
  strncpy(g_desc, text, sizeof(g_desc) - 1);
  g_desc[sizeof(g_desc) - 1] = '\0';
  portEXIT_CRITICAL(&g_mux);
}

void Say(const char* text) {  // to the USB log, through the control loop (net_bridge.h NetTakeLog)
  portENTER_CRITICAL(&g_mux);
  if (g_log_count < kLogQueue) {
    char* slot = g_log_msg[(g_log_head + g_log_count) % kLogQueue];
    strncpy(slot, text, 63);
    slot[63] = '\0';
    ++g_log_count;
  }
  portEXIT_CRITICAL(&g_mux);
}

void LoadConfig() {
  g_cfg = NetConfig();
  Preferences p;
  if (!p.begin("ostrnet", true)) return;
  p.getString("ssid", g_cfg.ssid, sizeof(g_cfg.ssid));
  p.getString("pass", g_cfg.pass, sizeof(g_cfg.pass));
  if (p.isKey("host")) p.getString("host", g_cfg.host, sizeof(g_cfg.host));
  p.getString("appass", g_cfg.appass, sizeof(g_cfg.appass));
  if (p.isKey("mode")) p.getString("mode", g_cfg.mode, sizeof(g_cfg.mode));
  g_cfg.have_token = p.getBytes("token", g_cfg.token, sizeof(g_cfg.token)) == sizeof(g_cfg.token);
  p.end();
  if (g_cfg.host[0] == '\0') strcpy(g_cfg.host, "ostrbot");
}

void Hex(const uint8_t* d, size_t n, char* out) {
  static const char k[] = "0123456789abcdef";
  for (size_t i = 0; i < n; ++i) {
    out[2 * i] = k[d[i] >> 4];
    out[2 * i + 1] = k[d[i] & 15];
  }
  out[2 * n] = '\0';
}

void Sha256Hex(const uint8_t* d, size_t n, char out[65]) {
  uint8_t h[32];
  mbedtls_sha256_ret(d, n, h, 0);
  Hex(h, 32, out);
}

// ---- auth -------------------------------------------------------------------------

// 0 ok, else the HTTP status to answer with.
int CheckAuth(httpd_req_t* req, const char* body_sha_hex) {
  if (!g_cfg.have_token) return 403;
  char hdr[128];
  if (httpd_req_get_hdr_value_str(req, "X-Ostr-Auth", hdr, sizeof(hdr)) != ESP_OK) return 401;
  char* colon = strchr(hdr, ':');
  if (colon == nullptr || strlen(colon + 1) != 64) return 401;
  *colon = '\0';
  char* end = nullptr;
  const uint64_t counter = strtoull(hdr, &end, 10);
  if (end == hdr || *end != '\0') return 401;
  const char* method = req->method == HTTP_GET ? "GET" : req->method == HTTP_POST ? "POST" : "?";
  char msg[700];
  const int n = snprintf(msg, sizeof(msg), "%08lx|%llu|%s|%s|%s", static_cast<unsigned long>(NetBootId()),
                         static_cast<unsigned long long>(counter), method, req->uri, body_sha_hex);
  if (n <= 0 || n >= static_cast<int>(sizeof(msg))) return 400;
  uint8_t mac[32];
  if (mbedtls_md_hmac(mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), g_cfg.token, sizeof(g_cfg.token),
                      reinterpret_cast<const uint8_t*>(msg), n, mac) != 0) {
    return 500;
  }
  char want[65];
  Hex(mac, 32, want);
  uint8_t diff = 0;  // constant time
  for (int i = 0; i < 64; ++i) diff |= static_cast<uint8_t>(want[i] ^ tolower(colon[1 + i]));
  if (diff != 0) return 401;
  bool fresh = false;
  portENTER_CRITICAL(&g_mux);
  if (counter > g_last_counter) {
    g_last_counter = counter;
    fresh = true;
  }
  portEXIT_CRITICAL(&g_mux);
  return fresh ? 0 : 409;  // replayed or out of order
}

esp_err_t Send(httpd_req_t* req, int code, const char* json) {
  char status[24];
  snprintf(status, sizeof(status), "%d %s", code, code == 200 ? "OK" : code == 401 ? "Unauthorized" :
           code == 403 ? "Forbidden" : code == 404 ? "Not Found" : code == 409 ? "Conflict" :
           code == 400 ? "Bad Request" : code == 503 ? "Service Unavailable" : "Error");
  httpd_resp_set_status(req, status);
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_sendstr(req, json);
}

esp_err_t SendError(httpd_req_t* req, int code, const char* text) {
  char json[160];
  snprintf(json, sizeof(json), "{\"ok\":false,\"code\":%d,\"error\":\"%s\"}", code, text);
  return Send(req, code, json);
}

const char* AuthText(int code) {
  return code == 403 ? "no token provisioned (scripts/wifi_provision.py)" : code == 409 ? "replayed counter"
                                                                          : "bad or missing X-Ostr-Auth";
}

// Reads a small body (<= kBodyMax) and checks the auth over it. False: answered already.
bool ReadAuthed(httpd_req_t* req, char* body, size_t cap) {
  body[0] = '\0';
  if (req->content_len >= cap) {
    SendError(req, 400, "body too large");
    return false;
  }
  size_t got = 0;
  while (got < req->content_len) {
    const int n = httpd_req_recv(req, body + got, req->content_len - got);
    if (n == HTTPD_SOCK_ERR_TIMEOUT) continue;
    if (n <= 0) {
      SendError(req, 400, "body");
      return false;
    }
    got += n;
  }
  body[got] = '\0';
  char sha[65];
  Sha256Hex(reinterpret_cast<const uint8_t*>(body), got, sha);
  const int a = CheckAuth(req, sha);
  if (a != 0) {
    SendError(req, a, AuthText(a));
    return false;
  }
  return true;
}

bool FormValue(const char* body, const char* key, char* out, size_t n) {
  return httpd_query_key_value(body, key, out, n) == ESP_OK;
}

float FormFloat(const char* body, const char* key, float dflt) {
  char v[24];
  return FormValue(body, key, v, sizeof(v)) ? strtof(v, nullptr) : dflt;
}

uint32_t FormU32(const char* body, const char* key, uint32_t dflt) {
  char v[24];
  return FormValue(body, key, v, sizeof(v)) ? static_cast<uint32_t>(strtoul(v, nullptr, 10)) : dflt;
}

esp_err_t Submit(httpd_req_t* req, const NetCmd& cmd) {
  NetReply r;
  if (!NetSubmit(cmd, &r, 300)) return SendError(req, 503, "control loop did not answer");
  char json[200];
  snprintf(json, sizeof(json), "{\"ok\":%s,\"code\":%d,\"text\":\"%s\"}", r.code == 0 ? "true" : "false",
           r.code == 0 ? 200 : r.code, r.text);
  return Send(req, r.code == 0 ? 200 : r.code, json);
}

// ---- port 80 -------------------------------------------------------------------------

esp_err_t HandleStatus(httpd_req_t* req) {
  NetStatus s;
  NetGetStatus(&s);
  char desc[64];
  NetDescribe(desc, sizeof(desc));
  const double mean = s.cycles ? static_cast<double>(s.cycle_sum_us) / s.cycles : 0.0;
  const double var = s.cycles ? static_cast<double>(s.cycle_sq_sum) / s.cycles - mean * mean : 0.0;
#ifdef OSTR_BOARD_V1
  static char json[2560];  // one handler task per server: not re-entered
#else
  static char json[2304];  // one handler task per server: not re-entered
#endif
  // Joint counts per bus slot, for static measurements (the POSE run): "[a,b,...]". gain_p / gain_d: the lowest
  // and highest P and D over the servos with torque on, as ARM set and read them back ([0,0] with torque off).
  static char pos[112], target[112];
  size_t np = 0, nt = 0;
  for (size_t j = 0; j < 15; ++j) {
    np += snprintf(pos + np, sizeof(pos) - np, "%s%u", j ? "," : "", s.pos[j]);
    nt += snprintf(target + nt, sizeof(target) - nt, "%s%u", j ? "," : "", s.target[j]);
  }
  snprintf(json, sizeof(json),
           "{\"boot_id\":\"%08lx\",\"build\":\"%s\",\"net\":\"%s\",\"uptime_ms\":%lu,\"state_seq\":%lu,"
           "\"safety\":{\"mode\":%u,\"fault\":%u,\"fault_joint\":%u,\"torque_on\":%s,\"limits_set\":%s},"
           "\"owner\":{\"board\":%s,\"usb_active\":%s},"
           "\"run\":{\"kind\":%u,\"phase\":%u,\"role\":%u,\"reason\":%u,\"source\":%u,\"attempts\":%u,"
           "\"vx\":%.3f,\"wz\":%.3f,\"walk_ms\":%lu,\"feet_fwd\":%.1f,\"neck_back\":%.1f},"
           "\"imu\":{\"ok\":%s,\"calibrated\":%s,\"tilt_deg\":%.1f,\"roll_deg\":%.1f,\"pitch_deg\":%.1f},"
           "\"servos\":{\"pos_valid\":%u,\"volt_min\":%.1f,\"temp_max\":%u,\"read_missed\":%lu,\"read_lost\":%lu,"
           "\"write_failures\":%lu,\"alarms\":%lu,\"pos\":[%s],\"target\":[%s],"
           "\"gain_p\":[%u,%u],\"gain_d\":[%u,%u]},"
           "\"policies\":{\"A\":\"%08lx\",\"B\":\"%08lx\",\"C\":\"%08lx\",\"mask\":%u,\"mem\":%u,\"infer_us\":%u,"
           "\"infer_max_us\":%u,\"copy_us\":%u},"
           "\"log\":{\"ok\":%s,\"recording\":%s,\"saving\":%s,\"preparing\":%s,\"full\":%s,\"records\":%lu,"
           "\"last_seq\":%lu,\"free_kb\":%lu},"
           "\"ota\":{\"active\":%s,\"pending_verify\":%s},"
           "\"timing\":{\"since_ms\":%lu,\"cycles\":%lu,\"min_us\":%lu,\"max_us\":%lu,\"mean_us\":%.1f,\"std_us\":%.1f,"
           "\"over_21ms\":%lu,\"over_25ms\":%lu,\"over_40ms\":%lu,\"sweep_max_us\":%lu,\"loop_gap_max_us\":%lu}}",
           static_cast<unsigned long>(NetBootId()), NetBuildId(), desc, static_cast<unsigned long>(s.uptime_ms),
           static_cast<unsigned long>(s.state_seq), s.safety_mode, s.fault, s.fault_joint,
           s.torque_on ? "true" : "false", s.limits_set ? "true" : "false", s.board_owns ? "true" : "false",
           s.usb_active ? "true" : "false", s.run_kind, s.phase, s.role, s.reason, s.source, s.attempts, s.vx, s.wz,
           static_cast<unsigned long>(s.walk_ms), static_cast<double>(s.feet_fwd), static_cast<double>(s.neck_back), s.imu_ok ? "true" : "false", s.imu_calibrated ? "true" : "false",
           s.tilt_deg, s.roll_deg, s.pitch_deg, s.pos_valid, s.volt_min_v, s.temp_max_c,
           static_cast<unsigned long>(s.read_missed), static_cast<unsigned long>(s.read_lost),
           static_cast<unsigned long>(s.write_failures), static_cast<unsigned long>(s.alarms), pos, target,
           s.gain_p_min, s.gain_p_max, s.gain_d_min, s.gain_d_max,
           static_cast<unsigned long>(s.policy_id[0]), static_cast<unsigned long>(s.policy_id[1]),
           static_cast<unsigned long>(s.policy_id[2]), s.policies, s.policy_mem, s.infer_us, s.infer_max_us, s.copy_us,
           s.log_ok ? "true" : "false", s.log_recording ? "true" : "false", s.log_saving ? "true" : "false",
           s.log_preparing ? "true" : "false", s.log_full ? "true" : "false", static_cast<unsigned long>(s.log_records),
           static_cast<unsigned long>(s.log_last_seq), static_cast<unsigned long>(s.log_free_kb),
           s.ota_active ? "true" : "false", s.ota_pending_verify ? "true" : "false",
           static_cast<unsigned long>(s.stats_since_ms), static_cast<unsigned long>(s.cycles),
           static_cast<unsigned long>(s.cycle_min_us), static_cast<unsigned long>(s.cycle_max_us), mean,
           var > 0 ? sqrt(var) : 0.0, static_cast<unsigned long>(s.cycle_over_21ms),
           static_cast<unsigned long>(s.cycle_over_25ms), static_cast<unsigned long>(s.cycle_over_40ms),
           static_cast<unsigned long>(s.sweep_max_us), static_cast<unsigned long>(s.loop_gap_max_us));
#ifdef OSTR_BOARD_V1
  // Controller board v1: "hw" names the board (the host's OTA check compares it with the image) and carries the
  // battery at the board. Firmware without "hw" is the DevKitC build.
  {
    char hw[112];
    const int m = snprintf(hw, sizeof(hw), ",\"hw\":{\"board\":\"%s\",\"vbat\":%.2f,\"vbat_min\":%.2f,\"usb_tx_dropped\":%lu}}",
                           kBoardName, s.vbat_v, s.vbat_min_v, static_cast<unsigned long>(s.usb_tx_dropped));
    const size_t n = strlen(json);
    // Replace the closing brace; left out whole if it would not fit (the status stays valid JSON).
    if (m > 0 && static_cast<size_t>(m) < sizeof(hw) && n > 0 && json[n - 1] == '}' && n - 1 + m < sizeof(json)) {
      memcpy(json + n - 1, hw, static_cast<size_t>(m) + 1);
    }
  }
#endif
  return Send(req, 200, json);
}

esp_err_t HandleDisarm(httpd_req_t* req) {
  NetRequestDisarm();
  // The control loop takes it at its next loop() pass; report what it did (torque off), up to 100 ms.
  NetStatus s;
  const uint32_t t0 = millis();
  do {
    vTaskDelay(pdMS_TO_TICKS(5));
    NetGetStatus(&s);
  } while (s.torque_on && millis() - t0 < 100);
  char json[96];
  snprintf(json, sizeof(json), "{\"ok\":true,\"torque_on\":%s,\"waited_ms\":%lu}", s.torque_on ? "true" : "false",
           static_cast<unsigned long>(millis() - t0));
  return Send(req, 200, json);
}

esp_err_t HandleRun(httpd_req_t* req) {
  char body[kBodyMax];
  if (!ReadAuthed(req, body, sizeof(body))) return ESP_OK;
  NetCmd c;
  c.type = NetCmdType::kStart;
  char kind[16] = "";
  FormValue(body, "kind", kind, sizeof(kind));
  c.req.kind = !strcmp(kind, "walk") ? MdRunKind::kWalk : !strcmp(kind, "getup") ? MdRunKind::kGetup
               : !strcmp(kind, "toprone") ? MdRunKind::kToprone : !strcmp(kind, "recover") ? MdRunKind::kRecover
               : !strcmp(kind, "pose") ? MdRunKind::kPose : MdRunKind::kNone;
  c.req.vx = FormFloat(body, "vx", 0.0f);
  c.req.wz = FormFloat(body, "wz", 0.0f);
  c.req.walk_ms = FormU32(body, "walk_ms", 0);
  c.req.delay_ms = FormU32(body, "delay_ms", 3000);
  c.req.deadman_ms = FormU32(body, "deadman_ms", 0);
  c.req.source = MdSource::kWifi;
  c.nolog = FormU32(body, "nolog", 0) == 1;
  if (c.req.kind == MdRunKind::kNone) return SendError(req, 400, "kind: walk|getup|toprone|recover|pose");
  // p, d: a POSE's own position-loop gains (absent or 0: the compiled ones).
  const uint32_t p = FormU32(body, "p", 0), d = FormU32(body, "d", 0);
  c.req.pose_p = static_cast<uint16_t>(p > 0xFFFF ? 0xFFFF : p);
  c.req.pose_d = static_cast<uint16_t>(d > 0xFFFF ? 0xFFFF : d);
  if (!MdModes::PoseGainsValid(c.req)) return SendError(req, 400, "p 4000..24000, d up to 1200, kind=pose only");
  // The standing feedback test on top of a POSE (absent: a plain hold). Out-of-range integers are kept out of range.
  const auto u16 = [&body](const char* key) {
    const uint32_t v = FormU32(body, key, 0);
    return static_cast<uint16_t>(v > 0xFFFF ? 0xFFFF : v);
  };
  c.req.fb.kp = FormFloat(body, "fb_kp", 0.0f);
  c.req.fb.kd = FormFloat(body, "fb_kd", 0.0f);
  const uint32_t pair = FormU32(body, "fb_pair", 0);
  c.req.fb.pair = static_cast<uint8_t>(pair > 0xFF ? 0xFF : pair);
  c.req.fb.hp_ms = u16("fb_hp_ms");
  c.req.fb.pulse_deg = FormFloat(body, "pulse_deg", 0.0f);
  c.req.fb.pulse_ms = u16("pulse_ms");
  c.req.fb.pulse_every_ms = u16("pulse_every_ms");
  if (!MdModes::PoseFbValid(c.req)) {
    return SendError(req, 400, "fb: |kp|<=1.5 |kd|<=0.15 pair 0|1, pulse <=4 deg <=200 ms, every >=1000, kind=pose only");
  }
  // The stepping rhythm on top of a POSE (g_f absent: none); the widths' and the ramp's defaults are PoseGaitParams'.
  const PoseGaitParams gd;
  c.req.gait.f_mhz = u16("g_f");
  c.req.gait.push_mm = FormFloat(body, "g_push", 0.0f);
  c.req.gait.lift_mm = FormFloat(body, "g_lift", 0.0f);
  const auto u16d = [&body](const char* key, uint16_t dflt) {
    const uint32_t v = FormU32(body, key, dflt);
    return static_cast<uint16_t>(v > 0xFFFF ? 0xFFFF : v);
  };
  c.req.gait.push_w = u16d("g_pw", gd.push_w);
  c.req.gait.lift_d = u16d("g_ld", gd.lift_d);
  c.req.gait.lift_w = u16d("g_lw", gd.lift_w);
  c.req.gait.roll_deg = FormFloat(body, "g_roll", 0.0f);
  c.req.gait.roll_ph_deg = u16("g_rph");
  c.req.gait.ramp_ms = u16d("g_ramp", gd.ramp_ms);
  c.req.gait.kp = FormFloat(body, "s_kp", 0.0f);
  c.req.gait.kd = FormFloat(body, "s_kd", 0.0f);
  c.req.gait.ki = FormFloat(body, "s_ki", 0.0f);
  c.req.gait.x_max_mm = FormFloat(body, "s_x", 0.0f);
  if (!MdModes::PoseGaitValid(c.req)) {
    return SendError(req, 400, "gait: g_f 500..5000, push<=6 lift<=15, w 100..600, |roll|<=8, |k|<=3 + s_x<=15, pose, no fb");
  }
  // feet_fwd: a POSE's legs turned about the hips, deg (+ = feet forward under the trunk; absent: A's pose as it is).
  c.req.feet_fwd_deg = FormFloat(body, "feet_fwd", 0.0f);
  if (!MdModes::PoseFeetValid(c.req)) return SendError(req, 400, "feet_fwd: |deg| <= 10, kind=pose only, not with gait");
  // neck_back: a POSE's neck pitch further back, deg (+ = head back; absent: A's pose as it is).
  c.req.neck_back_deg = FormFloat(body, "neck_back", 0.0f);
  if (!MdModes::PoseNeckValid(c.req)) return SendError(req, 400, "neck_back: |deg| <= 28, kind=pose only");
  return Submit(req, c);
}

esp_err_t HandleSimple(httpd_req_t* req) {
  char body[kBodyMax];
  if (!ReadAuthed(req, body, sizeof(body))) return ESP_OK;
  NetCmd c;
  const char* uri = req->uri;
  if (!strcmp(uri, "/stop")) c.type = NetCmdType::kStop;
  else if (!strcmp(uri, "/keepalive")) c.type = NetCmdType::kKeepalive;
  else if (!strcmp(uri, "/clear_fault")) c.type = NetCmdType::kClearFault;
  else if (!strcmp(uri, "/imu_calibrate")) c.type = NetCmdType::kImuCalibrate;
  else if (!strcmp(uri, "/stats_reset")) c.type = NetCmdType::kStatsReset;
  else if (!strcmp(uri, "/pose_adjust")) {  // neck_back= feet_fwd= (deg, both absolute; absent = 0)
    c.type = NetCmdType::kPoseAdjust;
    c.req.kind = MdRunKind::kPose;
    c.req.neck_back_deg = FormFloat(body, "neck_back", 0.0f);
    c.req.feet_fwd_deg = FormFloat(body, "feet_fwd", 0.0f);
  }
  else if (!strcmp(uri, "/walk")) {
    c.type = NetCmdType::kWalk;
    c.vx = FormFloat(body, "vx", 0.0f);
    c.wz = FormFloat(body, "wz", 0.0f);
    c.walk_ms = FormU32(body, "walk_ms", 0);
  } else {
    return SendError(req, 404, "unknown");
  }
  return Submit(req, c);
}

// ---- port 8080 -------------------------------------------------------------------------

bool AuthNoBody(httpd_req_t* req) {
  char sha[65];
  Sha256Hex(nullptr, 0, sha);
  const int a = CheckAuth(req, sha);
  if (a != 0) SendError(req, a, AuthText(a));
  return a == 0;
}

esp_err_t HandleLogList(httpd_req_t* req) {
  if (!AuthNoBody(req)) return ESP_OK;
  static MdRunLog::Info list[MdRunLog::kListMax];
  const size_t n = NetRunLog().List(list, MdRunLog::kListMax, true);
  httpd_resp_set_type(req, "application/json");
  httpd_resp_sendstr_chunk(req, "{\"ok\":true,\"runs\":[");
  for (size_t k = 0; k < n; ++k) {
    const MdRunLog::Info& i = list[k];
    char row[320];
    snprintf(row, sizeof(row),
             "%s{\"seq\":%lu,\"length\":%lu,\"crc32\":%lu,\"truncated\":%s,\"boot_id\":\"%08lx\",\"uptime_ms\":%lu,"
             "\"kind\":%u,\"source\":%u,\"roles\":%u,\"policy_id\":[\"%08lx\",\"%08lx\",\"%08lx\"],"
             "\"downloaded\":%s}",
             k ? "," : "", static_cast<unsigned long>(i.seq), static_cast<unsigned long>(i.length),
             static_cast<unsigned long>(i.crc), (i.flags & MdRunLog::kTruncated) ? "true" : "false",
             static_cast<unsigned long>(i.boot_id), static_cast<unsigned long>(i.uptime_ms), i.kind, i.source, i.roles,
             static_cast<unsigned long>(i.policy_id[0]), static_cast<unsigned long>(i.policy_id[1]),
             static_cast<unsigned long>(i.policy_id[2]), i.downloaded() ? "true" : "false");
    httpd_resp_sendstr_chunk(req, row);
  }
  httpd_resp_sendstr_chunk(req, "]}");
  return httpd_resp_sendstr_chunk(req, nullptr);
}

// /logs/<seq>[/ack|/delete]
bool ParseLogUri(const char* uri, uint32_t* seq, char* action, size_t n) {
  if (strncmp(uri, "/logs/", 6) != 0) return false;
  char* end = nullptr;
  *seq = static_cast<uint32_t>(strtoul(uri + 6, &end, 10));
  if (end == uri + 6) return false;
  action[0] = '\0';
  if (*end == '/') {
    strncpy(action, end + 1, n - 1);
    action[n - 1] = '\0';
  } else if (*end != '\0') {
    return false;
  }
  return true;
}

esp_err_t HandleLogGet(httpd_req_t* req) {
  uint32_t seq = 0;
  char action[16];
  if (!ParseLogUri(req->uri, &seq, action, sizeof(action)) || action[0] != '\0') return SendError(req, 404, "uri");
  if (!AuthNoBody(req)) return ESP_OK;
  // Not while the robot runs: streaming from flash slows the control core's own flash fetches (2026-12-01 bench:
  // the servo sweep 11 -> 15 ms during back-to-back downloads; with 8.8 ms of inference a cycle would overrun).
  NetStatus st;
  NetGetStatus(&st);
  const MdPhase phase = static_cast<MdPhase>(st.phase);
  if (st.torque_on || phase == MdPhase::kWait || phase == MdPhase::kRamp || phase == MdPhase::kStand ||
      phase == MdPhase::kWalk || phase == MdPhase::kHold || phase == MdPhase::kToProne || phase == MdPhase::kGetUp) {
    return SendError(req, 409, "not while a run is active or the torque is on: stop / disarm first");
  }
  MdRunLog& log = NetRunLog();
  MdRunLog::Info info;
  if (!log.Pin(seq, &info)) return SendError(req, 404, "no such run (or another download is running)");
  uint32_t handle = 0;
  const uint8_t* data = log.flash()->MapRange(info.data_offset(), info.length, &handle);
  if (data == nullptr) {
    log.Unpin();
    return SendError(req, 500, "map failed");
  }
  char v[16];
  httpd_resp_set_type(req, "application/octet-stream");
  snprintf(v, sizeof(v), "%lu", static_cast<unsigned long>(info.length));
  httpd_resp_set_hdr(req, "X-Run-Length", v);
  char crc[16];
  snprintf(crc, sizeof(crc), "%lu", static_cast<unsigned long>(info.crc));
  httpd_resp_set_hdr(req, "X-Run-Crc32", crc);
  char flags[8];
  snprintf(flags, sizeof(flags), "%lu", static_cast<unsigned long>(info.flags));
  httpd_resp_set_hdr(req, "X-Run-Flags", flags);
  esp_err_t err = ESP_OK;
  for (size_t off = 0; off < info.length && err == ESP_OK; off += 4096) {
    const size_t n = info.length - off < 4096 ? info.length - off : 4096;
    err = httpd_resp_send_chunk(req, reinterpret_cast<const char*>(data + off), n);
  }
  if (err == ESP_OK) err = httpd_resp_send_chunk(req, nullptr, 0);
  log.flash()->Unmap(handle);
  log.Unpin();
  return err;
}

esp_err_t HandleLogPost(httpd_req_t* req) {
  uint32_t seq = 0;
  char action[16];
  if (!ParseLogUri(req->uri, &seq, action, sizeof(action))) return SendError(req, 404, "uri");
  char body[kBodyMax];
  if (!ReadAuthed(req, body, sizeof(body))) return ESP_OK;
  MdRunLog& log = NetRunLog();
  bool ok = false;
  if (!strcmp(action, "ack")) ok = log.MarkDownloaded(seq);
  else if (!strcmp(action, "delete")) ok = log.Delete(seq);
  else return SendError(req, 404, "action: ack|delete");
  return ok ? Send(req, 200, "{\"ok\":true}") : SendError(req, 404, "no such run (or being downloaded)");
}

esp_err_t HandleOta(httpd_req_t* req) {
  char sha_decl[80] = "";
  if (httpd_req_get_hdr_value_str(req, "X-Ota-Sha256", sha_decl, sizeof(sha_decl)) != ESP_OK ||
      strlen(sha_decl) != 64) {
    return SendError(req, 400, "X-Ota-Sha256 missing");
  }
  for (char* c = sha_decl; *c; ++c) *c = static_cast<char>(tolower(*c));
  const int a = CheckAuth(req, sha_decl);
  if (a != 0) return SendError(req, a, AuthText(a));
  char bench[4] = "0";
  httpd_req_get_hdr_value_str(req, "X-Ota-Bench", bench, sizeof(bench));
  if (req->content_len < 1024) return SendError(req, 400, "image too small");
  const esp_partition_t* part = esp_ota_get_next_update_partition(nullptr);
  if (part == nullptr || req->content_len > part->size) return SendError(req, 400, "no OTA slot / image too large");
  NetCmd begin;
  begin.type = NetCmdType::kOtaBegin;
  NetReply r;
  if (!NetSubmit(begin, &r, 300)) return SendError(req, 503, "control loop did not answer");
  if (r.code != 0) return SendError(req, 409, r.text);
  Say("ota: receiving");
  NetCmd end;
  end.type = NetCmdType::kOtaEnd;
  esp_ota_handle_t h = 0;
  if (esp_ota_begin(part, OTA_WITH_SEQUENTIAL_WRITES, &h) != ESP_OK) {
    NetSubmit(end, &r, 300);
    return SendError(req, 500, "esp_ota_begin");
  }
  mbedtls_sha256_context ctx;
  mbedtls_sha256_init(&ctx);
  mbedtls_sha256_starts_ret(&ctx, 0);
  uint8_t* buf = static_cast<uint8_t*>(malloc(4096));
  size_t left = req->content_len;
  int timeouts = 0;
  const char* fail = nullptr;
  while (left > 0 && fail == nullptr && buf != nullptr) {
    const int n = httpd_req_recv(req, reinterpret_cast<char*>(buf), left < 4096 ? left : 4096);
    if (n == HTTPD_SOCK_ERR_TIMEOUT) {
      if (++timeouts > 10) fail = "receive timeout";
      continue;
    }
    if (n <= 0) {
      fail = "receive";
      break;
    }
    timeouts = 0;
    mbedtls_sha256_update_ret(&ctx, buf, n);
    if (esp_ota_write(h, buf, n) != ESP_OK) fail = "flash write";
    left -= n;
  }
  if (buf == nullptr) fail = "no memory";
  free(buf);
  uint8_t digest[32];
  mbedtls_sha256_finish_ret(&ctx, digest);
  mbedtls_sha256_free(&ctx);
  char got[65];
  Hex(digest, 32, got);
  if (fail == nullptr && strcmp(got, sha_decl) != 0) fail = "SHA-256 mismatch";
  if (fail != nullptr) {
    esp_ota_abort(h);
    NetSubmit(end, &r, 300);
    Say("ota: failed");
    return SendError(req, 400, fail);
  }
  if (esp_ota_end(h) != ESP_OK) {  // the image's own checks: header, segments, checksum, appended hash
    NetSubmit(end, &r, 300);
    Say("ota: image invalid");
    return SendError(req, 400, "image invalid (esp_ota_end)");
  }
  Preferences p;
  if (p.begin("ostrnet", false)) {
    p.putBool("otabench", bench[0] == '1');
    p.end();
  }
  if (esp_ota_set_boot_partition(part) != ESP_OK) {
    NetSubmit(end, &r, 300);
    return SendError(req, 500, "set boot partition");
  }
  char json[160];
  snprintf(json, sizeof(json), "{\"ok\":true,\"partition\":\"%s\",\"sha256\":\"%s\",\"rebooting\":true}", part->label,
           got);
  Send(req, 200, json);
  Say("ota: image ok; rebooting");
  vTaskDelay(pdMS_TO_TICKS(600));
  esp_restart();
  return ESP_OK;
}

// ---- WiFi ---------------------------------------------------------------------------------

void Reg(httpd_handle_t h, const char* uri, httpd_method_t method, esp_err_t (*fn)(httpd_req_t*)) {
  httpd_uri_t u = {};
  u.uri = uri;
  u.method = method;
  u.handler = fn;
  u.user_ctx = nullptr;
  httpd_register_uri_handler(h, &u);
}

void StartServers() {
  if (g_ctl == nullptr) {
    httpd_config_t c = HTTPD_DEFAULT_CONFIG();
    c.server_port = 80;
    c.ctrl_port = 32768;
    c.core_id = 0;
    c.task_priority = 5;
    c.stack_size = 6144;
    c.max_uri_handlers = 12;
    c.lru_purge_enable = true;
    c.uri_match_fn = httpd_uri_match_wildcard;
    if (httpd_start(&g_ctl, &c) == ESP_OK) {
      Reg(g_ctl, "/status", HTTP_GET, HandleStatus);
      Reg(g_ctl, "/disarm", HTTP_POST, HandleDisarm);
      Reg(g_ctl, "/run", HTTP_POST, HandleRun);
      for (const char* uri : {"/stop", "/walk", "/keepalive", "/clear_fault", "/imu_calibrate", "/stats_reset",
                              "/pose_adjust"}) {
        Reg(g_ctl, uri, HTTP_POST, HandleSimple);
      }
    }
  }
  if (g_bulk == nullptr) {
    httpd_config_t c = HTTPD_DEFAULT_CONFIG();
    c.server_port = 8080;
    c.ctrl_port = 32769;
    c.core_id = 0;
    c.task_priority = 4;
    c.stack_size = 8192;
    c.max_uri_handlers = 6;
    c.lru_purge_enable = true;
    c.recv_wait_timeout = 10;
    c.send_wait_timeout = 10;
    c.uri_match_fn = httpd_uri_match_wildcard;
    if (httpd_start(&g_bulk, &c) == ESP_OK) {
      Reg(g_bulk, "/logs", HTTP_GET, HandleLogList);
      Reg(g_bulk, "/logs/*", HTTP_GET, HandleLogGet);
      Reg(g_bulk, "/logs/*", HTTP_POST, HandleLogPost);
      Reg(g_bulk, "/ota", HTTP_POST, HandleOta);
    }
  }
}

// An SSID for the ASCII USB log: as is when it is printable ASCII, else its bytes in hex (UTF-8 Chinese names).
void SsidText(const char* ssid, char* out, size_t n) {
  bool ascii = true;
  for (const char* c = ssid; *c; ++c) ascii = ascii && *c >= 0x20 && *c < 0x7F;
  if (ascii) {
    snprintf(out, n, "'%s'", ssid);
    return;
  }
  size_t k = 0;
  for (const unsigned char* c = reinterpret_cast<const unsigned char*>(ssid); *c && k + 3 < n; ++c) {
    k += snprintf(out + k, n - k, "%02x", *c);
  }
}

// Why STA did not connect: the driver's last disconnect reason, then a scan: is the network there (2.4 GHz only),
// on which channel, how strong, and the strongest others. To the USB log.
void DiagnoseSta() {
  char line[64], name[40];
  const int reason = g_disc_reason;
  const char* what = reason == 201 ? "no AP found" : reason == 202 ? "auth failed" : reason == 15 ? "4-way handshake timeout (password?)"
                     : reason == 204 ? "handshake timeout (password?)" : reason == 203 ? "assoc failed" : reason == 2 ? "auth expired"
                     : "";
  snprintf(line, sizeof(line), "wifi: sta failed st %d reason %d %s", static_cast<int>(WiFi.status()), reason, what);
  Say(line);
  SsidText(g_cfg.ssid, name, sizeof(name));
  snprintf(line, sizeof(line), "wifi: want %s (%u B)", name, static_cast<unsigned>(strlen(g_cfg.ssid)));
  Say(line);
  WiFi.disconnect(false);  // a scan fails (-2) while the station is still trying to connect
  vTaskDelay(pdMS_TO_TICKS(300));
  int n = WiFi.scanNetworks(false, true);
  if (n < 0) {
    vTaskDelay(pdMS_TO_TICKS(500));
    n = WiFi.scanNetworks(false, true);
  }
  int found = -1;
  for (int i = 0; i < n; ++i) {
    if (WiFi.SSID(i) == g_cfg.ssid) found = i;
  }
  if (found >= 0) {
    snprintf(line, sizeof(line), "wifi: seen ch %ld %ld dBm auth %d", static_cast<long>(WiFi.channel(found)),
             static_cast<long>(WiFi.RSSI(found)), static_cast<int>(WiFi.encryptionType(found)));
  } else {
    snprintf(line, sizeof(line), "wifi: not among %d 2.4GHz networks", n);
  }
  Say(line);
  for (int shown = 0, i = 0; i < n && shown < 4; ++i) {  // the scan is sorted strongest first
    if (i == found) continue;
    SsidText(WiFi.SSID(i).c_str(), name, 25);
    snprintf(line, sizeof(line), "wifi: see %s ch%ld %ld", name, static_cast<long>(WiFi.channel(i)),
             static_cast<long>(WiFi.RSSI(i)));
    Say(line);
    ++shown;
  }
  WiFi.scanDelete();
}

bool ConnectSta() {
  if (g_cfg.ssid[0] == '\0') return false;
  static bool hooked = false;
  if (!hooked) {
    WiFi.onEvent([](arduino_event_id_t, arduino_event_info_t info) {
      g_disc_reason = info.wifi_sta_disconnected.reason;
    }, ARDUINO_EVENT_WIFI_STA_DISCONNECTED);
    hooked = true;
  }
  g_disc_reason = 0;
  if (!WiFi.mode(WIFI_STA)) {
    char line[64];
    snprintf(line, sizeof(line), "wifi: WiFi.mode(STA) failed, heap int %u",
             static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
    Say(line);
  }
  WiFi.setHostname(g_cfg.host);
  WiFi.setAutoReconnect(true);
  WiFi.begin(g_cfg.ssid, g_cfg.pass);
  SetDesc("connecting");
  const uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < kStaTimeoutMs) vTaskDelay(pdMS_TO_TICKS(100));
  if (WiFi.status() == WL_CONNECTED) return true;
  DiagnoseSta();
  return false;
}

bool StartAp() {
  if (strlen(g_cfg.appass) < 8) return false;  // never an open access point
  uint8_t mac[6];
  WiFi.macAddress(mac);
  char ssid[24];
  snprintf(ssid, sizeof(ssid), "OstrBot-%02X%02X", mac[4], mac[5]);
  WiFi.mode(WIFI_AP);
  return WiFi.softAP(ssid, g_cfg.appass);
}

// The WiFi driver initialised (or given up on), before the control task hands out internal RAM (NetWaitDriver).
SemaphoreHandle_t g_driver_sem = nullptr;
bool g_driver_ok = false;

void InitDriver() {
  LoadConfig();
  if (strcmp(g_cfg.mode, "off") != 0) {
    WiFi.persistent(false);  // the WiFi driver never writes flash
    g_driver_ok = WiFi.mode(WIFI_STA);
  }
  xSemaphoreGive(g_driver_sem);
}

void Bring() {
  LoadConfig();
  {
    char line[64];
    snprintf(line, sizeof(line), "wifi: heap int %u blk %u psram %u", static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
             static_cast<unsigned>(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL)),
             static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
    Say(line);
  }
  WiFi.persistent(false);  // the WiFi driver never writes flash
  WiFi.softAPdisconnect(false);
  WiFi.disconnect(false);  // not wifioff: the driver keeps its memory (2026-12-01: there is no second chance)
  const bool sta_mode = strcmp(g_cfg.mode, "ap") != 0 && strcmp(g_cfg.mode, "off") != 0;
  const bool ap_mode = !strcmp(g_cfg.mode, "ap") || !strcmp(g_cfg.mode, "sta+ap");
  if (!strcmp(g_cfg.mode, "off")) {
    WiFi.mode(WIFI_OFF);
    SetDesc("off");
    Say("wifi: off (mode off)");
    return;
  }
  char text[64];
  if (sta_mode && ConnectSta()) {
    esp_wifi_set_ps(WIFI_PS_NONE);  // no modem sleep: a stop must not wait for a DTIM beacon
    snprintf(text, sizeof(text), "sta %s", WiFi.localIP().toString().c_str());
  } else if (ap_mode && StartAp()) {
    snprintf(text, sizeof(text), "ap %s %s", WiFi.softAPIP().toString().c_str(), WiFi.softAPSSID().c_str());
  } else {
    WiFi.mode(WIFI_OFF);
    SetDesc(g_cfg.ssid[0] ? "off: network not joined, no AP password" : "off: not provisioned");
    Say(g_cfg.ssid[0] ? "wifi: not joined; no AP password: off" : "wifi: not provisioned (wifi_provision.py)");
    return;
  }
  MDNS.end();
  if (MDNS.begin(g_cfg.host)) {
    MDNS.addService("http", "tcp", 80);
    MDNS.addService("ostrbot", "tcp", 80);
  }
  StartServers();
  SetDesc(text);
  char say[160];  // Say() keeps the first 63, the USB log line the first 48
  snprintf(say, sizeof(say), "wifi: %s %s.local%s", text, g_cfg.host, g_cfg.have_token ? "" : " NO TOKEN");
  Say(say);
}

void NetTask(void*) {
  InitDriver();
  vTaskDelay(pdMS_TO_TICKS(200));  // the control task places the policy weights meanwhile
  Bring();
  for (;;) {
    if (g_apply.exchange(false)) {
      Say("wifi: applying new settings");
      vTaskDelay(pdMS_TO_TICKS(100));  // the control loop takes the line before Bring() writes the next one
      Bring();
    }
    // STA: keep the description current (the driver reconnects on its own).
    if (WiFi.getMode() == WIFI_STA) {
      char text[64];
      if (WiFi.status() == WL_CONNECTED) {
        snprintf(text, sizeof(text), "sta %s %ddBm", WiFi.localIP().toString().c_str(), WiFi.RSSI());
      } else {
        snprintf(text, sizeof(text), "sta reconnecting");
      }
      SetDesc(text);
    }
    vTaskDelay(pdMS_TO_TICKS(1000));
  }
}

}  // namespace

void NetStart() {
  g_driver_sem = xSemaphoreCreateBinary();
  xTaskCreatePinnedToCore(NetTask, "net", 6144, nullptr, 2, nullptr, 0);
}

bool NetWaitDriver(uint32_t timeout_ms) {
  return g_driver_sem != nullptr && xSemaphoreTake(g_driver_sem, pdMS_TO_TICKS(timeout_ms)) == pdTRUE && g_driver_ok;
}

void NetRequestApply() { g_apply.store(true); }

void NetDescribe(char* out, size_t n) {
  portENTER_CRITICAL(&g_mux);
  strncpy(out, g_desc, n - 1);
  out[n - 1] = '\0';
  portEXIT_CRITICAL(&g_mux);
}

bool NetTakeLog(char* out, size_t n) {
  bool have = false;
  portENTER_CRITICAL(&g_mux);
  if (g_log_count > 0) {
    strncpy(out, g_log_msg[g_log_head], n - 1);
    out[n - 1] = '\0';
    g_log_head = (g_log_head + 1) % kLogQueue;
    --g_log_count;
    have = true;
  }
  portEXIT_CRITICAL(&g_mux);
  return have;
}

}  // namespace ostr
