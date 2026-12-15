// Bench tool: scan the EM-2030 bus and print every servo's status as plain text on USB serial.
//
// Read-only unless asked: everything sends PING and READ only, except the move test `m`, which writes
// goals to one servo (torque on) and switches its torque off at the end.
// Made for bringing up the OstrBot controller board v1 (docs/hardware/ostr-board), whose bus
// interface (GPIO17 TX / GPIO18 RX, no echo) replaces the URT-2. Build and flash with
//
//   pio run -d firmware -e em3_scan_ostr -t upload
//
// The servos need the battery on the XT30: USB alone does not power VBAT. Keys:
//   s  scan IDs 0..252 again
//   i  print the header (pins, battery) again; on native USB the boot lines are lost
//   d  diagnose the bus: RX level with TX high / low, raw bytes after a few pings, short scans at
//      115200 and 500000 baud (pings only)
//   m <id> <goal> <cycles>   move test: swing <id> between where it is and <goal> (at most 400 counts =
//      40 deg away, 200..2800) <cycles> times at full speed and acceleration, 0.8 s per leg, sampling the
//      servo's voltage, current, PWM and position and the board's battery reading; then torque off and a
//      dump of every sample ("M," lines) and a summary ("# move" lines)

#include <Arduino.h>
#include <stdio.h>

#include "board_config.h"
#include "em3.h"
#include "em3_bus.h"

namespace {

using namespace ostr;

constexpr int kVbatSensePin = 1;            // ADC1_CH0, 100k over 33k (README §3)
constexpr float kVbatDivider = 133.0f / 33.0f;
constexpr uint32_t kPrintPeriodMs = 1000;
constexpr uint32_t kReplyTimeoutUs = 1500;  // kBipedServoReplyTimeoutUs
constexpr int kMaxServos = 32;

Em3Bus g_bus;
uint8_t g_ids[kMaxServos];
uint32_t g_ok[kMaxServos], g_fail[kMaxServos];
int g_count = 0;
uint32_t g_next_print_ms = 0;

float VbatVolts() {
  uint32_t mv = 0;
  for (int i = 0; i < 16; ++i) mv += analogReadMilliVolts(kVbatSensePin);
  return mv / 16.0f / 1000.0f * kVbatDivider;
}

void PrintHeader() {
  Serial.printf("# em3_scan: EM-2030 bus TX=%d RX=%d %lu baud, reply timeout %lu us, read-only except the move test m\n", kServoTxPin,
                kServoRxPin, static_cast<unsigned long>(em3::kBaud), static_cast<unsigned long>(kReplyTimeoutUs));
  Serial.printf("# battery (GPIO1 divider) %.2f V\n", VbatVolts());
}

void Scan() {
  Serial.println("# scanning IDs 0..252 ...");
  g_count = 0;
  for (int id = 0; id <= 252 && g_count < kMaxServos; ++id) {
    if (!g_bus.Ping(static_cast<uint8_t>(id))) continue;
    uint16_t model = 0;
    const bool model_ok = g_bus.ReadWord(static_cast<uint8_t>(id), em3::kRegModelNumber, &model);
    Serial.printf("# found id %3d  model %u%s\n", id, model,
                  !model_ok                    ? " (model read failed)"
                  : model == em3::kModelEm2030 ? " (EM-2030)"
                  : model == 20302             ? " (EM-2030, the mouth servo's reading)"
                                               : " (not EM-2030)");
    g_ids[g_count] = static_cast<uint8_t>(id);
    g_ok[g_count] = g_fail[g_count] = 0;
    ++g_count;
  }
  Serial.printf("# %d servo(s) answered; bus errors so far %lu, alarms %lu\n", g_count,
                static_cast<unsigned long>(g_bus.error_count()), static_cast<unsigned long>(g_bus.alarm_count()));
}

// RX (GPIO18) level over `n` reads, as the count of highs. The board pulls SERVO_RX up (R13 10k).
int CountRxHigh(int n) {
  int hi = 0;
  for (int i = 0; i < n; ++i) hi += digitalRead(kServoRxPin) == HIGH;
  return hi;
}

void RawPing(uint8_t id) {
  uint8_t pkt[16];
  const size_t len = em3::BuildPacket(id, em3::kInstPing, nullptr, 0, pkt, sizeof(pkt));
  while (Serial2.available() > 0) Serial2.read();
  Serial2.write(pkt, len);
  Serial2.flush();
  uint8_t got[64];
  size_t n = 0;
  const uint32_t start = micros();
  while (micros() - start < 5000 && n < sizeof(got)) {
    if (Serial2.available() > 0) got[n++] = static_cast<uint8_t>(Serial2.read());
  }
  Serial.printf("# ping id %3u sent", id);
  for (size_t i = 0; i < len; ++i) Serial.printf(" %02X", pkt[i]);
  Serial.printf("  -> %u byte(s) back:", static_cast<unsigned>(n));
  for (size_t i = 0; i < n; ++i) Serial.printf(" %02X", got[i]);
  Serial.println();
}

void Diag() {
  Serial.println("# --- bus diagnosis ---");
  Serial2.end();
  pinMode(kServoRxPin, INPUT);
  pinMode(kServoTxPin, OUTPUT);
  digitalWrite(kServoTxPin, HIGH);
  delay(2);
  const int hi_idle = CountRxHigh(1000);
  digitalWrite(kServoTxPin, LOW);  // nDIR low: driver on (bus pulled low), receiver off (RX held by R13)
  delayMicroseconds(50);
  const int hi_txlow = CountRxHigh(1000);
  digitalWrite(kServoTxPin, HIGH);
  delayMicroseconds(50);
  const int hi_after = CountRxHigh(1000);
  Serial.printf("# RX high: TX high %d/1000, TX low %d/1000, TX high again %d/1000\n", hi_idle, hi_txlow, hi_after);
  Serial.println("#   expected 1000 / 1000 / 1000 (idle bus pulled up; RX held up while sending). "
                 "Low with TX high = bus or RX path stuck low");
  const uint32_t bauds[] = {em3::kBaud, 500000, 115200};
  const uint8_t probe[] = {1, 11, 21, 31, 0xFE};
  for (uint32_t baud : bauds) {
    Serial2.begin(baud, SERIAL_8N1, kServoRxPin, kServoTxPin);
    Serial2.setTimeout(0);
    Serial.printf("# baud %lu\n", static_cast<unsigned long>(baud));
    for (uint8_t id : probe) RawPing(id);
    if (baud != em3::kBaud) {  // a quick ping scan at this baud
      g_bus.Begin(&Serial2, 3000);
      int found = 0;
      for (int id = 0; id <= 60; ++id) {
        if (g_bus.Ping(static_cast<uint8_t>(id))) {
          Serial.printf("# baud %lu: id %d answers\n", static_cast<unsigned long>(baud), id);
          ++found;
        }
      }
      Serial.printf("# baud %lu: %d of ids 0..60 answer\n", static_cast<unsigned long>(baud), found);
    }
    Serial2.end();
  }
  Serial2.begin(em3::kBaud, SERIAL_8N1, kServoRxPin, kServoTxPin);
  Serial2.setTimeout(0);
  g_bus.Begin(&Serial2, kReplyTimeoutUs);
  Serial.println("# --- end of diagnosis ---");
}

struct MoveSample {
  uint32_t t_us;
  uint16_t pos;
  int16_t current_ma;
  int16_t pwm;
  uint16_t vbat_mv;
  uint8_t volt_dv;
  uint8_t ok;
};
constexpr int kMaxMoveSamples = 8000;
MoveSample g_samples[kMaxMoveSamples];

// Voltage .. current (0x40..0x4D) in one read.
bool ReadMoveStatus(uint8_t id, MoveSample* m) {
  uint8_t b[14] = {};
  if (!g_bus.Read(id, 0x40, b, sizeof(b))) return false;
  m->volt_dv = b[0];
  m->pwm = static_cast<int16_t>(em3::GetU16(b + 2));
  m->pos = em3::GetU16(b + 10);
  m->current_ma = static_cast<int16_t>(em3::GetU16(b + 12));
  return true;
}

uint16_t VbatMvFast() {
  uint32_t mv = 0;
  for (int i = 0; i < 4; ++i) mv += analogReadMilliVolts(kVbatSensePin);
  return static_cast<uint16_t>(mv / 4.0f * kVbatDivider);
}

void MoveTest(int id, int goal, int cycles) {
  MoveSample m{};
  if (id < 0 || id > 252 || !ReadMoveStatus(static_cast<uint8_t>(id), &m)) {
    Serial.printf("# move: id %d does not answer\n", id);
    return;
  }
  const int start = m.pos;
  if (goal < 200 || goal > 2800 || abs(goal - start) > 400 || cycles < 1 || cycles > 5) {
    Serial.printf("# move: refused (start %d, goal %d, cycles %d; goal 200..2800, at most 400 counts away, 1..5 cycles)\n",
                  start, goal, cycles);
    return;
  }
  Serial.printf("# move: id %d  %d <-> %d  x%d, full speed, acc/dec 0 (no profile)\n", id, start, goal, cycles);
  int n = 0;
  const uint32_t t0 = micros();
  auto sample_for = [&](uint32_t dur_us) {
    const uint32_t from = micros();
    while (micros() - from < dur_us && n < kMaxMoveSamples) {
      MoveSample& x = g_samples[n];
      x.t_us = micros() - t0;
      x.ok = ReadMoveStatus(static_cast<uint8_t>(id), &x);
      x.vbat_mv = VbatMvFast();
      ++n;
    }
  };
  sample_for(300000);  // baseline, torque still off
  const int baseline_n = n;
  bool write_ok = true;
  for (int c = 0; c < cycles; ++c) {
    write_ok &= g_bus.WriteArmGoal(static_cast<uint8_t>(id), static_cast<uint16_t>(goal), 0, 0);
    sample_for(800000);
    write_ok &= g_bus.WriteArmGoal(static_cast<uint8_t>(id), static_cast<uint16_t>(start), 0, 0);
    sample_for(800000);
  }
  const bool off_ok = g_bus.SetTorque(static_cast<uint8_t>(id), false);
  sample_for(200000);

  // summary: baseline means vs the extremes while moving
  double bv = 0, bb = 0, bc = 0;
  int bn = 0;
  for (int i = 0; i < baseline_n; ++i)
    if (g_samples[i].ok) {
      bv += g_samples[i].volt_dv;
      bb += g_samples[i].vbat_mv;
      bc += g_samples[i].current_ma;
      ++bn;
    }
  int min_v = 255, min_b = 65535, max_c = -32768, fails = 0;
  uint32_t t_min_v = 0, t_min_b = 0, t_max_c = 0;
  for (int i = baseline_n; i < n; ++i) {
    const MoveSample& x = g_samples[i];
    if (!x.ok) {
      ++fails;
      continue;
    }
    if (x.volt_dv < min_v) { min_v = x.volt_dv; t_min_v = x.t_us; }
    if (x.vbat_mv < min_b) { min_b = x.vbat_mv; t_min_b = x.t_us; }
    if (x.current_ma > max_c) { max_c = x.current_ma; t_max_c = x.t_us; }
  }
  for (int i = 0; i < n; ++i) {
    const MoveSample& x = g_samples[i];
    Serial.printf("M,%lu,%d,%u,%d,%d,%u,%u\n", static_cast<unsigned long>(x.t_us), x.ok, x.pos, x.current_ma, x.pwm,
                  x.volt_dv, x.vbat_mv);
  }
  Serial.printf("# move: %d samples in %.2f s (%d failed reads), goal writes %s, torque off %s\n", n,
                (micros() - t0) * 1e-6f, fails, write_ok ? "ok" : "FAILED", off_ok ? "ok" : "FAILED");
  if (bn > 0) {
    Serial.printf("# move: at rest   servo %.2f V  battery %.3f V  current %.0f mA\n", bv / bn / 10.0, bb / bn / 1000.0,
                  bc / bn);
  }
  Serial.printf("# move: moving    servo min %.1f V (t %.3f s)  battery min %.3f V (t %.3f s)  current max %d mA (t %.3f s)\n",
                min_v / 10.0f, t_min_v * 1e-6f, min_b / 1000.0f, t_min_b * 1e-6f, max_c, t_max_c * 1e-6f);
}

void HandleKeys() {
  while (Serial.available() > 0) {
    const int c = Serial.read();
    if (c == 's') {
      Scan();
    } else if (c == 'i') {
      PrintHeader();
    } else if (c == 'd') {
      Diag();
    } else if (c == 'm') {
      Serial.setTimeout(300);
      const int id = Serial.parseInt();
      const int goal = Serial.parseInt();
      const int cycles = Serial.parseInt();
      MoveTest(id, goal, cycles);
    }
  }
}

}  // namespace

void setup() {
  Serial.begin(kUsbBaud);
  analogSetPinAttenuation(kVbatSensePin, ADC_11db);
  Serial2.begin(em3::kBaud, SERIAL_8N1, kServoRxPin, kServoTxPin);
  Serial2.setTimeout(0);
  g_bus.Begin(&Serial2, kReplyTimeoutUs);
  delay(500);
  PrintHeader();
  Scan();
  g_next_print_ms = millis();
}

void loop() {
  HandleKeys();
  // Read every found servo continuously, so the ok/fail counts measure the link, and print once a second.
  for (int k = 0; k < g_count; ++k) {
    uint16_t counts = 0;
    uint8_t volt = 0, temp = 0;
    if (g_bus.ReadStatus(g_ids[k], &counts, &volt, &temp)) ++g_ok[k];
    else ++g_fail[k];
  }
  if (g_count == 0) delay(20);
  if (static_cast<int32_t>(millis() - g_next_print_ms) < 0) return;
  g_next_print_ms += kPrintPeriodMs;
  Serial.printf("T %lu ms  battery %.2f V  servos %d\n", static_cast<unsigned long>(millis()), VbatVolts(), g_count);
  for (int k = 0; k < g_count; ++k) {
    uint16_t counts = 0;
    uint8_t volt = 0, temp = 0;
    const bool ok = g_bus.ReadStatus(g_ids[k], &counts, &volt, &temp);
    if (ok) {
      Serial.printf("S id %3u  pos %4u (%+7.1f deg)  %4.1f V  %3u C  reads ok %lu fail %lu\n", g_ids[k], counts,
                    (static_cast<int>(counts) - 1500) / em3::kCountsPerDeg, volt / 10.0f, temp,
                    static_cast<unsigned long>(g_ok[k]), static_cast<unsigned long>(g_fail[k]));
    } else {
      Serial.printf("S id %3u  no answer (last error 0x%02X, alarm 0x%02X)  reads ok %lu fail %lu\n", g_ids[k],
                    g_bus.last_error_byte(), g_bus.last_alarm(), static_cast<unsigned long>(g_ok[k]),
                    static_cast<unsigned long>(g_fail[k]));
    }
    g_ok[k] = g_fail[k] = 0;
  }
}
