// Energize Lab EM-2030 ("EM3") bus servo, robot v13's: memory table, scale and packets.
//
// It speaks the Feetech SCS packet protocol: FF FF ID LEN INST PARAMS ~SUM, PING 1 /
// READ 2 / WRITE 3 / SYNC WRITE 0x83, broadcast ID 0xFE. Its own are the memory table
// and the byte order: 16-bit values are little-endian, low byte first. The host
// mirror is ostrbot/em3.py, read back from one bare servo through the URT-2 at 1 Mbps
// (2026-10-30), and the setup tool's Em3Bus (ostrbot/servo_setup.py).
//
// Pure data and byte shuffling, no Arduino: scripts/test_firmware_native.sh checks the
// packets against the bytes ostrbot/scs.py builds from ostrbot/em3.py's table.

#pragma once

#include <stddef.h>
#include <stdint.h>

namespace ostr {
namespace em3 {

constexpr uint8_t kInstPing = 0x01;
constexpr uint8_t kInstRead = 0x02;
constexpr uint8_t kInstWrite = 0x03;
constexpr uint8_t kInstSyncWrite = 0x83;
constexpr uint8_t kBroadcastId = 0xFE;

// Everything below FLASH_SWITCH is the flash area: a write takes effect at once and
// is kept over a power cycle only if FLASH_SWITCH was 1 (factory 0), so the
// firmware's writes there (gains, mode, return delay) are RAM.
constexpr uint8_t kRegModelNumber = 0x00;       // 2 bytes; 20303 on ours
constexpr uint8_t kRegReturnDelay = 0x09;       // x 2 us before each answer; factory 250
constexpr uint8_t kRegMinAngleLimit = 0x0B;     // counts, factory 0 / 3000
constexpr uint8_t kRegMaxAngleLimit = 0x0D;
constexpr uint8_t kRegMaxCurrent = 0x14;        // mA, the stall threshold (ours: 400)
// The position loop, 0x18..0x20 (kGainBlockLen bytes, one read or write): CW and CCW
// deadband (x 0.1 deg, 1 byte each), PWM punch (x 0.1 %), then P, I, D, 2 bytes each.
// Factory P/I/D 6000/0/150, punch 0 (docs/10).
constexpr uint8_t kRegCwDeadband = 0x18;
constexpr uint8_t kRegPGain = 0x1B;
constexpr uint8_t kGainBlockLen = 9;
constexpr uint8_t kRegControlMode = 0x23;       // 1 = velocity-based position (factory)
constexpr uint8_t kRegFlashSwitch = 0x2E;
constexpr uint8_t kRegTorqueSwitch = 0x30;      // 0 off, 1 on, 2 brake
constexpr uint8_t kRegTargetCurrent = 0x33;     // mA: in the position modes, the output cap
constexpr uint8_t kRegTargetPosition = 0x35;    // mode 1: position(2), velocity(2), acc, dec
constexpr uint8_t kRegTargetAcc = 0x39;         // x 50 deg/s^2, then the deceleration at 0x3A
// One read from the gain block to FLASH_SWITCH covers what ARM checks: the gains, the
// mode and the switch.
constexpr uint8_t kSettingsLen = kRegFlashSwitch - kRegCwDeadband + 1;
// One status read: voltage (0.1 V), temperature, pwm(2), profile velocity(2), profile
// position(2), velocity(2), position(2) at 0x4A.
constexpr uint8_t kRegPresentVoltage = 0x40;
constexpr uint8_t kStatusLen = 12;
constexpr uint8_t kStatusPos = 10;
constexpr uint8_t kStatusVolt = 0;
constexpr uint8_t kStatusTemp = 1;
constexpr uint8_t kStatusVel = 8;

constexpr uint8_t kModeVelocityPosition = 1;
constexpr uint16_t kModelEm2030 = 20303;
constexpr uint32_t kBaud = 1000000;             // factory
constexpr uint16_t kCountMax = 3000;            // 0..3000 over 300 deg, centre 1500
constexpr float kCountsPerDeg = 10.0f;          // datasheet; not yet checked on the robot
constexpr uint16_t kFullSpeed = 9000;           // counts/s, the factory target velocity
// Position plausibility: a step implying more than this between two reads is a bad
// reading. About twice the datasheet's no-load 720 deg/s = 7200 counts/s.
constexpr float kMaxCountsPerS = 15000.0f;
// The P both v13 policies were trained against (user decision 2026-10-30: sim kp 1.2
// N*m/rad); the factory 6000 stops 15-23 counts short of a goal. A session's
// BIPED_GAINS may set another (GainRequest).
constexpr uint16_t kPGain = 24000;
// RETURN_DELAY the firmware runs at: 50 x 2 us = 100 us, ten byte times at 1 Mbps,
// for the URT-2 to let go of the bus after our request. The factory 500 us was most
// of a status read (2026-11-03; now 0.60 ms per servo on the robot). A servo that
// cannot be read back at it is put back to the factory delay (docs/09 §7).
constexpr uint8_t kReturnDelay = 50;
constexpr uint8_t kReturnDelayFactory = 250;
// After a packet no servo answers (a SYNC WRITE of the goals, a broadcast), the next
// request waits this long from when it left the UART. Robot, 2026-11-03 (sysid logs,
// actions applied mid-sweep): a status read sent under 100 us after the goal SYNC WRITE
// went unanswered 10 times in 10, one at 143 us too; 6 of 6 answered at 200-400 us,
// 11816 of 11816 from 400 us on.
constexpr uint32_t kQuietAfterUnansweredUs = 400;

void PutU16(uint16_t value, uint8_t* out);
uint16_t GetU16(const uint8_t* bytes);

// One instruction packet: FF FF ID LEN INST PARAMS CHK, LEN = params + 2,
// CHK = ~sum(ID..last). Returns its length, 0 if `cap` is too small.
size_t BuildPacket(uint8_t id, uint8_t instruction, const uint8_t* params, uint8_t param_count,
                   uint8_t* out, size_t cap);

// The position loop's settings and mode 1's acceleration profile.
struct Gains {
  uint16_t p = 0;
  uint16_t i = 0;
  uint16_t d = 0;
  uint8_t deadband_cw = 0;   // x 0.1 deg
  uint8_t deadband_ccw = 0;
  uint8_t punch = 0;         // x 0.1 %
  uint8_t acc = 0;           // x 50 deg/s^2
  uint8_t dec = 0;
};
bool operator==(const Gains& a, const Gains& b);
inline bool operator!=(const Gains& a, const Gains& b) { return !(a == b); }

// The kGainBlockLen bytes at kRegCwDeadband, both ways; acc and dec are not in it.
void ParseGainBlock(const uint8_t* block, Gains* gains);
void EncodeGainBlock(const Gains& gains, uint8_t* out);
// All of it in kStoredGainsLen bytes, the gain block then acc and dec: what the ESP32
// keeps per servo in its own flash (biped/main.cpp).
constexpr size_t kStoredGainsLen = kGainBlockLen + 2;
void PackGains(const Gains& gains, uint8_t* out);
void UnpackGains(const uint8_t* bytes, Gains* gains);

// What a session asks for (BIPED_GAINS). kKeep16 / kKeep8: the servo's baseline, the
// gains it had before any session changed them. The deadband sets CW and CCW both.
constexpr uint16_t kKeep16 = 0xFFFF;
constexpr uint8_t kKeep8 = 0xFF;
struct GainRequest {
  uint16_t p = kPGain;
  uint16_t i = kKeep16;
  uint16_t d = kKeep16;
  uint8_t deadband = kKeep8;
  uint8_t acc = kKeep8;
  uint8_t dec = kKeep8;
};
// The gains a servo runs at: the request's where it set one, `baseline`'s elsewhere
// (the punch always).
Gains Resolve(const GainRequest& want, const Gains& baseline);

// The goal ARM writes at kRegTargetPosition: the position, the velocity at
// kFullSpeed, which flushes the slow speed biped_servo_setup.py leaves in RAM, then
// the acceleration and deceleration. Returns 6.
size_t EncodeArmGoal(uint16_t counts, uint8_t acc, uint8_t dec, uint8_t* out);

// Position, voltage and temperature out of a kStatusLen read at kRegPresentVoltage.
void ParseStatus(const uint8_t* reply, uint16_t* counts, uint8_t* voltage_dv,
                 uint8_t* temperature_c);

// SYNC WRITE of the goal positions: FF FF FE LEN 83 35 02 [ID P0 P1]... CHK.
// Returns the packet length, 0 if n is 0 or the packet does not fit.
size_t BuildSyncWriteGoals(const uint8_t* ids, const uint16_t* counts, uint8_t n, uint8_t* out,
                           size_t cap);

// `want` for a reply of any length, its data discarded: a ping's. An EM3 answers a
// ping with its 2-byte model number (LEN 4; Energize Lab ServoSDK,
// primary_servo_ping_analysis), an SCS servo with the error byte alone (LEN 2).
constexpr uint8_t kAnyLength = 0xFF;

enum class Reply : uint8_t {
  kMore,    // not complete: feed the next byte
  kData,    // the answer, its `want` data bytes copied out
  kNoData,  // the error byte alone where data was asked for: a servo in alarm
  kBad,     // another ID, a length that does not answer the request, a bad checksum
};

// One status packet, FF FF ID LEN ERR DATA CHK, read a byte at a time as it comes off
// the UART (em3_bus.cpp). Bytes before the FF FF header are skipped. `want` data
// bytes were asked for (0 for a write), so LEN must be want + 2, or 2 for a servo in
// alarm; with kAnyLength, any LEN of at least 2.
class ReplyParser {
 public:
  // `out` receives the `want` data bytes; it may be null (and is unused for kAnyLength).
  ReplyParser(uint8_t id, uint8_t want, uint8_t* out);

  Reply Feed(uint8_t byte);
  // Still looking for the header: the bytes so far, if any, were not a packet.
  bool hunting() const { return state_ <= kHeader2; }
  uint8_t error_byte() const { return error_; }

 private:
  enum State : uint8_t { kHeader1, kHeader2, kId, kLen, kError, kPayload, kChecksum, kDone };

  uint8_t id_;
  uint8_t want_;
  uint8_t* out_;
  State state_ = kHeader1;
  uint8_t data_len_ = 0;
  uint8_t got_ = 0;
  uint8_t sum_ = 0;
  uint8_t error_ = 0;
  Reply result_ = Reply::kMore;
};

// The IDs of `mask`'s bits in `ids[0..n)`, for one log line: ascending runs as ranges,
// "11-15 21-23 31". Cut to `cap` - 1 characters, NUL-terminated; returns the length.
size_t FormatIds(const uint8_t* ids, size_t n, uint16_t mask, char* out, size_t cap);

// Per-servo counts for one log line: " 13:12 14:3/1" (ID:missed, /lost where any),
// the servos with missed > 0 from index *from on, as many as fit in `cap` - 1
// characters. *from moves past the ones written (to n when done). Returns the length.
size_t FormatMisses(const uint8_t* ids, const uint32_t* missed, const uint32_t* lost, size_t n,
                    size_t* from, char* out, size_t cap);

}  // namespace em3
}  // namespace ostr
