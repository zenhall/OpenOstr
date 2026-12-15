// Host test for the parts of the firmware that do not touch hardware:
// the wire format (protocol.cpp), the protection state machines (safety.cpp for
// the pendulum, biped_safety.cpp for the biped), the EM-2030 bus packets
// (em3.cpp) and the gyro-bias search (gyro_bias.cpp).
//
// Run with scripts/test_firmware_native.sh. No Arduino, no board, no servo:
// time is injected, so every timeout and freshness rule is exercised directly.
// The golden frames come from ostrbot/protocol.py via
// scripts/gen_protocol_golden.py, which is what keeps both implementations of
// the protocol byte-identical.

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <math.h>

#include "biped_safety.h"
#include "board_config.h"
#include "golden_frames.h"
#include "gyro_bias.h"
#include "protocol.h"
#include "em3.h"
#include "safety.h"

using namespace ostr;

namespace {

int g_checks = 0;
int g_failures = 0;
const char* g_case = "";

void Fail(int line, const char* expr) {
  printf("FAIL  %s  (line %d): %s\n", g_case, line, expr);
  ++g_failures;
}

#define CHECK(cond)                       \
  do {                                    \
    ++g_checks;                           \
    if (!(cond)) Fail(__LINE__, #cond);   \
  } while (0)

#define CHECK_EQ(a, b)                                                     \
  do {                                                                     \
    ++g_checks;                                                            \
    const long long lhs = static_cast<long long>(a);                       \
    const long long rhs = static_cast<long long>(b);                       \
    if (lhs != rhs) {                                                      \
      printf("FAIL  %s  (line %d): %s == %s  (%lld vs %lld)\n", g_case,    \
             __LINE__, #a, #b, lhs, rhs);                                  \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

bool BytesEqual(const uint8_t* a, size_t a_len, const uint8_t* b, size_t b_len) {
  return a_len == b_len && memcmp(a, b, a_len) == 0;
}

void PrintBytes(const char* label, const uint8_t* data, size_t len) {
  printf("  %s (%zu):", label, len);
  for (size_t i = 0; i < len; ++i) printf(" %02X", data[i]);
  printf("\n");
}

// ---------------------------------------------------------------- protocol

void TestEncodeMatchesGolden() {
  g_case = "encode matches the Python golden frames";
  uint8_t buf[kMaxFrameSize];

  size_t n = EncodeState(golden::MakeState(), buf, sizeof(buf));
  CHECK_EQ(n, kStateFrameSize);
  if (!BytesEqual(buf, n, golden::kStateBytes, sizeof(golden::kStateBytes))) {
    Fail(__LINE__, "state frame bytes differ from the Python encoder");
    PrintBytes("firmware", buf, n);
    PrintBytes("python  ", golden::kStateBytes, sizeof(golden::kStateBytes));
  }

  n = EncodeAck(golden::MakeAck(), buf, sizeof(buf));
  CHECK_EQ(n, kAckFrameSize);
  CHECK(BytesEqual(buf, n, golden::kAckBytes, sizeof(golden::kAckBytes)));

  n = EncodeAction(golden::MakeAction(), buf, sizeof(buf));
  CHECK_EQ(n, kActionFrameSize);
  CHECK(BytesEqual(buf, n, golden::kActionBytes, sizeof(golden::kActionBytes)));
}

void TestEncodeRefusesSmallBuffer() {
  g_case = "encoders refuse a buffer that is too small";
  uint8_t small[8];
  CHECK_EQ(EncodeState(golden::MakeState(), small, sizeof(small)), 0);
  CHECK_EQ(EncodeAck(golden::MakeAck(), small, sizeof(small)), 0);
}

void TestDecodeGoldenAction() {
  g_case = "decode the golden action frame";
  FrameDecoder decoder;
  decoder.Feed(golden::kActionBytes, sizeof(golden::kActionBytes));
  Incoming frame;
  CHECK(decoder.Next(&frame));
  CHECK(frame.type == MsgType::kAction);
  const ActionFrame expected = golden::MakeAction();
  CHECK_EQ(frame.action.seq, expected.seq);
  CHECK_EQ(frame.action.ref_state_seq, expected.ref_state_seq);
  CHECK_EQ(frame.action.target_cdeg, expected.target_cdeg);
  CHECK_EQ(frame.action.flags, expected.flags);
  CHECK(!decoder.Next(&frame));
  CHECK_EQ(decoder.stats().frames, 1);
  CHECK_EQ(decoder.stats().bytes_discarded, 0);
}

void TestDecodeGoldenCommand() {
  g_case = "decode the golden command frame";
  FrameDecoder decoder;
  decoder.Feed(golden::kCommandBytes, sizeof(golden::kCommandBytes));
  Incoming frame;
  CHECK(decoder.Next(&frame));
  CHECK(frame.type == MsgType::kCommand);
  CHECK_EQ(frame.command.seq, golden::MakeCommand().seq);
  CHECK_EQ(frame.command.command, static_cast<uint8_t>(Command::kHello));
}

void TestDecodeByteAtATime() {
  g_case = "fragmented stream, one byte per call";
  FrameDecoder decoder;
  Incoming frame;
  int decoded = 0;
  for (size_t i = 0; i < sizeof(golden::kActionBytes); ++i) {
    decoder.FeedByte(golden::kActionBytes[i]);
    while (decoder.Next(&frame)) ++decoded;
  }
  CHECK_EQ(decoded, 1);
  CHECK_EQ(frame.action.seq, golden::MakeAction().seq);
}

void TestDecodeCoalescedAndNoisy() {
  g_case = "leading noise plus two coalesced frames";
  uint8_t stream[256];
  size_t n = 0;
  const uint8_t noise[] = {0x00, 0xFF, 0xA5, 0x11, 0x22};  // includes a false magic byte
  memcpy(stream + n, noise, sizeof(noise));
  n += sizeof(noise);
  memcpy(stream + n, golden::kActionBytes, sizeof(golden::kActionBytes));
  n += sizeof(golden::kActionBytes);
  memcpy(stream + n, golden::kCommandBytes, sizeof(golden::kCommandBytes));
  n += sizeof(golden::kCommandBytes);

  FrameDecoder decoder;
  decoder.Feed(stream, n);
  Incoming frame;
  CHECK(decoder.Next(&frame));
  CHECK(frame.type == MsgType::kAction);
  CHECK(decoder.Next(&frame));
  CHECK(frame.type == MsgType::kCommand);
  CHECK(!decoder.Next(&frame));
  CHECK_EQ(decoder.stats().frames, 2);
  CHECK_EQ(decoder.stats().bytes_discarded, sizeof(noise));
}

void TestDecodeResyncsAfterBadCrc() {
  g_case = "a corrupted frame does not swallow the next one";
  uint8_t corrupt[sizeof(golden::kActionBytes)];
  memcpy(corrupt, golden::kActionBytes, sizeof(corrupt));
  corrupt[7] ^= 0x40;  // flip a payload bit, CRC no longer matches

  FrameDecoder decoder;
  decoder.Feed(corrupt, sizeof(corrupt));
  decoder.Feed(golden::kCommandBytes, sizeof(golden::kCommandBytes));
  Incoming frame;
  CHECK(decoder.Next(&frame));
  CHECK(frame.type == MsgType::kCommand);
  CHECK_EQ(decoder.stats().frames, 1);
  CHECK(decoder.stats().crc_errors >= 1);
}

void TestDecodeRejectsOutboundAndUnknownTypes() {
  g_case = "inbound decoder drops state frames and unknown types";
  FrameDecoder decoder;
  decoder.Feed(golden::kStateBytes, sizeof(golden::kStateBytes));
  Incoming frame;
  CHECK(!decoder.Next(&frame));
  CHECK_EQ(decoder.stats().type_errors, 1);

  // Right length, wrong declared payload size -> payload error, dropped whole.
  uint8_t bad[kActionFrameSize];
  memcpy(bad, golden::kActionBytes, sizeof(bad));
  bad[4] = kActionPayloadSize - 1;  // shrink the declared payload
  // Recompute the CRC so only the length is wrong.
  const uint16_t crc = Crc16Ccitt(bad + 2, (kActionPayloadSize - 1) + 3);
  bad[kHeaderSize + kActionPayloadSize - 1] = static_cast<uint8_t>(crc & 0xFF);
  bad[kHeaderSize + kActionPayloadSize] = static_cast<uint8_t>(crc >> 8);
  FrameDecoder decoder2;
  decoder2.Feed(bad, kHeaderSize + (kActionPayloadSize - 1) + kCrcSize);
  CHECK(!decoder2.Next(&frame));
  CHECK_EQ(decoder2.stats().payload_errors, 1);
}

void TestDecodeRejectsWrongVersion() {
  g_case = "a frame from another protocol version is dropped whole";
  uint8_t bad[sizeof(golden::kActionBytes)];
  memcpy(bad, golden::kActionBytes, sizeof(bad));
  bad[2] = kProtocolVersion + 1;
  const uint16_t crc = Crc16Ccitt(bad + 2, kActionPayloadSize + 3);
  bad[kHeaderSize + kActionPayloadSize] = static_cast<uint8_t>(crc & 0xFF);
  bad[kHeaderSize + kActionPayloadSize + 1] = static_cast<uint8_t>(crc >> 8);

  FrameDecoder decoder;
  decoder.Feed(bad, sizeof(bad));
  decoder.Feed(golden::kCommandBytes, sizeof(golden::kCommandBytes));
  Incoming frame;
  CHECK(decoder.Next(&frame));
  CHECK(frame.type == MsgType::kCommand);
  CHECK_EQ(decoder.stats().version_errors, 1);
}

// ------------------------------------------------------------------ safety

constexpr float kDeg = 3.14159265f / 180.0f;

SensorSample GoodSample(uint32_t t_us, float theta_rad = 0.0f, float alpha_rad = 0.0f) {
  SensorSample s;
  s.theta_ok = true;
  s.theta_rad = theta_rad;
  s.theta_t_us = t_us;
  s.alpha_ok = true;
  s.alpha_rad = alpha_rad;
  s.alpha_t_us = t_us;
  s.magnet_ok = true;
  return s;
}

CommandFrame Cmd(Command command, uint32_t seq = 1) {
  CommandFrame c;
  c.seq = seq;
  c.command = static_cast<uint8_t>(command);
  return c;
}

ActionFrame Act(uint32_t seq, uint32_t ref, int16_t target_cdeg) {
  ActionFrame a;
  a.seq = seq;
  a.ref_state_seq = ref;
  a.target_cdeg = target_cdeg;
  return a;
}

// Arms a controller at t=1000us with state frame seq 1 recorded at that time.
SafetyController ArmedController(SafetyConfig cfg = SafetyConfig()) {
  SafetyController safety(cfg);
  safety.Begin(1000, 1);
  safety.OnSample(GoodSample(1000), 1000);
  safety.RecordStateFrame(1, 1000);
  safety.OnCommand(Cmd(Command::kArm), 1000);
  return safety;
}

void TestBootsDisarmed() {
  g_case = "boots disarmed with the torque off";
  SafetyController safety{SafetyConfig()};
  safety.Begin(0, 1);
  CHECK(safety.mode() == Mode::kDisarmed);
  CHECK(!safety.torque_should_be_on());
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kNone));
}

void TestArmNeedsHealthySensors() {
  g_case = "ARM is refused until both sensors are valid";
  SafetyController safety{SafetyConfig()};
  safety.Begin(0, 1);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 0) == AckCode::kRejectedNotArmed);
  CHECK(safety.mode() == Mode::kDisarmed);

  SensorSample no_magnet = GoodSample(1000);
  no_magnet.magnet_ok = false;
  safety.OnSample(no_magnet, 1000);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 1000) == AckCode::kRejectedNotArmed);

  safety.OnSample(GoodSample(2000, 10.0f * kDeg), 2000);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 2000) == AckCode::kOk);
  CHECK(safety.mode() == Mode::kArmed);
  // Arming adopts the measured angle instead of snapping the arm to centre.
  CHECK(safety.target_rad() > 9.9f * kDeg && safety.target_rad() < 10.1f * kDeg);
}

void TestArmRefusedOutsideLimit() {
  g_case = "ARM is refused when the arm already sits past the limit";
  SafetyController safety{SafetyConfig()};
  safety.Begin(0, 1);
  safety.OnSample(GoodSample(1000, 55.0f * kDeg), 1000);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 1000) == AckCode::kRejectedNotArmed);
  CHECK(safety.mode() == Mode::kDisarmed);
  // Disarmed, that same out-of-limit angle must not latch a fault.
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kNone));
}

void TestActionRejectedWhenDisarmed() {
  g_case = "actions are refused while disarmed";
  SafetyController safety{SafetyConfig()};
  safety.Begin(0, 1);
  safety.OnSample(GoodSample(1000), 1000);
  safety.RecordStateFrame(1, 1000);
  CHECK(safety.OnAction(Act(1, 1, 1000), 1500) == AckCode::kRejectedNotArmed);
  CHECK_EQ(safety.target_rad(), 0.0f);
}

void TestActionAcceptedAndSlewLimited() {
  g_case = "an accepted action is clamped and rate limited";
  SafetyController safety = ArmedController();
  // 20 ms after the state sample, ask for a full-scale +45 deg step.
  CHECK(safety.OnAction(Act(1, 1, 4500), 21000) == AckCode::kOk);
  // 180 deg/s over the 20 ms since the target last moved -> 3.6 deg.
  CHECK(safety.target_rad() > 3.5f * kDeg && safety.target_rad() < 3.7f * kDeg);
  CHECK((safety.flags() & kFlagSlewSaturated) != 0);
  CHECK_EQ(safety.last_action_seq(), 1);
}

void TestActionClampedToTravel() {
  g_case = "a target past the travel limit is clamped, not obeyed";
  SafetyConfig cfg;
  cfg.rate_limit_rad_s = 1000.0f;  // take the rate limiter out of the picture
  SafetyController safety = ArmedController(cfg);
  CHECK(safety.OnAction(Act(1, 1, 9000), 21000) == AckCode::kOk);  // 90 deg
  CHECK(safety.target_rad() < 45.01f * kDeg);
  CHECK(safety.target_rad() > 44.99f * kDeg);
  CHECK((safety.flags() & kFlagTargetClamped) != 0);
}

void TestStaleActionRejected() {
  g_case = "an action referencing an old sample is rejected";
  SafetyController safety = ArmedController();
  // Reference sample is from t=1000us; 41 ms later it is past the budget.
  CHECK(safety.OnAction(Act(1, 1, 1000), 42000) == AckCode::kRejectedStale);
  CHECK_EQ(safety.last_action_seq(), 0);
  CHECK((safety.flags() & kFlagActionRejected) != 0);
}

void TestUnknownReferenceRejected() {
  g_case = "an action referencing an unknown state frame is rejected";
  SafetyController safety = ArmedController();
  CHECK(safety.OnAction(Act(1, 999, 1000), 5000) == AckCode::kRejectedUnknownRef);
  CHECK(safety.OnAction(Act(2, 0, 1000), 5000) == AckCode::kRejectedUnknownRef);
}

void TestOutOfOrderRejected() {
  g_case = "replayed and reordered actions are dropped";
  SafetyController safety = ArmedController();
  safety.RecordStateFrame(2, 2000);
  CHECK(safety.OnAction(Act(5, 2, 100), 3000) == AckCode::kOk);
  CHECK(safety.OnAction(Act(5, 2, 4500), 4000) == AckCode::kRejectedOrder);
  CHECK(safety.OnAction(Act(4, 2, 4500), 4000) == AckCode::kRejectedOrder);
  CHECK_EQ(safety.last_action_seq(), 5);
}

void TestStaleActionsDoNotRefreshTheTimeout() {
  g_case = "rejected actions do not hold off the 100 ms timeout";
  SafetyController safety = ArmedController();
  uint32_t now = 1000;
  for (int i = 0; i < 12; ++i) {  // 120 ms of 10 ms cycles
    now += 10000;
    // A replay arrives every cycle: rejected, and must not count as activity.
    safety.OnAction(Act(1, 1, 0), now);
    safety.OnSample(GoodSample(now), now);
  }
  CHECK(safety.mode() == Mode::kFault);
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kActionTimeout));
  CHECK(!safety.torque_should_be_on());
}

void TestFreshActionsKeepItArmed() {
  g_case = "a steady 50 Hz action stream keeps the link alive";
  SafetyController safety = ArmedController();
  uint32_t now = 1000;
  uint32_t seq = 1;
  uint32_t state_seq = 1;
  for (int i = 0; i < 50; ++i) {  // 500 ms
    now += 10000;
    safety.OnSample(GoodSample(now), now);
    safety.RecordStateFrame(++state_seq, now);
    if (i % 2 == 0) CHECK(safety.OnAction(Act(seq++, state_seq, 0), now + 1000) == AckCode::kOk);
  }
  CHECK(safety.mode() == Mode::kArmed);
}

void TestSensorFailureFaultsOnlyWhenArmed() {
  g_case = "repeated sensor failures fault while armed, not while disarmed";
  SafetyController disarmed{SafetyConfig()};
  disarmed.Begin(0, 1);
  for (int i = 0; i < 20; ++i) {
    SensorSample bad;  // everything false
    disarmed.OnSample(bad, 1000 + i * 10000);
  }
  CHECK(disarmed.mode() == Mode::kDisarmed);
  CHECK_EQ(disarmed.fault(), static_cast<int>(Fault::kNone));

  SafetyController safety = ArmedController();
  uint32_t now = 1000;
  for (int i = 0; i < 6; ++i) {
    now += 5000;
    SensorSample bad;
    bad.alpha_ok = true;
    bad.alpha_rad = 0.0f;
    bad.alpha_t_us = now;
    bad.magnet_ok = true;
    bad.theta_ok = false;  // servo feedback gone
    safety.OnSample(bad, now);
  }
  CHECK(safety.mode() == Mode::kFault);
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kServoComm));
}

void TestMagnetLossFaultsWhileArmed() {
  g_case = "losing the magnet faults the armed rig";
  SafetyController safety = ArmedController();
  uint32_t now = 1000;
  for (int i = 0; i < 6; ++i) {
    now += 5000;
    SensorSample s = GoodSample(now);
    s.magnet_ok = false;
    safety.OnSample(s, now);
  }
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kEncoder));
  CHECK(!safety.torque_should_be_on());
}

void TestThetaLimitFaults() {
  g_case = "an out-of-limit measured angle faults immediately";
  SafetyController safety = ArmedController();
  safety.OnSample(GoodSample(5000, 55.0f * kDeg), 5000);
  CHECK(safety.mode() == Mode::kFault);
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kThetaLimit));
  // And the fault is latched: a healthy sample does not clear it.
  safety.OnSample(GoodSample(6000, 0.0f), 6000);
  CHECK(safety.mode() == Mode::kFault);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 6000) == AckCode::kFaultLatched);
}

void TestClearFaultThenRearm() {
  g_case = "CLEAR_FAULT returns to disarmed and allows a fresh ARM";
  SafetyController safety = ArmedController();
  safety.OnSample(GoodSample(5000, 55.0f * kDeg), 5000);
  CHECK(safety.mode() == Mode::kFault);
  CHECK(safety.OnCommand(Cmd(Command::kClearFault), 6000) == AckCode::kOk);
  CHECK(safety.mode() == Mode::kDisarmed);
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kNone));
  safety.OnSample(GoodSample(7000, 0.0f), 7000);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 7000) == AckCode::kOk);
}

void TestHelloResetsSessionWithoutRearming() {
  g_case = "HELLO starts a new session, disarmed, with no inherited action seq";
  SafetyController safety = ArmedController();
  safety.RecordStateFrame(2, 2000);
  CHECK(safety.OnAction(Act(9, 2, 0), 3000) == AckCode::kOk);
  const uint16_t before = safety.session_id();

  CHECK(safety.OnCommand(Cmd(Command::kHello), 4000) == AckCode::kOk);
  CHECK(safety.session_id() != before);
  CHECK(safety.mode() == Mode::kDisarmed);
  CHECK_EQ(safety.last_action_seq(), 0);

  // A reconnecting host starts its action numbering at 1 again: with the old
  // sequence still latched this would have been rejected as out of order.
  safety.OnSample(GoodSample(5000), 5000);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 5000) == AckCode::kOk);
  safety.RecordStateFrame(3, 5000);
  CHECK(safety.OnAction(Act(1, 3, 0), 6000) == AckCode::kOk);
}

void TestHelloKeepsLatchedFault() {
  g_case = "reconnecting does not clear a latched fault";
  SafetyController safety = ArmedController();
  safety.OnSample(GoodSample(5000, 55.0f * kDeg), 5000);
  CHECK(safety.mode() == Mode::kFault);
  safety.OnCommand(Cmd(Command::kHello), 6000);
  CHECK(safety.mode() == Mode::kFault);  // reconnecting is not a way out of it
  CHECK(!safety.torque_should_be_on());
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kThetaLimit));
  safety.OnSample(GoodSample(7000), 7000);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 7000) == AckCode::kFaultLatched);
}

void TestDisarmStopsDriving() {
  g_case = "DISARM drops the torque request";
  SafetyController safety = ArmedController();
  CHECK(safety.torque_should_be_on());
  CHECK(safety.OnCommand(Cmd(Command::kDisarm), 2000) == AckCode::kOk);
  CHECK(!safety.torque_should_be_on());
  safety.RecordStateFrame(2, 2000);
  CHECK(safety.OnAction(Act(1, 2, 1000), 2500) == AckCode::kRejectedNotArmed);
}

void TestTimeWrap() {
  g_case = "freshness survives the micros() wrap";
  const uint32_t before_wrap = 0xFFFFF000u;  // ~4 ms before wrapping
  SafetyController safety{SafetyConfig()};
  safety.Begin(before_wrap, 1);
  safety.OnSample(GoodSample(before_wrap), before_wrap);
  safety.RecordStateFrame(1, before_wrap);
  CHECK(safety.OnCommand(Cmd(Command::kArm), before_wrap) == AckCode::kOk);

  const uint32_t after_wrap = before_wrap + 10000;  // wrapped past zero
  CHECK(after_wrap < before_wrap);                  // the wrap really happened
  CHECK(safety.OnAction(Act(1, 1, 500), after_wrap) == AckCode::kOk);

  const uint32_t much_later = before_wrap + 50000;
  safety.RecordStateFrame(2, after_wrap);
  CHECK(safety.OnAction(Act(2, 1, 500), much_later) == AckCode::kRejectedStale);
}

// ------------------------------------------------------------ biped wire

void TestBipedEncodeMatchesGolden() {
  g_case = "biped frames encode like the Python golden frames";
  uint8_t buf[kMaxFrameSize];
  size_t n = EncodeBipedState(golden::MakeBipedState(), buf, sizeof(buf));
  CHECK_EQ(n, kBipedStateFrameSize);
  if (!BytesEqual(buf, n, golden::kBipedStateBytes, sizeof(golden::kBipedStateBytes))) {
    Fail(__LINE__, "biped state bytes differ from the Python encoder");
    PrintBytes("firmware", buf, n);
    PrintBytes("python  ", golden::kBipedStateBytes, sizeof(golden::kBipedStateBytes));
  }
  n = EncodeBipedAction(golden::MakeBipedAction(), buf, sizeof(buf));
  CHECK_EQ(n, kBipedActionFrameSize);
  CHECK(BytesEqual(buf, n, golden::kBipedActionBytes, sizeof(golden::kBipedActionBytes)));
  n = EncodeBipedLimits(golden::MakeBipedLimits(), buf, sizeof(buf));
  CHECK_EQ(n, kBipedLimitsFrameSize);
  CHECK(BytesEqual(buf, n, golden::kBipedLimitsBytes, sizeof(golden::kBipedLimitsBytes)));
  CHECK_EQ(EncodeBipedState(golden::MakeBipedState(), buf, kBipedStateFrameSize - 1), 0);
  n = EncodeBipedGains(golden::MakeBipedGains(), buf, sizeof(buf));
  CHECK_EQ(n, kBipedGainsFrameSize);
  CHECK(BytesEqual(buf, n, golden::kBipedGainsBytes, sizeof(golden::kBipedGainsBytes)));
  n = EncodeBipedServoGains(golden::MakeBipedServoGains(), buf, sizeof(buf));
  CHECK_EQ(n, kBipedServoGainsFrameSize);
  if (!BytesEqual(buf, n, golden::kBipedServoGainsBytes, sizeof(golden::kBipedServoGainsBytes))) {
    Fail(__LINE__, "servo gains bytes differ from the Python encoder");
    PrintBytes("firmware", buf, n);
    PrintBytes("python  ", golden::kBipedServoGainsBytes, sizeof(golden::kBipedServoGainsBytes));
  }
  CHECK_EQ(EncodeBipedServoGains(golden::MakeBipedServoGains(), buf, kBipedServoGainsFrameSize - 1),
           0);
  n = EncodeBipedServoVel(golden::MakeBipedServoVel(), buf, sizeof(buf));
  CHECK_EQ(n, kBipedServoVelFrameSize);
  CHECK(BytesEqual(buf, n, golden::kBipedServoVelBytes, sizeof(golden::kBipedServoVelBytes)));
  CHECK_EQ(EncodeBipedServoVel(golden::MakeBipedServoVel(), buf, kBipedServoVelFrameSize - 1), 0);
}

void TestBipedPolicyFramesMatchGolden() {
  g_case = "on-board policy frames: encode like Python, setup and cmd decode, the report is outbound";
  uint8_t buf[kMaxFrameSize];
  size_t n = EncodeBipedPolicySetup(golden::MakeBipedPolicySetup(), buf, sizeof(buf));
  CHECK_EQ(n, kBipedPolicySetupFrameSize);
  CHECK(BytesEqual(buf, n, golden::kBipedPolicySetupBytes, sizeof(golden::kBipedPolicySetupBytes)));
  n = EncodeBipedPolicyCmd(golden::MakeBipedPolicyCmd(), buf, sizeof(buf));
  CHECK_EQ(n, kBipedPolicyCmdFrameSize);
  CHECK(BytesEqual(buf, n, golden::kBipedPolicyCmdBytes, sizeof(golden::kBipedPolicyCmdBytes)));
  n = EncodeBipedPolicy(golden::MakeBipedPolicy(), buf, sizeof(buf));
  CHECK_EQ(n, kBipedPolicyFrameSize);
  if (!BytesEqual(buf, n, golden::kBipedPolicyBytes, sizeof(golden::kBipedPolicyBytes))) {
    Fail(__LINE__, "policy report bytes differ from the Python encoder");
    PrintBytes("firmware", buf, n);
    PrintBytes("python  ", golden::kBipedPolicyBytes, sizeof(golden::kBipedPolicyBytes));
  }
  CHECK_EQ(EncodeBipedPolicy(golden::MakeBipedPolicy(), buf, kBipedPolicyFrameSize - 1), 0);

  FrameDecoder decoder;
  decoder.Feed(golden::kBipedPolicySetupBytes, sizeof(golden::kBipedPolicySetupBytes));
  decoder.Feed(golden::kBipedPolicyBytes, sizeof(golden::kBipedPolicyBytes));
  decoder.Feed(golden::kBipedPolicyCmdBytes, sizeof(golden::kBipedPolicyCmdBytes));
  Incoming frame;
  CHECK(decoder.Next(&frame));
  CHECK(frame.type == MsgType::kBipedPolicySetup);
  const BipedPolicySetupFrame s = golden::MakeBipedPolicySetup();
  CHECK_EQ(frame.policy_setup.seq, s.seq);
  CHECK_EQ(frame.policy_setup.policy_id, s.policy_id);
  for (size_t j = 0; j < kMdJoints; ++j) {
    CHECK(frame.policy_setup.zero[j] == s.zero[j]);
    CHECK_EQ(frame.policy_setup.sign[j], s.sign[j]);
    CHECK_EQ(frame.policy_setup.slot[j], s.slot[j]);
  }
  CHECK(frame.policy_setup.counts_per_rad == s.counts_per_rad);
  for (int k = 0; k < 9; ++k) CHECK(frame.policy_setup.mount[k] == s.mount[k]);
  CHECK(decoder.Next(&frame));  // the report in between is dropped as the ESP32's own
  CHECK(frame.type == MsgType::kBipedPolicyCmd);
  const BipedPolicyCmdFrame c = golden::MakeBipedPolicyCmd();
  CHECK_EQ(frame.policy_cmd.seq, c.seq);
  CHECK_EQ(frame.policy_cmd.run, c.run);
  CHECK(frame.policy_cmd.vx == c.vx && frame.policy_cmd.vy == c.vy && frame.policy_cmd.wz == c.wz);
  CHECK(!decoder.Next(&frame));
  CHECK_EQ(decoder.stats().type_errors, 1);
}

void TestModeAndNetConfigFramesMatchGolden() {
  g_case = "BIPED_MODE and NET_CONFIG: encode like Python; NET_CONFIG decodes, BIPED_MODE is outbound";
  uint8_t buf[kMaxFrameSize];
  size_t n = EncodeBipedMode(golden::MakeBipedMode(), buf, sizeof(buf));
  CHECK_EQ(n, kBipedModeFrameSize);
  CHECK(BytesEqual(buf, n, golden::kBipedModeBytes, sizeof(golden::kBipedModeBytes)));
  CHECK_EQ(EncodeBipedMode(golden::MakeBipedMode(), buf, kBipedModeFrameSize - 1), 0);
  n = EncodeNetConfig(golden::MakeNetConfig(), buf, sizeof(buf));
  CHECK_EQ(n, kNetConfigFrameSize);
  CHECK(BytesEqual(buf, n, golden::kNetConfigBytes, sizeof(golden::kNetConfigBytes)));
  FrameDecoder decoder;
  decoder.Feed(golden::kBipedModeBytes, sizeof(golden::kBipedModeBytes));
  decoder.Feed(golden::kNetConfigBytes, sizeof(golden::kNetConfigBytes));
  Incoming frame;
  CHECK(decoder.Next(&frame));
  CHECK(frame.type == MsgType::kNetConfig);
  const NetConfigFrame want = golden::MakeNetConfig();
  CHECK_EQ(frame.net_config.seq, want.seq);
  CHECK_EQ(frame.net_config.key, want.key);
  CHECK_EQ(frame.net_config.len, want.len);
  CHECK(memcmp(frame.net_config.value, want.value, want.len) == 0);
  CHECK(!decoder.Next(&frame));
  CHECK_EQ(decoder.stats().type_errors, 1);
  // A length byte past the value field is a payload error, not a read past the buffer.
  uint8_t bad[kNetConfigFrameSize];
  memcpy(bad, golden::kNetConfigBytes, sizeof(bad));
  bad[kHeaderSize + 5] = kNetConfigValueMax + 1;
  const uint16_t crc = Crc16Ccitt(bad + 2, kHeaderSize - 2 + kNetConfigPayloadSize);
  bad[kHeaderSize + kNetConfigPayloadSize] = static_cast<uint8_t>(crc & 0xFF);
  bad[kHeaderSize + kNetConfigPayloadSize + 1] = static_cast<uint8_t>(crc >> 8);
  FrameDecoder d2;
  d2.Feed(bad, sizeof(bad));
  CHECK(!d2.Next(&frame));
  CHECK_EQ(d2.stats().payload_errors, 1);
}

void TestBipedDecodeGoldenGains() {
  g_case = "the decoder reads the golden BIPED_GAINS; a servo gains frame is the ESP32's own";
  FrameDecoder decoder;
  decoder.Feed(golden::kBipedGainsBytes, sizeof(golden::kBipedGainsBytes));
  decoder.Feed(golden::kBipedServoGainsBytes, sizeof(golden::kBipedServoGainsBytes));
  Incoming frame;
  CHECK(decoder.Next(&frame));
  CHECK(frame.type == MsgType::kBipedGains);
  const BipedGainsFrame g = golden::MakeBipedGains();
  CHECK_EQ(frame.gains.seq, g.seq);
  CHECK_EQ(frame.gains.p, g.p);
  CHECK_EQ(frame.gains.i, kGainKeep16);
  CHECK_EQ(frame.gains.d, g.d);
  CHECK_EQ(frame.gains.deadband, g.deadband);
  CHECK_EQ(frame.gains.acc, kGainKeep8);
  CHECK_EQ(frame.gains.dec, g.dec);
  CHECK(!decoder.Next(&frame));
  CHECK_EQ(decoder.stats().type_errors, 1);

  // One byte short: a payload error, nothing decoded.
  uint8_t buf[kMaxFrameSize];
  BipedGainsFrame f = golden::MakeBipedGains();
  const size_t n = EncodeBipedGains(f, buf, sizeof(buf));
  buf[4] = static_cast<uint8_t>(kBipedGainsPayloadSize - 1);
  const uint16_t crc = Crc16Ccitt(buf + 2, kBipedGainsPayloadSize - 1 + 3);
  buf[n - 3] = static_cast<uint8_t>(crc & 0xFF);
  buf[n - 2] = static_cast<uint8_t>(crc >> 8);
  FrameDecoder short_decoder;
  short_decoder.Feed(buf, n - 1);
  CHECK(!short_decoder.Next(&frame));
  CHECK_EQ(short_decoder.stats().payload_errors, 1);
}

void TestBipedDecodeGolden() {
  g_case = "the decoder reads the golden biped action and limits";
  FrameDecoder decoder;
  decoder.Feed(golden::kBipedActionBytes, sizeof(golden::kBipedActionBytes));
  decoder.Feed(golden::kBipedLimitsBytes, sizeof(golden::kBipedLimitsBytes));
  Incoming frame;
  CHECK(decoder.Next(&frame));
  CHECK(frame.type == MsgType::kBipedAction);
  const BipedActionFrame a = golden::MakeBipedAction();
  CHECK_EQ(frame.biped_action.seq, a.seq);
  CHECK_EQ(frame.biped_action.ref_state_seq, a.ref_state_seq);
  for (size_t j = 0; j < kBipedSlots; ++j) CHECK_EQ(frame.biped_action.target[j], a.target[j]);
  CHECK_EQ(frame.biped_action.flags, a.flags);
  CHECK(decoder.Next(&frame));
  CHECK(frame.type == MsgType::kBipedLimits);
  const BipedLimitsFrame l = golden::MakeBipedLimits();
  for (size_t j = 0; j < kBipedSlots; ++j) {
    CHECK_EQ(frame.limits.lo[j], l.lo[j]);
    CHECK_EQ(frame.limits.hi[j], l.hi[j]);
  }
  CHECK_EQ(frame.limits.rate_counts_s, l.rate_counts_s);
  CHECK_EQ(frame.limits.tilt_limit_cdeg, l.tilt_limit_cdeg);
  CHECK_EQ(frame.limits.drive_mask, l.drive_mask);
  CHECK_EQ(frame.limits.hold_mask, l.hold_mask);
  CHECK_EQ(frame.limits.hold_rate_counts_s, l.hold_rate_counts_s);
  CHECK(!decoder.Next(&frame));

  // The biped state frame travels the other way: dropped whole as a type error.
  FrameDecoder inbound;
  inbound.Feed(golden::kBipedStateBytes, sizeof(golden::kBipedStateBytes));
  CHECK(!inbound.Next(&frame));
  CHECK_EQ(inbound.stats().type_errors, 1);
}

// ---------------------------------------------------------- biped safety

constexpr uint16_t kMid = 512;

BipedSample BipedGood(uint32_t t_us, uint16_t counts = kMid) {
  BipedSample s;
  for (size_t j = 0; j < kBipedSlots; ++j) {
    s.pos_ok[j] = true;
    s.pos[j] = counts;
  }
  s.pos_t_us = t_us;
  s.imu_ok = true;
  s.imu_t_us = t_us;
  return s;
}

// Every slot driven, unless a test says otherwise.
BipedLimitsFrame Limits(uint16_t lo = 400, uint16_t hi = 624, uint16_t rate = 4000,
                        uint16_t tilt_cdeg = 4500) {
  BipedLimitsFrame l;
  l.seq = 1;
  for (size_t j = 0; j < kBipedSlots; ++j) {
    l.lo[j] = lo;
    l.hi[j] = hi;
  }
  l.rate_counts_s = rate;
  l.tilt_limit_cdeg = tilt_cdeg;
  l.drive_mask = (1u << kBipedSlots) - 1;
  return l;
}

// Robot v13 with the leg policy: slots 0-9 driven, 10-13 held at `hold`, 14 off.
BipedLimitsFrame V13Limits(uint16_t hold = 520, uint16_t hold_rate = 500) {
  BipedLimitsFrame l = Limits();
  l.drive_mask = 0x03FF;
  l.hold_mask = 0x3C00;
  for (size_t j = 10; j < kBipedSlots; ++j) l.lo[j] = l.hi[j] = j < 14 ? hold : 0;
  l.hold_rate_counts_s = hold_rate;
  return l;
}

BipedActionFrame BAct(uint32_t seq, uint32_t ref, uint16_t counts) {
  BipedActionFrame a;
  a.seq = seq;
  a.ref_state_seq = ref;
  for (size_t j = 0; j < kBipedSlots; ++j) a.target[j] = counts;
  return a;
}

// Armed at t=1000us, state frame seq 1 recorded then, every joint at 512.
BipedSafety ArmedBiped(BipedSafetyConfig cfg = BipedSafetyConfig()) {
  BipedSafety safety(cfg);
  safety.Begin(1000, 1);
  safety.OnSample(BipedGood(1000), 1000);
  safety.RecordStateFrame(1, 1000);
  safety.OnLimits(Limits());
  safety.OnCommand(Cmd(Command::kArm), 1000);
  return safety;
}

void TestBipedBootsDisarmed() {
  g_case = "biped boots disarmed, without limits";
  BipedSafety safety{BipedSafetyConfig()};
  safety.Begin(0, 1);
  CHECK(safety.mode() == Mode::kDisarmed);
  CHECK(!safety.torque_should_be_on());
  CHECK(!safety.limits_set());
  CHECK_EQ(safety.fault_joint(), kNoJoint);
}

void TestBipedArmNeedsLimitsAndSensors() {
  g_case = "biped ARM needs limits, every joint and the IMU";
  BipedSafety safety{BipedSafetyConfig()};
  safety.Begin(0, 1);
  safety.OnSample(BipedGood(1000), 1000);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 1000) == AckCode::kRejectedNotArmed);  // no limits
  CHECK(safety.OnLimits(Limits()) == AckCode::kOk);
  CHECK((safety.flags() & kBipedFlagLimitsSet) != 0);

  BipedSample missing = BipedGood(100000);
  missing.pos_ok[7] = false;  // and stale: the last good read is 99 ms old
  safety.OnSample(missing, 100000);
  CHECK(!safety.all_pos_valid());
  CHECK(safety.OnCommand(Cmd(Command::kArm), 100000) == AckCode::kRejectedNotArmed);

  BipedSample no_imu = BipedGood(200000);
  no_imu.imu_ok = false;
  safety.OnSample(no_imu, 200000);
  safety.OnSample(no_imu, 270000);
  CHECK(!safety.imu_valid());
  CHECK(safety.OnCommand(Cmd(Command::kArm), 270000) == AckCode::kRejectedNotArmed);

  safety.OnSample(BipedGood(280000), 280000);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 280000) == AckCode::kOk);
  CHECK(safety.mode() == Mode::kArmed);
  for (size_t j = 0; j < kBipedSlots; ++j) CHECK_EQ(safety.targets()[j], kMid);
}

void TestBipedArmRefusedOutsideLimits() {
  g_case = "biped ARM refuses a joint outside its limits";
  BipedSafety safety{BipedSafetyConfig()};
  safety.Begin(0, 1);
  BipedSample s = BipedGood(1000);
  s.pos[3] = 300;  // below lo = 400
  safety.OnSample(s, 1000);
  safety.OnLimits(Limits());
  CHECK(safety.OnCommand(Cmd(Command::kArm), 1000) == AckCode::kRejectedNotArmed);
  CHECK(safety.mode() == Mode::kDisarmed);
}

void TestBipedStartupRampLimits() {
  g_case = "biped startup ramp doubles drive bounds until standing";
  BipedSafetyConfig cfg;
  cfg.limit_margin_counts = 0;
  BipedSafety safety(cfg);
  safety.Begin(0, 1);
  CHECK(safety.OnLimits(Limits()) == AckCode::kOk);  // [400, 624] becomes [288, 736]
  BipedSample s = BipedGood(1000);
  s.pos[3] = 287;
  safety.OnSample(s, 1000);
  CHECK_EQ(safety.drive_out_of_range_mask(true), 1u << 3);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 1000, true) == AckCode::kRejectedNotArmed);
  s.pos[3] = 300;
  safety.OnSample(s, 1000);
  CHECK_EQ(safety.drive_out_of_range_mask(), 1u << 3);
  CHECK_EQ(safety.drive_out_of_range_mask(true), 0);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 1000, true) == AckCode::kOk);
  CHECK_EQ(safety.targets()[3], 300);
  safety.RecordStateFrame(1, 1000);
  CHECK(safety.OnAction(BAct(1, 1, 302), 21000) == AckCode::kOk);
  CHECK_EQ(safety.targets()[3], 302);
  safety.OnSample(s, 21000);
  CHECK(safety.mode() == Mode::kArmed);

  s.pos[3] = 400;
  safety.OnSample(s, 31000);
  safety.FinishStartupRamp();
  safety.RecordStateFrame(2, 51000);
  CHECK(safety.OnAction(BAct(2, 2, 302), 51000) == AckCode::kOk);
  CHECK_EQ(safety.targets()[3], 400);
  s.pos[3] = 399;
  safety.OnSample(s, 51000);
  CHECK(safety.fault() == Fault::kJointLimit);
}

void TestBipedLimitsValidated() {
  g_case = "biped limits: rejected when empty, out of range, or armed";
  BipedSafety safety{BipedSafetyConfig()};
  safety.Begin(0, 1);
  BipedLimitsFrame bad = Limits();
  bad.lo[4] = 700;  // lo above hi
  CHECK(safety.OnLimits(bad) == AckCode::kBadLimits);
  bad = Limits();
  bad.hi[9] = 3001;  // past the EM-2030's 3000
  CHECK(safety.OnLimits(bad) == AckCode::kBadLimits);
  CHECK(safety.OnLimits(Limits(400, 624, 0)) == AckCode::kBadLimits);
  CHECK(safety.OnLimits(Limits(400, 624, 4000, 0)) == AckCode::kBadLimits);
  CHECK(safety.OnLimits(Limits(400, 624, 4000, 9001)) == AckCode::kBadLimits);
  CHECK(!safety.limits_set());

  BipedSafety armed = ArmedBiped();
  CHECK(armed.OnLimits(Limits(0, 1023)) == AckCode::kRejectedArmed);
}

void TestBipedHelloDropsLimits() {
  g_case = "biped HELLO disarms and forgets the limits";
  BipedSafety safety = ArmedBiped();
  const uint16_t before = safety.session_id();
  safety.OnCommand(Cmd(Command::kHello), 2000);
  CHECK(safety.session_id() != before);
  CHECK(safety.mode() == Mode::kDisarmed);
  CHECK(!safety.limits_set());
  CHECK(safety.OnCommand(Cmd(Command::kArm), 2000) == AckCode::kRejectedNotArmed);
}

void TestBipedActionClampedAndSlewLimited() {
  g_case = "biped action: clamped to the limits, then rate limited";
  BipedSafety safety = ArmedBiped();
  const uint32_t v0 = safety.target_version();
  // 20 ms after the sample: 4000 counts/s allows 80 counts.
  CHECK(safety.OnAction(BAct(1, 1, 1000), 21000) == AckCode::kOk);
  CHECK(safety.target_version() != v0);
  for (size_t j = 0; j < kBipedSlots; ++j) CHECK_EQ(safety.targets()[j], kMid + 80);
  CHECK((safety.flags() & kBipedFlagTargetClamped) != 0);
  CHECK((safety.flags() & kBipedFlagSlewSaturated) != 0);

  // Far enough in time that only the limit binds (dt is capped at 100 ms).
  safety.RecordStateFrame(2, 200000);
  CHECK(safety.OnAction(BAct(2, 2, 1000), 201000) == AckCode::kOk);
  safety.RecordStateFrame(3, 400000);
  CHECK(safety.OnAction(BAct(3, 3, 1000), 401000) == AckCode::kOk);
  for (size_t j = 0; j < kBipedSlots; ++j) CHECK_EQ(safety.targets()[j], 624);

  // Within the limits and the rate: obeyed exactly, per joint.
  BipedActionFrame mixed = BAct(4, 3, 600);
  mixed.target[0] = 620;
  mixed.target[9] = 610;
  CHECK(safety.OnAction(mixed, 421000) == AckCode::kOk);
  CHECK_EQ(safety.targets()[0], 620);
  CHECK_EQ(safety.targets()[5], 600);
  CHECK_EQ(safety.targets()[9], 610);
  CHECK((safety.flags() & (kBipedFlagTargetClamped | kBipedFlagSlewSaturated)) == 0);
}

void TestBipedActionRejections() {
  g_case = "biped action: stale, unknown, out of order and disarmed are rejected";
  BipedSafety safety = ArmedBiped();
  CHECK(safety.OnAction(BAct(1, 1, 512), 62000) == AckCode::kRejectedStale);  // 61 ms
  CHECK(safety.OnAction(BAct(1, 99, 512), 2000) == AckCode::kRejectedUnknownRef);
  CHECK(safety.OnAction(BAct(5, 1, 512), 2000) == AckCode::kOk);
  CHECK(safety.OnAction(BAct(5, 1, 512), 3000) == AckCode::kRejectedOrder);
  CHECK(safety.OnAction(BAct(4, 1, 512), 3000) == AckCode::kRejectedOrder);
  CHECK((safety.flags() & kBipedFlagActionRejected) != 0);
  CHECK_EQ(safety.last_action_seq(), 5);
  safety.OnCommand(Cmd(Command::kDisarm), 4000);
  CHECK(safety.OnAction(BAct(6, 1, 512), 5000) == AckCode::kRejectedNotArmed);
}

void TestBipedTimeout() {
  g_case = "biped: no accepted action for 100 ms faults";
  BipedSafety safety = ArmedBiped();
  CHECK(safety.OnAction(BAct(1, 1, 512), 1500) == AckCode::kOk);
  uint32_t now = 1500;
  for (int i = 0; i < 6; ++i) {
    now += 20000;
    safety.RecordStateFrame(2 + i, now);
    // A replay of the accepted frame arrives every cycle: rejected, must not count.
    CHECK(safety.OnAction(BAct(1, 2 + i, 512), now) == AckCode::kRejectedOrder);
    safety.OnSample(BipedGood(now), now);
  }
  CHECK(safety.mode() == Mode::kFault);
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kActionTimeout));
  CHECK(!safety.torque_should_be_on());
}

void TestBipedTimeoutCountsFromTheServosArmed() {
  g_case = "biped: the action timeout counts from the end of ARM's servo writes";
  BipedSafety safety = ArmedBiped();  // ARM at 1000
  safety.ServosArmed(71000);          // its writes took 70 ms
  safety.OnSample(BipedGood(161000), 161000);
  CHECK(safety.mode() == Mode::kArmed);
  safety.OnSample(BipedGood(172000), 172000);
  CHECK(safety.mode() == Mode::kFault);
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kActionTimeout));

  BipedSafety disarmed{BipedSafetyConfig()};
  disarmed.Begin(0, 1);
  disarmed.ServosArmed(5000);  // nothing to do when not armed
  CHECK(disarmed.mode() == Mode::kDisarmed);
}

void TestBipedSteadyStreamStaysArmed() {
  g_case = "biped: a 50 Hz action stream keeps it armed";
  BipedSafety safety = ArmedBiped();
  uint32_t now = 1000;
  for (uint32_t i = 2; i < 60; ++i) {
    now += 20000;
    safety.OnSample(BipedGood(now), now);
    safety.RecordStateFrame(i, now);
    CHECK(safety.OnAction(BAct(i, i, 520), now + 15000) == AckCode::kOk);
  }
  CHECK(safety.mode() == Mode::kArmed);
}

void TestBipedServoLossNamesTheJoint() {
  g_case = "biped: one servo silent for 5 cycles faults, naming it";
  BipedSafety safety = ArmedBiped();
  uint32_t now = 1000;
  for (int i = 0; i < 5; ++i) {
    now += 20000;
    BipedSample s = BipedGood(now);
    s.pos_ok[6] = false;
    safety.OnSample(s, now);
    safety.RecordStateFrame(10 + i, now);
    safety.OnAction(BAct(10 + i, 10 + i, 512), now);
  }
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kServoComm));
  CHECK_EQ(safety.fault_joint(), 6);
}

void TestBipedImuLoss() {
  g_case = "biped: IMU silent faults";
  BipedSafetyConfig cfg;
  cfg.imu_fail_limit = 3;
  BipedSafety safety = ArmedBiped(cfg);
  uint32_t now = 1000;
  for (int i = 0; i < 3; ++i) {
    now += 20000;
    BipedSample s = BipedGood(now);
    s.imu_ok = false;
    safety.OnSample(s, now);
    safety.RecordStateFrame(10 + i, now);
    safety.OnAction(BAct(10 + i, 10 + i, 512), now);
  }
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kImu));
}

void TestBipedJointPastMarginFaults() {
  g_case = "biped: a joint pushed past limit + margin faults; inside the margin does not";
  BipedSafety safety = ArmedBiped();
  BipedSample s = BipedGood(21000);
  s.pos[2] = 624 + 160;  // exactly at the margin, 16 deg
  safety.OnSample(s, 21000);
  CHECK(safety.mode() == Mode::kArmed);
  s = BipedGood(41000);
  s.pos[2] = 624 + 161;
  safety.RecordStateFrame(2, 21000);
  safety.OnAction(BAct(2, 2, 512), 22000);
  safety.OnSample(s, 41000);
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kJointLimit));
  CHECK_EQ(safety.fault_joint(), 2);
}

void TestBipedTiltFaults() {
  g_case = "biped: tilting past the limit from the ARM pose faults";
  BipedSafety safety = ArmedBiped();  // armed with gravity (0, 0, -1), limit 45 deg
  BipedSample s = BipedGood(21000);
  const float a40 = 40.0f * kDeg;
  s.gravity[0] = sinf(a40);
  s.gravity[2] = -cosf(a40);
  safety.OnSample(s, 21000);
  CHECK(safety.mode() == Mode::kArmed);
  const float a50 = 50.0f * kDeg;
  s = BipedGood(31000);
  s.gravity[1] = sinf(a50);
  s.gravity[2] = -cosf(a50);
  safety.OnSample(s, 31000);
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kTilt));
}

void TestBipedRunLimits() {
  g_case = "biped run limits: recovery runs drop the tilt check and widen the measured margin; defaults otherwise";
  // Limits 400..624 (range 224): startup-ramp bounds 288..736, margin 160 -> a joint at 850 is inside.
  BipedSafety safety{BipedSafetyConfig()};
  safety.Begin(1000, 1);
  safety.OnSample(BipedGood(1000), 1000);
  safety.RecordStateFrame(1, 1000);
  safety.OnLimits(Limits());
  CHECK(safety.run_limits().tilt_check && !safety.run_limits().expanded_margin);
  BipedRunLimits run;
  run.tilt_check = false;
  run.expanded_margin = true;
  CHECK(safety.SetRunLimits(run) == AckCode::kOk);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 1000) == AckCode::kOk);
  CHECK(safety.SetRunLimits(BipedRunLimits()) == AckCode::kRejectedArmed);
  BipedSample s = BipedGood(21000);
  const float a120 = 120.0f * kDeg;  // rolled onto its back: no tilt fault
  s.gravity[0] = sinf(a120);
  s.gravity[2] = -cosf(a120);
  s.pos[3] = 850;
  safety.OnSample(s, 21000);
  CHECK(safety.mode() == Mode::kArmed);
  CHECK(safety.tilt_cos_from_arm() < -0.4f);
  s = BipedGood(41000);
  s.pos[3] = 900;  // past 736 + 160
  safety.OnSample(s, 41000);
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kJointLimit));
  // Targets still clamp to the normal limits (no startup ramp asked for).
  BipedSafety clamp{BipedSafetyConfig()};
  clamp.Begin(1000, 1);
  clamp.OnSample(BipedGood(1000), 1000);
  clamp.RecordStateFrame(1, 1000);
  clamp.OnLimits(Limits());
  clamp.SetRunLimits(run);
  clamp.OnCommand(Cmd(Command::kArm), 1000);
  clamp.OnAction(BAct(1, 1, 700), 51000);  // 50 ms of slew: 200 counts, past 624
  CHECK_EQ(clamp.targets()[0], 624);
  // A new BIPED_LIMITS or HELLO restores the default.
  clamp.OnCommand(Cmd(Command::kDisarm), 3000);
  clamp.OnLimits(Limits());
  CHECK(clamp.run_limits().tilt_check && !clamp.run_limits().expanded_margin);
  clamp.SetRunLimits(run);
  clamp.OnCommand(Cmd(Command::kHello), 4000);
  CHECK(clamp.run_limits().tilt_check);
}

void TestBipedFaultsOnlyWhenArmedAndLatch() {
  g_case = "biped: disarmed trouble does not fault; a fault survives HELLO";
  BipedSafety disarmed{BipedSafetyConfig()};
  disarmed.Begin(0, 1);
  disarmed.OnLimits(Limits());
  for (int i = 0; i < 30; ++i) {
    BipedSample bad;  // nothing read, no IMU
    disarmed.OnSample(bad, 1000 + i * 20000);
  }
  CHECK(disarmed.mode() == Mode::kDisarmed);

  BipedSafety safety = ArmedBiped();
  safety.Fail(Fault::kTilt);
  safety.OnCommand(Cmd(Command::kHello), 5000);
  CHECK(safety.mode() == Mode::kFault);
  CHECK(safety.OnCommand(Cmd(Command::kArm), 5000) == AckCode::kFaultLatched);
  CHECK(safety.OnCommand(Cmd(Command::kClearFault), 6000) == AckCode::kOk);
  CHECK(safety.mode() == Mode::kDisarmed);
  CHECK_EQ(safety.fault_joint(), kNoJoint);
}

void TestBipedStallFaults() {
  g_case = "biped: with the stall rule on, a joint held off target without moving for 0.5 s faults, naming it";
  BipedSafetyConfig cfg;
  cfg.stall_fault = true;
  BipedSafety safety = ArmedBiped(cfg);  // every joint at 512
  uint32_t now = 1000;
  uint32_t seq = 1;
  // Joint 3 is told to go to 620 (10 deg from where it stays) and never gets there: 30 cycles.
  for (int i = 0; i < 30 && safety.mode() == Mode::kArmed; ++i) {
    now += 20000;
    safety.RecordStateFrame(++seq, now);
    BipedActionFrame a = BAct(seq, seq, 512);
    a.target[3] = 620;
    safety.OnAction(a, now + 1000);
    BipedSample s = BipedGood(now + 2000);
    s.pos[3] = 520 + (i % 2);  // twitching by one count is not moving
    safety.OnSample(s, now + 2000);
  }
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kStall));
  CHECK_EQ(safety.fault_joint(), 3);
  CHECK(!safety.torque_should_be_on());
}

void TestBipedStallRuleOffByDefault() {
  g_case = "biped: by default (since 2026-10-19) a joint held off target is no fault";
  BipedSafety safety = ArmedBiped();
  uint32_t now = 1000;
  uint32_t seq = 1;
  for (int i = 0; i < 60; ++i) {  // 1.2 s, twice the old stall time
    now += 20000;
    safety.RecordStateFrame(++seq, now);
    BipedActionFrame a = BAct(seq, seq, 512);
    a.target[3] = 620;
    safety.OnAction(a, now + 1000);
    BipedSample s = BipedGood(now + 2000);
    s.pos[3] = 520;
    safety.OnSample(s, now + 2000);
  }
  CHECK(safety.mode() == Mode::kArmed);
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kNone));
  CHECK(safety.torque_should_be_on());
}

void TestBipedNoStallWhileMovingOrClose() {
  g_case = "biped: a joint on its way, or within 8 deg, is not a stall; one that arrives short is";
  BipedSafetyConfig cfg;
  cfg.stall_fault = true;
  cfg.limit_margin_counts = 1000;  // only the stall rule in play
  BipedSafety safety = ArmedBiped(cfg);
  uint32_t now = 1000;
  uint32_t seq = 1;
  uint16_t pos0 = 380;
  auto cycle = [&]() {
    now += 20000;
    safety.RecordStateFrame(++seq, now);
    BipedActionFrame a = BAct(seq, seq, 512);
    a.target[0] = 620;       // far away
    a.target[1] = 512 + 79;  // 79 counts off and never moves: under the threshold
    safety.OnAction(a, now + 1000);
    BipedSample s = BipedGood(now + 2000);
    s.pos[0] = pos0;
    s.pos[1] = 512;
    safety.OnSample(s, now + 2000);
  };
  // 0.52 s on the way at 6 counts per sample: 84+ off target the whole time, never a stall.
  for (int i = 0; i < 26; ++i) {
    pos0 = static_cast<uint16_t>(pos0 + 6);
    cycle();
  }
  CHECK(safety.mode() == Mode::kArmed);
  // Arrives at 536 and stops 84 counts short: that is pushing into something.
  for (int i = 0; i < 30 && safety.mode() == Mode::kArmed; ++i) cycle();
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kStall));
  CHECK_EQ(safety.fault_joint(), 0);
}

void TestBipedLimitsRoles() {
  g_case = "biped limits: slot roles must be disjoint, on servos that exist, and held at one count";
  BipedSafetyConfig cfg;
  cfg.slot_mask = 0x03FF;  // as if slots 10-14 had no servo
  BipedSafety safety(cfg);
  safety.Begin(0, 1);
  BipedLimitsFrame l = Limits();
  CHECK(safety.OnLimits(l) == AckCode::kBadLimits);  // drives slots without a servo
  l.drive_mask = 0x03FF;
  CHECK(safety.OnLimits(l) == AckCode::kOk);
  CHECK_EQ(safety.active_mask(), 0x03FF);

  BipedSafety v13{BipedSafetyConfig()};
  v13.Begin(0, 1);
  CHECK_EQ(v13.active_mask(), (1u << kBipedSlots) - 1);  // before limits: every slot
  l = V13Limits();
  l.drive_mask |= 0x0400;  // slot 10 both driven and held
  CHECK(v13.OnLimits(l) == AckCode::kBadLimits);
  l = V13Limits();
  l.hi[11] = 521;  // a held slot needs lo == hi
  CHECK(v13.OnLimits(l) == AckCode::kBadLimits);
  CHECK(v13.OnLimits(V13Limits(520, 0)) == AckCode::kBadLimits);  // holds need a rate
  l = V13Limits();
  l.drive_mask = l.hold_mask = 0;
  CHECK(v13.OnLimits(l) == AckCode::kBadLimits);  // nothing to do
  l = V13Limits();
  l.lo[14] = 900;  // an off slot's limits mean nothing
  l.hi[14] = 3;
  CHECK(v13.OnLimits(l) == AckCode::kOk);
  CHECK_EQ(v13.drive_mask(), 0x03FF);
  CHECK_EQ(v13.hold_mask(), 0x3C00);
  CHECK_EQ(v13.active_mask(), 0x3FFF);
}

void TestBipedEm3Defaults() {
  g_case = "biped defaults are the EM-2030's: counts up to 3000, margins in its counts";
  const BipedSafetyConfig cfg;
  CHECK_EQ(cfg.count_max, 3000);
  CHECK_EQ(cfg.limit_margin_counts, 160);  // 16 deg at 10 counts/deg
  CHECK_EQ(cfg.stall_error_counts, 80);    // 8 deg
  CHECK_EQ(cfg.stall_move_counts, 5);
  CHECK(!cfg.stall_fault);
  BipedSafety safety(cfg);
  safety.Begin(0, 1);
  CHECK(safety.OnLimits(Limits(600, 3000)) == AckCode::kOk);
  CHECK(safety.OnLimits(Limits(600, 3001)) == AckCode::kBadLimits);
}

void TestBipedHeldSlotsWalkToTheirCount() {
  g_case = "biped: held slots go from where ARM finds them to their count at hold_rate, whatever the actions say";
  BipedSafety safety{BipedSafetyConfig()};
  safety.Begin(1000, 1);
  BipedSample s = BipedGood(1000);
  s.pos[10] = 300;  // far outside anything: held slots may be anywhere at ARM
  s.pos[13] = 525;
  s.pos_ok[14] = false;  // off: never needs to answer
  s.pos[14] = 0;
  safety.OnSample(s, 1000);
  safety.RecordStateFrame(1, 1000);
  CHECK(safety.OnLimits(V13Limits(520, 500)) == AckCode::kOk);
  CHECK(safety.all_pos_valid());
  CHECK(safety.OnCommand(Cmd(Command::kArm), 1000) == AckCode::kOk);
  CHECK_EQ(safety.targets()[10], 300);
  CHECK_EQ(safety.targets()[14], 0);
  uint32_t now = 1000;
  uint32_t seq = 1;
  // 500 counts/s, 10 per 20 ms action; the actions ask for 900 everywhere.
  for (int i = 0; i < 10; ++i) {
    now += 20000;
    safety.RecordStateFrame(++seq, now);
    CHECK(safety.OnAction(BAct(seq, seq, 900), now) == AckCode::kOk);
    BipedSample t = BipedGood(now);
    t.pos[10] = safety.targets()[10];
    t.pos_ok[14] = false;
    safety.OnSample(t, now);
  }
  CHECK_EQ(safety.targets()[10], 400);   // 300 + 10 x 10, on its way
  CHECK_EQ(safety.targets()[13], 520);   // 5 away: arrived at once
  CHECK_EQ(safety.targets()[14], 0);     // off: untouched
  CHECK_EQ(safety.targets()[0], 624);    // driven: clamped to its limit
  CHECK(safety.mode() == Mode::kArmed);  // slot 10 is 120 from its count, but not there yet
  for (int i = 0; i < 20; ++i) {
    now += 20000;
    safety.RecordStateFrame(++seq, now);
    safety.OnAction(BAct(seq, seq, 900), now);
    BipedSample t = BipedGood(now);
    t.pos[10] = safety.targets()[10];
    t.pos_ok[14] = false;
    safety.OnSample(t, now);
  }
  CHECK_EQ(safety.targets()[10], 520);
  CHECK(safety.mode() == Mode::kArmed);
  // Arrived: pushed more than the margin away from its count now faults, naming it.
  now += 20000;
  safety.RecordStateFrame(++seq, now);
  safety.OnAction(BAct(seq, seq, 900), now);
  BipedSample t = BipedGood(now);
  t.pos[12] = 520 + 161;
  t.pos_ok[14] = false;
  safety.OnSample(t, now);
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kJointLimit));
  CHECK_EQ(safety.fault_joint(), 12);
}

void TestBipedOffSlotsAreLeftAlone() {
  g_case = "biped: an off slot that stops answering is no fault, a held one is";
  BipedSafety safety{BipedSafetyConfig()};
  safety.Begin(1000, 1);
  BipedSample s = BipedGood(1000);
  s.pos[10] = s.pos[11] = s.pos[12] = s.pos[13] = 520;
  safety.OnSample(s, 1000);
  safety.RecordStateFrame(1, 1000);
  safety.OnLimits(V13Limits(520));
  CHECK(safety.OnCommand(Cmd(Command::kArm), 1000) == AckCode::kOk);
  uint32_t now = 1000;
  for (uint32_t i = 2; i < 12; ++i) {
    now += 20000;
    BipedSample t = BipedGood(now);
    t.pos[10] = t.pos[11] = t.pos[12] = t.pos[13] = 520;
    t.pos_ok[14] = false;
    safety.OnSample(t, now);
    safety.RecordStateFrame(i, now);
    safety.OnAction(BAct(i, i, 512), now);
  }
  CHECK(safety.mode() == Mode::kArmed);
  CHECK((safety.flags() & kBipedFlagPosValid) != 0);
  for (uint32_t i = 12; i < 18 && safety.mode() == Mode::kArmed; ++i) {
    now += 20000;
    BipedSample t = BipedGood(now);
    t.pos[10] = t.pos[12] = t.pos[13] = 520;
    t.pos_ok[11] = false;
    t.pos_ok[14] = false;
    safety.OnSample(t, now);
    safety.RecordStateFrame(i, now);
    safety.OnAction(BAct(i, i, 512), now);
  }
  CHECK_EQ(safety.fault(), static_cast<int>(Fault::kServoComm));
  CHECK_EQ(safety.fault_joint(), 11);
}

// ------------------------------------------------------------ servo packets

void CheckPacket(const char* what, const uint8_t* got, size_t n, const uint8_t* want, size_t m) {
  ++g_checks;
  if (!BytesEqual(got, n, want, m)) {
    printf("FAIL  %s: %s differs from ostrbot/scs.py\n", g_case, what);
    PrintBytes("firmware", got, n);
    PrintBytes("python  ", want, m);
    ++g_failures;
  }
}

// What Em3Bus::Write sends: [reg, data...] as the WRITE parameters.
size_t WritePacket(uint8_t id, uint8_t reg, const uint8_t* data, size_t n, uint8_t* out) {
  uint8_t params[16];
  params[0] = reg;
  memcpy(params + 1, data, n);
  return em3::BuildPacket(id, em3::kInstWrite, params, static_cast<uint8_t>(n + 1), out, 64);
}

void TestEm3PacketsMatchTheSetupTool() {
  g_case = "EM-2030 packets are the ones the setup tool sends, little-endian";
  uint8_t out[64];
  const uint8_t read[2] = {em3::kRegPresentVoltage, em3::kStatusLen};
  size_t n = em3::BuildPacket(31, em3::kInstRead, read, 2, out, sizeof(out));
  CheckPacket("status read", out, n, golden::kEm3StatusReadBytes, sizeof(golden::kEm3StatusReadBytes));

  uint8_t goal[6];
  const size_t g = em3::EncodeArmGoal(1234, 150, 40, goal);
  CHECK_EQ(g, 6);
  n = WritePacket(13, em3::kRegTargetPosition, goal, g, out);
  CheckPacket("ARM goal", out, n, golden::kEm3ArmGoalBytes, sizeof(golden::kEm3ArmGoalBytes));
  CHECK_EQ(em3::kRegTargetAcc, em3::kRegTargetPosition + 4);

  em3::Gains gains;
  gains.p = 24000;
  gains.i = 7;
  gains.d = 600;
  gains.deadband_cw = 3;
  gains.deadband_ccw = 4;
  gains.punch = 5;
  uint8_t block[em3::kGainBlockLen];
  em3::EncodeGainBlock(gains, block);
  n = WritePacket(13, em3::kRegCwDeadband, block, sizeof(block), out);
  CheckPacket("gain block", out, n, golden::kEm3GainBlockWriteBytes,
              sizeof(golden::kEm3GainBlockWriteBytes));
  CHECK_EQ(em3::kPGain, 24000);
  CHECK_EQ(em3::kRegPGain, em3::kRegCwDeadband + 3);

  const uint8_t settings[2] = {em3::kRegCwDeadband, em3::kSettingsLen};
  n = em3::BuildPacket(13, em3::kInstRead, settings, 2, out, sizeof(out));
  CheckPacket("settings read", out, n, golden::kEm3SettingsReadBytes,
              sizeof(golden::kEm3SettingsReadBytes));

  const uint8_t ids[3] = {11, 12, 35};
  const uint16_t counts[3] = {1500, 3000, 7};
  n = em3::BuildSyncWriteGoals(ids, counts, 3, out, sizeof(out));
  CheckPacket("sync goals", out, n, golden::kEm3SyncGoalsBytes, sizeof(golden::kEm3SyncGoalsBytes));

  // Fifteen servos fit the driver's 64-byte packet; nothing is built for none.
  uint8_t ids15[15];
  uint16_t counts15[15];
  for (int i = 0; i < 15; ++i) {
    ids15[i] = static_cast<uint8_t>(11 + i);
    counts15[i] = 1500;
  }
  CHECK_EQ(em3::BuildSyncWriteGoals(ids15, counts15, 15, out, sizeof(out)), 6 + 2 + 45);
  CHECK_EQ(em3::BuildSyncWriteGoals(ids15, counts15, 0, out, sizeof(out)), 0);
}

void TestEm3Gains() {
  g_case = "EM-2030 gains: the block both ways, the NVS bytes, a request on a baseline";
  em3::Gains base;
  base.p = 6000;
  base.i = 1;
  base.d = 150;
  base.deadband_cw = 2;
  base.deadband_ccw = 6;
  base.punch = 9;
  base.acc = 151;
  base.dec = 149;
  uint8_t block[em3::kGainBlockLen];
  em3::EncodeGainBlock(base, block);
  CHECK_EQ(block[3], 6000 & 0xFF);  // P little-endian at 0x1B
  CHECK_EQ(block[4], 6000 >> 8);
  em3::Gains back;
  em3::ParseGainBlock(block, &back);
  CHECK_EQ(back.d, 150);
  CHECK_EQ(back.acc, 0);  // not in the block
  back.acc = base.acc;
  back.dec = base.dec;
  CHECK(back == base);
  uint8_t stored[em3::kStoredGainsLen];
  em3::PackGains(base, stored);
  em3::Gains unpacked;
  em3::UnpackGains(stored, &unpacked);
  CHECK(unpacked == base);

  // The defaults: P 24000, everything else the baseline's.
  em3::Gains g = em3::Resolve(em3::GainRequest(), base);
  CHECK_EQ(g.p, 24000);
  em3::Gains expect = base;
  expect.p = 24000;
  CHECK(g == expect);
  // Every value set; the deadband sets both sides, the punch stays the baseline's.
  em3::GainRequest want;
  want.p = 18000;
  want.i = 0;
  want.d = 600;
  want.deadband = 0;
  want.acc = 0;
  want.dec = 40;
  g = em3::Resolve(want, base);
  CHECK_EQ(g.p, 18000);
  CHECK_EQ(g.i, 0);
  CHECK_EQ(g.d, 600);
  CHECK_EQ(g.deadband_cw, 0);
  CHECK_EQ(g.deadband_ccw, 0);
  CHECK_EQ(g.punch, 9);
  CHECK_EQ(g.acc, 0);
  CHECK_EQ(g.dec, 40);
  // All kept: the baseline, P included.
  want.p = em3::kKeep16;
  want.i = want.d = em3::kKeep16;
  want.deadband = want.acc = want.dec = em3::kKeep8;
  CHECK(em3::Resolve(want, base) == base);
  CHECK(em3::kKeep16 == kGainKeep16 && em3::kKeep8 == kGainKeep8);
}

void TestEm3StatusParse() {
  g_case = "an EM-2030 status read: voltage, temperature, then the position at 0x4A, little-endian";
  // 0x40 voltage 7.4 V, 0x41 35 C, pwm, profile velocity, profile position, velocity,
  // 0x4A position 1777 = 0x06F1.
  const uint8_t reply[12] = {74, 35, 0x10, 0x00, 0, 0, 0xF0, 0x06, 0, 0, 0xF1, 0x06};
  uint16_t counts = 0;
  uint8_t volt = 0, temp = 0;
  em3::ParseStatus(reply, &counts, &volt, &temp);
  CHECK_EQ(counts, 1777);
  CHECK_EQ(volt, 74);
  CHECK_EQ(temp, 35);
}

// A status packet is framed like an instruction packet, with the error byte where
// the instruction goes: FF FF ID LEN ERR DATA CHK.
size_t StatusPacket(uint8_t id, uint8_t error, const uint8_t* data, uint8_t n, uint8_t* out) {
  return em3::BuildPacket(id, error, data, n, out, 64);
}

// Feeds bytes until the parser has an answer; kMore if they ran out first.
em3::Reply FeedReply(em3::ReplyParser& parser, const uint8_t* bytes, size_t n,
                     size_t* used = nullptr) {
  for (size_t i = 0; i < n; ++i) {
    const em3::Reply r = parser.Feed(bytes[i]);
    if (r != em3::Reply::kMore) {
      if (used != nullptr) *used = i + 1;
      return r;
    }
  }
  if (used != nullptr) *used = n;
  return em3::Reply::kMore;
}

void TestEm3PingReplyCarriesTheModel() {
  g_case = "an EM-2030 answers a ping with its 2-byte model number, and that is an answer";
  // 2026-11-02 on the robot the firmware wanted the SC0043's LEN 2 and no servo
  // answered. FF FF 0B 04, error 0, model 20303 = 0x4F4F, ~(0B+04+00+4F+4F) = 0x52.
  const uint8_t reply[8] = {0xFF, 0xFF, 0x0B, 0x04, 0x00, 0x4F, 0x4F, 0x52};
  uint8_t built[64];
  CheckPacket("ping reply", built, StatusPacket(11, 0, reply + 5, 2, built), reply, 8);

  em3::ReplyParser ping(11, em3::kAnyLength, nullptr);
  size_t used = 0;
  CHECK(FeedReply(ping, reply, 8, &used) == em3::Reply::kData);
  CHECK_EQ(used, 8);  // the checksum ends it
  CHECK_EQ(ping.error_byte(), 0);
  CHECK_EQ(em3::GetU16(reply + 5), em3::kModelEm2030);

  // What every ping asked for before: no data. That reply was refused.
  em3::ReplyParser old(11, 0, nullptr);
  CHECK(FeedReply(old, reply, 8) == em3::Reply::kBad);

  // The same bytes answer a 2-byte read of MODEL_NUMBER.
  uint8_t model[2] = {};
  em3::ReplyParser read(11, 2, model);
  CHECK(FeedReply(read, reply, 8) == em3::Reply::kData);
  CHECK_EQ(em3::GetU16(model), em3::kModelEm2030);

  // The error byte alone (an SCS servo's ping answer; an EM3 in alarm, 0x24) is
  // an answer to a ping too, and so is one behind stray bytes.
  uint8_t bytes[64];
  size_t n = StatusPacket(11, 0x24, nullptr, 0, bytes);
  em3::ReplyParser bare(11, em3::kAnyLength, nullptr);
  CHECK(FeedReply(bare, bytes, n) == em3::Reply::kData);
  CHECK_EQ(bare.error_byte(), 0x24);
  const uint8_t noisy[11] = {0x00, 0xFF, 0x12, 0xFF, 0xFF, 0x0B, 0x04, 0x00, 0x4F, 0x4F, 0x52};
  em3::ReplyParser late(11, em3::kAnyLength, nullptr);
  CHECK(FeedReply(late, noisy, 11, &used) == em3::Reply::kData);
  CHECK_EQ(used, 11);

  // Another servo's answer, or a broken one, is not.
  em3::ReplyParser other(12, em3::kAnyLength, nullptr);
  CHECK(FeedReply(other, reply, 8) == em3::Reply::kBad);
  uint8_t broken[8];
  memcpy(broken, reply, 8);
  broken[7] ^= 0x01;
  em3::ReplyParser bad_sum(11, em3::kAnyLength, nullptr);
  CHECK(FeedReply(bad_sum, broken, 8) == em3::Reply::kBad);
  const uint8_t too_short[6] = {0xFF, 0xFF, 0x0B, 0x01, 0x00, 0xF3};
  em3::ReplyParser short_len(11, em3::kAnyLength, nullptr);
  CHECK(FeedReply(short_len, too_short, 6) == em3::Reply::kBad);
}

void TestEm3ReplyParser() {
  g_case = "EM-2030 status packets: the status read, a write's answer, an alarm, refusals";
  const uint8_t status[12] = {74, 35, 0x10, 0x00, 0, 0, 0xF0, 0x06, 0, 0, 0xF1, 0x06};
  uint8_t bytes[64];
  size_t n = StatusPacket(31, 0, status, 12, bytes);
  CHECK_EQ(n, 18);

  uint8_t out[em3::kStatusLen] = {};
  em3::ReplyParser read(31, em3::kStatusLen, out);
  CHECK(read.hunting());
  read.Feed(0xFF);
  CHECK(read.hunting());
  read.Feed(0xFF);
  CHECK(!read.hunting());
  size_t used = 0;
  CHECK(FeedReply(read, bytes + 2, n - 2, &used) == em3::Reply::kData);
  CHECK_EQ(used, n - 2);
  CHECK(memcmp(out, status, sizeof(status)) == 0);
  CHECK(read.Feed(0x00) == em3::Reply::kData);  // finished: stays finished

  // A write is answered with the error byte alone.
  n = StatusPacket(13, 0, nullptr, 0, bytes);
  em3::ReplyParser write(13, 0, nullptr);
  CHECK(FeedReply(write, bytes, n) == em3::Reply::kData);

  // A servo in alarm answers a read with the error byte alone: no data, the alarm kept.
  n = StatusPacket(31, 0x24, nullptr, 0, bytes);
  uint8_t untouched[em3::kStatusLen] = {};
  em3::ReplyParser alarm(31, em3::kStatusLen, untouched);
  CHECK(FeedReply(alarm, bytes, n) == em3::Reply::kNoData);
  CHECK_EQ(alarm.error_byte(), 0x24);
  CHECK_EQ(untouched[0], 0);

  // A length that answers some other request.
  const uint8_t word[2] = {0xC0, 0x5D};
  n = StatusPacket(31, 0, word, 2, bytes);
  em3::ReplyParser wrong_len(31, em3::kStatusLen, out);
  CHECK(FeedReply(wrong_len, bytes, n) == em3::Reply::kBad);
  em3::ReplyParser write_got_data(31, 0, nullptr);
  CHECK(FeedReply(write_got_data, bytes, n) == em3::Reply::kBad);
}

void TestEm3FormatIds() {
  g_case = "boot log: the servos of one finding, runs of IDs as ranges";
  // The firmware's own table (board_config.h): 11..15, 21..25, 31..35.
  char text[kLogTextMax + 1];
  CHECK_EQ(em3::FormatIds(kBipedServoIds, kBipedSlots, 0x7FFF, text, sizeof(text)), 17);
  CHECK(strcmp(text, "11-15 21-25 31-35") == 0);
  em3::FormatIds(kBipedServoIds, kBipedSlots, 0x01FF, text, sizeof(text));  // slots 0..8
  CHECK(strcmp(text, "11-15 21-24") == 0);
  em3::FormatIds(kBipedServoIds, kBipedSlots, 0x5555, text, sizeof(text));
  CHECK(strcmp(text, "11 13 15 22 24 31 33 35") == 0);
  em3::FormatIds(kBipedServoIds, kBipedSlots, 1u << 10, text, sizeof(text));
  CHECK(strcmp(text, "31") == 0);
  CHECK_EQ(em3::FormatIds(kBipedServoIds, kBipedSlots, 0, text, sizeof(text)), 0);
  CHECK(strcmp(text, "") == 0);
  // Cut to the buffer, always terminated; bits past the table ignored.
  CHECK_EQ(em3::FormatIds(kBipedServoIds, kBipedSlots, 0x7FFF, text, 9), 8);
  CHECK(strcmp(text, "11-15 21") == 0);
  em3::FormatIds(kBipedServoIds, 3, 0x7FFF, text, sizeof(text));
  CHECK(strcmp(text, "11-13") == 0);
}

void TestEm3FormatMisses() {
  g_case = "DISARM log: unanswered reads per servo, split over lines that fit";
  uint32_t missed[kBipedSlots] = {};
  uint32_t lost[kBipedSlots] = {};
  char text[kLogTextMax + 1];
  size_t from = 0;
  CHECK_EQ(em3::FormatMisses(kBipedServoIds, missed, lost, kBipedSlots, &from, text,
                             sizeof(text)),
           0);
  CHECK(strcmp(text, "") == 0);
  CHECK_EQ(from, kBipedSlots);

  missed[2] = 12;   // servo 13
  missed[3] = 3;    // servo 14, one of them lost on the retry too
  lost[3] = 1;
  from = 0;
  em3::FormatMisses(kBipedServoIds, missed, lost, kBipedSlots, &from, text, sizeof(text));
  CHECK(strcmp(text, " 13:12 14:3/1") == 0);
  CHECK_EQ(from, kBipedSlots);

  // Every servo: what does not fit goes on the next line, none twice, none lost.
  for (size_t k = 0; k < kBipedSlots; ++k) missed[k] = 1000 + k;
  from = 0;
  int lines = 0, items = 0;
  while (from < kBipedSlots && lines < 5) {
    const size_t n = em3::FormatMisses(kBipedServoIds, missed, lost, kBipedSlots, &from, text, 30);
    CHECK(n > 0 && n < 30);
    for (size_t c = 0; c < n; ++c) items += text[c] == ':';
    ++lines;
  }
  CHECK_EQ(items, static_cast<int>(kBipedSlots));
  CHECK(lines >= 3);
}

// -------------------------------------------------------------- gyro bias

void TestGyroBiasStillWindow() {
  g_case = "gyro bias: a still window gives its mean";
  GyroBias bias(10, 0.01f);
  float g[3] = {0.01f, -0.02f, 0.003f};
  CHECK(!bias.Feed(g));  // not started: ignored
  bias.Start();
  bool done = false;
  for (int i = 0; i < 10; ++i) {
    g[0] = 0.01f + ((i % 2) ? 0.002f : -0.002f);
    done = bias.Feed(g);
  }
  CHECK(done);
  CHECK(bias.calibrated());
  CHECK(!bias.active());
  CHECK(fabsf(bias.bias()[0] - 0.01f) < 1e-4f);
  CHECK(fabsf(bias.bias()[1] + 0.02f) < 1e-6f);
}

void TestGyroBiasRejectsMotion() {
  g_case = "gyro bias: a window that moved is discarded, the next still one is taken";
  GyroBias bias(10, 0.01f);
  bias.Start();
  float g[3] = {0.0f, 0.0f, 0.0f};
  for (int i = 0; i < 10; ++i) {
    g[2] = (i == 5) ? 0.5f : 0.0f;  // a bump mid-window
    CHECK(!bias.Feed(g));
  }
  CHECK_EQ(bias.rejected_windows(), 1);
  CHECK(!bias.calibrated());
  g[2] = 0.004f;
  bool done = false;
  for (int i = 0; i < 10; ++i) done = bias.Feed(g);
  CHECK(done);
  CHECK(fabsf(bias.bias()[2] - 0.004f) < 1e-6f);
}

}  // namespace

int main() {
  TestEncodeMatchesGolden();
  TestEncodeRefusesSmallBuffer();
  TestDecodeGoldenAction();
  TestDecodeGoldenCommand();
  TestDecodeByteAtATime();
  TestDecodeCoalescedAndNoisy();
  TestDecodeResyncsAfterBadCrc();
  TestDecodeRejectsOutboundAndUnknownTypes();
  TestDecodeRejectsWrongVersion();

  TestBootsDisarmed();
  TestArmNeedsHealthySensors();
  TestArmRefusedOutsideLimit();
  TestActionRejectedWhenDisarmed();
  TestActionAcceptedAndSlewLimited();
  TestActionClampedToTravel();
  TestStaleActionRejected();
  TestUnknownReferenceRejected();
  TestOutOfOrderRejected();
  TestStaleActionsDoNotRefreshTheTimeout();
  TestFreshActionsKeepItArmed();
  TestSensorFailureFaultsOnlyWhenArmed();
  TestMagnetLossFaultsWhileArmed();
  TestThetaLimitFaults();
  TestClearFaultThenRearm();
  TestHelloResetsSessionWithoutRearming();
  TestHelloKeepsLatchedFault();
  TestDisarmStopsDriving();
  TestTimeWrap();

  TestBipedEncodeMatchesGolden();
  TestBipedDecodeGolden();
  TestBipedDecodeGoldenGains();
  TestBipedPolicyFramesMatchGolden();
  TestModeAndNetConfigFramesMatchGolden();
  TestBipedBootsDisarmed();
  TestBipedArmNeedsLimitsAndSensors();
  TestBipedArmRefusedOutsideLimits();
  TestBipedStartupRampLimits();
  TestBipedLimitsValidated();
  TestBipedHelloDropsLimits();
  TestBipedActionClampedAndSlewLimited();
  TestBipedActionRejections();
  TestBipedTimeout();
  TestBipedTimeoutCountsFromTheServosArmed();
  TestBipedSteadyStreamStaysArmed();
  TestBipedServoLossNamesTheJoint();
  TestBipedImuLoss();
  TestBipedJointPastMarginFaults();
  TestBipedTiltFaults();
  TestBipedRunLimits();
  TestBipedFaultsOnlyWhenArmedAndLatch();
  TestBipedStallFaults();
  TestBipedStallRuleOffByDefault();
  TestBipedNoStallWhileMovingOrClose();
  TestBipedLimitsRoles();
  TestBipedEm3Defaults();
  TestBipedHeldSlotsWalkToTheirCount();
  TestBipedOffSlotsAreLeftAlone();
  TestEm3PacketsMatchTheSetupTool();
  TestEm3Gains();
  TestEm3StatusParse();
  TestEm3PingReplyCarriesTheModel();
  TestEm3ReplyParser();
  TestEm3FormatIds();
  TestEm3FormatMisses();
  TestGyroBiasStillWindow();
  TestGyroBiasRejectsMotion();

  printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
