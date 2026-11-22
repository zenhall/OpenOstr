#include "em3_bus.h"

#include <Arduino.h>

namespace ostr {

void Em3Bus::Begin(HardwareSerial* port, uint32_t reply_timeout_us) {
  port_ = port;
  reply_timeout_us_ = reply_timeout_us;
}

size_t Em3Bus::ReadAvailable(uint8_t* out, size_t cap) {
  const uint32_t start = micros();
  int available = 0;
  while ((available = port_->available()) <= 0) {
    if (micros() - start > reply_timeout_us_) return 0;
  }
  const size_t take = static_cast<size_t>(available) < cap ? static_cast<size_t>(available) : cap;
  return port_->read(out, take);
}

void Em3Bus::SendPacket(const uint8_t* packet, size_t len) {
  if (len == 0) return;
  // Drop anything left over (including the URT2's echo of a previous packet)
  // so the reply parser cannot latch onto stale bytes.
  while (port_->available() > 0) port_->read();
  port_->write(packet, len);
  port_->flush();
}

void Em3Bus::Send(uint8_t id, uint8_t instruction, const uint8_t* params, uint8_t param_count) {
  uint8_t packet[64];
  SendPacket(packet, em3::BuildPacket(id, instruction, params, param_count, packet, sizeof(packet)));
}

// Sends one instruction packet and reads the status packet that answers it
// (em3::ReplyParser, host-tested), `reply_params` data bytes into `reply`.
bool Em3Bus::Transact(uint8_t id, uint8_t instruction, const uint8_t* params,
                      uint8_t param_count, uint8_t* reply, uint8_t reply_params) {
  if (port_ == nullptr) return false;
  WaitQuiet();
  Send(id, instruction, params, param_count);

  em3::ReplyParser parser(id, reply_params, reply);
  const uint32_t start = micros();
  for (;;) {
    // Whatever has arrived, in one call: a byte at a time, each byte of an 18-byte
    // status packet would take the UART driver's lock and ring buffer twice.
    uint8_t chunk[32];
    const size_t got = ReadAvailable(chunk, sizeof(chunk));
    // The hunt for the header has a deadline of its own: on a half-duplex bus the
    // first bytes back may be an echo of what we just sent.
    if (got == 0 || (parser.hunting() && micros() - start > reply_timeout_us_ * 2)) {
      ++error_count_;
      return false;
    }
    for (size_t i = 0; i < got; ++i) {
      switch (parser.Feed(chunk[i])) {
        case em3::Reply::kMore:
          continue;
        case em3::Reply::kData:
          last_error_byte_ = parser.error_byte();
          return true;
        case em3::Reply::kNoData:
          // A servo in alarm: keep the alarm for the log, fail the read.
          last_error_byte_ = parser.error_byte();
          ++alarm_count_;
          last_alarm_ = parser.error_byte();
          return false;
        case em3::Reply::kBad:
          ++error_count_;
          return false;
      }
    }
  }
}

// Any answer counts, a servo in alarm included; the model number is not looked at.
bool Em3Bus::Ping(uint8_t id) {
  return Transact(id, em3::kInstPing, nullptr, 0, nullptr, em3::kAnyLength);
}

bool Em3Bus::ReadStatus(uint8_t id, uint16_t* counts, uint8_t* voltage_dv,
                        uint8_t* temperature_c, uint16_t* velocity_raw) {
  uint8_t reply[em3::kStatusLen] = {};
  if (!Read(id, em3::kRegPresentVoltage, reply, em3::kStatusLen)) return false;
  em3::ParseStatus(reply, counts, voltage_dv, temperature_c);
  if (velocity_raw != nullptr) *velocity_raw = em3::GetU16(reply + em3::kStatusVel);
  return true;
}

bool Em3Bus::Read(uint8_t id, uint8_t reg, uint8_t* out, uint8_t n) {
  const uint8_t params[2] = {reg, n};
  return Transact(id, em3::kInstRead, params, 2, out, n);
}

bool Em3Bus::ReadU8(uint8_t id, uint8_t reg, uint8_t* value) { return Read(id, reg, value, 1); }

bool Em3Bus::ReadWord(uint8_t id, uint8_t reg, uint16_t* value) {
  uint8_t reply[2] = {0, 0};
  if (!Read(id, reg, reply, 2)) return false;
  *value = em3::GetU16(reply);
  return true;
}

bool Em3Bus::Write(uint8_t id, uint8_t reg, const uint8_t* data, uint8_t n) {
  uint8_t params[16];
  if (n + 1u > sizeof(params)) return false;
  params[0] = reg;
  for (uint8_t i = 0; i < n; ++i) params[1 + i] = data[i];
  return Transact(id, em3::kInstWrite, params, static_cast<uint8_t>(n + 1), nullptr, 0);
}

bool Em3Bus::WriteU8(uint8_t id, uint8_t reg, uint8_t value) { return Write(id, reg, &value, 1); }

bool Em3Bus::WriteWord(uint8_t id, uint8_t reg, uint16_t value) {
  uint8_t data[2];
  em3::PutU16(value, data);
  return Write(id, reg, data, 2);
}

bool Em3Bus::WriteArmGoal(uint8_t id, uint16_t counts, uint8_t acc, uint8_t dec) {
  uint8_t data[6];
  const size_t n = em3::EncodeArmGoal(counts, acc, dec, data);
  return Write(id, em3::kRegTargetPosition, data, static_cast<uint8_t>(n));
}

bool Em3Bus::ReadGains(uint8_t id, em3::Gains* gains) {
  uint8_t block[em3::kGainBlockLen];
  uint8_t acc_dec[2];
  if (!Read(id, em3::kRegCwDeadband, block, sizeof(block)) ||
      !Read(id, em3::kRegTargetAcc, acc_dec, sizeof(acc_dec))) {
    return false;
  }
  em3::ParseGainBlock(block, gains);
  gains->acc = acc_dec[0];
  gains->dec = acc_dec[1];
  return true;
}

bool Em3Bus::SetTorque(uint8_t id, bool enable) {
  return WriteU8(id, em3::kRegTorqueSwitch, enable ? 1 : 0);
}

void Em3Bus::SyncWriteGoalPositions(const uint8_t* ids, const uint16_t* counts, uint8_t n) {
  if (port_ == nullptr) return;
  uint8_t packet[64];
  SendPacket(packet, em3::BuildSyncWriteGoals(ids, counts, n, packet, sizeof(packet)));
  MarkUnanswered();
}

void Em3Bus::BroadcastTorque(bool enable) {
  if (port_ == nullptr) return;
  const uint8_t params[2] = {em3::kRegTorqueSwitch, static_cast<uint8_t>(enable ? 1 : 0)};
  WaitQuiet();
  Send(em3::kBroadcastId, em3::kInstWrite, params, 2);
  MarkUnanswered();
}

// SendPacket returns once the packet has left the UART (flush), so this is its end.
void Em3Bus::MarkUnanswered() {
  quiet_from_us_ = micros();
  quiet_pending_ = true;
}

void Em3Bus::WaitQuiet() {
  if (!quiet_pending_) return;
  while (micros() - quiet_from_us_ < em3::kQuietAfterUnansweredUs) {
  }
  quiet_pending_ = false;
}

}  // namespace ostr
