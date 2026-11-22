#include "scs_servo.h"

#include <Arduino.h>

namespace ostr {
namespace {

inline void Split16(uint16_t value, uint8_t* out) {
  if (scs::kBigEndian16) {
    out[0] = static_cast<uint8_t>(value >> 8);
    out[1] = static_cast<uint8_t>(value & 0xFF);
  } else {
    out[0] = static_cast<uint8_t>(value & 0xFF);
    out[1] = static_cast<uint8_t>(value >> 8);
  }
}

inline uint16_t Join16(const uint8_t* bytes) {
  return scs::kBigEndian16
             ? static_cast<uint16_t>((static_cast<uint16_t>(bytes[0]) << 8) | bytes[1])
             : static_cast<uint16_t>((static_cast<uint16_t>(bytes[1]) << 8) | bytes[0]);
}

}  // namespace

void ScsServo::Begin(HardwareSerial* port, uint8_t id, uint32_t reply_timeout_us) {
  port_ = port;
  id_ = id;
  reply_timeout_us_ = reply_timeout_us;
}

bool ScsServo::ReadByteWithTimeout(uint8_t* out) {
  const uint32_t start = micros();
  while (port_->available() == 0) {
    if (micros() - start > reply_timeout_us_) return false;
  }
  *out = static_cast<uint8_t>(port_->read());
  return true;
}

// Writes one instruction packet: FF FF ID LEN INST PARAMS CHK,
// LEN = params + 2, CHK = ~sum(ID..last).
void ScsServo::Send(uint8_t id, uint8_t instruction, const uint8_t* params,
                    uint8_t param_count) {
  uint8_t packet[64];
  if (param_count > sizeof(packet) - 6) return;
  const uint8_t len = static_cast<uint8_t>(param_count + 2);
  packet[0] = 0xFF;
  packet[1] = 0xFF;
  packet[2] = id;
  packet[3] = len;
  packet[4] = instruction;
  for (uint8_t i = 0; i < param_count; ++i) packet[5 + i] = params[i];
  uint8_t sum = static_cast<uint8_t>(id + len + instruction);
  for (uint8_t i = 0; i < param_count; ++i) sum = static_cast<uint8_t>(sum + params[i]);
  packet[5 + param_count] = static_cast<uint8_t>(~sum);

  // Drop anything left over (including the URT2's echo of a previous packet)
  // so the reply parser cannot latch onto stale bytes.
  while (port_->available() > 0) port_->read();
  port_->write(packet, 6 + param_count);
  port_->flush();
}

// Sends one instruction packet and reads the status packet that answers it.
bool ScsServo::Transact(uint8_t id, uint8_t instruction, const uint8_t* params,
                        uint8_t param_count, uint8_t* reply, uint8_t reply_params) {
  if (port_ == nullptr) return false;
  Send(id, instruction, params, param_count);

  // Hunt for the FF FF header: on a half-duplex bus the first bytes back may
  // be an echo of what we just sent.
  uint8_t byte = 0;
  uint8_t header = 0;
  const uint32_t start = micros();
  while (header < 2) {
    if (!ReadByteWithTimeout(&byte)) {
      ++error_count_;
      return false;
    }
    header = (byte == 0xFF) ? static_cast<uint8_t>(header + 1) : 0;
    if (micros() - start > reply_timeout_us_ * 2) {
      ++error_count_;
      return false;
    }
  }

  uint8_t reply_id = 0;
  uint8_t reply_len = 0;
  uint8_t error_byte = 0;
  if (!ReadByteWithTimeout(&reply_id) || !ReadByteWithTimeout(&reply_len) ||
      !ReadByteWithTimeout(&error_byte)) {
    ++error_count_;
    return false;
  }
  if (reply_id != id || reply_len != reply_params + 2) {
    ++error_count_;
    return false;
  }

  uint8_t sum_rx = static_cast<uint8_t>(reply_id + reply_len + error_byte);
  for (uint8_t i = 0; i < reply_params; ++i) {
    uint8_t value = 0;
    if (!ReadByteWithTimeout(&value)) {
      ++error_count_;
      return false;
    }
    if (reply != nullptr) reply[i] = value;
    sum_rx = static_cast<uint8_t>(sum_rx + value);
  }
  uint8_t checksum = 0;
  if (!ReadByteWithTimeout(&checksum)) {
    ++error_count_;
    return false;
  }
  if (checksum != static_cast<uint8_t>(~sum_rx)) {
    ++error_count_;
    return false;
  }

  last_error_byte_ = error_byte;
  return true;
}

bool ScsServo::Ping() { return Transact(id_, scs::kInstPing, nullptr, 0, nullptr, 0); }

bool ScsServo::ReadPosition(uint16_t* counts) {
  const uint8_t params[2] = {scs::kRegPresentPosition, 2};
  uint8_t reply[2] = {0, 0};
  if (!Transact(id_, scs::kInstRead, params, 2, reply, 2)) return false;
  *counts = Join16(reply);
  return true;
}

bool ScsServo::ReadHealth(uint8_t* voltage_dv, uint8_t* temperature_c) {
  const uint8_t params[2] = {scs::kRegPresentLoad, 4};
  uint8_t reply[4] = {0, 0, 0, 0};
  if (!Transact(id_, scs::kInstRead, params, 2, reply, 4)) return false;
  *voltage_dv = reply[2];
  *temperature_c = reply[3];
  return true;
}

bool ScsServo::WriteGoalPosition(uint16_t counts, uint16_t goal_time, uint16_t goal_speed) {
  uint8_t params[7];
  params[0] = scs::kRegGoalPosition;
  Split16(counts, params + 1);
  Split16(goal_time, params + 3);
  Split16(goal_speed, params + 5);
  return Transact(id_, scs::kInstWrite, params, 7, nullptr, 0);
}

bool ScsServo::SetTorqueEnable(bool enable) {
  const uint8_t params[2] = {scs::kRegTorqueEnable, static_cast<uint8_t>(enable ? 1 : 0)};
  return Transact(id_, scs::kInstWrite, params, 2, nullptr, 0);
}

}  // namespace ostr
