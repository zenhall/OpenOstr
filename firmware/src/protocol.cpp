#include "protocol.h"

#include <string.h>

namespace ostr {
namespace {

// Explicit little-endian writers: the layout must not depend on the compiler's
// struct packing, because the Mac side builds the same bytes with struct.pack.
inline void PutU8(uint8_t*& p, uint8_t v) { *p++ = v; }

inline void PutU16(uint8_t*& p, uint16_t v) {
  *p++ = static_cast<uint8_t>(v & 0xFF);
  *p++ = static_cast<uint8_t>((v >> 8) & 0xFF);
}

inline void PutI16(uint8_t*& p, int16_t v) { PutU16(p, static_cast<uint16_t>(v)); }

inline void PutU32(uint8_t*& p, uint32_t v) {
  *p++ = static_cast<uint8_t>(v & 0xFF);
  *p++ = static_cast<uint8_t>((v >> 8) & 0xFF);
  *p++ = static_cast<uint8_t>((v >> 16) & 0xFF);
  *p++ = static_cast<uint8_t>((v >> 24) & 0xFF);
}

inline void PutF32(uint8_t*& p, float v) {
  uint32_t bits;
  memcpy(&bits, &v, sizeof(bits));
  PutU32(p, bits);
}

inline uint16_t GetU16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

inline int16_t GetI16(const uint8_t* p) { return static_cast<int16_t>(GetU16(p)); }

inline uint32_t GetU32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline float GetF32(const uint8_t* p) {
  const uint32_t bits = GetU32(p);
  float v;
  memcpy(&v, &bits, sizeof(v));
  return v;
}

// Wraps payload bytes in magic/version/type/len + CRC. `payload` must already
// sit at out + kHeaderSize; this only fills the header and trailer.
size_t Finish(MsgType type, uint8_t* out, size_t payload_len) {
  out[0] = kMagic0;
  out[1] = kMagic1;
  out[2] = kProtocolVersion;
  out[3] = static_cast<uint8_t>(type);
  out[4] = static_cast<uint8_t>(payload_len);
  const uint16_t crc = Crc16Ccitt(out + 2, payload_len + 3);
  uint8_t* p = out + kHeaderSize + payload_len;
  PutU16(p, crc);
  return kHeaderSize + payload_len + kCrcSize;
}

}  // namespace

uint16_t Crc16Ccitt(const uint8_t* data, size_t len) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < len; ++i) {
    crc ^= static_cast<uint16_t>(data[i]) << 8;
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc & 0x8000) ? static_cast<uint16_t>((crc << 1) ^ 0x1021)
                           : static_cast<uint16_t>(crc << 1);
    }
  }
  return crc;
}

size_t EncodeState(const StateFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kStateFrameSize) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU32(p, frame.seq);
  PutU32(p, frame.t_us);
  PutU16(p, frame.session_id);
  PutI16(p, frame.theta_cdeg);
  PutU16(p, frame.theta_age_us);
  PutI16(p, frame.alpha_cdeg);
  PutU16(p, frame.alpha_age_us);
  PutI16(p, frame.target_cdeg);
  PutU32(p, frame.action_seq);
  PutU8(p, frame.flags);
  PutU8(p, frame.mode);
  PutU8(p, frame.fault);
  PutU8(p, frame.servo_temp_c);
  PutU8(p, frame.servo_volt_dv);
  return Finish(MsgType::kState, out, kStatePayloadSize);
}

size_t EncodeAck(const AckFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kAckFrameSize) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU32(p, frame.ack_seq);
  PutU8(p, frame.ref_type);
  PutU8(p, frame.code);
  PutU16(p, frame.detail);
  return Finish(MsgType::kAck, out, kAckPayloadSize);
}

size_t EncodeAction(const ActionFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kActionFrameSize) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU32(p, frame.seq);
  PutU32(p, frame.ref_state_seq);
  PutI16(p, frame.target_cdeg);
  PutU8(p, frame.flags);
  return Finish(MsgType::kAction, out, kActionPayloadSize);
}

size_t EncodeLog(LogLevel level, const char* text, uint8_t* out, size_t cap) {
  size_t text_len = 0;
  while (text != nullptr && text[text_len] != '\0' && text_len < kLogTextMax) {
    ++text_len;
  }
  const size_t payload_len = text_len + 1;
  if (cap < payload_len + kFrameOverhead) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU8(p, static_cast<uint8_t>(level));
  memcpy(p, text, text_len);
  return Finish(MsgType::kLog, out, payload_len);
}

size_t EncodeBipedState(const BipedStateFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kBipedStateFrameSize) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU32(p, frame.seq);
  PutU32(p, frame.t_us);
  PutU16(p, frame.session_id);
  for (size_t i = 0; i < kBipedSlots; ++i) PutU16(p, frame.pos[i]);
  PutU16(p, frame.pos_valid);
  PutU16(p, frame.pos_age_us);
  for (int i = 0; i < 3; ++i) PutI16(p, frame.gravity[i]);
  for (int i = 0; i < 3; ++i) PutI16(p, frame.gyro[i]);
  PutU16(p, frame.imu_age_us);
  for (size_t i = 0; i < kBipedSlots; ++i) PutU16(p, frame.target[i]);
  PutU32(p, frame.action_seq);
  PutU8(p, frame.flags);
  PutU8(p, frame.mode);
  PutU8(p, frame.fault);
  PutU8(p, frame.fault_joint);
  for (size_t i = 0; i < kBipedSlots; ++i) PutU8(p, frame.temp_c[i]);
  PutU8(p, frame.volt_dv);
  PutU32(p, frame.goal_t_us);
  PutU16(p, frame.goal_wait_us);
  for (size_t i = 0; i < kBipedSlots; ++i) PutU16(p, frame.read_us[i]);
  PutU16(p, frame.cycle_us);
  PutU16(p, frame.bus_us);
  PutU16(p, frame.imu_us);
  PutU16(p, frame.host_us);
  PutU16(p, frame.gain_us);
  PutU16(p, frame.tx_us);
  return Finish(MsgType::kBipedState, out, kBipedStatePayloadSize);
}

size_t EncodeBipedAction(const BipedActionFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kBipedActionFrameSize) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU32(p, frame.seq);
  PutU32(p, frame.ref_state_seq);
  for (size_t i = 0; i < kBipedSlots; ++i) PutU16(p, frame.target[i]);
  PutU8(p, frame.flags);
  return Finish(MsgType::kBipedAction, out, kBipedActionPayloadSize);
}

size_t EncodeBipedLimits(const BipedLimitsFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kBipedLimitsFrameSize) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU32(p, frame.seq);
  for (size_t i = 0; i < kBipedSlots; ++i) PutU16(p, frame.lo[i]);
  for (size_t i = 0; i < kBipedSlots; ++i) PutU16(p, frame.hi[i]);
  PutU16(p, frame.rate_counts_s);
  PutU16(p, frame.tilt_limit_cdeg);
  PutU16(p, frame.drive_mask);
  PutU16(p, frame.hold_mask);
  PutU16(p, frame.hold_rate_counts_s);
  return Finish(MsgType::kBipedLimits, out, kBipedLimitsPayloadSize);
}

size_t EncodeBipedGains(const BipedGainsFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kBipedGainsFrameSize) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU32(p, frame.seq);
  PutU16(p, frame.p);
  PutU16(p, frame.i);
  PutU16(p, frame.d);
  PutU8(p, frame.deadband);
  PutU8(p, frame.acc);
  PutU8(p, frame.dec);
  return Finish(MsgType::kBipedGains, out, kBipedGainsPayloadSize);
}

size_t EncodeBipedServoGains(const BipedServoGainsFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kBipedServoGainsFrameSize) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU8(p, frame.slot);
  PutU8(p, frame.servo_id);
  PutU8(p, frame.flags);
  PutU16(p, frame.p);
  PutU16(p, frame.i);
  PutU16(p, frame.d);
  PutU8(p, frame.deadband_cw);
  PutU8(p, frame.deadband_ccw);
  PutU8(p, frame.punch);
  PutU8(p, frame.acc);
  PutU8(p, frame.dec);
  PutU16(p, frame.base_p);
  PutU16(p, frame.base_i);
  PutU16(p, frame.base_d);
  PutU8(p, frame.base_deadband_cw);
  PutU8(p, frame.base_deadband_ccw);
  PutU8(p, frame.base_punch);
  PutU8(p, frame.base_acc);
  PutU8(p, frame.base_dec);
  return Finish(MsgType::kBipedServoGains, out, kBipedServoGainsPayloadSize);
}

size_t EncodeBipedServoVel(const BipedServoVelFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kBipedServoVelFrameSize) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU32(p, frame.seq);
  for (size_t j = 0; j < kBipedSlots; ++j) PutU16(p, frame.vel[j]);
  return Finish(MsgType::kBipedServoVel, out, kBipedServoVelPayloadSize);
}

size_t EncodeBipedPolicySetup(const BipedPolicySetupFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kBipedPolicySetupFrameSize) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU32(p, frame.seq);
  PutU32(p, frame.policy_id);
  for (size_t j = 0; j < kMdJoints; ++j) PutF32(p, frame.zero[j]);
  for (size_t j = 0; j < kMdJoints; ++j) PutU8(p, static_cast<uint8_t>(frame.sign[j]));
  for (size_t j = 0; j < kMdJoints; ++j) PutU8(p, frame.slot[j]);
  PutF32(p, frame.counts_per_rad);
  for (int k = 0; k < 9; ++k) PutF32(p, frame.mount[k]);
  return Finish(MsgType::kBipedPolicySetup, out, kBipedPolicySetupPayloadSize);
}

size_t EncodeBipedPolicyCmd(const BipedPolicyCmdFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kBipedPolicyCmdFrameSize) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU32(p, frame.seq);
  PutU8(p, frame.run);
  PutF32(p, frame.vx);
  PutF32(p, frame.vy);
  PutF32(p, frame.wz);
  return Finish(MsgType::kBipedPolicyCmd, out, kBipedPolicyCmdPayloadSize);
}

size_t EncodeBipedPolicy(const BipedPolicyFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kBipedPolicyFrameSize) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU32(p, frame.seq);
  PutU32(p, frame.policy_id);
  PutU8(p, frame.run);
  PutU8(p, frame.status);
  PutU16(p, frame.infer_us);
  PutU16(p, frame.dt_us);
  for (size_t k = 0; k < kMdObs; ++k) PutF32(p, frame.obs[k]);
  for (size_t j = 0; j < kMdJoints; ++j) PutF32(p, frame.action[j]);
  return Finish(MsgType::kBipedPolicy, out, kBipedPolicyPayloadSize);
}

size_t EncodeBipedMode(const BipedModeFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kBipedModeFrameSize) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU32(p, frame.seq);
  PutU32(p, frame.t_us);
  PutU8(p, frame.run);
  PutU8(p, frame.phase);
  PutU8(p, frame.role);
  PutU8(p, frame.reason);
  PutU32(p, frame.policy_id);
  PutF32(p, frame.vx);
  PutF32(p, frame.wz);
  PutU16(p, frame.duration_ms);
  PutU8(p, frame.source);
  return Finish(MsgType::kBipedMode, out, kBipedModePayloadSize);
}

size_t EncodeNetConfig(const NetConfigFrame& frame, uint8_t* out, size_t cap) {
  if (cap < kNetConfigFrameSize || frame.len > kNetConfigValueMax) return 0;
  uint8_t* p = out + kHeaderSize;
  PutU32(p, frame.seq);
  PutU8(p, frame.key);
  PutU8(p, frame.len);
  for (size_t i = 0; i < kNetConfigValueMax; ++i) PutU8(p, i < frame.len ? frame.value[i] : 0);
  return Finish(MsgType::kNetConfig, out, kNetConfigPayloadSize);
}

void FrameDecoder::Reset() { len_ = 0; }

void FrameDecoder::DropFront(size_t n) {
  if (n >= len_) {
    len_ = 0;
    return;
  }
  memmove(buf_, buf_ + n, len_ - n);
  len_ -= n;
}

void FrameDecoder::Feed(const uint8_t* data, size_t len) {
  for (size_t i = 0; i < len; ++i) {
    if (len_ == kBufSize) {
      // Nothing parseable filled the buffer: drop the oldest byte so a frame
      // starting later in the stream can still be found.
      stats_.bytes_discarded += 1;
      DropFront(1);
    }
    buf_[len_++] = data[i];
  }
}

bool FrameDecoder::Next(Incoming* out) {
  for (;;) {
    // Find the magic prefix.
    size_t start = 0;
    bool found = false;
    while (start + 1 < len_) {
      if (buf_[start] == kMagic0 && buf_[start + 1] == kMagic1) {
        found = true;
        break;
      }
      ++start;
    }
    if (!found) {
      // Keep at most one trailing byte, which may be the first magic byte.
      const size_t keep = (len_ > 0 && buf_[len_ - 1] == kMagic0) ? 1 : 0;
      if (len_ > keep) {
        stats_.bytes_discarded += len_ - keep;
        DropFront(len_ - keep);
      }
      return false;
    }
    if (start > 0) {
      stats_.bytes_discarded += start;
      DropFront(start);
    }
    if (len_ < kHeaderSize) return false;

    const uint8_t version = buf_[2];
    const uint8_t raw_type = buf_[3];
    const size_t payload_len = buf_[4];
    const size_t total = kHeaderSize + payload_len + kCrcSize;
    if (total > kBufSize) {
      // Can never be buffered whole; treat as noise and rescan.
      stats_.payload_errors += 1;
      stats_.bytes_discarded += 1;
      DropFront(1);
      continue;
    }
    if (len_ < total) return false;

    const uint16_t crc_rx = GetU16(buf_ + kHeaderSize + payload_len);
    if (crc_rx != Crc16Ccitt(buf_ + 2, payload_len + 3)) {
      stats_.crc_errors += 1;
      stats_.bytes_discarded += 1;
      DropFront(1);
      continue;
    }
    if (version != kProtocolVersion) {
      stats_.version_errors += 1;
      DropFront(total);
      continue;
    }

    const uint8_t* payload = buf_ + kHeaderSize;
    bool ok = true;
    switch (static_cast<MsgType>(raw_type)) {
      case MsgType::kAction:
        if (payload_len != kActionPayloadSize) {
          stats_.payload_errors += 1;
          ok = false;
          break;
        }
        out->type = MsgType::kAction;
        out->action.seq = GetU32(payload);
        out->action.ref_state_seq = GetU32(payload + 4);
        out->action.target_cdeg = GetI16(payload + 8);
        out->action.flags = payload[10];
        break;
      case MsgType::kCommand:
        if (payload_len != kCommandPayloadSize) {
          stats_.payload_errors += 1;
          ok = false;
          break;
        }
        out->type = MsgType::kCommand;
        out->command.seq = GetU32(payload);
        out->command.command = payload[4];
        out->command.arg = payload[5];
        break;
      case MsgType::kBipedAction:
        if (payload_len != kBipedActionPayloadSize) {
          stats_.payload_errors += 1;
          ok = false;
          break;
        }
        out->type = MsgType::kBipedAction;
        out->biped_action.seq = GetU32(payload);
        out->biped_action.ref_state_seq = GetU32(payload + 4);
        for (size_t i = 0; i < kBipedSlots; ++i) {
          out->biped_action.target[i] = GetU16(payload + 8 + 2 * i);
        }
        out->biped_action.flags = payload[8 + 2 * kBipedSlots];
        break;
      case MsgType::kBipedLimits:
        if (payload_len != kBipedLimitsPayloadSize) {
          stats_.payload_errors += 1;
          ok = false;
          break;
        }
        out->type = MsgType::kBipedLimits;
        out->limits.seq = GetU32(payload);
        for (size_t i = 0; i < kBipedSlots; ++i) {
          out->limits.lo[i] = GetU16(payload + 4 + 2 * i);
          out->limits.hi[i] = GetU16(payload + 4 + 2 * kBipedSlots + 2 * i);
        }
        out->limits.rate_counts_s = GetU16(payload + 4 + 4 * kBipedSlots);
        out->limits.tilt_limit_cdeg = GetU16(payload + 6 + 4 * kBipedSlots);
        out->limits.drive_mask = GetU16(payload + 8 + 4 * kBipedSlots);
        out->limits.hold_mask = GetU16(payload + 10 + 4 * kBipedSlots);
        out->limits.hold_rate_counts_s = GetU16(payload + 12 + 4 * kBipedSlots);
        break;
      case MsgType::kBipedGains:
        if (payload_len != kBipedGainsPayloadSize) {
          stats_.payload_errors += 1;
          ok = false;
          break;
        }
        out->type = MsgType::kBipedGains;
        out->gains.seq = GetU32(payload);
        out->gains.p = GetU16(payload + 4);
        out->gains.i = GetU16(payload + 6);
        out->gains.d = GetU16(payload + 8);
        out->gains.deadband = payload[10];
        out->gains.acc = payload[11];
        out->gains.dec = payload[12];
        break;
      case MsgType::kBipedPolicySetup: {
        if (payload_len != kBipedPolicySetupPayloadSize) {
          stats_.payload_errors += 1;
          ok = false;
          break;
        }
        out->type = MsgType::kBipedPolicySetup;
        BipedPolicySetupFrame& f = out->policy_setup;
        f.seq = GetU32(payload);
        f.policy_id = GetU32(payload + 4);
        const uint8_t* q = payload + 8;
        for (size_t j = 0; j < kMdJoints; ++j, q += 4) f.zero[j] = GetF32(q);
        for (size_t j = 0; j < kMdJoints; ++j) f.sign[j] = static_cast<int8_t>(*q++);
        for (size_t j = 0; j < kMdJoints; ++j) f.slot[j] = *q++;
        f.counts_per_rad = GetF32(q);
        q += 4;
        for (int k = 0; k < 9; ++k, q += 4) f.mount[k] = GetF32(q);
        break;
      }
      case MsgType::kBipedPolicyCmd:
        if (payload_len != kBipedPolicyCmdPayloadSize) {
          stats_.payload_errors += 1;
          ok = false;
          break;
        }
        out->type = MsgType::kBipedPolicyCmd;
        out->policy_cmd.seq = GetU32(payload);
        out->policy_cmd.run = payload[4];
        out->policy_cmd.vx = GetF32(payload + 5);
        out->policy_cmd.vy = GetF32(payload + 9);
        out->policy_cmd.wz = GetF32(payload + 13);
        break;
      case MsgType::kNetConfig: {
        if (payload_len != kNetConfigPayloadSize || payload[5] > kNetConfigValueMax) {
          stats_.payload_errors += 1;
          ok = false;
          break;
        }
        out->type = MsgType::kNetConfig;
        NetConfigFrame& f = out->net_config;
        f.seq = GetU32(payload);
        f.key = payload[4];
        f.len = payload[5];
        memcpy(f.value, payload + 6, kNetConfigValueMax);
        break;
      }
      default:
        // State/ack/log (and the biped state and servo gains) are ESP32 -> Mac; anything
        // else is unknown. Both are dropped whole, exactly like the Python decoder's
        // type_errors path.
        stats_.type_errors += 1;
        ok = false;
        break;
    }

    DropFront(total);
    if (!ok) continue;
    stats_.frames += 1;
    return true;
  }
}

}  // namespace ostr
