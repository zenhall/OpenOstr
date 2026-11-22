#include "em3.h"

#include <stdio.h>
#include <string.h>

namespace ostr {
namespace em3 {

void PutU16(uint16_t value, uint8_t* out) {
  out[0] = static_cast<uint8_t>(value & 0xFF);
  out[1] = static_cast<uint8_t>(value >> 8);
}

uint16_t GetU16(const uint8_t* bytes) {
  return static_cast<uint16_t>((static_cast<uint16_t>(bytes[1]) << 8) | bytes[0]);
}

size_t BuildPacket(uint8_t id, uint8_t instruction, const uint8_t* params, uint8_t param_count,
                   uint8_t* out, size_t cap) {
  const size_t total = static_cast<size_t>(param_count) + 6;
  if (total > cap || param_count > 253) return 0;
  const uint8_t len = static_cast<uint8_t>(param_count + 2);
  out[0] = 0xFF;
  out[1] = 0xFF;
  out[2] = id;
  out[3] = len;
  out[4] = instruction;
  uint8_t sum = static_cast<uint8_t>(id + len + instruction);
  for (uint8_t i = 0; i < param_count; ++i) {
    out[5 + i] = params[i];
    sum = static_cast<uint8_t>(sum + params[i]);
  }
  out[5 + param_count] = static_cast<uint8_t>(~sum);
  return total;
}

bool operator==(const Gains& a, const Gains& b) {
  return a.p == b.p && a.i == b.i && a.d == b.d && a.deadband_cw == b.deadband_cw &&
         a.deadband_ccw == b.deadband_ccw && a.punch == b.punch && a.acc == b.acc &&
         a.dec == b.dec;
}

void ParseGainBlock(const uint8_t* block, Gains* gains) {
  gains->deadband_cw = block[0];
  gains->deadband_ccw = block[1];
  gains->punch = block[2];
  gains->p = GetU16(block + 3);
  gains->i = GetU16(block + 5);
  gains->d = GetU16(block + 7);
}

void EncodeGainBlock(const Gains& gains, uint8_t* out) {
  out[0] = gains.deadband_cw;
  out[1] = gains.deadband_ccw;
  out[2] = gains.punch;
  PutU16(gains.p, out + 3);
  PutU16(gains.i, out + 5);
  PutU16(gains.d, out + 7);
}

void PackGains(const Gains& gains, uint8_t* out) {
  EncodeGainBlock(gains, out);
  out[kGainBlockLen] = gains.acc;
  out[kGainBlockLen + 1] = gains.dec;
}

void UnpackGains(const uint8_t* bytes, Gains* gains) {
  ParseGainBlock(bytes, gains);
  gains->acc = bytes[kGainBlockLen];
  gains->dec = bytes[kGainBlockLen + 1];
}

Gains Resolve(const GainRequest& want, const Gains& baseline) {
  Gains g = baseline;
  if (want.p != kKeep16) g.p = want.p;
  if (want.i != kKeep16) g.i = want.i;
  if (want.d != kKeep16) g.d = want.d;
  if (want.deadband != kKeep8) g.deadband_cw = g.deadband_ccw = want.deadband;
  if (want.acc != kKeep8) g.acc = want.acc;
  if (want.dec != kKeep8) g.dec = want.dec;
  return g;
}

size_t EncodeArmGoal(uint16_t counts, uint8_t acc, uint8_t dec, uint8_t* out) {
  PutU16(counts, out);
  PutU16(kFullSpeed, out + 2);
  out[4] = acc;
  out[5] = dec;
  return 6;
}

void ParseStatus(const uint8_t* reply, uint16_t* counts, uint8_t* voltage_dv,
                 uint8_t* temperature_c) {
  *counts = GetU16(reply + kStatusPos);
  *voltage_dv = reply[kStatusVolt];
  *temperature_c = reply[kStatusTemp];
}

size_t BuildSyncWriteGoals(const uint8_t* ids, const uint16_t* counts, uint8_t n, uint8_t* out,
                           size_t cap) {
  constexpr uint8_t kMaxServos = 16;
  if (n == 0 || n > kMaxServos) return 0;
  uint8_t params[2 + 3 * kMaxServos];
  params[0] = kRegTargetPosition;
  params[1] = 2;
  for (uint8_t i = 0; i < n; ++i) {
    params[2 + 3 * i] = ids[i];
    PutU16(counts[i], params + 3 + 3 * i);
  }
  return BuildPacket(kBroadcastId, kInstSyncWrite, params, static_cast<uint8_t>(2 + 3 * n), out,
                     cap);
}

ReplyParser::ReplyParser(uint8_t id, uint8_t want, uint8_t* out)
    : id_(id), want_(want), out_(want == kAnyLength ? nullptr : out) {}

Reply ReplyParser::Feed(uint8_t byte) {
  switch (state_) {
    case kHeader1:
      if (byte == 0xFF) state_ = kHeader2;
      return Reply::kMore;
    case kHeader2:
      state_ = byte == 0xFF ? kId : kHeader1;
      return Reply::kMore;
    case kId:
      if (byte != id_) break;
      sum_ = byte;
      state_ = kLen;
      return Reply::kMore;
    case kLen:
      if (byte < 2) break;
      if (want_ == kAnyLength || byte == want_ + 2) {
        data_len_ = static_cast<uint8_t>(byte - 2);
      } else if (byte == 2 && want_ > 0) {
        data_len_ = 0;
        result_ = Reply::kNoData;
      } else {
        break;
      }
      sum_ = static_cast<uint8_t>(sum_ + byte);
      state_ = kError;
      return Reply::kMore;
    case kError:
      error_ = byte;
      sum_ = static_cast<uint8_t>(sum_ + byte);
      state_ = data_len_ > 0 ? kPayload : kChecksum;
      return Reply::kMore;
    case kPayload:
      if (out_ != nullptr) out_[got_] = byte;
      sum_ = static_cast<uint8_t>(sum_ + byte);
      if (++got_ == data_len_) state_ = kChecksum;
      return Reply::kMore;
    case kChecksum:
      if (byte != static_cast<uint8_t>(~sum_)) break;
      state_ = kDone;
      if (result_ == Reply::kMore) result_ = Reply::kData;
      return result_;
    case kDone:
      return result_;
  }
  state_ = kDone;
  result_ = Reply::kBad;
  return result_;
}

size_t FormatIds(const uint8_t* ids, size_t n, uint16_t mask, char* out, size_t cap) {
  if (cap == 0) return 0;
  out[0] = '\0';
  size_t len = 0;
  const auto has = [&](size_t i) { return i < n && i < 16 && ((mask >> i) & 1u) != 0; };
  for (size_t i = 0; i < n; ++i) {
    if (!has(i)) continue;
    size_t last = i;
    while (has(last + 1) && ids[last + 1] == ids[last] + 1) ++last;
    char part[12];
    const int k = last == i ? snprintf(part, sizeof(part), "%s%u", len > 0 ? " " : "", ids[i])
                            : snprintf(part, sizeof(part), "%s%u-%u", len > 0 ? " " : "",
                                       ids[i], ids[last]);
    for (int c = 0; c < k && len + 1 < cap; ++c) out[len++] = part[c];
    out[len] = '\0';
    i = last;
  }
  return len;
}

size_t FormatMisses(const uint8_t* ids, const uint32_t* missed, const uint32_t* lost, size_t n,
                    size_t* from, char* out, size_t cap) {
  if (cap == 0) return 0;
  out[0] = '\0';
  size_t len = 0;
  for (; *from < n; ++*from) {
    const size_t k = *from;
    if (missed[k] == 0) continue;
    char item[32];
    const int m = lost[k] != 0
                      ? snprintf(item, sizeof(item), " %u:%lu/%lu", ids[k],
                                 static_cast<unsigned long>(missed[k]),
                                 static_cast<unsigned long>(lost[k]))
                      : snprintf(item, sizeof(item), " %u:%lu", ids[k],
                                 static_cast<unsigned long>(missed[k]));
    if (m <= 0 || len + static_cast<size_t>(m) >= cap) break;
    memcpy(out + len, item, static_cast<size_t>(m) + 1);
    len += static_cast<size_t>(m);
  }
  return len;
}

}  // namespace em3
}  // namespace ostr
