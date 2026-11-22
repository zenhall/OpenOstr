// Bus driver for robot v13's EM-2030s ("EM3"), via URT2 on UART2 at 1 Mbps.
//
// The packets, the memory table and the reply parser are em3.h (host-tested); this
// file is only the UART: send, feed the answer to em3::ReplyParser as it arrives.
//
// The table and byte order were read back from one bare servo through the URT-2's
// USB port at 1 Mbps (2026-10-30, ostrbot/em3.py). On the robot (2026-11-02/03): the
// 12-byte status read, the ping (an EM3's answer carries its model number), SYNC WRITE
// and the P-gain write work; a request sent right after a SYNC WRITE goes unanswered
// (WaitQuiet). The broadcast torque-off has not been checked on its own; see
// docs/09-biped-firmware.md §7.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "em3.h"

class HardwareSerial;

namespace ostr {

class Em3Bus {
 public:
  void Begin(HardwareSerial* port, uint32_t reply_timeout_us);

  bool Ping(uint8_t id);
  // Position, voltage and temperature in one read (em3::kRegPresentVoltage).
  bool ReadStatus(uint8_t id, uint16_t* counts, uint8_t* voltage_dv, uint8_t* temperature_c,
                  uint16_t* velocity_raw = nullptr);
  bool Read(uint8_t id, uint8_t reg, uint8_t* out, uint8_t n);
  bool ReadU8(uint8_t id, uint8_t reg, uint8_t* value);
  bool ReadWord(uint8_t id, uint8_t reg, uint16_t* value);
  bool Write(uint8_t id, uint8_t reg, const uint8_t* data, uint8_t n);
  bool WriteU8(uint8_t id, uint8_t reg, uint8_t value);
  bool WriteWord(uint8_t id, uint8_t reg, uint16_t value);
  // Goal position, the full-speed velocity, acceleration and deceleration
  // (em3::EncodeArmGoal). Writing a goal switches that servo's torque on (ostrbot/em3.py).
  bool WriteArmGoal(uint8_t id, uint16_t counts, uint8_t acc, uint8_t dec);
  // The gain block and the acceleration profile: two reads.
  bool ReadGains(uint8_t id, em3::Gains* gains);
  bool SetTorque(uint8_t id, bool enable);
  // Goal positions of several servos in one packet. No servo answers a sync write,
  // so there is nothing to check here: the next position read is.
  void SyncWriteGoalPositions(const uint8_t* ids, const uint16_t* counts, uint8_t n);
  // TORQUE_SWITCH of every servo at once, unanswered.
  void BroadcastTorque(bool enable);
  // Until em3::kQuietAfterUnansweredUs after the last unanswered packet (SYNC WRITE,
  // broadcast) has passed; at once if there was none since. Every request waits for
  // it; the sweep waits first itself, so that it knows when its read really goes out.
  void WaitQuiet();

  uint32_t error_count() const { return error_count_; }
  uint8_t last_error_byte() const { return last_error_byte_; }
  // While an alarm bit is set an EM3 answers with the error byte only, no data
  // (em3.py): such a reply fails the read and lands here, for the log.
  uint32_t alarm_count() const { return alarm_count_; }
  uint8_t last_alarm() const { return last_alarm_; }

 private:
  bool Transact(uint8_t id, uint8_t instruction, const uint8_t* params, uint8_t param_count,
                uint8_t* reply, uint8_t reply_params);
  void Send(uint8_t id, uint8_t instruction, const uint8_t* params, uint8_t param_count);
  void SendPacket(const uint8_t* packet, size_t len);
  // The bytes that have arrived, up to `cap`, waiting up to the reply timeout for
  // the first. 0: none came.
  size_t ReadAvailable(uint8_t* out, size_t cap);

  void MarkUnanswered();

  HardwareSerial* port_ = nullptr;
  uint32_t reply_timeout_us_ = 1500;
  bool quiet_pending_ = false;   // an unanswered packet went out at quiet_from_us_
  uint32_t quiet_from_us_ = 0;
  uint32_t error_count_ = 0;
  uint8_t last_error_byte_ = 0;
  uint32_t alarm_count_ = 0;
  uint8_t last_alarm_ = 0;
};

}  // namespace ostr
