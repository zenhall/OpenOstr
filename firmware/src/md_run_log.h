#pragma once

#include <esp_partition.h>
#include <stdint.h>

namespace ostr {

// Capture complete wire frames in PSRAM. Erase the next slot while disarmed.
// Once a run ends, program the pre-erased slot one page at a time in loop slack.
// The two slots alternate, and the header is written last.
class MdRunLog {
 public:
  bool Begin();
  void PrepareStep();
  bool preparing() const { return capture_ && !prepare_failed_ && erased_ < kSlotSize; }
  bool Start();
  void Append(const uint8_t* frame, size_t size);
  void Finish();
  bool busy() const { return saving_ || exporting(); }
  bool saving() const { return saving_; }
  bool recording() const { return recording_; }
  enum class Save { kPending, kSaved, kFailed };
  Save SaveStep();

  bool StartExport();
  bool exporting() const { return export_offset_ < latest_.length; }
  uint32_t length() const { return latest_.length; }
  uint32_t crc() const { return latest_.crc; }
  bool truncated() const { return latest_.flags != 0; }
  size_t ReadExport(uint8_t* data, size_t capacity);

 private:
  struct Header {
    uint32_t magic;
    uint32_t generation;
    uint32_t length;
    uint32_t crc;
    uint32_t flags;
  };
  static constexpr uint32_t kMagic = 0x314C444D;  // MDL1
  static constexpr size_t kSector = 4096;
  static constexpr size_t kPage = 256;
  static constexpr size_t kSlotSize = 512 * 1024;
  static constexpr size_t kCapacity = kSlotSize - kSector;

  const esp_partition_t* partition_ = nullptr;
  uint8_t* capture_ = nullptr;
  alignas(4) uint8_t page_[kPage];  // internal RAM while the flash cache is off
  Header latest_{};
  uint8_t latest_slot_ = 1;
  size_t size_ = 0;
  size_t written_ = 0;
  size_t erased_ = 0;
  size_t export_offset_ = 0;
  uint32_t crc_ = 0;
  bool recording_ = false;
  bool truncated_ = false;
  bool saving_ = false;
  bool prepare_failed_ = false;
};

}  // namespace ostr
