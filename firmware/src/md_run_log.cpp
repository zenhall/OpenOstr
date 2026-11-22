#include "md_run_log.h"

#include <algorithm>
#include <cstring>
#include <esp_heap_caps.h>
#include <esp_rom_crc.h>

namespace ostr {

constexpr size_t MdRunLog::kPage;

bool MdRunLog::Begin() {
  partition_ = esp_partition_find_first(ESP_PARTITION_TYPE_DATA,
                                        static_cast<esp_partition_subtype_t>(0x40), "mdlog");
  if (!partition_ || partition_->size < 2 * kSlotSize) return false;
  for (uint8_t slot = 0; slot < 2; ++slot) {
    Header h;
    if (esp_partition_read(partition_, slot * kSlotSize, &h, sizeof(h)) == ESP_OK &&
        h.magic == kMagic && h.length > 0 && h.length <= kCapacity &&
        (latest_.length == 0 || static_cast<int32_t>(h.generation - latest_.generation) > 0)) {
      latest_ = h;
      latest_slot_ = slot;
    }
  }
  export_offset_ = latest_.length;
  capture_ = static_cast<uint8_t*>(heap_caps_malloc(kCapacity, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  return capture_ != nullptr;
}

bool MdRunLog::Start() {
  if (!capture_ || erased_ != kSlotSize || recording_ || busy()) return false;
  size_ = 0;
  truncated_ = false;
  recording_ = true;
  return true;
}

void MdRunLog::PrepareStep() {
  if (!preparing()) return;
  const size_t offset = (1 - latest_slot_) * kSlotSize + erased_;
  if (esp_partition_erase_range(partition_, offset, kSector) != ESP_OK) {
    prepare_failed_ = true;
    return;
  }
  erased_ += kSector;
}

void MdRunLog::Append(const uint8_t* frame, size_t size) {
  if (!recording_ || truncated_) return;
  if (size > kCapacity - size_) {
    truncated_ = true;
    return;
  }
  memcpy(capture_ + size_, frame, size);
  size_ += size;
}

void MdRunLog::Finish() {
  if (!recording_) return;
  recording_ = false;
  saving_ = size_ != 0;
  written_ = 0;
  crc_ = 0;
}

MdRunLog::Save MdRunLog::SaveStep() {
  const uint8_t slot = 1 - latest_slot_;
  const size_t base = slot * kSlotSize;
  if (written_ < size_) {
    const size_t offset = base + kSector + written_;
    const size_t count = std::min(kPage, size_ - written_);
    memcpy(page_, capture_ + written_, count);
    if (esp_partition_write(partition_, offset, page_, count) == ESP_OK) {
      crc_ = esp_rom_crc32_le(crc_, page_, count);
      written_ += count;
      return Save::kPending;
    }
  } else {
    Header h{kMagic, latest_.generation + 1, static_cast<uint32_t>(size_), crc_, truncated_ ? 1u : 0u};
    if (esp_partition_write(partition_, base + sizeof(h.magic), &h.generation,
                            sizeof(h) - sizeof(h.magic)) == ESP_OK &&
        esp_partition_write(partition_, base, &h.magic, sizeof(h.magic)) == ESP_OK) {
      latest_ = h;
      latest_slot_ = slot;
      export_offset_ = size_;
      erased_ = 0;
      saving_ = false;
      return Save::kSaved;
    }
  }
  erased_ = 0;
  saving_ = false;
  return Save::kFailed;
}

bool MdRunLog::StartExport() {
  if (recording_ || busy() || latest_.length == 0) return false;
  export_offset_ = 0;
  return true;
}

size_t MdRunLog::ReadExport(uint8_t* data, size_t capacity) {
  const size_t count = std::min(capacity, latest_.length - export_offset_);
  if (esp_partition_read(partition_, latest_slot_ * kSlotSize + kSector + export_offset_, data, count) != ESP_OK) {
    export_offset_ = latest_.length;
    return 0;
  }
  export_offset_ += count;
  return count;
}

}  // namespace ostr
