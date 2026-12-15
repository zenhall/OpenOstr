// MdFlash on the ESP32's `mdlog` partition (firmware/partitions_onboard.csv). Board only.
#pragma once

#include <esp_partition.h>
#include <esp_spi_flash.h>

#include "md_run_log.h"

namespace ostr {

class EspMdFlash : public MdFlash {
 public:
  bool Begin() {
    part_ = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, static_cast<esp_partition_subtype_t>(0x40), "mdlog");
    return part_ != nullptr;
  }
  const esp_partition_t* partition() const { return part_; }
  size_t size() const override { return part_ ? part_->size : 0; }
  bool Read(size_t off, void* data, size_t n) override {
    return part_ && esp_partition_read(part_, off, data, n) == ESP_OK;
  }
  bool Write(size_t off, const void* data, size_t n) override {
    return part_ && esp_partition_write(part_, off, data, n) == ESP_OK;
  }
  bool EraseSector(size_t off) override {
    return part_ && esp_partition_erase_range(part_, off, MdRunLog::kSector) == ESP_OK;
  }
  // The MMU maps 64 KB pages: map the pages around the range and point into them.
  const uint8_t* MapRange(size_t off, size_t n, uint32_t* handle) override {
    if (!part_ || n == 0 || off + n > part_->size) return nullptr;
    const size_t page = 0x10000;
    const size_t lo = off / page * page;
    const void* ptr = nullptr;
    spi_flash_mmap_handle_t h = 0;
    if (esp_partition_mmap(part_, lo, off + n - lo, SPI_FLASH_MMAP_DATA, &ptr, &h) != ESP_OK) return nullptr;
    *handle = h;
    return static_cast<const uint8_t*>(ptr) + (off - lo);
  }
  void Unmap(uint32_t handle) override { spi_flash_munmap(handle); }

 private:
  const esp_partition_t* part_ = nullptr;
};

}  // namespace ostr
