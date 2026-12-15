// The on-board run log (env biped_onboard): every wire frame the board sends during a run, captured in PSRAM and
// saved to the `mdlog` partition afterwards; several runs kept, listed and downloaded over WiFi (net_server.cpp) or
// the newest one over USB (READ_RUN_LOG) / esptool (scripts/read_md_flash_log.py).
//
// Layout (docs/results/2026-11-30-wifi-firmware.md §2): the partition is a ring of 4 KB sectors. A record is one
// header sector (RecordHeader, then at kStateOffset a 32-bit state word) followed by its data sectors, contiguous,
// never wrapping: a record that would not fit before the end starts at sector 0. Records are written in order:
// data pages first, then the header without its magic, the magic last, so a cut save leaves no valid header. The
// state word starts 0xFFFFFFFF and its bits are only ever cleared (NOR flash programs 1 -> 0 without an erase):
// kListed (an authenticated host has seen it in a list), kDownloaded, kDeleted.
//
// Rule: a record may be erased to make room only once it is listed, downloaded or deleted. The space for the next
// recording (kRecordSectors at the ring's head) is erased ahead of time while disarmed; if an unseen record is in the
// way the log is "full" and the next run is not recorded until a host lists, downloads or deletes. A record being
// downloaded is pinned and not erased either.
//
// Threads: the control task owns recording, saving, erasing and the flag writes (all flash writes happen there, in
// its slack, as before). The network task only reads: List / Pin / MarkDownloaded / Delete take a lock for a short
// copy, and the data is read through a fresh memory map of the record (no flash cache disable on the control core
// while it streams).
//
// No Arduino in here: the flash is an interface (MdFlash), host-tested with a RAM fake by
// scripts/test_md_run_log_native.sh.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef ESP_PLATFORM
#include <freertos/FreeRTOS.h>
#endif

namespace ostr {

class MdFlash {
 public:
  virtual ~MdFlash() = default;
  virtual size_t size() const = 0;
  virtual bool Read(size_t offset, void* data, size_t n) = 0;
  virtual bool Write(size_t offset, const void* data, size_t n) = 0;  // programs 1 -> 0 only
  virtual bool EraseSector(size_t offset) = 0;                       // 4 KB, offset aligned
  // A fresh read-only view of [offset, offset + n) for the network task (a new mapping: the flash cache is not
  // stale after the writes), released with Unmap. Null if it cannot be mapped.
  virtual const uint8_t* MapRange(size_t offset, size_t n, uint32_t* handle) = 0;
  virtual void Unmap(uint32_t handle) = 0;
};

// A short critical section around the index (portMUX on the board, nothing on the single-threaded host test).
#ifdef ESP_PLATFORM
class MdLock {
 public:
  void Lock() { portENTER_CRITICAL(&mux_); }
  void Unlock() { portEXIT_CRITICAL(&mux_); }
 private:
  portMUX_TYPE mux_ = portMUX_INITIALIZER_UNLOCKED;
};
#else
class MdLock {
 public:
  void Lock() {}
  void Unlock() {}
};
#endif

class MdRunLog {
 public:
  static constexpr uint32_t kMagic = 0x324C444D;  // "MDL2"
  static constexpr size_t kSector = 4096;
  static constexpr size_t kPage = 256;
  static constexpr size_t kStateOffset = 128;
  static constexpr size_t kMaxDataSectors = 255;           // 1020 KB of frames, ~50 s at 20 KB/s
  static constexpr size_t kRecordSectors = 1 + kMaxDataSectors;
  static constexpr size_t kCapacity = kMaxDataSectors * kSector;
  static constexpr size_t kMaxRecords = 256;
  static constexpr uint32_t kListed = 1u << 0;
  static constexpr uint32_t kDownloaded = 1u << 1;
  static constexpr uint32_t kDeleted = 1u << 2;
  static constexpr uint32_t kTruncated = 1u << 0;  // RecordHeader::flags

  struct RecordHeader {
    uint32_t magic;
    uint32_t seq;          // run number, increasing over the partition's life
    uint32_t length;       // bytes of frames
    uint32_t crc;          // CRC-32 (zlib) of the frames
    uint32_t flags;        // kTruncated
    uint32_t boot_id;      // the boot that recorded it
    uint32_t uptime_ms;    // ... at the start of the recording
    uint8_t kind;          // RunKind
    uint8_t source;        // RunSource
    uint8_t roles;         // bit r: policy role r (1 A, 2 B, 3 C) was active at some point
    uint8_t reserved;
    uint32_t policy_id[3];  // A, B, C compiled in
    uint32_t header_crc;    // CRC-32 of everything above
  };

  struct Info {
    uint32_t seq = 0;
    uint32_t length = 0;
    uint32_t crc = 0;
    uint32_t flags = 0;
    uint32_t boot_id = 0;
    uint32_t uptime_ms = 0;
    uint8_t kind = 0, source = 0, roles = 0;
    uint32_t policy_id[3] = {};
    uint32_t state = 0xFFFFFFFFu;  // as in flash or pending: bits cleared = set
    uint16_t sector = 0;           // header sector
    bool listed() const { return (state & kListed) == 0; }
    bool downloaded() const { return (state & kDownloaded) == 0; }
    bool deleted() const { return (state & kDeleted) == 0; }
    size_t data_offset() const { return (static_cast<size_t>(sector) + 1) * kSector; }
  };

  // `capture`: kCapacity bytes (PSRAM). False: no usable partition or buffer (the robot runs, nothing is recorded).
  bool Begin(MdFlash* flash, uint8_t* capture, uint32_t boot_id);
  bool ok() const { return flash_ != nullptr && capture_ != nullptr; }

  // ---- control task
  // Erases one sector towards the next recording's space (call while disarmed, ~45 ms of flash cache off).
  void PrepareStep();
  bool preparing() const;   // something left to erase and nothing in the way
  bool ready() const;       // Start() would record
  bool full() const { return blocked_; }  // an unseen (or pinned) record is in the way
  bool Start(uint8_t kind, uint8_t source, uint32_t uptime_ms, const uint32_t policy_id[3]);
  void Append(const uint8_t* frame, size_t size);
  void NoteRole(uint8_t role) { if (recording_ && role < 8) roles_ |= static_cast<uint8_t>(1u << role); }
  void Finish();
  bool recording() const { return recording_; }
  bool saving() const { return saving_; }
  enum class Save { kPending, kSaved, kFailed };
  Save SaveStep();             // one page, or the header at the end
  bool flags_pending() const;  // state words to write
  void FlagStep();             // writes one (disarmed slack)
  uint32_t last_saved_seq() const { return last_saved_; }

  // USB READ_RUN_LOG: the newest record, as before.
  bool StartExport();
  bool exporting() const { return export_offset_ < export_.length; }
  uint32_t length() const { return export_.length; }
  uint32_t crc() const { return export_.crc; }
  bool truncated() const { return (export_.flags & kTruncated) != 0; }
  size_t ReadExport(uint8_t* data, size_t capacity);
  bool busy() const { return saving_ || exporting(); }

  // ---- any task (locked)
  // Up to `max` (<= kListMax) records, newest first; mark_listed: they count as seen from now on.
  static constexpr size_t kListMax = 64;
  size_t List(Info* out, size_t max, bool mark_listed);
  // Pins `seq` for a download (only one at a time): the record cannot be erased until Unpin.
  bool Pin(uint32_t seq, Info* info);
  void Unpin();
  bool MarkDownloaded(uint32_t seq);
  bool Delete(uint32_t seq);
  MdFlash* flash() const { return flash_; }
  size_t record_count() const { return count_; }
  uint32_t space_free_sectors() const;  // erased + releasable, a rough "how much more fits"

 private:
  struct Entry {
    Info info;
    uint16_t sectors;       // header + data
    uint32_t written_state;  // what the flash holds
  };
  bool ReadHeader(size_t sector, Entry* e);
  static bool Releasable(const Entry& e);
  // Whether [head_, head_ + kRecordSectors) is free to take: nothing unseen or pinned in it. Claim: drop the records
  // in it from the index (the first erase is about to happen).
  void PlanRegion(bool claim = false);
  int Find(uint32_t seq) const;
  size_t sectors_() const { return flash_ ? flash_->size() / kSector : 0; }

  MdFlash* flash_ = nullptr;
  uint8_t* capture_ = nullptr;
  uint32_t boot_id_ = 0;
  MdLock lock_;
  Entry entries_[kMaxRecords];
  size_t count_ = 0;          // entries_ sorted by seq ascending
  uint32_t next_seq_ = 1;
  size_t head_ = 0;           // first sector of the next record
  size_t erased_lo_ = 0, erased_hi_ = 0;  // [lo, hi) known erased (sector numbers)
  bool blocked_ = false;
  bool claimed_ = false;      // the records in [head_, head_ + kRecordSectors) are dropped from the index
  size_t straddle_ = SIZE_MAX;  // header sector of a dropped record that starts before head_: erased first
  int32_t pinned_ = -1;       // seq pinned, -1 none

  // recording
  bool recording_ = false, saving_ = false, truncated_ = false;
  size_t size_ = 0, written_ = 0;
  uint32_t crc_ = 0;
  RecordHeader rec_{};
  uint8_t roles_ = 0;
  size_t rec_sector_ = 0;
  uint32_t last_saved_ = 0;
  alignas(4) uint8_t page_[kPage];

  // USB export
  Info export_{};
  size_t export_offset_ = 0;
};

uint32_t MdCrc32(uint32_t crc, const uint8_t* data, size_t n);  // zlib.crc32 semantics

}  // namespace ostr
