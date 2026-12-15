#include "md_run_log.h"

#include <stddef.h>
#include <string.h>

namespace ostr {

namespace {

uint32_t g_crc_table[256];
bool g_crc_ready = false;

void CrcInit() {
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
    g_crc_table[i] = c;
  }
  g_crc_ready = true;
}

size_t DataSectors(size_t length) { return (length + MdRunLog::kSector - 1) / MdRunLog::kSector; }

}  // namespace

uint32_t MdCrc32(uint32_t crc, const uint8_t* data, size_t n) {
  if (!g_crc_ready) CrcInit();
  crc = ~crc;
  for (size_t i = 0; i < n; ++i) crc = g_crc_table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
  return ~crc;
}

bool MdRunLog::ReadHeader(size_t sector, Entry* e) {
  RecordHeader h;
  uint32_t state = 0;
  const size_t base = sector * kSector;
  if (!flash_->Read(base, &h, sizeof(h)) || h.magic != kMagic) return false;
  if (MdCrc32(0, reinterpret_cast<const uint8_t*>(&h), offsetof(RecordHeader, header_crc)) != h.header_crc) {
    return false;
  }
  if (h.length == 0 || h.length > kCapacity) return false;
  const size_t sectors = 1 + DataSectors(h.length);
  if (sector + sectors > sectors_()) return false;
  if (!flash_->Read(base + kStateOffset, &state, sizeof(state))) return false;
  Info& i = e->info;
  i = Info();
  i.seq = h.seq;
  i.length = h.length;
  i.crc = h.crc;
  i.flags = h.flags;
  i.boot_id = h.boot_id;
  i.uptime_ms = h.uptime_ms;
  i.kind = h.kind;
  i.source = h.source;
  i.roles = h.roles;
  for (int k = 0; k < 3; ++k) i.policy_id[k] = h.policy_id[k];
  i.state = state;
  i.sector = static_cast<uint16_t>(sector);
  e->sectors = static_cast<uint16_t>(sectors);
  e->written_state = state;
  return true;
}

bool MdRunLog::Begin(MdFlash* flash, uint8_t* capture, uint32_t boot_id) {
  flash_ = nullptr;
  capture_ = capture;
  boot_id_ = boot_id;
  count_ = 0;
  if (flash == nullptr || flash->size() < 2 * kRecordSectors * kSector) return false;
  flash_ = flash;
  const size_t n = sectors_();
  for (size_t s = 0; s < n;) {
    Entry e;
    if (!ReadHeader(s, &e)) {
      ++s;
      continue;
    }
    if (count_ == kMaxRecords) {  // keep the newest kMaxRecords
      size_t oldest = 0;
      for (size_t k = 1; k < count_; ++k) {
        if (entries_[k].info.seq < entries_[oldest].info.seq) oldest = k;
      }
      if (entries_[oldest].info.seq < e.info.seq) entries_[oldest] = e;
    } else {
      entries_[count_++] = e;
    }
    s += e.sectors;
  }
  // Sort by seq (insertion sort: a few hundred at most, once per boot).
  for (size_t k = 1; k < count_; ++k) {
    Entry e = entries_[k];
    size_t m = k;
    while (m > 0 && entries_[m - 1].info.seq > e.info.seq) {
      entries_[m] = entries_[m - 1];
      --m;
    }
    entries_[m] = e;
  }
  next_seq_ = count_ ? entries_[count_ - 1].info.seq + 1 : 1;
  last_saved_ = count_ ? entries_[count_ - 1].info.seq : 0;
  head_ = count_ ? entries_[count_ - 1].info.sector + entries_[count_ - 1].sectors : 0;
  erased_lo_ = erased_hi_ = head_;
  claimed_ = false;
  PlanRegion();
  return capture_ != nullptr;
}

bool MdRunLog::Releasable(const Entry& e) {
  return e.info.listed() || e.info.downloaded() || e.info.deleted();
}

int MdRunLog::Find(uint32_t seq) const {
  for (size_t k = 0; k < count_; ++k) {
    if (entries_[k].info.seq == seq) return static_cast<int>(k);
  }
  return -1;
}

// Called with the lock not held. Only a claim changes the index: records stay listed (and downloadable) until the
// erase that destroys them is about to start.
void MdRunLog::PlanRegion(bool claim) {
  if (flash_ == nullptr) return;
  const size_t n = sectors_();
  lock_.Lock();
  if (head_ + kRecordSectors > n) {
    head_ = 0;
    claimed_ = false;
  }
  const size_t lo = head_, hi = head_ + kRecordSectors;
  bool blocked = false;
  for (size_t k = 0; k < count_; ++k) {
    const Entry& e = entries_[k];
    const size_t a = e.info.sector, b = a + e.sectors;
    if (b <= lo || a >= hi) continue;
    if (!Releasable(e) || static_cast<int32_t>(e.info.seq) == pinned_) blocked = true;
  }
  blocked_ = blocked;
  if (!blocked && claim && !claimed_) {
    size_t keep = 0;
    straddle_ = SIZE_MAX;
    for (size_t k = 0; k < count_; ++k) {
      const Entry& e = entries_[k];
      const size_t a = e.info.sector, b = a + e.sectors;
      if (b <= lo || a >= hi) {
        entries_[keep++] = e;
      } else if (a < lo) {
        straddle_ = a;  // at most one record straddles lo; its header goes first
      }
    }
    count_ = keep;
    claimed_ = true;
    if (straddle_ != SIZE_MAX || !(erased_lo_ <= lo && lo <= erased_hi_)) erased_lo_ = erased_hi_ = lo;
  }
  lock_.Unlock();
}

bool MdRunLog::preparing() const {
  // While blocked too: PrepareStep re-checks (cheap) whether a list / download / delete has freed the way.
  return flash_ != nullptr && !recording_ && !saving_ &&
         (blocked_ || !claimed_ || straddle_ != SIZE_MAX || erased_hi_ < head_ + kRecordSectors);
}

bool MdRunLog::ready() const {
  return ok() && claimed_ && !blocked_ && !recording_ && !saving_ && straddle_ == SIZE_MAX && erased_lo_ <= head_ &&
         erased_hi_ >= head_ + kRecordSectors;
}

void MdRunLog::PrepareStep() {
  if (flash_ == nullptr || recording_ || saving_) return;
  if (blocked_ || !claimed_) {
    PlanRegion(true);  // a list / download / delete may have released what was in the way
    if (blocked_ || !claimed_) return;
  }
  if (straddle_ != SIZE_MAX) {
    if (flash_->EraseSector(straddle_ * kSector)) straddle_ = SIZE_MAX;
    return;
  }
  if (erased_hi_ >= head_ + kRecordSectors) return;
  const size_t s = erased_hi_;
  // Already blank (the usual case after a short run): no erase (~45 ms with the flash cache off). Read, not
  // through a memory map: a cached view could still show 0xFF from before a write.
  bool blank = true;
  for (size_t off = 0; off < kSector && blank; off += kPage) {
    if (!flash_->Read(s * kSector + off, page_, kPage)) {
      blank = false;
      break;
    }
    const uint32_t* w = reinterpret_cast<const uint32_t*>(page_);
    for (size_t i = 0; i < kPage / 4 && blank; ++i) blank = w[i] == 0xFFFFFFFFu;
  }
  if (blank || flash_->EraseSector(s * kSector)) erased_hi_ = s + 1;
}

bool MdRunLog::Start(uint8_t kind, uint8_t source, uint32_t uptime_ms, const uint32_t policy_id[3]) {
  if (!ready()) return false;
  memset(&rec_, 0, sizeof(rec_));
  rec_.seq = next_seq_;
  rec_.boot_id = boot_id_;
  rec_.uptime_ms = uptime_ms;
  rec_.kind = kind;
  rec_.source = source;
  for (int k = 0; k < 3; ++k) rec_.policy_id[k] = policy_id[k];
  rec_sector_ = head_;
  roles_ = 0;
  size_ = 0;
  truncated_ = false;
  recording_ = true;
  return true;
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
  if (!saving_) return Save::kPending;
  const size_t base = rec_sector_ * kSector;
  if (written_ < size_) {
    const size_t count = size_ - written_ < kPage ? size_ - written_ : kPage;
    memcpy(page_, capture_ + written_, count);  // internal RAM: the source may be PSRAM
    if (flash_->Write(base + kSector + written_, page_, count)) {
      crc_ = MdCrc32(crc_, page_, count);
      written_ += count;
      return Save::kPending;
    }
  } else {
    rec_.magic = kMagic;
    rec_.length = static_cast<uint32_t>(size_);
    rec_.crc = crc_;
    rec_.flags = truncated_ ? kTruncated : 0;
    rec_.roles = roles_;
    rec_.header_crc = MdCrc32(0, reinterpret_cast<const uint8_t*>(&rec_), offsetof(RecordHeader, header_crc));
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&rec_);
    if (flash_->Write(base + 4, bytes + 4, sizeof(rec_) - 4) && flash_->Write(base, bytes, 4)) {
      Entry e;
      if (ReadHeader(rec_sector_, &e)) {
        lock_.Lock();
        if (count_ == kMaxRecords) {
          memmove(entries_, entries_ + 1, (count_ - 1) * sizeof(Entry));
          --count_;
        }
        entries_[count_++] = e;
        lock_.Unlock();
        last_saved_ = rec_.seq;
        ++next_seq_;
        head_ = rec_sector_ + e.sectors;
        erased_lo_ = head_;  // the rest of the prepared space is still blank
        claimed_ = false;
        saving_ = false;
        PlanRegion();
        return Save::kSaved;
      }
    }
  }
  // A failed write: this space is dirty, erase it again before the next recording.
  saving_ = false;
  erased_lo_ = erased_hi_ = head_;
  claimed_ = false;
  return Save::kFailed;
}

bool MdRunLog::flags_pending() const {
  for (size_t k = 0; k < count_; ++k) {
    if (entries_[k].info.state != entries_[k].written_state) return true;
  }
  return false;
}

void MdRunLog::FlagStep() {
  if (flash_ == nullptr) return;
  size_t offset = 0;
  uint32_t state = 0, seq = 0;
  bool found = false;
  lock_.Lock();
  for (size_t k = 0; k < count_ && !found; ++k) {
    const Entry& e = entries_[k];
    if (e.info.state == e.written_state) continue;
    offset = e.info.sector * kSector + kStateOffset;
    state = e.info.state;
    seq = e.info.seq;
    found = true;
  }
  lock_.Unlock();
  if (!found || !flash_->Write(offset, &state, sizeof(state))) return;
  lock_.Lock();
  const int k = Find(seq);
  if (k >= 0) entries_[k].written_state = state;
  lock_.Unlock();
}

size_t MdRunLog::List(Info* out, size_t max, bool mark_listed) {
  if (max > kListMax) max = kListMax;
  size_t n = 0;
  lock_.Lock();
  for (size_t k = count_; k > 0 && n < max; --k) {
    Entry& e = entries_[k - 1];
    if (e.info.deleted()) continue;
    if (mark_listed) e.info.state &= ~kListed;
    out[n++] = e.info;
  }
  lock_.Unlock();
  return n;
}

bool MdRunLog::Pin(uint32_t seq, Info* info) {
  lock_.Lock();
  const int k = Find(seq);
  const bool ok = k >= 0 && !entries_[k].info.deleted() && pinned_ < 0;
  if (ok) {
    pinned_ = static_cast<int32_t>(seq);
    *info = entries_[k].info;
  }
  lock_.Unlock();
  return ok;
}

void MdRunLog::Unpin() {
  lock_.Lock();
  pinned_ = -1;
  lock_.Unlock();
}

bool MdRunLog::MarkDownloaded(uint32_t seq) {
  lock_.Lock();
  const int k = Find(seq);
  if (k >= 0) entries_[k].info.state &= ~(kDownloaded | kListed);
  lock_.Unlock();
  return k >= 0;
}

bool MdRunLog::Delete(uint32_t seq) {
  lock_.Lock();
  const int k = Find(seq);
  const bool ok = k >= 0 && static_cast<int32_t>(seq) != pinned_;
  if (ok) entries_[k].info.state &= ~kDeleted;
  lock_.Unlock();
  return ok;
}

uint32_t MdRunLog::space_free_sectors() const {
  size_t used = 0;
  for (size_t k = 0; k < count_; ++k) {
    if (!Releasable(entries_[k])) used += entries_[k].sectors;
  }
  const size_t n = sectors_();
  return static_cast<uint32_t>(used >= n ? 0 : n - used);
}

bool MdRunLog::StartExport() {
  if (flash_ == nullptr || recording_ || busy() || count_ == 0) return false;
  export_ = entries_[count_ - 1].info;
  export_offset_ = 0;
  return true;
}

size_t MdRunLog::ReadExport(uint8_t* data, size_t capacity) {
  const size_t left = export_.length - export_offset_;
  const size_t count = capacity < left ? capacity : left;
  if (!flash_->Read(export_.data_offset() + export_offset_, data, count)) {
    export_offset_ = export_.length;
    return 0;
  }
  export_offset_ += count;
  if (export_offset_ == export_.length) MarkDownloaded(export_.seq);
  return count;
}

}  // namespace ostr
