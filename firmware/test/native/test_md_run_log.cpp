// Native test of the run-log ring (firmware/src/md_run_log.*) on a RAM fake of the 3.4 MB `mdlog` partition that
// behaves like NOR flash (erase to 0xFF, programming only clears bits). Run with scripts/test_md_run_log_native.sh.

#include <stdio.h>
#include <string.h>

#include <vector>

#include "md_run_log.h"

using namespace ostr;

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    ++g_checks;                                                        \
    if (!(cond)) {                                                     \
      ++g_failures;                                                    \
      printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);           \
    }                                                                  \
  } while (0)

class FakeFlash : public MdFlash {
 public:
  explicit FakeFlash(size_t size) : mem(size, 0x00) {}  // a never-erased chip: garbage-free zeros
  size_t size() const override { return mem.size(); }
  bool Read(size_t off, void* data, size_t n) override {
    if (off + n > mem.size()) return false;
    memcpy(data, &mem[off], n);
    return true;
  }
  bool Write(size_t off, const void* data, size_t n) override {
    if (fail_writes > 0) {
      --fail_writes;
      return false;
    }
    if (off + n > mem.size()) return false;
    const uint8_t* d = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) mem[off + i] &= d[i];
    ++writes;
    return true;
  }
  bool EraseSector(size_t off) override {
    if (off % MdRunLog::kSector || off + MdRunLog::kSector > mem.size()) return false;
    memset(&mem[off], 0xFF, MdRunLog::kSector);
    ++erases;
    return true;
  }
  const uint8_t* MapRange(size_t off, size_t n, uint32_t* handle) override {
    *handle = 1;
    return off + n <= mem.size() ? &mem[off] : nullptr;
  }
  void Unmap(uint32_t) override {}
  std::vector<uint8_t> mem;
  int erases = 0, writes = 0, fail_writes = 0;
};

constexpr size_t kPartition = 0x360000;  // firmware/partitions_onboard.csv
const uint32_t kIds[3] = {0xA1, 0xB2, 0xC3};

std::vector<uint8_t> g_capture(MdRunLog::kCapacity);

int Prepare(MdRunLog& log) {
  int steps = 0;
  while (log.preparing() && steps < 2000) {
    log.PrepareStep();
    ++steps;
  }
  return steps;
}

// Records `bytes` of a recognisable pattern (frames of 200 bytes) and saves it; returns the seq or 0.
uint32_t Record(MdRunLog& log, size_t bytes, uint8_t tag, uint8_t role = 1) {
  Prepare(log);
  if (!log.Start(4, 1, 1234, kIds)) return 0;
  log.NoteRole(role);
  uint8_t frame[200];
  for (size_t done = 0; done < bytes;) {
    const size_t n = bytes - done < sizeof(frame) ? bytes - done : sizeof(frame);
    for (size_t i = 0; i < n; ++i) frame[i] = static_cast<uint8_t>(tag + (done + i) * 7);
    log.Append(frame, n);
    done += n;
  }
  log.Finish();
  for (int i = 0; i < 100000; ++i) {
    const auto r = log.SaveStep();
    if (r == MdRunLog::Save::kSaved) return log.last_saved_seq();
    if (r == MdRunLog::Save::kFailed) return 0;
  }
  return 0;
}

bool DataMatches(MdRunLog& log, const MdRunLog::Info& info, uint8_t tag) {
  uint32_t handle = 0;
  const uint8_t* d = log.flash()->MapRange(info.data_offset(), info.length, &handle);
  for (size_t i = 0; i < info.length; ++i) {
    if (d[i] != static_cast<uint8_t>(tag + i * 7)) return false;
  }
  return MdCrc32(0, d, info.length) == info.crc;
}

void Basics() {
  FakeFlash flash(kPartition);
  MdRunLog log;
  CHECK(log.Begin(&flash, g_capture.data(), 77));
  CHECK(log.record_count() == 0 && !log.ready() && log.preparing());
  const int steps = Prepare(log);
  CHECK(log.ready() && steps == static_cast<int>(MdRunLog::kRecordSectors));
  CHECK(flash.erases == static_cast<int>(MdRunLog::kRecordSectors));
  const uint32_t a = Record(log, 50000, 3, 2);
  CHECK(a == 1);
  MdRunLog::Info list[8];
  size_t n = log.List(list, 8, false);
  CHECK(n == 1 && list[0].seq == 1 && list[0].length == 50000 && list[0].boot_id == 77 && list[0].kind == 4 &&
        list[0].source == 1 && list[0].roles == (1u << 2) && list[0].policy_id[1] == 0xB2 && !list[0].listed());
  CHECK(DataMatches(log, list[0], 3));
  // zlib.crc32 of b"123456789" is 0xCBF43926.
  CHECK(MdCrc32(0, reinterpret_cast<const uint8_t*>("123456789"), 9) == 0xCBF43926u);
  // The next space is mostly blank already: preparing it erases only the sectors past the old region.
  flash.erases = 0;
  Prepare(log);
  CHECK(log.ready() && flash.erases == 14);  // 50000 B = 13 data sectors + 1 header used of the 256 prepared
  // Truncation at the capacity.
  CHECK(log.Start(1, 0, 0, kIds));
  uint8_t big[4096];
  memset(big, 0x5A, sizeof(big));
  for (size_t i = 0; i < MdRunLog::kMaxDataSectors + 2; ++i) log.Append(big, sizeof(big));
  log.Finish();
  while (log.SaveStep() == MdRunLog::Save::kPending) {
  }
  n = log.List(list, 8, false);
  CHECK(n == 2 && list[0].seq == 2 && list[0].length == MdRunLog::kCapacity && (list[0].flags & MdRunLog::kTruncated));
  // USB export: the newest, and it counts as downloaded.
  CHECK(log.StartExport() && log.length() == MdRunLog::kCapacity && log.truncated());
  std::vector<uint8_t> got;
  uint8_t chunk[128];
  while (log.exporting()) {
    const size_t c = log.ReadExport(chunk, sizeof(chunk));
    got.insert(got.end(), chunk, chunk + c);
  }
  CHECK(got.size() == MdRunLog::kCapacity && MdCrc32(0, got.data(), got.size()) == log.crc());
  n = log.List(list, 8, false);
  CHECK(list[0].downloaded() && !list[1].downloaded());
}

void ManyShortRunsAndReboot() {
  FakeFlash flash(kPartition);
  MdRunLog log;
  CHECK(log.Begin(&flash, g_capture.data(), 1));
  for (int i = 0; i < 20; ++i) CHECK(Record(log, 20000 + 100 * i, static_cast<uint8_t>(i)) == static_cast<uint32_t>(i + 1));
  MdRunLog::Info list[64];
  size_t n = log.List(list, 64, false);
  CHECK(n == 20 && list[0].seq == 20 && list[19].seq == 1);
  bool all = true;
  for (size_t k = 0; k < n; ++k) all = all && DataMatches(log, list[k], static_cast<uint8_t>(list[k].seq - 1));
  CHECK(all);
  // Mark: listed (all), downloaded (#5), deleted (#6); flush only some of it, then "reboot".
  log.List(list, 64, true);
  log.MarkDownloaded(5);
  log.Delete(6);
  CHECK(log.flags_pending());
  for (int i = 0; i < 10; ++i) log.FlagStep();  // ten of the 20 state words reach the flash
  MdRunLog again;
  CHECK(again.Begin(&flash, g_capture.data(), 2));
  CHECK(again.record_count() == 20);
  n = again.List(list, 64, false);
  CHECK(n == 19);  // #6 deleted
  int listed = 0;
  bool five = false;
  for (size_t k = 0; k < n; ++k) {
    listed += list[k].listed();
    if (list[k].seq == 5) five = list[k].downloaded();
  }
  CHECK(listed == 9 && five);  // #1-#10 flushed (#6 deleted); the unflushed count as unseen again: conservative
  // Numbering continues.
  CHECK(Record(again, 1000, 9) == 21);
}

void FullAndRelease() {
  FakeFlash flash(kPartition);
  MdRunLog log;
  CHECK(log.Begin(&flash, g_capture.data(), 1));
  // Three long runs fill most of the ring (3 x 222 sectors of 864); the next space wraps to sector 0.
  CHECK(Record(log, 900000, 1) == 1);
  CHECK(Record(log, 900000, 2) == 2);
  CHECK(Record(log, 900000, 3) == 3);
  Prepare(log);
  CHECK(log.full() && !log.ready());  // run 1 has never been seen by a host: not erased
  CHECK(!log.Start(1, 0, 0, kIds));
  // Pinned (being downloaded) blocks it as well, even when listed.
  MdRunLog::Info info;
  CHECK(log.Pin(1, &info) && info.length == 900000);
  MdRunLog::Info list[8];
  log.List(list, 8, true);
  Prepare(log);
  CHECK(log.full());
  CHECK(!log.Delete(1));  // nor deleted while pinned
  CHECK(DataMatches(log, info, 1));
  log.Unpin();
  Prepare(log);
  CHECK(log.ready() && !log.full());
  // The space at sector 0 (256 sectors) covers run 1 and the start of run 2, both listed now: both gave way;
  // run 3 is untouched.
  CHECK(log.record_count() == 1);
  size_t n = log.List(list, 8, false);
  CHECK(n == 1 && list[0].seq == 3 && DataMatches(log, list[0], 3));
  CHECK(Record(log, 5000, 4) == 4);
  n = log.List(list, 8, false);
  CHECK(n == 2 && list[0].seq == 4 && DataMatches(log, list[0], 4) && DataMatches(log, list[1], 3));
}

void PowerCutDuringSave() {
  FakeFlash flash(kPartition);
  MdRunLog log;
  CHECK(log.Begin(&flash, g_capture.data(), 1));
  CHECK(Record(log, 3000, 1) == 1);
  Prepare(log);
  CHECK(log.Start(1, 0, 0, kIds));
  uint8_t frame[300] = {};
  for (int i = 0; i < 20; ++i) log.Append(frame, sizeof(frame));
  log.Finish();
  for (int i = 0; i < 5; ++i) log.SaveStep();  // some pages, no header: the cut
  MdRunLog after;
  CHECK(after.Begin(&flash, g_capture.data(), 2));
  CHECK(after.record_count() == 1);
  // The half-written space is erased again before it is used.
  CHECK(!after.ready());
  CHECK(Record(after, 2000, 7) == 2);
  MdRunLog::Info list[4];
  CHECK(after.List(list, 4, false) == 2 && DataMatches(after, list[0], 7));
  // A failed page write: kFailed, the space is erased again, the next run records.
  flash.fail_writes = 1;
  CHECK(Record(after, 2000, 8) == 0);
  CHECK(Record(after, 2000, 9) == 3);
}

// For the Python side (ostrbot/md_runlog.py parse_partition): an image with three runs written by this code.
void DumpImage(const char* path) {
  FakeFlash flash(kPartition);
  memset(flash.mem.data(), 0xFF, flash.mem.size());
  MdRunLog log;
  log.Begin(&flash, g_capture.data(), 0xABCD1234u);
  Record(log, 3000, 11, 1);
  Record(log, 70000, 22, 2);
  Record(log, 5000, 33, 3);
  MdRunLog::Info list[4];
  log.List(list, 4, true);
  log.MarkDownloaded(2);
  while (log.flags_pending()) log.FlagStep();
  FILE* f = fopen(path, "wb");
  fwrite(flash.mem.data(), 1, flash.mem.size(), f);
  fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) DumpImage(argv[1]);
  Basics();
  ManyShortRunsAndReboot();
  FullAndRelease();
  PowerCutDuringSave();
  printf("md_run_log: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
