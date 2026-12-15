#pragma once

#include <stdint.h>

namespace ostr {

// BOOT is active-low. Require a stable release after boot before accepting a
// fresh press, so a held download button and contact bounce cannot start a run.
class MdBootButton {
 public:
  static constexpr uint32_t kDebounceUs = 50000;
  void Begin(uint32_t now, bool pressed) {
    raw_ = pressed;
    since_ = now;
    released_ = false;
  }
  bool Poll(uint32_t now, bool pressed) {
    if (pressed != raw_) { raw_ = pressed; since_ = now; }
    if (now - since_ < kDebounceUs) return false;
    if (!raw_) { released_ = true; return false; }
    if (!released_) return false;
    released_ = false;
    return true;
  }
 private:
  bool raw_ = true;
  bool released_ = false;
  uint32_t since_ = 0;
};

// The run itself is md_modes.h's (WALK = the 2026-11-12 MdAutoWalk sequence, same timing).

}  // namespace ostr
