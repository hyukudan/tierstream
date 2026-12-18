#pragma once
#include <cstdint>
#include <mutex>
#include "tierstream/ts.h"

namespace ts {
// Transport v1. Keep one slot per physical destination. The caller owns the
// destination and optional device events for the lifetime of the generation.
enum class SubsetStage { GU_READY, FULL_READY };
struct SubsetLease {
  uint32_t slot;
  uint64_t generation;
  SubsetStage stage;
  void* event;
};

class SubsetSlot {
 public:
  static constexpr unsigned version = 1;
  explicit SubsetSlot(uint32_t slot) : slot_(slot) {}

  // Zero means busy. A zero GU length denotes an opaque whole-expert read.
  uint64_t begin(uint64_t bytes, uint64_t gu_bytes = 0) {
    std::lock_guard<std::mutex> lock(mu_);
    if (active_ || !bytes || gu_bytes >= bytes || generation_ == UINT64_MAX) return 0;
    active_ = true;
    failed_ = false;
    claimed_ = released_ = started_ = finished_ = 0;
    sizes_[0] = gu_bytes;
    sizes_[1] = bytes - gu_bytes;
    return ++generation_;
  }

  // Issue GU and Down independently, in either order. read(expected) must return
  // the exact number of verified bytes, after recording any supplied event.
  // Never run I/O under the publication lock. An exception poisons this
  // generation while retaining any outstanding consumer references.
  template<class Read>
  bool load(uint64_t generation, SubsetStage stage, Read read, void* event = nullptr) {
    const unsigned i = stage == SubsetStage::GU_READY ? 0 : 1;
    const unsigned bit = 1u << i;
    uint64_t expected;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (!current(generation) || failed_ || !sizes_[i] || (started_ & bit)) return false;
      started_ |= bit;
      expected = sizes_[i];
    }
    bool ok;
    try {
      ok = read(expected) == expected;
    } catch (...) {
      finish(i, false, nullptr);
      throw;
    }
    return finish(i, ok, event);
  }

  // One read vector per stage. Legacy gate/down/up can gather gate and
  // up into adjacent destinations. Reject EOF padding before publication.
  bool load(uint64_t generation, SubsetStage stage, ts_mfile* file,
            const ts_mfile_io* ios, uint32_t count) {
    return load(generation, stage, [&](uint64_t expected) -> uint64_t {
      if (!file || !ios) return 0;
      const auto size = ts_mfile_size(file);
      uint64_t total = 0;
      for (uint32_t j = 0; j < count; ++j) {
        const auto& io = ios[j];
        if (!io.dst || !io.bytes || io.offset > size || io.bytes > size - io.offset ||
            io.bytes > UINT64_MAX - total) return 0;
        total += io.bytes;
      }
      return total == expected && ts_mfile_preadv(file, ios, count) == TS_OK ? total : 0;
    });
  }

  // Poll slots in any order. Each stage can be claimed once. FULL_READY
  // requires both reads. Opaque units expose both stages at the same event.
  bool acquire(uint64_t generation, SubsetStage stage, SubsetLease& lease) {
    std::lock_guard<std::mutex> lock(mu_);
    const unsigned bit = stage == SubsetStage::GU_READY ? 1 : 2;
    const unsigned required = !sizes_[0] ? 2 : bit == 1 ? 1 : 3;
    if (!current(generation) || failed_ || (claimed_ & bit) || (finished_ & required) != required)
      return false;
    claimed_ |= bit;
    lease = {slot_, generation, stage, events_[required == 1 ? 0 : 1]};
    return true;
  }

  // Release only after the corresponding device consumer has completed.
  bool release(const SubsetLease& lease) {
    std::lock_guard<std::mutex> lock(mu_);
    const unsigned bit = lease.stage == SubsetStage::GU_READY ? 1 : 2;
    if (lease.slot != slot_ || !current(lease.generation) || !(claimed_ & bit) || (released_ & bit))
      return false;
    released_ |= bit;
    return true;
  }

  // A failed read can be discarded once all writers and consumers drain.
  bool retire(uint64_t generation) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!current(generation) || started_ != finished_ || claimed_ != released_ ||
        (!failed_ && !(released_ & 2))) return false;
    active_ = false;
    return true;
  }

 private:
  bool current(uint64_t g) const { return active_ && g == generation_; }
  bool finish(unsigned i, bool ok, void* event) {
    // Unlock publishes the landed bytes to acquiring host threads. Device
    // visibility and stream waits belong to the backend supplying the event.
    std::lock_guard<std::mutex> lock(mu_);
    events_[i] = event;
    failed_ |= !ok;
    finished_ |= 1u << i;
    return !failed_;
  }

  std::mutex mu_;
  const uint32_t slot_;
  uint64_t generation_ = 0, sizes_[2]{};
  void* events_[2]{};
  unsigned claimed_ = 0, released_ = 0, started_ = 0, finished_ = 0;
  bool active_ = false, failed_ = false;
};
}  // namespace ts
