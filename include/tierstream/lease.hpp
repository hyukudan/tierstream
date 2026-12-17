#pragma once
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

namespace ts {
// Absolute deadlines keep next-pass layer zero behind this pass's last layer.
enum class ReadClass { Demand, Hint, Background };
using ReadClock = std::chrono::steady_clock;
// One owner per speculative read. A join can race the fan-out to volume
// queues. Register before enqueueing so it cannot miss a queued piece.
class ReadPromotion {
 public:
  bool subscribe(std::function<void()> promote) {
    std::lock_guard<std::mutex> lock(mu_);
    if (joined_) return false;
    listeners_.push_back(std::move(promote));
    return true;
  }
  void join() {
    std::lock_guard<std::mutex> lock(mu_);
    joined_ = true;
    for (auto& notify : listeners_) notify();
    listeners_.clear();
  }
 private:
  std::mutex mu_;
  bool joined_ = false;
  std::vector<std::function<void()>> listeners_;
};
struct ReadLease {
  ReadClass traffic = ReadClass::Demand;
  ReadClock::time_point deadline = ReadClock::time_point::max();
  ReadPromotion* promotion = nullptr;
};
inline thread_local ReadLease current_read;
struct ReadScope {
  ReadLease previous = current_read;
  explicit ReadScope(ReadLease lease) { current_read = lease; }
  ~ReadScope() { current_read = previous; }
};
inline uint32_t hint_readers(uint32_t blocks) { return blocks < 24 ? blocks : 24; }
}  // namespace ts
