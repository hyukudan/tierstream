#pragma once

#include <cstddef>
#include <cstdint>
#include "tierstream/ts.h"

namespace ts {
// Context and device work must outlive and finish before release, respectively.
// Suballocations have the lifetime of the lease. No fallback device allocation.
class TransientArenaLease {
 public:
  TransientArenaLease() = default;
  TransientArenaLease(const TransientArenaLease&) = delete;
  TransientArenaLease& operator=(const TransientArenaLease&) = delete;
  ~TransientArenaLease() { if (ctx_) (void)release(); }

  ts_status borrow(ts_ctx* ctx, uint64_t minimum) {
    if (ctx_) return TS_E_INVALID;
    auto status = ts_dg_borrow_arena_tail(ctx, minimum, &base_, &bytes_, &slots_);
    if (status == TS_OK) ctx_ = ctx;
    return status;
  }

  void* allocate(uint64_t bytes, uint64_t alignment = 256) {
    if (!ctx_ || !bytes || !alignment || (alignment & (alignment - 1))) return nullptr;
    const auto address = reinterpret_cast<uintptr_t>(base_) + used_;
    const uint64_t pad = (uint64_t(0) - address) & (alignment - 1);
    if (pad > bytes_ - used_ || bytes > bytes_ - used_ - pad) return nullptr;
    used_ += pad + bytes;
    return reinterpret_cast<void*>(address + pad);
  }

  ts_status release() {
    if (!ctx_) return TS_E_INVALID;
    auto status = ts_dg_return_arena_tail(ctx_);
    if (status == TS_OK) {
      ctx_ = nullptr;
      base_ = nullptr;
      used_ = bytes_ = slots_ = 0;
    }
    return status;
  }

  uint64_t bytes() const { return bytes_; }
  uint32_t slots() const { return slots_; }

 private:
  ts_ctx* ctx_ = nullptr;
  void* base_ = nullptr;
  uint64_t used_ = 0, bytes_ = 0;
  uint32_t slots_ = 0;
};
}  // namespace ts
