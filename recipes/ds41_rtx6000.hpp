// DeepSeek-V4.1-Flash-1214 / 1017. See ds41_rtx6000.md.
#pragma once
#include "ds41_common.hpp"

namespace ds41 {
// Pass free budgets AFTER engine allocations. The expert-only descriptor has
// no fixed allocations. hot is a permutation of global keys, hottest first.
inline ts_status plan(const ts_desc* d, uint64_t free_device, uint64_t free_host,
                      const std::vector<uint32_t>& hot, ts_budget& b, ts_options& o, ts_plan** result,
                      uint32_t max_rows = 1, const ts_devprof* profile = nullptr, const Limits& limits = {}) {
  auto c = limits;
  if (c.host_reserve == TS_BUDGET_AUTO) {
    const bool automatic = c.max_pinned_bytes == TS_BUDGET_AUTO && !c.ram_total_bytes;
    c.host_reserve = automatic ? (free_host >= 128 * GiB ? 18 : 20) * GiB : 0;
  }
  return tierstream::moe::plan_discrete(d, free_device, free_host, hot, b, o, result, max_rows, profile, c);
}
}  // namespace ds41
