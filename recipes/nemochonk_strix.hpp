// One Strix Halo 395. Pass free UMA after the engine, KV, workspace allocations.
#pragma once
#include "nemochonk_common.hpp"

namespace nemochonk {
inline ts_status plan_strix(const ts_desc* d, uint64_t free_uma, const std::vector<uint32_t>& hot,
                            ts_budget& b, ts_options& o, ts_plan** result, uint32_t max_rows = 1, const Limits& limits = {}) {
  auto c = limits;
  if (!c.landings) {
    c.landings = c.uma_landings;
    c.reserve_only = true;
  }
  return tierstream::moe::plan_uma(d, free_uma, hot, b, o, result, max_rows, c);
}
}  // namespace nemochonk
