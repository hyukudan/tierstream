#pragma once
#include "ds41_common.hpp"

namespace ds41::strix_ep2 {
using tierstream::moe::Rank;
using ds41::GiB;
using ds41::layers;
constexpr uint64_t unit_bytes = 18800640;
constexpr uint32_t world = 2, expert_count = experts / world;
constexpr uint32_t keys = layers * expert_count;

// d describes only this rank's slice, numbered locally from zero. hot is a
// permutation of layer * 192 + local expert, hottest first. Pass the available
// UMA after reserving trunk, KV, workspace, Engram and other engine allocations.
inline ts_status plan(const ts_desc* d, uint32_t rank, uint32_t max_rows, uint64_t free_uma,
                      const std::vector<uint32_t>& hot, Rank& r, ts_plan** result) {
  Limits c;
  c.weights.clear();
  c.world = world;
  c.rank = rank;
  c.unit_bytes = unit_bytes;
  if (!c.landings) {
    c.landings = c.uma_landings;
    c.reserve_only = true;
  }
  c.uma_cap = 98 * GiB;
  return tierstream::moe::plan_uma_ep(d, max_rows, free_uma, hot, r, result, c);
}
}  // namespace ds41::strix_ep2
