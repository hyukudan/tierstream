#pragma once
#include "nemochonk_common.hpp"

namespace nemochonk::strix_ep2 {
using tierstream::moe::Rank;
using nemochonk::GiB;
using nemochonk::layers;
using nemochonk::moe_blocks;
using nemochonk::top_k;
using nemochonk::unit_bytes;
constexpr uint32_t world = 2, expert_count = experts / world;
constexpr uint32_t keys = layers * expert_count;

// d describes only this rank's slice, numbered locally from zero. hot is a
// permutation of layer * 256 + local expert, hottest first. Pass the available
// UMA after reserving trunk, KV, workspace, other engine allocations.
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
  c.uma_cap = 112 * GiB;
  return tierstream::moe::plan_uma_ep(d, max_rows, free_uma, hot, r, result, c);
}
}  // namespace nemochonk::strix_ep2
