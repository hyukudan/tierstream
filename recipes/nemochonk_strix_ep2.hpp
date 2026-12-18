// Native MXFP4, one HIP device per node. Requires HIP device-gated support.
#pragma once

#include "nemochonk_common.hpp"

namespace nemochonk::strix_ep2 {
using nemochonk::GiB;
using nemochonk::layers;
using nemochonk::moe_blocks;
using nemochonk::top_k;
using nemochonk::unit_bytes;
constexpr uint32_t world = 2, expert_count = experts / world;
constexpr uint32_t keys = layers * expert_count;

struct Rank {
  uint32_t expert_first, expert_count;
  ts_budget budget;
  ts_options options;
};

// d describes only this rank's slice, numbered locally from zero. hot is a
// permutation of layer * 256 + local expert, hottest first. Pass the available
// UMA after reserving trunk, KV, workspace, other engine allocations.
inline ts_status plan(const ts_desc* d, uint32_t rank, uint32_t max_rows, uint64_t free_uma,
                      const std::vector<uint32_t>& hot, Rank& r, ts_plan** result) {
  if (!result) return TS_E_INVALID;
  *result = nullptr;
  if (!d || rank >= world || !max_rows || max_rows > TS_DG_MAX_IDS / top_k ||
      ts_desc_n_layers(d) != layers || hot.size() != keys) return TS_E_INVALID;
  for (int l = 0; l < int(layers); ++l)
    if (ts_desc_layer_units(d, l) != expert_count || ts_desc_unit_bytes(d, l) != unit_bytes)
      return TS_E_INVALID;

  r.expert_first = rank * expert_count;
  r.expert_count = expert_count;
  auto& b = r.budget;
  ts_budget_defaults(&b);
  b.device_bytes = std::min(free_uma, 112 * GiB);
  // The 2 GiB reserve below includes reset, readers and controls. Leave
  // room inside that reserve for dg_layout to charge them at open.
  b.margin_gib = 2 - double(unit_bytes + (1 << 20)) / GiB;
  b.margin_fraction = 0;
  b.host_pinned_bytes = 0;
  b.tier_mode = TS_TIER_MODE_INCLUSIVE;
  b.dynamic_slots_per_layer = 2;
  b.ring_slots = 2 * top_k * max_rows + 1;

  auto& o = r.options;
  ts_options_defaults(&o);
  o.backend = TS_BACKEND_HIP;
  o.device = 0;
  o.forward_mode = TS_FORWARD_DEVICE_GATED;
  o.policy = TS_POLICY_SCORED;
  o.pin_planned = 0;
  o.fill_residents = 1;
  o.direct_io = 1;
  o.dg_max_ids = top_k * max_rows;
  o.dg_disk_tier = 1;
  o.dg_disk_prefetch = 1;
  o.dg_disk_queue = 8;
  o.dg_disk_staging = 8;

  // One shared ring for the uniform unit size. Keep the 2 GiB margin
  // outside all expert slots for control, staging and reader overhead.
  const uint64_t reserved = 2 * GiB + (layers * b.dynamic_slots_per_layer + b.ring_slots) * unit_bytes;
  if (b.device_bytes <= reserved) return TS_E_CAPACITY;
  // The device-gated layout requires a non-resident unit for dynamic placement.
  const uint64_t resident = std::min<uint64_t>(keys - 1, (b.device_bytes - reserved) / unit_bytes);
  std::vector<uint8_t> tiers(keys, 255);
  for (size_t i = 0; i < keys; ++i) {
    const auto k = hot[i];
    if (k >= keys || tiers[k] != 255) return TS_E_INVALID;
    tiers[k] = uint8_t(i < resident ? TS_TIER_RESIDENT : TS_TIER_DISK);
  }
  return ts_plan_from_tiers(d, &b, tiers.data(), tiers.size(), result);
}
}  // namespace nemochonk::strix_ep2
