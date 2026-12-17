#pragma once
#include <algorithm>
#include <vector>
#include "tierstream/ts.h"

namespace ds41 {
constexpr uint64_t GiB = 1ull << 30;

constexpr uint32_t layers = 40, experts = 384, keys = layers * experts;

inline ts_status prepare(const ts_desc* d, const std::vector<uint32_t>& hot, uint32_t max_rows,
                         ts_budget& b, ts_options& o, ts_plan** result, std::vector<uint8_t>& tiers) {
  if (!result) return TS_E_INVALID;
  *result = nullptr;
  if (!max_rows || max_rows > TS_DG_MAX_IDS / 6 || !d ||
      ts_desc_n_layers(d) != layers || hot.size() != keys) return TS_E_INVALID;
  const uint64_t bytes = ts_desc_unit_bytes(d, 0);
  if (!bytes || bytes > GiB) return TS_E_INVALID;
  for (int l = 0; l < int(layers); ++l)
    if (ts_desc_layer_units(d, l) != experts || ts_desc_unit_bytes(d, l) != bytes) return TS_E_INVALID;
  tiers.assign(keys, 255);
  for (uint32_t k : hot) {
    if (k >= keys || tiers[k] != 255) return TS_E_INVALID;
    tiers[k] = TS_TIER_DISK;
  }
  ts_budget_defaults(&b);
  b.margin_gib = 2;
  b.margin_fraction = 0;
  b.dynamic_slots_per_layer = 2;
  b.ring_slots = 12 * max_rows + 1;
  ts_options_defaults(&o);
  o.device = 0;
  o.forward_mode = TS_FORWARD_DEVICE_GATED;
  o.pin_planned = 0;
  o.fill_residents = 1;
  o.direct_io = 1;
  o.dg_max_ids = 6 * max_rows;
  o.dg_disk_tier = 1;
  return TS_OK;
}
}  // namespace ds41
