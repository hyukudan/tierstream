#pragma once
#include <algorithm>
#include <vector>
#include "tierstream/ts.h"

namespace nemochonk {
constexpr uint64_t unit_bytes = 11698176;
constexpr uint64_t GiB = 1ull << 30;

constexpr uint32_t moe_blocks = 37, layers = moe_blocks, top_k = 10, experts = 512, keys = layers * experts;

struct Limits {
  uint64_t vram_total_bytes = 0, ram_total_bytes = 0;
  uint64_t max_pinned_bytes = TS_BUDGET_AUTO;
  uint64_t vram_margin_bytes = 2 * GiB, ram_margin_bytes = 0;
  // Empty restores global ranking. Otherwise one positive relative weight per layer.
  std::vector<uint32_t> weights = [] {
    std::vector<uint32_t> w(layers);
    for (unsigned l = 0; l < layers; ++l)
      w[l] = l < 2 ? 165 : l < 10 ? 130 : l < 32 ? 100 : l == 36 ? 170 : 115;
    return w;
  }();
};

inline uint64_t capped(uint64_t available, uint64_t total) {
  return total ? std::min(available, total) : available;
}

// Apportion each tier independently by highest averages. Full layers leave
// the competition, and rank within a layer always follows the supplied prior.
inline ts_status assign(const std::vector<uint32_t>& hot, const std::vector<uint32_t>& weights,
                        size_t resident, size_t pinned, std::vector<uint8_t>& tiers) {
  if (resident > keys || pinned > keys - resident) return TS_E_INVALID;
  if (weights.empty()) {
    for (size_t i = 0; i < resident + pinned; ++i)
      tiers[hot[i]] = uint8_t(i < resident ? TS_TIER_RESIDENT : TS_TIER_PINNED);
    return TS_OK;
  }
  if (weights.size() != layers || std::find(weights.begin(), weights.end(), 0u) != weights.end())
    return TS_E_INVALID;
  std::vector<uint32_t> ranked[layers];
  for (auto k : hot) ranked[k / experts].push_back(k);
  uint32_t used[layers]{};
  auto fill = [&](size_t count, uint8_t tier) {
    uint32_t quota[layers]{};
    for (size_t i = 0; i < count; ++i) {
      unsigned best = layers;
      for (unsigned l = 0; l < layers; ++l)
        if (used[l] < experts && (best == layers ||
            uint64_t(weights[l]) * (quota[best] + 1) > uint64_t(weights[best]) * (quota[l] + 1)))
          best = l;
      ++quota[best];
      tiers[ranked[best][used[best]++]] = tier;
    }
  };
  fill(resident, TS_TIER_RESIDENT);
  fill(pinned, TS_TIER_PINNED);
  return TS_OK;
}

inline ts_status prepare(const ts_desc* d, const std::vector<uint32_t>& hot, uint32_t max_rows,
                         ts_budget& b, ts_options& o, ts_plan** result, std::vector<uint8_t>& tiers) {
  if (!result) return TS_E_INVALID;
  *result = nullptr;
  if (!max_rows || max_rows > TS_DG_MAX_IDS / top_k || !d ||
      ts_desc_n_layers(d) != layers || hot.size() != keys) return TS_E_INVALID;
  const uint64_t bytes = ts_desc_unit_bytes(d, 0);
  if (bytes != unit_bytes) return TS_E_INVALID;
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
  b.ring_slots = 2 * top_k * max_rows + 1;
  ts_options_defaults(&o);
  o.device = 0;
  o.forward_mode = TS_FORWARD_DEVICE_GATED;
  o.pin_planned = 0;
  o.fill_residents = 1;
  o.direct_io = 1;
  o.dg_max_ids = top_k * max_rows;
  o.dg_disk_tier = 1;
  return TS_OK;
}
}  // namespace nemochonk
