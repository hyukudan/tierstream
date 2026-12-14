// DeepSeek-V4.1-Flash-1214 / 1017, single-row decode. See ds41_rtx6000.md.
#pragma once
#include <algorithm>
#include <vector>
#include "tierstream/ts.h"

namespace ds41 {
constexpr uint64_t GiB = 1ull << 30;

// Pass free budgets AFTER engine allocations. The expert-only descriptor has
// no fixed allocations. hot is a permutation of global keys, hottest first.
inline ts_status plan(const ts_desc* d, uint64_t free_device, uint64_t free_host,
                      const std::vector<uint32_t>& hot, ts_budget& b, ts_options& o, ts_plan** result) {
  constexpr uint32_t layers = 40, experts = 384, keys = layers * experts;
  if (!result) return TS_E_INVALID;
  *result = nullptr;
  if (!d || ts_desc_n_layers(d) != layers || hot.size() != keys) return TS_E_INVALID;
  const uint64_t bytes = ts_desc_unit_bytes(d, 0);
  if (!bytes || bytes > GiB) return TS_E_INVALID;
  for (int l = 0; l < int(layers); ++l)
    if (ts_desc_layer_units(d, l) != experts || ts_desc_unit_bytes(d, l) != bytes) return TS_E_INVALID;
  std::vector<uint8_t> tiers(keys, 255);
  for (uint32_t k : hot) {
    if (k >= keys || tiers[k] != 255) return TS_E_INVALID;
    tiers[k] = TS_TIER_DISK;
  }
  if (free_device <= 2 * GiB || free_host <= 20 * GiB) return TS_E_CAPACITY;
  ts_budget_defaults(&b);
  b.device_bytes = std::min(free_device, 78 * GiB);
  b.margin_gib = 2;
  b.margin_fraction = 0;
  b.host_pinned_bytes = std::min(free_host - 20 * GiB, 24 * GiB);
  b.tier_mode = TS_TIER_MODE_EXCLUSIVE;
  b.dynamic_slots_per_layer = 2;
  b.host_spare_units = 80;
  b.ring_slots = 13;
  ts_options_defaults(&o);
  o.backend = TS_BACKEND_CUDA;
  o.device = 0;
  o.forward_mode = TS_FORWARD_DEVICE_GATED;
  o.pin_planned = 0;
  o.fill_residents = 1;
  o.direct_io = 1;
  o.dg_max_ids = 6;
  o.dg_disk_tier = 1;
  o.dg_disk_queue = 4;
  o.dg_disk_staging = 8;

  ts_budget_in in;
  ts_budget_in_defaults(&in);
  in.keys = keys;
  in.slot_bytes = in.unit_bytes = (bytes + 4095) / 4096 * 4096;
  in.arena_spares = layers * b.dynamic_slots_per_layer + b.ring_slots;
  in.host_spares = b.host_spare_units;
  in.vram_total_bytes = b.device_bytes;
  // Reserve the device slot table and control words above the general margin.
  in.vram_margin_bytes = 2 * GiB + (1ull << 20);
  in.ram_total_bytes = b.host_pinned_bytes;
  in.load_staging_bytes = GiB / 4;  // four default 64 MiB startup buffers
  ts_status st = ts_budget_in_dg_library(&in, d, &o);
  if (st != TS_OK) return st;
  ts_budget_out out{};
  out.struct_size = sizeof out;
  st = ts_budget_plan(&in, &out);
  if (st != TS_OK) return st;
  for (size_t i = 0; i < out.resident + out.pinned; ++i)
    tiers[hot[i]] = uint8_t(i < out.resident ? TS_TIER_RESIDENT : TS_TIER_PINNED);
  return ts_plan_from_tiers(d, &b, tiers.data(), tiers.size(), result);
}
}  // namespace ds41
