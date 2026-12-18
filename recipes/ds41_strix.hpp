// One Strix Halo 395. Pass free UMA after the engine, KV, workspace and Engram allocations.
#pragma once
#include "ds41_common.hpp"

namespace ds41 {
inline ts_status plan_strix(const ts_desc* d, uint64_t free_uma, const std::vector<uint32_t>& hot,
                            ts_budget& b, ts_options& o, ts_plan** result, uint32_t max_rows = 1, const Limits& limits = {}) {
  std::vector<uint8_t> tiers;
  const ts_status st = prepare(d, hot, max_rows, b, o, result, tiers);
  if (st != TS_OK) return st;
  const uint64_t pool = capped(capped(free_uma, limits.vram_total_bytes), limits.ram_total_bytes);
  const uint64_t host_margin = limits.ram_margin_bytes;
  if (pool <= host_margin || pool - host_margin <= limits.vram_margin_bytes) return TS_E_CAPACITY;
  b.device_bytes = pool - host_margin;
  b.margin_gib = double(limits.vram_margin_bytes) / GiB;
  b.host_pinned_bytes = 0;
  b.host_spare_units = 0;
  b.tier_mode = TS_TIER_MODE_INCLUSIVE;
  o.backend = TS_BACKEND_HIP;
  o.policy = TS_POLICY_SCORED;
  o.score_hysteresis = 1;
  o.dg_disk_prefetch = 1;
  o.dg_disk_queue = 8;

  const uint64_t stride = (ts_desc_unit_bytes(d, 0) + 4095) / 4096 * 4096;
  // UMA uses no pinned expert homes. The mapped control area and reset
  // staging still count against an explicit pinned cap.
  ts_budget_in in;
  ts_budget_in_defaults(&in);
  in.unit_bytes = stride;
  in.max_pinned_bytes = limits.max_pinned_bytes;
  auto status = ts_budget_in_dg_library(&in, d, &o);
  if (status != TS_OK) return status;
  ts_budget_out out{};
  out.struct_size = sizeof out;
  status = ts_budget_plan(&in, &out);
  if (status != TS_OK) return status;
  // Allow the decode caller to enable up to five landing slots after
  // planning. Include reset, private four-sector readers, table and controls.
  constexpr uint64_t landings = 5;
  const uint64_t buffers = (1 + landings) * stride +
      (1 + in.dg_disk_queue + landings) * 4 * in.dg_source_align + (GiB >> 10);
  if (b.device_bytes - limits.vram_margin_bytes <= buffers) return TS_E_CAPACITY;
  const uint64_t reserve = limits.vram_margin_bytes + buffers;
  const uint64_t spares = layers * b.dynamic_slots_per_layer + b.ring_slots;
  if ((b.device_bytes - reserve) / stride <= spares) return TS_E_CAPACITY;
  const uint64_t n = std::min<uint64_t>(keys - 1, (b.device_bytes - reserve) / stride - spares);
  if (assign(hot, limits.weights, n, 0, tiers) != TS_OK) return TS_E_INVALID;
  return ts_plan_from_tiers(d, &b, tiers.data(), tiers.size(), result);
}
}  // namespace ds41
