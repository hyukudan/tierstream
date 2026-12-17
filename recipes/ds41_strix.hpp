// One Strix Halo 395. Pass free UMA after the engine, KV, workspace and Engram allocations.
#pragma once
#include "ds41_common.hpp"

namespace ds41 {
inline ts_status plan_strix(const ts_desc* d, uint64_t free_uma, const std::vector<uint32_t>& hot,
                            ts_budget& b, ts_options& o, ts_plan** result, uint32_t max_rows = 1) {
  std::vector<uint8_t> tiers;
  const ts_status st = prepare(d, hot, max_rows, b, o, result, tiers);
  if (st != TS_OK) return st;
  // profiles/strix-halo-395.json: 120 GiB ceiling, 8 GiB host floor, 2 GiB device margin.
  const uint64_t pool = std::min(free_uma, 120 * GiB);
  if (pool <= 10 * GiB) return TS_E_CAPACITY;
  b.device_bytes = pool - 8 * GiB;
  b.host_pinned_bytes = 0;
  b.host_spare_units = 0;
  b.tier_mode = TS_TIER_MODE_INCLUSIVE;
  o.backend = TS_BACKEND_HIP;
  o.policy = TS_POLICY_SCORED;
  o.dg_disk_prefetch = 1;
  o.dg_disk_queue = 8;

  const uint64_t stride = (ts_desc_unit_bytes(d, 0) + 4095) / 4096 * 4096;
  // One reset buffer, nine reader buffers (at most 16 MiB each for 4 KiB sources), table and control words.
  const uint64_t reserve = 2 * GiB + stride + (9 * 16 + 1) * (GiB / 1024);
  const uint64_t spares = layers * b.dynamic_slots_per_layer + b.ring_slots;
  if (b.device_bytes <= reserve + spares * stride) return TS_E_CAPACITY;
  const uint64_t n = std::min<uint64_t>(keys - 1, (b.device_bytes - reserve) / stride - spares);
  for (size_t i = 0; i < n; ++i) tiers[hot[i]] = TS_TIER_RESIDENT;
  return ts_plan_from_tiers(d, &b, tiers.data(), tiers.size(), result);
}
}  // namespace ds41
