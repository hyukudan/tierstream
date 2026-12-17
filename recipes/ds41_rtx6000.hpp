// DeepSeek-V4.1-Flash-1214 / 1017. See ds41_rtx6000.md.
#pragma once
#include "ds41_common.hpp"

namespace ds41 {
// Pass free budgets AFTER engine allocations. The expert-only descriptor has
// no fixed allocations. hot is a permutation of global keys, hottest first.
inline ts_status plan(const ts_desc* d, uint64_t free_device, uint64_t free_host,
                      const std::vector<uint32_t>& hot, ts_budget& b, ts_options& o, ts_plan** result,
                      uint32_t max_rows = 1, const ts_devprof* profile = nullptr) {
  std::vector<uint8_t> tiers;
  ts_status st = prepare(d, hot, max_rows, b, o, result, tiers);
  if (st != TS_OK) return st;
  if (free_device <= 2 * GiB || free_host <= 20 * GiB) return TS_E_CAPACITY;
  uint64_t cap = 68 * GiB;  // profiles/rtx-pro-6000-blackwell.json
  if (profile) {
    st = ts_devprof_limit(profile, "max_pinned_bytes", &cap);
    if (st != TS_OK) return st;
  }
  b.device_bytes = std::min(free_device, 78 * GiB);
  b.host_pinned_bytes = std::min({free_host - 20 * GiB, cap, 68 * GiB});
  b.tier_mode = TS_TIER_MODE_EXCLUSIVE;
  b.host_spare_units = 80;
  o.backend = TS_BACKEND_CUDA;
  o.dg_disk_queue = TS_DG_DISK_QUEUE_AUTO;
  o.dg_disk_staging = 8;

  const uint64_t bytes = ts_desc_unit_bytes(d, 0);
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
  st = ts_budget_in_dg_library(&in, d, &o);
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
