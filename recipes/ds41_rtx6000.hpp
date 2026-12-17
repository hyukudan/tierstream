// DeepSeek-V4.1-Flash-1214 / 1017. See ds41_rtx6000.md.
#pragma once
#include "ds41_common.hpp"

namespace ds41 {
// Pass free budgets AFTER engine allocations. The expert-only descriptor has
// no fixed allocations. hot is a permutation of global keys, hottest first.
inline ts_status plan(const ts_desc* d, uint64_t free_device, uint64_t free_host,
                      const std::vector<uint32_t>& hot, ts_budget& b, ts_options& o, ts_plan** result,
                      uint32_t max_rows = 1, const ts_devprof* profile = nullptr, const Limits& limits = {}) {
  std::vector<uint8_t> tiers;
  ts_status st = prepare(d, hot, max_rows, b, o, result, tiers);
  if (st != TS_OK) return st;
  b.device_bytes = capped(free_device, limits.vram_total_bytes);
  if (b.device_bytes <= limits.vram_margin_bytes ||
      b.device_bytes - limits.vram_margin_bytes <= (1ull << 20)) return TS_E_CAPACITY;
  b.margin_gib = double(limits.vram_margin_bytes) / GiB;
  uint64_t ram = capped(free_host, limits.ram_total_bytes);
  uint64_t cap = limits.max_pinned_bytes;
  if (cap == TS_BUDGET_AUTO) {
    if (profile) {
      st = ts_devprof_limit(profile, "max_pinned_bytes", &cap);
      if (st != TS_OK) return st;
    }
    if (!limits.ram_total_bytes) {
      const uint64_t reserve = (free_host >= 128 * GiB ? 18 : 20) * GiB;
      if (free_host <= reserve) return TS_E_CAPACITY;
      ram -= reserve;
    }
  }
  if (ram <= limits.ram_margin_bytes || !cap) return TS_E_CAPACITY;
  b.host_pinned_bytes = std::min(ram - limits.ram_margin_bytes, cap);
  b.tier_mode = TS_TIER_MODE_EXCLUSIVE;
  b.host_spare_units = 80;
  o.policy = TS_POLICY_SCORED;
  o.score_hysteresis = 1;
  o.dg_bank_keep = 2;
  o.dg_inclusive_blocks = b.host_spare_units - 1;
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
  in.vram_margin_bytes = limits.vram_margin_bytes + (1ull << 20);
  in.ram_total_bytes = b.host_pinned_bytes;
  in.max_pinned_bytes = cap;
  in.load_staging_bytes = std::max(GiB / 4, 4 * in.unit_bytes);  // four default 64 MiB startup buffers
  st = ts_budget_in_dg_library(&in, d, &o);
  if (st != TS_OK) return st;
  ts_budget_out out{};
  out.struct_size = sizeof out;
  st = ts_budget_plan(&in, &out);
  if (st != TS_OK) return st;
  st = assign(hot, limits.weights, out.resident, out.pinned, tiers);
  if (st != TS_OK) return st;
  return ts_plan_from_tiers(d, &b, tiers.data(), tiers.size(), result);
}
}  // namespace ds41
