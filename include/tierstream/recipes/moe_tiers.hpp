#pragma once
#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>
#include "tierstream/ts.h"

namespace tierstream::moe {
constexpr uint64_t GiB = 1ull << 30;

namespace detail {
uint32_t top_k(const ts_desc*, int);
void set_fixed(ts_plan*, std::vector<uint32_t>);
}

struct MoeTierConfig {
  uint64_t vram_total_bytes = 0, ram_total_bytes = 0;
  uint64_t max_pinned_bytes = TS_BUDGET_AUTO;
  uint64_t vram_margin_bytes = 2 * GiB, ram_margin_bytes = 0;
  std::vector<uint32_t> weights;  // empty = global order
  // Zero geometry fields infer from the rank-local descriptor. experts is global.
  uint32_t layers = 0, experts = 0, top_k = 0;
  uint64_t unit_bytes = 0;
  uint32_t rank = 0, world = 1;
  uint64_t uma_cap = 0, deferred_bytes = 0, host_reserve = 0;
  uint32_t host_spare_units = 64, landings = 0;
  // Legacy UMA callers reserve space now and enable landing reads after planning.
  bool reserve_only = false;
  // Fixed device residents, independent of the evictable PINNED host tier.
  // Specify a prefix of hot OR explicit rank-local flat keys.
  uint32_t pin_planned = 0;
  std::vector<uint32_t> fixed_ids;
  // Pass ResidencySeed::order(). Disregard static weights and keep the global
  // device+host prefix intact. Device bounds include fixed keys.
  bool skew_aware = false;
  uint32_t min_per_layer = 0, max_per_layer = UINT32_MAX;
  uint32_t inclusive_blocks = 0;  // exclusive RAM unless explicitly shared
};

struct Rank {
  uint32_t expert_first, expert_count;
  ts_budget budget;
  ts_options options;
};

inline uint64_t capped(uint64_t available, uint64_t total) {
  return total ? std::min(available, total) : available;
}

// Highest averages, independently for device and host. Ties favor lower layers.
inline ts_status apportion(const std::vector<uint32_t>& units, const std::vector<uint32_t>& hot,
                           const std::vector<uint32_t>& weights, size_t resident, size_t pinned,
                           std::vector<uint8_t>& tiers, const std::vector<uint32_t>& fixed = {}) {
  const size_t layers = units.size();
  if (!layers || hot.size() > UINT32_MAX || resident > hot.size() || pinned > hot.size() - resident ||
      std::accumulate(units.begin(), units.end(), uint64_t{}) != hot.size() ||
      (!weights.empty() && (weights.size() != layers ||
       std::find(weights.begin(), weights.end(), 0u) != weights.end()))) return TS_E_INVALID;
  if (fixed.size() > resident) return TS_E_CAPACITY;
  tiers.assign(hot.size(), TS_TIER_DISK);
  for (auto k : fixed) {
    if (k >= hot.size() || tiers[k] == TS_TIER_RESIDENT) return TS_E_INVALID;
    tiers[k] = TS_TIER_RESIDENT;
  }
  std::vector<uint32_t> ends(layers);
  std::partial_sum(units.begin(), units.end(), ends.begin());
  const size_t groups = weights.empty() ? 1 : layers;
  std::vector<std::vector<uint32_t>> ranked(groups);
  std::vector<uint8_t> seen(hot.size());
  for (auto k : hot) {
    if (k >= hot.size() || seen[k]++) return TS_E_INVALID;
    if (tiers[k] == TS_TIER_RESIDENT) continue;
    const size_t l = weights.empty() ? 0u : static_cast<size_t>(std::upper_bound(ends.begin(), ends.end(), k) - ends.begin());
    ranked[l].push_back(k);
  }
  std::vector<size_t> used(groups);
  auto fill = [&](size_t count, uint8_t tier) {
    std::vector<uint64_t> quota(groups);
    for (size_t i = 0; i < count; ++i) {
      size_t best = groups;
      for (size_t l = 0; l < groups; ++l) {
        if (used[l] == ranked[l].size()) continue;
        if (best == groups || weights[l] * (quota[best] + 1) > weights[best] * (quota[l] + 1))
          best = l;
      }
      ++quota[best];
      tiers[ranked[best][used[best]++]] = tier;
    }
  };
  fill(resident - fixed.size(), TS_TIER_RESIDENT);
  fill(pinned, TS_TIER_PINNED);
  return TS_OK;
}

inline ts_status prepare(const ts_desc* d, const MoeTierConfig& c, const std::vector<uint32_t>& hot,
                         uint32_t rows, ts_budget& b, ts_options& o, ts_plan** result,
                         std::vector<uint8_t>& tiers) {
  if (!result) return TS_E_INVALID;
  *result = nullptr;
  const int layers = ts_desc_n_layers(d);
  if (!d || layers <= 0 || !rows || !c.world || c.rank >= c.world || c.experts % c.world ||
      (c.layers && c.layers != uint32_t(layers)) || hot.empty() || hot.size() > INT32_MAX ||
      ts_desc_total_units(d) != int64_t(hot.size()) || (c.pin_planned && !c.fixed_ids.empty()) ||
      c.pin_planned > hot.size() || c.landings > 4096) return TS_E_INVALID;
  const auto bytes = ts_desc_unit_bytes(d, 0);
  if (!bytes || bytes > GiB || (c.unit_bytes && bytes != c.unit_bytes)) return TS_E_INVALID;
  uint32_t top = 0;
  for (int l = 0; l < layers; ++l) {
    const auto n = ts_desc_layer_units(d, l);
    if (n <= 0 || (c.experts && uint32_t(n) != c.experts / c.world) ||
        (c.world > 1 && n != ts_desc_layer_units(d, 0)) || ts_desc_unit_bytes(d, l) != bytes)
      return TS_E_INVALID;
    top = std::max(top, detail::top_k(d, l));
  }
  if (!top || (c.top_k && c.top_k != top) || rows > TS_DG_MAX_IDS / top) return TS_E_INVALID;
  tiers.assign(hot.size(), 255);
  for (auto k : hot) {
    if (k >= hot.size() || tiers[k] != 255) return TS_E_INVALID;
    tiers[k] = TS_TIER_DISK;
  }
  ts_budget_defaults(&b);
  b.margin_gib = double(c.vram_margin_bytes) / GiB;
  b.margin_fraction = 0;
  b.dynamic_slots_per_layer = 2;
  b.ring_slots = 2 * top * rows + 1;
  ts_options_defaults(&o);
  o.device = 0;
  o.forward_mode = TS_FORWARD_DEVICE_GATED;
  o.pin_planned = c.pin_planned || !c.fixed_ids.empty();
  o.fill_residents = 1;
  o.direct_io = 1;
  o.dg_max_ids = top * rows;
  o.dg_disk_tier = 1;
  if (!c.reserve_only) o.dg_landing_blocks = c.landings;
  return TS_OK;
}

namespace detail {
inline ts_status finish(const ts_desc* d, const MoeTierConfig& c, const std::vector<uint32_t>& hot,
                        size_t resident, size_t pinned, ts_budget& b, ts_plan** result,
                        std::vector<uint8_t>& tiers) {
  std::vector<uint32_t> units;
  for (int i = 0; i < ts_desc_n_layers(d); ++i) units.push_back(uint32_t(ts_desc_layer_units(d, i)));
  auto fixed = c.fixed_ids;
  if (c.pin_planned) fixed.assign(hot.begin(), hot.begin() + c.pin_planned);
  auto st = apportion(units, hot, c.skew_aware ? std::vector<uint32_t>{} : c.weights,
                      resident, pinned, tiers, fixed);
  if (st == TS_OK && c.skew_aware && (c.min_per_layer || c.max_per_layer != UINT32_MAX)) {
    // Repartition only the selected prefix. Reserve each floor first, then
    // fill in global rank order up to each ceiling. Never spill a hot key.
    if (c.min_per_layer > c.max_per_layer) return TS_E_INVALID;
    std::vector<uint32_t> layer, used(units.size());
    for (uint32_t l = 0; l < units.size(); ++l) layer.insert(layer.end(), units[l], l);
    for (auto& tier : tiers)
      if (tier == TS_TIER_RESIDENT) tier = TS_TIER_PINNED;
    for (auto k : fixed) {
      if (++used[layer[k]] > c.max_per_layer) return TS_E_CAPACITY;
      tiers[k] = TS_TIER_RESIDENT;
    }
    size_t left = resident - fixed.size();
    for (auto limit : {c.min_per_layer, c.max_per_layer}) {
      for (auto k : hot) {
        if (!left) break;
        if (tiers[k] != TS_TIER_PINNED || used[layer[k]] >= limit) continue;
        ++used[layer[k]];
        tiers[k] = TS_TIER_RESIDENT;
        --left;
      }
    }
    if (left || *std::min_element(used.begin(), used.end()) < c.min_per_layer) return TS_E_CAPACITY;
  }
  if (st != TS_OK) return st;
  st = ts_plan_from_tiers(d, &b, tiers.data(), tiers.size(), result);
  if (st == TS_OK && !fixed.empty()) set_fixed(*result, std::move(fixed));
  return st;
}

}  // namespace detail

inline ts_status plan_discrete(const ts_desc* d, uint64_t free_device, uint64_t free_host,
                      const std::vector<uint32_t>& hot, ts_budget& b, ts_options& o, ts_plan** result,
                      uint32_t max_rows = 1, const ts_devprof* profile = nullptr, const MoeTierConfig& limits = {}) {
  std::vector<uint8_t> tiers;
  ts_status st = prepare(d, limits, hot, max_rows, b, o, result, tiers);
  if (st != TS_OK) return st;
  b.device_bytes = capped(free_device, limits.vram_total_bytes);
  if (b.device_bytes <= limits.deferred_bytes) return TS_E_CAPACITY;
  b.device_bytes -= limits.deferred_bytes;
  if (b.device_bytes <= limits.vram_margin_bytes ||
      b.device_bytes - limits.vram_margin_bytes <= (1ull << 20)) return TS_E_CAPACITY;
  b.margin_gib = double(limits.vram_margin_bytes) / GiB;
  uint64_t ram = capped(free_host, limits.ram_total_bytes);
  uint64_t cap = limits.max_pinned_bytes;
  if (cap == TS_BUDGET_AUTO && profile) {
    st = ts_devprof_limit(profile, "max_pinned_bytes", &cap);
    if (st != TS_OK) return st;
  }
  if (ram <= limits.host_reserve) return TS_E_CAPACITY;
  ram -= limits.host_reserve;
  if (ram <= limits.ram_margin_bytes || !cap) return TS_E_CAPACITY;
  b.host_pinned_bytes = std::min(ram - limits.ram_margin_bytes, cap);
  b.tier_mode = TS_TIER_MODE_EXCLUSIVE;
  b.host_spare_units = limits.host_spare_units;
  o.policy = TS_POLICY_SCORED;
  o.score_hysteresis = 1;
  o.dg_bank_keep = 2;
  o.dg_inclusive_blocks = std::min(limits.inclusive_blocks, b.host_spare_units ? b.host_spare_units - 1 : 0u);
  o.backend = TS_BACKEND_CUDA;
  o.dg_disk_queue = TS_DG_DISK_QUEUE_AUTO;
  o.dg_disk_staging = 0;

  const uint64_t bytes = ts_desc_unit_bytes(d, 0);
  ts_budget_in in;
  ts_budget_in_defaults(&in);
  in.keys = uint32_t(hot.size());
  in.slot_bytes = in.unit_bytes = (bytes + 4095) / 4096 * 4096;
  in.arena_spares = uint32_t(ts_desc_n_layers(d)) * b.dynamic_slots_per_layer + b.ring_slots;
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
  return detail::finish(d, limits, hot, out.resident, out.pinned, b, result, tiers);
}

inline ts_status plan_uma(const ts_desc* d, uint64_t free_uma, const std::vector<uint32_t>& hot,
                            ts_budget& b, ts_options& o, ts_plan** result, uint32_t max_rows = 1,
                            const MoeTierConfig& limits = {}) {
  std::vector<uint8_t> tiers;
  const ts_status st = prepare(d, limits, hot, max_rows, b, o, result, tiers);
  if (st != TS_OK) return st;
  free_uma = capped(free_uma, limits.uma_cap);
  if (free_uma <= limits.deferred_bytes) return TS_E_CAPACITY;
  free_uma -= limits.deferred_bytes;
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
  if (limits.world == 1) o.score_hysteresis = 1;
  else o.dg_disk_staging = 8;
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
  const uint64_t landings = limits.landings;
  const uint64_t spares = uint64_t(ts_desc_n_layers(d)) * b.dynamic_slots_per_layer + b.ring_slots;
  // EP historically includes reset and landing slots inside its margin.
  uint64_t reserve = limits.vram_margin_bytes;
  if (limits.world > 1) {
    const auto inside = (1 + landings) * stride + (GiB >> 10);
    if (inside > reserve) return TS_E_CAPACITY;
    b.margin_gib = double(reserve - inside) / GiB;
  } else {
    const auto align = std::max<uint64_t>(in.dg_source_align, 4096);
    const auto cover = ((stride + 2 * align + align - 1) / align) * align;
    const auto bounce = std::max<uint64_t>(4 * align, std::min<uint64_t>(uint64_t(16) << 20, cover));
    const auto buffers = (1 + landings) * stride +
        (1 + in.dg_disk_queue + landings) * bounce + (GiB >> 10);
    if (b.device_bytes - reserve <= buffers) return TS_E_CAPACITY;
    reserve += buffers;
  }
  const auto slots = (b.device_bytes - reserve) / stride;
  if (slots < spares || (slots == spares && limits.world == 1)) return TS_E_CAPACITY;
  return detail::finish(d, limits, hot, std::min<uint64_t>(hot.size() - 1, slots - spares), 0, b, result, tiers);
}

inline ts_status plan_uma_ep(const ts_desc* d, uint32_t rows, uint64_t free_uma,
                             const std::vector<uint32_t>& hot, Rank& r, ts_plan** result,
                             const MoeTierConfig& c) {
  auto st = plan_uma(d, free_uma, hot, r.budget, r.options, result, rows, c);
  if (st == TS_OK) {
    r.expert_count = uint32_t(ts_desc_layer_units(d, 0));
    r.expert_first = c.rank * r.expert_count;
  }
  return st;
}
}  // namespace tierstream::moe
