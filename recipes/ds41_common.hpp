#pragma once
#include "tierstream/recipes/moe_tiers.hpp"

namespace ds41 {
using tierstream::moe::GiB;
using tierstream::moe::capped;
constexpr uint32_t layers = 40, experts = 384, keys = layers * experts;

struct Limits : tierstream::moe::MoeTierConfig {
  Limits() {
    layers = ds41::layers;
    experts = ds41::experts;
    top_k = 6;
    host_spare_units = 80;
    host_reserve = TS_BUDGET_AUTO;
    weights.resize(layers);
    for (unsigned l = 0; l < layers; ++l)
      weights[l] = l < 2 ? 165 : l < 15 ? 130 : l < 38 ? 100 : 115;
  }
  uint32_t uma_landings = 5;
};

inline ts_status assign(const std::vector<uint32_t>& hot, const std::vector<uint32_t>& weights,
                        size_t resident, size_t pinned, std::vector<uint8_t>& tiers) {
  return tierstream::moe::apportion(std::vector<uint32_t>(layers, experts), hot, weights, resident, pinned, tiers);
}

inline ts_status prepare(const ts_desc* d, const std::vector<uint32_t>& hot, uint32_t rows,
                         ts_budget& b, ts_options& o, ts_plan** result, std::vector<uint8_t>& tiers) {
  return tierstream::moe::prepare(d, Limits{}, hot, rows, b, o, result, tiers);
}
}  // namespace ds41
