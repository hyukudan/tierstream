#pragma once
#include "tierstream/recipes/moe_tiers.hpp"

namespace nemochonk {
using tierstream::moe::GiB;
using tierstream::moe::capped;
constexpr uint64_t unit_bytes = 11698176;

constexpr uint32_t moe_blocks = 37, layers = moe_blocks, top_k = 10, experts = 512, keys = layers * experts;

struct Limits : tierstream::moe::MoeTierConfig {
  Limits() {
    layers = nemochonk::layers;
    experts = nemochonk::experts;
    top_k = nemochonk::top_k;
    unit_bytes = nemochonk::unit_bytes;
    host_spare_units = 80;
    host_reserve = TS_BUDGET_AUTO;
    weights.resize(layers);
    for (unsigned l = 0; l < layers; ++l)
      weights[l] = l < 2 ? 165 : l < 10 ? 130 : l < 32 ? 100 : l == 36 ? 170 : 115;
  }
  uint32_t uma_landings = 0;
};

inline ts_status assign(const std::vector<uint32_t>& hot, const std::vector<uint32_t>& weights,
                        size_t resident, size_t pinned, std::vector<uint8_t>& tiers) {
  return tierstream::moe::apportion(std::vector<uint32_t>(layers, experts), hot, weights, resident, pinned, tiers);
}

inline ts_status prepare(const ts_desc* d, const std::vector<uint32_t>& hot, uint32_t rows,
                         ts_budget& b, ts_options& o, ts_plan** result, std::vector<uint8_t>& tiers) {
  return tierstream::moe::prepare(d, Limits{}, hot, rows, b, o, result, tiers);
}
}  // namespace nemochonk
