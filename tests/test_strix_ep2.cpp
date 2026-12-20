#include <numeric>
#include <string>

#include "../recipes/ds41_strix_ep2.hpp"
#include "../recipes/ds41_strix.hpp"
#include "dg_layout.hpp"
#include "check.hpp"

// Exercise actual open admission without creating a GPU context. Use the
// same synthetic free pool for both recipes and the benchmark's five hints.
static void check_uma(unsigned rank, unsigned units, const std::string& json) {
  ts_desc* d = nullptr;
  CHECK_OK(ts_desc_from_json(json.data(), json.size(), &d));
  if (!d) return;
  std::vector<uint32_t> hot(40 * units);
  std::iota(hot.begin(), hot.end(), 0u);
  ds41::strix_ep2::Rank r{};
  ts_plan* p = nullptr;
  const auto pool = 91 * ds41::GiB;
  if (units == 384) {
    CHECK_OK(ds41::plan_strix(d, pool, hot, r.budget, r.options, &p, 6));
  } else {
    CHECK_OK(ds41::strix_ep2::plan(d, rank, 6, pool, hot, r, &p));
  }
  if (p) {
    std::vector<uint8_t> tiers;
    for (auto k : hot) tiers.push_back(uint8_t(ts_plan_unit_tier(p, k / units, k % units)));
    const auto desc = ts::desc_from_json(ts::json_parse(json));
    const auto plan = ts::plan_from_tiers(desc, r.budget, tiers);
    r.options.dg_landing_blocks = 5;
    const auto layout = ts::dg_layout(desc, plan, r.options);
    // Compare with the pre-Wave-1 formulas at this same budget and row count.
    constexpr auto bytes = ds41::strix_ep2::unit_bytes;
    const auto old_buffers = units == 384 ? bytes + (145ull << 20) : 0;
    CHECK(layout.R >= (pool - 2 * ds41::GiB - old_buffers) / bytes - 80 - 73);
    CHECK(layout.R >= (units == 384 ? 4900u : 4916u + rank));
    CHECK(layout.L == 5 && layout.bounce_readers == 14 && layout.bounce_bytes == 16384);
    ts_plan_free(p);
  }
  ts_desc_free(d);
}

static std::string descriptor(unsigned units) {
  std::string json = R"({"schema":"strix-stream/desc-v1","engine":"ep2","order":"ranked","tiers":"pinned|disk","sources":[{"path":"experts.bin"}],"layers":[)";
  for (int l = 0; l < 40; ++l) {
    if (l) json += ",";
    json += R"({"index":)" + std::to_string(l) +
            R"(,"kind":"moe","n_units":)" + std::to_string(units) + R"(,"top_k":6,"parts":[{"format":"MXFP4","offset":0,"bytes":18800640,"stride":18800640}]})";
  }
  json += "]}";
  return json;
}

int main() {
  using namespace ds41::strix_ep2;
  static_assert(world == 2 && expert_count == 192);
  const auto json = descriptor(192);
  check_uma(0, 192, json);
  check_uma(1, 192, json);
  check_uma(0, 384, descriptor(384));
  ts_desc* d = nullptr;
  CHECK_OK(ts_desc_from_json(json.data(), json.size(), &d));
  if (!d) return 1;
  std::vector<uint32_t> hot(keys);
  std::iota(hot.rbegin(), hot.rend(), 0u);
  Rank r{};
  ts_plan* p = nullptr;
  for (unsigned rank : {0u, 1u}) {
    unsigned rows = rank ? 6 : 1;
    CHECK_OK(plan(d, rank, rows, 112 * GiB, hot, r, &p));
    if (!p) continue;
    CHECK(r.expert_first == rank * 192 && r.expert_count == 192);
    CHECK(r.options.backend == TS_BACKEND_HIP && r.options.policy == TS_POLICY_SCORED);
    CHECK(r.options.dg_disk_tier && r.options.dg_disk_prefetch);
    CHECK(r.options.dg_max_ids == 6 * rows && r.budget.ring_slots == 12 * rows + 1);
    CHECK(!r.budget.host_pinned_bytes && r.budget.tier_mode == TS_TIER_MODE_INCLUSIVE);
    ts_plan_totals t{};
    ts_plan_get_totals(p, &t);
    CHECK(t.n_resident >= (96 * GiB) / unit_bytes - 80 - (12 * rows + 1));
    CHECK(t.n_resident + t.n_disk == 7680 && !t.pinned_bytes);
    CHECK(t.resident_bytes + t.disk_bytes == 7680 * unit_bytes);
    static_assert(7680 * unit_bytes > 134 * GiB && 7680 * unit_bytes < 135 * GiB);
    CHECK(t.resident_bytes >= 90 * GiB && t.resident_bytes <= 95 * GiB);
    CHECK(t.n_resident * 100 >= 69 * keys && t.n_resident * 100 <= 71 * keys);
    CHECK(t.peak_device_bytes + t.margin_bytes <= r.budget.device_bytes);
    CHECK(ts_plan_unit_tier(p, 0, 0) == TS_TIER_DISK);
    CHECK(ts_plan_unit_tier(p, 39, 191) == TS_TIER_RESIDENT);
    ts_plan_free(p);
  }
  CHECK(plan(d, 2, 1, 112 * GiB, hot, r, &p) == TS_E_INVALID);
  CHECK(plan(d, 0, 43, 112 * GiB, hot, r, &p) == TS_E_INVALID);
  CHECK(plan(d, 0, 1, GiB, hot, r, &p) == TS_E_CAPACITY);
  ts_desc_free(d);
  return sstest::failures();
}
