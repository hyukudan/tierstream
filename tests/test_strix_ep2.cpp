#include <numeric>
#include <string>

#include "../recipes/ds41_strix_ep2.hpp"
#include "check.hpp"

int main() {
  using namespace ds41::strix_ep2;
  static_assert(world == 2 && expert_count == 192);
  std::string json = R"({"schema":"strix-stream/desc-v1","engine":"ep2","order":"ranked","tiers":"pinned|disk","sources":[{"path":"experts.bin"}],"layers":[)";
  for (int l = 0; l < 40; ++l) {
    if (l) json += ",";
    json += R"({"index":)" + std::to_string(l) +
            R"(,"kind":"moe","n_units":192,"top_k":6,"parts":[{"format":"MXFP4","offset":0,"bytes":18800640,"stride":18800640}]})";
  }
  json += "]}";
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
  CHECK(plan(d, 0, 11, 112 * GiB, hot, r, &p) == TS_E_INVALID);
  CHECK(plan(d, 0, 1, GiB, hot, r, &p) == TS_E_CAPACITY);
  ts_desc_free(d);
  return sstest::failures();
}
