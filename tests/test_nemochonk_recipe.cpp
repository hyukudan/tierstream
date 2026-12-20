#include <numeric>
#include <string>
#include "../recipes/nemochonk_rtx6000.hpp"
#include "../recipes/nemochonk_strix.hpp"
#include "../recipes/nemochonk_strix_ep2.hpp"
#include "check.hpp"

namespace nc = nemochonk;

static ts_desc* descriptor(unsigned units, uint64_t bytes, const char* format) {
  std::string json = R"({"schema":"strix-stream/desc-v1","engine":"nemochonk","unit_align":256,"sources":[{"path":"experts.bin","align":4096}],"layers":[)";
  for (unsigned l = 0; l < 37; ++l) {
    if (l) json += ",";
    json += R"({"index":)" + std::to_string(l) +
            R"(,"kind":"moe","n_units":)" + std::to_string(units) +
            R"(,"top_k":10,"parts":[{"name":"expert","format":")" + format +
            R"(","offset":0,"bytes":)" + std::to_string(bytes) +
            R"(,"stride":)" + std::to_string(bytes) + "}]}";
  }
  json += "]}";
  ts_desc* d = nullptr;
  CHECK_OK(ts_desc_from_json(json.data(), json.size(), &d));
  return d;
}

int main() {
  using nc::GiB;
  static_assert(nc::keys == 18944 && nc::unit_bytes == 11698176 && nc::top_k == 10);
  static_assert(nc::strix_ep2::keys == 9472);
  std::vector<uint32_t> hot(nc::keys);
  std::iota(hot.begin(), hot.end(), 0u);
  ts_plan* p = nullptr;
  ts_budget b{};
  ts_options o{};
  ts_plan_totals t{};
  auto* d = descriptor(512, nc::unit_bytes, "x-nemochonk-mxfp4-e8m0");
  if (!d) return 1;
  CHECK_OK(nc::plan(d, 60 * GiB, 128 * GiB, hot, b, o, &p, 6));
  if (!p) return 1;
  ts_plan_get_totals(p, &t);
  CHECK(t.n_resident && t.n_pinned && t.n_disk);
  CHECK(b.tier_mode == TS_TIER_MODE_EXCLUSIVE && b.host_spare_units == 80);
  CHECK(o.backend == TS_BACKEND_CUDA && o.dg_max_ids == 60 && b.ring_slots == 121);
  ts_plan_free(p);
  CHECK(nc::plan_strix(d, 96 * GiB, hot, b, o, &p, 26) == TS_E_INVALID);
  CHECK_OK(nc::plan_strix(d, 96 * GiB, hot, b, o, &p));
  if (!p) return 1;
  ts_plan_get_totals(p, &t);
  CHECK(t.n_resident && t.n_disk && !t.n_pinned && t.n_resident + t.n_disk == nc::keys);
  CHECK(o.backend == TS_BACKEND_HIP && o.dg_disk_prefetch && o.dg_max_ids == 10);
  CHECK(b.tier_mode == TS_TIER_MODE_INCLUSIVE && b.ring_slots == 21);
  ts_plan_free(p);
  ts_desc_free(d);
  d = descriptor(512, nc::unit_bytes - 256, "MXFP4");
  CHECK(nc::plan_strix(d, 96 * GiB, hot, b, o, &p) == TS_E_INVALID);
  ts_desc_free(d);

  d = descriptor(256, nc::unit_bytes, "x-nemochonk-mxfp4-b17");
  hot.resize(nc::strix_ep2::keys);
  nc::strix_ep2::Rank r{};
  for (unsigned rank : {0u, 1u}) {
    CHECK_OK(nc::strix_ep2::plan(d, rank, 6, 128 * GiB, hot, r, &p));
    if (!p) return 1;
    ts_plan_get_totals(p, &t);
    CHECK(r.expert_first == 256 * rank && r.expert_count == 256);
    CHECK(r.options.dg_disk_queue == 8 && r.budget.device_bytes == 112 * GiB);
    CHECK(t.n_resident == hot.size() - 1 && t.n_disk == 1 && !t.n_pinned);
    ts_plan_free(p);
  }
  ts_desc_free(d);
  return sstest::failures();
}
