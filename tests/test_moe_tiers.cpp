#include <numeric>
#include <string>
#include "check.hpp"
#include "../recipes/ds41_rtx6000.hpp"
#include "../recipes/ds41_strix.hpp"
#include "../recipes/ds41_strix_ep2.hpp"
#include "../recipes/nemochonk_rtx6000.hpp"
#include "../recipes/nemochonk_strix.hpp"

using tierstream::moe::GiB;

// Frozen from cfacaf4 by running the original recipes on the descriptors below.
// Run-length encoded tier counts in layer-local hot order, two sets of five cases.
struct Run { unsigned layers, resident, host; };
static const std::vector<Run> golden[] = {
    {{2, 92, 0}, {13, 72, 0}, {15, 56, 0}, {8, 55, 0}, {2, 64, 0}},
    {{1, 63, 0}, {1, 64, 0}, {1, 66, 0}, {1, 65, 0}, {1, 66, 0}, {1, 65, 0},
     {1, 66, 0}, {1, 65, 0}, {1, 64, 0}, {1, 62, 0}, {1, 64, 0}, {1, 63, 0},
     {1, 66, 0}, {1, 63, 0}, {1, 64, 0}, {1, 63, 0}, {1, 64, 0}, {1, 63, 0},
     {1, 62, 0}, {2, 61, 0}, {2, 63, 0}, {1, 64, 0}, {1, 63, 0}, {1, 64, 0},
     {1, 63, 0}, {1, 64, 0}, {1, 61, 0}, {1, 62, 0}, {1, 60, 0}, {2, 63, 0},
     {1, 64, 0}, {1, 63, 0}, {1, 64, 0}, {1, 63, 0}, {1, 64, 0}, {1, 62, 0},
     {1, 61, 0}},
    {{2, 163, 0}, {8, 128, 0}, {22, 98, 0}, {4, 113, 0}, {1, 168, 0}},
    {{2, 92, 153}, {13, 72, 121}, {21, 56, 93}, {2, 55, 93}, {2, 64, 107}},
    {{2, 163, 270}, {6, 128, 213}, {2, 128, 212}, {1, 99, 163}, {21, 98, 163}, {4, 113, 188}, {1, 168, 278}},
    {{2, 206, 0}, {13, 162, 0}, {10, 125, 0}, {13, 124, 0}, {2, 143, 0}},
    {{1, 134, 0}, {1, 135, 0}, {1, 134, 0}, {1, 133, 0}, {1, 132, 0}, {1, 133, 0},
     {2, 135, 0}, {1, 133, 0}, {1, 132, 0}, {1, 133, 0}, {1, 132, 0}, {1, 133, 0},
     {1, 132, 0}, {1, 133, 0}, {1, 132, 0}, {1, 136, 0}, {2, 134, 0}, {1, 132, 0},
     {1, 133, 0}, {1, 132, 0}, {1, 133, 0}, {1, 132, 0}, {1, 133, 0}, {1, 132, 0},
     {2, 135, 0}, {2, 133, 0}, {1, 132, 0}, {1, 133, 0}, {1, 132, 0}, {1, 133, 0},
     {1, 132, 0}, {1, 133, 0}, {1, 134, 0}, {1, 136, 0}, {2, 133, 0}},
    {{2, 361, 0}, {8, 284, 0}, {22, 218, 0}, {4, 251, 0}, {1, 372, 0}},
    {{2, 206, 153}, {13, 162, 121}, {16, 125, 93}, {7, 124, 93}, {2, 143, 107}},
    {{2, 361, 151}, {8, 284, 226}, {1, 219, 174}, {1, 218, 174}, {20, 218, 173}, {4, 251, 200}, {1, 372, 140}},
};

static void compare(bool nemo, bool ep, bool cuda, unsigned rows, unsigned gib) {
  const unsigned layers = nemo ? 37 : 40, width = nemo ? 512 : ep ? 192 : 384;
  const unsigned bytes = nemo ? 11698176 : 18800640, top = nemo ? 10 : 6;
  std::string json = R"({"schema":"strix-stream/desc-v1","engine":"test","order":"ranked","tiers":"pinned|disk","sources":[{"path":"experts.bin","align":4096}],"layers":[)";
  for (unsigned l = 0; l < layers; ++l) {
    if (l) json += ",";
    json += R"({"index":)" + std::to_string(l) + R"(,"kind":"moe","n_units":)" + std::to_string(width) +
            R"(,"top_k":)" + std::to_string(top) + R"(,"parts":[{"format":"MXFP4","offset":0,"bytes":)" +
            std::to_string(bytes) + R"(,"stride":)" + std::to_string(bytes) + "}]}";
  }
  json += "]}";
  ts_desc* d = nullptr;
  CHECK_OK(ts_desc_from_json(json.data(), json.size(), &d));
  if (!d) return;
  std::vector<uint32_t> hot(width * layers);
  for (unsigned i = 0; i < hot.size(); ++i) hot[i] = (i * 101 + 17) % unsigned(hot.size());
  ts_plan* p = nullptr;
  ts_budget b{};
  ts_options o{};
  if (!ep && !nemo && rows == 1) {
    tierstream::moe::MoeTierConfig cfg;
    cfg.skew_aware = true;
    cfg.weights.assign(layers, 100);
    cfg.weights[0] = 165;
    cfg.min_per_layer = 1;
    cfg.max_per_layer = width;
    std::vector<uint32_t> ranked;
    for (unsigned u = 0; u < width; ++u) {
      for (unsigned l = 0; l < layers; ++l) {
        if (l == 15 || l == 19) {
          if (2 * u < width) {
            ranked.push_back(l * width + 2 * u);
            ranked.push_back(l * width + 2 * u + 1);
          }
        } else ranked.push_back(l * width + u);
      }
    }
    auto plan = [&] {
      return cuda ? tierstream::moe::plan_discrete(d, gib * GiB, 96 * GiB, ranked, b, o, &p, rows, nullptr, cfg)
                  : tierstream::moe::plan_uma(d, gib * GiB, ranked, b, o, &p, rows, cfg);
    };
    CHECK_OK(plan());
    if (p) {
      std::vector<unsigned> slots(layers);
      bool disk = false, host = false;
      for (auto k : ranked) {
        const auto tier = ts_plan_unit_tier(p, k / width, k % width);
        if (tier == TS_TIER_DISK) disk = true;
        else {
          CHECK(!disk);
          if (tier == TS_TIER_PINNED) host = true;
          else {
            CHECK(!host);
            ++slots[k / width];
          }
        }
      }
      CHECK(disk && host == cuda);
      CHECK(slots[15] > slots[0] && slots[19] > slots[0]);
      ts_plan_free(p);
      p = nullptr;
    }
    cfg.max_per_layer = 1;
    CHECK(plan() == TS_E_CAPACITY && !p);
  }
  if (ep) {
    ds41::strix_ep2::Rank r{};
    CHECK_OK(ds41::strix_ep2::plan(d, 1, rows, gib * GiB, hot, r, &p));
  } else if (cuda) {
    if (nemo) CHECK_OK(nemochonk::plan(d, gib * GiB, 96 * GiB, hot, b, o, &p, rows));
    else CHECK_OK(ds41::plan(d, gib * GiB, 96 * GiB, hot, b, o, &p, rows));
  } else {
    if (nemo) CHECK_OK(nemochonk::plan_strix(d, gib * GiB, hot, b, o, &p, rows));
    else CHECK_OK(ds41::plan_strix(d, gib * GiB, hot, b, o, &p, rows));
  }
  if (p) {
    std::vector<uint8_t> actual;
    for (unsigned k = 0; k < hot.size(); ++k)
      actual.push_back(uint8_t(ts_plan_unit_tier(p, k / width, k % width)));
    ts_plan_free(p);
    const auto index = (rows == 1 ? 0 : 5) + (cuda ? (nemo ? 4 : 3) : nemo ? 2 : ep ? 1 : 0);
    std::vector<uint8_t> expected(hot.size(), TS_TIER_DISK);
    unsigned first = 0;
    for (auto run : golden[index]) {
      for (unsigned l = first; l < first + run.layers; ++l) {
        unsigned rank = 0;
        for (auto k : hot) {
          if (k / width != l) continue;
          if (rank < run.resident) expected[k] = TS_TIER_RESIDENT;
          else if (rank < run.resident + run.host) expected[k] = TS_TIER_PINNED;
          ++rank;
        }
      }
      first += run.layers;
    }
    CHECK(first == layers);
    CHECK(actual == expected);
    if (!ep && !cuda) {
      tierstream::moe::MoeTierConfig c;
      c.pin_planned = 2;
      CHECK_OK(tierstream::moe::plan_uma(d, gib * GiB, hot, b, o, &p, rows, c));
      CHECK(o.pin_planned > 0);
      CHECK(ts_plan_unit_tier(p, 0, 17) == TS_TIER_RESIDENT);
      ts_plan_free(p);
      c.pin_planned = 0;
      c.fixed_ids = {hot.back()};
      CHECK_OK(tierstream::moe::plan_uma(d, gib * GiB, hot, b, o, &p, rows, c));
      CHECK(ts_plan_unit_tier(p, hot.back() / width, hot.back() % width) == TS_TIER_RESIDENT);
      ts_plan_free(p);
    }
  }
  ts_desc_free(d);
}

int main() {
  for (auto rows : {1u, 6u}) {
    unsigned gib = rows == 1 ? 48 : 104;
    compare(false, false, false, rows, gib);
    compare(false, true, false, rows, gib);
    compare(true, false, false, rows, gib);
    compare(false, false, true, rows, gib);
    compare(true, false, true, rows, gib);
  }
  return sstest::failures();
}
