// Device-gated open on the CPU backend: every v1 scope refusal (design rev 3.2 §1-§2) through ss_open, in the order
// the layout checks them, then the backend refusal for a valid layout; old option structs read as the host contract.
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

#include "check.hpp"
#include "../recipes/ds41_rtx6000.hpp"
#include "../recipes/ds41_strix.hpp"
#include "dg_fixture.hpp"
#include "dg_score.hpp"
#include "strix_stream/ss.h"

using sstest::DgModel;

namespace {

struct Case {
  ss_desc* d = nullptr;
  ss_plan* p = nullptr;
  ss_ctx* c = nullptr;
  ss_budget b;
  ss_options o;
  ~Case() {
    ss_close(c);
    ss_plan_free(p);
    ss_desc_free(d);
  }
};

// Opens with the model's default gated setup after `tweak`; returns the status and ss_last_error.
template <class F>
std::pair<ss_status, std::string> try_open(const DgModel& m, F tweak, int resident = 16, uint32_t dyn = 4,
                                           uint32_t max_ids = 8, const std::string* json = nullptr) {
  Case k;
  const std::string& js = json ? *json : m.json;
  if (ss_desc_from_json(js.data(), js.size(), &k.d) != SS_OK) return {SS_E_DESC, ss_last_error()};
  sstest::dg_budget(k.b, m, dyn, max_ids);
  sstest::dg_options(k.o, max_ids, SS_BACKEND_CPU);
  std::vector<uint8_t> t = m.tiers(resident);
  tweak(k.b, k.o, t);
  ss_status st = ss_plan_from_tiers(k.d, &k.b, t.data(), t.size(), &k.p);
  if (st != SS_OK) return {st, ss_last_error()};
  st = ss_open(k.d, &k.b, k.p, &k.o, &k.c);
  return {st, st == SS_OK ? std::string() : std::string(ss_last_error())};
}

void expect(const std::pair<ss_status, std::string>& r, ss_status st, const char* needle) {
  if (r.first != st || r.second.find(needle) == std::string::npos)
    std::printf("  got %d '%s', wanted %d with '%s'\n", int(r.first), r.second.c_str(), int(st), needle);
  CHECK_EQ(int(r.first), int(st));
  CHECK(r.second.find(needle) != std::string::npos);
}

using B = ss_budget;
using O = ss_options;
using T = std::vector<uint8_t>;

}  // namespace

TEST(dg_open_valid_layout_needs_cuda) {
  DgModel m("open");
  expect(try_open(m, [](B&, O&, T&) {}), SS_E_UNSUPPORTED, "needs the CUDA backend");
}

// The GPU test's production configuration (dg_cuda_make_resident_prefill_production: 6 x 288 units, 64 resident per
// layer, 16 spares, SCORED_AUTO, three-tier with mixed pinned / file-only units) passes every layout check.
TEST(dg_open_production_layout_needs_cuda) {
  DgModel m("open-prod", 6, 288);
  expect(try_open(
             m,
             [](B&, O& o, T& t) {
               sstest::dg_production_options(o);
               sstest::dg_production_tiers(t);
             },
             64, 16, 8),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
}

// SS_DG_DISK_QUEUE_AUTO through ss_open on a build without CUDA: the layout accepts it (resolved there), so the open
// still ends at the backend. An explicit queue does no file system work: with more weight_dirs than a stripe session
// takes, the open still reaches the backend's refusal (SS_E_UNSUPPORTED, not the directories' SS_E_INVALID).
TEST(dg_open_disk_queue_auto_needs_cuda) {
  DgModel m("open-qauto", 6, 288);
  auto three = [](O& o, T& t, uint32_t queue, uint32_t staging) {
    sstest::dg_production_options(o);
    sstest::dg_production_tiers(t);
    o.dg_disk_queue = queue;
    o.dg_disk_staging = staging;
  };
  expect(try_open(m, [&](B&, O& o, T& t) { three(o, t, SS_DG_DISK_QUEUE_AUTO, 0); }, 64, 16, 8), SS_E_UNSUPPORTED,
         "needs the CUDA backend");
  expect(try_open(m, [&](B&, O& o, T& t) { three(o, t, SS_DG_DISK_QUEUE_AUTO, 3); }, 64, 16, 8), SS_E_UNSUPPORTED,
         "needs the CUDA backend");
  static std::string many;  // nine directories that do not exist (never looked at with an explicit queue)
  many.clear();
  for (int i = 0; i < 9; ++i) many += (m.dir / ("no-such-dir-" + std::to_string(i))).u8string() + ";";
  expect(try_open(m, [&](B&, O& o, T& t) { three(o, t, 4, 4); o.weight_dirs = many.c_str(); }, 64, 16, 8),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(try_open(m, [&](B&, O& o, T& t) { three(o, t, 0, 0); o.weight_dirs = many.c_str(); }, 64, 16, 8),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
  // AUTO without the disk tier: accepted (no reader), the backend's refusal as well
  expect(try_open(m, [](B&, O& o, T&) { o.dg_disk_queue = SS_DG_DISK_QUEUE_AUTO; }), SS_E_UNSUPPORTED,
         "needs the CUDA backend");
}

TEST(dg_open_refusals) {
  DgModel m("open");
  expect(try_open(m, [](B& b, O&, T&) { b.tier_mode = SS_TIER_MODE_INCLUSIVE; }), SS_E_INVALID, "tier_mode EXCLUSIVE");
  expect(try_open(m, [](B&, O& o, T&) { o.policy = ss_policy(7); }), SS_E_INVALID, "policy must be LRU or SCORED");
  expect(try_open(m, [](B&, O& o, T&) { o.pin_planned = 1; }), SS_E_INVALID, "pin_planned = 0");
  expect(try_open(m, [](B&, O& o, T&) { o.fill_residents = 0; }), SS_E_INVALID, "fill_residents = 1");
  expect(try_open(m, [](B&, O& o, T&) { o.readahead_units = 2; }), SS_E_INVALID, "readahead_units must be 0");
  expect(try_open(m, [](B&, O& o, T&) { o.spec_persistent = 1; }), SS_E_INVALID, "spec_persistent");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_max_ids = 0; }), SS_E_INVALID, "dg_max_ids must be 1..256");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_max_ids = 257; }), SS_E_INVALID, "dg_max_ids must be 1..256");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_wait_timeout_ms = 0; }), SS_E_INVALID, "dg_wait_timeout_ms");
  // a unit on disk: not covered by slots + blocks
  expect(try_open(m, [](B&, O&, T& t) { t[100] = SS_TIER_DISK; }), SS_E_CAPACITY, "is not resident or pinned");
  // no spare slots
  expect(try_open(m, [](B&, O&, T&) {}, 16, 0), SS_E_INVALID, "dynamic_slots_per_layer > 0");
  // ring too small for the banks + guard
  expect(try_open(m, [](B& b, O&, T&) { b.ring_slots = 16; }), SS_E_CAPACITY, "set ring_slots = 2 x dg_max_ids + 1");
  // a global spare count above the non-resident units
  expect(try_open(m, [](B&, O& o, T&) { o.dg_spare_slots = 6 * 48 + 1; }), SS_E_INVALID, "above the non-resident");
}

// Spares as the engine caches have them: one global count of spare slots (not a multiple of the layers), and fewer
// spare blocks than spare slots; both valid layouts (they reach the backend refusal on the CPU).
TEST(dg_open_global_spares) {
  DgModel m("open");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_spare_slots = 7; }), SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_spare_slots = 7; }, 16, 0), SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(try_open(m, [](B& b, O&, T&) { b.host_spare_units = 3; }), SS_E_UNSUPPORTED, "needs the CUDA backend");
}

TEST(dg_open_shape_refusals) {
  {
    // a part that is not a multiple of 256 bytes
    DgModel m("open-odd");
    std::string js = m.json;
    const std::string from = R"("stride":2048,"bytes":2048})";
    const size_t at = js.find(from);
    CHECK(at != std::string::npos);
    js.replace(at, from.size(), R"("stride":2000,"bytes":2000})");
    ss_desc* d = nullptr;
    CHECK_OK(ss_desc_from_json(js.data(), js.size(), &d));
    ss_budget b;
    sstest::dg_budget(b, m, 4, 8);
    ss_plan* p = nullptr;
    std::vector<uint8_t> t = m.tiers(16);
    CHECK_OK(ss_plan_from_tiers(d, &b, t.data(), t.size(), &p));
    ss_options o;
    sstest::dg_options(o, 8, SS_BACKEND_CPU);
    ss_ctx* c = nullptr;
    const ss_status st = ss_open(d, &b, p, &o, &c);
    CHECK_EQ(int(st), int(SS_E_UNSUPPORTED));
    CHECK(std::string(ss_last_error()).find("not a multiple of 256") != std::string::npos);
    ss_close(c);
    ss_plan_free(p);
    ss_desc_free(d);
  }
}

// An options struct from before the device-gated fields reads as the host contract.
TEST(dg_open_old_options_are_host) {
  DgModel m("open-old");
  ss_desc* d = nullptr;
  CHECK_OK(ss_desc_from_json(m.json.data(), m.json.size(), &d));
  ss_budget b;
  sstest::dg_budget(b, m, 4, 8);
  b.tier_mode = SS_TIER_MODE_INCLUSIVE;
  b.host_spare_units = 0;
  ss_plan* p = nullptr;
  std::vector<uint8_t> t = m.tiers(16);
  CHECK_OK(ss_plan_from_tiers(d, &b, t.data(), t.size(), &p));
  ss_options o;
  ss_options_defaults(&o);
  o.forward_mode = SS_FORWARD_DEVICE_GATED;  // beyond the old size: never read
  o.struct_size = uint32_t(offsetof(ss_options, forward_mode));
  ss_ctx* c = nullptr;
  CHECK_OK(ss_open(d, &b, p, &o, &c));
  CHECK_EQ(ss_dg_gated_index(c, 0), -1);  // a host-contract context
  CHECK_EQ(int(ss_dg_reset_open(c)), int(SS_E_INVALID));
  int32_t ids[1] = {0};
  CHECK_EQ(int(ss_dg_enqueue_wait(c, 0, ids)), int(SS_E_INVALID));
  CHECK(std::string(ss_last_error()).find("not device-gated") != std::string::npos);
  ss_close(c);
  ss_plan_free(p);
  ss_desc_free(d);
}

int main(int argc, char** argv) { return sstest::run_all(argc > 1 ? argv[1] : nullptr); }

// Write-back scheduling options: only 0 / 1 are valid for dg_wb_defer and dg_wb_stream; a valid setting reaches the
// backend refusal on the CPU.
TEST(dg_open_wb_defer_options) {
  DgModel m("open");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_wb_defer = 2; }), SS_E_INVALID, "dg_wb_defer must be 0 or 1");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_wb_stream = 2; }), SS_E_INVALID, "dg_wb_stream must be 0 or 1");
  expect(try_open(m, [](B&, O& o, T&) {
           o.dg_wb_defer = 1;
           o.dg_wb_stream = 1;
           o.dg_wb_layer_bytes = 1;
           o.dg_wb_max_outstanding = 4096;
         }),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
  // an older caller's struct ends before the write-back fields: whatever lies past its size is not read (the defaults apply)
  expect(try_open(m, [](B&, O& o, T&) {
           o.struct_size = uint32_t(offsetof(ss_options, dg_wb_defer));
           o.dg_wb_defer = 7;
           o.dg_wb_stream = 9;
         }),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
}

// The transport defaults: ss_options_defaults puts the deferred write-backs on the write-back stream
// (dg_wb_stream = 1) with dg_wb_defer = 1; a zeroed struct keeps 0 / 0 (the demand stream, boundary write-backs); 0 is
// accepted with deferral (the OFF switch), and sized defaults of an older struct that ends before dg_wb_stream write
// only its bytes.
TEST(dg_open_wb_stream_default) {
  ss_options o;
  ss_options_defaults(&o);
  CHECK_EQ(o.dg_wb_defer, 1u);
  CHECK_EQ(o.dg_wb_stream, 1u);
  CHECK_EQ(o.dg_wb_layer_bytes, 0u);
  CHECK_EQ(o.dg_wb_max_outstanding, 0u);
  ss_options z;
  std::memset(&z, 0, sizeof z);
  CHECK_EQ(z.dg_wb_stream, 0u);
  std::vector<uint8_t> ob(sizeof(ss_options) + 16, 0x5A);
  const uint32_t old = uint32_t(offsetof(ss_options, dg_wb_stream));
  ss_options_defaults_sized(reinterpret_cast<ss_options*>(ob.data()), old);
  bool canary = true;
  for (size_t i = old; i < ob.size(); ++i) canary = canary && ob[i] == 0x5A;
  CHECK(canary);
  CHECK_EQ(reinterpret_cast<ss_options*>(ob.data())->dg_wb_defer, 1u);
  DgModel m("open-wbs");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_wb_stream = 0; }), SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_wb_stream = 1; }), SS_E_UNSUPPORTED, "needs the CUDA backend");
}

// ---- winpf: the tierstream/hint-prior-v1 file (ss.h: Window prefetch), parsed with every refusal ----
#include "dg_ctx.hpp"
#include "errors.hpp"
#include "json.hpp"
#include "sha256.hpp"

namespace {

struct PriorFile {
  std::vector<uint8_t> b;
  void u32(uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(uint8_t(v >> (8 * i)));
  }
  void u16(uint32_t v) {
    b.push_back(uint8_t(v));
    b.push_back(uint8_t(v >> 8));
  }
  void raw(const std::string& s) { b.insert(b.end(), s.begin(), s.end()); }
  void seal() {  // the checksum: sha256 of every byte before it (raw 32 bytes)
    const std::string hex = ts::sha256_hex(b.data(), b.size());
    for (size_t i = 0; i < 64; i += 2) b.push_back(uint8_t(std::stoi(hex.substr(i, 2), nullptr, 16)));
  }
};

// G gated layers of U units; P layers x k entries for the symbols; mutate(field) breaks one thing.
std::vector<uint8_t> make_prior(const ts::Desc& d, const std::vector<int>& gated, uint32_t P, uint32_t k,
                                const std::vector<int32_t>& syms, const std::string& mutate = "") {
  PriorFile f;
  f.raw(mutate == "magic" ? "TSHPRIO2" : "TSHPRIO1");
  f.u32(mutate == "version" ? 2 : 1);
  f.u32(uint32_t(gated.size()) + (mutate == "n_gated" ? 1 : 0));
  for (size_t g = 0; g < gated.size(); ++g)
    f.u32(uint32_t(d.layers[size_t(gated[g])].n_units) + (mutate == "units" && g == 1 ? 1 : 0));
  std::string id = ts::hint_prior_identity(d, gated);
  if (mutate == "identity") id[5] ^= 1;
  f.raw(id);
  const std::string prov = mutate == "prov" ? std::string(4097, 'x') : std::string("test prior");
  f.u32(uint32_t(prov.size()));
  f.raw(prov);
  f.u32(mutate == "layers" ? 0 : P);
  f.u32(mutate == "k" ? 65 : k);
  f.u32(uint32_t(syms.size()));
  for (size_t i = 0; i < syms.size(); ++i) {
    f.u32(uint32_t(mutate == "dup" && i == 1 ? syms[0] : syms[i]));
    for (uint32_t j = 0; j < P * k; ++j)
      f.u16(mutate == "unit" && i == 0 && j == 0 ? 9999u : j == P * k - 1 ? 0xFFFFu : (uint32_t(syms[i]) * 7 + j) % 64);
    for (uint32_t j = 0; j < P * k; ++j) f.u16(65535u - 1000u * j);
  }
  f.seal();
  if (mutate == "checksum") f.b[40] ^= 1;
  if (mutate == "size") f.b.push_back(0);
  return f.b;
}

}  // namespace

TEST(dg_prior_parse_and_refusals) {
  DgModel m("prior");
  const ts::Desc d = ts::desc_from_json(ts::json_parse(m.json));
  std::vector<int> gated;
  for (int L = 0; L < m.G; ++L) gated.push_back(L);
  const std::vector<int32_t> syms = {5, 17, -3, 128000};
  const std::vector<uint8_t> ok = make_prior(d, gated, 2, 4, syms);
  const ts::DgPrior pr = ts::parse_hint_prior(ok.data(), ok.size(), d, gated);
  CHECK_EQ(pr.layers, 2u);
  CHECK_EQ(pr.k, 4u);
  CHECK_EQ(pr.row.size(), size_t(4));
  CHECK_EQ(pr.row.at(128000), 3u);
  CHECK_EQ(pr.unit[0], uint32_t(5 * 7 % 64));
  CHECK_EQ(pr.unit[7], 0xFFFFFFFFu);  // 0xFFFF = none
  CHECK(pr.p[0] == 1.0f);
  for (const char* bad : {"magic", "version", "n_gated", "units", "identity", "prov", "layers", "k", "checksum",
                          "size", "dup", "unit"}) {
    const std::vector<uint8_t> v = make_prior(d, gated, 2, 4, syms, bad);
    bool refused = false;
    try {
      (void)ts::parse_hint_prior(v.data(), v.size(), d, gated);
    } catch (const ts::Error& e) {
      refused = e.status() == SS_E_INVALID;
    }
    if (!refused) std::printf("  not refused: %s\n", bad);
    CHECK(refused);
  }
  // truncated anywhere: refused, never read past the end
  for (size_t n = 0; n < ok.size(); n += 7) {
    bool refused = false;
    try {
      (void)ts::parse_hint_prior(ok.data(), n, d, gated);
    } catch (const ts::Error& e) {
      refused = e.status() == SS_E_INVALID;
    }
    CHECK(refused);
  }
  // another layout (a part offset moved): another identity
  ts::Desc d2 = d;
  d2.layers[0].parts[0].offset += 256;
  CHECK(ts::hint_prior_identity(d, gated) != ts::hint_prior_identity(d2, gated));
}

// The CPU backend refuses a gated open before reading the prior (the prior is validated in the CUDA open, after the
// layout checks): a bad prior does not change that refusal.
TEST(dg_prior_option_cpu_backend) {
  DgModel m("prior-cpu");
  const std::vector<uint8_t> junk(64, 7);
  expect(try_open(m, [&](B&, O& o, T&) {
           o.dg_prior = junk.data();
           o.dg_prior_len = junk.size();
         }),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
}

// winpf ABI on the CPU: the defaults, sized defaults of an older options / params struct write only their bytes, and the
// calls refuse a null context.
TEST(dg_winpf_abi_cpu) {
  ss_dg_winpf_params p;
  ss_dg_winpf_defaults(&p);
  CHECK_EQ(p.struct_size, uint32_t(sizeof p));
  CHECK_EQ(p.enable, 0u);
  CHECK_EQ(p.top_k, 0u);
  CHECK_EQ(p.l1_cap, 1u);
  CHECK_EQ(p.prior_cap, 1u);
  CHECK_EQ(p.revert_unused, 1u);
  CHECK(p.l1_pmin == 0.4f && p.prior_pmin == 0.7f && p.copy_gbps == 30.0f && p.prior_window_us == 1500u);
  std::vector<uint8_t> ob(sizeof(ss_options) + 32, 0xC3);
  const uint32_t old = uint32_t(offsetof(ss_options, dg_prior_len));
  ss_options_defaults_sized(reinterpret_cast<ss_options*>(ob.data()), old);
  bool canary = true;
  for (size_t i = old; i < ob.size(); ++i) canary = canary && ob[i] == 0xC3;
  CHECK(canary);
  CHECK_EQ(reinterpret_cast<ss_options*>(ob.data())->struct_size, old);
  ss_options o;
  ss_options_defaults(&o);
  CHECK(o.dg_prior == nullptr && o.dg_prior_len == 0);
  CHECK_EQ(int(ss_dg_winpf_set(nullptr, &p)), int(SS_E_INVALID));
  int32_t sym = 1;
  CHECK_EQ(int(ss_dg_window_hint(nullptr, &sym, nullptr, 1)), int(SS_E_INVALID));
}

TEST(dg_reset_open_null_refused) {
  CHECK_EQ(int(ss_dg_reset_open(nullptr)), int(SS_E_INVALID));
}

// Scored eviction's open options: weights (each 0..1000, sum 1000; all 0 = the defaults), the profile (needs SCORED,
// both fields, a hashed descriptor, the exact format and identity); valid settings reach the backend refusal. An older
// caller's struct ends before these fields: their bytes are not read.
TEST(dg_open_scored_options) {
  DgModel m("open-scored");
  const std::string hashed = m.json_hashed();
  auto scored = [](O& o) { o.policy = SS_POLICY_SCORED; };
  expect(try_open(m, [](B&, O& o, T&) { o.policy = SS_POLICY_SCORED_AUTO; }),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(try_open(m, [&](B&, O& o, T&) { scored(o); }), SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(try_open(m, [&](B&, O& o, T&) {
           scored(o);
           o.dg_score_w_trans = o.dg_score_w_freq = o.dg_score_w_recency = 0;
         }),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(try_open(m, [&](B&, O& o, T&) {
           scored(o);
           o.dg_score_w_recency = 200;
         }),
         SS_E_INVALID, "sum to 1000");
  expect(try_open(m, [&](B&, O& o, T&) {
           scored(o);
           o.dg_score_w_trans = 1001;
           o.dg_score_w_freq = 0;
           o.dg_score_w_recency = 0;
         }),
         SS_E_INVALID, "each be 0..1000");
  // the profile of this model: identity from its descriptor's layers and hashes, zero counts
  std::vector<uint32_t> units(size_t(m.G), uint32_t(m.U));
  std::vector<std::vector<uint64_t>> h(size_t(m.G));
  std::vector<ts::DgScoreIdLayer> idl;
  for (int L = 0; L < m.G; ++L) {
    h[size_t(L)] = m.hashes(L);
    idl.push_back({uint32_t(L), uint32_t(m.U), m.unit(), &h[size_t(L)]});
  }
  const std::string id = ts::dg_score_identity(idl);
  std::vector<std::vector<uint32_t>> cells(size_t(m.G), std::vector<uint32_t>(size_t(m.U) * size_t(m.U), 1));
  const std::string prof = ts::dg_profile_write(units, id, "open test", cells);
  auto with = [&](const std::string& bytes) {
    return [&bytes, scored](B&, O& o, T&) {
      scored(o);
      o.dg_score_profile = bytes.data();
      o.dg_score_profile_len = bytes.size();
    };
  };
  expect(try_open(m, with(prof), 16, 4, 8, &hashed), SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(try_open(m, with(prof), 16, 4, 8, nullptr), SS_E_INVALID, "per-unit hashes");
  expect(try_open(m, [&](B&, O& o, T&) {
           o.dg_score_profile = prof.data();
           o.dg_score_profile_len = prof.size();
         }, 16, 4, 8, &hashed),
         SS_E_INVALID, "needs policy SCORED");
  expect(try_open(m, [&](B&, O& o, T&) {
           scored(o);
           o.dg_score_profile_len = prof.size();
         }, 16, 4, 8, &hashed),
         SS_E_INVALID, "given together");
  const std::string shorter = prof.substr(0, prof.size() - 4);
  expect(try_open(m, with(shorter), 16, 4, 8, &hashed), SS_E_INVALID, "size");
  std::string flipped = prof;
  flipped[50] ^= 1;  // inside the identity
  expect(try_open(m, with(flipped), 16, 4, 8, &hashed), SS_E_INVALID, "identity mismatch");
  std::vector<uint32_t> other = units;
  other[0] = 63;
  std::vector<std::vector<uint32_t>> c2 = cells;
  c2[0].resize(63 * 63);
  const std::string wrong_units = ts::dg_profile_write(other, id, "", c2);
  expect(try_open(m, with(wrong_units), 16, 4, 8, &hashed), SS_E_INVALID, "units of gated layer 0");
  expect(try_open(m, [&](B&, O& o, T&) {
           o.struct_size = uint32_t(offsetof(ss_options, dg_score_w_trans));
           o.dg_score_w_trans = 5;
           o.dg_score_profile_len = 3;
         }),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
}

// dg_no_admit: 0 or 1; every miss through a bank slot: a ring without both banks and the guard is refused naming the
// count. Placement rounds: the defaults, and the calls on no context.
TEST(dg_no_admit_and_rounds_abi_cpu) {
  DgModel m("open");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_no_admit = 2; }), SS_E_INVALID, "dg_no_admit must be 0 or 1");
  expect(try_open(m, [](B& b, O& o, T&) {
           o.dg_no_admit = 1;
           b.ring_slots = 16;
         }),
         SS_E_CAPACITY, "dg_no_admit serves every miss through a bank slot: it needs 16 bank slots");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_no_admit = 1; }), SS_E_UNSUPPORTED, "needs the CUDA backend");
  ss_options o;
  ss_options_defaults(&o);
  CHECK_EQ(o.dg_no_admit, 0u);
  ss_dg_round_params p;
  ss_dg_round_defaults(&p);
  CHECK_EQ(p.struct_size, uint32_t(sizeof p));
  CHECK_EQ(p.max_units, 96u);
  CHECK(p.hysteresis == 1.25f && p.decay == 0.85f && p.budget_bytes == 0 && p.flags == 0);
  ss_dg_round_result r;
  CHECK_EQ(int(ss_dg_round(nullptr, &p, &r)), int(SS_E_INVALID));
  CHECK_EQ(int(ss_dg_round_cancel(nullptr)), int(SS_E_INVALID));
  ss_dg_unit u{0, 0};
  const float one = 1.f;
  CHECK_EQ(int(ss_dg_round_seed_counts(nullptr, &u, &one, 1)), int(SS_E_INVALID));
}

// dg_bank_keep: 0, 1 or 2 (2 = kept units at the middle of the pinned recency list); no effect without dg_disk_tier.
TEST(dg_bank_keep_abi_cpu) {
  DgModel m("open");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_bank_keep = 3; }), SS_E_INVALID, "dg_bank_keep must be 0, 1 or 2");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_bank_keep = 2; }), SS_E_UNSUPPORTED, "needs the CUDA backend");
}

// dg_disk_queue_adapt: 0 or 1, only with dg_disk_tier and dg_disk_queue = SS_DG_DISK_QUEUE_AUTO (an explicit depth
// stays fixed); an older struct (without it) reads 0.
TEST(dg_disk_queue_adapt_abi_cpu) {
  DgModel m("open");
  const char* needs = "dg_disk_queue_adapt needs dg_disk_tier = 1 and dg_disk_queue = SS_DG_DISK_QUEUE_AUTO";
  expect(try_open(m, [](B&, O& o, T&) { o.dg_disk_queue_adapt = 2; }), SS_E_INVALID,
         "dg_disk_queue_adapt must be 0 or 1");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_disk_queue_adapt = 1; }), SS_E_INVALID, needs);
  expect(try_open(m,
                  [](B&, O& o, T&) {
                    o.dg_disk_queue_adapt = 1;
                    o.dg_disk_queue = SS_DG_DISK_QUEUE_AUTO;  // (no file tier)
                  }),
         SS_E_INVALID, needs);
  expect(try_open(m,
                  [](B&, O& o, T&) {
                    o.dg_disk_queue_adapt = 1;
                    o.dg_disk_tier = 1;
                    o.dg_disk_queue = 4;  // an explicit depth
                  }),
         SS_E_INVALID, needs);
  expect(try_open(m,
                  [](B&, O& o, T&) {
                    o.struct_size = uint32_t(offsetof(ss_options, dg_disk_queue_adapt));
                    o.dg_disk_queue_adapt = 9;  // beyond an older caller's struct: never read
                  }),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
}

// dg_clean_evict: 0, 1 or 2 (no effect without dg_disk_tier: accepted there too), appended after dg_no_admit's padding;
// an older struct (without it) reads 0; the runtime setter on no context.
TEST(dg_clean_evict_abi_cpu) {
  DgModel m("open");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_clean_evict = 3; }), SS_E_INVALID, "dg_clean_evict must be 0, 1 or 2");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_clean_evict = 1; }), SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(try_open(m, [](B&, O& o, T&) {
           o.struct_size = uint32_t(offsetof(ss_options, dg_clean_evict));
           o.dg_clean_evict = 7;  // beyond an older caller's struct: never read
         }),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_clean_evict = 2; }), SS_E_UNSUPPORTED, "needs the CUDA backend");
  static_assert(offsetof(ss_options, dg_clean_evict) == offsetof(ss_options, reserved6) + 4, "appended");
  ss_options o;
  ss_options_defaults(&o);
  CHECK_EQ(o.dg_clean_evict, 0u);
  CHECK_EQ(int(ss_dg_set_clean_evict(nullptr, 1)), int(SS_E_INVALID));
}

// dg_pf_revert_unused: 0 or 1, appended after dg_clean_evict's padding; an older struct (without it) reads 0; the
// runtime setter on no context.
TEST(dg_pf_revert_abi_cpu) {
  DgModel m("open");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_pf_revert_unused = 2; }), SS_E_INVALID,
         "dg_pf_revert_unused must be 0 or 1");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_pf_revert_unused = 1; }), SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(try_open(m, [](B&, O& o, T&) {
           o.struct_size = uint32_t(offsetof(ss_options, dg_pf_revert_unused));
           o.dg_pf_revert_unused = 7;  // beyond an older caller's struct: never read
         }),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
  static_assert(offsetof(ss_options, dg_pf_revert_unused) == offsetof(ss_options, reserved7) + 4, "appended");
  ss_options o;
  ss_options_defaults(&o);
  CHECK_EQ(o.dg_pf_revert_unused, 0u);
  CHECK_EQ(int(ss_dg_set_pf_revert_unused(nullptr, 1)), int(SS_E_INVALID));
#ifndef SS_DG_PF_REVERT
#error "SS_DG_PF_REVERT"
#endif
}

// dg_pf_strict_admit: 0 or 1, appended after dg_pf_revert_unused's padding; an older struct (without it) reads 0.
TEST(dg_pf_strict_admit_abi_cpu) {
  DgModel m("open");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_pf_strict_admit = 2; }), SS_E_INVALID, "dg_pf_strict_admit must be 0 or 1");
  expect(try_open(m, [](B&, O& o, T&) { o.dg_pf_strict_admit = 1; }), SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(try_open(m, [](B&, O& o, T&) {
           o.struct_size = uint32_t(offsetof(ss_options, dg_pf_strict_admit));
           o.dg_pf_strict_admit = 7;  // beyond an older caller's struct: never read
         }),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
  static_assert(offsetof(ss_options, dg_pf_strict_admit) == offsetof(ss_options, reserved8) + 4, "appended");
  ss_options o;
  ss_options_defaults(&o);
  CHECK_EQ(o.dg_pf_strict_admit, 0u);
#ifndef SS_DG_PF_ADMIT
#error "SS_DG_PF_ADMIT"
#endif
}

// The two-stage file prefetch (SS_DG_LANDING): dg_landing_blocks / dg_landing_max_queued / dg_landing_ttl appended
// after dg_pf_strict_admit's padding (an older struct reads 0: off), each range and dependency refused by name, and
// a valid three-tier configuration passing every layout check (the landing blocks' host admission: test_budget's
// library_planner_equals_the_open).
TEST(dg_landing_abi_cpu) {
  DgModel m("open-land", 6, 288);
  auto prod = [](O& o, T& t) {
    sstest::dg_production_options(o);
    sstest::dg_production_tiers(t);
  };
  auto open = [&](uint32_t blocks, uint32_t queued, uint32_t ttl, uint32_t disk_queue = 4, bool disk = true,
                  uint32_t chunk = 0) {
    return try_open(
        m,
        [&](B&, O& o, T& t) {
          if (disk) prod(o, t);
          o.dg_disk_queue = disk ? disk_queue : 0;
          o.dg_landing_blocks = blocks;
          o.dg_landing_max_queued = queued;
          o.dg_landing_ttl = ttl;
          o.dg_landing_chunk = chunk;
        },
        64, 16, 8);
  };
  expect(open(4097, 0, 0), SS_E_INVALID, "dg_landing_blocks must be 0..4096");
  const char* needs = "dg_landing_max_queued / dg_landing_ttl / dg_landing_chunk need dg_landing_blocks > 0";
  expect(open(0, 1, 0), SS_E_INVALID, needs);
  expect(open(0, 0, 2), SS_E_INVALID, needs);
  expect(open(0, 0, 0, 4, true, 8192), SS_E_INVALID, needs);
  expect(open(0, 0, 0, 4, true, 0xFFFFFFFFu), SS_E_INVALID, needs);
  for (uint32_t bad : {1u, 4095u, 4097u, 0xFFFFF000u + 1u})
    expect(open(4, 0, 0, 4, true, bad), SS_E_INVALID, "dg_landing_chunk must be 0, a multiple of 4096 or 0xFFFFFFFF");
  for (uint32_t good : {4096u, 1u << 20, 0xFFFFF000u, 0xFFFFFFFFu})
    expect(open(4, 0, 0, 4, true, good), SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(open(4, 65, 0), SS_E_INVALID, "dg_landing_max_queued must be 0..64");
  expect(open(4, 0, 1025), SS_E_INVALID, "dg_landing_ttl must be 0..1024");
  expect(open(4, 0, 0, 0, false), SS_E_INVALID, "dg_landing_blocks needs dg_disk_tier = 1");
  expect(open(4, 0, 0, 1), SS_E_INVALID, "dg_landing_blocks needs dg_disk_queue > 1");
  expect(open(4, 2, 3), SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(open(0, 0, 0), SS_E_UNSUPPORTED, "needs the CUDA backend");
  expect(try_open(
             m,
             [&](B&, O& o, T& t) {
               prod(o, t);
               o.struct_size = uint32_t(offsetof(ss_options, dg_landing_blocks));
               o.dg_landing_blocks = 4097;  // beyond an older caller's struct: never read
               o.dg_landing_ttl = 7;
             },
             64, 16, 8),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
  static_assert(offsetof(ss_options, dg_landing_blocks) == offsetof(ss_options, reserved9) + 4, "appended");
  static_assert(offsetof(ss_options, dg_landing_ttl) == offsetof(ss_options, dg_landing_max_queued) + 4, "appended");
  static_assert(offsetof(ss_options, dg_landing_chunk) == offsetof(ss_options, reserved10) + 4, "appended");
  static_assert(offsetof(ss_options, dg_bank_keep) == offsetof(ss_options, reserved11) + 4, "appended");
  static_assert(offsetof(ss_options, dg_disk_queue_adapt) == offsetof(ss_options, reserved12) + 4, "appended");
  static_assert(offsetof(ss_options, score_hysteresis) == offsetof(ss_options, reserved13) + 4, "appended");
  static_assert(sizeof(ss_options) == offsetof(ss_options, reserved14) + 4, "the struct's end");
  ss_options o;
  ss_options_defaults(&o);
  CHECK_EQ(o.dg_landing_blocks + o.dg_landing_max_queued + o.dg_landing_ttl + o.dg_landing_chunk, 0u);
  CHECK_EQ(o.dg_bank_keep, 0u);
  CHECK_EQ(o.dg_disk_queue_adapt, 0u);
  CHECK_EQ(o.score_hysteresis, 0u);
  expect(try_open(
             m,
             [&](B&, O& o, T& t) {
               prod(o, t);
               o.struct_size = uint32_t(offsetof(ss_options, dg_landing_chunk));
               o.dg_landing_chunk = 3;  // beyond an older caller's struct: never read (0: the 4 MiB default)
             },
             64, 16, 8),
         SS_E_UNSUPPORTED, "needs the CUDA backend");
#ifndef SS_DG_LANDING
#error "SS_DG_LANDING"
#endif
#ifndef SS_DG_LANDING_YIELD
#error "SS_DG_LANDING_YIELD"
#endif
}

TEST(ds41_layer_quotas) {
  std::vector<uint32_t> hot(ds41::keys);
  for (uint32_t k = 0; k < hot.size(); ++k) hot[k] = ds41::keys - 1 - k;
  std::vector<uint8_t> tiers(ds41::keys, TS_TIER_DISK);
  ds41::Limits limits;
  CHECK_OK(ds41::assign(hot, limits.weights, 4280, 5800, tiers));
  CHECK_EQ(std::count(tiers.begin(), tiers.end(), TS_TIER_RESIDENT), 4280);
  CHECK_EQ(std::count(tiers.begin(), tiers.end(), TS_TIER_PINNED), 5800);
  for (auto tier : {TS_TIER_RESIDENT, TS_TIER_PINNED}) {
    auto count = [&](uint32_t l) {
      auto start = tiers.begin() + l * ds41::experts;
      return std::count(start, start + ds41::experts, tier);
    };
    CHECK(count(0) > count(2) && count(2) > count(39) && count(39) > count(15));
  }
  CHECK(tiers[383] == TS_TIER_RESIDENT && tiers[0] == TS_TIER_DISK);
  CHECK_OK(ds41::assign(hot, limits.weights, 12000, 3360, tiers));
  CHECK_EQ(std::count(tiers.begin(), tiers.end(), TS_TIER_PINNED), 3360);
}

TEST(dg_ds41_rtx6000_profile) {
  using ds41::GiB;
  std::vector<uint32_t> hot(15360);
  for (uint32_t i = 0; i < 15360; ++i) hot[i] = 15359 - i;
  for (uint64_t total : {272u, 199u, 174u, 206u, 269u}) {
    Case k;
    const std::string format = total == 269 ? "x-ds41-mxfp4-e8m0" : total == 272 ? "MXFP4" : total == 199 ? "EXL3" :
                               total == 174 ? "x-rot-lut275" : "x-rot-lut325";
    const uint64_t bytes = total == 269 ? 18800640 : (total * GiB / 15360 + 4095) / 4096 * 4096;
    std::string js = R"({"schema":"strix-stream/desc-v1","engine":"ds41","unit_align":256,"sources":[{"path":"experts.bin","align":4096}],"layers":[)";
    for (int l = 0; l < 40; ++l) {
      if (l) js += ",";
      js += R"({"index":)" + std::to_string(l) +
            R"(,"kind":"moe","n_units":384,"top_k":6,"parts":[{"name":"expert","format":")" + format + R"(","offset":)" +
            std::to_string(uint64_t(l) * 384 * bytes) + R"(,"stride":)" + std::to_string(bytes) +
            R"(,"bytes":)" + std::to_string(bytes) + "}]}";
    }
    js += "]}";
    CHECK_OK(ss_desc_from_json(js.data(), js.size(), &k.d));
    auto plan = [&](uint64_t v, uint64_t h) { return ds41::plan(k.d, v, h, hot, k.b, k.o, &k.p); };
    CHECK(plan(GiB, 48 * GiB) == SS_E_CAPACITY);
    CHECK(plan(90 * GiB, 20 * GiB) == SS_E_CAPACITY);
    hot.back() = 1;
    CHECK(plan(90 * GiB, 48 * GiB) == SS_E_INVALID);
    hot.back() = 15360;
    CHECK(plan(90 * GiB, 48 * GiB) == SS_E_INVALID);
    hot.back() = 0;
    CHECK_OK(plan(50 * GiB, 32 * GiB));
    CHECK_EQ(k.b.device_bytes, 50 * GiB);
    CHECK_EQ(k.b.host_pinned_bytes, 12 * GiB);
    ss_plan_free(k.p);
    k.p = nullptr;
    CHECK(ds41::plan(k.d, 90 * GiB, 128 * GiB, hot, k.b, k.o, &k.p, 43) == SS_E_INVALID);
    CHECK_OK(ds41::plan(k.d, 90 * GiB, 128 * GiB, hot, k.b, k.o, &k.p, 6));
    CHECK_EQ(k.b.host_pinned_bytes, 110 * GiB);
    CHECK_EQ(k.o.dg_disk_queue, SS_DG_DISK_QUEUE_AUTO);
    CHECK_EQ(k.o.dg_max_ids, 36u);
    CHECK_EQ(k.b.ring_slots, 73u);
    ss_plan_free(k.p);
    k.p = nullptr;
    const std::string profile_json = R"({"schema":"strix/device-profile-v1","class":"rtx-pro-6000-blackwell",)"
                               R"("limits":{"max_pinned_bytes":34359738368}})";
    ts_devprof* profile = nullptr;
    CHECK_OK(ts_devprof_from_json(profile_json.data(), profile_json.size(), &profile));
    CHECK_OK(ds41::plan(k.d, 90 * GiB, 128 * GiB, hot, k.b, k.o, &k.p, 6, profile));
    CHECK_EQ(k.b.host_pinned_bytes, 32 * GiB);
    ss_plan_free(k.p);
    k.p = nullptr;
    ds41::Limits limits;
    limits.vram_total_bytes = 61 * GiB;
    limits.ram_total_bytes = 50 * GiB;
    limits.max_pinned_bytes = 42 * GiB;
    limits.vram_margin_bytes = 4 * GiB;
    limits.ram_margin_bytes = 9 * GiB;
    limits.inclusive_blocks = total == 269 ? 3u : 0u;
    CHECK_OK(ds41::plan(k.d, 90 * GiB, 128 * GiB, hot, k.b, k.o, &k.p, 1, profile, limits));
    CHECK_EQ(k.b.device_bytes, 61 * GiB);
    CHECK_EQ(k.b.host_pinned_bytes, 41 * GiB);
    CHECK(k.b.margin_gib == 4 && k.o.score_hysteresis);
    CHECK_EQ(k.o.dg_inclusive_blocks, limits.inclusive_blocks);
    ts_devprof_free(profile);
    ss_plan_free(k.p);
    k.p = nullptr;
    CHECK(ds41::plan_strix(k.d, 128 * GiB, hot, k.b, k.o, &k.p, 0) == SS_E_INVALID);
    limits.max_pinned_bytes = 0;
    CHECK(ds41::plan_strix(k.d, 128 * GiB, hot, k.b, k.o, &k.p, 6, limits) == SS_E_CAPACITY);
    limits.max_pinned_bytes = GiB;
    CHECK_OK(ds41::plan_strix(k.d, 128 * GiB, hot, k.b, k.o, &k.p, 6, limits));
    CHECK_EQ(k.b.device_bytes, 41 * GiB);
    CHECK(k.b.margin_gib == 4 && k.o.score_hysteresis);
    ss_plan_free(k.p);
    k.p = nullptr;
    CHECK_OK(ds41::plan_strix(k.d, 128 * GiB, hot, k.b, k.o, &k.p, 6));
    CHECK(k.o.backend == SS_BACKEND_HIP && k.b.tier_mode == SS_TIER_MODE_INCLUSIVE);
    CHECK(k.o.policy == SS_POLICY_SCORED && k.o.dg_disk_prefetch && k.o.dg_disk_tier);
    CHECK(k.o.dg_disk_queue == 8 && k.o.dg_max_ids == 36 && k.b.ring_slots == 73);
    CHECK_EQ(k.b.host_pinned_bytes, 0u);
    ss_plan_totals uma{};
    ss_plan_get_totals(k.p, &uma);
    const uint64_t old_buffers = bytes + (145ull << 20);
    CHECK(uma.n_resident >= (126 * GiB - old_buffers) / bytes - 80 - 73);
    CHECK(uma.n_resident && uma.n_disk && !uma.n_pinned);
#ifndef TS_TEST_HAS_HIP
    const auto hip = ss_open(k.d, &k.b, k.p, &k.o, &k.c);
    expect({hip, ss_last_error()}, SS_E_UNSUPPORTED, "HIP backend");
#endif
    ss_plan_free(k.p);
    k.p = nullptr;
    CHECK_OK(plan(90 * GiB, 48 * GiB));
    if (!k.p) continue;
    ss_plan_totals t{};
    ss_plan_get_totals(k.p, &t);
    CHECK_EQ(t.n_resident, (88 * GiB - (1ull << 20)) / bytes - 93);
    CHECK(t.n_pinned && t.n_disk && t.peak_device_bytes <= 88 * GiB);
    CHECK(ss_plan_unit_tier(k.p, 39, 383) == SS_TIER_RESIDENT);
    CHECK(ss_plan_unit_tier(k.p, 0, 0) == SS_TIER_DISK);
    CHECK(k.o.backend == SS_BACKEND_CUDA);
    k.o.backend = SS_BACKEND_CPU;  // exercise all layout checks without allocating the model
    const auto st = ss_open(k.d, &k.b, k.p, &k.o, &k.c);
    expect({st, ss_last_error()}, SS_E_UNSUPPORTED, "needs the CUDA backend");
  }
}
