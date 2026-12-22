// C ABI: every entry point catches, maps to ss_status and keeps the message per thread.
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <new>
#include <sstream>

#include "budget.hpp"
#include "devprof.hpp"
#include "desc.hpp"
#include "errors.hpp"
#include "mfile.hpp"
#include "plan.hpp"
#include "recipe.hpp"
#include "dg_ctx.hpp"
#include "dg_layout.hpp"
#include "capi_internal.hpp"
#include "stream_ctx.hpp"
#include "strix_stream/ss.h"
#include "strix_stream/ss_test.h"
#include "components.hpp"
#include "place.hpp"
#include "sha256.hpp"
#include "solve.hpp"
#include "tierstream/ts_place.h"

struct ss_desc {
  ts::Desc d;
};
struct ss_plan {
  ts::Plan p;
  const ss_desc* desc;
};
struct ss_ctx {
  std::unique_ptr<ts::Ctx> c;     // host contract (SS_FORWARD_HOST)
  std::unique_ptr<ts::DgCtx> dg;  // device-gated decode (SS_FORWARD_DEVICE_GATED): exactly one of the two is set
};
struct ss_recipe {
  ts::RecipeStack s;
};
struct ss_mfile {
  std::shared_ptr<ts::MFile> file;
  std::vector<std::string> paths;
  std::string report;
};
struct ss_devprof {
  ts::devprof::Profile p;
};

namespace {

thread_local std::string g_err;

template <class F>
ss_status guard(F&& f) {
  try {
    f();
    return SS_OK;
  } catch (const ts::Error& e) {
    g_err = e.what();
    return e.status();
  } catch (const std::bad_alloc&) {
    g_err = "out of host memory";
    return SS_E_NOMEM;
  } catch (const std::exception& e) {
    g_err = e.what();
    return SS_E_BACKEND;
  }
}

ss_status give_text(const std::string& s, char** out, size_t* len) {
  if (!out) {
    g_err = "null output pointer";
    return SS_E_INVALID;
  }
  char* p = static_cast<char*>(std::malloc(s.size() + 1));
  if (!p) return SS_E_NOMEM;
  std::memcpy(p, s.data(), s.size());
  p[s.size()] = 0;
  *out = p;
  if (len) *len = s.size();
  return SS_OK;
}

void need(bool ok, const char* what) { ts::require(ok, SS_E_INVALID, what); }

std::string read_text(const char* path, const char* what) {
  std::ifstream f(path, std::ios::binary);
  ts::require(bool(f), SS_E_IO, std::string("cannot open ") + what + " " + path);
  std::stringstream ss_;
  ss_ << f.rdbuf();
  return ss_.str();
}

// JSON inputs of the recipe calls (probe report, identity, request state).
ts::Json parse_input(const char* text, size_t len, const char* what) {
  try {
    return ts::json_parse(std::string(text, len));
  } catch (const ts::Error& e) {
    ts::fail(SS_E_RECIPE, std::string(what) + ": " + e.what());
  }
}

void budget_defaults(ss_budget* b) {
  std::memset(b, 0, sizeof *b);  // tier_mode INCLUSIVE, host_spare_units auto
  b->struct_size = uint32_t(sizeof *b);
  b->margin_gib = 2.0;
  b->margin_fraction = 0.03;
}

void options_defaults(ss_options* o) {
  std::memset(o, 0, sizeof *o);
  o->struct_size = uint32_t(sizeof *o);
  o->backend = SS_BACKEND_CPU;
  o->policy = SS_POLICY_LRU;
  o->lookahead_budget = 2;
  o->reader_threads = 2;
  o->staging_buffers = 4;
  o->staging_bytes = uint64_t(256) << 20;
  o->copy_piece_bytes = uint64_t(64) << 20;
  o->fill_residents = 1;
  o->score_window = 16;
  o->pin_planned = 1;
  o->direct_io = 1;
  o->forward_mode = SS_FORWARD_HOST;
  o->dg_prefetch_reserve = 0xFFFFFFFFu;
  o->dg_prefetch_per_layer = 4;
  o->dg_prefetch_per_token = 48;
  o->dg_wait_timeout_ms = 10000;
  o->dg_spare_target = 0xFFFFFFFFu;
  o->dg_wb_defer = 1;  // adopted on the RTX PRO (exact; 0 keeps the boundary write-backs)
  // deferred write-backs on their own D2H stream (behind the layer's ready by an event), so they overlap the next
  // layer's demand H2D instead of queuing ahead of it on the demand stream: the same parts, bytes, destinations,
  // credit, cap and completion events; 0 = the demand stream
  o->dg_wb_stream = 1;
  o->dg_score_w_trans = 700;
  o->dg_score_w_freq = 200;
  o->dg_score_w_recency = 100;
  o->weight_dirs = nullptr;
  o->drive_readers = 4;
  o->weight_verify = SS_MFILE_VERIFY_CACHED;
#if defined(_WIN32)
  o->dg_service_boost = 1;
#endif
}

// Bytes that were padding in older headers carry whatever the caller's compiler left there: never read.
void clear_reserved(ss_budget& b) { b.reserved0 = 0; }
void clear_reserved(ss_dg_winpf_params&) {}
void winpf_defaults(ss_dg_winpf_params* p) {
  *p = ss_dg_winpf_params{};
  p->struct_size = uint32_t(sizeof *p);
  p->enable = 0;
  p->prior_layers = 4;
  p->prior_cap = 1;
  p->prior_pmin = 0.7f;
  p->prior_window_us = 1500;
  p->copy_gbps = 30.0f;
  p->l1_cap = 1;
  p->l1_min_votes = 1.0f;
  p->l1_pmin = 0.4f;
  p->revert_unused = 1;
  p->top_k = 0;
}
void round_defaults(ss_dg_round_params* p) {
  *p = ss_dg_round_params{};
  p->struct_size = uint32_t(sizeof *p);
  p->flags = 0;
  p->budget_bytes = 0;
  p->max_units = 96;
  p->hysteresis = 1.25f;
  p->decay = 0.85f;
}
void clear_reserved(ss_dg_round_params& p) { p.reserved0 = 0; }
void clear_reserved(ss_options& o) {
  o.reserved0 = 0;
  o.reserved1 = 0;
  o.reserved2 = 0;
  o.reserved3 = 0;
  o.reserved4 = 0;
  o.reserved5 = 0;
  o.reserved6 = 0;
  o.reserved7 = 0;
  o.reserved14 = 0;
}
void clear_reserved(ss_mfile_options&) {}
void clear_reserved(ss_budget_in& b) { b.reserved0 = 0; }
void mfile_defaults(ss_mfile_options* o) {
  *o = ss_mfile_options{};
  o->struct_size = uint32_t(sizeof *o);
  o->direct_io = 1;
  o->drive_readers = 4;
  o->verify_mode = SS_MFILE_VERIFY_CACHED;
}

void devprof_detect_defaults(ss_devprof_detect_opts* o) {
  *o = ss_devprof_detect_opts{};
  o->struct_size = uint32_t(sizeof *o);
}
void clear_reserved(ss_devprof_detect_opts&) {}
void topology_in_defaults(ss_devprof_topology_in* in) {
  *in = ss_devprof_topology_in{};
  in->struct_size = uint32_t(sizeof *in);
}
void clear_reserved(ss_devprof_topology_in& in) { in.reserved0 = 0; }
void piece_in_defaults(ss_devprof_piece_in* in) {
  *in = ss_devprof_piece_in{};
  in->struct_size = uint32_t(sizeof *in);
  in->row_align = 1;
}
void clear_reserved(ss_devprof_piece_in& in) { in.reserved0 = 0; }
// An output struct: the library writes min(struct_size, sizeof) bytes.
template <class T>
void write_sized(T* out, T x) {
  x.struct_size = std::min<uint32_t>(out->struct_size, uint32_t(sizeof x));
  std::memcpy(static_cast<void*>(out), &x, x.struct_size);
}
template <size_t N>
void copy_text(char (&dst)[N], const std::string& s) {
  std::snprintf(dst, N, "%s", s.c_str());
}

// Versioned structs: start from this build's defaults and take min(struct_size, sizeof) bytes from the caller
// (an older caller's missing fields keep their defaults; a newer caller's extra fields are not read).
template <class T>
T versioned(const T* in, void (*defaults)(T*), const char* what) {
  T v;
  defaults(&v);
  if (!in) return v;
  ts::require(in->struct_size >= 2 * sizeof(uint32_t), SS_E_INVALID,
              std::string(what) + ": struct_size not set (fill the struct with its *_defaults function)");
  std::memcpy(static_cast<void*>(&v), in, std::min<size_t>(in->struct_size, sizeof(T)));
  v.struct_size = uint32_t(sizeof(T));
  clear_reserved(v);
  return v;
}

// Defaults into the caller's first `size` bytes only.
template <class T>
void sized_defaults(T* out, uint32_t size, void (*defaults)(T*)) {
  if (!out || size < sizeof(uint32_t)) return;
  T v;
  defaults(&v);
  v.struct_size = std::min<uint32_t>(size, uint32_t(sizeof(T)));
  std::memcpy(static_cast<void*>(out), &v, v.struct_size);
}

}  // namespace

namespace ts {
// The guard and the text output for the C entry points of other files (pack_capi.cpp): one per-thread message.
ss_status capi_guard(const std::function<void()>& f) { return guard(f); }
ss_status capi_give_text(const std::string& s, char** out, size_t* len) { return give_text(s, out, len); }
}  // namespace ts
// Placement refusals / outputs (ts_place, ts_place_from_flags).
namespace {

// A refusal: every PL_E_* line of the failing phase, one per line, as the message.
void refuse_place(const ts::PlaceResult& r) {
  std::string m;
  for (const auto& e : r.errors) m += (m.empty() ? "" : "\n") + e;
  ts::fail(SS_E_RECIPE, m);
}

ss_status give_place(const ts::PlaceResult& r, char** out_json, size_t* out_len, char** explain, size_t* explain_len) {
  char* doc = nullptr;
  ss_status st = give_text(ts::json_write(r.doc), &doc, out_len);
  if (st != SS_OK) return st;
  if (explain) {
    st = give_text(r.explain, explain, explain_len);
    if (st != SS_OK) {
      std::free(doc);
      return st;
    }
  }
  *out_json = doc;
  return SS_OK;
}

}  // namespace

namespace tierstream::moe::detail {
uint32_t top_k(const ss_desc* d, int layer) {
  return uint32_t(d->d.layers[size_t(layer)].top_k);
}
void set_fixed(ss_plan* plan, std::vector<uint32_t> keys) {
  plan->p.fixed_keys = std::move(keys);
}
}  // namespace tierstream::moe::detail

extern "C" {

const char* ss_last_error(void) { return g_err.c_str(); }
int ss_abi_version(void) { return SS_ABI_VERSION; }
void ss_free(void* p) { std::free(p); }

void ss_mfile_options_defaults_sized(ss_mfile_options* o, uint32_t size) {
  sized_defaults(o, size, mfile_defaults);
}
ss_status ss_mfile_open(const char* primary, const char* dirs, const ss_mfile_options* opt, ss_mfile** out) {
  if (out) *out = nullptr;
  return guard([&] {
    need(primary && out, "ss_mfile_open: null argument");
    auto o = versioned(opt, mfile_defaults, "ss_mfile_options");
    need(o.drive_readers >= 1 && o.drive_readers <= 32, "drive_readers must be in 1..32");
    need(o.verify_mode == SS_MFILE_VERIFY_CACHED || o.verify_mode == SS_MFILE_VERIFY_ALWAYS,
         "verify_mode must be cached or always");
    ts::MFile::Options options;
    options.direct = o.direct_io != 0;
    options.drive_readers = o.drive_readers;
    options.verify_mode = o.verify_mode;
    if (o.primary_sha256) options.primary_sha256 = o.primary_sha256;
    auto f = std::make_unique<ss_mfile>();
    f->file = ts::MFile::open(primary, dirs ? dirs : "", options);
    for (int i = 0; i < f->file->locations(); ++i) f->paths.push_back(f->file->location_path(i));
    f->report = f->file->reasons();
    *out = f.release();
  });
}
void ss_mfile_close(ss_mfile* f) { delete f; }
uint64_t ss_mfile_size(const ss_mfile* f) { return f ? f->file->size() : 0; }
uint32_t ss_mfile_alignment(const ss_mfile* f) { return f ? ts::MFile::kAlign : 0; }
int ss_mfile_multi(const ss_mfile* f) { return f && f->file->multi() ? 1 : 0; }
ss_status ss_mfile_pread(ss_mfile* f, void* dst, uint64_t bytes, uint64_t offset, uint64_t* got) {
  if (got) *got = 0;
  return guard([&] {
    need(f != nullptr, "ss_mfile_pread: null file");
    uint64_t n = f->file->pread(dst, bytes, offset);
    if (got) *got = n;
  });
}
ss_status ss_mfile_preadv(ss_mfile* f, const ss_mfile_io* ios, uint32_t n) {
  return guard([&] { need(f != nullptr, "ss_mfile_preadv: null file"); f->file->preadv(ios, n); });
}
ss_status ss_mfile_get_counters(const ss_mfile* f, ss_mfile_counters* out) {
  return guard([&] { need(f != nullptr, "ss_mfile_get_counters: null file"); f->file->counters(out); });
}
const char* ss_mfile_location_path(const ss_mfile* f, int loc) {
  return !f || loc < 0 || size_t(loc) >= f->paths.size() ? nullptr : f->paths[size_t(loc)].c_str();
}
const char* ss_mfile_open_report(const ss_mfile* f) { return f ? f->report.c_str() : nullptr; }
ss_status ss_mfile_location_info(const ss_mfile* f, uint32_t loc, ss_mfile_location* out) {
  return guard([&] {
    need(f && out, "ss_mfile_location_info: null argument");
    need(loc < uint32_t(f->file->locations()), "ss_mfile_location_info: no such location");
    f->file->location_info(int(loc), out);
  });
}

ss_status ss_desc_from_json(const char* json_text, size_t len, ss_desc** out) {
  return guard([&] {
    need(json_text && out, "ss_desc_from_json: null argument");
    auto* d = new ss_desc{ts::desc_from_json(ts::json_parse(std::string(json_text, len)))};
    *out = d;
  });
}

ss_status ss_desc_from_file(const char* path, ss_desc** out) {
  return guard([&] {
    need(path && out, "ss_desc_from_file: null argument");
    std::ifstream f(path, std::ios::binary);
    ts::require(bool(f), SS_E_IO, std::string("cannot open descriptor ") + path);
    std::stringstream ss_;
    ss_ << f.rdbuf();
    auto* d = new ss_desc{ts::desc_from_json(ts::json_parse(ss_.str()))};
    *out = d;
  });
}

ss_status ss_desc_from_model(const char* manifest_path, ss_desc** out) { return ss_desc_from_file(manifest_path, out); }

void ss_desc_free(ss_desc* d) { delete d; }

int ss_desc_n_layers(const ss_desc* d) { return d ? int(d->d.layers.size()) : 0; }

int ss_desc_layer_units(const ss_desc* d, int layer) {
  if (!d || layer < 0 || size_t(layer) >= d->d.layers.size()) return -1;
  return d->d.layers[size_t(layer)].n_units;
}

uint64_t ss_desc_unit_bytes(const ss_desc* d, int layer) {
  if (!d || layer < 0 || size_t(layer) >= d->d.layers.size()) return 0;
  return d->d.layers[size_t(layer)].unit_bytes;
}

int64_t ss_desc_unit_index(const ss_desc* d, int layer, int unit) {
  if (!d || layer < 0 || size_t(layer) >= d->d.layers.size()) return -1;
  if (unit < 0 || unit >= d->d.layers[size_t(layer)].n_units) return -1;
  return d->d.unit_base[size_t(layer)] + unit;
}

int64_t ss_desc_total_units(const ss_desc* d) { return d ? d->d.total_units : 0; }

ss_status ss_desc_to_json(const ss_desc* d, char** out_json, size_t* out_len) {
  std::string s;
  ss_status st = guard([&] {
    need(d != nullptr, "ss_desc_to_json: null descriptor");
    s = ts::json_write(ts::desc_to_json(d->d));
  });
  return st != SS_OK ? st : give_text(s, out_json, out_len);
}

void ss_budget_defaults_sized(ss_budget* b, uint32_t size) { sized_defaults(b, size, budget_defaults); }

ss_status ss_plan_make(const ss_desc* d, const ss_budget* b, const double* benefit, size_t n_benefit, ss_plan** out) {
  return guard([&] {
    need(d && b && out, "ss_plan_make: null argument");
    ss_budget bb = versioned(b, budget_defaults, "ss_plan_make");
    std::vector<double> ben;
    if (benefit) ben.assign(benefit, benefit + n_benefit);
    *out = new ss_plan{ts::plan_make(d->d, bb, ben), d};
  });
}

ss_status ss_plan_from_tiers(const ss_desc* d, const ss_budget* b, const uint8_t* tiers, size_t n, ss_plan** out) {
  return guard([&] {
    need(d && b && tiers && out, "ss_plan_from_tiers: null argument");
    ss_budget bb = versioned(b, budget_defaults, "ss_plan_from_tiers");
    *out = new ss_plan{ts::plan_from_tiers(d->d, bb, std::vector<uint8_t>(tiers, tiers + n)), d};
  });
}

ss_status ss_plan_from_json(const ss_desc* d, const ss_budget* b, const char* plan_json, size_t len, ss_plan** out) {
  return guard([&] {
    need(d && b && plan_json && out, "ss_plan_from_json: null argument");
    auto t = ts::tiers_from_json(d->d, ts::json_parse(std::string(plan_json, len)));
    ss_budget bb = versioned(b, budget_defaults, "ss_plan_from_json");
    *out = new ss_plan{ts::plan_from_tiers(d->d, bb, t), d};
  });
}

void ss_plan_free(ss_plan* p) { delete p; }

ss_tier ss_plan_unit_tier(const ss_plan* p, int layer, int unit) {
  int64_t g = p ? ss_desc_unit_index(p->desc, layer, unit) : -1;
  return g < 0 ? SS_TIER_RESIDENT : ss_tier(p->p.tier[size_t(g)]);
}

void ss_plan_get_totals(const ss_plan* p, ss_plan_totals* out) {
  if (!p || !out) return;
  out->fixed_bytes = p->p.fixed;
  out->margin_bytes = p->p.margin;
  out->resident_bytes = p->p.resident;
  out->dynamic_bytes = p->p.dynamic;
  out->ring_bytes = p->p.ring;
  out->peak_device_bytes = p->p.peak;
  out->pinned_bytes = p->p.pinned;
  out->disk_bytes = p->p.disk;
  out->n_resident = p->p.n_resident;
  out->n_pinned = p->p.n_pinned;
  out->n_disk = p->p.n_disk;
}

ss_status ss_plan_to_json(const ss_plan* p, char** out_json, size_t* out_len) {
  std::string s;
  ss_status st = guard([&] {
    need(p != nullptr, "ss_plan_to_json: null plan");
    s = ts::json_write(ts::plan_to_json(p->desc->d, p->p));
  });
  return st != SS_OK ? st : give_text(s, out_json, out_len);
}

void ss_options_defaults_sized(ss_options* o, uint32_t size) { sized_defaults(o, size, options_defaults); }

ss_status ss_open(const ss_desc* d, const ss_budget* budget, const ss_plan* plan, const ss_options* opt, ss_ctx** out) {
  return guard([&] {
    need(d && budget && out, "ss_open: null argument");
    need(!plan || plan->desc == d, "ss_open: plan was made from another descriptor");
    ss_options o = versioned(opt, options_defaults, "ss_open options");
    ts::require(o.score_hysteresis <= 1, SS_E_INVALID, "score_hysteresis must be 0 or 1");
    need(o.drive_readers >= 1 && o.drive_readers <= 32, "drive_readers must be in 1..32");
    need(o.weight_verify == SS_MFILE_VERIFY_CACHED || o.weight_verify == SS_MFILE_VERIFY_ALWAYS,
         "weight_verify must be cached or always");
    need(!o.source_identity_n || o.source_identities, "ss_open: source_identities is NULL");
    need(o.source_identity_n <= d->d.sources.size(), "ss_open: source_identity_n exceeds the descriptor's sources");
    ss_budget bb = versioned(budget, budget_defaults, "ss_open budget");
    need(!plan || ts::same_budget(plan->p.budget, bb), "ss_open: the plan was made with another budget");
    ts::Plan p = plan ? plan->p : ts::plan_make(d->d, bb, {});
    need(o.forward_mode == SS_FORWARD_HOST || o.forward_mode == SS_FORWARD_DEVICE_GATED,
         "ss_open: unknown forward_mode");
    if (o.forward_mode == SS_FORWARD_DEVICE_GATED) {
      auto dg = ts::open_dg_ctx(d->d, p, o);
      *out = new ss_ctx{nullptr, std::move(dg)};
    } else {
      need(o.policy != SS_POLICY_SCORED_AUTO, "ss_open: SCORED_AUTO needs device-gated mode");
      *out = new ss_ctx{std::make_unique<ts::Ctx>(d->d, bb, p, o), nullptr};
    }
  });
}

void ss_close(ss_ctx* c) { delete c; }

int ss_source_direct(const ss_ctx* c, int source) {
  if (!c) return -1;
  if (c->dg)
    return c->dg->poisoned() || source < 0 || source >= c->dg->n_sources() ? -1 : c->dg->source_direct(source) ? 1 : 0;
  if (source < 0 || source >= c->c->n_sources()) return -1;
  return c->c->source_direct(source) ? 1 : 0;
}

extern "C++" {
namespace {
// The host-contract runtime of a context; a device-gated context refuses the call.
ts::Ctx& host_ctx(const ss_ctx* c, const char* fn) {
  if (c->dg) ts::fail(SS_E_INVALID, std::string(fn) + ": refused in device-gated mode (ss.h: Device-gated decode)");
  return *c->c;
}
ts::DgCtx& dg_ctx(const ss_ctx* c, const char* fn) {
  if (!c->dg) ts::fail(SS_E_INVALID, std::string(fn) + ": the context is not device-gated");
  return *c->dg;
}
bool ctx_poisoned(const ss_ctx* c) { return c->dg ? c->dg->poisoned() : c->c->poisoned(); }
void ctx_poison(ss_ctx* c) {
  if (c->dg) c->dg->poison();
  else c->c->poison();
}
}  // namespace
}  // extern "C++"

// Context calls: a poisoned context refuses everything; an allocation failure or a non-library exception poisons it
// (library errors - bad arguments, IO, hash, capacity - leave the context consistent and usable).
extern "C++" {
template <class F>
ss_status ctx_guard(ss_ctx* c, F&& f) {
  if (!c) {
    g_err = "null context";
    return SS_E_INVALID;
  }
  if (ctx_poisoned(c)) {
    g_err = "context poisoned by an earlier out-of-memory or internal failure: close it";
    return SS_E_BACKEND;
  }
  try {
    f();
    return SS_OK;
  } catch (const ts::Error& e) {
    // A device or allocation error mid-call may leave half-updated bookkeeping (and CUDA errors are sticky).
    if (e.status() == SS_E_BACKEND || e.status() == SS_E_NOMEM) ctx_poison(c);
    g_err = e.what();
    return e.status();
  } catch (const std::bad_alloc&) {
    ctx_poison(c);
    g_err = "out of host memory (context poisoned)";
    return SS_E_NOMEM;
  } catch (const std::exception& e) {
    ctx_poison(c);
    g_err = e.what();
    return SS_E_BACKEND;
  }
}

}  // extern "C++"

#define CTX_CALL(expr)                                          \
  do {                                                          \
    const char* fn_ = __func__;                                 \
    return ctx_guard(c, [&] { host_ctx(c, fn_).expr; });        \
  } while (0)
// Calls a device-gated context has too.
#define CTX_CALL_BOTH(host_expr, dg_expr)                       \
  return ctx_guard(c, [&] {                                     \
    if (c->dg) c->dg->dg_expr;                                  \
    else c->c->host_expr;                                       \
  })

ss_status ss_seed(ss_ctx* c, int layer, const int32_t* units, int n) {
  CTX_CALL_BOTH(seed(layer, units, n), seed(layer, units, n));
}
ss_status ss_begin(ss_ctx* c, const uint32_t* rows, int n_layers) {
  CTX_CALL_BOTH(begin(rows, n_layers), begin(rows, n_layers));
}
ss_status ss_layer_routes(ss_ctx* c, int layer, const int32_t* ids, int n) { CTX_CALL(routes(layer, ids, n)); }
ss_status ss_layer_routes_dev(ss_ctx* c, int layer, const int32_t* ids_dev, int n, void* s) {
  CTX_CALL(routes_dev(layer, ids_dev, n, s));
}
ss_status ss_layer_all(ss_ctx* c, int layer) { CTX_CALL(routes_all(layer)); }
ss_status ss_prefetch(ss_ctx* c, int layer, const int32_t* ids, int n, ss_prefetch_kind kind) {
  CTX_CALL(prefetch(layer, ids, n, kind == SS_PREFETCH_SPECULATIVE));
}
ss_status ss_prefetch_layer(ss_ctx* c, int layer) { CTX_CALL(prefetch_layer(layer)); }
ss_status ss_acquire(ss_ctx* c, int layer, void* s, ss_layer_view* out) {
  return ctx_guard(c, [&] {
    need(out != nullptr, "ss_acquire: null view");
    host_ctx(c, "ss_acquire").acquire(layer, s, true, out);
  });
}
ss_status ss_acquire_groups(ss_ctx* c, int layer, void* s, ss_layer_view* out) {
  return ctx_guard(c, [&] {
    need(out != nullptr, "ss_acquire_groups: null view");
    host_ctx(c, "ss_acquire_groups").acquire(layer, s, false, out);
  });
}
ss_status ss_group_wait(ss_ctx* c, int layer, int group, void* s) { CTX_CALL(group_wait(layer, group, s)); }
ss_status ss_release(ss_ctx* c, int layer, void* s) { CTX_CALL(release(layer, s)); }
ss_status ss_end(ss_ctx* c) { CTX_CALL_BOTH(end(), end()); }

ss_status ss_dg_end_rows(ss_ctx* c, uint32_t rows) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_end_rows").end(rows); });
}

ss_status ss_dg_begin_layer(ss_ctx* c, int g, int parts) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_begin_layer").begin_layer(g, parts); });
}
ss_status ss_dg_enqueue_export_part(ss_ctx* c, int g, int part, const int32_t* ids_dev, int n, void* stream) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_enqueue_export_part").enqueue_export_part(g, part, ids_dev, n, stream); });
}
ss_status ss_dg_enqueue_wait_part(ss_ctx* c, int g, int part, void* stream) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_enqueue_wait_part").enqueue_wait_part(g, part, stream); });
}
ss_status ss_dg_enqueue_end_layer(ss_ctx* c, void* stream) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_enqueue_end_layer").enqueue_end_layer(stream); });
}

ss_status ss_dg_set_policy(ss_ctx* c, ss_policy policy) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_set_policy").set_policy(policy); });
}
ss_status ss_check_unit(ss_ctx* c, int layer, int unit) { CTX_CALL_BOTH(check_unit(layer, unit), check_unit(layer, unit)); }

ss_status ss_lookahead_select(const float* scores, int rows, int n_experts, int top_k, int32_t* out, int max_out,
                              int* n_out) {
  return guard([&] {
    need(scores && out && n_out && rows >= 0 && n_experts > 0 && top_k > 0 && top_k <= n_experts && max_out >= 0,
         "ss_lookahead_select: bad argument");
    // Per row: top_k by (score desc, id asc). Union ordered by (best rank, best score, id).
    std::vector<int> best_rank(size_t(n_experts), top_k);
    std::vector<float> best_score(size_t(n_experts), 0.0f);
    std::vector<int> idx(static_cast<size_t>(n_experts));
    for (int r = 0; r < rows; ++r) {
      const float* s = scores + size_t(r) * size_t(n_experts);
      for (int e = 0; e < n_experts; ++e) idx[size_t(e)] = e;
      std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int a, int b) {
        if (s[a] != s[b]) return s[a] > s[b];
        return a < b;
      });
      for (int k = 0; k < top_k; ++k) {
        int e = idx[size_t(k)];
        if (k < best_rank[size_t(e)] || (k == best_rank[size_t(e)] && s[e] > best_score[size_t(e)])) {
          best_rank[size_t(e)] = k;
          best_score[size_t(e)] = s[e];
        }
      }
    }
    std::vector<int> u;
    for (int e = 0; e < n_experts; ++e)
      if (best_rank[size_t(e)] < top_k) u.push_back(e);
    std::sort(u.begin(), u.end(), [&](int a, int b) {
      if (best_rank[size_t(a)] != best_rank[size_t(b)]) return best_rank[size_t(a)] < best_rank[size_t(b)];
      if (best_score[size_t(a)] != best_score[size_t(b)]) return best_score[size_t(a)] > best_score[size_t(b)];
      return a < b;
    });
    int n = std::min(int(u.size()), max_out);
    for (int i = 0; i < n; ++i) out[i] = u[size_t(i)];
    *n_out = n;
  });
}

ss_status ss_stats_layer(const ss_ctx* c, int layer, ss_layer_stats* out) {
  return guard([&] {
    need(c && out, "ss_stats_layer: bad argument");
    if (c->dg) {
      c->dg->layer_stats(layer, out);
      return;
    }
    need(layer >= 0 && layer < c->c->n_layers(), "ss_stats_layer: bad argument");
    *out = c->c->stats(layer);
  });
}

ss_status ss_stats_total(const ss_ctx* c, ss_layer_stats* out) {
  return guard([&] {
    need(c && out, "ss_stats_total: null argument");
    *out = c->dg ? c->dg->total() : c->c->total();
  });
}

void ss_stats_reset(ss_ctx* c) {
  if (!c) return;
  (void)guard([&] {
    if (c->dg) c->dg->stats_reset();  // refused inside a gated token: nothing changes, ss_last_error says why
    else c->c->stats_reset();
  });
}

void ss_set_stats_hook(ss_ctx* c, ss_stats_hook hook, void* user) {
  if (!c) return;
  if (c->dg) c->dg->set_hook(hook, user);
  else c->c->set_hook(hook, user);
}

ss_status ss_stats_to_json(const ss_ctx* c, char** out_json, size_t* out_len) {
  std::string s;
  ss_status st = guard([&] {
    need(c != nullptr, "ss_stats_to_json: null context");
    s = ts::json_write(c->dg ? c->dg->stats_json() : c->c->stats_json());
  });
  return st != SS_OK ? st : give_text(s, out_json, out_len);
}

// Any thread (ss.h): the plain guard only, never ctx_guard (it reads the engine thread's poisoned flag).
ss_status ss_stats_snapshot_sized(const ss_ctx* c, ss_layer_stats* total_out, ss_snapshot_info* info_out,
                                  uint32_t info_size) {
  return guard([&] {
    need(c != nullptr, "ss_stats_snapshot: null context");
    need(total_out || info_out, "ss_stats_snapshot: no output");
    need(!info_out || info_size >= sizeof(uint32_t), "ss_stats_snapshot: info_size below struct_size");
    ss_layer_stats t;
    ss_snapshot_info i;
    if (!(c->dg ? c->dg->snapshot(&t, &i) : c->c->snapshot(&t, &i)))
      ts::fail(SS_E_INVALID,
               "no stats snapshot published yet (armed now: published at the next completed ss_end or reset between forwards)");
    if (total_out) *total_out = t;
    if (info_out) {
      i.struct_size = std::min<uint32_t>(info_size, uint32_t(sizeof i));
      std::memcpy(static_cast<void*>(info_out), &i, i.struct_size);
    }
  });
}

ss_status ss_stats_snapshot_json(const ss_ctx* c, char** out_json, size_t* out_len) {
  std::string s;
  ss_status st = guard([&] {
    need(c != nullptr, "ss_stats_snapshot_json: null context");
    ts::Json j;
    if (!(c->dg ? c->dg->snapshot_json(&j) : c->c->snapshot_json(&j)))
      ts::fail(SS_E_INVALID,
               "no stats snapshot published yet (armed now: published at the next completed ss_end or reset between forwards)");
    s = ts::json_write(j);
  });
  return st != SS_OK ? st : give_text(s, out_json, out_len);
}

// Test hook (tests/test_exclusive.cpp, CUDA test): not in ss.h.
ss_status ss_test_check_exclusive(ss_ctx* c) {
  return guard([&] {
    need(c != nullptr, "ss_test_check_exclusive: null context");
    host_ctx(c, "ss_test_check_exclusive").check_exclusive();
  });
}

ss_status ss_host_prefetch(ss_ctx* c, int layer, const int32_t* ids, int n) {
  return ctx_guard(c, [&] { host_ctx(c, "ss_host_prefetch").host_prefetch(layer, ids, n); });
}

ss_status ss_host_prefetch_layer(ss_ctx* c, int layer) {
  return ctx_guard(c, [&] {
    need(layer >= 0 && layer < host_ctx(c, "ss_host_prefetch_layer").n_layers(), "ss_host_prefetch_layer: layer out of range");
    if (!host_ctx(c, "ss_host_prefetch_layer").ra_enabled()) return;  // read-ahead off: a no-op that allocates nothing
    std::vector<int32_t> ids(size_t(host_ctx(c, "ss_host_prefetch_layer").layer_units(layer)));
    for (size_t u = 0; u < ids.size(); ++u) ids[u] = int32_t(u);
    host_ctx(c, "ss_host_prefetch_layer").host_prefetch(layer, ids.data(), int(ids.size()));
  });
}

// Test hooks (CUDA test): known bytes in every free block; host-wait the library's copy stream.
ss_status ss_test_fill_free_blocks(ss_ctx* c, int byte) {
  return ctx_guard(c, [&] { host_ctx(c, "ss_test_fill_free_blocks").test_fill_free_blocks(byte); });
}
ss_status ss_test_sync_copy(ss_ctx* c) {
  return ctx_guard(c, [&] { host_ctx(c, "ss_test_sync_copy").test_sync_copy(); });
}

// Test hooks: wait until this forward's read-ahead reads ended; reads handed to the readers since open.
ss_status ss_test_ra_quiesce(ss_ctx* c) {
  return ctx_guard(c, [&] { host_ctx(c, "ss_test_ra_quiesce").test_ra_quiesce(); });
}
uint64_t ss_test_ra_started(ss_ctx* c) { return c && c->c ? c->c->ra_started() : 0; }

// Test hook: one-shot read-ahead fault injection (Ctx::test_inject).
ss_status ss_test_inject(ss_ctx* c, int what) {
  return ctx_guard(c, [&] { host_ctx(c, "ss_test_inject").test_inject(what); });
}

// Test hook (CUDA test): reader threads take no job while held.
ss_status ss_test_hold_readers(ss_ctx* c, int hold) {
  return ctx_guard(c, [&] { host_ctx(c, "ss_test_hold_readers").test_hold_readers(hold != 0); });
}

// Test hook (CUDA test): the write-back stream waits for `event` (a cudaEvent_t) before its next copies.
ss_status ss_test_gate_writeback(ss_ctx* c, void* event) {
  return ctx_guard(c, [&] { host_ctx(c, "ss_test_gate_writeback").test_gate_writeback(event); });
}

ss_status ss_stats_exclusive_sized(const ss_ctx* c, ss_exclusive_stats* out, uint32_t size) {
  return guard([&] {
    need(c && out && size >= sizeof(uint32_t), "ss_stats_exclusive: bad argument");
    ss_exclusive_stats x = (c->dg ? c->dg->exclusive_stats() : c->c->exclusive_stats());
    x.struct_size = std::min<uint32_t>(size, uint32_t(sizeof x));
    std::memcpy(static_cast<void*>(out), &x, x.struct_size);
  });
}

ss_status ss_recipe_from_text(const char* text, size_t len, const char* origin, ss_recipe** out) {
  return guard([&] {
    need(text && out, "ss_recipe_from_text: null argument");
    *out = new ss_recipe{ts::RecipeStack(std::string(text, len), origin ? origin : "<text>")};
  });
}

ss_status ss_recipe_from_file(const char* path, ss_recipe** out) {
  return guard([&] {
    need(path && out, "ss_recipe_from_file: null argument");
    *out = new ss_recipe{ts::RecipeStack(read_text(path, "recipe"), path)};
  });
}

void ss_recipe_free(ss_recipe* r) { delete r; }

ss_status ss_recipe_add_profile(ss_recipe* r, const char* text, size_t len, const char* origin,
                                const char* identity_json, size_t identity_len) {
  return guard([&] {
    need(r && text && identity_json, "ss_recipe_add_profile: null argument");
    ts::Json id = parse_input(identity_json, identity_len, "identity");
    r->s.add_profile(std::string(text, len), origin ? origin : "<profile>", id);
  });
}

ss_status ss_recipe_add_overrides(ss_recipe* r, const char* text, size_t len, const char* origin) {
  return guard([&] {
    need(r && text, "ss_recipe_add_overrides: null argument");
    r->s.add_overrides(std::string(text, len), origin ? origin : "<overrides>");
  });
}

ss_status ss_recipe_set(ss_recipe* r, const char* path, const char* value, const char* origin) {
  return guard([&] {
    need(r && path && value, "ss_recipe_set: null argument");
    r->s.set(path, value, origin ? origin : "--set");
  });
}

ss_status ss_recipe_to_json(const ss_recipe* r, char** out, size_t* len) {
  std::string s;
  ss_status st = guard([&] {
    need(r != nullptr, "ss_recipe_to_json: null recipe");
    s = ts::json_write(r->s.effective_json());
  });
  return st != SS_OK ? st : give_text(s, out, len);
}

ss_status ss_recipe_explain(const ss_recipe* r, char** out, size_t* len) {
  std::string s;
  ss_status st = guard([&] {
    need(r != nullptr, "ss_recipe_explain: null recipe");
    s = ts::json_write(r->s.explain());
  });
  return st != SS_OK ? st : give_text(s, out, len);
}

ss_status ss_recipe_match(const ss_recipe* r, const char* probe_json, size_t len, char** out, size_t* olen) {
  std::string s;
  ss_status st = guard([&] {
    need(r && probe_json, "ss_recipe_match: null argument");
    ts::Binding b = ts::recipe_bind(r->s.effective(), parse_input(probe_json, len, "probe"));
    ts::Json j = ts::Json::object();
    j["schema"] = ts::Json::string("strix-stream/recipe-match-v1");
    j["recipe"] = ts::Json::string(r->s.effective().name);
    j["effective_sha256"] = ts::Json::string(r->s.effective_sha256());
    j["binding"] = ts::binding_json(b);
    s = ts::json_write(j);
  });
  return st != SS_OK ? st : give_text(s, out, olen);
}

ss_status ss_recipe_select(const ss_recipe* r, const char* state_json, size_t len, char** out, size_t* olen) {
  std::string s;
  ss_status st = guard([&] {
    need(r && state_json, "ss_recipe_select: null argument");
    s = ts::json_write(
        ts::recipe_select(r->s.effective(), r->s.effective_sha256(), parse_input(state_json, len, "state")));
  });
  return st != SS_OK ? st : give_text(s, out, olen);
}

ss_status ss_recipe_plan(const ss_recipe* r, const char* route, const char* set, int member, const char* device_id,
                         const ss_desc* desc, const double* benefit, size_t n_benefit, const ss_desc* const* ref_descs,
                         const double* const* ref_benefits, const size_t* ref_n_benefits, size_t n_refs,
                         ss_budget* budget, ss_options* options, ss_plan** plan, char** out, size_t* olen) {
  std::string s;
  ss_plan* made = nullptr;
  ss_budget bout{};
  ss_options oout{};
  ss_status st = guard([&] {
    need(r && route && set && device_id && desc && budget && options, "ss_recipe_plan: null argument");
    std::vector<double> ben;
    if (benefit) ben.assign(benefit, benefit + n_benefit);
    std::vector<ts::RefInput> refs;
    need(n_refs == 0 || ref_descs, "ss_recipe_plan: n_refs > 0 needs ref_descs");
    for (size_t k = 0; k < n_refs; ++k) {
      ts::RefInput ref;
      ref.desc = ref_descs[k] ? &ref_descs[k]->d : nullptr;
      if (ref_benefits && ref_benefits[k]) {
        need(ref_n_benefits != nullptr, "ss_recipe_plan: ref_benefits needs ref_n_benefits");
        ref.benefit.assign(ref_benefits[k], ref_benefits[k] + ref_n_benefits[k]);
      }
      refs.push_back(std::move(ref));
    }
    ts::RecipePlan rp = ts::recipe_plan(r->s.effective(), r->s.effective_sha256(), route, set, member, device_id,
                                        desc->d, ben, refs);
    // Versioned in/out structs: start from the caller's (device ordinal kept), recipe fields from the plan.
    bout = rp.budget;
    oout = versioned(options, options_defaults, "ss_recipe_plan");
    const int device = oout.device;
    oout = rp.options;
    oout.device = device;
    bout.struct_size = uint32_t(sizeof bout);
    oout.struct_size = uint32_t(sizeof oout);
    need(budget->struct_size >= 2 * sizeof(uint32_t), "ss_recipe_plan: budget struct_size not set (ss_budget_defaults)");
    // A truncated copy of an exclusive budget would read back as inclusive: refuse rather than hand out a budget
    // that no longer matches the plan.
    need(bout.tier_mode == SS_TIER_MODE_INCLUSIVE ||
             budget->struct_size >= offsetof(ss_budget, host_spare_units) + sizeof(bout.host_spare_units),
         "ss_recipe_plan: the route's placement is tier_mode = exclusive, which this caller's ss_budget (an older "
         "header) cannot hold");
    need(oout.readahead_units == 0 ||
             options->struct_size >= offsetof(ss_options, readahead_units) + sizeof(oout.readahead_units),
         "ss_recipe_plan: the route's placement sets readahead_units, which this caller's ss_options (an older header) "
         "cannot hold");
    if (plan) made = new ss_plan{std::move(rp.plan), desc};
    s = ts::json_write(rp.doc);
  });
  if (st != SS_OK) return st;
  if (out) {
    ss_status t = give_text(s, out, olen);
    if (t != SS_OK) {
      delete made;
      return t;
    }
  }
  const uint32_t bsz = budget->struct_size;
  std::memcpy(static_cast<void*>(budget), &bout, std::min<size_t>(bsz, sizeof bout));
  budget->struct_size = std::min<uint32_t>(bsz, uint32_t(sizeof bout));
  const uint32_t osz = options->struct_size;
  std::memcpy(static_cast<void*>(options), &oout, std::min<size_t>(osz, sizeof oout));
  options->struct_size = std::min<uint32_t>(osz, uint32_t(sizeof oout));
  if (plan) *plan = made;
  return SS_OK;
}

// Device-gated test hooks (include/strix_stream/ss_test.h): not in ss.h, refused without dg_test_hooks = 1.
ss_status ss_test_dg_mutate(ss_ctx* c, int m) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_test_dg_mutate").test_mutate(m); });
}
ss_status ss_test_dg_pressure(ss_ctx* c, uint32_t free_per_token, uint32_t evict_recent) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_test_dg_pressure").test_pressure(free_per_token, evict_recent); });
}
ss_status ss_test_dg_check(ss_ctx* c) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_test_dg_check").test_check(); });
}
ss_status ss_test_dg_coming(ss_ctx* c, uint32_t* out) {
  return ctx_guard(c, [&] {
    need(out != nullptr, "ss_test_dg_coming: null output");
    *out = dg_ctx(c, "ss_test_dg_coming").test_coming();
  });
}
ss_status ss_test_dg_gate(ss_ctx* c, int stream, void* event) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_test_dg_gate").test_gate(stream, event); });
}
ss_status ss_test_dg_flags(ss_ctx* c, uint32_t flags) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_test_dg_flags").test_flags(flags); });
}
ss_status ss_test_dg_stop_service(ss_ctx* c) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_test_dg_stop_service").test_stop_service(); });
}


// ---- Device-gated decode (ss.h) ----
ss_status ss_dg_get_device_view_sized(const ss_ctx* c, ss_dg_device_view* out, uint32_t size) {
  return ctx_guard(const_cast<ss_ctx*>(c), [&] {  // a poisoned context hands out no device pointers
    need(out && size >= sizeof(uint32_t), "ss_dg_get_device_view: bad argument");
    ss_dg_device_view v;
    dg_ctx(c, "ss_dg_get_device_view").device_view(&v);
    need(size >= offsetof(ss_dg_device_view, parts) + sizeof(ss_dg_part) * v.n_parts,
         "ss_dg_get_device_view: the caller's struct is too small for this context's parts");
    v.struct_size = std::min<uint32_t>(size, uint32_t(sizeof v));
    std::memcpy(static_cast<void*>(out), &v, v.struct_size);
  });
}
int ss_dg_gated_index(const ss_ctx* c, int layer) {
  return c && c->dg && !c->dg->poisoned() ? c->dg->gated_index(layer) : -1;
}
ss_status ss_dg_enqueue_begin(ss_ctx* c, void* stream) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_enqueue_begin").enqueue_begin(stream); });
}
ss_status ss_dg_enqueue_export(ss_ctx* c, int g, const int32_t* ids_dev, int n, int n_pred, void* stream) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_enqueue_export").enqueue_export(g, ids_dev, n, n_pred, stream); });
}
ss_status ss_dg_enqueue_predict(ss_ctx* c, int g, const int32_t* ids_dev, int n, void* stream) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_enqueue_predict").enqueue_predict(g, ids_dev, n, stream); });
}
ss_status ss_dg_enqueue_wait(ss_ctx* c, int g, void* stream) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_enqueue_wait").enqueue_wait(g, stream); });
}
ss_status ss_dg_enqueue_end(ss_ctx* c, void* stream) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_enqueue_end").enqueue_end(stream); });
}
ss_status ss_dg_reset_open(ss_ctx* c) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_reset_open").reset_open(); });
}
ss_status ss_dg_keep(ss_ctx* c, int g, const int32_t* ids, int n) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_keep").keep(g, ids, n); });
}
ss_status ss_dg_set_deferred_admit(ss_ctx* c, int enable) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_set_deferred_admit").deferred(enable); });
}
ss_status ss_dg_commit_admit(ss_ctx* c, const ss_dg_unit* units, unsigned n) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_commit_admit").commit_admit(units, n); });
}
ss_status ss_dg_get_admit_stats(ss_ctx* c, ss_dg_admit_stats* out) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_get_admit_stats").admit_stats(out); });
}
ss_status ts_dg_set_matrix_spans(ss_ctx* c, const ts_dg_matrix_span* early, unsigned ne,
                                 const ts_dg_matrix_span* late, unsigned nl,
                                 ts_dg_matrix_callback callback, void* user) {
  return ctx_guard(c, [&] {
    auto& dg = dg_ctx(c, "ts_dg_set_matrix_spans");
    ts::require(callback && early && ne && late && nl && uint64_t(ne) + nl <= dg.layout().unit_bytes,
                SS_E_INVALID, "invalid matrix spans");
    std::vector<ts_dg_matrix_span> spans(early, early + ne);
    spans.insert(spans.end(), late, late + nl);
    dg.set_matrix_callback(0, callback, user, std::move(spans), ne);
  });
}
ss_status ts_dg_set_matrix_callback(ss_ctx* c, uint64_t bytes, ts_dg_matrix_callback callback, void* user) {
  return ctx_guard(c, [&] { dg_ctx(c, "ts_dg_set_matrix_callback").set_matrix_callback(bytes, callback, user); });
}

ss_status ss_dg_prune_landings(ss_ctx* c, int g, const int32_t* keep, int n) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_prune_landings").prune_landings(g, keep, n); });
}

ss_status ss_dg_borrow_arena_tail(ss_ctx* c, uint64_t minimum, void** ptr, uint64_t* bytes, uint32_t* slots) {
  return ctx_guard(c, [&] {
    need(ptr && bytes && slots && minimum, "ss_dg_borrow_arena_tail: invalid arguments");
    dg_ctx(c, "ss_dg_borrow_arena_tail").borrow_arena_tail(minimum, ptr, bytes, slots);
  });
}

ss_status ss_dg_return_arena_tail(ss_ctx* c) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_return_arena_tail").return_arena_tail(); });
}

ss_status ss_dg_prefetch_landings(ss_ctx* c, int g, const int32_t* ids, int n) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_prefetch_landings").prefetch_landings(g, ids, n); });
}

ss_status ss_dg_make_resident(ss_ctx* c, int g, const int32_t* ids, int n) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_make_resident").make_resident(g, ids, n); });
}
ss_status ss_dg_make_resident_weighted(ss_ctx* c, int g, const int32_t* ids, const uint32_t* weights, int n) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_make_resident_weighted").make_resident_weighted(g, ids, weights, n); });
}
void ss_dg_round_defaults_sized(ss_dg_round_params* p, uint32_t size) { sized_defaults(p, size, round_defaults); }
ss_status ss_dg_round_sized(ss_ctx* c, const ss_dg_round_params* p, ss_dg_round_result* out, uint32_t size) {
  return ctx_guard(c, [&] {
    need(!out || size >= sizeof(uint32_t), "ss_dg_round: bad result size");
    const ss_dg_round_params v = versioned(p, round_defaults, "ss_dg_round");
    ts::DgRoundIn in;
    in.flags = v.flags;
    in.budget_bytes = v.budget_bytes;
    in.max_units = v.max_units;
    in.hysteresis = double(v.hysteresis);
    in.decay = double(v.decay);
    ts::DgCtx& dg = dg_ctx(c, "ss_dg_round");
    auto fill = [&] {
      if (!out) return;
      const ts::DgRoundOut& r = dg.last_round();
      ss_dg_round_result x{};
      x.promoted_to_device = r.promoted_to_device;
      x.promoted_to_pinned = r.promoted_to_pinned;
      x.demoted_from_device = r.demoted_from_device;
      x.dropped_to_file = r.dropped_to_file;
      x.cancelled = r.cancelled;
      x.bytes_read = r.bytes_read;
      x.bytes_h2d = r.bytes_h2d;
      x.bytes_written_back = r.bytes_written_back;
      x.ns = r.ns;
      x.struct_size = std::min<uint32_t>(size, uint32_t(sizeof x));
      std::memcpy(static_cast<void*>(out), &x, x.struct_size);
    };
    try {
      dg.round(in);
    } catch (...) {
      fill();
      throw;
    }
    fill();
  });
}
// Any thread: only an atomic store (no context state is read: a poisoned or busy context is the engine's to report).
ss_status ss_dg_round_cancel(ss_ctx* c) {
  if (!c || !c->dg) {
    g_err = "ss_dg_round_cancel: not a device-gated context";
    return SS_E_INVALID;
  }
  c->dg->round_cancel();
  return SS_OK;
}
ss_status ss_dg_round_seed_counts(ss_ctx* c, const ss_dg_unit* units, const float* counts, uint32_t n) {
  return ctx_guard(c, [&] {
    need(n == 0 || (units && counts), "ss_dg_round_seed_counts: bad arguments");
    dg_ctx(c, "ss_dg_round_seed_counts").round_seed_counts(units, counts, n);
  });
}
// Layer leases (dg_lease.cpp).
ss_status ss_dg_ring_plan_sized(ss_ctx* c, uint32_t depth, ss_dg_ring_sizing* out, uint32_t size) {
  return ctx_guard(c, [&] {
    need(out && size >= sizeof(uint32_t), "ss_dg_ring_plan: bad argument");
    ss_dg_ring_sizing r;
    dg_ctx(c, "ss_dg_ring_plan").ring_plan(depth, &r);
    r.struct_size = std::min<uint32_t>(size, uint32_t(sizeof r));
    std::memcpy(static_cast<void*>(out), &r, r.struct_size);
  });
}
ss_status ss_dg_reserve_ring(ss_ctx* c, uint32_t n, uint32_t* evicted) {
  return ctx_guard(c, [&] {
    const uint32_t e = dg_ctx(c, "ss_dg_reserve_ring").reserve_ring(n);
    if (evicted) *evicted = e;
  });
}
ss_status ss_dg_return_ring(ss_ctx* c) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_return_ring").return_ring(); });
}
ss_status ss_dg_lease_layer_sized(ss_ctx* c, int g, const int32_t* ids, int n, uint32_t ring_slots, ss_dg_lease* out,
                                  uint32_t size) {
  return ctx_guard(c, [&] {
    need(out && size >= sizeof(uint32_t), "ss_dg_lease_layer: bad argument");
    ss_dg_lease l;
    dg_ctx(c, "ss_dg_lease_layer").lease_layer(g, ids, n, ring_slots, &l);
    l.struct_size = std::min<uint32_t>(size, uint32_t(sizeof l));
    std::memcpy(static_cast<void*>(out), &l, l.struct_size);
  });
}
ss_status ss_dg_enqueue_lease_wait(ss_ctx* c, int lease, void* stream) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_enqueue_lease_wait").enqueue_lease_wait(lease, stream); });
}
ss_status ss_dg_release_layer(ss_ctx* c, int lease, void* stream) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_release_layer").release_layer(lease, stream); });
}
ss_status ss_dg_residency(ss_ctx* c, ss_dg_unit* out, uint32_t cap, uint32_t* total) {
  return ctx_guard(c, [&] {
    need(total != nullptr && (cap == 0 || out != nullptr), "ss_dg_residency: bad arguments");
    *total = dg_ctx(c, "ss_dg_residency").residency(out, cap);
  });
}
ss_status ss_dg_seed_order(ss_ctx* c, ss_dg_unit* out, uint32_t cap, uint32_t* total) {
  return ctx_guard(c, [&] {
    need(total != nullptr && (cap == 0 || out != nullptr), "ss_dg_seed_order: bad arguments");
    *total = dg_ctx(c, "ss_dg_seed_order").residency(out, cap, true);
  });
}
ss_status ss_dg_seed_order_counts(ss_ctx* c, ss_dg_unit* out, uint64_t* counts_out, uint32_t cap, uint32_t* total) {
  return ctx_guard(c, [&] {
    need(total != nullptr && (cap == 0 || out != nullptr), "ss_dg_seed_order_counts: bad arguments");
    *total = dg_ctx(c, "ss_dg_seed_order_counts").residency(out, cap, true, counts_out);
  });
}
ss_status ss_dg_set_epoch_scale(ss_ctx* c, uint32_t scale) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_set_epoch_scale").set_epoch_scale(scale); });
}
ss_status ss_dg_set_sched(ss_ctx* c, uint32_t wb_defer, uint32_t flush_ready) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_set_sched").set_sched(wb_defer, flush_ready); });
}
ss_status ss_dg_set_clean_evict(ss_ctx* c, uint32_t on) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_set_clean_evict").set_clean_evict(on); });
}
ss_status ss_dg_set_pf_revert_unused(ss_ctx* c, uint32_t on) {
  return ctx_guard(c, [&] { dg_ctx(c, "ss_dg_set_pf_revert_unused").set_pf_revert_unused(on); });
}
ss_status ss_dg_set_budgets(ss_ctx* c, uint32_t spare_target, uint32_t prefetch_per_layer,
                            uint32_t prefetch_per_token) {
  return ctx_guard(c, [&] {
    dg_ctx(c, "ss_dg_set_budgets").set_budgets(spare_target, prefetch_per_layer, prefetch_per_token);
  });
}
ss_status ss_dg_capture_bind(ss_ctx* c, ss_dg_capture_sink* sink, uint32_t size, void* user) {
  return ctx_guard(c, [&] {
    need(!sink || (size == sizeof(*sink) && sink->struct_size == size &&
         sink->event_size == sizeof(ss_dg_capture_event) && (sink->records || !sink->capacity) &&
         sink->count <= sink->capacity), "ss_dg_capture_bind: incompatible sink");
    dg_ctx(c, "ss_dg_capture_bind").capture_bind(sink, user);
  });
}
ss_status ss_dg_timeline_sized(const ss_ctx* c, int g, ss_dg_layer_timeline* out, uint32_t size) {
  return guard([&] {
    need(c && out && size >= sizeof(uint32_t), "ss_dg_timeline: bad argument");
    ss_dg_layer_timeline t;
    dg_ctx(c, "ss_dg_timeline").timeline(g, &t);
    t.struct_size = std::min<uint32_t>(size, uint32_t(sizeof t));
    std::memcpy(static_cast<void*>(out), &t, t.struct_size);
  });
}
ss_status ss_dg_boundary_timeline_sized(const ss_ctx* c, ss_dg_boundary_timeline* out, uint32_t size) {
  return guard([&] {
    need(c && out && size >= sizeof(uint32_t), "ss_dg_boundary_timeline: bad argument");
    ss_dg_boundary_timeline t;
    dg_ctx(c, "ss_dg_boundary_timeline").boundary_timeline(&t);
    t.struct_size = std::min<uint32_t>(size, uint32_t(sizeof t));
    std::memcpy(static_cast<void*>(out), &t, t.struct_size);
  });
}
void ss_dg_winpf_defaults_sized(ss_dg_winpf_params* p, uint32_t size) { sized_defaults(p, size, winpf_defaults); }
ss_status ss_dg_winpf_set(ss_ctx* c, const ss_dg_winpf_params* p) {
  return ctx_guard(c, [&] {
    const ss_dg_winpf_params v = versioned(p, winpf_defaults, "ss_dg_winpf_set");
    need(v.enable <= 1 && v.revert_unused <= 1, "ss_dg_winpf_set: flags must be 0 or 1");
    need(!v.enable || (v.top_k >= 1 && v.top_k <= uint32_t(SS_DG_MAX_IDS)),
         "ss_dg_winpf_set: top_k (ids per row of an export) must be 1..256 when enabled");
    need(v.prior_pmin >= 0 && v.prior_pmin <= 1 && v.l1_pmin >= 0 && v.l1_pmin <= 1 && v.l1_min_votes >= 0 &&
             v.l1_min_votes <= 64 && v.prior_cap <= 64 && v.l1_cap <= 64 && v.prior_layers <= 4096 &&
             v.copy_gbps > 0 && v.copy_gbps <= 1000 && v.prior_window_us <= 1000000,
         "ss_dg_winpf_set: a parameter is out of range");
    ts::DgWinpf w;
    w.enable = v.enable != 0;
    w.prior_layers = v.prior_layers;
    w.prior_cap = v.prior_cap;
    w.prior_pmin = v.prior_pmin;
    w.l1_cap = v.l1_cap;
    w.l1_min_votes = v.l1_min_votes;
    w.l1_pmin = v.l1_pmin;
    w.revert_unused = v.revert_unused != 0;
    w.top_k = v.top_k;
    w.prior_window_us = v.prior_window_us;
    w.copy_gbps = double(v.copy_gbps);
    dg_ctx(c, "ss_dg_winpf_set").winpf_set(w);
  });
}
ss_status ss_dg_landing_hint(ss_ctx* c, uint32_t target_g, const uint32_t* ids, uint32_t n) {
  return ctx_guard(c, [&] {
    dg_ctx(c, "ss_dg_landing_hint").landing_hint(target_g, ids, n);
  });
}

ss_status ss_dg_window_hint(ss_ctx* c, const int32_t* symbols, const float* weights, uint32_t rows) {
  return ctx_guard(c, [&] {
    need(rows <= uint32_t(SS_DG_MAX_IDS) && (rows == 0 || symbols), "ss_dg_window_hint: bad arguments");
    dg_ctx(c, "ss_dg_window_hint").window_hint(symbols, weights, rows);
  });
}
ss_status ss_stats_dg_sized(const ss_ctx* c, ss_dg_stats* out, uint32_t size) {
  return guard([&] {
    need(c && out && size >= sizeof(uint32_t), "ss_stats_dg: bad argument");
    ss_dg_stats x;
    dg_ctx(c, "ss_stats_dg").stats(&x);
    x.struct_size = std::min<uint32_t>(size, uint32_t(sizeof x));
    std::memcpy(static_cast<void*>(out), &x, x.struct_size);
  });
}

// Whole-device budgets (budget.cpp).
void ss_budget_in_defaults_sized(ss_budget_in* in, uint32_t size) { sized_defaults(in, size, ts::budget_in_defaults); }
ss_status ss_budget_plan(const ss_budget_in* in, ss_budget_out* out) {
  return guard([&] {
    need(in && out && out->struct_size >= 2 * sizeof(uint32_t),
         "ss_budget_plan: null argument or out->struct_size not set");
    const ss_budget_in v = versioned(in, ts::budget_in_defaults, "ss_budget_plan input");
    ss_budget_out x;
    const bool ok = ts::budget_plan(v, x);
    x.struct_size = std::min<uint32_t>(out->struct_size, uint32_t(sizeof x));
    std::memcpy(static_cast<void*>(out), &x, x.struct_size);
    if (!ok) ts::fail(SS_E_CAPACITY, x.refuse);
  });
}
ss_status ss_budget_in_dg_library(ss_budget_in* in, const ss_desc* d, const ss_options* o) {
  return guard([&] {
    need(in && d && in->struct_size >= offsetof(ss_budget_in, dg_bounce_request) + sizeof in->dg_bounce_request,
         "ss_budget_in_dg_library: null argument or in->struct_size below the library fields");
    const ss_options v = versioned(o, options_defaults, "ss_budget_in_dg_library options");  // (NULL: the defaults)
    ss_budget_in x = versioned(in, ts::budget_in_defaults, "ss_budget_in_dg_library input");
    ts::dg_budget_inputs(d->d, v, &x);
    x.struct_size = in->struct_size;
    std::memcpy(static_cast<void*>(in), &x, std::min<size_t>(in->struct_size, sizeof x));
  });
}
size_t ss_budget_plan_json(const ss_budget_in* in, const ss_budget_out* out, char* buf, size_t len) {
  std::string s;
  try {
    if (in && out && in->struct_size >= 2 * sizeof(uint32_t) && out->struct_size >= 2 * sizeof(uint32_t)) {
      const ss_budget_in v = versioned(in, ts::budget_in_defaults, "ss_budget_plan_json input");
      ss_budget_out o{};  // an older caller's output: read up to its struct_size, the rest zero
      std::memcpy(static_cast<void*>(&o), out, std::min<size_t>(out->struct_size, sizeof o));
      s = ts::budget_plan_json(v, o);
    }
  } catch (...) {
    s.clear();
  }
  if (buf && len) {
    const size_t n = std::min(s.size(), len - 1);
    std::memcpy(buf, s.data(), n);
    buf[n] = '\0';
  }
  return s.size();
}
ss_status ss_budget_ledger_create(uint64_t vram_total_bytes, uint64_t ram_total_bytes, ss_budget_ledger** out) {
  return guard([&] {
    need(out != nullptr, "ss_budget_ledger_create: null output");
    *out = ts::ledger_create(vram_total_bytes, ram_total_bytes);
  });
}
void ss_budget_ledger_free(ss_budget_ledger* l) { ts::ledger_free(l); }
ss_status ss_budget_ledger_add(ss_budget_ledger* l, ss_budget_kind kind, const char* name, uint64_t bytes) {
  return guard([&] { ts::ledger_add(l, kind, name, bytes); });
}
ss_status ss_budget_ledger_sub(ss_budget_ledger* l, ss_budget_kind kind, const char* name, uint64_t bytes) {
  return guard([&] { ts::ledger_sub(l, kind, name, bytes); });
}
ss_status ss_budget_ledger_observe_device(ss_budget_ledger* l, uint64_t measured_used_bytes) {
  return guard([&] { ts::ledger_observe_device(l, measured_used_bytes); });
}
ss_status ss_budget_ledger_observe(ss_budget_ledger* l, const char* stage, uint64_t device_used_bytes,
                                   uint64_t host_used_bytes) {
  return guard([&] { ts::ledger_observe(l, stage, device_used_bytes, host_used_bytes); });
}
int ss_budget_ledger_within_caps(const ss_budget_ledger* l) {
  try {
    return l && ts::ledger_within_caps(l) ? 1 : 0;
  } catch (...) {
    return 0;
  }
}
ss_status ss_budget_ledger_stats(const ss_budget_ledger* l, ss_budget_stats* out) {
  return guard([&] {
    need(out && out->struct_size >= sizeof(uint32_t), "ss_budget_ledger_stats: null output or struct_size not set");
    const ss_budget_stats x = ts::ledger_stats(l);
    const uint32_t n = std::min<uint32_t>(out->struct_size, uint32_t(sizeof x));
    std::memcpy(static_cast<void*>(out), &x, n);
    out->struct_size = n;
  });
}

// Device profiles (devprof*.cpp).
void ss_devprof_detect_opts_defaults_sized(ss_devprof_detect_opts* o, uint32_t size) {
  sized_defaults(o, size, devprof_detect_defaults);
}
ss_status ss_devprof_detect(const ss_devprof_detect_opts* o, ss_devprof** out) {
  return guard([&] {
    need(out != nullptr, "ss_devprof_detect: null output");
    *out = nullptr;
    const ss_devprof_detect_opts v = versioned(o, devprof_detect_defaults, "ss_devprof_detect options");
    ts::devprof::DetectOptions d;
    d.flags = v.flags;
    const char* root = v.root;
    if (!root && !(v.flags & SS_DEVPROF_NO_ENV)) root = std::getenv("STRIX_DEVICE_PROFILE_ROOT");
    d.root = root && *root ? root : "/";
    d.override_path = v.override_path ? v.override_path : "";
    d.cache_dir = v.cache_dir ? v.cache_dir : "";
    auto r = std::make_unique<ss_devprof>();
    r->p = ts::devprof::detect(d);
    *out = r.release();
  });
}
ss_status ss_devprof_from_json(const char* text, size_t len, ss_devprof** out) {
  return guard([&] {
    need(text && out, "ss_devprof_from_json: null argument");
    *out = nullptr;
    auto r = std::make_unique<ss_devprof>();
    r->p = ts::devprof::from_json(parse_input(text, len, "device profile"));
    *out = r.release();
  });
}
ss_status ss_devprof_merge_json(ss_devprof* p, const char* text, size_t len, const char* origin) {
  return guard([&] {
    need(p && text, "ss_devprof_merge_json: null argument");
    ts::devprof::merge(p->p, parse_input(text, len, "device profile override"), origin ? origin : "<text>");
  });
}
void ss_devprof_free(ss_devprof* p) { delete p; }
ss_status ss_devprof_to_json(const ss_devprof* p, char** out, size_t* len) {
  std::string s;
  const ss_status st = guard([&] {
    need(p != nullptr, "ss_devprof_to_json: null profile");
    s = ts::devprof::to_text(p->p);
  });
  return st != SS_OK ? st : give_text(s, out, len);
}
ss_status ss_devprof_hash(const ss_devprof* p, char out[17]) {
  return guard([&] {
    need(p && out, "ss_devprof_hash: null argument");
    std::memcpy(out, ts::devprof::hash(p->p).c_str(), 17);
  });
}
ss_status ss_devprof_probe_report(const ss_devprof* p, const char* host, char** out, size_t* len) {
  std::string s;
  const ss_status st = guard([&] {
    need(p && host && *host, "ss_devprof_probe_report: null profile or empty host");
    const auto& q = p->p;
    const double g = double(uint64_t(1) << 30);
    double disk = 0;
    for (const auto& n : q.nvme) disk = std::max(disk, n.read_gbps);
    ts::Json ds = ts::Json::array();
    for (size_t i = 0; i < q.devices.size(); ++i) {
      const auto& d = q.devices[i];
      ts::Json j = ts::Json::object();
      j["id"] = ts::Json::string(d.id.empty() ? std::string(host) + ":" + std::to_string(i) : d.id);
      j["kind"] = ts::Json::string(d.api);
      j["name"] = ts::Json::string(d.name);
      j["memory_gib"] = ts::Json::number(double(d.memory_bytes) / g);
      j["host"] = ts::Json::string(host);
      j["ordinal"] = ts::Json::number(uint64_t(i));
      j["class"] = ts::Json::string(q.cls);
      j["arch"] = ts::Json::string(d.arch);
      if (q.ram_bytes) j["host_ram_gib"] = ts::Json::number(double(q.ram_bytes) / g);
      if (disk > 0) j["disk_read_gbytes_ps"] = ts::Json::number(disk);
      if (d.h2d_gbps > 0) j["h2d_gbytes_ps"] = ts::Json::number(d.h2d_gbps);
      if (!d.driver.empty()) j["driver"] = ts::Json::string(d.driver);
      ds.push(j);
    }
    ts::Json r = ts::Json::object();
    r["devices"] = ds;
    r["links"] = ts::Json::array();  // links between hosts are known once the hosts' reports are put together
    r["device_profile"] = ts::Json::string(ts::devprof::hash(q));
    s = ts::json_write(r);
  });
  return st != SS_OK ? st : give_text(s, out, len);
}
ss_status ss_devprof_get(const ss_devprof* p, ss_devprof_info* out) {
  return guard([&] {
    need(p && out && out->struct_size >= 2 * sizeof(uint32_t), "ss_devprof_get: null argument or struct_size not set");
    const auto& q = p->p;
    ss_devprof_info x{};
    x.detected = q.detected ? 1 : 0;
    x.unified = q.unified ? 1 : 0;
    x.cpu_cores = q.cpu_cores;
    x.n_devices = uint32_t(q.devices.size());
    x.n_links = uint32_t(q.links.size());
    x.n_nvme = uint32_t(q.nvme.size());
    x.generic = q.generic ? 1 : 0;
    x.ram_bytes = q.ram_bytes;
    x.ram_available_bytes = q.ram_available_bytes;
    x.host_floor_bytes = q.host_floor_bytes;
    x.device_reserve_bytes = q.device_reserve_bytes;
    copy_text(x.class_name, q.cls);
    copy_text(x.hash, ts::devprof::hash(q));
    write_sized(out, x);
  });
}
ss_status ss_devprof_limit(const ss_devprof* p, const char* key, uint64_t* value) {
  return guard([&] {
    need(p && key && value, "ss_devprof_limit: null argument");
    const auto it = p->p.limits.find(key);
    ts::require(it != p->p.limits.end(), SS_E_INVALID,
                "ss_devprof_limit: the profile (class " + p->p.cls + ") has no limit " + key);
    *value = it->second;
  });
}
ss_status ss_devprof_get_device(const ss_devprof* p, uint32_t i, ss_devprof_device* out) {
  return guard([&] {
    need(p && out && out->struct_size >= 2 * sizeof(uint32_t),
         "ss_devprof_get_device: null argument or struct_size not set");
    ts::require(i < p->p.devices.size(), SS_E_INVALID,
                "ss_devprof_get_device: device " + std::to_string(i) + " is past the last");
    const auto& d = p->p.devices[i];
    ss_devprof_device x{};
    x.api = d.api == "hip" ? SS_BACKEND_HIP : d.api == "cuda" ? SS_BACKEND_CUDA : SS_BACKEND_CPU;
    x.compute_units = d.compute_units;
    x.wave = d.wave;
    x.lds_bytes = d.lds_bytes;
    x.memory_bytes = d.memory_bytes;
    x.gtt_bytes = d.gtt_bytes;
    x.visible_bytes = d.visible_bytes;
    x.mem_gbps = d.mem_gbps;
    x.h2d_gbps = d.h2d_gbps;
    x.cc_major = d.cc_major;
    x.cc_minor = d.cc_minor;
    x.pcie_gen = d.pcie_gen;
    x.pcie_width = d.pcie_width;
    copy_text(x.name, d.name);
    copy_text(x.arch, d.arch);
    copy_text(x.id, d.id);
    write_sized(out, x);
  });
}
ss_status ss_devprof_budget(const ss_devprof* p, uint32_t device, ss_budget_in* in) {
  return guard([&] {
    need(p && in && in->struct_size >= 2 * sizeof(uint32_t), "ss_devprof_budget: null argument or struct_size not set");
    // a caller whose struct predates SS_BUDGET_UNIFIED cannot plan one pool: two independent caps of the pool's size
    // would let device and host each take all of it
    ts::require(!p->p.unified || in->struct_size >= offsetof(ss_budget_in, unified) + sizeof(uint32_t),
                SS_E_INVALID,
                "ss_devprof_budget: a unified-memory profile needs an ss_budget_in with the unified field "
                "(SS_BUDGET_UNIFIED); this caller's struct predates it");
    ss_budget_in v = versioned(in, ts::budget_in_defaults, "ss_devprof_budget input");
    ts::devprof::budget(p->p, device, v);
    // back into the caller's struct up to its size
    const uint32_t n = std::min<uint32_t>(in->struct_size, uint32_t(sizeof v));
    v.struct_size = in->struct_size;
    std::memcpy(static_cast<void*>(in), &v, n);
  });
}
void ss_devprof_topology_in_defaults_sized(ss_devprof_topology_in* in, uint32_t size) {
  sized_defaults(in, size, topology_in_defaults);
}
ss_status ss_devprof_topology(const ss_devprof* const* profiles, uint32_t n_profiles, const ss_devprof_topology_in* in,
                              ss_devprof_topology_out* out) {
  return guard([&] {
    need(profiles && in && out && out->struct_size >= 2 * sizeof(uint32_t),
         "ss_devprof_topology: null argument or out->struct_size not set");
    const ss_devprof_topology_in v = versioned(in, topology_in_defaults, "ss_devprof_topology input");
    std::vector<const ts::devprof::Profile*> boxes;
    for (uint32_t i = 0; i < n_profiles; ++i) boxes.push_back(profiles[i] ? &profiles[i]->p : nullptr);
    ss_devprof_topology_out x;
    const bool ok = ts::devprof::topology(boxes, v, x);
    write_sized(out, x);
    if (!ok) ts::fail(SS_E_CAPACITY, x.why);
  });
}
void ss_devprof_piece_in_defaults_sized(ss_devprof_piece_in* in, uint32_t size) {
  sized_defaults(in, size, piece_in_defaults);
}
ss_status ss_devprof_piece_rows(const ss_devprof* p, const ss_devprof_piece_in* in, uint32_t* rows) {
  return guard([&] {
    need(p && in && rows, "ss_devprof_piece_rows: null argument");
    *rows = 0;
    const ss_devprof_piece_in v = versioned(in, piece_in_defaults, "ss_devprof_piece_rows input");
    *rows = ts::devprof::piece_rows(p->p, v);
  });
}


// ---- placement (tierstream/ts_place.h) ---------------------------------------------------------------------------
ss_status ts_place(const ss_recipe* r, const char* route, const char* probe_json, size_t probe_len,
                   const char* components_json, size_t components_len, const ss_desc* desc, const char* usage_json,
                   size_t usage_len, const char* context_json, size_t context_len, char** out_json, size_t* out_len,
                   char** explain, size_t* explain_len) {
  ts::PlaceResult res;
  ss_status st = guard([&] {
    need(r && route && probe_json && out_json, "ts_place: null argument");
    ts::Binding b = ts::recipe_bind(r->s.effective(), parse_input(probe_json, probe_len, "probe"));
    ts::Components c;
    ts::PlaceInput in;
    if (components_json) {
      c = ts::components_from_json(parse_input(components_json, components_len, "components"));
      in.components = &c;
    }
    if (desc) in.desc = &desc->d;
    ts::UsageDoc usage;
    if (usage_json) {
      usage = ts::usage_from_json(parse_input(usage_json, usage_len, "usage"));
      in.usage = &usage;
    }
    ts::ContextDoc context;
    if (context_json) {
      context = ts::context_from_json(parse_input(context_json, context_len, "context"));
      in.context = &context;
    }
    in.recipe = &r->s.effective();
    in.effective_sha256 = r->s.effective_sha256();
    in.route = route;
    in.binding = &b;
    res = ts::place(in);
    if (!res.errors.empty()) refuse_place(res);
  });
  return st != SS_OK ? st : give_place(res, out_json, out_len, explain, explain_len);
}

ss_status ts_placement_verify(const ss_recipe* r, const char* route,
                                const char* placement_json, size_t placement_len,
                                const char* probe_json, size_t probe_len,
                                const char* components_json, size_t components_len, const ss_desc* desc,
                                const char* usage_json, size_t usage_len,
                                const char* context_json, size_t context_len, char** out_json, size_t* out_len) {
  ts::Json stored;
  ss_status st = guard([&] {
    need(r && route && probe_json && components_json && placement_json && out_json,
         "ts_placement_verify: null argument");
    stored = ts::placement_from_json(parse_input(placement_json, placement_len, "placement"));
    auto identity = [&](const std::string& field, const std::string& value, bool present = true) {
      const ts::Json* saved = stored.find(field);
      ts::require(present ? saved && saved->is_string() && saved->text == value : !saved, SS_E_RECIPE,
                  "PL_E_STALE " + field + ": input differs from saved placement");
    };
    // Check identities before feasibility: an updated build/recipe/probe may no longer admit the old workload.
    identity("effective_sha256", r->s.effective_sha256());
    identity("route", route);
    const ts::Components c = ts::components_from_json(parse_input(components_json, components_len, "components"));
    identity("engine", c.engine);
    identity("build_sha256", c.build_sha256);
    identity("model_sha256", c.model_sha256);
    identity("desc_sha256", c.desc_sha256);
    identity("receipts_sha256", c.receipts_sha256, !c.receipts_sha256.empty());
    identity("components_sha256", c.sha256);
    if (desc) {
      const std::string text = ts::json_write(ts::desc_to_json(desc->d));
      identity("desc_sha256", ts::sha256_hex(text.data(), text.size()));
    }
    identity("usage_sha256", usage_json ? ts::usage_from_json(parse_input(usage_json, usage_len, "usage")).sha256 : "",
             usage_json != nullptr);
    identity("context_sha256", context_json ? ts::context_from_json(parse_input(context_json, context_len, "context")).sha256 : "",
             context_json != nullptr);
    ts::Binding binding;
    try {
      binding = ts::recipe_bind(r->s.effective(), parse_input(probe_json, probe_len, "probe"));
    } catch (const ts::Error& e) {
      ts::fail(SS_E_RECIPE, std::string("PL_E_STALE devices: probe binding differs: ") + e.what());
    }
    const ts::Json* devices = stored.find("devices");
    ts::require(devices && devices->is_array(), SS_E_RECIPE, "PL_E_STALE devices: missing array");
    for (size_t i = 0; i < devices->arr.size(); ++i) {
      const ts::Json& device = devices->arr[i];
      const std::string prefix = "devices[" + std::to_string(i) + "]";
      const ts::Json* set = device.find("set");
      ts::require(set && set->is_string(), SS_E_RECIPE, "PL_E_STALE " + prefix + ".set");
      const auto* members = binding.of(set->text);
      ts::require(members && members->size() == 1, SS_E_RECIPE, "PL_E_STALE " + prefix + ".set");
      const auto& member = (*members)[0];
      for (const auto& kv : std::vector<std::pair<std::string, std::string>>{
               {"kind", member.kind}, {"phys", member.phys}, {"uuid", member.uuid}, {"pci", member.pci},
               {"name", member.name}, {"host", member.host}, {"arch", member.arch},
               {"driver", member.driver}, {"platform", member.platform}}) {
        const ts::Json* saved = device.find(kv.first);
        ts::require(saved ? saved->is_string() && saved->text == kv.second : kv.second.empty(), SS_E_RECIPE,
                    "PL_E_STALE " + prefix + "." + kv.first + ": probe identity differs");
      }
    }
  });
  if (st != SS_OK) return st;
  char* planned = nullptr;
  st = ts_place(r, route, probe_json, probe_len, components_json, components_len, desc,
                usage_json, usage_len, context_json, context_len, &planned, nullptr, nullptr, nullptr);
  if (st != SS_OK) return st;
  std::string canonical;
  st = guard([&] {
    ts::placement_verify(stored, ts::json_parse(planned));
    canonical = ts::json_write(stored);
  });
  ss_free(planned);
  return st != SS_OK ? st : give_text(canonical, out_json, out_len);
}

ss_status ts_solve(const ss_recipe* r, const char* route, const char* probe_json, size_t probe_len,
                   const char* inputs_json, size_t inputs_len, char** out_json, size_t* out_len, char** table,
                   size_t* table_len) {
  return ts_solve_pick(r, route, probe_json, probe_len, inputs_json, inputs_len, nullptr, nullptr, nullptr,
                        out_json, out_len, table, table_len);
}

ss_status ts_solve_pick(const ss_recipe* r, const char* route, const char* probe_json, size_t probe_len,
                        const char* inputs_json, size_t inputs_len, const char* row_id, char** overrides,
                        size_t* overrides_len, char** out_json, size_t* out_len, char** table, size_t* table_len) {
  std::string doc, tab, ov;
  ss_status st = guard([&] {
    need(r && route && probe_json && inputs_json && out_json, "ts_solve: null argument");
    need(!row_id || (*row_id && overrides), "ts_solve_pick: needs row_id and overrides output");
    const ts::Json sv = ts::solve(r->s, route, parse_input(probe_json, probe_len, "probe"),
                                  parse_input(inputs_json, inputs_len, "solver inputs"), row_id ? row_id : "",
                                  row_id ? &ov : nullptr);
    doc = ts::json_write(sv);
    if (table) tab = ts::solve_table(sv);
  });
  if (st != SS_OK) return st;
  char *d = nullptr, *t = nullptr, *o = nullptr;
  size_t dl = 0, tl = 0, ol = 0;
  st = give_text(doc, &d, &dl);
  if (st == SS_OK && table) st = give_text(tab, &t, &tl);
  if (st == SS_OK && row_id) st = give_text(ov, &o, &ol);
  if (st != SS_OK) {
    std::free(d);
    std::free(t);
    std::free(o);
    return st;
  }
  *out_json = d;
  if (out_len) *out_len = dl;
  if (table) {
    *table = t;
    if (table_len) *table_len = tl;
  }
  if (row_id) {
    *overrides = o;
    if (overrides_len) *overrides_len = ol;
  }
  return SS_OK;
}

ss_status ts_place_from_flags(const char* probe_json, size_t probe_len, const char* components_json,
                              size_t components_len, int argc, const char* const* argv, char** out_json,
                              size_t* out_len, char** explain, size_t* explain_len) {
  ts::PlaceResult res;
  ss_status st = guard([&] {
    need(probe_json && components_json && out_json && (argc == 0 || argv), "ts_place_from_flags: null argument");
    std::vector<std::string> args;
    for (int i = 0; i < argc; ++i) args.push_back(argv[i] ? argv[i] : "");
    const ts::Components c = ts::components_from_json(parse_input(components_json, components_len, "components"));
    res = ts::place_from_flags(parse_input(probe_json, probe_len, "probe"), c, args, nullptr);
    if (!res.errors.empty()) refuse_place(res);
  });
  return st != SS_OK ? st : give_place(res, out_json, out_len, explain, explain_len);
}

}  // extern "C"

// Adaptive memory plan glue (adapt_capi.cpp, include/tierstream/ts_adapt.h): the same error handling and handles.
ss_status ts_capi_guard(const std::function<void()>& f) { return guard(f); }
ss_status ts_capi_text(const std::string& s, char** out, size_t* len) { return give_text(s, out, len); }
ts::Ctx* ts_capi_ctx(ss_ctx* c) { return c ? c->c.get() : nullptr; }
const ts::Desc* ts_capi_desc(const ss_desc* d) { return d ? &d->d : nullptr; }
