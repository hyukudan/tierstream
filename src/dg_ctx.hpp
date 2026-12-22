// Device-gated decode mode: one context (design rev 3.2). Owns the arena, the slot table, the device and mapped
// control words, the pinned blocks, the core, the transport and the service thread. CUDA only; other builds refuse
// at open after the layout checks.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tierstream/dg_matrix.h"
#include "desc.hpp"
#include "dg_core.hpp"
#include "dg_layout.hpp"
#include "json.hpp"
#include "plan.hpp"
#include "strix_stream/ss.h"

namespace ts {

class DgCtx {
 public:
  uint64_t gate_up_bytes = 0, matrix_generation = 0;
  ts_dg_matrix_callback matrix_callback = nullptr;
  void* matrix_user = nullptr;
  std::vector<ts_dg_matrix_span> matrix_spans;
  virtual void set_matrix_callback(uint64_t, ts_dg_matrix_callback, void*,
                                   std::vector<ts_dg_matrix_span> = {}, unsigned = 0) = 0;
  virtual void deferred(int) = 0;
  virtual void commit_admit(const ts_dg_unit*, unsigned) = 0;
  virtual void admit_stats(ts_dg_admit_stats*) = 0;
  virtual ~DgCtx() = default;
  virtual const DgLayout& layout() const = 0;
  virtual bool poisoned() const = 0;
  virtual void poison() = 0;
  virtual int n_sources() const = 0;
  virtual bool source_direct(int i) const = 0;

  // Host side, the engine thread.
  virtual void begin(const uint32_t* rows, int n_layers) = 0;
  virtual void end(uint32_t rows = 1) = 0;
  // Layer tokens (ss_dg_begin_layer): one gated layer in `parts` part exports.
  virtual void begin_layer(int g, int parts) = 0;
  virtual void set_policy(ss_policy policy) = 0;
  virtual void reset_open() = 0;
  virtual void seed(int layer, const int32_t* units, int n) = 0;
  virtual void keep(int g, const int32_t* ids, int n) = 0;
  virtual void prune_landings(int g, const int32_t* keep, int n) = 0;
  virtual void borrow_arena_tail(uint64_t minimum, void** ptr, uint64_t* bytes, uint32_t* slots) = 0;
  virtual void return_arena_tail() = 0;
  virtual void prefetch_landings(int g, const int32_t* ids, int n) = 0;
  virtual void make_resident(int g, const int32_t* ids, int n) = 0;
  virtual void make_resident_weighted(int g, const int32_t* ids, const uint32_t* weights, int n) = 0;
  // Placement rounds (ss.h SS_DG_ROUNDS): between tokens; the cancellation from any thread.
  virtual void round(const DgRoundIn& in) = 0;
  virtual const DgRoundOut& last_round() const = 0;  // the last round's result (also after a failure)
  virtual void round_cancel() = 0;
  virtual void round_seed_counts(const ss_dg_unit* units, const float* counts, uint32_t n) = 0;
  // Layer leases (ss_dg_reserve_ring / ss_dg_lease_layer / ss_dg_release_layer / ss_dg_return_ring), between tokens.
  virtual void ring_plan(uint32_t depth, ss_dg_ring_sizing* out) = 0;
  virtual uint32_t reserve_ring(uint32_t n) = 0;  // returns the units it evicted
  virtual void return_ring() = 0;
  virtual void lease_layer(int g, const int32_t* ids, int n, uint32_t ring_slots, ss_dg_lease* out) = 0;
  virtual void enqueue_lease_wait(int lease, void* stream) = 0;
  virtual void release_layer(int lease, void* stream) = 0;
  virtual void check_unit(int layer, int unit) = 0;

  // Device side: kernel launchers on the engine's stream (capturable).
  virtual void device_view(ss_dg_device_view* out) const = 0;
  virtual void enqueue_begin(void* stream) = 0;
  virtual void enqueue_export(int g, const int32_t* ids_dev, int n, int n_pred, void* stream) = 0;
  virtual void enqueue_predict(int g, const int32_t* ids_dev, int n, void* stream) = 0;
  virtual void enqueue_wait(int g, void* stream) = 0;
  virtual void enqueue_end(void* stream) = 0;
  virtual void enqueue_export_part(int g, int part, const int32_t* ids_dev, int n, void* stream) = 0;
  virtual void enqueue_wait_part(int g, int part, void* stream) = 0;
  virtual void enqueue_end_layer(void* stream) = 0;

  // Stats: an engine-owned copy folded at each successful ss_end (never the service's live counters), so every call
  // is safe on the engine thread at any time; the snapshot calls are safe on any thread (design rev 3.2 §5).
  virtual void stats(ss_dg_stats* out) const = 0;
  virtual void layer_stats(int layer, ss_layer_stats* out) const = 0;
  virtual ss_layer_stats total() const = 0;
  virtual ss_exclusive_stats exclusive_stats() const = 0;
  virtual void stats_reset() = 0;
  virtual void set_hook(ss_stats_hook h, void* user) = 0;
  virtual Json stats_json() const = 0;
  virtual bool snapshot(ss_layer_stats* total, ss_snapshot_info* info) const = 0;
  virtual bool snapshot_json(Json* out) const = 0;
  virtual void capture_bind(ss_dg_capture_sink* sink, void* user) = 0;
  virtual void timeline(int g, ss_dg_layer_timeline* out) const = 0;
  virtual void boundary_timeline(ss_dg_boundary_timeline* out) const = 0;

  // Test hooks (tests/test_dg_cuda.cu), between tokens: core mutation and pressure, the invariant check, a stream
  // gate (the demand / prefetch stream waits `event` before its next operations), kernel-level mutations (flags:
  // 1 = skip the ready wait, 2 = ss_end skips the completion edge), and stopping the service now.
  virtual void set_budgets(uint32_t spare_target, uint32_t per_layer, uint32_t per_token) = 0;
  virtual void set_sched(uint32_t wb_defer, uint32_t flush_ready) = 0;
  virtual void set_clean_evict(uint32_t on) = 0;
  virtual void set_pf_revert_unused(uint32_t on) = 0;
  virtual void set_epoch_scale(uint32_t scale) = 0;
  virtual uint32_t residency(ss_dg_unit* out, uint32_t cap, bool seed = false, uint64_t* counts_out = nullptr) = 0;
  // Window prefetch (ss.h: Window prefetch), between tokens.
  virtual void winpf_set(const DgWinpf& w) = 0;
  virtual void landing_hint(uint32_t target, const uint32_t* ids, uint32_t n) = 0;
  virtual void window_hint(const int32_t* symbols, const float* weights, uint32_t rows) = 0;
  virtual void test_mutate(int m) = 0;
  virtual void test_pressure(uint32_t free_per_token, uint32_t evict_recent) = 0;
  virtual void test_check() = 0;
  virtual uint32_t test_coming() = 0;
  virtual void test_gate(int stream, void* event) = 0;
  virtual void test_flags(uint32_t flags) = 0;
  virtual void test_stop_service() = 0;

  int gated_index(int layer) const {
    const DgLayout& x = layout();
    return layer >= 0 && size_t(layer) < x.ordinal.size() ? x.ordinal[size_t(layer)] : -1;
  }
};

// tierstream/hint-prior-v1 (ss.h: Window prefetch) for the gated layers of d: every check, then the parsed prior.
DgPrior parse_hint_prior(const void* data, uint64_t len, const Desc& d, const std::vector<int>& gated);
// The identity a prior binds to (32 bytes).
std::string hint_prior_identity(const Desc& d, const std::vector<int>& gated);

// Checks the layout (every refusal), then opens on the options' backend: CUDA only.
std::unique_ptr<DgCtx> open_dg_ctx(const Desc& d, const Plan& p, const ss_options& o);

}  // namespace ts
