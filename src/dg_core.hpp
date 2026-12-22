// Device-gated decode mode: the cache state machine (docs/design.md §3.7), free of any device API. A transport
// performs the copies, publications and events; the CUDA one is dg_cuda.cu, the tests script their own.
//
// Every gated unit (key = unit_base[g] + unit) has one authoritative home: a slot of one arena shared by all gated
// layers, or a pinned block. Inside a token the core only ADDS table entries (-1 -> slot), on the stream that copied
// the bytes; evictions happen at the boundary, and so do the D2H write-backs unless they are deferred (wb_defer: the
// service issues them part by part after served layers, the next boundary issues what is left). Port of
// wdsrtx's StreamCache (ds41/rtx-replica a8cccdc7, src/cuda/ds41_stream_cache.cpp).
#pragma once

#include <atomic>
#include <exception>
#include <stdexcept>
#include <cstdint>

#include "tierstream/ts.h"
#include "dg_proto.hpp"
#include "dg_score.hpp"
#include "strix_stream/ss_capture.h"
#include <deque>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ts {

// What the core asks of the device. Streams are the core's own; an event is an opaque handle from event_create.
class DgTransport {
 public:
  enum Stream { kDem = 0, kPf = 1, kD2h = 2, kDemB = 3 };
  // One service thread submits each expert (all parts, publication and source event)
  // to a single lane. The primary stream remains the release point for both lanes.
  // True when the device has dedicated concurrent H2D and D2H copy engines (asyncEngineCount >= 2),
  // so kD2h write-backs do not need to serialize behind kDem's post_ready_ev_.
  virtual bool full_duplex() const { return false; }
  virtual void* demand_fence() { return nullptr; }
  Stream demand_stream() {
    if (!demand_fence()) return kDem;
    alternate_ = !alternate_;
    if (alternate_) return kDem;
    secondary_pending_ = true;
    return kDemB;
  }
  void join_demand() {
    if (!secondary_pending_) return;
    void* ev = demand_fence();
    record(ev, kDemB);
    wait(kDem, ev);
    secondary_pending_ = false;
  }

 private:
  bool alternate_ = false, secondary_pending_ = false;

 public:
  virtual ~DgTransport() = default;
  virtual void h2d(Stream s, int32_t slot, int32_t block) = 0;  // every part, block -> slot
  virtual void d2h(int32_t slot, int32_t block) = 0;            // every part, slot -> block, on kD2h
  // Reset movement. Block -1 is a dedicated one-unit host staging buffer, also accepted by h2d/d2h.
  // d2d and h2h complete before returning; the core synchronizes h2d/d2h before reusing a source.
  virtual void d2d(int32_t src, int32_t dst) = 0;
  virtual void h2h(int32_t src, int32_t dst) = 0;
  virtual void d2h_part(Stream s, int32_t slot, int32_t block, uint32_t part) = 0;  // one part, slot -> block
  virtual uint32_t parts() const = 0;                     // parts per unit (>= 1)
  virtual uint64_t part_bytes(uint32_t part) const = 0;  // a part's bytes (write-back accounting)
  // slot_of[key] = v after everything enqueued on s so far (a release: system fence, then the write).
  virtual void write_entry(Stream s, uint32_t key, int32_t v) = 0;
  virtual void signal_ready(uint32_t g, uint32_t seq) = 0;  // ready[g] = seq on kDem, a release too
  // Layer tokens: lm_ready[part] = seq on kDem, a release too. Default: not supported by this transport.
  virtual void signal_ready_part(uint32_t part, uint32_t seq);
  virtual void* event_create() = 0;
  virtual void event_destroy(void* ev) = 0;
  virtual void record(void* ev, Stream s) = 0;
  virtual void wait(Stream s, void* ev) = 0;  // device-side
  virtual bool done(void* ev) = 0;            // host query: the last record completed
  virtual void event_sync(void* ev) = 0;
  virtual void sync(Stream s) = 0;
  virtual void upload_table(const int32_t* table, uint32_t n) = 0;  // the whole table on kDem, then sync
  // Only n disjoint key ranges (ranges[2i] = the first key, ranges[2i + 1] = the count): table[first, first + count)
  // -> the device table on kDem, then sync (n = 0: the sync alone). No entry outside the ranges is written.
  virtual void upload_table_ranges(const int32_t* table, const uint32_t* ranges, uint32_t n) = 0;
  // Diagnostics (dg_diag): a timing mark on kDem, which = 0 before the first demand copy of layer g, 2 after the
  // first fetched unit's copies (if any), 1 after its ready. Only called for a layer with a non-zero mask. Default:
  // nothing.
  virtual void diag_mark(uint32_t g, int which) {
    (void)g;
    (void)which;
  }
  // dg_diag at the boundary (no device work may be added there): after the token's streams are synced; then once
  // the boundary's write-backs (n > 0) are enqueued on kD2h. Default: nothing.
  virtual void diag_reset() {}
  // dg_flush_ready at runtime (between tokens; default: not supported by this transport, ignored)
  virtual void set_flush_ready(bool) {}
  virtual void diag_boundary() {}
  virtual void diag_writebacks_issued() {}
  // winpf: push the stream's queued work to the GPU now (under WDDM a copy can otherwise sit in the driver's batch until
  // a later submission, i.e. until after the demand it was meant to precede). Never waits. Default: nothing.
  virtual void flush(Stream s) { (void)s; }
  // Three-tier (disk_tier): the unit's bytes from its file into host block `block` (every part, the block layout),
  // synchronously. Blocks [blocks, blocks + disk_staging) are the staging buffers, -1 the reset staging buffer. The
  // core guarantees no copy reads the block meanwhile. Default: unsupported.
  virtual void read_unit(uint32_t key, int32_t block);
  // The same read, asynchronous (disk_queue > 1): begin starts it and returns a handle; end waits for it, rethrows its
  // error and returns its own read time in ns (0: begin's host time was the read). Several reads may be in flight, each
  // into its own block; the core ends every begun read exactly once, oldest first, before any copy reads its block.
  // Default: begin is the synchronous read_unit, end does nothing.
  virtual void* read_unit_begin(uint32_t key, int32_t block) {
    read_unit(key, block);
    return nullptr;
  }
  // UMA may read straight into the reserved slot. Other transports stage as usual.
  virtual bool stages_payload() const { return true; }
  virtual void* read_slot_begin(uint32_t key, int32_t block, int32_t /*slot*/) {
    return read_unit_begin(key, block);
  }
  virtual uint64_t read_unit_end(void* handle) {
    (void)handle;
    return 0;
  }
  // A host query: true once the read finished (its end does not block). Default: true (begin read synchronously).
  virtual bool read_unit_done(void* handle) {
    (void)handle;
    return true;
  }
  // Landings (dg_landing_blocks): the same verified read into landing block `block` (blocks + disk_staging + i), queued
  // behind every demand read the transport has not started yet. Ended and queried as read_unit_begin's handles (an
  // end of one still queued starts it first). Default: read_unit_begin.
  // Transports without timed waits fall through to the normal blocking join.
  virtual bool wait_slice(void*) { return true; }
  virtual bool disk_idle() { return true; }
  virtual uint64_t finish_slot_read(void* handle, uint64_t* demanded) {
    (void)demanded;
    return read_unit_end(handle);
  }
  virtual void promote_read(void*) {}
  virtual void* read_landing_begin(uint32_t key, int32_t block) { return read_unit_begin(key, block); }
  // A landing read that is not running (never started, still queued behind the cap; or a chunked one that yielded its
  // reader part-way) is dropped: true = nothing will be written into its block any more and the handle is gone (never
  // ended); false = it runs (or finished): end it as usual. Never throws. Default: false (every read starts at its
  // begin).
  virtual bool read_unit_cancel(void* handle) noexcept {
    (void)handle;
    return false;
  }
  // A chunked landing read (dg_landing_chunk) yields its reader to demand reads between chunks and can stop part-way.
  // How it ended: aborted = read_landing_abort stopped it before its end (its block holds partial bytes: never copied),
  // aborted_bytes = the bytes not read; yields = the times it gave its reader to a demand read.
  struct LandingEnd {
    uint64_t predicted = 0, inherited = 0, demanded = 0;
    uint64_t aborted_bytes = 0;
    uint32_t yields = 0;
    bool aborted = false;
  };
  // read_unit_end of a landing read, *end filled. Default: read_unit_end (never aborted, no yield).
  virtual uint64_t read_landing_end(void* handle, LandingEnd* end) {
    *end = LandingEnd{};
    return read_unit_end(handle);
  }
  // read_unit_cancel of a landing read, *end filled when true (a read that yielded part-way: the bytes it never read).
  // Default: read_unit_cancel.
  virtual bool read_landing_cancel(void* handle, LandingEnd* end) noexcept {
    *end = LandingEnd{};
    return read_unit_cancel(handle);
  }
  // A landing read the core drops while it runs (its layer passed) stops at its next chunk (the transport may also
  // let it run to its end); still ended as usual (read_landing_end: aborted). Never throws. Default: nothing.
  virtual void read_landing_abort(void* handle) noexcept { (void)handle; }
  // DMA captures the physical address at submission. Only logical ownership moves.
  virtual void swap_host_blocks(int32_t, int32_t) { throw std::logic_error("host swap unsupported"); }
  // Layer leases (ss_dg_lease_layer): record ev on a foreign (engine) stream, after everything enqueued on it so far;
  // copy a lease's id -> slot map (n int32) into device map buffer `index` on kDem, ordered after the stream's earlier
  // work (the transport keeps its host staging valid until that copy landed). Default: not supported.
  virtual void record_on(void* ev, void* stream);
  virtual void upload_lease_map(uint32_t index, const int32_t* map, uint32_t n);
};

// dg_diag: the host time of the last boundary's phases (end_token), microseconds.
struct DgBoundaryTimes {
  double sync_us = 0;    // kDem + kPf synchronize
  double select_us = 0;  // admissions, collect, victim selection
  double upload_us = 0;  // the table upload (includes its synchronize)
  double issue_us = 0;   // enqueueing the write-backs
  uint32_t writebacks = 0;
  uint64_t boundaries = 0;  // boundaries timed since open
};

struct DgConfig {
  std::vector<uint32_t> n_units;   // per gated layer
  uint32_t persistent_slots = 0;   // R + spare: slots [0, persistent_slots)
  uint32_t bank_slots = 0;         // B per bank: slots [persistent_slots, persistent_slots + 2B)
  uint32_t blocks = 0;
  uint32_t spare_target = 0;
  uint32_t prefetch_reserve = 0;
  bool prefetch_reserve_auto = false;  // the reserve follows the spare target: min(24, spare_target / 4)
  uint32_t prefetch_per_layer = 4;
  uint32_t prefetch_per_token = 48;
  // dg_wb_defer: write-backs deferred into the next token, issued on kDem right after a layer's ready (or on kD2h
  // behind a post-ready event: wb_on_d2h), wb_layer_bytes of credit per served layer (0 = the first part's bytes),
  // while fewer than wb_max_outstanding bytes are in flight (0 = two units' bytes).
  bool wb_defer = false;
  bool wb_on_d2h = false;
  uint64_t wb_layer_bytes = 0;
  uint64_t wb_max_outstanding = 0;
  // Scored eviction (SS_POLICY_SCORED, docs/design.md §3.8): the boundary's victims in score order instead of the
  // recency tail. Integer weights out of 1000 (sum 1000); max_ids = the most ids one export can hold (the unions).
  DgScoring scored;
  bool prefill_ring = false;
  uint32_t prefill_promote_max = 16, prefill_hot_protect_pct = 60;
  bool hotpin = false;  // DG_HOTPIN, resolved at open
  bool scored_auto = false;
  bool boundary_score = false;  // context: bounded selection of eligible keys; false keeps the public reference
  uint32_t w_trans = 700, w_freq = 200, w_rec = 100;
  uint32_t max_ids = 64;
  // Three-tier placement (ss.h SS_DG_DISK_TIER). disk_tier: place() may leave keys file-homed (Home::File) and a
  // boundary drops pinned units to their files (their recency order) to free blocks for write-backs. home_blocks: the
  // blocks place() gives to non-device keys (the plan's pinned units; the rest of `blocks` are spares); exact (0 = no
  // pinned home; ignored without disk_tier, where every non-device key takes a block). disk_staging: staging buffers
  // (block indices blocks..blocks + n - 1). disk_prefetch: prefetches may read file-homed keys. inclusive: device keys that may keep their block as a clean
  // copy after a promotion (0 = exclusive). disk_queue: file reads in flight at once (bounded by disk_staging too);
  // 0 or 1 = each read finishes inside its fetch, before its copy is enqueued (the synchronous reads).
  bool disk_tier = false;
  bool disk_prefetch = false;
  uint32_t home_blocks = 0;
  uint32_t disk_staging = 0;
  uint32_t inclusive = 0;
  uint32_t disk_queue = 16;
  // dg_no_admit: a demand miss is served through a bank slot (pinned block or file -> bank) and released at the
  // boundary, its home unchanged; no prefetch is issued and no boundary evicts. Placement changes only through rounds,
  // make_resident and seed. Needs bank_slots >= max_ids (a layer's distinct misses).
  bool no_admit = false;
  // dg_clean_evict (three-tier only: no effect without disk_tier): a device victim that would need a block while none
  // is free goes to its file (no copy: the file holds its bytes) instead of a pinned unit being dropped to its file to
  // free one; with a free block it is written back as before. Placement only (boundary, make_resident, rounds).
  bool clean_evict = false;
  bool file_backed = false;  // discard cold victims even with free blocks
  // dg_pf_revert_unused: at every boundary a prefetched unit its token did not use (not kept) goes back to its source
  // (its block, or its file) with no copy, as winpf's revert_unused does in a hinted window. Placement only.
  bool pf_revert = false;
  // dg_pf_strict_admit: a prefetch takes a free slot only while more are free than max(prefetch_reserve,
  // spare_target), so it never takes a spare slot this token's demand misses need.
  bool pf_strict = false;
  // DG_PF_LEGACY: the prediction admission before SS_DG_PF_ADMIT (no ahead skip of plain predictions, drain_layer ends
  // every prefetch read of its layer, a full read queue ends the oldest reads)
  bool pf_legacy = false;
  // dg_landing_blocks (three-tier only): a prediction of a file-homed unit reads it into one of landing_blocks pinned
  // landing blocks (block indices blocks + disk_staging ..), never a slot; a demand then copies it from there (no file
  // read). landing_ttl 0: a landing its target layer did not demand goes back to its file right after that layer's
  // demand (a prediction for a layer already served is not issued); N >= 1: a landing not demanded for N boundaries
  // goes back to its file. landing_blocks 0 = off (no landing).
  uint32_t landing_blocks = 0;
  uint32_t landing_ttl = 0;
  // dg_bank_keep (three-tier only; no effect with no_admit): a demand file miss served through a bank slot is read
  // into a pinned block (a free one, else the least recently homed pinned unit's, dropped to its file) instead of a
  // staging buffer, and that block is its home when the bank releases it: a RAM unit at the recency head, not its file.
  // 2: the same, the kept unit entering the pinned recency list at its middle instead of its head.
  uint32_t bank_keep = 0;
};

struct DgStats {
  uint64_t tokens = 0, lookups = 0, misses = 0, covered = 0, fetched = 0, prefetched = 0, prefetch_used = 0;
  uint64_t resurrected = 0, bank_serves = 0, collected_mid = 0, evicted = 0, evict_short = 0, writebacks_done = 0;
  uint64_t stalled = 0, pred_invalid = 0;
  // design rev 3.4 §11.6 (the replica's definitions): covered = masked occurrences on the device or coming at service
  // time; covered_waits = the demand stream's waits on a prefetch's copies; predicted = deduplicated valid predicted
  // ids; predicted_true = unique ids of a layer found in the prediction made at the layer before; miss_layers =
  // gated layers with >= 1 miss, per token.
  uint64_t covered_waits = 0, predicted = 0, predicted_true = 0, miss_layers = 0;
  // wb_defer: victims deferred at a boundary; cancelled before any part was submitted (also counted in resurrected);
  // finished early for a demand without a free slot; still (partly) unsubmitted at the next boundary. Bytes: every
  // write-back copy submitted (both modes), completed (collected), never copied (cancelled, or the unsent parts of a
  // partly submitted victim resurrected), submitted by a boundary's flush; the host's waits of the forced path.
  uint64_t wb_deferred = 0, wb_cancelled = 0, wb_forced = 0, wb_boundary_flushed = 0;
  uint64_t expert_d2h_bytes = 0;
  uint64_t wb_issued_bytes = 0, wb_completed_bytes = 0, wb_cancelled_bytes = 0, wb_boundary_flushed_bytes = 0;
  uint64_t wb_forced_wait_ns = 0;
  // winpf: window hints; prior (gated layers < P, between tokens) and l+1 (in-token) prefetch
  // copies issued, used by their token, late (a demand of their token waited for their copies), reverted (unused, back
  // to the host block at the boundary); l+1 candidates ranked, priced out by their bucket's precision.
  uint64_t winpf_hints = 0, winpf_hint_rows = 0, prior_issued = 0, prior_used = 0, prior_late = 0, prior_reverted = 0;
  uint64_t l1_candidates = 0, l1_issued = 0, l1_used = 0, l1_late = 0, l1_reverted = 0, l1_priced_out = 0;
  uint64_t l1_skipped_ahead = 0;  // l+1 predictions not served: layer l+1 had already exported (its demand covers)
  uint64_t prior_budget_stops = 0;  // window hints whose prior prefetches stopped at the copy-engine byte budget
  // scored eviction: boundaries that fed the recency order instead (invalid score metadata: should never happen);
  // victims taken in score order; layers scored and the candidates they ranked; transition increments a saturated
  // cell refused; the service's scoring time
  uint64_t score_fallbacks = 0, scored_victims = 0, score_layers = 0, score_candidates = 0, score_saturated = 0;
  uint64_t score_ns = 0;
  // the service: layers whose ranking waited for a later layer (the device was ahead), and the ranking time spent
  // after the last gated layer was served (on the terminal path)
  uint64_t score_deferred = 0, score_last_ns = 0;
  // three-tier (ss_dg_stats): file reads (and their bytes / host time), reads that waited for a staging buffer, pinned
  // units dropped to their file for a write-back block, device victims dropped to their file, clean copies kept at a
  // promotion, evictions of clean-copy units (no write-back). disk_read_ns sums the reads' own times; disk_wait_ns is
  // the host's wall time waiting for reads to finish (overlapped reads: below the sum); disk_overlapped = reads begun
  // while another one was still in flight; disk_carried (bytes) = reads ended in a later call than their fetch's (a
  // prefetch read that overlapped the rest of the layer's service, or a window's prior read the start of the token).
  uint64_t cold_bypass = 0, ram_promotions = 0, hot_protected_skips = 0;
  uint64_t disk_reads = 0, disk_read_bytes = 0, disk_read_ns = 0, disk_stage_waits = 0, disk_drops = 0;
  uint64_t disk_discards = 0, inclusive_kept = 0, inclusive_drops = 0;
  uint64_t disk_wait_ns = 0, disk_overlapped = 0, disk_carried = 0, disk_carried_bytes = 0;
  uint64_t disk_max_in_flight = 0;  // the most file reads in flight at once since open (a gauge)
  // make_resident (ss_dg_make_resident): units copied in (from a pinned block or a file), device units it evicted, the
  // bytes it copied in, its host time. Its copies, reads and evictions count nowhere else (not misses, fetches,
  // prefetches, evictions, write-backs or file reads).
  uint64_t resident_units = 0, resident_evicted = 0, resident_bytes = 0, resident_ns = 0;
  // placement rounds (ss_dg_round): rounds run, units whose home they changed (promoted, demoted, dropped), the bytes
  // they moved (file reads + H2D + write-backs), their host time, rounds that stopped at a cancellation. Their copies,
  // reads and write-backs count nowhere else.
  uint64_t round_count = 0, round_units = 0, round_bytes = 0, round_ns = 0, round_cancelled = 0;
  // dg_clean_evict: device victims dropped to their file without a copy because no block was free, and their bytes:
  // the boundary's (also counted in disk_discards and evicted), make_resident's and rounds' (also in their own
  // resident_evicted / round_units, nowhere else)
  uint64_t clean_drops = 0, clean_drop_bytes = 0;
  // make_resident's own transfers (in resident_* only, as above): file reads ended and their bytes, its wall time in
  // the reads' begin / end calls (a synchronous read is all begin), the bytes it copied host-to-device (pinned or
  // staging -> slot: resident_bytes), the bytes its victims' write-backs copied device-to-host
  uint64_t mkres_file_reads = 0, mkres_file_bytes = 0, mkres_read_ns = 0, mkres_h2d_bytes = 0, mkres_wb_bytes = 0;
  // layer tokens (ss_dg_begin_layer): tokens and parts served; units of other gated layers moved off the device inside
  // a layer token for a demand without a free or bank slot (a synchronous write-back, a clean copy's drop, or a drop
  // to its file); demand units admitted inside a layer token (the demand stream synced) to free their source blocks
  // for those write-backs
  uint64_t lm_tokens = 0, lm_parts = 0, lm_mid_evictions = 0, lm_early_admits = 0;
  // dg_pf_revert_unused: unused prefetches sent back to their block or file at a boundary (winpf's also in
  // prior_reverted / l1_reverted), and their bytes
  uint64_t pf_reverted = 0, pf_revert_bytes = 0;
  // plain predictions skipped because the device had already exported their layer; prefetches dg_pf_strict_admit
  // refused (no free slot above the spare target)
  uint64_t pred_skipped_ahead = 0, pf_strict_refused = 0;
  // the prediction shadow tally (ss_dg_stats.pred_shadow_file_*): file-homed predicted ids, file-homed demanded ids at
  // predicted layers, both; and x the unit bytes
  uint64_t pred_shadow_file_predicted = 0, pred_shadow_file_demanded = 0, pred_shadow_file_hit = 0;
  uint64_t pred_shadow_file_predicted_bytes = 0, pred_shadow_file_demanded_bytes = 0, pred_shadow_file_hit_bytes = 0;
  // dg_landing_blocks: landing reads begun; demands served from a landing block (no file read; late ones included);
  // those whose read was still in flight and their host wait; landings back to their file unused (TTL); advice dropped
  // with no free landing block; bytes landed (completed landing reads; not in disk_read_bytes); landing reads that
  // failed (the unit stays in its file, a later demand reads it)
  uint64_t landing_issued = 0, landing_promoted = 0, landing_late = 0, landing_wait_ns = 0, landing_expired = 0;
  // Completed payload, classified at fragment dispatch. Inherited is a
  // subset of prediction bytes, never additional traffic.
  uint64_t demand_bytes = 0, useful_pred_bytes = 0, wasted_pred_bytes = 0, partial_inherited_bytes = 0;
  uint64_t landing_pruned = 0, landing_aborted_chunks = 0;
  uint64_t landing_dropped_full = 0, landing_read_bytes = 0, landing_failed = 0;
  // landing reads not running (never started, or yielded part-way), cancelled at a boundary, a drain, a reset,
  // destruction or (landing_ttl 0) their target layer (back to their file, no further read; the reads already running
  // are waited for, or at their target layer aborted)
  uint64_t landing_cancelled = 0;
  // landing_ttl 0: landings their target layer did not demand, back to their file after its demand (landed: at once;
  // running: when the read ended, never promoted); predictions not landed because their layer was already served
  uint64_t landing_expired_layer = 0, landing_skipped_passed = 0;
  // chunked landing reads: the times one gave its reader to a demand read; the bytes not read because the core dropped
  // a landing read part-way (stopped at a chunk, or cancelled after a yield: the bytes it read are in landing_read_bytes)
  uint64_t landing_yields = 0, landing_aborted_bytes = 0;
  // dg_bank_keep: demand file misses served through a bank slot read into a pinned block (RAM units at the release);
  // pinned units dropped to their file for one, and those read back from their file within 8 tokens (churn: stats
  // JSON only)
  uint64_t bank_kept = 0, bank_keep_drops = 0, bank_keep_rereads = 0;
  // layer leases (ss_dg_reserve_ring / ss_dg_lease_layer): rings reserved, decode units the reservations evicted, rings
  // returned; leases, the ids they leased, read in place (on the device already), ring hits (a released ring slot still
  // holding the unit: no copy), ring misses (copied into a ring slot) and their bytes, of those read from their file
  // (three-tier) and their bytes; ring-slot reuses whose copy waited (device-side) for an earlier lease's release; the
  // host's waits for the releases at the ring's return; the lease calls' host time. Counted nowhere else.
  uint64_t lease_reserves = 0, lease_reserve_evicted = 0, lease_returns = 0, leases = 0, lease_units = 0;
  uint64_t lease_resident = 0, lease_ring_hits = 0, lease_ring_misses = 0, lease_bytes = 0, lease_disk_reads = 0;
  uint64_t lease_disk_bytes = 0, lease_ring_waits = 0, lease_return_wait_ns = 0, lease_ns = 0;
};

// The exclusive cache's write-backs (ss_exclusive_stats, ss_snapshot_info and the stats JSON): evictions that copied a
// unit back. A cancelled deferred write-back copied nothing; a three-tier drop or a clean copy's drop needs no copy.
inline uint64_t dg_exclusive_writebacks(const DgStats& s) {
  return s.evicted - s.wb_cancelled - s.inclusive_drops - s.disk_discards;
}

// A placement round (ss_dg_round), docs/design.md §3.10.
struct DgRoundIn {
  uint64_t budget_bytes = 0;  // file reads + H2D + write-back bytes the round may move (0 = no limit)
  uint32_t max_units = 96;    // promotions (to the device or to the pinned tier) at most
  double hysteresis = 1.25;   // a candidate replaces a unit only when its count is above hysteresis x that unit's
  double decay = 0.85;        // s = decay x s + hits since the last round
  uint32_t flags = 0;         // none defined (0)
};
struct DgRoundOut {
  uint32_t promoted_to_device = 0, promoted_to_pinned = 0, demoted_from_device = 0, dropped_to_file = 0;
  uint32_t cancelled = 0;
  uint64_t bytes_read = 0, bytes_h2d = 0, bytes_written_back = 0, ns = 0;
};

// Window prefetch (winpf, opt-in). Off = today's behaviour byte for byte.
struct DgWinpf {
  bool enable = false;
  uint32_t prior_layers = 4;   // gated layers 0..P-1 served from the token prior at a window hint
  uint32_t prior_cap = 1;      // prior prefetches per gated layer per hint call (0 = no prior prefetch)
  float prior_pmin = 0.7f;     // admit when P(used by the hinted rows) = 1 - prod(1 - min(1, w p)) >= this
  uint32_t l1_cap = 1;         // l+1 prefetches per gated layer per token (the generic budgets still apply)
  float l1_min_votes = 1.0f;   // weighted row votes an l+1 candidate needs
  float l1_pmin = 0.0f;        // > 0: a (votes, rank) bucket whose online precision is below this is not admitted
  bool revert_unused = true;   // an unused prefetch goes back to its host block at the boundary (no write-back)
  uint32_t top_k = 0;          // ids per row in an export (the engine's top_k); rows = n / top_k, required when on
  uint32_t prior_window_us = 1500;  // copy-engine time the draft step leaves before the next step's first export
  double copy_gbps = 30.0;     // initial copy rate; dg_diag measurements replace it (observe_copy)
};
// tierstream/hint-prior-v1, parsed: per symbol, for gated layers 0..layers-1, k (unit, P(used)) ranked entries.
struct DgPrior {
  uint32_t layers = 0, k = 0;
  std::unordered_map<int32_t, uint32_t> row;  // symbol -> row index
  std::vector<uint32_t> unit;                  // [rows][layers][k], 0xffffffff = none
  std::vector<float> p;                        // [rows][layers][k]
};

// Per gated layer (folded into the context's per-layer stats at each successful boundary).
struct DgLayerCounts {
  uint64_t lookups = 0, misses = 0, fetched = 0, bank_serves = 0, prefetched = 0, prefetch_used = 0, evicted = 0;
};

class DgCore {
 public:
  // File (three-tier only): no slot, no block; its bytes are read from its file when fetched. A Device key may also
  // hold a block (backed: a clean copy, inclusive share); a Coming / Bank key fetched from its file holds none
  // (dg_bank_keep: a Bank key read from its file into a pinned block holds it, its RAM home at the bank's release).
  // Landing / Landed (dg_landing_blocks): a file-homed key whose landing read is in flight / done, holding a landing
  // block (no slot, no block, no entry); its permanent home stays its file (a transient copy, as `backed`).
  enum class Home : uint8_t { Host, Device, Coming, Bank, Evicting, File, Landing, Landed };

  DgCore(const DgConfig& cfg, DgTransport* t);
  ~DgCore();
  DgCore(const DgCore&) = delete;
  DgCore& operator=(const DgCore&) = delete;

  // Open: `residents` (keys, by priority) take slots 0.., every other key a block. The caller fills the bytes
  // (slot_of / block_of) and uploads table() before the first token. Three-tier (disk_tier, `disk` = one flag per key,
  // 1 = the plan's file tier): the non-device keys take home_blocks blocks, plan-pinned keys first, each group in the
  // order of `residents` (the priority list, which names every key), the rest stay file-homed; block numbers follow key
  // order as in the two-tier rule, and the pinned units' recency order is the priority order.
  void place(const std::vector<uint32_t>& residents, const std::vector<uint8_t>* disk = nullptr,
             const std::vector<uint32_t>& fixed = {});
  void capture_bind(ss_dg_capture_sink* s) { capture_ = s; }
  ss_dg_capture_sink* capture_sink() const { return capture_; }
  uint32_t keys() const { return keys_; }
  uint32_t key(uint32_t g, uint32_t unit) const { return base_[g] + unit; }
  uint32_t gated() const { return uint32_t(base_.size() - 1); }
  uint32_t units(uint32_t g) const { return base_[g + 1] - base_[g]; }
  const std::vector<uint32_t>& unit_base() const { return base_; }
  int32_t slot_of(uint32_t k) const { return e_[k].slot; }
  int32_t block_of(uint32_t k) const { return e_[k].block; }
  Home home(uint32_t k) const { return e_[k].home; }
  const std::vector<int32_t>& table() const { return table_; }
  uint32_t on_device() const { return on_device_; }
  uint32_t free_slots() const { return uint32_t(free_slots_.size()); }
  const DgStats& stats() const { return st_; }
  const std::vector<DgLayerCounts>& layer_counts() const { return lc_; }
  uint32_t free_blocks() const { return uint32_t(free_blocks_.size()); }
  bool backed(uint32_t k) const { return e_[k].backed; }      // a device key holding a clean copy in its block
  uint32_t backed_units() const { return backed_; }
  uint32_t file_units() const { return on_file_ + on_land_; }  // file-homed keys (three-tier; landings included)
  // landings: the transport block a Landing / Landed key holds (-1: none), the landed keys, the reads in flight, the
  // free landing blocks (a block whose copy may still read it is not free yet)
  int32_t landing_block_of(uint32_t k) const { return e_[k].land < 0 ? -1 : land_block(e_[k].land); }
  bool has_landings() const { return c_.landing_blocks != 0; }
  // Service thread only. False means retry after demand pressure subsides.
  bool rolling_land(uint32_t g, uint32_t unit);
  uint32_t landing_units() const { return on_land_; }
  uint32_t landings_in_flight() const { return uint32_t(landing_.size()); }
  uint32_t landing_free() const { return uint32_t(free_lands_.size()); }
  uint32_t host_units() const { return on_host_; }             // pinned homes (three-tier: the recency list's length)
  std::vector<uint32_t> host_order() const;                    // three-tier: pinned homes, most recently homed first
  uint32_t deferred() const { return uint32_t(deferred_.size()); }  // victims whose write-back is not recorded yet
  uint32_t deferred_parts_issued() const { return deferred_.empty() ? 0u : deferred_.front().parts_done; }
  uint64_t wb_outstanding_bytes() const { return outstanding_; }  // submitted write-back bytes not collected yet
  uint32_t gated_of(uint32_t k) const;  // the gated layer of a key
  uint32_t reads_in_flight() const { return uint32_t(pending_.size()); }  // file reads begun, copies not enqueued yet
  // The service between exports (inside a token, any time): the oldest reads that already finished get their copies
  // and entries enqueued now (never waits), so a prefetch read carried across calls is copied while the layer computes.
  void poll_reads();

  // ---- inside a token (the service thread) ----
  // run (G flags, NULL = every gated layer): the gated layers this token exports. A layer not exported is not served:
  // no demand, use, recency, score history or prediction of it this token; its units age as unrouted ones (the token's
  // epoch still advances) and the boundary ranks it from its unchanged history.
  void begin_token(uint32_t seq, const std::vector<uint8_t>* run = nullptr);
  bool on_device_or_coming(uint32_t g, uint32_t unit) const;
  // Makes (g, unit) arrive: a copy into a free slot (or a bank slot for a demand), or a resurrection. A prefetch over
  // budget does nothing. Returns true if something was enqueued.
  bool fetch(uint32_t g, uint32_t unit, bool prefetch);
  // A demand miss found coming from a prefetch: the demand stream waits for that unit's copies before ready.
  void cover(uint32_t g, uint32_t unit);
  // A true use (recency + stats); was_miss = its export saw -1.
  void use(uint32_t g, uint32_t unit, bool was_miss);
  // ready[g] = seq (a layer token: the part's ready word), after the demand file reads in flight landed their copies
  void signal(uint32_t g);
  // ---- layer tokens (ss_dg_begin_layer) ----
  // Engine thread, between tokens, before the token's begin: the next token serves only gated layer g, in parts
  // (each part an export of <= max_ids ids with its own ready word). Inside it a demand that finds neither a free
  // nor a bank slot evicts a device unit of ANOTHER gated layer (the token never reads one) with a synchronous
  // write-back. Multipart demands contribute one union to scored history at the boundary. The
  // boundary clears the mode. `kept` = the keys every layer keeps (the context's ss_dg_keep / ss_dg_make_resident
  // sets, the boundary's keep list): a mid-token eviction never takes one, as the boundary's victim selection never
  // does; with no other evictable unit the demand fails as a full token's does (no free slot, no bank slot, no
  // write-back to wait for). Refused (nothing changed) on a poisoned core.
  void set_layer_token(uint32_t g, const std::vector<uint32_t>& kept = {});
  uint32_t layer_token() const { return lm_g_; }
  void set_layer_token_off() {  // a begin that failed before the token opened
    lm_g_ = lm_part_ = kNone;
    lm_kept_.clear();
  }
  // The service, before part k's serve_demand (its ready goes to the part's word).
  void set_part(uint32_t k) {
    lm_part_ = k;
    ++st_.lm_parts;
  }
  // wb_defer: after gated layer g was served (its ready and its prefetches already enqueued), the next deferred
  // write-back parts under the layer's byte credit (a part larger than the credit left still goes: the excess is a
  // debt the next layers repay) and the outstanding cap (finished write-backs are collected first). Nothing after the
  // last gated layer (the boundary's demand-stream sync would wait for it). ahead(), asked before every part: a
  // later layer already exported (the device ran ahead): no more parts, its demand comes first.
  void issue_writebacks(uint32_t g, const std::function<bool()>& ahead = nullptr);
  // The service's work for one exported layer (StreamSite::serve): serve_demand = the masked occurrences in export
  // order (cover a unit on the device or coming, else fetch it), then ready if any; serve_use = recency and stats over
  // the unique ids. serve = both. An id outside the layer throws SS_E_INVALID before any key is computed (the export
  // kernel already aborted the token for it).
  void serve_demand(uint32_t g, const uint32_t* ids, uint32_t n, const DgMask& mask,
                    const std::function<void()>& on_reads = {});
  void serve_demand(uint32_t g, const uint32_t* ids, uint32_t n, uint64_t mask,
                    const std::function<void()>& on_reads = {}) {
    serve_demand(g, ids, n, DgMask::from_u64(mask), on_reads);
  }
  void serve_use(uint32_t g, const uint32_t* ids, uint32_t n, const DgMask& mask);
  void serve_use(uint32_t g, const uint32_t* ids, uint32_t n, uint64_t mask) {
    serve_use(g, ids, n, DgMask::from_u64(mask));
  }
  void serve(uint32_t g, const uint32_t* ids, uint32_t n, uint64_t mask) {
    const DgMask m = DgMask::from_u64(mask);
    serve_demand(g, ids, n, m);
    serve_use(g, ids, n, m);
  }
  // The prediction exported at layer g for layer g + 1: deduplicated, in order, under the prefetch budgets. With
  // winpf on and a window hint for this token: n_export = layer g's exported ids (rows = n_export / top_k, both n's
  // must be multiples: SS_E_BACKEND otherwise), ranked by weighted row votes, then by the best rank; ahead = layer g + 1
  // already exported (nothing is issued: its demand covers). Landings on: a predicted file-homed unit (any branch, and
  // window_hint's priors) lands instead of a prefetch (a landing block, no slot, outside the prefetch budgets and
  // l1_cap). Multi-token advice refreshes recency and can replace a completed older prediction.
  void serve_prediction(uint32_t g_next, const uint32_t* pred, uint32_t n, uint32_t n_export = 0, bool ahead = false);
  // Test-only fault injection (tests/test_dg.cpp, the model checker): each must be caught.
  enum Mutation { kNoMutation = 0, kEntryBeforeCopy, kNoCover, kEarlyEventRecycle, kNoBankUnpublish,
                  kEarlySourceFree, kFreeResurrectedSlot, kEarlyWritebackBlock, kReevictPending,
                  kEarlyDeferredSlot, kRecordBeforeLastPart, kRevertKeepsEntry, kSeedNoPfSync,
                  kIgnoreKeep, kStaleList, kNoUnionSave, kSkipRank, kStageNoWait, kUnmarkedEntry };
  void set_mutation(int m) {
    drain_pending();
    mut_ = m;
  }

  // ---- boundary (the engine thread, the device done with the token) ----
  // Drains the token's copies, returns bank units to their blocks, collects write-backs, evicts LRU victims (never a
  // key in keep) until free + pending (in flight or deferred) reaches spare_target, uploads the table, then issues the
  // write-backs: the ones still deferred from the last boundary, then this boundary's (or defers these).
  void end_token(const std::vector<uint32_t>& keep, uint32_t rows = 1);
  void set_deferred(bool enable);
  void commit_admit(const ts_dg_unit* ids, unsigned n, const std::vector<uint32_t>& kept);
  ts_dg_admit_stats admit_stats() const { return admit_; }
  void set_policy(uint32_t policy);  // drained, between tokens; resets learning, retains placement / recency
  uint32_t policy() const { return c_.scored ? (c_.scored_auto ? 2u : 1u) : 0u; }
  // Between tokens: HOST keys into free slots (no eviction, no bank), synchronously. Returns how many moved.
  uint32_t seed(const std::vector<uint32_t>& keys);
  void prune_predictions(uint32_t g, const uint32_t* keep, uint32_t n);
  void predict_landings(uint32_t g, const uint32_t* ids, uint32_t n, uint32_t n_export);
  uint32_t borrow_arena_tail(uint64_t minimum);
  void return_arena_tail();
  bool leased() const { return borrowed_ != 0; }
  void bind_tiers(uint8_t* tiers);
  void prefetch_landings(int g, const int32_t* ids, int n);

  // Between tokens (ss_dg_make_resident): every unit of gated layer g in `units` (distinct, in range) on the device
  // when it returns, its entry uploaded. `other_kept` = the keys every layer keeps, g's current set included (never
  // victims; keys in `units` are not counted). Refused with SS_E_CAPACITY before anything changes when units + distinct
  // other_kept + spare_target > persistent_slots, when the persistent slots that are free or hold an eligible victim
  // cannot take the missing units, or (two-tier) when there is neither a free slot nor a free block to start with.
  // Then: drain (every read, copy and write-back finished and collected), units of g already on the device (or coming)
  // stay, the others take free slots, else evict eligible device units (not in `units`, not in other_kept) in the
  // policy's order (LRU: the recency tail; scored / auto: the boundary's score order) with the boundary's lower-tier
  // rules (a clean copy back to its block, a write-back into a free block, three-tier: a pinned unit dropped to its
  // file for that block, else the victim to its file), then copy in from the pinned block, a landed unit's landing
  // block (freed once kDem is synced, as a pinned source) or the file (a staging
  // buffer: up to disk_queue reads in flight, bounded by disk_staging; the finished ones end first, in any order, then
  // the oldest; a staging buffer is reused only after the read holding it ended), new units most recent. No clean copy
  // is kept. Counted only in the resident_* and mkres_* stats. Transactional per
  // copy: a home changes only after its copy and entry were accepted, a source block / victim slot is freed only after
  // its stream was synced. A read failure (the device fine) re-establishes the cache (the units moved so far stay, the
  // table uploaded); any device failure poisons the core (poisoned(): every token, reset and make_resident refused)
  // with its host records still one consistent ownership.
  struct ResidentResult {
    uint32_t copied = 0, evicted = 0;
  };
  ResidentResult make_resident(uint32_t g, const std::vector<uint32_t>& units, const std::vector<uint32_t>& other_kept,
                               const std::vector<uint32_t>* weights = nullptr);
  const std::vector<uint32_t>& resident_victims() const { return res_victims_; }  // test hook: the last call's victims
  // ---- placement rounds (ss_dg_round, docs/design.md §3.10), the engine thread between tokens ----
  // The decayed counts first (s = decay x s + the unit's exports since the last round, counted by serve_use from the
  // unique ids of every exported layer: the ids the scored tables see; no device work), then the moves in rank order:
  // (a) a pinned unit to the device, into a free slot while the device holds fewer than persistent_slots - spare_target
  // - kept (distinct `kept` keys) - coming units, else in place of the coldest device unit when its count is above
  // hysteresis x that unit's; the demoted unit goes back to its block (a clean copy) or is written back into a free
  // block (on kD2h with wb_on_d2h, else on kDem; three-tier without a free block: the coldest pinned unit is dropped to
  // its file for it); (b) three-tier: a file unit read (up to disk_queue reads in flight) into the block of the coldest
  // pinned unit, which is dropped to its file, when its count is above hysteresis x that unit's. Never a kept unit, a
  // unit coming, or one with a write-back pending; a unit with a zero count is never promoted. max_units bounds the
  // promotions, budget_bytes the bytes (a move that does not fit stops its phase). Transactional as make_resident: a
  // home changes only after its copy (and entry) was accepted and its stream synced; a cancellation seen after a copy
  // drops it (its slot / block freed, its source keeps its home). Entries uploaded before it returns. A read failure
  // (SS_E_IO) leaves the cache consistent (the moves committed so far stay, the table uploaded); any device failure
  // poisons the core. Counted only in the round_* stats.
  DgRoundOut round(const DgRoundIn& in, const std::vector<uint32_t>& kept);
  // Any thread: the round in progress stops at its next unit boundary (cancelled = 1). No effect between rounds: a
  // round is in progress from the entry of round() (before its argument checks) until it returns, and only then is the
  // request recorded (running -> cancel); round() resets the state to idle on every exit.
  void cancel_round() {
    int running = kRoundRunning;
    round_state_.compare_exchange_strong(running, kRoundCancel, std::memory_order_acq_rel);
  }
  // Between tokens: the decayed counts of `keys` (finite, >= 0), e.g. from a routing profile; every key checked first.
  void seed_round_counts(const std::vector<uint32_t>& keys, const std::vector<float>& counts);
  const DgRoundOut& last_round() const { return last_round_; }  // also after a failure (zero after a refusal)
  double round_count(uint32_t k) const { return rs_[k]; }
  uint32_t round_hits(uint32_t k) const { return rhits_[k]; }  // exports since the last round
  // Test hook: called at every unit boundary of a round (after its cancellation check), with the moves so far.
  void set_round_probe(std::function<void(uint32_t)> f) { round_probe_ = std::move(f); }
  // Between tokens: every deferred write-back submitted, then every stream synchronized (landing reads ended first:
  // landed, or back to their file on a failure; every landing block a copy read is free again).
  // ---- layer leases (ss_dg_reserve_ring / ss_dg_lease_layer / ss_dg_release_layer / ss_dg_return_ring) ----
  // Between tokens, engine thread. A large-piece prefill borrows n persistent slots as a prefill ring: reserve_ring
  // drains, then takes n slots out of the free list, evicting device units ONCE (only if the free slots are fewer
  // than n; never a key in `kept`; the policy's order, make_resident's lower-tier rules; counted in
  // lease_reserve_evicted only). While a ring is reserved no token, layer token, make_resident, seed, reset, policy
  // change or window hint runs (SS_E_INVALID): nothing moves a device unit, so every lease reads residents in place.
  // lease_layer(g, ids | all, cap): every requested unit of g readable on the device: one already there (Device, or a
  // landed prior prefetch) at its slot (no copy), a released ring slot still holding it at that slot (a ring hit, no
  // copy), any other one copied into a ring slot not held by an active lease (pinned block -> slot; three-tier: file ->
  // staging buffer -> slot, as a demand miss), untagged and least recently released slots first; a slot whose earlier
  // lease's consumer may still read it is written only after that release's event (kDem waits on it, device-side).
  // No table entry, home, recency or score changes: the decode cache never sees the ring. The map (one int32 per unit
  // of g: a slot, -1 = not leased) is uploaded into map buffer `index`, then `ready` is recorded on kDem. Refused before
  // anything changes: no ring (SS_E_INVALID), g already leased or kMaxLeases active (SS_E_INVALID), more ring slots
  // than are not held by active leases or than cap (> 0) allows (SS_E_CAPACITY). release_layer(index, stream): the
  // lease's ring slots go back to the ring (tagged with their units, for hits), each to be overwritten only after an
  // event recorded on `stream` now (nullptr: the caller's consumers are finished); no write-back (weights are
  // immutable). return_ring: every lease released (else SS_E_INVALID), the host waits for every release event and kDem,
  // the ring slots become free slots again (the decode residency lost is at most n, re-warmed by later misses).
  static constexpr uint32_t kMaxLeases = 8;
  struct RingResult {
    uint32_t slots = 0, evicted = 0;
  };
  RingResult reserve_ring(uint32_t n, const std::vector<uint32_t>& kept);
  void return_ring();
  struct LeaseResult {
    uint32_t index = 0, g = 0, leased = 0, resident = 0, hits = 0, misses = 0, waits = 0;
    void* ready = nullptr;
    const int32_t* map = nullptr;  // units(g) entries, valid until the release
  };
  LeaseResult lease_layer(uint32_t g, const std::vector<uint32_t>& ids, bool all, uint32_t cap);
  void release_layer(uint32_t index, void* stream);
  // Sizing (no change): the slots a ring could take now (free + write-backs in flight + evictable units not in kept;
  // two-tier: the dirty victims bounded by the free blocks), the free slots, the largest gated layer, the most units
  // of one gated layer not on the device now, and the most over `depth` consecutive gated layers (whole layers).
  struct RingSizing {
    uint32_t reservable = 0, free_slots = 0, max_layer_units = 0, max_layer_need = 0, plan = 0;
  };
  RingSizing ring_sizing(uint32_t depth, const std::vector<uint32_t>& kept) const;
  bool ring_on() const { return ring_on_; }
  uint32_t ring_size() const { return uint32_t(ring_.size()); }
  uint32_t ring_free() const;     // ring slots no active lease holds
  uint32_t leases_active() const;
  int32_t ring_slot(uint32_t i) const { return ring_[i].slot; }  // test hooks
  uint32_t ring_key(uint32_t i) const { return ring_[i].key; }
  const std::vector<int32_t>& lease_map(uint32_t index) const { return leases_[index].map; }
  bool lease_active(uint32_t index) const { return index < kMaxLeases && leases_[index].active; }
  uint32_t lease_layer_of(uint32_t index) const { return leases_[index].g; }
  void* lease_ready(uint32_t index) const { return leases_[index].ready; }

  // Between tokens: every deferred write-back submitted, then every stream synchronized.
  void drain();
  // Between tokens, with exclusive ownership. Restore the immutable place() blueprint; copies only misplaced units.
  // Counters remain lifetime counters. A failed reset poisons the core; the owning context must also be poisoned.
  void reset_open();
  // Between tokens: write-back deferral on / off (dg_wb_defer at runtime; off submits the deferred ones first).
  void set_wb_defer(bool on);
  // The device-resident keys (home Device) by scored frequency, then recency (persist: a usage / residency file
  // written at shutdown seeds the next open's placement).
  std::vector<uint32_t> residency() const;
  std::vector<uint32_t> seed_order() const;
  std::vector<uint32_t> seed_order_with_counts(std::vector<uint64_t>* counts_out) const;
  void set_epoch_scale(uint32_t scale);
  uint32_t epoch_scale() const { return epoch_scale_; }
  uint32_t frequency_interval() const { return frequency_interval_; }
  bool wb_defer() const { return c_.wb_defer; }
  // Between tokens: dg_clean_evict at runtime (from the next victim on; reset_open restores the open's setting).
  void set_clean_evict(bool on);
  // Changed-range table uploads (the held-layer overlap contract): on while some layer is held; off = the whole
  // table per upload, as before (one copy; the decode boundary's cost unchanged).
  void set_range_uploads(bool on) {
    range_uploads_ = on;
    if (!on) uploaded_valid_ = false;
  }
  bool clean_evict() const { return c_.clean_evict; }
  // Between tokens: dg_pf_revert_unused at runtime (from the next boundary on; reset_open restores the open's setting).
  void set_pf_revert(bool on);
  bool pf_revert() const { return c_.pf_revert; }
  bool reset_failed() const { return reset_failed_; }
  // A reset or a make_resident failed on the device: the core refuses every token, reset and make_resident.
  bool poisoned() const { return reset_failed_; }
  // Test-only semantic comparison: excludes sequence domain, event handles, dead scratch and lifetime counters.
  bool same_open_state(const DgCore& other) const;
  // Teardown only (noexcept, no device call): drops the deferred write-backs nothing was submitted for yet. A partly
  // submitted one's copies are drained by the caller's stream syncs before any memory is freed. The core is not
  // used afterwards (its evicting keys have no record).
  uint32_t abandon_writebacks() noexcept;
  // Every key in exactly one home, every slot / block / event accounted once, table == homes, LRU == device set.
  // Throws ts::Error(SS_E_BACKEND) naming the first broken rule.
  void check() const;

  // Test-only (qualification of the rare paths): demand misses take at most free_per_token free slots per token and
  // every boundary also evicts the evict_recent most recently used keys. 0, 0 = off.
  void set_pressure(uint32_t free_per_token, uint32_t evict_recent);
  // Between tokens (design rev 3.4 §11.8): the spare target takes effect at the next boundary, the budgets from the
  // next token's prefetches. spare_target <= persistent_slots (the caller bounds it by the billed spares).
  void set_spare_target(uint32_t n);
  void set_prefetch_budget(uint32_t per_layer, uint32_t per_token);
  uint32_t spare_target() const { return c_.spare_target; }
  // ---- window prefetch (winpf), between tokens ----
  void set_winpf(const DgWinpf& w);
  const DgWinpf& winpf() const { return wp_; }
  void set_prior(DgPrior&& p) {
    drain_pending();
    prior_ = std::move(p);
  }
  const DgPrior& prior() const { return prior_; }
  // The next window's rows (symbol = token id, weight in [0, 1]): appended to the rows hinted since the last boundary;
  // issues the prior prefetches of gated layers 0..P-1 now.
  void window_hint(const int32_t* symbols, const float* weights, uint32_t rows);
  // dg_diag: the device time of one unit's copies (the least queued first copy of a token): the copy-rate estimate the
  // prior budget uses (exponential average).
  void observe_copy(double unit_ms);
  uint32_t hinted_rows() const { return uint32_t(win_sym_.size()); }
  // Between tokens: forget the next window's hinted rows (a layer token follows; prior copies already issued stay).
  void drop_window_hint() {
    win_sym_.clear();
    win_w_.clear();
  }
  uint32_t coming() const {  // units whose copy is enqueued and not admitted yet (test hook)
    uint32_t n = 0;
    for (uint32_t k : coming_) n += e_[k].home == Home::Coming ? 1u : 0u;
    return n;
  }
  double copy_gbps() const { return rate_gbps_; }
  // The l+1 buckets' learning state lives as long as the context (ss_stats_reset does not touch it), as scored
  // eviction's tables (scored.md 8.4).
  uint32_t prefetch_reserve() const { return c_.prefetch_reserve; }
  void set_diag(bool on) {
    drain_pending();
    diag_ = on;
  }
  const DgBoundaryTimes& boundary_times() const { return bt_; }

  // ---- scored eviction (c_.scored; docs/design.md §3.8) ----
  // Open only, after place() and before the first token: the profile's transition counts (dg_score.hpp format,
  // checked against units and identity; SS_E_INVALID otherwise). They are also the reset_open state.
  void load_profile(const void* data, uint64_t len, const std::string& identity);
  const std::string& profile_provenance() const { return prov_; }
  // The service, right after gated layer g was served (ready, prediction, write-back slice): ranks layer g's device
  // and coming units by (score, demand epoch, recency stamp) from this token's union of g. Nothing when not scored.
  void score_layer(uint32_t g);
  bool scored() const { return c_.scored; }
  // The service's ranking schedule (counters only): a layer deferred behind a later one, the terminal ranking time.
  void note_score_deferred() { ++st_.score_deferred; }
  void add_score_last_ns(uint64_t ns) { st_.score_last_ns += ns; }
  struct ScoreCand {
    uint64_t s, epoch, stamp;
    uint32_t key;
  };
  // Test hooks: the last boundary's accepted victims (both policies, in acceptance order), a call at the boundary right
  // before victim selection (after admissions, bank returns and collection), and the scored state.
  const std::vector<uint32_t>& last_victims() const { return victims_; }
  void set_boundary_probe(std::function<void()> f) { probe_ = std::move(f); }
  size_t pending_writebacks() const;  // deferred + non-discarded recorded write-backs (the boundary's pending)
  bool wb_pending(uint32_t k) const { return e_[k].wb_pending; }
  uint64_t lru_stamp(uint32_t k) const { return e_[k].lru_stamp; }
  uint32_t heat(uint32_t k) const { return frequency(k); }
  uint64_t demand_epoch(uint32_t k) const { return e_[k].demand_epoch; }
  uint64_t epoch() const { return epoch_; }
  uint64_t stamp_counter() const { return stamp_; }
  void set_stamp_counter(uint64_t v) { stamp_ = v; }  // test only: start near the limit
  static constexpr uint64_t kStampLimit = UINT64_MAX - (uint64_t(1) << 40);  // checked before every phase that pushes
  uint32_t score_cell(uint32_t g, uint32_t r, uint32_t e) const { return sc_[g].T[size_t(r) * units(g) + e]; }
  uint64_t score_rowsum(uint32_t g, uint32_t r) const { return sc_[g].rowsum[r]; }
  const std::vector<ScoreCand>& score_list(uint32_t g) const { return sc_[g].list; }
  uint64_t score_list_epoch(uint32_t g) const { return sc_[g].list_epoch; }

 private:
  static constexpr uint32_t kNone = 0xffffffffu;
  ss_dg_capture_sink* capture_ = nullptr;
  struct Entry {
    Home home = Home::Host;
    int32_t slot = -1;   // Device / Coming / Bank / Evicting
    int32_t block = -1;  // Host / Coming (source, held) / Bank (home) / Evicting (write-back destination)
    uint32_t prev = kNone, next = kNone;
    bool in_list = false;
    bool wb_pending = false;    // a write-back of its slot is in flight (Evicting, or resurrected)
    bool via_prefetch = false;  // Coming on the prefetch stream: a demand covers it through pf_done
    bool used = false;          // prefetched and then used this token (stats)
    uint8_t pf_kind = 0;        // winpf: 0 = generic / demand, 1 = prior, 2 = l+1
    bool pf_late = false;       // winpf: a demand waited for this prefetch's copies
    uint8_t pf_bucket = 0;      // winpf: the l+1 (votes, rank) bucket
    std::exception_ptr landing_error;
    uint64_t score_epoch = 0, touch_epoch = 0;
    uint64_t dropped_epoch = 0;
    uint32_t heat = 0, fast_heat = 0, landing_index = 0;
    uint16_t hits = 0;  // distinct demand epochs, retained even at Home::File
    bool prefill = false;  // borrowed persistent slot, reclaim before decode victims
    bool transient = false;
    uint64_t demand_epoch = 0;  // scored: the epoch of its last demand use (0 = never; place / seed / prefetch: 0)
    uint64_t lru_stamp = 0;     // scored: the recency list position (unique; larger = nearer the head)
    void* pf_done = nullptr;
    bool backed = false;        // STATE_DUAL_CLEAN: immutable Device also owns its valid Warm block
    bool in_hlist = false;      // three-tier: in the pinned homes' recency list (exactly the Host keys)
    uint32_t hprev = kNone, hnext = kNone;
    int32_t land = -1;          // Landing / Landed: its landing block (0 .. landing_blocks - 1)
    bool rolling = false;  // hold across multipart boundaries until the target layer
    uint64_t prediction_bytes = 0;  // awaiting consumption or expiration
    uint32_t older = kNone, newer = kNone;
    uint32_t cold_index = kNone;
    uint32_t land_age = 0;      // Landed: boundaries passed since it landed
    uint64_t keep_drop = 0;     // dg_bank_keep: tokens + 1 when dropped to its file for a kept read (0 = not)
    bool keep_mid = false;      // dg_bank_keep 2: a kept read, homed at the middle of the pinned list at its release
    bool hfront = false;        // three-tier: in the first half of the pinned recency list (hmid_ its last key)
  };
  struct Writeback {
    uint32_t key;
    int32_t slot, block;
    void* done;
    bool discard;  // resurrected: the key kept its slot, the block goes back to the free pool
    uint64_t bytes;  // submitted (a discarded partial write-back: its submitted parts only)
  };
  // wb_defer: a victim whose write-back event is not recorded yet, in victim order. Unsubmitted (parts_done 0) or
  // partly submitted (only the front: parts_done parts accepted, possibly all of them if the record failed). Its
  // completion event exists only once it moved to wbs_: collect() never queries a deferred record.
  struct Deferred {
    uint32_t key;
    int32_t slot, block;
    uint32_t parts_done;
    uint64_t bytes;  // submitted so far
  };

  void unlink(uint32_t k);
  void push_front(uint32_t k);
  void* event();
  uint32_t collect();
  void submit_part(Deferred& d);
  void* record_deferred_front(bool discard);  // its event after its submitted parts; into wbs_
  void* finish_deferred_front();             // the front's remaining parts, then record_deferred_front(false)
  void force_free_slot();
  int32_t take_bank_slot(uint32_t g);
  bool hotpin() const { return c_.hotpin && c_.disk_tier && c_.scored && !(spec_mode_ ? original_no_admit_ : c_.no_admit); }
  uint32_t frequency(uint32_t k) const;
  uint32_t effective_freq(uint32_t k) const;
  uint32_t decayed(const Entry& x, uint32_t heat, uint32_t half_life) const;
  int32_t promote_block(uint32_t prior, bool first_touch = false);
  static constexpr uint32_t demand_weight = 10000;
  static constexpr uint32_t kMaxPromptWeight = 65535;
  static constexpr uint32_t kFirstTouchHostFloor = demand_weight / 4;
  void touch(uint32_t k);
  std::vector<uint32_t> touched_;
  void erase_landing(size_t i);
  uint32_t device_floor_ = kNone;
  uint32_t current_layer_ = 0;
  uint32_t frequency_interval_ = 128;
  uint32_t epoch_scale_ = 0;
  int32_t warm_block();
  int32_t keep_block();  // dg_bank_keep: a bank file miss's block (-1: a staging buffer)
  void write_entry(DgTransport::Stream s, uint32_t k, int32_t v);
  void set_entry(uint32_t k, int32_t v);  // the mirror's entry, marked for the next upload (dg_core.cpp)
  void clear_marks();
  void upload();  // the marked layers' ranges, then the kDem sync
  struct Publication { DgTransport::Stream lane; uint32_t key; int32_t slot; };
  bool fetch_impl(uint32_t g, uint32_t unit, bool prefetch, bool budgeted, Publication* defer = nullptr);
  void serve_prediction_impl(uint32_t g_next, const uint32_t* pred, uint32_t n, uint32_t n_export, bool ahead);
  void copy_in(DgTransport::Stream s, uint32_t k, int32_t slot, int32_t src);  // h2d + entry (kEntryBeforeCopy order)
  // three-tier, overlapped file misses: the reads begun and not ended, oldest first. Ending a record enqueues what its
  // fetch would have enqueued after the read: the copy, the entry, the staging buffer's event, a prefetch's event.
  // drain_pending(n) ends the n oldest (all by default); end_reads / drain_through end only the records they select,
  // in any position (the others stay in flight, in order). A failed read returns its key to its file (fetch undone);
  // the first error is rethrown after every selected record was ended.
  struct Pending {
    uint32_t key;
    int32_t slot, stage;
    DgTransport::Stream s;
    bool prefetch, bank, free_counted;  // free_counted: a demand that took a free slot (demand_free_used_)
    void* handle;
    uint64_t entry;  // the public call that began it (entries_)
  };
  void drain_pending(size_t n = SIZE_MAX);
  void end_reads(const std::function<bool(const Pending&)>& pick, const std::function<void()>& poll = {});
  void drain_through(const std::function<bool(const Pending&)>& f);  // the records f accepts (only those)
  void drain_demand();               // every demand record
  void drain_key(uint32_t k);        // k's record
  void drain_layer(uint32_t g, const uint32_t* ids, uint32_t n, const std::function<void()>& poll);  // every demand record, layer g's routed prefetches
  void enter();                      // a public entry point: counted, the demand records drained
  void undo_pending(const Pending& p);
  DgTransport::Stream finish_pending(const Pending& p);
  bool evict_other_layer(uint32_t g, uint32_t candidate);  // layer tokens: one device unit of a gated layer != g back to a free block
  void apply_wb_defer();
  void issue_prior();  // window_hint's prior prefetches
  void stamp_room(const char* what) const;  // scored: the stamp counter may take one more phase of pushes
  // three-tier: the pinned homes' recency list (disk_tier only), a key leaving the device for its lower home (its
  // block if it holds one, else its file), a block freed by dropping the least recently homed pinned key to its file,
  // the next staging buffer (waits for its last copy)
  void hpush(uint32_t k);
  void hpush_tail(uint32_t k);
  void hpush_mid(uint32_t k);  // dg_bank_keep 2: after the first half of the pinned recency list (O(1): hmid_)
  void hbalance();              // the first half's boundary after a push or an unlink (moves by one key at most)
  void hunlink(uint32_t k);
  void finish_source(Entry& x, std::vector<int32_t>& released);
  void to_lower(uint32_t k, bool cold = false);  // cold: a pinned home goes to the recency tail (dropped first)
  // skip (make_resident): keys never dropped; count = false: not counted in disk_drops
  uint32_t coldest_host(const std::vector<uint8_t>* skip = nullptr) const;
  void drop_host(uint32_t k, bool count);
  bool drop_host_coldest(const std::vector<uint8_t>* skip = nullptr, bool count = true);
  // dg_clean_evict: a device victim without a free block goes to its file (three-tier), no pinned unit displaced
  bool clean_victim(uint32_t k, const std::vector<uint8_t>* hold = nullptr);
  bool clean_now() const {
    return c_.disk_tier && (c_.hotpin || (c_.clean_evict && (c_.file_backed || free_blocks_.empty())));
  }
  void count_clean() {
    ++st_.clean_drops;
    st_.clean_drop_bytes += unit_bytes_;
  }
  int32_t take_stage();
  // landings (dg_landing_blocks): the transport block of landing block l; a prediction's advice for a unit (true: the
  // landing path took it: a file home lands, a landing is left as it is); a file home's landing read (none with no free
  // landing block); a read ended (false: it failed, the key back to its file); a landing back to its file (no copy, its
  // block free at once); the landing blocks whose last copy landed back to the free list (synced: all of them)
  int32_t land_block(int32_t l) const { return int32_t(c_.blocks + c_.disk_staging) + l; }
  static bool file_homed(Home h) { return h == Home::File || h == Home::Landing || h == Home::Landed; }
  bool advise_land(uint32_t g, uint32_t unit);
  void drain_copies();
  void enqueue_landing(uint32_t k);
  bool land(uint32_t k);  // false only under disk pressure (retry rolling advice)
  bool end_landing(size_t i);
  void join_landing(size_t i, const std::function<void()>& poll = {});
  void end_landings(const std::function<bool(uint32_t)>& pick);  // the records whose key pick accepts, oldest first
  void poll_landings(size_t max = SIZE_MAX);  // the completed ones among the `max` oldest (never blocks)
  void cancel_landings();  // the ones not running: back to their files, no (further) read (landing_cancelled)
  bool cancel_landing(size_t i);  // landing_[i] if not running: true, dropped and back to its file
  // landing_ttl 0: after layer g's demand (ids = its export), its landings it did not demand leave their blocks
  void expire_layer_landings(uint32_t g, const uint32_t* ids, uint32_t n);
  void unland(uint32_t k);
  void unlink_landed(uint32_t k);
  void refresh_landed(uint32_t k);
  uint32_t oldest_ = kNone, newest_ = kNone;
  uint32_t last_res_g_ = kNone;
  uint32_t prompt_last_g_ = kNone;
  void seed_prompt();
  std::vector<uint32_t> prompt_pass_, last_pass_, prompt_heat_, cold_;
  void reclaim_lands(bool synced = false);
  void score_history(uint32_t g);           // scored: serve_use's history update of layer g (union saved first)
  void rank_layer(uint32_t g);              // scored: score_layer's ranking (the public reference lists)
  // scored: the bounded selection of the `need` smallest eligible candidates of every layer, ascending, in select_heap_
  void select_scored(size_t need, const std::function<bool(uint32_t)>& eligible, bool count,
                     bool admission = false);
  void reset_score();                       // scored: the open state of every table (reset_open)
  ScoreCand score_candidate(uint32_t g, uint32_t u, uint64_t denominator, const ScoreCand* cutoff = nullptr) const;
  std::vector<uint32_t> score_window(uint32_t g) const;  // the ring's unions in order, each closed by kNone
  bool cand_less(const ScoreCand& a, const ScoreCand& b) const {
    if (a.s != b.s) return a.s < b.s;
    if (a.epoch != b.epoch) return a.epoch < b.epoch;
    return a.stamp < b.stamp;
  }

  // Captured once by place(), after configuration resolution. No device allocations are replaced at reset.
  DgConfig open_c_;
  std::vector<Entry> open_e_;
  std::vector<int32_t> open_table_, open_free_slots_, open_free_blocks_;
  uint32_t open_head_ = kNone, open_tail_ = kNone, open_on_device_ = 0;
  uint32_t open_hhead_ = kNone, open_htail_ = kNone, open_on_host_ = 0, open_on_file_ = 0;
  uint32_t open_hmid_ = kNone, open_hfront_n_ = 0;
  DgWinpf open_wp_;
  double open_rate_gbps_ = 30;
  bool open_rate_set_ = false, reset_failed_ = false;
  void discard_candidates();
  ResidentResult place_units(uint32_t, const std::vector<uint32_t>&, const std::vector<uint32_t>&,
                             const std::vector<uint32_t>* weights = nullptr);
  bool spec_mode_ = false, original_no_admit_ = false, spec_in_place_ = false;
  uint32_t pending_candidates_ = 0;
  uint32_t last_rows_ = 1;
  ts_dg_admit_stats admit_{};
  std::vector<uint8_t> candidates_;
  std::vector<uint32_t> cached_banks_, cached_stages_, cached_lands_, spec_coming_;
  DgConfig c_;
  DgTransport* t_;
  std::vector<uint32_t> base_;  // unit_base, n_gated + 1
  uint32_t keys_ = 0, slots_ = 0, bank_first_ = 0;
  std::vector<Entry> e_;
  uint32_t borrowed_ = 0;
  uint8_t* tiers_ = nullptr;
  void publish_tier(uint32_t k);
  std::vector<int32_t> table_;
  bool range_uploads_ = false;
  std::vector<uint32_t> mark_lo_, mark_hi_;  // per gated layer: its changed keys since the last upload (lo > hi: none)
  std::vector<uint32_t> ranges_;             // upload's ranges (2 per gated layer, sized at construction)
  // While range uploads run: the device table as last uploaded (or written by write_entry), so check() can prove that
  // every entry that differs from it is marked (no table write bypasses set_entry); not kept otherwise.
  std::vector<int32_t> uploaded_;
  bool uploaded_valid_ = false;
  bool table_dirty_ = false;  // true when set_entry() modified table_ without a matching device write_entry()
  std::vector<int32_t> free_slots_, free_blocks_;
  std::deque<Writeback> wbs_;
  std::deque<Deferred> deferred_;
  DgTransport::Stream wb_stream_ = DgTransport::kDem;  // where deferred parts go
  uint64_t unit_bytes_ = 0, layer_bytes_ = 0, max_outstanding_ = 0, outstanding_ = 0;
  int64_t credit_ = 0;               // issue_writebacks' byte credit (< 0: a debt)
  size_t prev_evict_ = 0;            // victims chosen at the last boundary (the carry bound)
  void* post_ready_ev_ = nullptr;    // wb_on_d2h: kD2h waits for the layer's ready through it
  std::vector<void*> event_pool_;
  std::vector<void*> all_events_;
  std::vector<uint32_t> bank_key_;
  uint32_t bank_seq_[2] = {0, 0}, bank_layer_[2] = {kNone, kNone}, bank_next_[2] = {0, 0};
  std::vector<uint32_t> pf_layer_;
  uint32_t pf_token_ = 0;
  bool pressure_ = false;
  uint32_t pressure_free_ = 0, pressure_recent_ = 0, demand_free_used_ = 0;
  uint32_t head_ = kNone, tail_ = kNone, on_device_ = 0;
  // three-tier: the pinned homes' recency list (head = most recently homed), counts, the staging ring
  uint32_t hhead_ = kNone, htail_ = kNone, on_host_ = 0, on_file_ = 0, backed_ = 0;
  // the pinned recency list's first half: on_host_ / 2 keys from the head (hfront), hmid_ the last of them (kNone: none)
  uint32_t hmid_ = kNone, hfront_n_ = 0;
  std::vector<void*> stage_ev_;  // per staging buffer: its last copy's event (nullptr = unused yet)
  uint32_t stage_next_ = 0;
  // landings: the free landing blocks, the ones a promotion's copy may still read (free once its event completed), the
  // reads in flight (oldest first), each block's Landing / Landed key (kNone: free or busy), the landed key count
  struct LandBusy {
    int32_t land;
    void* ev;
  };
  struct LandRead {
    uint32_t key;
    int32_t land;
    void* handle;
    bool pruned = false;
    bool doomed = false;  // landing_ttl 0: its layer passed undemanded: back to its file when the read ends (aborted: at its
                  // next chunk)
  };
  std::vector<int32_t> free_lands_, open_free_lands_;
  std::vector<LandBusy> land_busy_;
  std::vector<LandRead> landing_;
  std::vector<uint32_t> land_owner_;
  uint32_t on_land_ = 0;
  std::vector<uint32_t> late_;  // serve_demand: the layer's misses whose landing read is still in flight
  std::vector<uint8_t> served_;  // landing_ttl 0: per gated layer, its demand was served this token
  std::deque<Pending> pending_;
  uint64_t entries_ = 0;  // public calls that drained the demand reads (enter)
  std::vector<uint32_t> coming_, banked_;
  std::vector<uint32_t> pred_;     // the deduplicated valid prediction for gated layer pred_layer_
  uint32_t pred_layer_ = kNone;
  uint32_t lm_g_ = kNone, lm_part_ = kNone;  // layer token: its gated layer and the part being served
  std::vector<uint8_t> fixed_;
  bool fixed(uint32_t k) const { return !fixed_.empty() && fixed_[k]; }
  std::vector<uint8_t> lm_kept_;  // layer token: per key, kept by a layer (never a mid-token victim); empty = none
  std::vector<uint8_t> layer_missed_;  // per gated layer, this token
  std::vector<uint8_t> run_;           // per gated layer: exported this token (begin_token)
  // the prediction shadow tally: per gated layer, whether this token predicted it and the file-homed unit ids it
  // predicted (deduplicated); used by the layer's demand, cleared there and at the boundary
  std::vector<uint8_t> shadow_has_;
  std::vector<std::vector<uint32_t>> shadow_file_;
  void shadow_predict(uint32_t g_next, const uint32_t* pred, uint32_t n);
  void shadow_demand(uint32_t g, const uint32_t* ids, uint32_t n);
  // One prompt sweep between token boundaries. Counts outlive slot recycling.
  struct Prompt {
    std::vector<uint32_t> requests, cold;
    std::vector<std::vector<uint32_t>> promoted;
  } prompt_;
  void promote_prompt(uint32_t g, const std::vector<uint32_t>& ids, const std::vector<uint8_t>& want,
                      const std::vector<uint8_t>& other, ResidentResult& result);
  std::vector<uint32_t> res_victims_;  // make_resident's last victims (test hook)
  // placement rounds: the decayed counts, the exports since the last round, the round's state (idle, running, a
  // cancellation requested while running)
  std::vector<double> rs_;
  std::vector<uint32_t> rhits_;
  static constexpr int kRoundIdle = 0, kRoundRunning = 1, kRoundCancel = 2;
  std::atomic<int> round_state_{kRoundIdle};
  DgRoundOut last_round_;
  std::function<void(uint32_t)> round_probe_;
  bool diag_ = false;
  DgBoundaryTimes bt_;
  uint32_t seq_ = 0;
  DgStats st_;
  std::vector<DgLayerCounts> lc_;
  int mut_ = kNoMutation;
  std::vector<uint32_t> uniq_;
  bool layer_exported_ = false;
  // winpf
  DgWinpf wp_;
  DgPrior prior_;
  std::vector<int32_t> win_sym_;
  std::vector<float> win_w_;
  uint64_t prior_bytes_ = 0;  // prior bytes issued for the window being hinted
  double rate_gbps_ = 30.0;
  bool rate_set_ = false;
  // l+1 buckets: rounded votes (0..4) x best rank (0-1, 2-3, 4+); online precision = (hit + 1) / (n + 1)
  double bkt_n_[15] = {}, bkt_hit_[15] = {};
  uint32_t explore_ = 0;  // every 64th priced-out candidate is still admitted (keeps a bucket's estimate alive)
  void rank_predictions(uint32_t g, const uint32_t* pred, uint32_t n, uint32_t n_export, bool account);
  static uint32_t prediction_bucket(float votes, uint32_t rank);
  struct Cand {
    float votes;
    uint32_t rank, unit;
  };
  std::vector<Cand> cand_, pcand_;
  // scored eviction, per gated layer: T (uint32 saturating cells, row-major [r][e]), exact uint64 row sums, ring counts
  // of the last kDgScoreWindow unions, the ring, the previous and this token's union, the ranked candidates
  struct LayerScore {
    std::vector<uint32_t> T, open_T;  // open_T: the profile's cells (empty = zeros)
    std::vector<uint64_t> rowsum;
    std::vector<uint16_t> cnt;
    std::vector<uint32_t> ring;       // kDgScoreWindow x units
    std::vector<uint32_t> ring_len;    // kDgScoreWindow
    uint32_t ring_head = 0, ring_n = 0;
    std::vector<uint32_t> prev, cur;  // unique sorted unions
    uint64_t served = 0;              // the epoch whose union cur holds
    std::vector<ScoreCand> list;      // capacity min(units, persistent slots)
    uint64_t list_epoch = 0;          // the epoch it was ranked in (0 = none)
  };
  std::vector<LayerScore> sc_;
  uint64_t epoch_ = 0, stamp_ = 0, open_stamp_ = 0;
  std::string prov_;
  std::vector<uint32_t> victims_;
  std::vector<uint32_t> heap_, heap_pos_;
  std::vector<ScoreCand> select_heap_;  // at most the needed victims, ordered by the public total order
  std::function<void()> probe_;
  // layer leases: the ring's slots (each: the unit it holds or kNone, the active lease holding it or kNone, its release
  // order, the release events its last readers recorded), per key its ring index (-1), the leases, the release events
  // not known complete (each once; the slots' and leases' lists only point at them)
  struct RingSlot {
    int32_t slot = -1;
    uint32_t key = kNone, lease = kNone;
    uint64_t age = 0;
    std::vector<void*> rel;
  };
  struct LeaseRec {
    bool active = false;
    uint32_t g = kNone;
    std::vector<int32_t> map;
    std::vector<uint32_t> ring;  // ring indices held
    void* ready = nullptr;       // recorded on kDem at each lease of this index
    std::vector<void*> rel;      // the map buffer's last readers
  };
  bool ring_on_ = false;
  std::vector<RingSlot> ring_;
  std::vector<int32_t> ring_of_;
  LeaseRec leases_[kMaxLeases];
  std::vector<void*> releases_;
  uint64_t ring_age_ = 0;
  void prune_releases();
  void no_ring(const char* what) const;
};

}  // namespace ts
