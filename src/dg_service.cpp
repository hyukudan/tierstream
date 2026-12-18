// Device-gated decode mode: the service thread (dg_service.hpp). Port of wdsrtx's StreamSite::serve (ds41/rtx-replica
// a8cccdc7, src/cuda/ds41_stream_site.cu), with the library's failure protocol instead of the replica's _Exit.

#include "dg_service.hpp"

#include <algorithm>

#include "errors.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <avrt.h>
#include <timeapi.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SS_PAUSE() _mm_pause()
#else
#define SS_PAUSE() std::this_thread::yield()
#endif

namespace ts {

namespace {

using clock_type = std::chrono::steady_clock;

double us_since(clock_type::time_point a, clock_type::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

#if defined(_WIN32)
// Process-wide facilities (the timer period, the priority class) are shared by every context: the last one to stop
// restores them.
std::mutex g_boost_mu;
int g_timer_refs = 0, g_class_refs = 0;
DWORD g_old_class = 0;
#endif

}  // namespace

DgService::DgService(DgCore* core, const DgMapped& m, const DgServiceConfig& cfg) : core_(core), m_(m), cfg_(cfg) {
  require(cfg_.max_ids >= 1 && cfg_.max_ids <= kDgMaxIds, SS_E_INVALID, "device-gated: max ids outside 1..64");
  ids_.reserve(kDgMaxIds);
  pred_.reserve(kDgMaxIds);
  unranked_.reserve(core_->gated());
  run_next_.assign(core_->gated(), 1);
  run_.assign(core_->gated(), 1);
  last_flag_.assign(core_->gated(), 0);
  tl_.assign(core_->gated(), DgLayerTimeline{});
  tl_done_.assign(core_->gated(), DgLayerTimeline{});  // preallocated: publishing it never allocates
}

DgService::~DgService() { stop_join(); }

// The last token handed over before the thread exists: a begin() that races the thread's start is still served.
void DgService::start() {
  const uint32_t seen = host_seq_.load(std::memory_order_acquire);
  th_ = std::thread([this, seen] { run(seen); });
}

bool DgService::landing_hint(uint32_t target, const uint32_t* ids, uint32_t n) {
  require(core_->has_landings() && target < core_->gated() && n && n <= kDgMaxIds && ids,
          SS_E_INVALID, "device-gated: invalid landing hint or no landing blocks");
  const uint32_t tail = tail_.load(std::memory_order_relaxed);
  if (tail - head_.load(std::memory_order_acquire) > kHints - n) return false;
  for (uint32_t i = 0; i < n; ++i) {
    require(ids[i] < core_->units(target), SS_E_INVALID, "device-gated: landing unit out of range");
    hints_[(tail + i) % kHints] = {target, ids[i]};
  }
  tail_.store(tail + n, std::memory_order_release);
  return true;
}

// One unit per poll. Return to the export flag before issuing any more I/O.
void DgService::pump_hint() {
  const uint32_t head = head_.load(std::memory_order_relaxed);
  if (head == tail_.load(std::memory_order_acquire)) return;
  const Hint h = hints_[head % kHints];
  if (h.target >= first_future_ && (lm_parts_ || run_[h.target]) &&
      !core_->rolling_land(h.target, h.unit)) return;
  head_.store(head + 1, std::memory_order_release);
}

void DgService::begin(uint32_t seq, const std::vector<uint8_t>* run) {
  require(!run || run->size() == run_next_.size(), SS_E_INVALID, "device-gated: the exported layers do not cover the gated layers");
  if (run) std::copy(run->begin(), run->end(), run_next_.begin());
  else std::fill(run_next_.begin(), run_next_.end(), uint8_t(1));
  head_.store(tail_.load());
  first_future_ = 1;
  lm_parts_ = 0;
  host_seq_.store(seq, std::memory_order_release);  // publishes run_next_ (the service reads it after this load)
}

void DgService::begin_layer(uint32_t seq, uint32_t g, uint32_t parts) {
  require(parts >= 1 && parts <= kDgMaxParts && g < core_->gated(), SS_E_INVALID, "device-gated: layer token shape");
  head_.store(tail_.load());
  first_future_ = g + 1;
  lm_g_ = g;
  lm_parts_ = parts;
  host_seq_.store(seq, std::memory_order_release);
}

DgService::State DgService::wait_terminal(uint32_t seq, std::chrono::milliseconds limit) {
  const auto end = clock_type::now() + limit;
  for (uint32_t spins = 0;; ++spins) {
    const uint64_t t = term_.load(std::memory_order_acquire);
    const State s = State(t >> 32);
    if (s == kFailed || s == kStopped) return s;
    if (s == kServed && uint32_t(t) == seq) return kServed;
    if ((spins & 1023u) == 0 && clock_type::now() > end) return kIdle;
    SS_PAUSE();
  }
}

void DgService::stop_join() {
  stop_.store(true, std::memory_order_release);
  if (m_.host_abort) dg_store_release(m_.host_abort, 1);
  if (th_.joinable()) th_.join();
}

std::string DgService::error() const {
  std::lock_guard<std::mutex> lk(err_mu_);
  return err_;
}

void DgService::publish(State s, uint32_t seq) {
  term_.store(uint64_t(s) << 32 | seq, std::memory_order_release);
}

void DgService::fail_with(const std::string& msg) {
  {
    std::lock_guard<std::mutex> lk(err_mu_);
    if (err_.empty()) err_ = msg;
  }
  // the device stops waiting at once: every later wait of the token sees host_abort
  if (m_.host_abort) dg_store_release(m_.host_abort, 1);
}

void DgService::wait_word(const uint32_t* w, uint32_t seq, const char* what, uint32_t g, bool strict, uint32_t last) {
  const auto start = clock_type::now();
  for (uint32_t spins = 0;; ++spins) {
    const uint32_t v = dg_load_acquire(w);
    if (v == seq) return;
    if (strict && v != last)
      fail(SS_E_BACKEND, std::string("device-gated: sequence desync: ") + what + " of gated layer " +
                             std::to_string(g) + " holds " + std::to_string(v) + " while serving token " +
                             std::to_string(seq));
    // three-tier: prefetch reads in flight across calls get their copies enqueued as soon as they finished (landing
    // reads: landed)
    if ((spins & 63u) == 0 && (core_->reads_in_flight() || core_->landings_in_flight())) core_->poll_reads();
    // A promised prediction can trail an already published demand export.
    if ((spins & 63u) == 0 && head_.load(std::memory_order_relaxed) != tail_.load(std::memory_order_acquire)) {
      uint32_t next = first_future_;
      while (!lm_parts_ && next < run_.size() && !run_[next]) ++next;
      if (lm_parts_ || next == run_.size() || dg_load_acquire(&m_.flag[next]) != seq) pump_hint();
    }
    if ((spins & 4095u) == 0) {
      if (stop_.load(std::memory_order_acquire)) throw Stop{};
      if (clock_type::now() - start > cfg_.timeout)
        fail(SS_E_BACKEND, std::string("device-gated: ") + what + " of gated layer " + std::to_string(g) +
                               " never came (token " + std::to_string(seq) + ")");
    }
    SS_PAUSE();
  }
}

// The step's begin kernel (design rev 3.4 §11.2): no deadline (a legal step may capture and instantiate its graph
// between ss_begin and the launch; a step that never launches is caught by ss_end's own deadline), but stop is polled,
// and a began past seq is a desync at once. Spins briefly, then yields like the idle wait.
void DgService::wait_began(uint32_t seq) {
  if (!m_.began) return;  // CPU tests without a device word
  for (uint32_t spins = 0;; ++spins) {
    const uint32_t v = dg_load_acquire(m_.began);
    if (v == seq) return;
    if ((spins & 63u) == 0 && (core_->reads_in_flight() || core_->landings_in_flight()))
      core_->poll_reads();  // a window's prior reads (and landings)
    if ((spins & 63u) == 0) pump_hint();
    if (int32_t(v - seq) > 0)
      fail(SS_E_BACKEND, "device-gated: sequence desync: a gated step began with seq " + std::to_string(v) +
                             " while serving token " + std::to_string(seq) +
                             " (a step ran outside ss_begin / ss_end)");
    if ((spins & 1023u) == 0) {
      if (stop_.load(std::memory_order_acquire)) throw Stop{};
      if (m_.host_abort && dg_load_acquire(m_.host_abort)) throw Stop{};  // ss_end gave up on the step
    }
    if (spins < 20000) SS_PAUSE();
    else std::this_thread::yield();
  }
}

void DgService::run(uint32_t seen) {
  try {
    if (cfg_.bind) cfg_.bind();
    boost_on();
    t_served_ = clock_type::now();  // token 1's seen_us[0] origin: the service's start
  } catch (const std::exception& e) {
    fail_with(e.what());
    publish(kFailed, 0);
    return;
  }
  for (;;) {
    uint32_t seq = 0;
    for (uint32_t spins = 0;; ++spins) {
      seq = host_seq_.load(std::memory_order_acquire);
      if (seq != seen) break;
      if (stop_.load(std::memory_order_acquire)) {
        boost_off();
        publish(kStopped, seen);
        return;
      }
      // idle between tokens: spin briefly (the next token's first export comes within microseconds of ss_begin),
      // then yield the core
      if (spins < 20000) SS_PAUSE();
      else std::this_thread::yield();
    }
    seen = seq;
    try {
      serve_token(seq);
      if (cfg_.diag) std::copy(tl_.begin(), tl_.end(), tl_done_.begin());
    } catch (const Stop&) {
      if (cfg_.diag) std::copy(tl_.begin(), tl_.end(), tl_done_.begin());  // the token's layers up to the stop
      boost_off();
      publish(kStopped, seq);
      return;
    } catch (const std::exception& e) {
      fail_with(e.what());
      if (cfg_.diag) std::copy(tl_.begin(), tl_.end(), tl_done_.begin());  // the token's layers up to the failure
      boost_off();
      publish(kFailed, seq);
      return;
    } catch (...) {
      fail_with("device-gated: unknown exception in the service thread");
      if (cfg_.diag) std::copy(tl_.begin(), tl_.end(), tl_done_.begin());
      boost_off();
      publish(kFailed, seq);
      return;
    }
    t_served_ = clock_type::now();  // the next token's seen_us[0] origin (site.cu: the previous token's end)
    publish(kServed, seq);
  }
}

// A layer token: gated layer g only, `parts` exports in order, each with its own record, flag and ready word. Each
// part: validate, demand (its misses fetched, its ready signalled), use (recency, stats); the write-back slice after
// a part while the next part has not exported yet. Host hints use the same queue as full tokens.
void DgService::serve_layer_token(uint32_t seq, uint32_t g, uint32_t parts) {
  std::fill(run_.begin(), run_.end(), uint8_t(0));
  run_[g] = 1;  // the token exports gated layer g only (through its part words)
  core_->begin_token(seq, &run_);
  // its end kernel stamps every gated layer's export flag with seq: the next token's strict check expects that value
  std::fill(last_flag_.begin(), last_flag_.end(), seq);
  auto t_prev = new_origin_.exchange(false, std::memory_order_acquire) ? clock_type::now() : t_served_;
  wait_began(seq);
  DgLayerTimeline t;
  for (uint32_t k = 0; k < parts; ++k) {
    // A part flag holds an older token's seq until its export: any older value is legal (strict = false), a later
    // one cannot happen (the begin kernel authorized this seq only).
    wait_word(&m_.lm_flag[k], seq, "part flag", g, false);
    const auto t_seen = clock_type::now();
    if (k == 0) t.seen_us = us_since(t_prev, t_seen);
    const DgRecord& r = m_.lm_rec[k];
    require(r.seq == seq, SS_E_BACKEND,
            "device-gated: sequence desync: part " + std::to_string(k) + " of layer token " + std::to_string(seq) +
                " holds token " + std::to_string(r.seq));
    require(r.pad[0] == g && r.pad[1] == k, SS_E_BACKEND,
            "device-gated: layer token " + std::to_string(seq) + " part " + std::to_string(k) +
                " was exported for gated layer " + std::to_string(r.pad[0]) + " part " + std::to_string(r.pad[1]) +
                " (opened for gated layer " + std::to_string(g) + ")");
    const uint32_t n = r.n_ids;
    require(n >= 1 && n <= cfg_.max_ids && r.n_pred_promised == 0, SS_E_BACKEND,
            "device-gated: layer token part " + std::to_string(k) + " exported " + std::to_string(n) + " ids");
    const uint64_t mask = uint64_t(r.mask_lo) | uint64_t(r.mask_hi) << 32;
    ids_.assign(r.ids, r.ids + n);
    const DgStats before = core_->stats();
    core_->set_part(k);
    core_->serve_demand(g, ids_.data(), n, mask, [this] { pump_hint(); });
    const auto t_demand = clock_type::now();
    t.demand_us += us_since(t_seen, t_demand);
    core_->serve_use(g, ids_.data(), n, mask);
    if (core_->deferred() && g + 1 < core_->gated() && k + 1 < parts)
      core_->issue_writebacks(g, [&] { return dg_load_acquire(&m_.lm_flag[k + 1]) == seq; });
    t.serve_us += us_since(t_seen, clock_type::now());
    if (cfg_.diag) {
      const DgStats& after = core_->stats();
      t.ids += uint32_t(after.lookups - before.lookups);
      t.misses += uint32_t(after.misses - before.misses);
      t.covered += uint32_t(after.covered - before.covered);
      t.covered_waits += uint32_t(after.covered_waits - before.covered_waits);
      t.fetched += uint32_t(after.fetched - before.fetched);
      t.prefetched += uint32_t(after.prefetched - before.prefetched);
    }
  }
  if (cfg_.diag) {
    for (auto& x : tl_) x = DgLayerTimeline{};
    tl_[g] = t;
  }
  // The final part may be the only part. Continue accepting advice while
  // its GPU work runs, until the layer end kernel publishes completion.
  if (core_->has_landings()) wait_word(m_.done, seq, "layer completion", g, false);
}

void DgService::serve_token(uint32_t seq) {
  if (lm_parts_ != 0) return serve_layer_token(seq, lm_g_, lm_parts_);
  const uint32_t G = core_->gated();
  // a failed token publishes its rows too: the layers it did not reach are empty, never an older token's
  if (cfg_.diag) std::fill(tl_.begin(), tl_.end(), DgLayerTimeline{});
  unranked_.clear();
  std::copy(run_next_.begin(), run_next_.end(), run_.begin());  // (begin's release, acquired with seq)
  core_->begin_token(seq, &run_);
  auto t_prev = new_origin_.exchange(false, std::memory_order_acquire) ? clock_type::now() : t_served_;
  wait_began(seq);  // every flag deadline starts once the step began
  // the next exported layer after g (G = none): the "device ran ahead" checks look at its flag
  auto next_run = [&](uint32_t g) {
    uint32_t h = g + 1;
    while (h < G && !run_[h]) ++h;
    return h;
  };
  for (uint32_t g = 0; g < G; ++g) {
    if (!run_[g]) {  // not exported this token: nothing to wait for or serve
      if (cfg_.diag) tl_[g] = DgLayerTimeline{};
      continue;
    }
    const uint32_t nx = next_run(g);
    DgLayerTimeline t;
    wait_word(&m_.flag[g], seq, "export flag", g, true, last_flag_[g]);
    first_future_ = g + 1;
    last_flag_[g] = seq;
    const auto t_seen = clock_type::now();
    t.seen_us = us_since(t_prev, t_seen);
    const DgRecord& r = m_.rec[g];
    // validate before any key is computed
    require(r.seq == seq, SS_E_BACKEND,
            "device-gated: sequence desync: the record of gated layer " + std::to_string(g) + " is for token " +
                std::to_string(r.seq) + ", serving " + std::to_string(seq));
    const uint32_t n = r.n_ids, n_pred = r.n_pred_promised;
    require(n >= 1 && n <= cfg_.max_ids, SS_E_BACKEND,
            "device-gated: gated layer " + std::to_string(g) + " exported " + std::to_string(n) + " ids");
    require(n_pred <= kDgMaxIds && (n_pred == 0 || g + 1 < G), SS_E_BACKEND,
            "device-gated: gated layer " + std::to_string(g) + " promised " + std::to_string(n_pred) +
                " predicted ids");
    const uint64_t mask = uint64_t(r.mask_lo) | uint64_t(r.mask_hi) << 32;
    if (auto* e = ss_dg_capture_reserve(core_->capture_sink())) {
      *e = ss_dg_capture_event{};
      e->kind = 1; e->seq = seq; e->layer = g; e->n_ids = n; e->mask = mask;
      std::copy(r.ids, r.ids + n, e->ids);  // raw occurrences, before serve_demand
    }
    ids_.assign(r.ids, r.ids + n);
    const DgStats before = core_->stats();
    const bool promised = n_pred && run_[g + 1];
    bool dispatched = false;
    auto dispatch = [&] {
      const auto& pr = m_.prec[g];
      require(pr.n_pred == n_pred, SS_E_BACKEND,
              "device-gated: gated layer " + std::to_string(g) + " predicted " + std::to_string(pr.n_pred) +
                  " ids, its export promised " + std::to_string(n_pred));
      pred_.assign(pr.pred, pr.pred + n_pred);
      if (dg_load_acquire(&m_.flag[g + 1]) != seq) {
        core_->predict_landings(g + 1, pred_.data(), n_pred, n);
        first_future_ = g + 2;  // older rolling hints cannot reintroduce pruned reads
      }
      dispatched = true;
    };
    core_->serve_demand(g, ids_.data(), n, mask, [&] {
      if (promised && !dispatched && dg_load_acquire(&m_.pflag[g]) == seq) dispatch();
      pump_hint();
    });
    const auto t_demand = clock_type::now();
    t.demand_us = us_since(t_seen, t_demand);  // ends at ready, before recency (site.cu)
    core_->serve_use(g, ids_.data(), n, mask);
    if (promised) {
      if (!dispatched) wait_word(&m_.pflag[g], seq, "prediction flag", g, false);
      const auto t_pw = clock_type::now();
      t.pred_wait_us = us_since(t_demand, t_pw);
      if (!dispatched) dispatch();
      core_->serve_prediction(g + 1, pred_.data(), n_pred, n, dg_load_acquire(&m_.flag[g + 1]) == seq);
      t.prefetch_us = us_since(t_pw, clock_type::now());
    }
    // dg_wb_defer: deferred write-back parts behind this layer's ready and prefetches; no more once the next layer
    // exported (the device ran ahead over layers without a miss: its demand comes first), asked before every part
    if (core_->deferred() && nx < G)
      core_->issue_writebacks(g, [&] { return dg_load_acquire(&m_.flag[nx]) == seq; });
    // scored eviction: close layer g now that its union, epochs and stamps are final (after the ready,
    // the next layer's prefetches and the write-back slice). When the next layer already exported (the device ran
    // ahead) the ranking waits behind that layer's service, at the latest until the token is published: a served
    // layer's device / coming set, epochs and stamps do not change any more. The ranking after the last layer is on
    // the terminal path and timed. The bounded selector only tags the layer here; ranking waits for the boundary's
    // final eligibility and row count. The original full-list path remains an internal differential reference.
    if (core_->scored()) {
      if (nx < G && dg_load_acquire(&m_.flag[nx]) == seq) {
        unranked_.push_back(g);
        core_->note_score_deferred();
      } else {
        const auto t_rank = clock_type::now();
        for (uint32_t d : unranked_) core_->score_layer(d);
        unranked_.clear();
        core_->score_layer(g);
        if (nx == G)
          core_->add_score_last_ns(uint64_t(
              std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now() - t_rank).count()));
      }
    }
    const auto t_end = clock_type::now();
    t.serve_us = us_since(t_seen, t_end);
    if (cfg_.diag) {
      const DgStats& after = core_->stats();
      t.ids = uint32_t(after.lookups - before.lookups);  // the unique ids (one lookup each)
      t.misses = uint32_t(after.misses - before.misses);
      t.covered = uint32_t(after.covered - before.covered);
      t.covered_waits = uint32_t(after.covered_waits - before.covered_waits);
      t.fetched = uint32_t(after.fetched - before.fetched);
      t.prefetched = uint32_t(after.prefetched - before.prefetched);
      t.predicted_true = uint32_t(after.predicted_true - before.predicted_true);
      tl_[g] = t;
    }
    if (auto* e = ss_dg_capture_reserve(core_->capture_sink())) {
      *e = ss_dg_capture_event{};
      e->kind = 4; e->seq = seq; e->layer = g; e->valid = 1;
      e->stamps[0] = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t_seen.time_since_epoch()).count());
      e->stamps[1] = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t_demand.time_since_epoch()).count());
      e->stamps[2] = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t_end.time_since_epoch()).count());
      e->times[0] = t.seen_us; e->times[1] = t.demand_us;
      e->times[2] = t.pred_wait_us; e->times[3] = t.prefetch_us; e->times[4] = t.serve_us;
      const auto& a = core_->stats();
      e->n_ids = uint32_t(a.covered_waits - before.covered_waits);
      e->mask = a.predicted_true - before.predicted_true;
      e->counts[0] = a.lookups - before.lookups; e->counts[1] = a.misses - before.misses;
      e->counts[2] = a.covered - before.covered; e->counts[3] = a.fetched - before.fetched;
      e->counts[4] = a.prefetched - before.prefetched;
      e->counts[5] = a.resurrected - before.resurrected;
      e->counts[6] = a.bank_serves - before.bank_serves;
    }
    t_prev = t_end;
  }
}

void DgService::boost_on() {
#if defined(_WIN32)
  if (cfg_.boost <= 0) return;
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
  DWORD task = 0;
  HANDLE av = AvSetMmThreadCharacteristicsW(L"Pro Audio", &task);
  {
    std::lock_guard<std::mutex> lk(g_boost_mu);
    if (g_timer_refs++ == 0) timeBeginPeriod(1);
    if (cfg_.boost >= 2 && g_class_refs++ == 0) {
      g_old_class = GetPriorityClass(GetCurrentProcess());
      SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    }
  }
  av_ = av;
  boosted_ = true;
#endif
}

void DgService::boost_off() {
#if defined(_WIN32)
  if (!boosted_) return;
  if (av_) AvRevertMmThreadCharacteristics(static_cast<HANDLE>(av_));
  av_ = nullptr;
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
  std::lock_guard<std::mutex> lk(g_boost_mu);
  if (--g_timer_refs == 0) timeEndPeriod(1);
  if (cfg_.boost >= 2 && --g_class_refs == 0) SetPriorityClass(GetCurrentProcess(), g_old_class);
  boosted_ = false;
#endif
}

}  // namespace ts
