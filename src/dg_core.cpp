// Device-gated decode mode: the cache state machine (dg_core.hpp).

#include "dg_core.hpp"
#include "tierstream/lease.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <tuple>
#include <unordered_map>

#include "dg_proto.hpp"
#include "dg_score.hpp"
#include "errors.hpp"

namespace ts {

namespace {

[[noreturn]] void broken(const std::string& what) { fail(SS_E_BACKEND, "device-gated cache invariant: " + what); }

double us_since(std::chrono::steady_clock::time_point& t) {
  const auto now = std::chrono::steady_clock::now();
  const double us = std::chrono::duration<double, std::micro>(now - t).count();
  t = now;
  return us;
}

}  // namespace

DgCore::DgCore(const DgConfig& cfg, DgTransport* t) : c_(cfg), t_(t) {
  base_.assign(1, 0);
  uint64_t n = 0;
  for (uint32_t u : c_.n_units) {
    n += u;
    require(n < 0x7fffffffull, SS_E_INVALID, "device-gated: more than 2^31 - 1 gated units");
    base_.push_back(uint32_t(n));
  }
  keys_ = uint32_t(n);
  require(c_.persistent_slots >= 1 && c_.spare_target <= c_.persistent_slots, SS_E_INVALID,
          "device-gated: spare target above the persistent slots");
  const uint64_t slots = uint64_t(c_.persistent_slots) + 2ull * c_.bank_slots;
  require(slots < 0x7fffffffull, SS_E_INVALID, "device-gated: more than 2^31 - 1 slots");
  slots_ = uint32_t(slots);
  bank_first_ = c_.persistent_slots;
  e_.assign(keys_, Entry{});
  table_.assign(keys_, -1);
  mark_lo_.assign(gated(), kNone);
  mark_hi_.assign(gated(), 0);
  ranges_.assign(2 * size_t(gated()), 0);
  bank_key_.assign(2u * size_t(c_.bank_slots), kNone);
  pf_layer_.assign(gated(), 0);
  layer_missed_.assign(gated(), 0);
  run_.assign(gated(), 1);
  shadow_has_.assign(gated(), 0);
  shadow_file_.resize(gated());
  lc_.assign(gated(), DgLayerCounts{});
  if (c_.prefetch_reserve_auto) c_.prefetch_reserve = std::min<uint32_t>(24, c_.spare_target / 4);
  require(t_->parts() >= 1, SS_E_INVALID, "device-gated: a unit without parts");
  for (uint32_t p = 0; p < t_->parts(); ++p) unit_bytes_ += t_->part_bytes(p);
  apply_wb_defer();
  require(c_.prefill_hot_protect_pct <= 100, SS_E_INVALID, "invalid prefill protection percentage");
  require(!c_.prefill_ring || c_.disk_tier, SS_E_INVALID, "transient prefill requires disk tier");
  if ((c_.hotpin || c_.prefill_ring) && c_.disk_tier) {
    // The file is authoritative. Only the inclusive quota can keep RAM shadows.
    c_.file_backed = true;
    c_.clean_evict = true;
    touched_.reserve(keys_);
  }
  if (c_.scored) {  // scored eviction: every table allocated now (the service never allocates)
    require(c_.w_trans <= 1000 && c_.w_freq <= 1000 && c_.w_rec <= 1000 &&
                c_.w_trans + c_.w_freq + c_.w_rec == 1000,
            SS_E_INVALID, "device-gated: score weights must each be 0..1000 and sum to 1000");
    require(c_.max_ids >= 1 && c_.max_ids <= kDgMaxIds, SS_E_INVALID, "device-gated: score unions need max ids 1..256");
    (void)dg_score_cells(c_.n_units);  // checked: units <= 65536 per layer, the cell count fits
    sc_.resize(gated());
    for (uint32_t g = 0; g < gated(); ++g) {
      LayerScore& l = sc_[g];
      const size_t nu = units(g);
      l.T.assign(nu * nu, 0);
      l.rowsum.assign(nu, 0);
      l.cnt.assign(nu, 0);
      l.ring.assign(size_t(kDgScoreWindow) * nu, 0);
      l.ring_len.assign(kDgScoreWindow, 0);
      l.prev.reserve(nu);
      l.cur.reserve(nu);
      l.list.reserve(std::min<size_t>(nu, c_.persistent_slots));
    }
    heap_.reserve(gated());
    heap_pos_.assign(gated(), 0);
    select_heap_.reserve(c_.persistent_slots);
  }
  victims_.reserve(c_.persistent_slots);
  require(!c_.disk_tier || c_.disk_staging >= 1, SS_E_INVALID, "device-gated: the disk tier needs staging buffers");
  require(c_.disk_tier || (!c_.disk_prefetch && !c_.disk_staging && !c_.home_blocks), SS_E_INVALID,
          "device-gated: disk options without the disk tier");
  require(c_.inclusive < c_.blocks || c_.inclusive == 0, SS_E_INVALID,
          "device-gated: the inclusive share must leave a block for write-backs");
  if (c_.disk_tier) stage_ev_.assign(c_.disk_staging, nullptr);
  // dg_no_admit: every distinct miss of a layer takes a bank slot (an export holds at most max_ids ids)
  require(!(c_.no_admit || c_.scored.hysteresis) || c_.bank_slots >= c_.max_ids, SS_E_CAPACITY,
          "device-gated: transient admission needs " + std::to_string(c_.max_ids) +
              " bank slots per bank (dg_max_ids, two banks), " + std::to_string(c_.bank_slots) + " configured");
  rs_.assign(keys_, 0.0);
  rhits_.assign(keys_, 0);
  require(c_.disk_tier || !c_.landing_blocks, SS_E_INVALID, "device-gated: landing blocks without the disk tier");
  require(c_.landing_blocks < 0x7fffffffu - c_.blocks - c_.disk_staging, SS_E_INVALID,
          "device-gated: too many landing blocks");
  land_owner_.assign(c_.landing_blocks, kNone);
  served_.assign(gated(), 0);
  for (uint32_t l = c_.landing_blocks; l-- > 0;) free_lands_.push_back(int32_t(l));  // block 0 taken first
  open_free_lands_ = free_lands_;
  landing_.reserve(c_.landing_blocks);  // publishing a submitted handle must never allocate
  land_busy_.reserve(c_.landing_blocks);  // (the service never allocates for them)
  late_.reserve(c_.max_ids);
}

void DgTransport::read_unit(uint32_t, int32_t) {
  fail(SS_E_UNSUPPORTED, "device-gated: this transport cannot read a unit from its file");
}

// ---- three-tier: the pinned homes' recency list ----
void DgCore::hpush(uint32_t k) {
  ++on_host_;
  if (!c_.disk_tier) return;
  Entry& x = e_[k];
  x.hprev = kNone;
  x.hnext = hhead_;
  if (hhead_ != kNone) e_[hhead_].hprev = k; else htail_ = k;
  hhead_ = k;
  x.in_hlist = true;
  x.hfront = true;  // (ahead of every key: the first half grows by it)
  ++hfront_n_;
  if (hmid_ == kNone) hmid_ = k;
  hbalance();
}

void DgCore::hpush_tail(uint32_t k) {  // the least recently homed pinned key (dropped to its file first)
  ++on_host_;
  if (!c_.disk_tier) return;
  Entry& x = e_[k];
  x.hnext = kNone;
  x.hprev = htail_;
  if (htail_ != kNone) e_[htail_].hnext = k; else hhead_ = k;
  htail_ = k;
  x.in_hlist = true;
  x.hfront = false;
  hbalance();
}

// dg_bank_keep 2: a kept read enters the pinned recency list right after its first half (behind on_host_ / 2 keys): a
// one-off read no longer displaces the units most recently homed, and a unit used again goes to the head as any.
void DgCore::hpush_mid(uint32_t k) {
  if (!c_.disk_tier) {
    hpush(k);
    return;
  }
  ++on_host_;
  Entry& x = e_[k];
  x.hprev = hmid_;
  x.hnext = hmid_ == kNone ? hhead_ : e_[hmid_].hnext;
  if (x.hnext != kNone) e_[x.hnext].hprev = k; else htail_ = k;
  if (hmid_ != kNone) e_[hmid_].hnext = k; else hhead_ = k;
  x.in_hlist = true;
  x.hfront = false;
  hbalance();
}

// The first half holds on_host_ / 2 keys: each push or unlink changes it by one key at most.
void DgCore::hbalance() {
  const uint32_t want = on_host_ / 2;
  while (hfront_n_ > want) {
    e_[hmid_].hfront = false;
    hmid_ = e_[hmid_].hprev;
    --hfront_n_;
  }
  while (hfront_n_ < want) {
    hmid_ = hmid_ == kNone ? hhead_ : e_[hmid_].hnext;
    e_[hmid_].hfront = true;
    ++hfront_n_;
  }
}

void DgCore::hunlink(uint32_t k) {
  --on_host_;
  if (!c_.disk_tier) return;
  Entry& x = e_[k];
  if (x.cold_index != kNone) {
    cold_[x.cold_index] = cold_.back();
    e_[cold_.back()].cold_index = x.cold_index;
    cold_.pop_back();
    x.cold_index = kNone;
  }
  if (!x.in_hlist) broken("a pinned home outside the recency list");
  if (x.hfront) {
    --hfront_n_;
    if (hmid_ == k) hmid_ = x.hprev;
    x.hfront = false;
  }
  if (x.hprev != kNone) e_[x.hprev].hnext = x.hnext; else hhead_ = x.hnext;
  if (x.hnext != kNone) e_[x.hnext].hprev = x.hprev; else htail_ = x.hprev;
  x.hprev = x.hnext = kNone;
  x.in_hlist = false;
  hbalance();
}

std::vector<uint32_t> DgCore::host_order() const {
  std::vector<uint32_t> out;
  for (uint32_t k = hhead_; k != kNone; k = e_[k].hnext) out.push_back(k);
  return out;
}

// Only the inclusive quota can retain a source. Batched uploads defer
// recycling in a separate list until the demand stream has synchronized.
void DgCore::finish_source(Entry& x, std::vector<int32_t>& released) {
  if (x.block < 0) return;
  if (backed_ >= c_.inclusive) {
    released.push_back(x.block);
    x.block = -1;
    return;
  }
  x.backed = true;
  ++backed_;
  ++st_.inclusive_kept;
}

// A key that leaves the device / a bank without a write-back: its block (it held one: a clean copy or a bank home)
// is its home again, else its file (three-tier). Its slot and entry are the caller's.
void DgCore::to_lower(uint32_t k, bool cold) {
  Entry& x = e_[k];
  x.slot = -1;
  x.transient = false;
  x.prefill = false;
  if (x.backed) {
    x.backed = false;
    --backed_;
  }
  if (x.block >= 0) {
    x.home = Home::Host;
    if (cold) hpush_tail(k);
    else if (x.keep_mid) hpush_mid(k);
    else hpush(k);
    x.keep_mid = false;
  } else {
    if (!c_.disk_tier) broken("a key without a block left the device without a write-back");
    x.home = Home::File;
    ++on_file_;
  }
  if (table_[k] < 0) publish_tier(k);
}

// Reserve a home only for persistent exclusive victims. The caller owns
// the block until its D2H finishes. Never displace a pending prompt source.
bool DgCore::clean_victim(uint32_t k, const std::vector<uint8_t>* hold) {
  const Entry& x = e_[k];
  if (!hotpin() || !c_.wb_defer || c_.inclusive || !c_.home_blocks ||
      x.prefill || x.transient || x.block >= 0)
    return clean_now();
  if (!hold && !cold_.empty() && free_blocks_.empty()) return true;
  if (!free_blocks_.empty()) return false;
  uint32_t best = effective_freq(k), victim = kNone, sampled = 0;
  for (uint32_t h = htail_; best && h != kNone && sampled < 16; h = e_[h].hprev) {
    if (hold && (*hold)[h]) continue;
    ++sampled;
    const uint32_t score = effective_freq(h);
    if (score < best) {
      best = score;
      victim = h;
      if (!best) break;
    }
  }
  if (victim == kNone) return true;
  drop_host(victim, !hold);
  return false;
}

// Sample the oldest eligible homes. Ties keep LRU order, and a zero
// score is already minimal. Held sources cannot participate.
uint32_t DgCore::coldest_host(const std::vector<uint8_t>* skip) const {
  uint32_t victim = kNone, best = UINT32_MAX, sampled = 0;
  for (uint32_t k = htail_; k != kNone && sampled < 16; k = e_[k].hprev) {
    if (skip && (*skip)[k]) continue;
    ++sampled;
    const uint32_t score = c_.scored ? effective_freq(k) : 0;
    if (victim == kNone || score < best) {
      victim = k;
      best = score;
      if (!best) break;
    }
  }
  return victim;
}

bool DgCore::drop_host_coldest(const std::vector<uint8_t>* skip, bool count) {
  if (!c_.disk_tier) return false;
  const uint32_t k = coldest_host(skip);
  if (k == kNone) return false;
  drop_host(k, count);
  return true;
}

void DgCore::drop_host(uint32_t k, bool count) {
  if (c_.scored) e_[k].dropped_epoch = epoch_;
  Entry& x = e_[k];
  hunlink(k);
  free_blocks_.push_back(x.block);
  x.block = -1;
  x.home = Home::File;
  ++on_file_;
  publish_tier(k);
  if (count) ++st_.disk_drops;
}

// dg_bank_keep: the block a demand file miss served through a bank slot is read into, its RAM home once the bank
// releases it (to_lower: the recency head). A free block, else a cold pinned unit's (dropped to its
// file, disk_drops); -1 (staged as before) when off, with dg_no_admit (homes never change there) or with neither.
int32_t DgCore::keep_block() {
  if (!c_.bank_keep || !c_.disk_tier || c_.no_admit) return -1;
  // A retained disk read can reuse a redundant warm copy before displacing
  // a unique host home. Only settled Device entries own such copies.
  if (free_blocks_.empty() && backed_ && c_.scored && c_.scored.hysteresis) {
    for (uint32_t k = tail_; k != kNone; k = e_[k].prev) {
      auto& x = e_[k];
      if (!x.backed) continue;
      const int32_t block = x.block;
      x.block = -1;
      x.backed = false;
      --backed_;
      return block;
    }
  }
  if (free_blocks_.empty()) {
    const uint32_t d = coldest_host();
    if (d == kNone) return -1;
    drop_host(d, true);
    e_[d].keep_drop = st_.tokens + 1;
    ++st_.bank_keep_drops;
  }
  const int32_t b = free_blocks_.back();
  free_blocks_.pop_back();
  return b;
}

// The next staging buffer of the file reads: its previous copy must have landed before the read overwrites it.
// Drain point: a buffer whose read is still in flight has its copy enqueued first (its own record only). The wait that
// follows is on that buffer's own last copy (recorded when its record was ended): no other read in flight holds the
// buffer or that event, so the others stay in flight.
int32_t DgCore::take_stage() {
  uint32_t chosen = stage_next_;
  if (c_.disk_staging > 1 && mut_ != kStageNoWait) {
    auto is_busy = [this](int32_t b) {
      for (const Pending& p : pending_)
        if (p.stage == b) return true;
      return false;
    };
    uint32_t free_unready = c_.disk_staging;
    for (uint32_t off = 0; off < c_.disk_staging; ++off) {
      const uint32_t i = (stage_next_ + off) % c_.disk_staging;
      if (is_busy(int32_t(c_.blocks + i))) continue;
      if (!stage_ev_[i] || t_->done(stage_ev_[i])) {
        chosen = i;
        free_unready = c_.disk_staging;
        break;
      }
      if (free_unready == c_.disk_staging) free_unready = i;
    }
    if (free_unready < c_.disk_staging) chosen = free_unready;
  }
  stage_next_ = (chosen + 1) % c_.disk_staging;
  const int32_t block = int32_t(c_.blocks + chosen);
  drain_through([block](const Pending& p) { return p.stage == block; });
  if (stage_ev_[chosen] && !t_->done(stage_ev_[chosen]) && mut_ != kStageNoWait) {
    t_->event_sync(stage_ev_[chosen]);
    ++st_.disk_stage_waits;
  }
  return block;
}

// ---- three-tier: overlapped file misses ----
// A file miss's fetch takes its slot and staging buffer and updates every host structure as a synchronous fetch does
// (homes, the mirror table_, lists, counters); only the device work that needs the read's bytes waits here: the copy,
// the entry, the staging buffer's event and a prefetch's event, enqueued together once the read ends. A read in
// flight holds exactly: its key (Coming / Bank, the mirror's entry set, no write-back record: it came from its file),
// its slot (out of the free list, or its bank slot), its staging buffer, and no event yet. An operation drains only
// the reads whose key, slot, staging buffer or event it touches (targeted), and the demand reads at a public entry
// point; everything else it does is on other keys, slots, blocks and events, so it sees what it saw with synchronous
// reads (the host state is the same, and the device work it enqueues or waits on is independent of the copies not
// enqueued yet). The device reads a layer's entries only after its ready, which ends the reads of the units it routes
// first (another unit's entry is never read by that layer: published whenever its read ends).
void DgCore::copy_in(DgTransport::Stream s, uint32_t k, int32_t slot, int32_t src) {
  if (mut_ == kEntryBeforeCopy) {
    write_entry(s, k, slot);
    t_->h2d(s, slot, src);
  } else {
    t_->h2d(s, slot, src);
    write_entry(s, k, slot);
  }
}

DgTransport::Stream DgCore::finish_pending(const Pending& p) {
  Entry& x = e_[p.key];
  const auto lane = p.prefetch ? p.s : t_->demand_stream();
  copy_in(lane, p.key, p.slot, p.stage);
  if (hotpin() && uint32_t(p.stage) < c_.blocks) ++st_.ram_promotions;
  if (uint32_t(p.stage) >= c_.blocks) {  // (dg_bank_keep: a home block, held by its key until the bank releases it)
    void*& ev = stage_ev_[uint32_t(p.stage) - c_.blocks];  // the staging buffer is reusable once this copy landed
    if (!ev) ev = event();
    t_->record(ev, lane);
  }
  if (p.prefetch) {
    x.pf_done = event();
    t_->record(x.pf_done, p.s);
    if (mut_ == kEarlyEventRecycle) event_pool_.push_back(x.pf_done);
  }
  return lane;
}

// A read that failed: the key goes back to its file, its slot to where it came from (a bank slot stays used for the
// layer, unpublished), nothing was enqueued for it. Its stage keeps its last landed copy's event.
void DgCore::undo_pending(const Pending& p) {
  Entry& x = e_[p.key];
  const uint32_t g = gated_of(p.key);
  set_entry(p.key, -1);
  if (p.bank) {
    bank_key_[size_t(p.slot) - bank_first_] = kNone;
    banked_.erase(std::find(banked_.begin(), banked_.end(), p.key));
    --st_.bank_serves;
    --lc_[g].bank_serves;
    if (x.block >= 0) {  // dg_bank_keep: its block was read into, never a home: free again
      free_blocks_.push_back(x.block);
      x.block = -1;
      x.keep_mid = false;
      --st_.bank_kept;
    }
  } else {
    if (x.block >= 0) {
      free_blocks_.push_back(x.block);
      x.block = -1;
    }
    unlink(p.key);
    --on_device_;
    coming_.erase(std::find(coming_.begin(), coming_.end(), p.key));
    free_slots_.push_back(p.slot);
    if (p.free_counted) --demand_free_used_;
  }
  x.home = Home::File;
  publish_tier(p.key);
  x.slot = -1;
  x.via_prefetch = x.used = x.pf_late = false;
  x.pf_kind = 0;
  ++on_file_;
  if (p.prefetch) {
    --st_.prefetched;
    --lc_[g].prefetched;
  } else {
    --st_.fetched;
    --lc_[g].fetched;
  }
}

void DgCore::drain_pending(size_t n) {
  end_reads([&n](const Pending&) {
    if (n == 0) return false;
    --n;
    return true;
  });
}

// The records `pick` accepts leave pending_ (the others stay, in their order) and are ended oldest first. Each record
// is independent of the others (its own key, slot, staging buffer and events), so ending them out of fetch order
// enqueues the same work per record. After a failed copy every record still pending, picked or not, is ended and
// undone in this call (nothing more is enqueued), as when everything was drained.
void DgCore::end_reads(const std::function<bool(const Pending&)>& pick, const std::function<void()>& poll) {
  if (pending_.empty()) return;
  std::vector<uint8_t> picked(pending_.size());  // decided first: nothing has changed if a pick throws
  for (size_t i = 0; i < pending_.size(); ++i) picked[i] = pick(pending_[i]) ? 1 : 0;
  std::vector<Pending> ending;
  ending.reserve(pending_.size());  // room for every record: moving the rest in after a failure cannot throw
  size_t kept = 0;
  for (size_t i = 0; i < pending_.size(); ++i) {
    if (picked[i]) ending.push_back(pending_[i]);
    else pending_[kept++] = pending_[i];
  }
  pending_.resize(kept);
  std::exception_ptr first;
  bool device_failed = false;  // a failed copy: the later records are ended and undone, nothing more is enqueued
  bool pf = false;
  bool dem = false;
  bool dem_b = false;
  for (size_t i = 0; i < ending.size(); ++i) {
    if (!first && !device_failed && ending.size() - i > 1) {
      size_t ready = ending.size();
      for (size_t j = i; j < ending.size(); ++j) {
        if (t_->read_unit_done(ending[j].handle)) {
          ready = j;
          break;
        }
      }
      if (ready == ending.size()) {
        // Launch any already-enqueued H2D copies before blocking on NVMe.
        if (dem) {
          t_->flush(DgTransport::kDem);
          dem = false;
        }
        if (dem_b) {
          t_->flush(DgTransport::kDemB);
          dem_b = false;
        }
        try {
          while (ready == ending.size()) {
            const bool done_i = t_->wait_slice(ending[i].handle);
            if (poll && c_.landing_blocks && !done_i) poll();
            if (done_i) {
              ready = i;
              break;
            }
            for (size_t j = i + 1; j < ending.size(); ++j) {
              if (t_->read_unit_done(ending[j].handle)) {
                ready = j;
                break;
              }
            }
          }
        } catch (...) {
          first = std::current_exception();
        }
      }
      if (ready < ending.size() && ready != i) std::swap(ending[i], ending[ready]);
    }
    const Pending p = ending[i];
    if (p.entry != entries_) {  // ended in a later call than its fetch's (it overlapped that call's caller)
      ++st_.disk_carried;
      st_.disk_carried_bytes += unit_bytes_;
    }
    const auto t0 = std::chrono::steady_clock::now();
    // A bad mailbox must not strand any handle already detached from pending_.
    if (poll && c_.landing_blocks && !first) {
      try {
        while (!t_->wait_slice(p.handle)) poll();
      } catch (...) {
        first = std::current_exception();
      }
    }
    bool read_ok = true;
    try {
      uint64_t demanded = p.prefetch ? 0 : unit_bytes_;
      st_.disk_read_ns += t_->finish_slot_read(p.handle, &demanded);
      st_.demand_bytes += demanded;
      e_[p.key].prediction_bytes = unit_bytes_ - demanded;
    } catch (...) {
      read_ok = false;
      if (!first) first = std::current_exception();
    }
    st_.disk_wait_ns += uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    if (!read_ok || device_failed) {
      st_.wasted_pred_bytes += e_[p.key].prediction_bytes;
      e_[p.key].prediction_bytes = 0;
      undo_pending(p);
      continue;
    }
    ++st_.disk_reads;
    st_.disk_read_bytes += unit_bytes_;
    try {
      const DgTransport::Stream lane = finish_pending(p);
      if (p.prefetch) pf = true;
      else if (lane == DgTransport::kDemB) dem_b = true;
      else dem = true;
    } catch (...) {
      if (!first) first = std::current_exception();
      device_failed = true;  // (this record stays fetched, as a synchronous fetch whose copy failed)
      ending.insert(ending.end(), pending_.begin(), pending_.end());  // every record left: ended and undone here
      pending_.clear();
    }
  }
  if (pf && !first) t_->flush(DgTransport::kPf);  // prefetch copies enqueued outside their call: submitted now
  if (first) std::rethrow_exception(first);
}

// Prefetch reads in flight across calls: a public entry point ends the demand reads (only those: an older prefetch read
// stays in flight); a prefetch's read ends when its key is touched again (drain_key: a fetch or a cover), when its
// layer routes it (drain_layer: before its ready; a read of a unit the layer does not route is not waited for there),
// once it completed (poll_reads, a full queue), or at a drain of everything (the end of the token, slot pressure,
// write-backs submitted between tokens, a seed, a reset, a setting, destruction). A staging buffer reused ends the one
// read that holds it.
void DgCore::drain_through(const std::function<bool(const Pending&)>& f) {
  end_reads(f);
}

void DgCore::drain_demand() {
  drain_through([](const Pending& p) { return !p.prefetch; });
}

void DgCore::drain_key(uint32_t k) {
  drain_through([k](const Pending& p) { return p.key == k; });
}

// A prefetch read of a unit layer g does not route keeps running (its slot and staging buffer stay held, its copy and
// entry follow when it ends): the layer's ready does not wait for a wrong prediction's read. The wait moves, it does
// not disappear: a later touch of its key, its staging buffer's reuse (take_stage), a full read queue with no demand
// read to end first, or the boundary's drain ends it. (A routed one was a miss, already ended by its cover; this ends
// any left.) DG_PF_LEGACY: every prefetch read of layer g, as before.
void DgCore::drain_layer(uint32_t g, const uint32_t* ids, uint32_t n, const std::function<void()>& poll) {
  const uint32_t first = key(g, 0);
  const bool legacy = c_.pf_legacy;
  end_reads([this, g, ids, n, first, legacy](const Pending& p) {
    return !p.prefetch ||
           (gated_of(p.key) == g && (legacy || std::find(ids, ids + n, p.key - first) != ids + n));
  }, poll);
}

void DgCore::enter() {
  ++entries_;
  drain_demand();
}

void DgCore::poll_reads() {
  enter();
  end_reads([this](const Pending& p) { return t_->read_unit_done(p.handle); });  // every completed one, in any position
  poll_landings(8);  // bounded work on the service thread
}

void DgCore::poll_landings(size_t max) {
  for (size_t i = 0, seen = 0; i < landing_.size() && seen < max; ++seen) {  // completed: landed now (no wait)
    if (t_->read_unit_done(landing_[i].handle)) end_landing(i);
    else ++i;
  }
}

// landing_ttl 0: layer g's demand was served (its misses issued and covered); a landing of layer g it did not route can
// never be used this token (nothing demands layer g again): a landed one goes back to its file at once (no copy ever
// read its block), one still queued (never started, or yielded part-way) is cancelled (no further read), one running is
// aborted (a chunked read stops at its next chunk) and goes back to its file when its read ends (its block free then).
// Not in a layer token (each part is one export of the layer: the boundary expires them).
void DgCore::expire_layer_landings(uint32_t g, const uint32_t* ids, uint32_t n) {
  const uint32_t first = base_[g], last = base_[g + 1];
  for (uint32_t l = 0; l < c_.landing_blocks; ++l) {
    const uint32_t k = land_owner_[l];
    if (k == kNone || k < first || k >= last || std::find(ids, ids + n, k - first) != ids + n) continue;
    if (e_[k].home == Home::Landed) {
      unland(k);
      ++st_.landing_expired_layer;
      continue;
    }
    const size_t i = e_[k].landing_index;
    if (!cancel_landing(i)) {
      landing_[i].doomed = true;
      t_->read_landing_abort(landing_[i].handle);
    }
  }
}

bool DgCore::cancel_landing(size_t i) {
  DgTransport::LandingEnd end;
  if (!t_->read_landing_cancel(landing_[i].handle, &end)) return false;
  if (landing_[i].pruned && end.aborted_bytes) ++st_.landing_aborted_chunks;
  const uint32_t k = landing_[i].key;
  erase_landing(i);
  unland(k);
  if (end.aborted_bytes) st_.wasted_pred_bytes += unit_bytes_ - end.aborted_bytes;
  ++st_.landing_cancelled;
  st_.landing_yields += end.yields;
  st_.landing_aborted_bytes += end.aborted_bytes;
  if (end.aborted_bytes) st_.landing_read_bytes += unit_bytes_ - end.aborted_bytes;  // (yielded part-way: read so far)
  return true;
}

// A wrong prediction's landing read still queued behind the cap (or yielded part-way to demand reads) would hold the
// boundary (or a drain) for a read it then expires: dropped instead, its unit back in its file. Only the reads already
// running are waited for.
void DgCore::cancel_landings() {
  for (size_t i = 0; i < landing_.size();)
    if (!cancel_landing(i)) ++i;
}

// ---- landings (dg_landing_blocks): the two-stage file prefetch ----
// A prediction of a file-homed unit reads it into a landing block (a pinned host block of its own pool, never a slot,
// never a pinned home or spare): no GPU slot is taken, nothing is evicted or written back for it. A landing holds
// exactly its key (Landing / Landed, its permanent home still the file: no slot, block or entry) and its landing block;
// its read is a file read like a demand's (the transport's verified read, on the read pool behind every queued demand
// read; read in chunks it gives its reader to a queued demand read between two chunks). A demand of a Landed key copies
// from its landing block exactly as from a pinned block (the block is free once that copy's event completed); of a
// Landing key it ends that read first (out of order; the transport runs the rest of it as a demand read), then the
// same: never a second read. A failed landing read frees its block and the key is file-homed again (a later demand
// reads it as usual outside Hotpin, which retains the error). Multi-token landings keep their destination across
// boundaries until completion. Only completed blocks enter the LRU. Off (landing_blocks 0): none of this runs.
bool DgCore::advise_land(uint32_t g, uint32_t unit) {
  if (!c_.landing_blocks) return false;
  const uint32_t k = key(g, unit);
  const Home h = e_[k].home;
  if (h == Home::Landed && c_.landing_ttl > 1) refresh_landed(k);
  if (h == Home::Landing || h == Home::Landed) return true;
  if (h != Home::File) return false;
  if (c_.landing_ttl == 0 && served_[g]) {  // its layer's demand already passed: it could never be used
    ++st_.landing_skipped_passed;
    return true;
  }
  land(k);
  return true;
}

bool DgCore::rolling_land(uint32_t g, uint32_t unit) {
  const uint32_t k = key(g, unit);
  auto& x = e_[k];
  if (x.home == Home::File && !land(k)) return false;
  if (x.home == Home::Landed && c_.landing_ttl > 1) refresh_landed(k);
  if (x.home == Home::Landing || x.home == Home::Landed) x.rolling = true;
  return true;
}

bool DgCore::land(uint32_t k) {
  if (e_[k].landing_error) return true;
  // Never queue advice behind demand or build up a backlog of speculative reads.
  if (!t_->disk_idle()) return false;
  reclaim_lands();
  enqueue_landing(k);
  return true;
}

void DgCore::prune_predictions(uint32_t g, const uint32_t* keep, uint32_t n) {
  require(g < gated() && (!n || keep), SS_E_INVALID, "prune: invalid layer or list");
  for (uint32_t j = 0; j < n; ++j)
    require(keep[j] < units(g), SS_E_INVALID, "prune: invalid unit");
  const uint32_t base = key(g, 0);
  for (size_t i = 0; i < landing_.size();) {
    auto& r = landing_[i];
    const uint32_t id = r.key - base;
    if (r.doomed || id >= units(g) || (n && std::find(keep, keep + n, id) != keep + n)) {
      ++i;
      continue;
    }
    ++st_.landing_pruned;
    r.pruned = true;
    if (cancel_landing(i)) continue;  // swapped in a new handle
    r.doomed = true;
    t_->read_landing_abort(r.handle);
    ++i;
  }
}

void DgCore::rank_predictions(uint32_t g_next, const uint32_t* pred, uint32_t n,
                              uint32_t n_export, bool account) {
  const auto nu = units(g_next);
  const uint32_t rows = wp_.top_k ? n_export / wp_.top_k : 0;
  if (!wp_.top_k || n_export % wp_.top_k != 0 || rows == 0 || n % rows != 0)
    fail(SS_E_BACKEND, "winpf: gated layer " + std::to_string(g_next - 1) + " exported " + std::to_string(n_export) +
                           " ids and " + std::to_string(n) + " predicted ids: not rows x top_k (" +
                           std::to_string(wp_.top_k) + ") and rows x K");
  const uint32_t per = n / rows;
  cand_.clear();
  for (uint32_t i = 0; i < n; ++i) {
    if (pred[i] >= nu) {  // advice: dropped before any key is computed
      if (account) ++st_.pred_invalid;
      continue;
    }
    const uint32_t r = i / per, q = i % per;
    bool dup = false;  // an id twice in one row votes once
    for (uint32_t j = i - q; j < i && !dup; ++j) dup = pred[j] == pred[i];
    if (dup) continue;
    const float w = r < win_w_.size() ? win_w_[r] : 1.0f;
    bool found = false;
    for (Cand& c : cand_)
      if (c.unit == pred[i]) {
        c.votes += w;
        c.rank = std::min(c.rank, q);
        found = true;
        break;
      }
    if (!found) cand_.push_back({w, q, pred[i]});
  }
  if (account) st_.predicted += cand_.size();
  std::sort(cand_.begin(), cand_.end(), [](const Cand& a, const Cand& b) {
    if (a.votes != b.votes) return a.votes > b.votes;
    if (a.rank != b.rank) return a.rank < b.rank;
    return a.unit < b.unit;
  });
}

uint32_t DgCore::prediction_bucket(float votes, uint32_t rank) {
  return uint32_t(std::min(4L, std::lround(votes))) * 3u + (rank <= 1 ? 0u : rank <= 3 ? 1u : 2u);
}

// Safe inside demand: no enter(), slot allocation, recency updates or demand joins.
// Window predictions must first go through the vote and precision filters.
void DgCore::predict_landings(uint32_t g, const uint32_t* ids, uint32_t n, uint32_t n_export) {
  if (!c_.landing_blocks) return;
  require(g < gated() && n <= kDgMaxIds, SS_E_INVALID, "prediction: invalid layer or count");
  uint32_t ranked[kDgMaxIds];
  if (wp_.enable && !win_w_.empty()) {
    rank_predictions(g, ids, n, n_export, false);
    n = 0;
    for (const auto& c : cand_) {
      if (!wp_.l1_cap || c.votes < wp_.l1_min_votes - 1e-6f) break;
      const auto b = prediction_bucket(c.votes, c.rank);
      if (wp_.l1_pmin > 0 && (bkt_hit_[b] + 1) / (bkt_n_[b] + 1) < wp_.l1_pmin) continue;
      ranked[n++] = c.unit;
    }
    ids = ranked;
  }
  for (uint32_t i = 0; i < n; ++i)
    if (ids[i] >= units(g)) return;  // legacy prediction validation owns invalid advice
  prune_predictions(g, ids, n);
  reclaim_lands();
  for (uint32_t i = 0; i < n && !free_lands_.empty(); ++i) {
    const auto k = key(g, ids[i]);
    if (e_[k].home == Home::File && !e_[k].landing_error) enqueue_landing(k);
  }
}

void DgCore::prefetch_landings(int g, const int32_t* ids, int n) {
  require(!reset_failed_, SS_E_BACKEND, "ss_dg_prefetch_landings: poisoned cache");
  require(g >= 0 && uint32_t(g) < gated() && n >= 0 && (!n || ids), SS_E_INVALID,
          "ss_dg_prefetch_landings: bad arguments");
  for (int i = 0; i < n; ++i)
    require(ids[i] >= 0 && uint32_t(ids[i]) < units(uint32_t(g)), SS_E_INVALID,
            "ss_dg_prefetch_landings: id out of range");
  if (!c_.landing_blocks) return;
  if (n > 0) reclaim_lands();
  // Explicit batches may queue behind active hints. Block ownership bounds the backlog.
  for (int i = 0; i < n; ++i) {
    const auto k = key(uint32_t(g), uint32_t(ids[i]));
    if (e_[k].home == Home::Landed && c_.landing_ttl > 1) refresh_landed(k);
    if (e_[k].home == Home::File && !e_[k].landing_error) enqueue_landing(k);
  }
}

void DgCore::enqueue_landing(uint32_t k) {
  Entry& x = e_[k];
  if (free_lands_.empty() && c_.landing_ttl > 1) {
    for (uint32_t cand = oldest_; cand != kNone; cand = e_[cand].newer) {
      if (e_[cand].home == Home::Landed && e_[cand].land_age) {
        unland(cand);
        ++st_.landing_expired;
        break;
      }
    }
  }
  if (free_lands_.empty()) {
    ++st_.landing_dropped_full;
    return;
  }
  const int32_t l = free_lands_.back();
  void* h = nullptr;
  try {
    const auto distance = (gated_of(k) + gated() - current_layer_) % gated();
    ReadScope advice({ReadClass::Hint, ReadClock::now() + std::chrono::milliseconds(distance)});
    if (spec_mode_) cached_lands_[size_t(l)] = kNone;
    h = t_->read_landing_begin(k, land_block(l));
  } catch (...) {  // advice: nothing begun, the block stays free, the key in its file
    if (hotpin()) x.landing_error = std::current_exception();
    ++st_.landing_failed;
    return;
  }
  free_lands_.pop_back();
  x.landing_index = uint32_t(landing_.size());
  landing_.push_back({k, l, h, false});
  land_owner_[size_t(l)] = k;
  x.rolling = false;
  x.home = Home::Landing;
  x.land = l;
  x.land_age = 0;
  --on_file_;
  ++on_land_;
  ++st_.landing_issued;
}

void DgCore::erase_landing(size_t i) {
  landing_[i] = landing_.back();
  e_[landing_[i].key].landing_index = uint32_t(i);
  landing_.pop_back();
}

void DgCore::join_landing(size_t i, const std::function<void()>& poll) {
  t_->promote_read(landing_[i].handle);
  const bool late = !t_->read_unit_done(landing_[i].handle);  // (a completed one: landed, not late)
  const auto t0 = std::chrono::steady_clock::now();
  if (late && poll) {
    // A prune can swap landing indices. The promoted demand handle stays owned.
    const auto key = landing_[i].key;
    void* handle = landing_[i].handle;
    while (!t_->wait_slice(handle)) poll();
    i = e_[key].landing_index;
  }
  const bool ok = end_landing(i);  // (failed: the key is file-homed again and read below as any file miss)
  if (late) {
    st_.landing_wait_ns += uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    if (ok) ++st_.landing_late;
  }
}

bool DgCore::end_landing(size_t i) {
  const LandRead r = landing_[i];
  erase_landing(i);
  bool ok = true;
  DgTransport::LandingEnd end;
  try {
    t_->read_landing_end(r.handle, &end);
  } catch (...) {
    // A verified Hotpin read that failed must never be published or silently
    // retried by a join. Legacy advice retains its best-effort semantics.
    if (hotpin()) e_[r.key].landing_error = std::current_exception();
    ok = false;
  }
  st_.landing_yields += end.yields;
  st_.partial_inherited_bytes += end.inherited;
  st_.demand_bytes += end.demanded;
  if (!ok) {
    st_.wasted_pred_bytes += end.predicted;
    ++st_.landing_failed;
    unland(r.key);
    return false;
  }
  e_[r.key].prediction_bytes = unit_bytes_ - end.aborted_bytes - end.demanded;
  st_.landing_read_bytes += unit_bytes_ - end.aborted_bytes;
  st_.landing_aborted_bytes += end.aborted_bytes;
  if (r.pruned && end.aborted_bytes) ++st_.landing_aborted_chunks;
  if (r.doomed || end.aborted) {  // its layer passed undemanded: never promoted (partial if aborted), its block free
    unland(r.key);
    ++st_.landing_expired_layer;
    return false;
  }
  e_[r.key].home = Home::Landed;
  publish_tier(r.key);
  refresh_landed(r.key);
  return true;
}

void DgCore::end_landings(const std::function<bool(uint32_t)>& pick) {
  for (size_t i = 0; i < landing_.size();) {
    if (pick(landing_[i].key)) end_landing(i);
    else ++i;
  }
}

void DgCore::unlink_landed(uint32_t k) {
  auto& x = e_[k];
  if (x.older != kNone) e_[x.older].newer = x.newer;
  else if (oldest_ == k) oldest_ = x.newer;
  if (x.newer != kNone) e_[x.newer].older = x.older;
  else if (newest_ == k) newest_ = x.older;
  x.older = x.newer = kNone;
}

void DgCore::refresh_landed(uint32_t k) {
  unlink_landed(k);
  if (newest_ == kNone) oldest_ = k;
  else e_[newest_].newer = k;
  e_[k].older = newest_;
  newest_ = k;
  e_[k].land_age = 0;
}

void DgCore::unland(uint32_t k) {
  unlink_landed(k);
  e_[k].rolling = false;
  Entry& x = e_[k];
  st_.wasted_pred_bytes += x.prediction_bytes;
  x.prediction_bytes = 0;
  free_lands_.push_back(x.land);
  land_owner_[size_t(x.land)] = kNone;
  x.land = -1;
  x.land_age = 0;
  x.home = Home::File;
  --on_land_;
  publish_tier(k);
  ++on_file_;
}

// synced: every stream that copied from a landing block was synchronized (each block free without a query)
void DgCore::reclaim_lands(bool synced) {
  size_t kept = 0;
  for (const LandBusy& b : land_busy_) {
    if (synced || t_->done(b.ev)) {
      free_lands_.push_back(b.land);
      event_pool_.push_back(b.ev);
    } else {
      land_busy_[kept++] = b;
    }
  }
  land_busy_.resize(kept);
}

// The derived write-back scheduling state of c_.wb_defer (at construction, and after set_wb_defer / reset_open).
void DgCore::apply_wb_defer() {
  if (c_.wb_defer) {
    wb_stream_ = c_.wb_on_d2h ? DgTransport::kD2h : DgTransport::kDem;
    layer_bytes_ = c_.wb_layer_bytes ? c_.wb_layer_bytes : t_->part_bytes(0);
    max_outstanding_ = c_.wb_max_outstanding ? c_.wb_max_outstanding : 2 * unit_bytes_;
    require(layer_bytes_ <= uint64_t(INT64_MAX) / 4, SS_E_INVALID, "device-gated: dg_wb_layer_bytes too large");
    if (c_.wb_on_d2h && !post_ready_ev_) post_ready_ev_ = event();
  } else {
    wb_stream_ = DgTransport::kDem;
    layer_bytes_ = 0;
    max_outstanding_ = 0;
  }
}

// Between tokens (persist: one load serves A/B arms with and without wbsched). Turning deferral off first submits
// every deferred write-back (they become ordinary recorded write-backs, collected as usual); either way the per-token
// credit / carry restart as after open. Placement only: the same bytes and arithmetic.
std::vector<uint32_t> DgCore::residency() const {
  std::vector<uint32_t> out;
  out.reserve(on_device_);
  for (uint32_t k = head_; k != kNone; k = e_[k].next)
    if (e_[k].home == Home::Device) out.push_back(k);
  if (c_.scored)
    std::stable_sort(out.begin(), out.end(), [this](uint32_t a, uint32_t b) {
      return frequency(a) > frequency(b);
    });
  return out;
}

// Lazy exponential decay, with a 128-pass half-life. The scale preserves
// fractional traffic weights while keeping admission comparisons integral.
uint32_t DgCore::decayed(const Entry& x, uint32_t heat, uint32_t half_life) const {
  if (!heat || epoch_ == x.score_epoch) return heat;
  const double steps = double(epoch_ - x.score_epoch) * 128 / frequency_interval_;
  return uint32_t(heat * std::exp2(-steps / half_life));
}

uint32_t DgCore::frequency(uint32_t k) const {
  const auto& x = e_[k];
  if (hotpin())
    return uint32_t((9ull * decayed(x, x.heat, 512) + 7ull * decayed(x, x.fast_heat, 24)) / 16);
  return dg_frequency(x.hits, epoch_ - x.demand_epoch, frequency_interval_);
}

uint32_t DgCore::effective_freq(uint32_t k) const {
  uint32_t freq = frequency(k);
  if (!prompt_heat_.empty()) {
    const uint32_t g = gated_of(k);
    const uint32_t age = prompt_pass_[g] - last_pass_[k];
    const uint32_t hint = prompt_heat_[k] >> std::min(31u, age);
    freq = std::max(freq, hint);
  }
  return freq;
}

// Reserve the final pinned destination before submitting I/O. Prefer redundant
// backing over a unique warm home. Compare against the least frequent host,
// breaking ties in LRU order. A failed read returns the block via undo_pending.
int32_t DgCore::promote_block(uint32_t prior, bool first_touch) {
  const uint32_t score = prior ? prior + demand_weight : 0;
  if (free_blocks_.empty() && !cold_.empty() && !backed_) {
    // Indexed at the decode transition. hunlink removes every promoted/dropped
    // home, and pending write-backs cannot enter this set.
    drop_host(cold_.back(), true);
  }
  if (free_blocks_.empty() && backed_) {
    for (uint32_t v = tail_; v != kNone; v = e_[v].prev) {
      auto& x = e_[v];
      if (!x.backed) continue;
      x.backed = false;
      --backed_;
      const int32_t b = x.block;
      x.block = -1;
      return b;
    }
  }
  if (free_blocks_.empty()) {
    // Only a unique RAM home needs protection from a one-shot scan.
    if (!c_.home_blocks) return -1;
    const uint32_t victim = coldest_host();
    if (victim == kNone) return -1;
    if (!score) {
      if (!first_touch) return -1;
      const auto& vx = e_[victim];
      if (vx.hits > 1 || !vx.demand_epoch || epoch_ - vx.demand_epoch <= 1024) return -1;
    } else if (4ull * score <= 5ull * frequency(victim)) {
      return -1;
    }
    drop_host(victim, true);
  }
  const int32_t b = free_blocks_.back();
  free_blocks_.pop_back();
  return b;
}

int32_t DgCore::warm_block() {
  if (!c_.file_backed || c_.no_admit) return -1;
  if (free_blocks_.empty() && !drop_host_coldest()) return -1;
  const int32_t b = free_blocks_.back();
  free_blocks_.pop_back();
  return b;
}

std::vector<uint32_t> DgCore::seed_order() const { return seed_order_with_counts(nullptr); }

std::vector<uint32_t> DgCore::seed_order_with_counts(std::vector<uint64_t>* counts_out) const {
  auto out = residency();
  if (!c_.disk_tier) {
    if (counts_out) {
      counts_out->resize(out.size());
      for (size_t i = 0; i < out.size(); ++i) (*counts_out)[i] = c_.scored ? effective_freq(out[i]) : e_[out[i]].hits;
    }
    return out;
  }
  for (uint32_t k = hhead_; k != kNone; k = e_[k].hnext) out.push_back(k);
  for (uint32_t k = 0; k < keys_; ++k)
    if (e_[k].home == Home::File || e_[k].home == Home::Landed)
      out.push_back(k);
  // Preserve device and host LRU order for ties. Untouched file keys only
  // fill gaps left by duplicate backing when demand history is short.
  std::stable_sort(out.begin(), out.end(), [this](uint32_t a, uint32_t b) {
    if (c_.scored && effective_freq(a) != effective_freq(b)) return effective_freq(a) > effective_freq(b);
    return e_[a].demand_epoch > e_[b].demand_epoch;
  });
  out.resize(std::min<size_t>(out.size(), size_t(c_.persistent_slots - c_.spare_target) + c_.home_blocks));
  if (counts_out) {
    counts_out->resize(out.size());
    for (size_t i = 0; i < out.size(); ++i) (*counts_out)[i] = c_.scored ? effective_freq(out[i]) : e_[out[i]].hits;
  }
  return out;
}

void DgCore::set_epoch_scale(uint32_t scale) {
  require(scale <= (UINT32_MAX / 128u), SS_E_INVALID, "ss_dg_set_epoch_scale: scale out of range");
  epoch_scale_ = scale;
  frequency_interval_ = 128u * (epoch_scale_ ? epoch_scale_ : (lm_g_ == kNone ? 1u : gated()));
}

void DgCore::set_wb_defer(bool on) {
  drain_pending();  // drain point: write-backs submitted (every read ended first)
  if (on == c_.wb_defer) return;
  if (!on)
    while (!deferred_.empty()) finish_deferred_front();
  c_.wb_defer = on;
  apply_wb_defer();
  credit_ = 0;
  prev_evict_ = 0;
}

void DgTransport::signal_ready_part(uint32_t, uint32_t) {
  fail(SS_E_UNSUPPORTED, "device-gated: this transport has no layer-token ready words");
}

void DgCore::set_layer_token(uint32_t g, const std::vector<uint32_t>& kept) {
  require(!reset_failed_, SS_E_BACKEND,
          "device-gated: the cache failed (a reset or a make_resident); close the poisoned context");
  no_ring("ss_dg_begin_layer");
  require(g < gated(), SS_E_INVALID, "device-gated: layer token of gated layer " + std::to_string(g) + " of " +
                                         std::to_string(gated()));
  lm_kept_.clear();
  for (uint32_t k : kept) {
    require(k < keys_, SS_E_INVALID, "device-gated: layer token: kept key out of range");
    if (lm_kept_.empty()) lm_kept_.assign(keys_, 0);
    lm_kept_[k] = 1;
  }
  lm_g_ = g;
  lm_part_ = kNone;
}

// A layer token's last resort for a demand (no free slot after the forced write-backs, no bank slot): the least
// recently used device unit of another gated layer, without a write-back in flight, leaves the device now (its slot is
// reused at once). The token never reads another gated layer, so unpublishing its entry mid-token is safe; the
// boundary's table upload agrees (write_entry updates the mirror). Its way down is the boundary's (accept in
// end_token): a clean copy (inclusive share) is its home again with no copy; else a free block takes a synchronous
// write-back; with no free block, the token's landed demand copies give theirs back (early admission), then the
// least recently homed pinned key drops to its file (three-tier); three-tier with still no block: the victim itself
// drops to its file (no copy: the file holds its bytes). dg_clean_evict: with no free block after early admission
// the victim drops to its file at once (no pinned key displaced; counted in clean_drops, as the boundary's).
// Placement only: no row reads a unit that moved.
bool DgCore::evict_other_layer(uint32_t g, uint32_t candidate) {
  drain_pending();  // (the caller drained already) no file read in flight while homes and blocks move
  uint32_t v = kNone;
  for (uint32_t k = tail_; k != kNone; k = e_[k].prev) {
    const Entry& x = e_[k];
    if (x.home != Home::Device || x.wb_pending || gated_of(k) == g) continue;
    if (fixed(k) || (!lm_kept_.empty() && lm_kept_[k] && mut_ != kIgnoreKeep)) continue;  // kept: never a victim (the boundary's rule)
    if (v == kNone || frequency(k) < frequency(v)) v = k;
    if (!hotpin() || !frequency(v)) break;
  }
  if (v == kNone || (hotpin() && 4ull * candidate < 5ull * frequency(v))) return false;
  Entry& x = e_[v];
  if (!hotpin() && !x.backed && !c_.file_backed && free_blocks_.empty()) {
    // The token's demand copies so far land (kDem synced): their source blocks are free now, as the boundary's
    // admission would free them (a demand unit copied from a block only; a prefetch keeps its admission bookkeeping
    // for the boundary; a unit read from its file holds no block and stays Coming until the boundary). The inclusive
    // share is not offered these blocks (the boundary would keep some as clean copies, inclusive_kept): they are
    // freed for the victim's write-back. Placement only: those units' next eviction copies back instead of dropping.
    t_->sync(DgTransport::kDem);
    for (uint32_t k : coming_) {
      Entry& c = e_[k];
      if (c.home != Home::Coming || c.via_prefetch || c.pf_done || c.block < 0) continue;
      c.home = Home::Device;
      c.pf_kind = 0;
      c.pf_late = false;
      if (mut_ != kEarlySourceFree) free_blocks_.push_back(c.block);  // (that mutation freed it at the fetch)
      c.block = -1;
      ++st_.lm_early_admits;
    }
  }
  // dg_clean_evict (the boundary's accept): with still no free block the victim goes to its file, no pinned unit
  // displaced for a block; else three-tier: RAM -> drop frees a block (no copy)
  const bool clean = !x.backed && clean_victim(v);
  if (!x.backed && !clean && free_blocks_.empty()) drop_host_coldest();
  if (!x.backed && free_blocks_.empty() && !c_.disk_tier) return false;
  const int32_t slot = x.slot;
  if (x.backed) {
    ++st_.inclusive_drops;
  } else if (clean || free_blocks_.empty()) {
    ++st_.disk_discards;  // three-tier: to its file, no copy
    if (clean) count_clean();
  } else {
    const int32_t b = free_blocks_.back();
    free_blocks_.pop_back();
    t_->d2h(slot, b);
    st_.expert_d2h_bytes += unit_bytes_;
    void* ev = event();
    t_->record(ev, DgTransport::kD2h);
    t_->event_sync(ev);
    event_pool_.push_back(ev);
    x.block = b;
    st_.wb_issued_bytes += unit_bytes_;
    st_.wb_completed_bytes += unit_bytes_;
    ++st_.writebacks_done;  // (a write-back that completed: the byte and unit counts agree)
  }
  unlink(v);
  --on_device_;
  to_lower(v);  // its block (written back or its clean copy): Host; else its file
  write_entry(DgTransport::kDem, v, -1);
  free_slots_.push_back(slot);
  ++st_.evicted;
  ++lc_[gated_of(v)].evicted;
  ++st_.lm_mid_evictions;
  return true;
}

uint32_t DgCore::gated_of(uint32_t k) const {
  return uint32_t(std::upper_bound(base_.begin(), base_.end(), k) - base_.begin()) - 1;
}

// Destruction: the reads in flight are ended (their errors dropped) before anything they write into can be freed;
// their copies are never enqueued (the owner drains or abandons the streams).
DgCore::~DgCore() {
  for (const Pending& p : pending_) {
    try {
      t_->read_unit_end(p.handle);
    } catch (...) {
    }
  }
  // landing reads too (one not running: dropped; one running: stopped at its next chunk): their blocks are freed
  for (const LandRead& r : landing_) {
    DgTransport::LandingEnd end;
    if (t_->read_landing_cancel(r.handle, &end)) continue;
    t_->read_landing_abort(r.handle);
    try {
      t_->read_landing_end(r.handle, &end);
    } catch (...) {
    }
  }
  for (void* ev : all_events_) t_->event_destroy(ev);
}

void DgCore::place(const std::vector<uint32_t>& residents, const std::vector<uint8_t>* disk,
                   const std::vector<uint32_t>& permanent) {
  drain_pending();  // drain point: the open placement
  // homes: the residents (by priority, then nothing else) on the device, every other key in a block
  const uint32_t dev_max = c_.persistent_slots - c_.spare_target;
  std::vector<uint8_t> placed(keys_, 0);
  std::vector<uint32_t> order;
  fixed_.clear();
  if (!permanent.empty()) {
    require(permanent.size() <= dev_max, SS_E_CAPACITY, "device-gated: too many fixed residents");
    fixed_.assign(keys_, 0);
    for (auto k : permanent) {
      require(k < keys_ && !fixed_[k], SS_E_INVALID, "device-gated: invalid fixed key");
      fixed_[k] = 1;
      order.push_back(k);
      placed[k] = 1;
    }
  }
  for (uint32_t k : residents) {
    require(k < keys_, SS_E_INVALID, "device-gated: resident key out of range");
    if (!placed[k] && order.size() < dev_max) {
      placed[k] = 1;
      order.push_back(k);
    }
  }
  const uint32_t dev0 = uint32_t(order.size());
  const bool three = c_.disk_tier;
  const std::vector<uint8_t> none(three && !disk ? keys_ : 0, 0);  // no flags: no plan-disk key
  if (three && !disk) disk = &none;
  require(!three || disk->size() == keys_, SS_E_INVALID, "device-gated: the disk flags do not cover the keys");
  // three-tier: which non-device keys get a block (plan-pinned first, then by priority), as flags in key order
  std::vector<uint8_t> blocked(keys_, 0);
  std::vector<uint32_t> host_rank;  // the pinned homes by priority (the recency order)
  if (three) {
    std::vector<uint8_t> seen(keys_, 0);
    std::vector<uint32_t> prio;
    for (uint32_t k : residents)
      if (k < keys_ && !seen[k]) {
        seen[k] = 1;
        prio.push_back(k);
      }
    for (uint32_t k = 0; k < keys_; ++k)
      if (!seen[k]) prio.push_back(k);
    const uint32_t cap = std::min(c_.home_blocks, c_.blocks);  // exact: 0 = no pinned home (all spares)
    for (int pass = 0; pass < 2; ++pass)
      for (uint32_t k : prio)
        if (!placed[k] && (*disk)[k] == uint8_t(pass) && host_rank.size() < cap) {
          blocked[k] = 1;
          host_rank.push_back(k);
        }
  } else {
    require(uint64_t(keys_) - dev0 <= c_.blocks, SS_E_CAPACITY, "device-gated: fewer host blocks than non-resident units");
  }
  int32_t next_block = 0;
  on_host_ = on_file_ = backed_ = 0;
  hhead_ = htail_ = hmid_ = kNone;
  hfront_n_ = 0;
  for (uint32_t k = 0; k < keys_; ++k) {
    Entry& x = e_[k];
    x = Entry{};
    if (!placed[k] && (!three || blocked[k])) {
      x.home = Home::Host;
      x.block = next_block++;
      if (!three) ++on_host_;
    } else if (!placed[k]) {
      x.home = Home::File;
      ++on_file_;
    }
  }
  for (size_t i = host_rank.size(); i-- > 0;) hpush(host_rank[i]);  // the first by priority most recent
  for (uint32_t i = 0; i < dev0; ++i) {
    Entry& x = e_[order[i]];
    x.home = Home::Device;
    x.slot = int32_t(i);
    table_[order[i]] = x.slot;  // (unmarked: the owner uploads the whole table at the open)
  }
  head_ = tail_ = kNone;
  for (uint32_t i = dev0; i-- > 0;) push_front(order[i]);  // the first resident most recent
  on_device_ = dev0;
  free_slots_.clear();
  free_blocks_.clear();
  for (uint32_t s = c_.persistent_slots; s-- > dev0;) free_slots_.push_back(int32_t(s));
  for (int32_t b = int32_t(c_.blocks); b-- > next_block;) free_blocks_.push_back(b);
  open_c_ = c_;
  open_e_ = e_;
  open_table_ = table_;
  open_free_slots_ = free_slots_;
  open_free_blocks_ = free_blocks_;
  open_head_ = head_;
  open_tail_ = tail_;
  open_on_device_ = on_device_;
  open_hhead_ = hhead_;
  open_htail_ = htail_;
  open_hmid_ = hmid_;
  open_hfront_n_ = hfront_n_;
  open_on_host_ = on_host_;
  open_on_file_ = on_file_;
  open_wp_ = wp_;
  open_rate_gbps_ = rate_gbps_;
  open_rate_set_ = rate_set_;
  open_stamp_ = stamp_;
}

// ---- recency list ----
void DgCore::unlink(uint32_t k) {
  Entry& x = e_[k];
  if (!x.in_list) return;
  if (x.prev != kNone) e_[x.prev].next = x.next; else head_ = x.next;
  if (x.next != kNone) e_[x.next].prev = x.prev; else tail_ = x.prev;
  x.prev = x.next = kNone;
  x.in_list = false;
}

void DgCore::push_front(uint32_t k) {
  Entry& x = e_[k];
  x.prev = kNone;
  x.next = head_;
  if (head_ != kNone) e_[head_].prev = k; else tail_ = k;
  head_ = k;
  x.in_list = true;
  if (c_.scored) {  // unique stamps: stamp_room() keeps the counter below kStampLimit before every pushing phase
    if (stamp_ == UINT64_MAX) broken("the recency stamp counter wrapped");
    x.lru_stamp = ++stamp_;
  }
}

void DgCore::stamp_room(const char* what) const {
  if (c_.scored && stamp_ > kStampLimit)
    fail(SS_E_BACKEND, std::string("device-gated: ") + what +
                           ": the scored eviction's recency stamp counter is exhausted (reopen the context)");
}

size_t DgCore::pending_writebacks() const {
  size_t pending = deferred_.size();
  for (const Writeback& w : wbs_) pending += w.discard ? 0u : 1u;
  return pending;
}

void* DgCore::event() {
  if (!event_pool_.empty()) {
    void* ev = event_pool_.back();
    event_pool_.pop_back();
    return ev;
  }
  void* ev = t_->event_create();
  all_events_.push_back(ev);
  return ev;
}

void DgCore::bind_tiers(uint8_t* tiers) {
  tiers_ = tiers;
  if (tiers_) for (uint32_t k = 0; k < keys_; ++k) publish_tier(k);
}

void DgCore::publish_tier(uint32_t k) {
  if (!tiers_) return;
  const auto h = e_[k].home;
  const uint8_t tier = table_[k] >= 0 ? 0 : (h == Home::File || h == Home::Landing ? 2 : 1);
#if defined(__GNUC__) || defined(__clang__)
  __atomic_store_n(tiers_ + k, tier, __ATOMIC_RELEASE);
#else
  std::atomic_thread_fence(std::memory_order_release);
  static_cast<volatile uint8_t*>(tiers_)[k] = tier;
#endif
}

// Every write of the mirror marks its key: per gated layer, the range from its first to its last changed key since the
// last upload. An upload writes only those ranges, so a layer none of whose entries changed (a held layer: its units
// are never victims) is never rewritten while an engine kernel may read it. Unchanged keys inside a range get their
// own (identical) value: the device table equals the mirror at every key after each upload.
void DgCore::set_entry(uint32_t k, int32_t v) {
  if (table_[k] != v) table_dirty_ = true;
  table_[k] = v;
  publish_tier(k);
  if (mut_ == kUnmarkedEntry) return;  // test-only: a write the next range upload would miss
  const uint32_t g = gated_of(k);
  mark_lo_[g] = std::min(mark_lo_[g], k);
  mark_hi_[g] = std::max(mark_hi_[g], k);
}

void DgCore::clear_marks() {
  std::fill(mark_lo_.begin(), mark_lo_.end(), kNone);
  std::fill(mark_hi_.begin(), mark_hi_.end(), 0u);
  table_dirty_ = false;
}

// One range per marked layer, then the kDem sync (also with no range, as the whole-table upload); the marks are
// cleared only once the transport accepted it (a failed upload keeps them for the retry).
void DgCore::upload() {
  if (!range_uploads_) {  // no held layer: the whole table in one copy, as before
    t_->upload_table(table_.data(), keys_);
    clear_marks();
    uploaded_valid_ = false;
    return;
  }
  uint32_t n = 0;
  for (uint32_t g = 0; g < gated(); ++g)
    if (mark_lo_[g] <= mark_hi_[g]) {
      ranges_[2 * n] = mark_lo_[g];
      ranges_[2 * n + 1] = mark_hi_[g] - mark_lo_[g] + 1;
      ++n;
    }
  t_->upload_table_ranges(table_.data(), ranges_.data(), n);
  if (!uploaded_valid_) {  // the first range upload: taken as the device's copy (assumed: every write since the last
                           // upload was marked; check() proves it from here on)
    uploaded_ = table_;
    uploaded_valid_ = true;
  } else {
    for (uint32_t i = 0; i < n; ++i)
      std::copy_n(table_.begin() + ranges_[2 * i], ranges_[2 * i + 1], uploaded_.begin() + ranges_[2 * i]);
  }
  clear_marks();
}

void DgCore::write_entry(DgTransport::Stream s, uint32_t k, int32_t v) {
  const bool was_dirty = table_dirty_;
  set_entry(k, v);
  t_->write_entry(s, k, v);
  table_dirty_ = was_dirty;  // device already received this entry on stream s (synced before end_token upload)
  if (uploaded_valid_) uploaded_[k] = v;  // on the device too (the mark stays: the next upload rewrites the same value)
}

// Finished write-backs, in order: the key's home becomes its block and the slot is free; a discarded one (the key
// was resurrected) only returns its block. Callable inside a token: the entries were reset at the boundary that
// started the write-back. Every record here has its event recorded after its last submitted copy (a deferred one
// enters wbs_ only then), so done() never answers for a stale or never-recorded event.
uint32_t DgCore::collect() {
  uint32_t n = 0;
  while (!wbs_.empty()) {
    Writeback& w = wbs_.front();
    if (!t_->done(w.done)) break;
    Entry& x = e_[w.key];
    x.wb_pending = false;
    if (w.discard) {
      free_blocks_.push_back(w.block);
      if (mut_ == kFreeResurrectedSlot) free_slots_.push_back(w.slot);
    } else {
      x.home = Home::Host;
      x.block = w.block;
      x.slot = -1;
      hpush(w.key);
      free_slots_.push_back(w.slot);
    }
    ++n;
    outstanding_ -= w.bytes;
    st_.wb_completed_bytes += w.bytes;
    event_pool_.push_back(w.done);
    wbs_.pop_front();
  }
  st_.writebacks_done += n;
  return n;
}

// ---- wb_defer: the deferred write-backs (Unsubmitted -> Partial -> recorded, in wbs_) ----
// One more part of a deferred record; the cursor moves only once the copy was accepted.
void DgCore::submit_part(Deferred& d) {
  const uint32_t p = d.parts_done;
  t_->d2h_part(wb_stream_, d.slot, d.block, p);
  if (auto* e = ss_dg_capture_reserve(capture_)) {
    *e = ss_dg_capture_event{};
    e->kind = 3; e->seq = seq_; e->layer = gated_of(d.key); e->n_ids = 1;
    e->ids[0] = d.key - base_[e->layer]; e->slot = d.slot; e->block = d.block;
    e->flags = p; e->counts[0] = t_->part_bytes(p);
  }
  ++d.parts_done;
  const uint64_t b = t_->part_bytes(p);
  d.bytes += b;
  outstanding_ += b;
  st_.expert_d2h_bytes += b;
  st_.wb_issued_bytes += b;
}

// The front's completion event, recorded after its submitted parts on the same stream; the record moves to wbs_.
// discard: the key was resurrected (it keeps its slot, the block returns at collection, unsent parts are never sent).
void* DgCore::record_deferred_front(bool discard) {
  Deferred& d = deferred_.front();
  void* ev = event();
  try {
    t_->record(ev, wb_stream_);
  } catch (...) {
    event_pool_.push_back(ev);  // the record stays deferred: its block is never recycled
    throw;
  }
  wbs_.push_back({d.key, d.slot, d.block, ev, discard, d.bytes});
  deferred_.pop_front();
  return ev;
}

void* DgCore::finish_deferred_front() {
  Deferred& d = deferred_.front();
  const uint32_t P = t_->parts();
  if (mut_ == kRecordBeforeLastPart && P > 1) {  // the event before the last copy: collect may promote a torn block
    while (d.parts_done + 1 < P) submit_part(d);
    void* ev = event();
    t_->record(ev, wb_stream_);
    submit_part(d);
    wbs_.push_back({d.key, d.slot, d.block, ev, false, d.bytes});
    deferred_.pop_front();
    return ev;
  }
  while (d.parts_done < P) submit_part(d);
  return record_deferred_front(false);
}

void DgCore::issue_writebacks(uint32_t g, const std::function<bool()>& ahead) {
  enter();
  if (deferred_.empty()) {
    credit_ = 0;
    return;
  }
  if (g + 1 >= gated()) return;
  const int64_t grant = int64_t(layer_bytes_);
  const int64_t cap = int64_t(std::min<uint64_t>(max_outstanding_, uint64_t(INT64_MAX)));
  credit_ = std::min<int64_t>(credit_ + grant, cap);  // accumulate unused credit across layers up to max_outstanding_
  st_.collected_mid += collect();
  bool after_ready = false;
  while (credit_ > 0 && !deferred_.empty() && outstanding_ < max_outstanding_ && !(ahead && ahead())) {
    if (wb_stream_ == DgTransport::kD2h && !after_ready && !t_->full_duplex()) {  // single-CE kD2h: behind the ready (and copies) already on kDem
      t_->record(post_ready_ev_, DgTransport::kDem);
      t_->wait(DgTransport::kD2h, post_ready_ev_);
      after_ready = true;
    }
    Deferred& d = deferred_.front();
    credit_ -= int64_t(t_->part_bytes(d.parts_done));
    if (d.parts_done + 1 == t_->parts()) finish_deferred_front();
    else submit_part(d);
  }
}

// A demand without a free slot while victims are deferred: wait for the oldest live write-back already in flight, or,
// with none, finish the deferred front and wait for it; again until a persistent slot is free (a completed discarded
// write-back returns only its block), then the usual fallback. Bypasses the credit and the outstanding cap.
void DgCore::force_free_slot() {
  while (free_slots_.empty() && !deferred_.empty()) {
    void* ev = nullptr;
    for (const Writeback& w : wbs_)
      if (!w.discard) {
        ev = w.done;
        break;
      }
    if (!ev) ev = finish_deferred_front();
    ++st_.wb_forced;
    const auto t0 = std::chrono::steady_clock::now();
    t_->event_sync(ev);
    st_.wb_forced_wait_ns += uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    st_.collected_mid += collect();
  }
}

// A demand bank slot of gated layer g: bank g & 1, reused two gated layers later (the device finished layer g - 2
// before layer g's export, which triggered this fetch). The previous alias of the slot is unpublished first.
int32_t DgCore::take_bank_slot(uint32_t g) {
  const uint32_t b = g & 1u;
  if (bank_seq_[b] != seq_ || bank_layer_[b] != g) {
    bank_seq_[b] = seq_;
    bank_layer_[b] = g;
    bank_next_[b] = 0;
  }
  if (bank_next_[b] >= c_.bank_slots) return -1;
  const uint32_t idx = b * c_.bank_slots + bank_next_[b]++;
  const int32_t slot = int32_t(bank_first_ + idx);
  const uint32_t old = bank_key_[idx];
  if (old != kNone && e_[old].home == Home::Bank && e_[old].slot == slot) {
    drain_key(old);  // (its read, if one were still in flight: ended before the alias goes)
    to_lower(old);  // its block (two-tier: always), or its file (fetched from it)
    if (mut_ != kNoBankUnpublish) write_entry(DgTransport::kDem, old, -1);
  }
  bank_key_[idx] = kNone;
  return slot;
}

void DgCore::begin_token(uint32_t seq, const std::vector<uint8_t>* run) {
  require(!leased(), SS_E_INVALID, "decode: active arena lease");
  require(!reset_failed_, SS_E_BACKEND,
          "device-gated: the cache failed (a reset or a make_resident); close the poisoned context");
  require(!run || run->size() == gated(), SS_E_INVALID, "device-gated: the exported layers do not cover the gated layers");
  no_ring("ss_begin");
  enter();
  if (spec_mode_) discard_candidates();
  if (run) std::copy(run->begin(), run->end(), run_.begin());
  else std::fill(run_.begin(), run_.end(), uint8_t(1));
  if (c_.scored) {  // the token's epoch (the first is 1); one token cannot push more than 2^40 stamps
    stamp_room("begin_token");
    require(epoch_ < (uint64_t(1) << 63), SS_E_BACKEND,
            "device-gated: the scored eviction's epoch counter is exhausted");
    if (!prompt_pass_.empty() && std::any_of(run_.begin(), run_.end(), [](uint8_t v) { return v != 0; }))
      seed_prompt();
    ++epoch_;
    current_layer_ = lm_g_ == kNone ? 0 : lm_g_;
    touched_.clear();
    layer_exported_ = false;
    device_floor_ = kNone;
    frequency_interval_ = 128u * (epoch_scale_ ? epoch_scale_ : (lm_g_ == kNone ? 1u : gated()));
  }
  seq_ = seq;
  last_res_g_ = kNone;
  pf_token_ = 0;
  demand_free_used_ = 0;
  std::fill(pf_layer_.begin(), pf_layer_.end(), 0);
  std::fill(layer_missed_.begin(), layer_missed_.end(), uint8_t(0));
  std::fill(served_.begin(), served_.end(), uint8_t(0));
  pred_.clear();
  pred_layer_ = kNone;
}

bool DgCore::on_device_or_coming(uint32_t g, uint32_t unit) const {
  const Home h = e_[key(g, unit)].home;
  return h == Home::Device || h == Home::Coming || h == Home::Bank;
}

bool DgCore::fetch(uint32_t g, uint32_t unit, bool prefetch) { return fetch_impl(g, unit, prefetch, true); }

// budgeted = false: a winpf prior prefetch between tokens (its own caps and byte budget; the per-token budgets are
// reset at begin_token).
// Overlapped file misses: a fetch that does nothing (over budget, a key on the device, a file key a prefetch may not
// read) reads one home and changes nothing, so it keeps the reads in flight; a fetch of a coming key ends that key's
// read if it is in flight. Every other path of a miss keeps them too (pressure mode takes these on every miss):
//  - resurrection: its key is Evicting (a read's key never is) and its slot is that key's; it cancels / records its
//    own write-back and publishes its own entry;
//  - a copy from a pinned block: another key, its own slot and block (a host block, never a staging buffer);
//  - collect(): retires recorded write-backs only, whose keys are Evicting or resurrected (never a read's key: a key
//    read from its file has no write-back record, check()), their slots (each held once) and host blocks back to the
//    free lists, their events (recorded, never a read's) to the pool; done() is a host query;
//  - force_free_slot(): submits / waits on deferred write-backs (victims chosen at the last boundary, after every read
//    ended: Evicting keys, their slots, host blocks), then collect();
//  - a bank slot: unpublishes the slot's previous alias, a key of layer g - 2 (its reads ended at its ready; a
//    targeted drain covers it anyway).
// Drain points here: the oldest past the queue depth, take_stage (a staging buffer reused), the bank slot's alias,
// the no-slot fallback (an internal error), and everything with synchronous reads (disk_queue 1).
bool DgCore::fetch_impl(uint32_t g, uint32_t unit, bool prefetch, bool budgeted, Publication* defer) {
  const uint32_t k = key(g, unit);
  Entry& x = e_[k];
  if (x.home == Home::Landing || x.home == Home::Landed) {
    if (prefetch) return false;  // a landing is promoted by a demand only: an advice never takes a slot for it
    if (x.home == Home::Landing) {  // its read ends now (out of order; the transport starts it if still queued)
      const size_t i = x.landing_index;
      join_landing(i);
    }
  }
  if (!prefetch && x.landing_error) std::rethrow_exception(x.landing_error);
  // a prefetch over budget does nothing at all (no copy and no resurrection); dg_no_admit issues none
  if (prefetch && budgeted && (pf_layer_[g] >= c_.prefetch_per_layer || pf_token_ >= c_.prefetch_per_token))
    return false;
  if (prefetch && c_.no_admit) return false;
  switch (x.home) {
    case Home::Coming:
      drain_key(k);  // (its own prefetch read in flight: ended; nothing else to do)
      return false;
    case Home::Device:
    case Home::Bank:
      return false;
    case Home::Evicting: {  // resurrect: the slot still holds the bytes (the write-back only reads them)
      // wb_defer, a deferred record of k. Nothing submitted: cancelled (the record goes first, then its block returns
      // unread). Partly submitted (only the front): its event after the submitted parts, discarded; the unsent parts
      // are never needed (a discarded block never becomes a home). Either way published on kDem below, as any
      // resurrection, also for a prefetch: a later demand covers a Device key without a wait, kDem orders it.
      for (auto it = deferred_.begin(); it != deferred_.end(); ++it) {
        if (it->key != k) continue;
        if (it->parts_done == 0) {
          const int32_t b = it->block;
          deferred_.erase(it);
          free_blocks_.push_back(b);
          x.wb_pending = false;
          ++st_.wb_cancelled;
          st_.wb_cancelled_bytes += unit_bytes_;
        } else {
          require(it == deferred_.begin(), SS_E_BACKEND, "device-gated: parts submitted behind the deferred front");
          st_.wb_cancelled_bytes += unit_bytes_ - it->bytes;
          record_deferred_front(true);  // wb_pending stays until its collection
        }
        x.home = Home::Device;
        x.block = -1;
        write_entry(DgTransport::kDem, k, x.slot);
        push_front(k);
        ++on_device_;
        ++st_.resurrected;
        return true;
      }
      for (Writeback& w : wbs_)
        if (w.key == k && !w.discard) {
          w.discard = true;
          break;
        }
      x.home = Home::Device;
      x.block = -1;  // the destination block now belongs to the discarded write-back
      write_entry(DgTransport::kDem, k, x.slot);
      push_front(k);
      ++on_device_;
      ++st_.resurrected;
      return true;
    }
    case Home::Host:
    case Home::Landed:  // (a demand: a copy from its landing block below, as from a pinned block)
      break;
    case Home::File:  // three-tier: a file read below; a prefetch only with disk_prefetch
      if (prefetch && !c_.disk_prefetch) return false;
      break;
    case Home::Landing:  // (ended above)
      broken("a landing read in flight at its demand");
  }
  int32_t slot = -1;
  bool bank = false, free_counted = false;
  // a prefetch keeps the reserve free; dg_pf_strict_admit: the spare target too (the demand misses' spares)
  const size_t reserve =
      prefetch ? (c_.pf_strict ? std::max<size_t>(c_.prefetch_reserve, c_.spare_target) : c_.prefetch_reserve) : 0u;
  // Fetch precedes serve_use, so demand_epoch is the previous distinct
  // token. One-offs go straight to the bank. Repeat demands compete at
  // the boundary, when all layers' scores and the keep list are final.
  const bool guard = c_.scored && c_.scored.hysteresis && lm_g_ == kNone;
  const bool pressure = free_slots_.size() <= c_.spare_target;
  if (guard && pressure && prefetch) return false;
  const bool filter = hotpin();
  const bool disk = x.home == Home::File || x.home == Home::Landed;
  if (filter && prefetch && (disk || pressure)) return false;
  const uint32_t prior = filter ? frequency(k) : 0;
  const bool repeat = filter && x.demand_epoch && epoch_ - x.demand_epoch < frequency_interval_;
  // Bank routing protects persistent VRAM independently of RAM admission.
  // Even the first touch can leave a RAM home when the bank releases it.
  // In in-place speculative admission, route to Home::Coming (spec_coming_) so
  // accepted drafts promote in-place and rejected drafts revert at zero cost.
  // In 2-tier UMA (home_blocks == 0) without pressure, fill free slots directly.
  bool bypass = filter && disk && !spec_in_place_ &&
                (c_.home_blocks ? (!repeat || prior <= demand_weight) : (pressure && !repeat));
  if (filter && !prefetch && pressure && !bypass) {
    // Within an epoch incumbent scores can only rise. Cache a lower
    // bound once and resolve ties and competing arrivals at the boundary.
    if (device_floor_ == kNone) {
      for (uint32_t v = tail_; v != kNone && device_floor_; v = e_[v].prev)
        if (e_[v].home == Home::Device && !e_[v].wb_pending)
          device_floor_ = std::min(device_floor_, frequency(v));
    }
    bypass = device_floor_ == kNone || 4ull * (prior + demand_weight) < 5ull * device_floor_;
  }
  const bool transient = c_.no_admit || (!filter && guard && pressure &&
      (!x.demand_epoch || epoch_ - x.demand_epoch >= 128));
  if (bypass) {
    slot = take_bank_slot(g);
    bank = slot >= 0;
    ++st_.hot_protected_skips;
  }
  if (transient) {  // a demand (prefetches return above): a bank slot, released at the boundary, its home unchanged
    slot = take_bank_slot(g);
    if (slot < 0) fail(SS_E_BACKEND, "device-gated: no bank slot for a miss of gated layer " +
                                         std::to_string(g) + " (more distinct misses than dg_max_ids)");
    bank = true;
  } else if (free_slots_.size() <= reserve || (pressure_ && !prefetch)) {
    st_.collected_mid += collect();
  }
  const bool capped = !prefetch && pressure_ && demand_free_used_ >= pressure_free_;
  if (!bank && !prefetch && !capped && free_slots_.empty()) force_free_slot();  // wb_defer only (else none deferred)
  if (bank) {
    // (dg_no_admit: taken above)
  } else if (!capped && free_slots_.size() > reserve) {
    if (!prefetch) ++demand_free_used_;
    free_counted = !prefetch;
    slot = free_slots_.back();
    free_slots_.pop_back();
  } else if (prefetch) {
    if (c_.pf_strict && free_slots_.size() > c_.prefetch_reserve) ++st_.pf_strict_refused;  // (strict refused it)
    return false;
  } else {
    slot = take_bank_slot(g);
    if (slot >= 0) {
      bank = true;
    } else {  // a layer has at most bank_slots distinct misses: only reachable through an internal error
      drain_pending();
      force_free_slot();
      while (free_slots_.empty() && !wbs_.empty()) {
        t_->event_sync(wbs_.front().done);
        collect();
        ++st_.stalled;
      }
      if (free_slots_.empty() && lm_g_ != kNone && !bypass) evict_other_layer(g, prior + demand_weight);
      if (free_slots_.empty()) fail(SS_E_BACKEND, "device-gated: no free slot, no bank slot, no write-back to wait for");
      slot = free_slots_.back();
      free_slots_.pop_back();
    }
  }
  const DgTransport::Stream s = prefetch ? DgTransport::kPf : DgTransport::kDem;
  const bool from_file = x.home == Home::File;
  if (from_file) {  // its bytes from the file into a staging buffer, then the same copy (once the read ended)
    const size_t depth = std::max<uint32_t>(c_.disk_queue, 1);
    int32_t stage = -1;
    void* h = nullptr;
    try {
      if (pending_.size() >= depth) {  // the queue depth: the completed reads first, then the oldest demand reads,
        end_reads([this](const Pending& p) { return t_->read_unit_done(p.handle); });  // then the oldest prefetches
        if (pending_.size() >= depth && !c_.pf_legacy) {  // (DG_PF_LEGACY: the oldest, whatever they are)
          size_t n = pending_.size() + 1 - depth;
          end_reads([&n](const Pending& p) {
            if (n == 0 || p.prefetch) return false;
            --n;
            return true;
          });
        }
        if (pending_.size() >= depth) drain_pending(pending_.size() + 1 - depth);
      }
      const bool warm = !guard || (x.demand_epoch && epoch_ - x.demand_epoch < 512);
      if (filter) {
        stage = promote_block(repeat ? prior : 0, !repeat && !prefetch);
      } else {
        stage = bank && warm ? keep_block() : -1;  // dg_bank_keep: into its RAM home (no staging buffer), else staged
        if (stage < 0 && !prefetch) stage = warm_block();
      }
      if (stage < 0) stage = take_stage();
      const auto t0 = std::chrono::steady_clock::now();
      ReadScope request({prefetch ? ReadClass::Hint : ReadClass::Demand, ReadClock::now()});
      if (spec_mode_ && t_->stages_payload() && uint32_t(stage) >= c_.blocks)
        cached_stages_[uint32_t(stage) - c_.blocks] = k;
      h = t_->read_slot_begin(k, stage, slot);
      st_.disk_read_ns += uint64_t(
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    } catch (...) {  // nothing begun for this key: its slot goes back (a bank slot stays used, unpublished)
      if (!bank) {
        free_slots_.push_back(slot);
        if (free_counted) --demand_free_used_;
      }
      if (stage >= 0 && uint32_t(stage) < c_.blocks) free_blocks_.push_back(stage);  // (a kept block: free again)
      throw;
    }
    if (uint32_t(stage) < c_.blocks) {  // dg_bank_keep: the block is the unit's; to_lower makes it its RAM home
      x.block = stage;
      x.keep_mid = bank && c_.bank_keep == 2;
      if (bank) ++st_.bank_kept;
    }
    if (!pending_.empty()) ++st_.disk_overlapped;
    pending_.push_back({k, slot, stage, s, prefetch, bank, free_counted, h, entries_});
    st_.disk_max_in_flight = std::max<uint64_t>(st_.disk_max_in_flight, pending_.size());
    // Keep the published tier at file until finish_pending submits the copy.
    table_[k] = slot;  // write_entry marks the range at completion
  } else if (x.home == Home::Landed) {  // its landing block is free again once this copy's event completed
    if (!prefetch && !spec_mode_) {
      x.block = filter ? promote_block(repeat ? prior : 0) : warm_block();
      if (filter && x.block >= 0) ++st_.ram_promotions;
    }
    const auto lane = t_->demand_stream();
    if (spec_mode_) cached_lands_[size_t(x.land)] = k;
    copy_in(lane, k, slot, land_block(x.land));
    void* ev = event();
    try {
      t_->record(ev, lane);
      // copy_in captured the pinned address. The reserved home cannot be a
      // pending WB target (collect releases it only after its event).
      if (x.block >= 0) t_->swap_host_blocks(x.block, land_block(x.land));
    } catch (...) {  // A transfer can still be reading the block. Poison the cache before reuse.
      event_pool_.push_back(ev);
      reset_failed_ = true;
      throw;
    }
    unlink_landed(k);
    land_busy_.push_back({x.land, ev});
    land_owner_[size_t(x.land)] = kNone;
    x.land = -1;
    x.land_age = 0;
    --on_land_;
    st_.useful_pred_bytes += x.prediction_bytes;
    x.prediction_bytes = 0;
    ++st_.landing_promoted;
  } else {
    const auto lane = prefetch ? s : t_->demand_stream();
    if (defer) {
      t_->h2d(lane, slot, x.block);
      set_entry(k, slot);
      *defer = {lane, k, slot};
    } else copy_in(lane, k, slot, x.block);
  }
  x.rolling = false;
  if (x.home == Home::Host) hunlink(k);
  else if (x.home == Home::File) --on_file_;
  if (from_file && x.keep_drop) {  // dg_bank_keep churn: dropped for a kept read, read back within 8 tokens
    if (st_.tokens + 1 - x.keep_drop <= 8) ++st_.bank_keep_rereads;
    x.keep_drop = 0;
  }
  if (disk && bypass && !prior && x.block < 0) ++st_.cold_bypass;
  x.transient = bypass && !bank;  // multipart overflow into a spare
  x.slot = slot;
  x.via_prefetch = prefetch;
  x.used = false;
  x.pf_kind = 0;
  x.pf_late = false;
  if (prefetch && !from_file) {  // (a file read's: with its copy)
    x.pf_done = event();
    t_->record(x.pf_done, s);
    if (mut_ == kEarlyEventRecycle) event_pool_.push_back(x.pf_done);
  }
  if (bank) {
    x.home = Home::Bank;
    if (spec_mode_) {
      cached_banks_[size_t(slot) - bank_first_] = k;
      if (!candidates_[k]) {
        candidates_[k] = disk ? uint8_t(2) : uint8_t(1);
        ++pending_candidates_;
        ++admit_.deferred;
      }
    }
    bank_key_[size_t(slot) - bank_first_] = k;
    banked_.push_back(k);
    ++st_.bank_serves;
    ++lc_[g].bank_serves;
  } else {
    x.home = Home::Coming;
    if (spec_in_place_ && !prefetch && !candidates_[k]) {
      candidates_[k] = uint8_t(3);
      ++pending_candidates_;
      ++admit_.deferred;
    }
    if (mut_ == kEarlySourceFree && x.block >= 0) free_blocks_.push_back(x.block);
    coming_.push_back(k);
    push_front(k);
    ++on_device_;
  }
  if (prefetch) {
    ++st_.prefetched;
    ++lc_[g].prefetched;
    ++pf_layer_[g];
    ++pf_token_;
  } else {
    ++st_.fetched;
    ++lc_[g].fetched;
  }
  if (from_file && c_.disk_queue <= 1) drain_pending();  // synchronous reads: the copy now, as before
  return true;
}

void DgCore::cover(uint32_t g, uint32_t unit) {
  Entry& x = e_[key(g, unit)];
  // only this key's copies land before ready; drain point: this key's read if in flight (a file prefetch's event is
  // recorded with its copy). The wait is on this key's event only: the other reads stay in flight.
  if (x.home == Home::Coming && x.via_prefetch && mut_ != kNoCover) drain_key(key(g, unit));
  if (x.home == Home::Coming && x.via_prefetch && x.pf_done && mut_ != kNoCover) {
    t_->wait(DgTransport::kDem, x.pf_done);
    ++st_.covered_waits;
    if (x.pf_kind && !x.pf_late) {  // winpf: the demand met the copy in flight (it may have landed meanwhile)
      x.pf_late = true;
      ++(x.pf_kind == 1 ? st_.prior_late : st_.l1_late);
    }
  }
}

void DgCore::touch(uint32_t k) {
  if (e_[k].touch_epoch == epoch_) return;
  e_[k].touch_epoch = epoch_;
  touched_.push_back(k);
}

void DgCore::use(uint32_t g, uint32_t unit, bool was_miss) {
  enter();
  const uint32_t k = key(g, unit);
  Entry& x = e_[k];
  ++st_.lookups;
  ++lc_[g].lookups;
  if (was_miss) {
    ++st_.misses;
    ++lc_[g].misses;
    if (!layer_missed_[g]) {
      layer_missed_[g] = 1;
      ++st_.miss_layers;
    }
  }
  if (spec_mode_ && candidates_[k]) return;  // no frequency credit for draft misses
  if (c_.scored && x.demand_epoch != epoch_) {
    // A real re-miss within 32 steps earns one extra demand of protection.
    const bool ghost = was_miss && x.dropped_epoch && epoch_ - x.dropped_epoch <= frequency_interval_ / 4;
    x.dropped_epoch = 0;
    if (hotpin()) {
      touch(k);
      x.hits = x.demand_epoch && epoch_ - x.demand_epoch <= frequency_interval_ / 4 ? 2 : 1;
      if (ghost) {
        x.heat = decayed(x, x.heat, 512) + demand_weight;
        x.fast_heat = decayed(x, x.fast_heat, 24) + demand_weight;
        x.score_epoch = epoch_;
      }
    } else x.hits = uint16_t(std::min(65535u, frequency(k) + (ghost ? 2u : 1u)));
  }
  x.demand_epoch = c_.scored ? epoch_ : st_.tokens + 1;  // a demand use (never a prefetch, a resurrection, a seed)
  if (x.via_prefetch && !x.used) {
    x.used = true;
    st_.useful_pred_bytes += x.prediction_bytes;
    x.prediction_bytes = 0;
    ++st_.prefetch_used;
    ++lc_[g].prefetch_used;
    if (x.pf_kind) ++(x.pf_kind == 1 ? st_.prior_used : st_.l1_used);
  }
  if (x.in_list) {
    unlink(k);
    push_front(k);
  }
}

// Drain points: the start (a public entry point: the demand reads), cover() of a prefetch (the demand reads and that
// key's), the end (drain_layer: its misses' reads and the reads of the prefetched units it routes, before its ready;
// the other prefetch reads stay in flight).
void DgCore::serve_demand(uint32_t g, const uint32_t* ids, uint32_t n, const DgMask& mask,
                          const std::function<void()>& on_reads) {
  enter();
  const uint32_t nu = units(g);
  for (uint32_t i = 0; i < n; ++i)  // before any key is computed (the export kernel already aborted the token)
    require(ids[i] < nu, SS_E_INVALID,
            "device-gated: layer " + std::to_string(g) + " exported id " + std::to_string(ids[i]) + " of " +
                std::to_string(nu));
  if (wp_.enable && !win_w_.empty() && (!wp_.top_k || n % wp_.top_k != 0))  // winpf: a hinted window's export
    fail(SS_E_BACKEND, "winpf: gated layer " + std::to_string(g) + " exported " + std::to_string(n) +
                           " ids: not rows x top_k (" + std::to_string(wp_.top_k) + ")");
  current_layer_ = g;
  shadow_demand(g, ids, n);  // (the homes before this layer's fetches)
  // Small per-occurrence observations only before ready. Classify duplicates and
  // materialize large records after publication; native action order is unchanged.
  struct Observation {
    uint32_t before, after, flags;
    int32_t slot, block;
  } observations[kDgMaxIds];
  if (capture_) for (uint32_t i = 0; i < n; ++i) {
    const uint32_t k = key(g, ids[i]);
    observations[i] = {uint32_t(home(k)), uint32_t(home(k)), 0, slot_of(k), block_of(k)};
  }
  if (diag_ && mask) t_->diag_mark(g, 0);
  bool first_marked = false;
  uint32_t first_read = kNone;  // dg_diag: the first fetched key while its read is in flight
  Publication burst[kDgMaxIds];
  size_t count = 0;
  auto miss = [&](uint32_t id, bool batch = false) {
    if (batch) {
      fetch_impl(g, id, false, true, &burst[count++]);
    } else fetch(g, id, false);
    if (diag_ && !first_marked) {
      first_marked = true;
      const uint32_t k = key(g, id);
      if (std::any_of(pending_.begin(), pending_.end(), [k](const Pending& p) { return p.key == k; })) first_read = k;
      else t_->diag_mark(g, 2);  // (dg_diag: the mark follows the first fetched unit's copies, enqueued already)
    }
  };
  // Within each batch retain export order: a repeated id is fetched at
  // its first occurrence and covered at the later ones (site.cu). Landings on: a miss whose landing read is still in
  // flight is fetched after the layer's other misses (their reads begun first, overlapping the wait for it).
  late_.clear();
  uint64_t late_covered = 0;
  // Promote the full demand set before any cover, stage drain or consumer
  // fence can block the service thread. No cursor or destination changes.
  if (!landing_.empty() || !pending_.empty()) {
    for (uint32_t i = n; i-- > 0;) {
      if (!mask.test(i)) continue;
      const auto k = key(g, ids[i]);
      const auto& x = e_[k];
      if (x.home == Home::Landing) t_->promote_read(landing_[x.landing_index].handle);
      if (x.home == Home::Coming && x.via_prefetch)
        for (const auto& p : pending_) if (p.key == k) t_->promote_read(p.handle);
    }
  }
  poll_landings();  // (a completed landing read is landed: only a read still running is late)
  // Freeze the RAM set before allocating file destinations. This also keeps
  // a cold RAM hit in this export from being reclaimed for an earlier miss.
  uint32_t order[kDgMaxIds], used = 0;
  DgMask ram{};
  if (hotpin() && !diag_ && mut_ != kEntryBeforeCopy) {
    for (uint32_t i = 0; i < n; ++i) {
      if (!mask.test(i) || home(key(g, ids[i])) != Home::Host) continue;
      ram.set(i);
      order[used++] = i;
    }
  }
  const auto ram_end = used;
  for (uint32_t i = 0; i < n; ++i)
    if (mask.test(i) && !ram.test(i)) order[used++] = i;
  for (uint32_t pos = 0; pos < used; ++pos) {
    const auto i = order[pos];
    uint64_t cap_fetch = 0, cap_res = 0, cap_bank = 0;
    if (capture_) {
      cap_fetch = st_.fetched; cap_res = st_.resurrected; cap_bank = st_.bank_serves;
      observations[i].before = uint32_t(home(key(g, ids[i])));
    }
    if (on_device_or_coming(g, ids[i])) {
      cover(g, ids[i]);
      ++st_.covered;
    } else if (c_.landing_blocks && e_[key(g, ids[i])].home == Home::Landing) {
      if (std::find(late_.begin(), late_.end(), ids[i]) != late_.end()) ++late_covered;
      else {
        late_.push_back(ids[i]);
      }
    } else {
      miss(ids[i], pos < ram_end);
    }
    if (capture_) {
      auto& o = observations[i]; const uint32_t k = key(g, ids[i]);
      o.after = uint32_t(home(k)); o.slot = slot_of(k); o.block = block_of(k);
      if (st_.fetched != cap_fetch) o.flags |= 2u;
      if (st_.resurrected != cap_res) o.flags |= 4u;
      if (st_.bank_serves != cap_bank) o.flags |= 8u;
    }
    if (pos + 1 == ram_end) {
      // Each publication follows the burst on its copy's original lane.
      for (size_t j = 0; j < count; ++j)
        write_entry(burst[j].lane, burst[j].key, burst[j].slot);
    }
  }
  // Give future hints spare readers only after this layer has issued its misses.
  if (on_reads && (!pending_.empty() || !late_.empty())) on_reads();
  // Submit completed demand copies before waiting for a slow landing or earlier disk read.
  if (!late_.empty() || pending_.size() > 1)
    end_reads([this](const Pending& p) { return !p.prefetch && t_->read_unit_done(p.handle); });
  for (uint32_t id : late_) {
    const auto& x = e_[key(g, id)];
    if (x.home == Home::Landing) join_landing(x.landing_index, on_reads);
    miss(id);
  }
  st_.covered += late_covered;  // (a repeated late miss: covered at its later occurrences, as any repeated miss)
  if (c_.landing_blocks && c_.landing_ttl == 0 && lm_g_ == kNone) {
    served_[g] = 1;
    expire_layer_landings(g, ids, n);
  }
  if (first_read != kNone) {  // every miss of the layer is issued first; then that one read ends, its copies enqueued,
    end_reads([first_read](const Pending& p) { return p.key == first_read; }, on_reads);
    t_->diag_mark(g, 2);
  }
  drain_layer(g, ids, n, on_reads);  // drain point: this layer's copies and entries (demand, routed prefetches)
  if (mask) signal(g);     // enqueued before its ready
  if (diag_ && mask) t_->diag_mark(g, 1);
  if (capture_) for (uint32_t i = 0; i < n; ++i) {
    bool duplicate = false;
    for (uint32_t j = 0; j < i; ++j) if (ids[j] == ids[i]) { duplicate = true; break; }
    if (duplicate) continue;
    if (auto* e = ss_dg_capture_reserve(capture_)) {
      *e = ss_dg_capture_event{};
      e->kind = 2; e->seq = seq_; e->layer = g; e->n_ids = 1; e->ids[0] = ids[i];
      e->home_before = observations[i].before; e->home_after = observations[i].after;
      e->slot = observations[i].slot; e->block = observations[i].block;
      for (uint32_t j = i; j < n; ++j) if (ids[j] == ids[i] && mask.test(j)) {
        const auto& o = observations[j];
        if (!e->valid) { e->home_before = o.before; e->valid = 1; }
        e->flags |= 1u | o.flags;
        e->home_after = o.after; e->slot = o.slot; e->block = o.block;
      }
      if ((e->flags & 1u) && !(e->flags & 6u)) e->flags |= 16u;
    }
  }
}

void DgCore::signal(uint32_t g) {
  drain_demand();  // drain point: the demand reads' copies and entries enqueued before the ready (serve_demand's
                   // drain_layer also ended the routed prefetch reads)
  t_->join_demand();
  if (lm_part_ != kNone) t_->signal_ready_part(lm_part_, seq_);
  else t_->signal_ready(g, seq_);
}

// The prediction shadow tally (ss_dg_stats.pred_shadow_file_*): no state but its own, no device work.
void DgCore::shadow_predict(uint32_t g_next, const uint32_t* pred, uint32_t n) {
  if (g_next >= gated()) return;
  shadow_has_[g_next] = 1;
  std::vector<uint32_t>& s = shadow_file_[g_next];
  for (uint32_t i = 0; i < n; ++i) {  // (a landing's home is still its file)
    if (pred[i] >= units(g_next) || !file_homed(e_[key(g_next, pred[i])].home)) continue;
    if (std::find(s.begin(), s.end(), pred[i]) != s.end()) continue;
    s.push_back(pred[i]);
    ++st_.pred_shadow_file_predicted;
    st_.pred_shadow_file_predicted_bytes += unit_bytes_;
  }
}

void DgCore::shadow_demand(uint32_t g, const uint32_t* ids, uint32_t n) {
  if (!shadow_has_[g]) return;
  std::vector<uint32_t>& s = shadow_file_[g];
  for (uint32_t i = 0; i < n; ++i) {
    if (std::find(ids, ids + i, ids[i]) != ids + i) continue;  // a repeated id once
    const bool predicted = std::find(s.begin(), s.end(), ids[i]) != s.end();
    if (!predicted && !file_homed(e_[key(g, ids[i])].home)) continue;  // (a predicted one: file-homed at prediction)
    ++st_.pred_shadow_file_demanded;
    st_.pred_shadow_file_demanded_bytes += unit_bytes_;
    if (predicted) {
      ++st_.pred_shadow_file_hit;
      st_.pred_shadow_file_hit_bytes += unit_bytes_;
    }
  }
  shadow_has_[g] = 0;
  s.clear();
}

void DgCore::serve_use(uint32_t g, const uint32_t* ids, uint32_t n, const DgMask& mask) {
  enter();
  const bool have_pred = pred_layer_ == g;
  uniq_.assign(ids, ids + n);
  std::sort(uniq_.begin(), uniq_.end());
  uniq_.erase(std::unique(uniq_.begin(), uniq_.end()), uniq_.end());
  if (c_.scored) {
    auto& cur = sc_[g].cur;
    if (lm_g_ == kNone) {
      cur.assign(uniq_.begin(), uniq_.end());
      score_history(g);
    } else {
      if (!layer_exported_) cur.clear();
      layer_exported_ = true;
      for (uint32_t id : uniq_)
        if (e_[key(g, id)].demand_epoch != epoch_) cur.push_back(id);
    }
  }
  for (uint32_t id : uniq_) {  // placement rounds: the unit's exports since the last round (saturating)
    uint32_t& h = rhits_[key(g, id)];
    if (h != UINT32_MAX) ++h;
  }
  for (uint32_t id : uniq_) {
    bool miss = false;
    for (uint32_t i = 0; i < n; ++i)
      if (ids[i] == id && mask.test(i)) miss = true;
    use(g, id, miss);
    if (have_pred && std::find(pred_.begin(), pred_.end(), id) != pred_.end()) ++st_.predicted_true;
  }
  pred_.clear();  // a prediction is for the next layer only (the replica clears it at every layer)
  pred_layer_ = kNone;
}

// Drain point: the start (a public entry point). Its prefetches' file reads stay in flight past the call: they end when
// layer g_next is demanded (cover of the key, at the latest its ready), or at a drain of everything.
void DgCore::serve_prediction(uint32_t g_next, const uint32_t* pred, uint32_t n, uint32_t n_export, bool ahead) {
  enter();
  shadow_predict(g_next, pred, n);  // before any filter or branch (the tally is independent of what is issued)
  serve_prediction_impl(g_next, pred, n, n_export, ahead);
}

void DgCore::serve_prediction_impl(uint32_t g_next, const uint32_t* pred, uint32_t n, uint32_t n_export, bool ahead) {
  if (g_next >= gated()) return;
  const uint32_t nu = units(g_next);
  if (wp_.enable && !win_w_.empty()) {
    // winpf: the window's row predictions ranked by weighted row votes, then by the best rank inside a row (the
    // predictor's order), then by unit (deterministic); the head is admitted under the l+1 cap, the vote floor, the
    // bucket precision floor, the generic budgets and the reserve.
    rank_predictions(g_next, pred, n, n_export, true);
    pred_.clear();
    for (const Cand& c : cand_) pred_.push_back(c.unit);
    pred_layer_ = g_next;
    st_.l1_candidates += cand_.size();
    if (ahead) {  // the device ran ahead: layer g_next's demand is (being) served; a copy now only adds FIFO bytes
      ++st_.l1_skipped_ahead;
      return;
    }
    uint32_t issued = 0;
    for (const Cand& c : cand_) {
      if (issued >= wp_.l1_cap || c.votes < wp_.l1_min_votes - 1e-6f) break;
      if (on_device_or_coming(g_next, c.unit)) continue;
      // landings on: a file-homed candidate lands (priced as a prefetch; outside l1_cap and the budgets)
      const bool lands = c_.landing_blocks && file_homed(e_[key(g_next, c.unit)].home);
      if (!lands && !c_.disk_prefetch && e_[key(g_next, c.unit)].home == Home::File) continue;  // demand only
      const uint32_t b = prediction_bucket(c.votes, c.rank);
      if (wp_.l1_pmin > 0 && (bkt_hit_[b] + 1) / (bkt_n_[b] + 1) < wp_.l1_pmin && ++explore_ % 64u != 0) {
        ++st_.l1_priced_out;
        continue;
      }
      if (lands) {
        advise_land(g_next, c.unit);
        continue;
      }
      if (!fetch(g_next, c.unit, true)) break;  // over a budget or the reserve
      Entry& x = e_[key(g_next, c.unit)];
      if (x.home == Home::Coming && x.via_prefetch) {  // (a resurrection costs no copy: not counted)
        x.pf_kind = 2;
        x.pf_bucket = uint8_t(b);
        ++st_.l1_issued;
        ++issued;
      }
    }
    if (issued) t_->flush(DgTransport::kPf);  // the copies start now (a file read's: flushed when it ends)
    return;
  }
  uniq_.clear();
  for (uint32_t i = 0; i < n; ++i) {  // keep the order: the budget keeps the head of the list
    if (pred[i] >= nu) {  // advice: dropped before any key is computed
      ++st_.pred_invalid;
      continue;
    }
    if (std::find(uniq_.begin(), uniq_.end(), pred[i]) == uniq_.end()) uniq_.push_back(pred[i]);
  }
  st_.predicted += uniq_.size();  // counted whatever the budget lets through (the replica's definition)
  pred_.assign(uniq_.begin(), uniq_.end());
  pred_layer_ = g_next;
  if (ahead && !c_.pf_legacy) {  // the device ran ahead: layer g_next's demand is (being) served; a copy now only
                                // adds bytes (as l+1; DG_PF_LEGACY: served as before)
    ++st_.pred_skipped_ahead;
    return;
  }
  for (uint32_t id : uniq_)
    if (!advise_land(g_next, id)) fetch(g_next, id, true);  // (landings on: a file-homed unit lands instead)
}

void DgCore::end_token(const std::vector<uint32_t>& keep, uint32_t rows) {
  require(rows > 0, SS_E_INVALID, "device-gated: boundary rows must be positive");
  last_rows_ = rows;
  drain_pending();  // drain point: the end of the token (before its streams are synchronized; victims are chosen
                    // below with no read in flight)
  // every copy and table write of the token has landed before anything is invalidated
  DgBoundaryTimes bt = bt_;  // published in one step at the end (a throw leaves the last complete one)
  std::chrono::steady_clock::time_point t;
  if (diag_) t = std::chrono::steady_clock::now();
  t_->sync(DgTransport::kDem);
  t_->sync(DgTransport::kPf);
  if (diag_) {
    bt.sync_us = us_since(t);
    t_->diag_boundary();
  }
  if (c_.landing_blocks) {
    // Reclaim completed copies and expire advice after its configured lifetime.
    // A multipart token covers just one layer. Keep rolling reads asynchronous
    // through intermediate boundaries, even with layer-local expiry (TTL 0).
    auto future = [&](uint32_t k) {
      return lm_g_ != kNone && e_[k].rolling && gated_of(k) > lm_g_;
    };
    if (c_.landing_ttl > 1) {
      poll_landings();  // in-flight destinations stay exclusively reserved
    } else {
      for (size_t i = 0; i < landing_.size();)
        if (future(landing_[i].key) || !cancel_landing(i)) ++i;
      end_landings([&](uint32_t k) { return !future(k); });
    }
    reclaim_lands(true);
    for (uint32_t l = 0; l < c_.landing_blocks; ++l) {
      const uint32_t k = land_owner_[l];
      if (k == kNone || e_[k].home != Home::Landed || future(k)) continue;
      if (++e_[k].land_age < std::max<uint32_t>(c_.landing_ttl, 1)) continue;
      unland(k);
      ++st_.landing_expired;
    }
  }
  // A layer token may export several overlapping parts, each up to max_ids.
  if (c_.scored && layer_exported_) {
    auto& cur = sc_[lm_g_].cur;
    std::sort(cur.begin(), cur.end());
    score_history(lm_g_);
  }
  // Only verified demand contributes, once per token per key.
  if (hotpin()) {
    const uint32_t weight = rows > 1 && win_w_.empty() ? 3500 : demand_weight;
    for (uint32_t k : touched_) {
      auto& x = e_[k];
      auto update = [&](uint32_t heat, uint32_t half_life) {
        return uint32_t(std::min<uint64_t>(UINT32_MAX - demand_weight,
            uint64_t(decayed(x, heat, half_life)) + weight));
      };
      x.heat = update(x.heat, 512);
      x.fast_heat = update(x.fast_heat, 24);
      x.score_epoch = epoch_;
    }
  }
  const bool hinted = !win_w_.empty();  // winpf: this token was a hinted window
  std::vector<uint8_t> keep_mask;
  if (!keep.empty()) {
    keep_mask.assign(keys_, 0);
    for (uint32_t k : keep)
      if (k < keys_) keep_mask[k] = 1;
  }
  auto kept = [&](uint32_t k) { return fixed(k) || (!keep_mask.empty() && keep_mask[k] && mut_ != kIgnoreKeep); };
  // Reclaim released prompt slots before scoring. A held slot is still
  // borrowed and must not force a compensating eviction at this boundary.
  size_t borrowed = 0;
  if (c_.prefill_ring) {
    // A held-only step runs prefill kernels without exporting demand IDs.
    // Keep the original floor and per-layer quotas across those steps.
    if (!prompt_.requests.empty() &&
        (keep.empty() || std::any_of(run_.begin(), run_.end(), [](uint8_t run) { return run != 0; })))
      prompt_ = {};
    for (uint32_t k = 0; k < keys_; ++k) {
      auto& x = e_[k];
      if (!x.prefill || x.home != Home::Device) continue;
      if (kept(k)) {
        ++borrowed;
        continue;
      }
      free_slots_.push_back(x.slot);
      unlink(k);
      --on_device_;
      to_lower(k);
      set_entry(k, -1);
    }
  }
  // Reject marginal promotions while their original block or file is
  // still valid. Each rejected demand returns one spare without D2H.
  // Rank globally so multiple candidates cannot claim the same victim.
  const bool filter = hotpin();
  if (filter) {
    for (uint32_t k : coming_) {
      auto& x = e_[k];
      if (x.home != Home::Coming || !x.transient || kept(k)) continue;
      x.transient = false;
      free_slots_.push_back(x.slot);
      to_lower(k);
      set_entry(k, -1);
      unlink(k);
      --on_device_;
    }
  }
  if (!coming_.empty() && !spec_in_place_ && (filter || (c_.scored && c_.scored.hysteresis && lm_g_ == kNone &&
                                      (!c_.scored_auto || rows > 1)))) {
    const size_t available = free_slots_.size() + pending_writebacks() + borrowed;
    if (available < c_.spare_target) {
      auto eligible = [&](uint32_t k) {
        const auto& x = e_[k];
        return (x.home == Home::Device || x.home == Home::Coming) && !x.wb_pending && !kept(k);
      };
      select_scored(c_.spare_target - available, eligible, false, true);
      for (const auto& cd : select_heap_) {
        auto& x = e_[cd.key];
        if (x.home != Home::Coming || (!filter && x.via_prefetch)) continue;
        if (x.pf_done) {
          event_pool_.push_back(x.pf_done);
          x.pf_done = nullptr;
        }
        st_.wasted_pred_bytes += x.prediction_bytes;
        x.prediction_bytes = 0;
        x.via_prefetch = false;
        x.pf_kind = 0;
        x.pf_late = false;
        if (filter) ++st_.hot_protected_skips;
        free_slots_.push_back(x.slot);
        to_lower(cd.key);
        set_entry(cd.key, -1);
        unlink(cd.key);
        --on_device_;
      }
    }
  }
  // an unused prefetch reverts in a winpf hinted window (revert_unused), or at every boundary (dg_pf_revert_unused)
  const bool revert = filter || (wp_.enable && wp_.revert_unused && hinted) || c_.pf_revert;
  for (uint32_t k : coming_) {  // admitted: device homes now, their source blocks are free
    Entry& x = e_[k];
    if (x.home != Home::Coming) continue;
    st_.wasted_pred_bytes += x.prediction_bytes;
    x.prediction_bytes = 0;
    if (x.pf_kind == 2) {  // winpf: the (votes, rank) bucket's online precision
      double& n = bkt_n_[x.pf_bucket];
      double& h = bkt_hit_[x.pf_bucket];
      n += 1;
      h += x.used ? 1 : 0;
      if (n > 4096) {
        n /= 2;
        h /= 2;
      }
    }
    if (revert && x.via_prefetch && !x.used && !kept(k)) {
      // an unused prefetch goes back to its source block, which still holds the bytes (a Coming unit's block is freed
      // only here, at admission), or read from its file (no block), to its file: no write-back. The device is done with
      // the token and kPf is synced (and every read ended); the table upload below unpublishes it.
      if (x.pf_kind) ++(x.pf_kind == 1 ? st_.prior_reverted : st_.l1_reverted);
      if (c_.pf_revert) {
        ++st_.pf_reverted;
        st_.pf_revert_bytes += unit_bytes_;
      }
      free_slots_.push_back(x.slot);
      // its block, or (read from its file) its file; dg_pf_revert_unused: at the pinned recency tail (an unused
      // prediction is not a use: the first to drop to its file)
      to_lower(k, c_.pf_revert);
      if (mut_ != kRevertKeepsEntry) set_entry(k, -1);
      unlink(k);
      --on_device_;
      x.via_prefetch = false;
      x.pf_kind = 0;
      x.pf_late = false;
      if (x.pf_done) {
        event_pool_.push_back(x.pf_done);
        x.pf_done = nullptr;
      }
      continue;
    }
    if (spec_in_place_ && candidates_[k] == uint8_t(3) && !kept(k)) {
      x.pf_kind = 0;
      x.pf_late = false;
      x.via_prefetch = false;
      if (x.pf_done) {
        event_pool_.push_back(x.pf_done);
        x.pf_done = nullptr;
      }
      spec_coming_.push_back(k);
      continue;
    }
    x.pf_kind = 0;
    x.pf_late = false;
    x.home = Home::Device;
    x.via_prefetch = false;
    if (x.pf_done) {
      event_pool_.push_back(x.pf_done);
      x.pf_done = nullptr;
    }
    finish_source(x, free_blocks_);
  }
  coming_.clear();
  std::fill(served_.begin(), served_.end(), uint8_t(0));  // (a window's priors after the boundary target the next token)
  std::fill(shadow_has_.begin(), shadow_has_.end(), uint8_t(0));  // a prediction never demanded: predicted only
  for (auto& s : shadow_file_) s.clear();
  for (uint32_t k : banked_) {  // bank units: back to their blocks (the upload below resets the entry)
    Entry& x = e_[k];
    if (x.home == Home::Bank) {
      to_lower(k);
      set_entry(k, -1);
    }
    if (x.pf_done) {  // never: a bank serve is a demand
      event_pool_.push_back(x.pf_done);
      x.pf_done = nullptr;
    }
    x.via_prefetch = false;
  }
  banked_.clear();
  std::fill(bank_key_.begin(), bank_key_.end(), kNone);
  bank_seq_[0] = bank_seq_[1] = 0;
  bank_layer_[0] = bank_layer_[1] = kNone;
  collect();
  // Victims: one acceptance loop fed by the policy's order (the recency tail, or the merged score lists), then the
  // pressure override from the recency head. Eligible = a device home, no write-back in flight, not kept (Coming units
  // were admitted or reverted above). A victim is accepted with a free block, until free + pending (in flight or
  // deferred) + accepted reaches the target; at the first victim without a block nothing more is accepted (it stays on
  // the device, coverage kept). Only the accepted list feeds the write-backs below. (A kept unused prefetch was admitted
  // above, not reverted: a kept unit on the device stays there.)
  // dg_no_admit: nothing was admitted, no boundary evicts (placement changes only through rounds / make_resident)
  const bool select = !c_.no_admit && spec_coming_.empty();
  const bool layer_token = lm_g_ != kNone;
  const bool want_score = select && (filter || (c_.scored && (!c_.scored_auto || rows > 1)));
  // A layer this token did not export (begin_token's run) was never served or ranked: it is ranked here from its
  // unchanged history (the bounded selector only needs it closed), so every list is this token's as after a full one.
  // Multipart scoring uses the bounded selector directly, without ranked lists.
  for (uint32_t g = 0; c_.scored && !layer_token && g < gated(); ++g)
    if (!run_[g]) {
      if (c_.boundary_score) sc_[g].list_epoch = epoch_;
      else rank_layer(g);
    }
  if (probe_) probe_();
  const size_t base = free_slots_.size() + pending_writebacks() + borrowed;
  victims_.clear();
  size_t got = 0;  // accepted victims: write-backs (victims_) and three-tier / inclusive drops (no copy)
  bool short_blocks = false;
  auto eligible = [&](uint32_t k) {
    const Entry& x = e_[k];
    return x.home == Home::Device && !(x.wb_pending && mut_ != kReevictPending) && !kept(k);
  };
  auto accept = [&](uint32_t k) {
    Entry& x = e_[k];
    const bool clean = !x.backed && clean_victim(k);
    if (x.backed || clean || (free_blocks_.empty() && !drop_host_coldest() && c_.disk_tier)) {
      // a clean copy (its block is its home again) or, three-tier with no block to free, its file: no copy
      if (x.backed) ++st_.inclusive_drops;
      else ++st_.disk_discards;
      if (clean) {
        count_clean();
        if (filter) x.dropped_epoch = epoch_;
      }
      unlink(k);
      --on_device_;
      free_slots_.push_back(x.slot);
      to_lower(k);
      set_entry(k, -1);
      ++st_.evicted;
      ++lc_[gated_of(k)].evicted;
      ++got;
      return true;
    }
    if (free_blocks_.empty()) {
      ++st_.evict_short;
      short_blocks = true;
      return false;
    }
    const int32_t b = free_blocks_.back();
    free_blocks_.pop_back();
    unlink(k);
    --on_device_;
    x.home = Home::Evicting;
    x.block = b;
    x.wb_pending = true;
    set_entry(k, -1);
    victims_.push_back(k);
    ++got;
    return true;
  };
  bool by_score = want_score;
  for (uint32_t g = 0; !layer_token && !filter && by_score && g < gated(); ++g) by_score = sc_[g].list_epoch == epoch_;
  if (want_score && !by_score) ++st_.score_fallbacks;  // invalid score metadata: this boundary uses the recency order
  if (by_score && (layer_token || filter || c_.boundary_score)) {
    // Same victims as the public sorted lists + merge: only eligibility can change after ranking, never a key's
    // score / epochs / stamp. At the boundary score only eligible keys and retain the needed smallest candidates.
    const auto start = std::chrono::steady_clock::now();
    const size_t need = c_.spare_target > base ? c_.spare_target - base : 0;
    select_scored(need, eligible, true);
    for (const ScoreCand& cd : select_heap_) {
      if (!accept(cd.key)) break;
      ++st_.scored_victims;
    }
    st_.score_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count());
  } else if (by_score) {
    // heap merge of the per-layer lists (each sorted by the same total order), stopped at the accepted target
    auto head = [&](uint32_t g) -> const ScoreCand& { return sc_[g].list[heap_pos_[g]]; };
    auto after = [&](uint32_t a, uint32_t b) { return cand_less(head(b), head(a)); };
    heap_.clear();
    for (uint32_t g = 0; g < gated(); ++g) {
      heap_pos_[g] = 0;
      if (!sc_[g].list.empty()) heap_.push_back(g);
    }
    std::make_heap(heap_.begin(), heap_.end(), after);
    while (!heap_.empty() && base + got < c_.spare_target) {
      std::pop_heap(heap_.begin(), heap_.end(), after);
      const uint32_t g = heap_.back();
      const uint32_t k = head(g).key;
      if (++heap_pos_[g] < sc_[g].list.size()) std::push_heap(heap_.begin(), heap_.end(), after);
      else heap_.pop_back();
      if (!eligible(k)) continue;
      if (!accept(k)) break;
      ++st_.scored_victims;
    }
  } else if (select) {
    for (uint32_t k = tail_; k != kNone && base + got < c_.spare_target;) {
      const uint32_t prev = e_[k].prev;
      if (eligible(k) && !accept(k)) break;
      k = prev;
    }
  }
  if (select && pressure_ && pressure_recent_ && !short_blocks) {  // the most recently used too (they come back soon)
    uint32_t n = 0;
    for (uint32_t k = head_; k != kNone && n < pressure_recent_;) {
      const uint32_t next = e_[k].next;
      if (eligible(k)) {
        if (!accept(k)) break;
        ++n;
      }
      k = next;
    }
  }
  const size_t n_evict = victims_.size();
  // The table first, then the write-backs, so the upload never queues behind them on a shared copy engine (as the
  // reference, cache.cpp:552-566). The device is done with the token, and an evicting slot is reused only after its
  // write-back's event.
  if (diag_) bt.select_us = us_since(t);
  if (table_dirty_) {
    upload();  // the device table = the host mirror (the changed layers' entries only)
  } else {
    if (range_uploads_ && !uploaded_valid_) {
      uploaded_ = table_;
      uploaded_valid_ = true;
    }
    clear_marks();
  }
  if (diag_) bt.upload_us = us_since(t);
  // wb_defer: a victim selected now is deferred into the next token, behind what the last token left. Of those older
  // records, as many as the larger of this and the last boundary's victim counts are carried along (pending counted
  // them above; the forced path guards a demand against starvation); the older excess is submitted now, in order,
  // after the upload (it may not delay it). Deferred victims are persistent slots only (a bank unit is
  // never in the recency list), and a keep list protects selection: it never cancels an older deferred victim.
  // (The new victims are queued first, behind the old ones: a failed copy leaves every victim with its record.)
  // File homes, when merged, are discards: no block, no write-back, outside pending and the credit.
  const size_t n_old = deferred_.size(), carry = std::max(n_evict, prev_evict_);
  const size_t n_flush = (spec_coming_.empty() && n_old > carry) ? n_old - carry : 0;
  if (spec_coming_.empty()) prev_evict_ = n_evict;
  credit_ = 0;
  for (size_t i = 0; c_.wb_defer && i < n_evict; ++i) {
    const uint32_t k = victims_[i];
    Entry& x = e_[k];
    deferred_.push_back({k, x.slot, x.block, 0, 0});
    if (mut_ == kEarlyDeferredSlot) free_slots_.push_back(x.slot);
    ++st_.wb_deferred;
    ++st_.evicted;
    ++lc_[gated_of(k)].evicted;
  }
  size_t n_issued = 0;
  const uint64_t issued0 = st_.wb_issued_bytes;
  for (; n_issued < n_flush; ++n_issued) finish_deferred_front();
  st_.wb_boundary_flushed += n_issued;
  st_.wb_boundary_flushed_bytes += st_.wb_issued_bytes - issued0;
  for (size_t i = 0; !c_.wb_defer && i < n_evict; ++i, ++n_issued) {
    const uint32_t k = victims_[i];
    Entry& x = e_[k];
    t_->d2h(x.slot, x.block);
    st_.expert_d2h_bytes += unit_bytes_;
    if (auto* e = ss_dg_capture_reserve(capture_)) {
      *e = ss_dg_capture_event{};
      e->kind = 3; e->seq = seq_; e->layer = gated_of(k); e->n_ids = 1;
      e->ids[0] = k - base_[e->layer]; e->slot = x.slot; e->block = x.block;
      e->flags = UINT32_MAX; e->counts[0] = unit_bytes_;  // whole expert
    }
    if (mut_ == kEarlyWritebackBlock) free_blocks_.push_back(x.block);
    void* ev = event();
    t_->record(ev, DgTransport::kD2h);
    wbs_.push_back({k, x.slot, x.block, ev, false, unit_bytes_});
    outstanding_ += unit_bytes_;
    st_.wb_issued_bytes += unit_bytes_;
    ++st_.evicted;
    ++lc_[gated_of(k)].evicted;
  }
  if (diag_) {
    if (n_issued && !c_.wb_defer) t_->diag_writebacks_issued();  // deferred: not on its stream, not measured
    bt.issue_us = us_since(t);
    bt.writebacks = uint32_t(n_evict);
    ++bt.boundaries;
    bt_ = bt;
  }
  win_sym_.clear();  // winpf: the window is done; the next hint starts the next window's rows
  win_w_.clear();
  prior_bytes_ = 0;
  ++st_.tokens;
  if (layer_token) ++st_.lm_tokens;
  lm_g_ = lm_part_ = kNone;
  lm_kept_.clear();
}

// ---- scored eviction (docs/design.md §3.8) ----
// serve_use of gated layer g: its unique sorted union is copied into cur first (serve_prediction reuses uniq_); then
// every (r in the previous token's union, e in this one) cell takes one saturating increment, its row sum only with
// it; the union enters the ring of the last kDgScoreWindow unions (ring counts follow); it becomes the previous one.
void DgCore::score_history(uint32_t g) {
  LayerScore& l = sc_[g];
  const uint32_t n = units(g);
  l.served = epoch_;
  for (uint32_t r : l.prev) {
    uint32_t* row = l.T.data() + size_t(r) * n;
    for (uint32_t e : l.cur) {
      if (row[e] == UINT32_MAX) {
        ++st_.score_saturated;
        continue;
      }
      ++row[e];
      ++l.rowsum[r];
    }
  }
  if (l.ring_n == kDgScoreWindow) {  // the oldest union leaves the window
    const uint32_t* old = l.ring.data() + size_t(l.ring_head) * n;
    for (uint32_t i = 0; i < l.ring_len[l.ring_head]; ++i) --l.cnt[old[i]];
    l.ring_head = (l.ring_head + 1) % kDgScoreWindow;
    --l.ring_n;
  }
  const uint32_t at = (l.ring_head + l.ring_n) % kDgScoreWindow;
  std::copy(l.cur.begin(), l.cur.end(), l.ring.begin() + ptrdiff_t(size_t(at) * n));
  l.ring_len[at] = uint32_t(l.cur.size());
  ++l.ring_n;
  for (uint32_t e : l.cur) ++l.cnt[e];
  l.prev.assign(l.cur.begin(), l.cur.end());
}

// For each device or coming unit e of layer g (wb_pending ones too: eligibility is the boundary's), cur = this token's
// union of g:
//   N = sum_{r in cur} T[r][e], D = sum_{r in cur} rowsum[r], P = ((|cur| N) << 16) / max(1, D)
//   F = (cnt[e] << 16) / 16, Rec = (1 << 16) / (1 + epoch - demand_epoch), S = w_t P + w_f F + w_r Rec
// (unsigned floor divisions; N < 2^38, D < 2^54, (|cur| N) << 16 < 2^60, S < 2^33), sorted by (S, demand epoch,
// stamp) and tagged with this epoch. A layer's union, epochs and stamps are final here: each layer is served once per
// token, its prefetches and resurrections come before its use, collection and admission never push.
void DgCore::score_layer(uint32_t g) {
  enter();
  if (!c_.scored) return;
  LayerScore& l = sc_[g];
  if (l.served != epoch_) return;  // not served this token: no list (the boundary falls back and counts it)
  if (mut_ == kSkipRank && g == 1 && epoch_ % 3 == 0) return;  // a layer left unranked: the boundary must fall back
  if (mut_ == kStaleList && g == 1 && (epoch_ & 1u) == 0 && l.list_epoch) {  // a list re-tagged, not re-ranked
    l.list_epoch = epoch_;
    return;
  }
  if (c_.boundary_score) {  // the service only closes the layer; AUTO's row count arrives at the boundary
    l.list_epoch = epoch_;
    return;
  }
  rank_layer(g);
}

void DgCore::rank_layer(uint32_t g) {
  LayerScore& l = sc_[g];
  const auto t0 = std::chrono::steady_clock::now();
  const uint32_t n = units(g);
  std::vector<uint32_t> scratch;  // kNoUnionSave: whatever the shared scratch holds now (in range)
  if (mut_ == kNoUnionSave)
    for (uint32_t r : uniq_)
      if (r < n) scratch.push_back(r);
  const std::vector<uint32_t>& cur = mut_ == kNoUnionSave ? scratch : l.cur;
  uint64_t D = 0;
  for (uint32_t r : cur) D += l.rowsum[r];
  l.list.clear();
  for (uint32_t u = 0; u < n; ++u) {
    const uint32_t k = base_[g] + u;
    const Entry& x = e_[k];
    if (x.home != Home::Device && x.home != Home::Coming) continue;
    // Keep the shared-scratch mutation meaningful in the reference path.
    if (mut_ == kNoUnionSave) l.cur.swap(scratch);
    l.list.push_back(score_candidate(g, u, D));
    if (mut_ == kNoUnionSave) l.cur.swap(scratch);
  }
  std::sort(l.list.begin(), l.list.end(), [this](const ScoreCand& a, const ScoreCand& b) { return cand_less(a, b); });
  l.list_epoch = epoch_;
  ++st_.score_layers;
  st_.score_candidates += l.list.size();
  st_.score_ns += uint64_t(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
}

// The bounded selection (the boundary's, and make_resident's under scoring): the `need` smallest eligible candidates of
// every gated layer by the public total order, ascending in select_heap_. The same victims as the per-layer lists +
// merge: a layer's candidates are scored from its current union, epochs and stamps.
void DgCore::select_scored(size_t need, const std::function<bool(uint32_t)>& eligible, bool count,
                           bool admission) {
  auto less = [this, admission](const ScoreCand& a, const ScoreCand& b) {
    if (admission) {
      const bool incoming_a = e_[a.key].home == Home::Coming;
      const bool incoming_b = e_[b.key].home == Home::Coming;
      if (incoming_a != incoming_b) {
        if (hotpin()) return incoming_a ? 4 * a.s < 5 * b.s : 5 * a.s <= 4 * b.s;
        // Scores fit in 33 bits. Exact 5:4 comparison, ties stay resident.
        return incoming_a ? 4 * a.s <= 5 * b.s : 5 * a.s < 4 * b.s;
      }
    }
    return cand_less(a, b);
  };
  select_heap_.clear();
  for (uint32_t g = 0; need && g < gated(); ++g) {
    uint64_t D = 0;
    for (uint32_t r : sc_[g].cur) D += sc_[g].rowsum[r];
    if (count) ++st_.score_layers;
    for (uint32_t u = 0; u < units(g); ++u) {
      if (!eligible(base_[g] + u)) continue;
      if (count) ++st_.score_candidates;
      const ScoreCand cd = score_candidate(g, u, D,
          !admission && select_heap_.size() == need ? &select_heap_.front() : nullptr);
      if (select_heap_.size() < need) {
        select_heap_.push_back(cd);
        std::push_heap(select_heap_.begin(), select_heap_.end(), less);
      } else if (less(cd, select_heap_.front())) {
        std::pop_heap(select_heap_.begin(), select_heap_.end(), less);
        select_heap_.back() = cd;
        std::push_heap(select_heap_.begin(), select_heap_.end(), less);
      }
    }
  }
  std::sort_heap(select_heap_.begin(), select_heap_.end(), less);
}

DgCore::ScoreCand DgCore::score_candidate(uint32_t g, uint32_t u, uint64_t D, const ScoreCand* cutoff) const {
  const LayerScore& l = sc_[g];
  const Entry& x = e_[base_[g] + u];
  const uint64_t F = (uint64_t(l.cnt[u]) << 16) / kDgScoreWindow;
  const uint64_t R = (uint64_t(1) << 16) / (1 + (epoch_ - x.demand_epoch));
  ScoreCand cd{uint64_t(c_.w_freq) * F + uint64_t(c_.w_rec) * R, x.demand_epoch, x.lru_stamp, base_[g] + u};
  // Hotpin uses demand equivalents in Q16, with a 45:35 slow/fast mix
  // inside frequency() and 20% for conditional transition probability.
  if (hotpin()) {
    const uint32_t freq = effective_freq(cd.key);
    cd.s = 80ull * freq * 65536 / demand_weight;
    if (l.cur.empty() || (cutoff && !cand_less(cd, *cutoff))) return cd;
    uint64_t sum = 0;
    for (uint32_t r : l.cur)
      sum += (uint64_t(l.T[size_t(r) * units(g) + u]) << 16) / std::max<uint64_t>(1, l.rowsum[r]);
    cd.s += 20 * sum / l.cur.size();
    return cd;
  }
  // All terms are nonnegative: if even F + Rec cannot enter the heap, skip the transition row reads entirely.
  if (cutoff && !cand_less(cd, *cutoff)) return cd;
  uint64_t N = 0;
  for (uint32_t r : l.cur) N += l.T[size_t(r) * units(g) + u];
  // A multipart union can exceed 64 units. Divide before scaling if
  // the numerator would overflow (rowsums bound N by D).
  const uint64_t numerator = uint64_t(l.cur.size()) * N;
  const uint64_t P = numerator <= (UINT64_MAX >> 16)
      ? (numerator << 16) / std::max<uint64_t>(1, D)
      : uint64_t(double(numerator) * 65536 / double(D));
  cd.s += uint64_t(c_.w_trans) * P;
  return cd;
}

void DgCore::set_policy(uint32_t policy) {
  drain_pending();  // drain point: between tokens, the policy (everything settled)
  require(policy <= 2, SS_E_INVALID, "device-gated: policy must be LRU, SCORED or SCORED_AUTO");
  no_ring("ss_dg_set_policy");
  require(!policy || !sc_.empty(), SS_E_INVALID, "device-gated: scoring must be provisioned at open");
  drain();
  collect();
  c_.scored.enabled = policy != 0;
  c_.scored_auto = policy == 2;
  reset_score();
  for (Entry& x : e_) {
    x.heat = x.fast_heat = 0;
    x.dropped_epoch = 0;
    x.score_epoch = x.touch_epoch = 0;
    x.hits = 0;
    x.demand_epoch = x.lru_stamp = 0;
  }
  stamp_ = 0;
  for (uint32_t k = tail_; k != kNone; k = e_[k].prev) e_[k].lru_stamp = ++stamp_;
}

void DgCore::load_profile(const void* data, uint64_t len, const std::string& identity) {
  drain_pending();  // drain point: open only
  require(c_.scored, SS_E_INVALID, "device-gated: a score profile needs policy SCORED");
  const DgProfileView v = dg_profile_check(data, len, c_.n_units, identity);
  const unsigned char* p = v.cells;
  for (uint32_t g = 0; g < gated(); ++g) {
    LayerScore& l = sc_[g];
    const uint32_t n = units(g);
    for (size_t i = 0; i < l.T.size(); ++i, p += 4)
      l.T[i] = uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
    for (uint32_t r = 0; r < n; ++r) {
      uint64_t sum = 0;
      for (uint32_t e = 0; e < n; ++e) sum += l.T[size_t(r) * n + e];
      l.rowsum[r] = sum;
    }
    l.open_T = l.T;  // the reset_open state
  }
  prov_ = v.provenance;
}

std::vector<uint32_t> DgCore::score_window(uint32_t g) const {
  const LayerScore& l = sc_[g];
  std::vector<uint32_t> v;
  for (uint32_t i = 0; i < l.ring_n; ++i) {
    const uint32_t a = (l.ring_head + i) % kDgScoreWindow;
    const auto first = l.ring.begin() + ptrdiff_t(size_t(a) * units(g));
    v.insert(v.end(), first, first + l.ring_len[a]);
    v.push_back(kNone);
  }
  return v;
}

void DgCore::reset_score() {
  for (uint32_t g = 0; g < uint32_t(sc_.size()); ++g) {
    LayerScore& l = sc_[g];
    const uint32_t n = units(g);
    if (l.open_T.empty()) std::fill(l.T.begin(), l.T.end(), 0u);
    else std::copy(l.open_T.begin(), l.open_T.end(), l.T.begin());
    for (uint32_t r = 0; r < n; ++r) {
      uint64_t sum = 0;
      for (uint32_t e = 0; e < n && !l.open_T.empty(); ++e) sum += l.T[size_t(r) * n + e];
      l.rowsum[r] = sum;
    }
    std::fill(l.cnt.begin(), l.cnt.end(), uint16_t(0));
    std::fill(l.ring.begin(), l.ring.end(), 0u);
    std::fill(l.ring_len.begin(), l.ring_len.end(), uint8_t(0));
    l.ring_head = l.ring_n = 0;
    l.prev.clear();
    l.cur.clear();
    l.served = 0;
    l.list.clear();
    l.list_epoch = 0;
  }
  prompt_pass_.clear();
  last_pass_.clear();
  prompt_heat_.clear();
  prompt_last_g_ = kNone;
  for (auto k : cold_) e_[k].cold_index = kNone;
  cold_.clear();
  epoch_ = 0;
  stamp_ = open_stamp_;
}

void DgCore::set_winpf(const DgWinpf& w) {
  drain_pending();  // drain point: a setting (between tokens)
  if (!rate_set_ || w.copy_gbps != wp_.copy_gbps) {  // a learned rate survives phase toggles with the same seed rate
    rate_gbps_ = w.copy_gbps;
    rate_set_ = true;
  }
  wp_ = w;
}

void DgCore::observe_copy(double unit_ms) {
  drain_pending();  // drain point: a setting (between tokens)
  if (!(unit_ms > 0) || !unit_bytes_) return;
  const double g = double(unit_bytes_) / (unit_ms * 1e6);
  if (g < 1 || g > 200) return;  // a stamp that cannot be a copy
  rate_gbps_ = 0.9 * rate_gbps_ + 0.1 * g;
}

// Drain point: the start (a public entry point). issue_prior's file reads stay in flight into the token (they end
// when their layer is demanded, or at a drain of everything).
void DgCore::window_hint(const int32_t* symbols, const float* weights, uint32_t rows) {
  no_ring("ss_dg_window_hint");
  enter();
  stamp_room("window_hint");
  ++st_.winpf_hints;
  st_.winpf_hint_rows += rows;
  for (uint32_t r = 0; r < rows; ++r) {  // at most 64 rows per window (the context refuses more)
    win_sym_.push_back(symbols[r]);
    const float w = weights ? weights[r] : 1.0f;
    win_w_.push_back(w > 0 ? std::min(w, 1.0f) : 0.0f);
  }
  const uint64_t issued0 = st_.prior_issued;
  issue_prior();
  if (st_.prior_issued != issued0) t_->flush(DgTransport::kPf);  // the prior copies start now (the draft runs)
}

void DgCore::issue_prior() {
  const uint32_t P = std::min(std::min(wp_.prior_layers, prior_.layers), gated());
  if (!wp_.enable || !wp_.prior_cap || !P) return;
  st_.collected_mid += collect();  // finished write-backs leave the ledger
  const uint64_t budget = uint64_t(double(wp_.prior_window_us) * rate_gbps_ * 1000.0);  // us x GB/s = bytes
  for (uint32_t g = 0; g < P; ++g) {
    const uint32_t nu = units(g);
    pcand_.clear();  // votes = P(no hinted row uses the unit), rank unused
    for (size_t i = 0; i < win_sym_.size(); ++i) {
      const auto it = prior_.row.find(win_sym_[i]);
      if (it == prior_.row.end()) continue;
      const size_t base = (size_t(it->second) * prior_.layers + g) * prior_.k;
      for (uint32_t j = 0; j < prior_.k; ++j) {
        const uint32_t u = prior_.unit[base + j];
        if (u >= nu) continue;
        const float p = std::min(1.0f, prior_.p[base + j] * win_w_[i]);
        bool found = false;
        for (Cand& x : pcand_)
          if (x.unit == u) {
            x.votes *= 1.0f - p;
            found = true;
            break;
          }
        if (!found) pcand_.push_back({1.0f - p, 0, u});
      }
    }
    std::sort(pcand_.begin(), pcand_.end(),
              [](const Cand& a, const Cand& b) { return a.votes != b.votes ? a.votes < b.votes : a.unit < b.unit; });
    uint32_t issued = 0;
    for (const Cand& x : pcand_) {
      if (issued >= wp_.prior_cap || 1.0f - x.votes < wp_.prior_pmin - 1e-6f) break;
      if (on_device_or_coming(g, x.unit)) continue;
      if (advise_land(g, x.unit)) continue;  // landings on: a file home lands (no copy: outside the byte budget)
      if (!c_.disk_prefetch && e_[key(g, x.unit)].home == Home::File) continue;  // demand only (three-tier)
      // the copy-engine budget of the window: every byte already queued (write-backs submitted and not collected:
      // conservative) comes first on a FIFO engine; a resurrection (Evicting) copies nothing
      if (e_[key(g, x.unit)].home != Home::Evicting && outstanding_ + prior_bytes_ + unit_bytes_ > budget) {
        ++st_.prior_budget_stops;
        return;
      }
      if (!fetch_impl(g, x.unit, true, false)) return;  // the reserve
      Entry& e = e_[key(g, x.unit)];
      if (e.home == Home::Coming && e.via_prefetch) {
        e.pf_kind = 1;
        prior_bytes_ += unit_bytes_;
        ++st_.prior_issued;
        ++issued;
      }
    }
  }
}

uint32_t DgCore::seed(const std::vector<uint32_t>& keys) {
  no_ring("ss_seed");
  drain_pending();  // drain point: between tokens (copies, then an upload)
  // winpf: prior prefetches issued between tokens are Coming with their entries already in the mirror; their bytes
  // land before the upload below publishes the mirror
  stamp_room("ss_seed");
  if (!coming_.empty() && mut_ != kSeedNoPfSync) t_->sync(DgTransport::kPf);
  collect();
  uint32_t n = 0;
  for (uint32_t k : keys) {
    require(k < keys_, SS_E_INVALID, "ss_seed: unit out of range");
    Entry& x = e_[k];
    if (x.home != Home::Host || free_slots_.size() <= c_.spare_target) continue;
    const int32_t slot = free_slots_.back();
    free_slots_.pop_back();
    t_->h2d(DgTransport::kDem, slot, x.block);
    hunlink(k);
    finish_source(x, free_blocks_);
    x.slot = slot;
    x.home = Home::Device;
    set_entry(k, slot);
    push_front(k);
    ++on_device_;
    ++n;
  }
  if (n) upload();  // syncs kDem: the copies landed before the blocks are reused
  return n;
}

// All copies have landed. Trade a borrowed slot for a cold resident before publishing
// the table, so even a full ring retains its original capacity for the next group.
void DgCore::promote_prompt(uint32_t g, const std::vector<uint32_t>& ids, const std::vector<uint8_t>& want,
                            const std::vector<uint8_t>& other, ResidentResult& result) {
  require(g < gated(), SS_E_INVALID, "promote_prompt: gated layer out of range");
  auto& p = prompt_;
  if (p.requests.empty()) {
    p.requests.resize(keys_);
    p.promoted.resize(gated());
    // Freeze the global floor once. Stable ties protect MRU residents even without scoring.
    p.cold = residency();
    p.cold.erase(std::remove_if(p.cold.begin(), p.cold.end(), [&](uint32_t k) {
      return fixed(k) || e_[k].prefill || e_[k].wb_pending;
    }), p.cold.end());
    const size_t budget = p.cold.size() * (100 - c_.prefill_hot_protect_pct) / 100;
    p.cold.erase(p.cold.begin(), p.cold.end() - ptrdiff_t(budget));
  }
  // IDs are distinct within a call. A repeated request or nonzero decayed
  // decode frequency is evidence of reuse. Never infer popularity from ID order.
  auto colder = [&](uint32_t a, uint32_t b) {
    if (p.requests[a] != p.requests[b]) return p.requests[a] < p.requests[b];
    return c_.scored && frequency(a) < frequency(b);
  };
  auto& top = p.promoted[g];
  std::vector<uint32_t> candidates;
  for (uint32_t u : ids) {
    const uint32_t k = key(g, u);
    if (p.requests[k] < UINT32_MAX) ++p.requests[k];
    if (e_[k].prefill && (p.requests[k] > 1 || (c_.scored && frequency(k))))
      candidates.push_back(k);
  }
  std::stable_sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) { return colder(b, a); });
  for (uint32_t k : candidates) {
    if (top.size() >= c_.prefill_promote_max) {
      auto low = std::min_element(top.begin(), top.end(), colder);
      if (!colder(*low, k)) break;
      // The former winner remains readable until its hold is released.
      e_[*low].prefill = true;
      *low = k;
    } else {
      auto it = std::find_if(p.cold.rbegin(), p.cold.rend(), [&](uint32_t v) {
        return !want[v] && !other[v] && p.requests[v] < 2 && e_[v].home == Home::Device && !e_[v].wb_pending;
      });
      if (it == p.cold.rend()) break;
      const uint32_t v = *it;
      p.cold.erase(it.base() - 1);
      top.push_back(k);
      res_victims_.push_back(v);
      ++result.evicted;
      if (!e_[v].backed) count_clean();
      free_slots_.push_back(e_[v].slot);
      unlink(v);
      --on_device_;
      to_lower(v);
      set_entry(v, -1);
    }
    e_[k].prefill = false;
  }
}

void DgCore::discard_candidates() {
  if (!spec_coming_.empty()) {
    for (uint32_t k : spec_coming_) {
      Entry& x = e_[k];
      if (x.home != Home::Coming) continue;
      free_slots_.push_back(x.slot);
      to_lower(k);
      set_entry(k, -1);
      unlink(k);
      --on_device_;
    }
    spec_coming_.clear();
    upload();
  }
  admit_.discarded = admit_.deferred - admit_.committed;
  if (pending_candidates_) {
    std::fill(candidates_.begin(), candidates_.end(), uint8_t(0));
    std::fill(cached_banks_.begin(), cached_banks_.end(), kNone);
    std::fill(cached_stages_.begin(), cached_stages_.end(), kNone);
    std::fill(cached_lands_.begin(), cached_lands_.end(), kNone);
    pending_candidates_ = 0;
  }
}

void DgCore::set_deferred(bool enable) {
  if (enable == spec_mode_) return;
  if (enable) {
    require(c_.bank_slots >= c_.max_ids, SS_E_CAPACITY, "deferred admission needs full demand banks");
    require(!leased(), SS_E_INVALID, "deferred admission cannot start while arena tail is borrowed");
    candidates_.assign(keys_, uint8_t(0));
    cached_banks_.assign(bank_key_.size(), kNone);
    cached_stages_.assign(stage_ev_.size(), kNone);
    cached_lands_.assign(land_owner_.size(), kNone);
    pending_candidates_ = 0;
    original_no_admit_ = c_.no_admit;
  }
  discard_candidates();
  const bool in_place = enable && c_.hotpin && c_.disk_tier && c_.scored && !original_no_admit_;
  spec_mode_ = enable;
  spec_in_place_ = in_place;
  c_.no_admit = (enable && !in_place) || original_no_admit_;
}

void DgCore::commit_admit(const ts_dg_unit* ids, unsigned n, const std::vector<uint32_t>& kept) {
  require(!reset_failed_, SS_E_BACKEND, "deferred admission: poisoned cache");
  require(spec_mode_ && (!n || ids) && n <= keys_ && !leased(), SS_E_INVALID, "invalid admission request");
  if (!n || !pending_candidates_) {
    discard_candidates();
    return;
  }
  std::vector<uint32_t> accepted;
  accepted.reserve(std::min<unsigned>(n, pending_candidates_));
  std::vector<uint8_t> seen(keys_, 0);
  for (unsigned i = 0; i < n; ++i) {
    const auto g = uint32_t(ids[i].gated), u = uint32_t(ids[i].unit);
    require(g < gated() && u < units(g), SS_E_INVALID, "expected a deferred miss");
    const uint32_t k = key(g, u);
    require(!seen[k], SS_E_INVALID, "ss_dg_commit_admit: duplicate id " + std::to_string(u));
    seen[k] = 1;
    if (!candidates_[k]) continue;
    accepted.push_back(k);
  }
  if (!spec_in_place_) {
    if (!accepted.empty()) {
      // All layers share a single capacity check, protected set and table upload.
      place_units(kNone, accepted, kept);
    }
    discard_candidates();
    return;
  }

  // HotPin in-place deferred commit:
  // 1. Credit verified demand heat for accepted candidates only (rejected drafts get 0 heat).
  // 2. Admit accepted spec_coming_ units in-place (zero extra copies!) and revert rejected ones
  //    in-place (zero evictions, zero writebacks!).
  // 3. Refill spare_target asynchronously via the normal dg_wb_defer path (zero sync stalls!).
  const uint32_t weight = last_rows_ > 1 && win_w_.empty() ? 3500 : demand_weight;
  for (uint32_t k : accepted) {
    Entry& x = e_[k];
    const bool ghost = x.dropped_epoch && epoch_ - x.dropped_epoch <= frequency_interval_ / 4;
    x.dropped_epoch = 0;
    x.hits = x.demand_epoch && epoch_ - x.demand_epoch <= frequency_interval_ / 4 ? 2 : 1;
    uint64_t h = decayed(x, x.heat, 512);
    uint64_t fh = decayed(x, x.fast_heat, 24);
    if (ghost) {
      h += demand_weight;
      fh += demand_weight;
    }
    x.heat = uint32_t(std::min<uint64_t>(UINT32_MAX - demand_weight, h + weight));
    x.fast_heat = uint32_t(std::min<uint64_t>(UINT32_MAX - demand_weight, fh + weight));
    x.score_epoch = epoch_;
    x.demand_epoch = epoch_;
  }

  bool dirty_table = false;
  if (!spec_coming_.empty()) {
    for (uint32_t k : spec_coming_) {
      Entry& x = e_[k];
      if (x.home != Home::Coming) continue;
      if (seen[k]) {
        x.home = Home::Device;
        finish_source(x, free_blocks_);
        candidates_[k] = 0;
        ++admit_.committed;
        ++admit_.reused;
      } else {
        free_slots_.push_back(x.slot);
        to_lower(k);
        set_entry(k, -1);
        unlink(k);
        --on_device_;
        dirty_table = true;
      }
    }
    spec_coming_.clear();
  }
  // Upload cleared rejected-draft entries before any place_units call that can throw.
  if (dirty_table) {
    upload();
    dirty_table = false;
  }
  // Landing-prefetch fallback: if an accepted unit was served from a prefetched
  // landing block (bypassed to bank during the token), promote it from cached_lands_.
  if (!cached_lands_.empty()) {
    std::vector<uint32_t> admit_now;
    for (uint32_t k : accepted) {
      if (e_[k].home == Home::Device || !candidates_[k]) continue;
      bool in_land = false;
      for (uint32_t ck : cached_lands_) if (ck == k) { in_land = true; break; }
      if (in_land) admit_now.push_back(k);
    }
    if (!admit_now.empty()) {
      place_units(kNone, admit_now, kept);
    }
  }

  // Asynchronous spare refill matching end_token() when accepted in-place units consumed spares.
  const size_t base = free_slots_.size() + pending_writebacks();
  if (base < c_.spare_target) {
    std::vector<uint8_t> keep_mask;
    if (!kept.empty()) {
      keep_mask.assign(keys_, 0);
      for (uint32_t k : kept)
        if (k < keys_) keep_mask[k] = 1;
    }
    auto is_kept = [&](uint32_t k) { return fixed(k) || (!keep_mask.empty() && keep_mask[k]); };
    auto eligible = [&](uint32_t k) {
      const Entry& x = e_[k];
      return x.home == Home::Device && !x.wb_pending && !is_kept(k);
    };
    victims_.clear();
    select_scored(c_.spare_target - base, eligible, true);
    for (const ScoreCand& cd : select_heap_) {
      const uint32_t k = cd.key;
      Entry& x = e_[k];
      const bool clean = !x.backed && clean_victim(k);
      if (x.backed || clean || (free_blocks_.empty() && !drop_host_coldest() && c_.disk_tier)) {
        if (x.backed) ++st_.inclusive_drops;
        else ++st_.disk_discards;
        if (clean) {
          count_clean();
          x.dropped_epoch = epoch_;
        }
        unlink(k);
        --on_device_;
        free_slots_.push_back(x.slot);
        to_lower(k);
        set_entry(k, -1);
        ++st_.evicted;
        ++lc_[gated_of(k)].evicted;
        ++st_.scored_victims;
        dirty_table = true;
        continue;
      }
      if (free_blocks_.empty()) {
        ++st_.evict_short;
        break;
      }
      const int32_t b = free_blocks_.back();
      free_blocks_.pop_back();
      unlink(k);
      --on_device_;
      x.home = Home::Evicting;
      x.block = b;
      x.wb_pending = true;
      set_entry(k, -1);
      victims_.push_back(k);
      ++st_.scored_victims;
      dirty_table = true;
    }
    if (dirty_table) {
      upload();
      dirty_table = false;
    }
    const size_t n_evict = victims_.size();
    const size_t n_old = deferred_.size(), carry = std::max(n_evict, prev_evict_);
    const size_t n_flush = n_old > carry ? n_old - carry : 0;
    prev_evict_ = n_evict;
    credit_ = 0;
    for (size_t i = 0; c_.wb_defer && i < n_evict; ++i) {
      const uint32_t k = victims_[i];
      Entry& x = e_[k];
      deferred_.push_back({k, x.slot, x.block, 0, 0});
      ++st_.wb_deferred;
      ++st_.evicted;
      ++lc_[gated_of(k)].evicted;
    }
    size_t n_issued = 0;
    const uint64_t issued0 = st_.wb_issued_bytes;
    for (; n_issued < n_flush; ++n_issued) finish_deferred_front();
    st_.wb_boundary_flushed += n_issued;
    st_.wb_boundary_flushed_bytes += st_.wb_issued_bytes - issued0;
    for (size_t i = 0; !c_.wb_defer && i < n_evict; ++i, ++n_issued) {
      const uint32_t k = victims_[i];
      Entry& x = e_[k];
      t_->d2h(x.slot, x.block);
      st_.expert_d2h_bytes += unit_bytes_;
      void* ev = event();
      t_->record(ev, DgTransport::kD2h);
      wbs_.push_back({k, x.slot, x.block, ev, false, unit_bytes_});
      outstanding_ += unit_bytes_;
      st_.wb_issued_bytes += unit_bytes_;
      ++st_.evicted;
      ++lc_[gated_of(k)].evicted;
    }
  } else if (dirty_table) {
    upload();
  }
  discard_candidates();
}

// ss_dg_make_resident (dg_core.hpp). Every refusal comes before any action; the rest is synchronous: every copy landed
// and the table is uploaded when it returns. A victim's slot is taken only after its write-back landed (kD2h synced), a
// copy's source block is freed only after kDem is synced, a staging buffer is reused only after its last copy's event.
DgCore::ResidentResult DgCore::make_resident(uint32_t g, const std::vector<uint32_t>& ids,
                                             const std::vector<uint32_t>& other_kept,
                                             const std::vector<uint32_t>* weights) {
  require(!reset_failed_, SS_E_BACKEND,
          "device-gated: the cache failed (a reset or a make_resident); close the poisoned context");
  require(g < gated(), SS_E_INVALID, "ss_dg_make_resident: gated layer out of range");
  no_ring("ss_dg_make_resident");
  require(!weights || weights->size() == ids.size(), SS_E_INVALID, "ss_dg_make_resident_weighted: weights size mismatch");
  if (spec_mode_) discard_candidates();
  ResidentResult r = place_units(g, ids, other_kept, weights);
  if (c_.landing_blocks && c_.landing_ttl > 1 && !ids.empty()) {
    if (last_res_g_ != kNone && g != last_res_g_) {
      poll_landings();
      const uint32_t cap = std::max<uint32_t>(c_.landing_ttl, 1) - 1;
      for (uint32_t k = oldest_; k != kNone; k = e_[k].newer) {
        if (e_[k].home != Home::Landed || e_[k].land_age >= cap) continue;
        const uint32_t lg = gated_of(k);
        const bool passed = g > last_res_g_ ? (lg >= last_res_g_ && lg < g) : (lg >= last_res_g_ || lg < g);
        if (passed) ++e_[k].land_age;
      }
    }
    last_res_g_ = g;
  }
  return r;
}

// kNone denotes a cross-layer admission batch of already validated global keys.
DgCore::ResidentResult DgCore::place_units(uint32_t g, const std::vector<uint32_t>& ids,
                                           const std::vector<uint32_t>& other_kept,
                                           const std::vector<uint32_t>* weights) {
  const bool spec = g == kNone;
  const bool ring = c_.prefill_ring && !spec;
  auto resolve = [&](uint32_t u) { return spec ? u : key(g, u); };
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<uint8_t> want(keys_, 0), other(keys_, 0);
  for (uint32_t u : ids) {
    require(spec || u < units(g), SS_E_INVALID, "ss_dg_make_resident: id out of range");
    require(!want[resolve(u)], SS_E_INVALID, "ss_dg_make_resident: duplicate id " + std::to_string(u));
    want[resolve(u)] = 1;
  }
  size_t n_other = 0;
  for (uint32_t k = 0; k < fixed_.size(); ++k)
    if (fixed_[k] && !want[k]) {
      other[k] = 1;
      ++n_other;
    }
  for (uint32_t k : other_kept)  // (g's own current keep included: protected until the call succeeded)
    if (k < keys_ && !other[k] && !want[k]) {
      other[k] = 1;
      ++n_other;
    }
  // Ring transfers borrow the boundary reserve and recycle only prompt slots.
  // Promotion selects separate clean victims after successful transfers.
  const uint32_t reserve = ring ? 0 : c_.spare_target;
  const uint64_t cap = bank_first_ - borrowed_ - std::min(reserve, bank_first_ - borrowed_);
  require(ids.size() + n_other <= cap, SS_E_CAPACITY,
          "ss_dg_make_resident: " + std::to_string(ids.size()) + " units of gated layer " + std::to_string(g) + " + " +
              std::to_string(n_other) + " other kept units + the spare target " + std::to_string(reserve) +
              " exceed the " + std::to_string(c_.persistent_slots) + " persistent slots");
  // the slots it can use: free ones, the ones write-backs in flight will free, eligible victims (prior prefetches still
  // coming and the other layers' kept units are not)
  size_t need = 0, eligible_n = 0, evicting = 0, discarded = 0;
  for (uint32_t k = 0; k < keys_; ++k) {
    const Entry& x = e_[k];
    require(x.home != Home::Bank, SS_E_BACKEND, "ss_dg_make_resident: a bank unit between tokens");
    if (x.home == Home::Evicting) ++evicting;
    if (want[k]) need += x.home != Home::Device && x.home != Home::Coming ? 1u : 0u;
    else if (x.home == Home::Device && !other[k] && (!ring || x.prefill)) ++eligible_n;
  }
  for (const Writeback& w : wbs_) discarded += w.discard ? 1u : 0u;
  const size_t free_after = free_slots_.size() + evicting;
  require(need <= free_after + eligible_n, SS_E_CAPACITY,
          "ss_dg_make_resident: " + std::to_string(need) + " units to copy in, " + std::to_string(free_after) +
              " free slots and " + std::to_string(eligible_n) +
              " evictable units (the rest hold other layers' kept units or prefetches in flight)");
  require(c_.disk_tier || need <= free_after || free_after + free_blocks_.size() + discarded > 0, SS_E_CAPACITY,
          "ss_dg_make_resident: no free slot and no free pinned block to start the write-backs");
  stamp_room("ss_dg_make_resident");
  if (!spec && hotpin() && !ids.empty() && prompt_pass_.empty()) {
    cold_.reserve(c_.home_blocks);
    last_pass_.reserve(keys_);
    prompt_heat_.reserve(keys_);
    prompt_pass_.reserve(gated());
  }

  // Settle device work, leaving unrelated landing reads on their workers. The isolated pool
  // promotes to the front, so promote in reverse order and join each source only at its copy.
  try {
    drain_pending();
    for (auto it = ids.rbegin(); it != ids.rend(); ++it) {
      const auto& x = e_[resolve(*it)];
      if (x.home == Home::Landing) t_->promote_read(landing_[x.landing_index].handle);
    }
    drain_copies();
    for (const Writeback& w : wbs_) t_->event_sync(w.done);
    collect();
    require(wbs_.empty(), SS_E_BACKEND, "ss_dg_make_resident: write-backs not collected");
  } catch (...) {
    reset_failed_ = true;
    throw;
  }
  ResidentResult r;
  res_victims_.clear();
  std::vector<uint32_t> in;  // the units to copy in, in the caller's order
  for (uint32_t u : ids) {
    const uint32_t k = resolve(u);
    Entry& x = e_[k];
    if (x.home == Home::Coming) {  // a prior prefetch (its copy landed: kPf synced): admitted now, never reverted
      st_.useful_pred_bytes += x.prediction_bytes;
      x.prediction_bytes = 0;
      x.home = Home::Device;
      x.via_prefetch = false;
      x.pf_kind = 0;
      x.pf_late = false;
      if (x.pf_done) {
        event_pool_.push_back(x.pf_done);
        x.pf_done = nullptr;
      }
      finish_source(x, free_blocks_);
    } else if (x.home != Home::Device) {
      in.push_back(k);
    }
  }

  // Consume surviving sources before fallback file reads can overwrite staging.
  // For non-spec calls, submit File reads before Host/Landed H2Ds so disk latency overlaps H2D copies.
  std::unordered_map<uint32_t, int32_t> bank, host;
  std::vector<uint32_t> dispatch;
  if (spec) {
    for (size_t i = 0; i < cached_banks_.size(); ++i)
      if (cached_banks_[i] != kNone) bank[cached_banks_[i]] = int32_t(bank_first_ + i);
    for (size_t i = 0; i < cached_stages_.size(); ++i)
      if (cached_stages_[i] != kNone) host[cached_stages_[i]] = int32_t(c_.blocks + i);
    for (size_t i = 0; i < cached_lands_.size(); ++i)
      if (cached_lands_[i] != kNone) host[cached_lands_[i]] = land_block(int32_t(i));
    std::stable_partition(in.begin(), in.end(), [&](uint32_t k) { return bank.count(k) || host.count(k); });
  } else if (c_.disk_tier && in.size() > 1) {
    dispatch = in;
    std::stable_partition(dispatch.begin(), dispatch.end(), [&](uint32_t k) { return e_[k].home == Home::File; });
  }
  const std::vector<uint32_t>& work = dispatch.empty() ? in : dispatch;
  auto eligible = [&](uint32_t k) {
    const Entry& x = e_[k];
    return x.home == Home::Device && !x.wb_pending && !want[k] && !other[k] &&
           (!ring || x.prefill);
  };
  std::vector<uint32_t> victims;
  const size_t n_vict = in.size() > free_slots_.size() ? in.size() - free_slots_.size() : 0;
  if (n_vict && c_.scored) {
    select_scored(n_vict, eligible, false);
    for (const ScoreCand& cd : select_heap_) victims.push_back(cd.key);
  } else {
    for (uint32_t k = tail_; k != kNone && victims.size() < n_vict; k = e_[k].prev)
      if (eligible(k)) victims.push_back(k);
  }
  require(victims.size() == n_vict, SS_E_BACKEND, "ss_dg_make_resident: fewer victims than the capacity check counted");

  std::vector<uint8_t> hold = want;  // never dropped to a file here: the units to copy in, this call's write-backs
  // Transactions: a copy changes no home until the transport accepted it (the slot back to the free list and the
  // mirror entry back to -1 otherwise: the source keeps its home and its block); a source block is released, and a
  // written-back victim's slot reused, only after the stream that reads it was synced.
  std::vector<int32_t> released;  // source blocks of committed copies on kDem (free once kDem is synced)
  std::vector<int32_t> released_lands;  // the same of landed units' landing blocks
  // Overlap prompt H2D and file reads with the remaining demotions.
  // A direct file reader can write the slot, so join before handing it out.
  std::deque<std::pair<int32_t, void*>> pending_slots;
  auto release_slot = [&] {
    const auto [slot, done] = pending_slots.front();
    t_->event_sync(done);
    event_pool_.push_back(done);
    free_slots_.push_back(slot);
    pending_slots.pop_front();
  };
  std::vector<int32_t> wb;        // slots of committed write-backs on kD2h (free once kD2h is synced)
  struct Read {
    uint32_t key;
    int32_t slot, stage;
    void* handle;
  };
  std::deque<Read> reads;  // file reads in flight, oldest first, each in its own staging buffer
  const size_t depth = c_.disk_tier ? std::max<size_t>(1, std::min<size_t>(std::max<uint32_t>(c_.disk_queue, 1),
                                                                          c_.disk_staging))
                                    : 1;
  bool io_error = false;  // the failure was a file read's: the device is fine, the cache is re-established
  // Recency: the committed units become the most recent in the order of `in` on every exit, whatever order their
  // reads ended in (the placement after the call does not depend on read timing).
  struct Recent {
    DgCore* core;
    const std::vector<uint32_t>& order;
    std::vector<uint8_t> done;
    ~Recent() {
      for (size_t i = 0; i < order.size(); ++i)
        if (done[i]) core->push_front(order[i]);
    }
  } recent{this, in, std::vector<uint8_t>(in.size(), 0)};
  std::unordered_map<uint32_t, size_t> in_pos;
  for (size_t i = 0; i < in.size(); ++i) in_pos.emplace(in[i], i);
  auto commit = [&](uint32_t k, int32_t slot) {
    Entry& x = e_[k];
    x.home = Home::Device;
    x.slot = slot;
    x.block = -1;
    x.prefill = ring;
    recent.done[in_pos.at(k)] = 1;  // the most recent, at the call's exit
    ++on_device_;
    if (spec) {
      if (c_.scored && !hotpin() && x.demand_epoch != epoch_) {
        x.hits = uint16_t(std::min(65535u, frequency(k) + 1));
        x.dropped_epoch = 0;
      }
      x.demand_epoch = c_.scored ? epoch_ : st_.tokens;
      candidates_[k] = 0;
      ++admit_.committed;
    }
    ++r.copied;
  };
  bool dem_unflushed = false;
  auto transfer = [&](uint32_t k, int32_t slot, int32_t src) {  // the copy and the entry, or nothing owned changes
    try {
      copy_in(DgTransport::kDem, k, slot, src);
      dem_unflushed = true;
    } catch (...) {
      set_entry(k, -1);
      free_slots_.push_back(slot);
      throw;
    }
  };
  auto flush_dem = [&] {
    dem_unflushed = false;
    t_->sync(DgTransport::kDem);
    free_blocks_.insert(free_blocks_.end(), released.begin(), released.end());
    released.clear();
    free_lands_.insert(free_lands_.end(), released_lands.begin(), released_lands.end());
    released_lands.clear();
  };
  auto flush_d2h = [&] {
    while (!pending_slots.empty()) release_slot();
    if (wb.empty()) return;
    t_->sync(DgTransport::kD2h);
    free_slots_.insert(free_slots_.end(), wb.begin(), wb.end());
    wb.clear();
  };
  uint64_t n_read = 0, n_wb = 0, read_ns = 0;  // (the mkres_* stats, also after a failure)
  auto timed = [&](const std::chrono::steady_clock::time_point& a) {
    read_ns += uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - a).count());
  };
  // Ends reads[i] (each read is independent: its own key, slot and staging buffer) and enqueues its copy and entry.
  auto end_read = [&](size_t i) {
    const Read rd = reads[i];
    reads.erase(reads.begin() + std::ptrdiff_t(i));
    if (dem_unflushed && !t_->read_unit_done(rd.handle)) {
      t_->flush(DgTransport::kDem);
      dem_unflushed = false;
    }
    const auto ta = std::chrono::steady_clock::now();
    try {
      t_->read_unit_end(rd.handle);
      st_.demand_bytes += unit_bytes_;
    } catch (...) {
      timed(ta);
      io_error = true;
      free_slots_.push_back(rd.slot);
      throw;
    }
    timed(ta);
    transfer(rd.key, rd.slot, rd.stage);
    --on_file_;
    commit(rd.key, rd.slot);
    ++n_read;  // committed reads only
    void*& ev = stage_ev_[uint32_t(rd.stage) - c_.blocks];  // the staging buffer is reusable once this copy landed
    if (!ev) ev = event();
    t_->record(ev, DgTransport::kDem);
  };
  // Complete whichever in-flight read finishes first to avoid head-of-line blocking behind the slowest NVMe read.
  auto end_next_ready = [&] {
    for (size_t j = 0; j < reads.size(); ++j) {
      if (t_->read_unit_done(reads[j].handle)) {
        end_read(j);
        return;
      }
    }
    if (dem_unflushed) {
      t_->flush(DgTransport::kDem);
      dem_unflushed = false;
    }
    while (reads.size() > 1) {
      if (t_->wait_slice(reads[0].handle)) {
        end_read(0);
        return;
      }
      for (size_t j = 1; j < reads.size(); ++j) {
        if (t_->read_unit_done(reads[j].handle)) {
          end_read(j);
          return;
        }
      }
    }
    end_read(0);
  };
  auto account = [&] {
    st_.resident_units += r.copied;
    st_.resident_evicted += r.evicted;
    st_.resident_bytes += uint64_t(r.copied) * unit_bytes_;
    st_.mkres_file_reads += n_read;
    st_.mkres_file_bytes += n_read * unit_bytes_;
    st_.mkres_read_ns += read_ns;
    st_.mkres_h2d_bytes += uint64_t(r.copied) * unit_bytes_;
    st_.mkres_wb_bytes += n_wb * unit_bytes_;
    st_.resident_ns += uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
  };
  try {
    size_t next = 0, vi = 0;
    while (next < in.size()) {
      // no free slot: evict the next victims (as many as the remaining units need and the blocks allow)
      const bool evict = free_slots_.empty() && pending_slots.empty();
      const size_t evict_cap = (spec && hotpin() && free_blocks_.empty() && !c_.inclusive) ? 1u : (in.size() - next);
      while (evict && vi < victims.size() && free_slots_.size() + wb.size() + pending_slots.size() < evict_cap) {
        const uint32_t v = victims[vi];
        Entry& x = e_[v];
        if (!x.backed && free_blocks_.empty() && !released.empty()) {  // the blocks of the copies already enqueued
          flush_dem();
          continue;
        }
        if (!x.backed && free_blocks_.empty() && !c_.disk_tier) break;  // (two-tier: progress is guaranteed above)
        // a clean copy (its block is its home again) or, three-tier with no block to free (dg_clean_evict: none free),
        // its file: no copy
        const bool clean = !x.backed && (ring || clean_victim(v, &hold));
        const bool no_copy = x.backed || clean || (free_blocks_.empty() && !drop_host_coldest(&hold, false));
        if (clean) count_clean();
        int32_t b = -1;
        if (!no_copy) {
          b = free_blocks_.back();
          st_.expert_d2h_bytes += unit_bytes_;
          t_->d2h(x.slot, b);  // the dirty unit's only copy: written back before its slot is reused
          if (hotpin() && c_.wb_defer && !c_.inclusive) {
            void* done = event();
            t_->record(done, DgTransport::kD2h);
            pending_slots.emplace_back(x.slot, done);
          } else {
            wb.push_back(x.slot);
          }
          free_blocks_.pop_back();
          ++n_wb;
        }
        ++vi;
        res_victims_.push_back(v);
        ++r.evicted;
        unlink(v);
        --on_device_;
        set_entry(v, -1);
        if (no_copy) {
          free_slots_.push_back(x.slot);
          to_lower(v);
          continue;
        }
        x.home = Home::Host;
        x.slot = -1;
        x.block = b;
        hpush(v);
        hold[v] = 1;
      }
      if (!wb.empty()) flush_d2h();
      if (free_slots_.empty() && !pending_slots.empty()) release_slot();
      require(!free_slots_.empty(), SS_E_BACKEND, "ss_dg_make_resident: no slot for a unit");
      const uint32_t k = work[next];
      Entry& x = e_[k];
      if (x.home == Home::Landing) join_landing(x.landing_index);
      if (x.landing_error) {
        io_error = true;
        std::rethrow_exception(x.landing_error);
      }
      const int32_t slot = free_slots_.back();
      free_slots_.pop_back();
      if (x.home == Home::Host) {
        const int32_t b = x.block;
        transfer(k, slot, b);
        ++next;
        hunlink(k);
        commit(k, slot);
        x.block = b;
        finish_source(x, released);
        continue;
      }
      if (x.home == Home::Landed) {  // its landing block is the source, as a pinned block (drained: landed)
        const int32_t l = x.land;
        transfer(k, slot, land_block(l));
        ++next;
        st_.useful_pred_bytes += x.prediction_bytes;
        x.prediction_bytes = 0;
        ++st_.landing_promoted;
        unlink_landed(k);
        released_lands.push_back(l);
        land_owner_[size_t(l)] = kNone;
        x.land = -1;
        x.land_age = 0;
        --on_land_;
        commit(k, slot);
        continue;
      }
      if (spec && (bank.count(k) || host.count(k))) {
        if (bank.count(k)) {
          try {
            t_->d2d(bank.at(k), slot);
            write_entry(DgTransport::kDem, k, slot);
            dem_unflushed = true;
          } catch (...) {
            free_slots_.push_back(slot);
            throw;
          }
        } else transfer(k, slot, host.at(k));
        --on_file_;
        commit(k, slot);
        ++admit_.reused;
        ++next;
        continue;
      }
      // its file, through the next staging buffer (its last copy landed first). The queue depth: the reads that
      // already finished end first (any position), then the oldest; a read still holding the next staging buffer ends
      // before the buffer is reused (only after out-of-order ends: in order, depth <= staging never meets one).
      try {
        if (reads.size() >= depth)
          for (size_t j = 0; j < reads.size();) {
            if (t_->read_unit_done(reads[j].handle)) end_read(j);
            else ++j;
          }
        if (reads.size() >= depth) end_next_ready();
        uint32_t i = stage_next_;
        if (c_.disk_staging > 1) {
          auto stage_busy = [&](int32_t st) {
            for (const Read& rd : reads)
              if (rd.stage == st) return true;
            return false;
          };
          uint32_t best_free = c_.disk_staging;
          uint32_t best_cached = c_.disk_staging;
          uint32_t best_ev_wait = c_.disk_staging;
          for (uint32_t off = 0; off < c_.disk_staging; ++off) {
            const uint32_t cand = (stage_next_ + off) % c_.disk_staging;
            if (stage_busy(int32_t(c_.blocks + cand))) continue;
            const bool cached = spec && cached_stages_[cand] != kNone;
            const bool ev_done = !stage_ev_[cand] || t_->done(stage_ev_[cand]);
            if (!cached && ev_done) {
              best_free = cand;
              break;
            }
            if (!cached && best_ev_wait == c_.disk_staging) best_ev_wait = cand;
            if (best_cached == c_.disk_staging) best_cached = cand;
          }
          if (best_free < c_.disk_staging) i = best_free;
          else if (best_ev_wait < c_.disk_staging) i = best_ev_wait;
          else if (best_cached < c_.disk_staging) i = best_cached;
        }
        stage_next_ = (i + 1) % c_.disk_staging;
        if (spec && cached_stages_[i] != kNone) {
          t_->sync(DgTransport::kDem);
          cached_stages_[i] = kNone;
        }
        const int32_t stage = int32_t(c_.blocks + i);
        for (size_t j = 0; j < reads.size(); ++j)
          if (reads[j].stage == stage) {
            end_read(j);
            break;
          }
        if (stage_ev_[i] && !t_->done(stage_ev_[i])) t_->event_sync(stage_ev_[i]);
        void* h = nullptr;
        const auto tb = std::chrono::steady_clock::now();
        try {
          h = t_->read_slot_begin(k, stage, slot);
        } catch (...) {
          timed(tb);
          io_error = true;
          throw;
        }
        timed(tb);
        reads.push_back({k, slot, stage, h});
        ++next;
      } catch (...) {
        free_slots_.push_back(slot);
        throw;
      }
    }
    while (!reads.empty()) end_next_ready();
    flush_d2h();
    flush_dem();
    if (ring && c_.prefill_promote_max)
      promote_prompt(g, ids, want, other, r);
    if (table_dirty_) {
      upload();  // (syncs kDem) every changed entry, the victims' -1 included
    } else {
      if (range_uploads_ && !uploaded_valid_) {
        uploaded_ = table_;
        uploaded_valid_ = true;
      }
      clear_marks();
    }
  } catch (...) {
    // reads not ended give their slots back (their keys never changed home); the units moved so far stay
    for (const Read& rd : reads) {
      try {
        t_->read_unit_end(rd.handle);
        st_.demand_bytes += unit_bytes_;
      } catch (...) {
      }
      free_slots_.push_back(rd.slot);
    }
    reads.clear();
    bool ok = false;
    if (io_error) {  // the device is fine: what was enqueued lands, the table goes up
      try {
        flush_d2h();
        flush_dem();
        if (table_dirty_) {
          upload();
        } else {
          if (range_uploads_ && !uploaded_valid_) {
            uploaded_ = table_;
            uploaded_valid_ = true;
          }
          clear_marks();
        }
        ok = true;
      } catch (...) {
      }
    }
    if (!ok) {
      // a device failure (or one while re-establishing): nothing more is enqueued. The host records stay one
      // consistent ownership (every slot, block and event held once), but what the device holds is unknown: the core
      // is poisoned, and so is its context.
      reset_failed_ = true;
      for (const auto& pending : pending_slots) free_slots_.push_back(pending.first);
      free_slots_.insert(free_slots_.end(), wb.begin(), wb.end());
      wb.clear();
      free_blocks_.insert(free_blocks_.end(), released.begin(), released.end());
      released.clear();
      free_lands_.insert(free_lands_.end(), released_lands.begin(), released_lands.end());
      released_lands.clear();
    }
    account();
    throw;
  }
  account();
  // make_resident has no token offsets. Use successive batches of the same
  // layer as the prompt clock so different layers receive equal weight.
  if (!spec && hotpin() && !ids.empty()) {
    if (prompt_pass_.empty()) {
      last_pass_.assign(keys_, 0);
      prompt_heat_.assign(keys_, 0);
      prompt_pass_.assign(gated(), 0);
    }
    const uint32_t pass = prompt_last_g_ != g ? ++prompt_pass_[g] : prompt_pass_[g];
    prompt_last_g_ = g;
    for (size_t i = 0; i < ids.size(); ++i) {
      const auto k = key(g, ids[i]);
      const uint32_t prev = last_pass_[k] == pass ? prompt_heat_[k]
                          : (prompt_heat_[k] >> std::min(31u, pass - last_pass_[k]));
      const uint32_t w = weights ? std::min((*weights)[i], kMaxPromptWeight) : 1u;
      prompt_heat_[k] = uint32_t(std::min<uint64_t>(UINT32_MAX, uint64_t(prev) + uint64_t(w) * demand_weight));
      last_pass_[k] = pass;
    }
  }
  return r;
}

void DgCore::seed_prompt() {
  for (auto k : cold_) e_[k].cold_index = kNone;
  cold_.clear();
  for (uint32_t g = 0; g < gated(); ++g) {
    for (uint32_t k = base_[g]; k < base_[g + 1]; ++k) {
      const auto age = prompt_pass_[g] - last_pass_[k];
      // A batch two passes back has one quarter the weight of the tail.
      auto& x = e_[k];
      const auto hint = prompt_heat_[k] >> std::min(31u, age);
      if (!hint) continue;
      x.heat = std::max(decayed(x, x.heat, 512), hint);
      x.fast_heat = std::max(decayed(x, x.fast_heat, 24), hint);
      x.score_epoch = epoch_;
    }
  }
  for (auto k = hhead_; k != kNone; k = e_[k].hnext) {
    if (frequency(k)) continue;
    e_[k].cold_index = uint32_t(cold_.size());
    cold_.push_back(k);
  }
  prompt_pass_.clear();
  last_pass_.clear();
  prompt_heat_.clear();
  prompt_last_g_ = kNone;
}

// ss_dg_round (dg_core.hpp, docs/design.md §3.10). Every move is synchronous: its copy and its stream synced before the
// home changes, so a cancellation, a read failure or a device failure finds every unit in exactly one home.
DgRoundOut DgCore::round(const DgRoundIn& in, const std::vector<uint32_t>& kept_keys) {
  if (spec_mode_) discard_candidates();
  const auto t0 = std::chrono::steady_clock::now();
  // in progress from here: a cancellation from now on stops this round (none is lost before the drain below); idle
  // again on every exit, so a later cancellation between rounds has no effect
  round_state_.store(kRoundRunning, std::memory_order_release);
  struct Idle {
    std::atomic<int>& state;
    ~Idle() { state.store(kRoundIdle, std::memory_order_release); }
  } idle{round_state_};
  last_round_ = DgRoundOut{};
  require(!reset_failed_, SS_E_BACKEND,
          "device-gated: the cache failed (a reset or a make_resident); close the poisoned context");
  require(std::isfinite(in.decay) && in.decay >= 0 && in.decay <= 1, SS_E_INVALID, "ss_dg_round: decay must be 0..1");
  require(std::isfinite(in.hysteresis) && in.hysteresis >= 1 && in.hysteresis <= 1e6, SS_E_INVALID,
          "ss_dg_round: hysteresis must be 1..1e6");
  require(in.flags == 0, SS_E_INVALID, "ss_dg_round: unknown flags");
  std::vector<uint8_t> kept(keys_, 0);
  size_t n_kept = 0;
  for (uint32_t k = 0; k < fixed_.size(); ++k)
    if (fixed_[k]) {
      kept[k] = 1;
      ++n_kept;
    }
  for (uint32_t k : kept_keys)
    if (k < keys_ && !kept[k]) {
      kept[k] = 1;
      ++n_kept;
    }
  for (uint32_t k = 0; k < keys_; ++k)
    require(e_[k].home != Home::Bank, SS_E_BACKEND, "ss_dg_round: a bank unit between tokens");
  stamp_room("ss_dg_round");
  // drain point: everything settled (reads, copies, deferred and recorded write-backs collected); a device failure
  // here poisons the core (nothing of this call changed yet)
  try {
    drain();
    for (const Writeback& w : wbs_) t_->event_sync(w.done);
    collect();
    require(wbs_.empty(), SS_E_BACKEND, "ss_dg_round: write-backs not collected");
  } catch (...) {
    reset_failed_ = true;
    throw;
  }
  for (uint32_t k = 0; k < keys_; ++k) {  // the decayed counts
    rs_[k] = in.decay * rs_[k] + double(rhits_[k]);
    rhits_[k] = 0;
  }

  DgRoundOut r;
  const uint64_t ub = unit_bytes_;
  uint64_t spent = 0;
  uint32_t moved = 0;
  auto fits = [&](uint64_t b) { return !in.budget_bytes || (spent <= in.budget_bytes && b <= in.budget_bytes - spent); };
  auto cancelled = [&] {
    if (round_state_.load(std::memory_order_acquire) == kRoundCancel) r.cancelled = 1;
    return r.cancelled != 0;
  };
  auto boundary = [&] {  // a unit boundary: the cancellation check (the test probe runs first)
    if (round_probe_) round_probe_(moved);
    return cancelled();
  };
  // tie-breaks: the recency positions (least recent first) of the device units and of the pinned homes
  std::vector<uint32_t> rank(keys_, 0), hrank(keys_, 0);
  {
    uint32_t i = 0;
    for (uint32_t k = tail_; k != kNone; k = e_[k].prev) rank[k] = i++;
  }
  auto hotter = [&](uint32_t a, uint32_t b) { return rs_[a] != rs_[b] ? rs_[a] > rs_[b] : a < b; };
  auto colder_dev = [&](uint32_t a, uint32_t b) {
    if (rs_[a] != rs_[b]) return rs_[a] < rs_[b];
    return rank[a] != rank[b] ? rank[a] < rank[b] : a < b;
  };
  auto colder_host = [&](uint32_t a, uint32_t b) {
    if (rs_[a] != rs_[b]) return rs_[a] < rs_[b];
    return hrank[a] != hrank[b] ? hrank[a] < hrank[b] : a < b;
  };
  std::vector<uint32_t> dev, host, file;
  size_t n_coming = 0;
  for (uint32_t k = 0; k < keys_; ++k) {
    const Entry& x = e_[k];
    if (x.home == Home::Coming) ++n_coming;
    if (kept[k] || x.wb_pending) continue;  // never moved
    if (x.home == Home::Device) dev.push_back(k);
    else if (x.home == Home::Host) host.push_back(k);
    else if (x.home == Home::File) file.push_back(k);
  }
  std::sort(dev.begin(), dev.end(), colder_dev);
  std::sort(host.begin(), host.end(), hotter);
  std::sort(file.begin(), file.end(), hotter);
  // the device's share of the rank: persistent slots - spares - kept units (- units coming from a prior prefetch)
  int64_t room = int64_t(c_.persistent_slots) - int64_t(c_.spare_target) - int64_t(n_kept) - int64_t(n_coming) -
                 int64_t(dev.size());
  const DgTransport::Stream ws = c_.wb_on_d2h ? DgTransport::kD2h : DgTransport::kDem;

  struct Rd {
    uint32_t key;
    int32_t block;
    void* handle;
  };
  std::deque<Rd> reads;  // (b) file reads in flight, oldest first, each into its own block
  bool io_error = false;
  auto account = [&] {
    r.ns = uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    ++st_.round_count;
    st_.round_units += uint64_t(r.promoted_to_device) + r.promoted_to_pinned + r.demoted_from_device + r.dropped_to_file;
    st_.round_bytes += r.bytes_read + r.bytes_h2d + r.bytes_written_back;
    st_.round_ns += r.ns;
    st_.round_cancelled += r.cancelled;
    last_round_ = r;
  };
  // A pinned unit's copy into `slot` (owned by the caller): committed once the copy and its entry were accepted and
  // kDem synced; a cancellation seen then drops it (the slot freed, the entry back to -1, the unit keeps its block).
  auto promote = [&](uint32_t k, int32_t slot) {
    Entry& x = e_[k];
    const int32_t b = x.block;
    try {
      copy_in(DgTransport::kDem, k, slot, b);
      t_->sync(DgTransport::kDem);
    } catch (...) {
      set_entry(k, -1);
      free_slots_.push_back(slot);
      throw;
    }
    spent += ub;
    r.bytes_h2d += ub;
    if (cancelled()) {
      set_entry(k, -1);
      free_slots_.push_back(slot);
      return false;
    }
    hunlink(k);
    finish_source(x, free_blocks_);
    x.slot = slot;
    x.home = Home::Device;
    push_front(k);  // the most recent
    ++on_device_;
    ++r.promoted_to_device;
    return true;
  };
  // A block for a dirty device unit's write-back: a free one, else (three-tier) the coldest pinned unit's, dropped to
  // its file (never `except`, the unit being promoted). -1: none.
  size_t hback = host.size();
  auto wb_block = [&](uint32_t except) -> int32_t {
    if (!free_blocks_.empty()) {
      const int32_t b = free_blocks_.back();
      free_blocks_.pop_back();
      return b;
    }
    if (!c_.disk_tier) return -1;
    while (hback > 0) {
      const uint32_t p = host[--hback];
      Entry& y = e_[p];
      if (p == except || y.home != Home::Host) continue;
      hunlink(p);
      const int32_t b = y.block;
      y.block = -1;
      y.home = Home::File;
      publish_tier(p);
      ++on_file_;
      ++r.dropped_to_file;
      return b;
    }
    return -1;
  };
  auto end_read = [&] {
    const Rd rd = reads.front();
    reads.pop_front();
    try {
      t_->read_unit_end(rd.handle);
    } catch (...) {
      io_error = true;
      free_blocks_.push_back(rd.block);
      throw;
    }
    r.bytes_read += ub;
    if (cancelled()) {  // dropped: the block is free again, the unit stays in its file
      free_blocks_.push_back(rd.block);
      return;
    }
    Entry& x = e_[rd.key];
    --on_file_;
    x.home = Home::Host;
    publish_tier(rd.key);
    x.block = rd.block;
    hpush(rd.key);  // the most recently homed
    ++r.promoted_to_pinned;
  };
  try {
    // (a) pinned -> device
    size_t j = 0;
    for (size_t i = 0; i < host.size() && moved < in.max_units; ++i) {
      const uint32_t c = host[i];
      if (!(rs_[c] > 0)) break;
      if (e_[c].home != Home::Host) continue;  // (dropped to its file for a write-back block)
      if (boundary()) break;
      if (room > 0 && free_slots_.size() > c_.spare_target) {  // the device holds less than its share
        if (!fits(ub)) break;
        const int32_t slot = free_slots_.back();
        free_slots_.pop_back();
        if (!promote(c, slot)) break;
        --room;
        ++moved;
        continue;
      }
      if (j >= dev.size()) break;
      const uint32_t v = dev[j];
      if (!(rs_[c] > in.hysteresis * rs_[v])) break;
      Entry& y = e_[v];
      const bool clean = !y.backed && clean_now();  // dg_clean_evict: no free block, to its file (no write)
      if (!fits(ub + (y.backed || clean ? 0 : ub))) break;
      const int32_t slot = y.slot;
      if (y.backed || clean) {  // a clean copy: its block is its home again, no write (dg_clean_evict: its file)
        unlink(v);
        --on_device_;
        set_entry(v, -1);
        to_lower(v);
        if (clean) count_clean();
      } else {
        const int32_t b = wb_block(c);
        if (b < 0) break;
        try {
          if (ws == DgTransport::kD2h) {
            t_->d2h(slot, b);
          } else {
            for (uint32_t p = 0; p < t_->parts(); ++p) t_->d2h_part(DgTransport::kDem, slot, b, p);
          }
          st_.expert_d2h_bytes += ub;
          t_->sync(ws);
        } catch (...) {
          free_blocks_.push_back(b);  // the unit keeps its slot (its only copy)
          throw;
        }
        unlink(v);
        --on_device_;
        set_entry(v, -1);
        y.home = Home::Host;
        y.slot = -1;
        y.block = b;
        hpush(v);
        spent += ub;
        r.bytes_written_back += ub;
      }
      ++j;
      ++r.demoted_from_device;
      if (!promote(c, slot)) break;  // (cancelled: the demoted unit's slot is free)
      ++moved;
    }
    // (b) three-tier: file -> pinned, in place of the coldest pinned units
    if (c_.disk_tier && !r.cancelled) {
      std::vector<uint32_t> pinned;
      for (uint32_t k = 0; k < keys_; ++k)
        if (e_[k].home == Home::Host && !kept[k] && !e_[k].wb_pending) pinned.push_back(k);
      uint32_t hi = 0;
      for (uint32_t k = htail_; k != kNone; k = e_[k].hprev) hrank[k] = hi++;  // after (a)'s pushes
      std::sort(pinned.begin(), pinned.end(), colder_host);
      const size_t depth = std::max<uint32_t>(c_.disk_queue, 1);
      size_t pv = 0;
      for (size_t i = 0; i < file.size() && moved < in.max_units && pv < pinned.size(); ++i) {
        const uint32_t c = file[i];
        if (!(rs_[c] > 0)) break;
        if (e_[c].home != Home::File) continue;
        if (boundary()) break;
        const uint32_t p = pinned[pv];
        if (!(rs_[c] > in.hysteresis * rs_[p])) break;
        if (!fits(ub)) break;
        if (reads.size() >= depth) end_read();
        if (r.cancelled) break;
        ++pv;
        Entry& y = e_[p];  // dropped to its file (no copy): its block is quiescent
        hunlink(p);
        const int32_t b = y.block;
        y.block = -1;
        y.home = Home::File;
        publish_tier(p);
        ++on_file_;
        ++r.dropped_to_file;
        void* h = nullptr;
        try {
          h = t_->read_unit_begin(c, b);
        } catch (...) {
          io_error = true;
          free_blocks_.push_back(b);
          throw;
        }
        reads.push_back({c, b, h});
        spent += ub;
        ++moved;
      }
      while (!reads.empty()) end_read();
    }
    upload();  // (syncs kDem) every changed entry, the demoted units' -1 included
  } catch (...) {
    for (const Rd& rd : reads) {  // reads not ended: their blocks free again, their units still in their files
      try {
        t_->read_unit_end(rd.handle);
      } catch (...) {
      }
      free_blocks_.push_back(rd.block);
    }
    reads.clear();
    bool ok = false;
    if (io_error) {  // the device is fine (every copy was synced): the table goes up
      try {
        upload();
        ok = true;
      } catch (...) {
      }
    }
    if (!ok) reset_failed_ = true;  // a device failure: the host records are one ownership, the device unknown
    account();
    throw;
  }
  account();
  return r;
}

void DgCore::seed_round_counts(const std::vector<uint32_t>& keys, const std::vector<float>& counts) {
  require(keys.size() == counts.size(), SS_E_INVALID, "ss_dg_round_seed_counts: keys and counts differ in length");
  for (size_t i = 0; i < keys.size(); ++i) {
    require(keys[i] < keys_, SS_E_INVALID, "ss_dg_round_seed_counts: unit out of range");
    require(std::isfinite(counts[i]) && counts[i] >= 0, SS_E_INVALID,
            "ss_dg_round_seed_counts: counts must be finite and >= 0");
  }
  for (size_t i = 0; i < keys.size(); ++i) rs_[keys[i]] = double(counts[i]);
}

// Only part zero is exposed. Reserve the same slot numbers across all parts.
uint32_t DgCore::borrow_arena_tail(uint64_t minimum) {
  require(!reset_failed_ && !leased() && minimum && !range_uploads_, SS_E_INVALID,
          "borrow: invalid request, held layers or outstanding lease");
  const auto stride = t_->part_bytes(0);
  require(stride != 0, SS_E_INVALID, "borrow: empty first part");
  const uint64_t count = 1 + (minimum - 1) / stride;
  require(count <= bank_first_, SS_E_CAPACITY, "borrow: exceeds persistent arena");
  const auto cut = bank_first_ - uint32_t(count);
  try {
    drain_pending();
    drain_copies();
    for (const auto& w : wbs_) t_->event_sync(w.done);
    collect();
  } catch (...) {
    reset_failed_ = true;
    throw;
  }
  std::vector<int32_t> low;
  for (auto s : free_slots_) if (uint32_t(s) < cut) low.push_back(s);
  std::vector<uint32_t> tail;
  for (uint32_t k = 0; k < keys_; ++k)
    if (e_[k].slot >= int32_t(cut)) tail.push_back(k);
  auto must_move = [&](uint32_t k) {
    return fixed(k) || e_[k].home != Home::Device || (!e_[k].backed && !c_.disk_tier);
  };
  std::stable_sort(tail.begin(), tail.end(), [&](uint32_t a, uint32_t b) {
    if (must_move(a) != must_move(b)) return must_move(a);
    return e_[a].hits > e_[b].hits;
  });
  require(tail.size() <= low.size() || !must_move(tail[low.size()]), SS_E_CAPACITY,
          "borrow: insufficient free slots to preserve exclusive residents");
  low.reserve(bank_first_);  // return never needs an allocation
  try {
    for (auto k : tail) {
      auto& x = e_[k];
      if (!low.empty()) {
        t_->d2d(x.slot, low.back());
        x.slot = low.back();
        low.pop_back();
      } else {
        unlink(k);
        --on_device_;
        if (!x.backed) count_clean();
        to_lower(k);
      }
      set_entry(k, x.slot);
    }
    upload();
    free_slots_.swap(low);
    borrowed_ = uint32_t(count);
    return cut;
  } catch (...) {
    reset_failed_ = true;
    throw;
  }
}

void DgCore::return_arena_tail() {
  require(leased(), SS_E_INVALID, "return: no active lease");
  for (uint32_t s = bank_first_; s > bank_first_ - borrowed_; --s)
    free_slots_.push_back(int32_t(s - 1));
  borrowed_ = 0;
}

void DgCore::drain() {
  drain_pending();  // drain point: a public entry point (between tokens)
  cancel_landings();  // (the ones never started: back to their file; the others landed, or back to it on a failure)
  end_landings([](uint32_t) { return true; });
  drain_copies();
}

void DgCore::drain_copies() {
  while (!deferred_.empty()) finish_deferred_front();
  t_->sync(DgTransport::kDem);
  t_->sync(DgTransport::kPf);
  t_->sync(DgTransport::kD2h);
  reclaim_lands(true);
}

bool DgCore::same_open_state(const DgCore& b) const {
  auto cfg = [](const DgConfig& c) {
    return std::tie(c.n_units, c.persistent_slots, c.bank_slots, c.blocks, c.spare_target, c.prefetch_reserve,
                    c.prefetch_reserve_auto, c.prefetch_per_layer, c.prefetch_per_token, c.wb_defer, c.wb_on_d2h,
                    c.wb_layer_bytes, c.wb_max_outstanding, c.disk_tier, c.disk_prefetch, c.home_blocks,
                    c.disk_staging, c.inclusive, c.disk_queue, c.clean_evict, c.file_backed, c.pf_revert, c.pf_strict,
                    c.prefill_ring, c.hotpin, c.pf_legacy, c.landing_blocks, c.landing_ttl, c.bank_keep);
  };
  auto wp = [](const DgWinpf& w) {
    return std::tie(w.enable, w.prior_layers, w.prior_cap, w.prior_pmin, w.l1_cap, w.l1_min_votes, w.l1_pmin,
                    w.revert_unused, w.top_k, w.prior_window_us, w.copy_gbps);
  };
  auto entry = [](const Entry& x) {
    return std::tie(x.home, x.slot, x.block, x.prev, x.next, x.in_list, x.wb_pending, x.via_prefetch, x.used,
                    x.pf_kind, x.pf_late, x.pf_bucket, x.demand_epoch, x.lru_stamp, x.backed, x.in_hlist, x.hprev,
                    x.hits, x.heat, x.fast_heat, x.dropped_epoch, x.score_epoch, x.touch_epoch, x.prefill, x.transient, x.rolling, x.hnext, x.land, x.land_age, x.hfront, x.keep_mid,
                    x.older, x.newer, x.cold_index);
  };
  if (cfg(c_) != cfg(b.c_) || wp(wp_) != wp(b.wp_) || e_.size() != b.e_.size()) return false;
  if (std::tie(hhead_, htail_, hmid_, hfront_n_, on_host_, on_file_, backed_) !=
      std::tie(b.hhead_, b.htail_, b.hmid_, b.hfront_n_, b.on_host_, b.on_file_, b.backed_))
    return false;
  for (size_t k = 0; k < e_.size(); ++k)
    if (entry(e_[k]) != entry(b.e_[k])) return false;
  if (std::tie(table_, free_slots_, free_blocks_, head_, tail_, on_device_, bank_key_, pf_layer_, pf_token_,
               coming_, banked_, pred_, pred_layer_, layer_missed_, pressure_, pressure_free_, pressure_recent_,
               demand_free_used_, credit_, outstanding_, prev_evict_, rate_gbps_, rate_set_, explore_,
               win_sym_, win_w_, prior_bytes_, layer_bytes_, max_outstanding_, wb_stream_) !=
      std::tie(b.table_, b.free_slots_, b.free_blocks_, b.head_, b.tail_, b.on_device_, b.bank_key_, b.pf_layer_, b.pf_token_,
               b.coming_, b.banked_, b.pred_, b.pred_layer_, b.layer_missed_, b.pressure_, b.pressure_free_, b.pressure_recent_,
               b.demand_free_used_, b.credit_, b.outstanding_, b.prev_evict_, b.rate_gbps_, b.rate_set_, b.explore_,
               b.win_sym_, b.win_w_, b.prior_bytes_, b.layer_bytes_, b.max_outstanding_, b.wb_stream_)) return false;
  for (unsigned i = 0; i < 2; ++i)
    if (bank_layer_[i] != b.bank_layer_[i] || bank_next_[i] != b.bank_next_[i]) return false;
  for (unsigned i = 0; i < 15; ++i)
    if (bkt_n_[i] != b.bkt_n_[i] || bkt_hit_[i] != b.bkt_hit_[i]) return false;
  if (std::tie(c_.scored, c_.scored_auto, c_.boundary_score, c_.w_trans, c_.w_freq, c_.w_rec, epoch_, stamp_) !=
          std::tie(b.c_.scored, b.c_.scored_auto, b.c_.boundary_score, b.c_.w_trans, b.c_.w_freq, b.c_.w_rec,
                   b.epoch_, b.stamp_) ||
      sc_.size() != b.sc_.size())
    return false;
  for (size_t g = 0; g < sc_.size(); ++g)
    if (score_window(uint32_t(g)) != b.score_window(uint32_t(g)) ||
        std::tie(sc_[g].T, sc_[g].rowsum, sc_[g].cnt, sc_[g].prev, sc_[g].served, sc_[g].list_epoch) !=
            std::tie(b.sc_[g].T, b.sc_[g].rowsum, b.sc_[g].cnt, b.sc_[g].prev, b.sc_[g].served, b.sc_[g].list_epoch))
      return false;
  if (rs_ != b.rs_ || rhits_ != b.rhits_ || c_.no_admit != b.c_.no_admit) return false;
  if (std::tie(oldest_, newest_, prompt_pass_, last_pass_, prompt_heat_, cold_) !=
      std::tie(b.oldest_, b.newest_, b.prompt_pass_, b.last_pass_, b.prompt_heat_, b.cold_)) return false;
  if (std::tie(free_lands_, land_owner_, on_land_) != std::tie(b.free_lands_, b.land_owner_, b.on_land_) ||
      !landing_.empty() || !b.landing_.empty() || !land_busy_.empty() || !b.land_busy_.empty())
    return false;
  return wbs_.empty() && b.wbs_.empty() && deferred_.empty() && b.deferred_.empty() && pending_.empty() &&
         b.pending_.empty() &&
         prior_.layers == b.prior_.layers && prior_.k == b.prior_.k && prior_.row == b.prior_.row &&
         prior_.unit == b.prior_.unit && prior_.p == b.prior_.p;
}

void DgCore::reset_open() {
  if (spec_mode_) discard_candidates();
  require(!leased(), SS_E_INVALID, "reset: active arena lease");
  require(!reset_failed_, SS_E_BACKEND,
          "device-gated: the cache failed (a reset or a make_resident); close the poisoned context");
  require(open_e_.size() == keys_, SS_E_INVALID, "device-gated: reset before place");
  no_ring("ss_dg_reset_open");
  try {
    drain();
    // drain submits deferred parts but deliberately does not collect. Wait for every record, including discards.
    for (const Writeback& w : wbs_) t_->event_sync(w.done);
    collect();
    require(wbs_.empty(), SS_E_BACKEND, "device-gated: reset could not collect write-backs");
    check();

    // Coming and bank copies retain an authoritative, immutable source block. After drain we can revert them
    // without a synthetic boundary (which would select fresh victims). Recycle their completed events exactly once.
    for (Entry& x : e_) {
      if (x.pf_done) {
        t_->event_sync(x.pf_done);
        event_pool_.push_back(x.pf_done);
        x.pf_done = nullptr;
      }
    }
    for (void* ev : stage_ev_)  // three-tier: every staging copy landed (Coming keys from files have no block)
      if (ev) t_->event_sync(ev);
    // landings (drained: landed or in their file, no copy reads a landing block): back to their files, no copy
    for (uint32_t l = 0; l < c_.landing_blocks; ++l)
      if (land_owner_[l] != kNone) unland(land_owner_[l]);
    last_res_g_ = kNone;
    // Coming keys fetched from their file have no source block: their persistent slot is their only copy now (they
    // were drained), so they take part as device keys; clean copies are dropped (the open holds none).
    const size_t P = c_.persistent_slots, N = P + c_.blocks, stage = N, file = N + 1;
    std::vector<size_t> current(keys_), target(keys_);
    std::vector<uint32_t> occupant(N + 2, kNone), wanted(N + 2, kNone);
    for (uint32_t k = 0; k < keys_; ++k) {
      const Entry& x = e_[k];
      require(x.home != Home::Evicting, SS_E_BACKEND, "device-gated: reset left an evicting key");
      // (a bank slot is not a persistent location: a bank key read from its file goes back to its file)
      const bool on_slot = x.home == Home::Device || (x.block < 0 && x.home == Home::Coming);
      const bool from_file = x.home == Home::File || (x.block < 0 && x.home == Home::Bank);
      current[k] = from_file ? file : on_slot ? size_t(x.slot) : P + size_t(x.block);
      const Entry& o = open_e_[k];
      target[k] = o.home == Home::File ? file : o.home == Home::Device ? size_t(o.slot) : P + size_t(o.block);
      if (current[k] != file) occupant[current[k]] = k;
      if (target[k] != file) wanted[target[k]] = k;
    }
    for (uint32_t k = 0; k < keys_; ++k)  // a key going back to its file vacates its location (no copy)
      if (target[k] == file && current[k] != file) {
        occupant[current[k]] = kNone;
        current[k] = file;
      }
    auto block = [&](size_t loc) { return loc == stage ? -1 : int32_t(loc - P); };
    auto move = [&](uint32_t k, size_t dst) {
      const size_t src = current[k];
      require(dst < file && occupant[dst] == kNone, SS_E_BACKEND, "device-gated: reset overwrote a live source");
      if (src == file && dst < P) {  // read into the reset staging buffer, then to the slot
        t_->read_unit(k, -1);
        t_->h2d(DgTransport::kDem, int32_t(dst), -1);
        t_->sync(DgTransport::kDem);
      } else if (src == file) t_->read_unit(k, block(dst));
      else if (src < P && dst < P) t_->d2d(int32_t(src), int32_t(dst));
      else if (src < P) {
        if (c_.hotpin && c_.disk_tier) t_->read_unit(k, block(dst));
        else {
          t_->d2h(int32_t(src), block(dst));
          st_.expert_d2h_bytes += unit_bytes_;
          t_->sync(DgTransport::kD2h);
        }
      } else if (dst < P) {
        t_->h2d(DgTransport::kDem, int32_t(dst), block(src));
        t_->sync(DgTransport::kDem);
      } else t_->h2h(block(src), block(dst));
      if (src != file) occupant[src] = kNone;
      occupant[dst] = k;
      current[k] = dst;
    };
    // Paths first: fill each target hole from its current source, propagating the hole. Each move fixes one key.
    // (A key read from its file ends its path: nothing was vacated.)
    for (size_t loc = 0; loc < N; ++loc) {
      size_t hole = loc;
      while (hole < N && occupant[hole] == kNone && wanted[hole] != kNone) {
        const uint32_t k = wanted[hole];
        const size_t next = current[k];
        move(k, hole);
        hole = next;
      }
    }
    // What remains consists of disjoint cycles, even with zero free slots/blocks. Save one unit in the existing
    // dedicated host staging buffer, rotate into the hole, then close the cycle. Never overwrite an unread source.
    for (uint32_t k = 0; k < keys_; ++k) {
      if (current[k] == target[k]) continue;
      require(current[k] != file, SS_E_BACKEND, "device-gated: reset left a file read behind");
      size_t hole = current[k];
      move(k, stage);
      while (hole != target[k]) {
        const uint32_t next = wanted[hole];
        require(next != kNone, SS_E_BACKEND, "device-gated: reset cycle has no predecessor");
        const size_t src = current[next];
        move(next, hole);
        hole = src;
      }
      move(k, hole);
    }

    c_ = open_c_;
    apply_wb_defer();  // the open's scheduling mode (a runtime set_wb_defer may have changed it)
    std::copy(open_e_.begin(), open_e_.end(), e_.begin());
    reset_score();  // scored eviction's learning state, as winpf's: the open state (the profile's counts, if any)
    uploaded_valid_ = false;  // the open's table goes up whole below (also when that upload fails)
    std::copy(open_table_.begin(), open_table_.end(), table_.begin());
    bind_tiers(tiers_);
    free_slots_ = open_free_slots_;
    free_blocks_ = open_free_blocks_;
    head_ = open_head_;
    tail_ = open_tail_;
    prompt_ = {};
    on_device_ = open_on_device_;
    hhead_ = open_hhead_;
    htail_ = open_htail_;
    hmid_ = open_hmid_;
    hfront_n_ = open_hfront_n_;
    on_host_ = open_on_host_;
    on_file_ = open_on_file_;
    backed_ = 0;
    stage_next_ = 0;
    free_lands_ = open_free_lands_;  // (every landing block free: the open's order)
    oldest_ = newest_ = kNone;
    on_land_ = 0;
    std::fill(served_.begin(), served_.end(), uint8_t(0));
    coming_.clear();
    std::fill(shadow_has_.begin(), shadow_has_.end(), uint8_t(0));  // (the prediction shadow tally: none open)
    for (auto& f : shadow_file_) f.clear();
    banked_.clear();
    std::fill(bank_key_.begin(), bank_key_.end(), kNone);
    // Empty bank ownership is invalidated by layer, independently of the retained token sequence domain.
    bank_seq_[0] = bank_seq_[1] = 0;
    bank_layer_[0] = bank_layer_[1] = kNone;
    bank_next_[0] = bank_next_[1] = 0;
    std::fill(pf_layer_.begin(), pf_layer_.end(), 0);
    pf_token_ = 0;
    pred_.clear();
    pred_layer_ = kNone;
    std::fill(layer_missed_.begin(), layer_missed_.end(), uint8_t(0));
    std::fill(run_.begin(), run_.end(), uint8_t(1));
    pressure_ = false;
    pressure_free_ = pressure_recent_ = demand_free_used_ = 0;
    prev_evict_ = 0;
    credit_ = 0;
    outstanding_ = 0;
    wp_ = open_wp_;
    rate_gbps_ = open_rate_gbps_;
    rate_set_ = open_rate_set_;
    std::fill(std::begin(bkt_n_), std::end(bkt_n_), 0);
    std::fill(std::begin(bkt_hit_), std::end(bkt_hit_), 0);
    explore_ = 0;
    std::fill(rs_.begin(), rs_.end(), 0.0);  // placement rounds: the counts start over (seed them again)
    std::fill(rhits_.begin(), rhits_.end(), 0u);
    win_sym_.clear();
    win_w_.clear();
    prior_bytes_ = 0;
    bt_ = DgBoundaryTimes{};
    t_->diag_reset();
    t_->upload_table(table_.data(), keys_);  // the whole table (the open's), every mark cleared
    clear_marks();
    t_->sync(DgTransport::kDem);
    check();
  } catch (...) {
    reset_failed_ = true;
    throw;
  }
}

uint32_t DgCore::abandon_writebacks() noexcept {
  const uint32_t n = uint32_t(deferred_.size());
  deferred_.clear();
  return n;
}

void DgCore::set_pressure(uint32_t free_per_token, uint32_t evict_recent) {
  drain_pending();  // drain point: a setting (between tokens)
  pressure_ = free_per_token != 0 || evict_recent != 0;
  pressure_free_ = free_per_token;
  pressure_recent_ = evict_recent;
}

void DgCore::set_spare_target(uint32_t n) {
  drain_pending();  // drain point: a setting (between tokens)
  require(n <= c_.persistent_slots, SS_E_INVALID, "device-gated: spare target above the persistent slots");
  c_.spare_target = n;
  if (c_.prefetch_reserve_auto) c_.prefetch_reserve = std::min<uint32_t>(24, n / 4);  // cache.cpp:171
}

void DgCore::set_clean_evict(bool on) {
  drain_pending();  // drain point: a setting (between tokens)
  c_.clean_evict = on;
}

void DgCore::set_pf_revert(bool on) {
  drain_pending();  // drain point: a setting (between tokens)
  c_.pf_revert = on;
}

void DgCore::set_prefetch_budget(uint32_t per_layer, uint32_t per_token) {
  drain_pending();  // drain point: a setting (between tokens)
  c_.prefetch_per_layer = per_layer;
  c_.prefetch_per_token = per_token;
}

void DgCore::check() const {
  std::vector<uint8_t> slot_used(slots_, 0), block_used(c_.blocks, 0), ev_used(all_events_.size(), 0);
  auto take = [](std::vector<uint8_t>& v, int64_t i, const char* what) {
    if (i < 0 || size_t(i) >= v.size() || v[size_t(i)]) broken(what);
    v[size_t(i)] = 1;
  };
  auto ev_index = [&](void* ev) -> int64_t {
    for (size_t i = 0; i < all_events_.size(); ++i)
      if (all_events_[i] == ev) return int64_t(i);
    return -1;
  };
  if (uploaded_valid_)  // range uploads: every entry the device does not hold yet is marked for the next upload
    for (uint32_t k = 0; k < keys_; ++k)
      if (table_[k] != uploaded_[k]) {
        const uint32_t g = gated_of(k);
        if (k < mark_lo_[g] || k > mark_hi_[g]) broken("a table entry changed without its mark");
      }
  std::vector<uint8_t> land_used(c_.landing_blocks, 0);
  uint32_t listed = 0, dev = 0, hosts = 0, files = 0, backed = 0, hlisted = 0, lands = 0, landing_n = 0;
  for (uint32_t k = 0; k < keys_; ++k) {
    const Entry& x = e_[k];
    if (x.backed && x.home != Home::Device) broken("a clean copy of a key not on the device");
    if ((x.land >= 0) != (x.home == Home::Landing || x.home == Home::Landed)) broken("a landing block outside a landing");
    if (x.in_hlist != (c_.disk_tier && x.home == Home::Host)) broken("the pinned recency list != the pinned homes");
    hlisted += x.in_hlist ? 1u : 0u;
    if (x.hfront && !x.in_hlist) broken("a first-half mark outside the pinned recency list");
    switch (x.home) {
      case Home::Host:
        take(block_used, x.block, "host block");
        ++hosts;
        if (table_[k] != -1) broken("a host key is mapped");
        if (x.in_list) broken("a host key is in the recency list");
        break;
      case Home::File:
        ++files;
        if (!c_.disk_tier) broken("a file home without the disk tier");
        if (x.slot != -1 || x.block != -1 || table_[k] != -1 || x.in_list || x.wb_pending || x.pf_done)
          broken("a file home holds a slot, a block, an entry or a copy");
        break;
      case Home::Device:
        take(slot_used, x.slot, "device slot");
        ++dev;
        if (table_[k] != x.slot) broken("table != device slot");
        if (x.backed) {
          take(block_used, x.block, "clean copy block");
          ++backed;
        } else if (x.block != -1) {
          broken("a device key holds a block");
        }
        break;
      case Home::Coming:
        take(slot_used, x.slot, "coming slot");
        if (x.block >= 0 || !c_.disk_tier) take(block_used, x.block, "coming source block");
        ++dev;
        if (table_[k] != x.slot) broken("table != coming slot");
        break;
      case Home::Bank:
        take(slot_used, x.slot, "bank slot");
        if (x.block >= 0 || !c_.disk_tier) take(block_used, x.block, "bank home block");
        if (uint32_t(x.slot) < bank_first_) broken("a bank key outside the banks");
        if (table_[k] != x.slot) broken("table != bank slot");
        if (x.in_list) broken("a bank key is in the recency list");
        break;
      case Home::Evicting:
        take(slot_used, x.slot, "evicting slot");
        take(block_used, x.block, "write-back destination");
        if (table_[k] != -1) broken("an evicting key is mapped");
        if (!x.wb_pending) broken("an evicting key without a write-back");
        if (x.in_list) broken("an evicting key is in the recency list");
        break;
      case Home::Landing:
      case Home::Landed:
        ++lands;
        landing_n += x.home == Home::Landing ? 1u : 0u;
        if (!c_.disk_tier || !c_.landing_blocks) broken("a landing without landing blocks");
        if (x.slot != -1 || x.block != -1 || table_[k] != -1 || x.in_list || x.wb_pending || x.pf_done)
          broken("a landing holds a slot, a block, an entry or a copy");
        take(land_used, x.land, "landing block");
        if (land_owner_[size_t(x.land)] != k) broken("a landing block's owner is another key");
        if (x.home == Home::Landed && x.land_age >= std::max<uint32_t>(c_.landing_ttl, 1))
          broken("a landing past its TTL");
        break;
    }
    if (x.in_list) ++listed;
    if (x.pf_done) take(ev_used, ev_index(x.pf_done), "prefetch event");
  }
  for (const Writeback& w : wbs_) {
    const Entry& x = e_[w.key];
    if (!x.wb_pending) broken("a write-back of a key without wb_pending");
    if (w.discard) {
      if (x.home != Home::Device && x.home != Home::Coming) broken("a discarded write-back of a key not on the device");
      if (x.slot != w.slot) broken("a resurrected key left its slot");
      take(block_used, w.block, "discarded write-back block");
    } else if (x.home != Home::Evicting || x.slot != w.slot || x.block != w.block) {
      broken("a live write-back does not match its key");
    }
    take(ev_used, ev_index(w.done), "write-back event");
  }
  // write-back records <-> wb_pending keys, a bijection: each record (recorded in wbs_, or deferred) has its own key,
  // every key with wb_pending has one, and an evicting key's is live (not discarded). Deferred: parts submitted only
  // at the front (all of them only after a failed record), persistent slots only; the bytes add up.
  std::vector<uint8_t> rec_of(keys_, 0), live_of(keys_, 0);
  uint64_t out = 0;
  for (const Writeback& w : wbs_) {
    if (rec_of[w.key]++) broken("two write-back records of one key");
    live_of[w.key] = !w.discard;
    out += w.bytes;
  }
  if (!c_.wb_defer && !deferred_.empty()) broken("a deferred write-back without wb_defer");
  for (size_t i = 0; i < deferred_.size(); ++i) {
    const Deferred& d = deferred_[i];
    if (d.key >= keys_) broken("a deferred write-back of no key");
    const Entry& x = e_[d.key];
    if (x.home != Home::Evicting || x.slot != d.slot || x.block != d.block)
      broken("a deferred write-back does not match its evicting key");
    if (uint32_t(d.slot) >= bank_first_) broken("a deferred write-back of a bank slot");
    if (d.parts_done > t_->parts()) broken("a deferred write-back past its last part");
    if (i > 0 && d.parts_done != 0) broken("parts submitted behind the deferred front");
    uint64_t b = 0;
    for (uint32_t p = 0; p < d.parts_done; ++p) b += t_->part_bytes(p);
    if (b != d.bytes) broken("a deferred write-back's bytes != its submitted parts");
    if (rec_of[d.key]++) broken("a deferred key with another write-back record");
    live_of[d.key] = 1;
    out += d.bytes;
  }
  if (out != outstanding_) broken("outstanding write-back bytes != the records'");
  for (uint32_t k = 0; k < keys_; ++k) {
    if (e_[k].wb_pending != (rec_of[k] != 0)) broken("wb_pending without a write-back record, or a record without it");
    if (e_[k].home == Home::Evicting && !live_of[k]) broken("an evicting key without a live write-back");
  }
  if (post_ready_ev_) take(ev_used, ev_index(post_ready_ev_), "post-ready event");
  // reads in flight: each a Coming / Bank key on its slot, mapped in the mirror, without a prefetch event yet, on its
  // own staging buffer
  std::vector<uint8_t> stage_used(c_.disk_staging, 0);
  for (const Pending& p : pending_) {
    const Entry& x = e_[p.key];
    const bool kept_block = uint32_t(p.stage) < c_.blocks;  // dg_bank_keep: read into its own block
    if ((x.home != Home::Coming && x.home != Home::Bank) || x.slot != p.slot || x.pf_done ||
        x.block != (kept_block ? p.stage : -1) || (kept_block && (p.prefetch || (!hotpin() && !c_.file_backed && !(c_.bank_keep && p.bank)))) ||
        table_[p.key] != p.slot || p.bank != (x.home == Home::Bank) || p.prefetch != x.via_prefetch)
      broken("a file read in flight does not match its key");
    if (!kept_block) take(stage_used, int64_t(p.stage) - int64_t(c_.blocks), "a staging buffer with two reads in flight");
    // collect / force_free_slot / eviction never touch it: no write-back record of its key or slot (the slot itself is
    // held once: slot_used above), and a staging buffer is never in a free list
    if (x.wb_pending) broken("a key read from its file with a write-back record");
    for (const Writeback& w : wbs_)
      if (w.key == p.key || w.slot == p.slot) broken("a write-back record on a file read in flight");
    for (const Deferred& d : deferred_)
      if (d.key == p.key || d.slot == p.slot) broken("a deferred write-back on a file read in flight");
  }
  for (int32_t b : free_blocks_)
    if (b < 0 || uint32_t(b) >= c_.blocks) broken("a staging buffer in the free blocks");
  if (pending_.size() > std::max<uint32_t>(c_.disk_queue, 1)) broken("more file reads in flight than the queue depth");
  for (uint32_t s = bank_first_ - borrowed_; s < bank_first_; ++s)
    take(slot_used, int32_t(s), "leased slot");
  for (int32_t s : free_slots_) {
    if (uint32_t(s) >= bank_first_) broken("a bank slot in the free list");
    take(slot_used, s, "free slot");
  }
  // layer leases: the ring's slots (persistent, out of the free list), its tags both ways, the active leases' holdings,
  // the release events (each once; every list only points at them), the leases' ready events
  if (!ring_on_ && (!ring_.empty() || leases_active() || !releases_.empty())) broken("a lease or a ring without a ring");
  for (size_t i = 0; i < ring_.size(); ++i) {
    const RingSlot& r = ring_[i];
    if (uint32_t(r.slot) >= bank_first_) broken("a bank slot in the ring");
    take(slot_used, r.slot, "ring slot");
    if (r.key != kNone && (r.key >= keys_ || ring_of_[r.key] != int32_t(i))) broken("a ring tag without its key");
    if (r.lease != kNone) {
      const LeaseRec& l = leases_[r.lease];
      if (!l.active || std::find(l.ring.begin(), l.ring.end(), uint32_t(i)) == l.ring.end())
        broken("a ring slot held by no active lease");
    }
    for (void* ev : r.rel)
      if (std::find(releases_.begin(), releases_.end(), ev) == releases_.end()) broken("a ring slot's stale release");
  }
  for (size_t k = 0; k < ring_of_.size(); ++k)
    if (ring_of_[k] >= 0 && (size_t(ring_of_[k]) >= ring_.size() || ring_[size_t(ring_of_[k])].key != k))
      broken("a key tagged in no ring slot");
  for (uint32_t i = 0; i < kMaxLeases; ++i) {
    const LeaseRec& l = leases_[i];
    if (l.ready) take(ev_used, ev_index(l.ready), "lease ready event");
    for (uint32_t ri : l.ring)
      if (!l.active || ri >= ring_.size() || ring_[ri].lease != i) broken("a lease's ring slot not held by it");
    if (l.active && l.map.size() != units(l.g)) broken("a lease map not covering its layer");
    for (void* ev : l.rel)
      if (std::find(releases_.begin(), releases_.end(), ev) == releases_.end()) broken("a lease map's stale release");
  }
  for (void* ev : releases_) take(ev_used, ev_index(ev), "release event");
  for (int32_t b : free_blocks_) take(block_used, b, "free block");
  for (void* ev : event_pool_) take(ev_used, ev_index(ev), "pooled event");
  for (void* ev : stage_ev_)
    if (ev) take(ev_used, ev_index(ev), "staging event");
  // landings: every landing block once (free, behind a promotion's copy, or its Landing / Landed key's); each read in
  // flight is its Landing key's, on its block
  for (const LandRead& r : landing_)
    if (r.key >= keys_ || e_[r.key].home != Home::Landing || e_[r.key].land != r.land)
      broken("a landing read does not match its key");
  if (landing_.size() != landing_n) broken("landing reads != the keys landing");
  for (const LandBusy& b : land_busy_) {
    take(land_used, b.land, "busy landing block");
    take(ev_used, ev_index(b.ev), "landing copy event");
  }
  for (int32_t l : free_lands_) take(land_used, l, "free landing block");
  for (uint32_t l = 0; l < c_.landing_blocks; ++l) {
    if (!land_used[l]) broken("a landing block is lost");
    if (land_owner_[l] != kNone && e_[land_owner_[l]].land != int32_t(l)) broken("a landing block's owner");
  }
  if (lands != on_land_) broken("landing count");
  uint32_t previous = kNone, linked = 0;
  for (auto k = oldest_; k != kNone; k = e_[k].newer) {
    if (k >= keys_ || ++linked > lands || e_[k].home != Home::Landed || e_[k].older != previous)
      broken("invalid landing LRU");
    previous = k;
  }
  if (previous != newest_ || linked + landing_n != lands) broken("landing LRU count");
  for (size_t i = 0; i < cold_.size(); ++i) {
    const auto k = cold_[i];
    if (k >= keys_ || e_[k].cold_index != i || e_[k].home != Home::Host || frequency(k))
      broken("invalid cold prompt home");
  }
  for (uint32_t b = 0; b < c_.blocks; ++b)
    if (!block_used[b]) broken("a host block is lost");
  for (uint32_t s = 0; s < bank_first_; ++s)
    if (!slot_used[s]) broken("a slot is lost");
  for (size_t i = 0; i < ev_used.size(); ++i)
    if (!ev_used[i]) broken("an event is lost");
  if (dev != on_device_ || listed != on_device_) broken("device count / recency list");
  if (hosts != on_host_ || files != on_file_ || backed != backed_ || backed_ > c_.inclusive)
    broken("pinned / file / clean-copy counts");
  if (c_.disk_tier) {  // the pinned recency list: every Host key once, links consistent
    uint32_t n = 0, prev = kNone, front = 0, last_front = kNone;
    for (uint32_t k = hhead_; k != kNone; k = e_[k].hnext) {
      if (++n > keys_ || e_[k].home != Home::Host || e_[k].hprev != prev) broken("the pinned recency list");
      if (e_[k].hfront) {
        if (front != n - 1) broken("the pinned list's first half is not a prefix");
        ++front;
        last_front = k;
      }
      prev = k;
    }
    if (n != hlisted || prev != htail_) broken("the pinned recency list's length / tail");
    if (front != hfront_n_ || front != on_host_ / 2 || last_front != hmid_) broken("the pinned list's half boundary");
  }
  if (c_.scored) {  // stamps strictly decrease from the head; every row sum / ring count equals its recount
    uint64_t last = UINT64_MAX;
    for (uint32_t k = head_; k != kNone; k = e_[k].next) {
      if (e_[k].lru_stamp >= last || e_[k].lru_stamp == 0 || e_[k].lru_stamp > stamp_) broken("recency stamps");
      last = e_[k].lru_stamp;
    }
    for (uint32_t g = 0; g < gated(); ++g) {
      const LayerScore& l = sc_[g];
      const uint32_t n = units(g);
      std::vector<uint16_t> cnt(n, 0);
      for (uint32_t e : score_window(g))
        if (e != kNone) ++cnt[e];
      if (cnt != l.cnt || l.ring_n > kDgScoreWindow) broken("score ring counts");
      for (uint32_t r = 0; r < n; ++r) {
        uint64_t sum = 0;
        for (uint32_t e = 0; e < n; ++e) sum += l.T[size_t(r) * n + e];
        if (sum != l.rowsum[r]) broken("score row sum != its cells");
      }
      for (uint64_t ep : {l.served, l.list_epoch})
        if (ep > epoch_) broken("a score epoch in the future");
    }
  }
}

}  // namespace ts
