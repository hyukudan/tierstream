// Bounded startup loader shared by CPU fixtures and the CUDA context.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include "tierstream/lease.hpp"
#include "tierstream/dg_matrix.h"
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include "desc.hpp"
#include "source_file.hpp"
#include "xxh64.hpp"
namespace ts {
// Pageable aligned bounce storage for the covering reads of unaligned parts: never an H2D source. Each reader owns one
// (no reader waits for another's).
struct DgBounce {
  char* p; size_t bytes, alignment;
  DgBounce(size_t n, size_t a)
      : p(static_cast<char*>(::operator new(n, std::align_val_t(a)))), bytes(n), alignment(a) {}
  ~DgBounce() { ::operator delete(p, std::align_val_t(alignment)); }
  DgBounce(const DgBounce&) = delete;
  DgBounce& operator=(const DgBounce&) = delete;
};
struct DgLoadUnit {
  int layer = 0, unit = 0;
  int32_t slot = -1;
  char* host = nullptr;
  // A host unit with host == nullptr: its pinned block's index in the loader's DgBlockAlloc, the pointer resolved when
  // the unit is read (only once the block's chunk is allocated).
  int64_t block = -1;
};
struct DgLoadCopy { int32_t slot; size_t part; const char* data; uint64_t bytes; };
struct DgLoadStats {
  uint64_t payload_bytes = 0, read_bytes = 0, read_calls = 0, bounce_bytes = 0, h2d_bytes = 0;
  uint64_t pieces = 0;  // dg_read_unit sub-reads issued (read_calls counts one per source batch of them)
  // read_seconds is wall time through the last completed batch (includes hashing
  // and buffer waits); hash_seconds sums reader CPU wall times. bounce_bytes
  // counts payload routed through fallback storage, excluding alignment padding.
  double read_seconds = 0, hash_seconds = 0;
  // resident_seconds: through the last completed resident batch. alloc_wait_seconds: wall time some reader waited for
  // a pinned block's chunk with no resident batch left to take (0 without a DgBlockAlloc).
  double resident_seconds = 0, alloc_wait_seconds = 0;
};

// The pinned host blocks allocated chunk by chunk on a helper thread while the startup loader already reads the
// resident units (DG_LOAD_OVERLAP_ALLOC). Chunk c holds chunk_blocks[c] blocks of `stride` bytes, the blocks numbered
// in chunk order. alloc(c, bytes) returns chunk c's memory or throws; release frees one chunk. The helper publishes
// chunk c (ready() > c) only after its memory exists; block() resolves a pointer of a published chunk. An alloc error
// stops the helper: failed() turns true, error() holds it and finish() rethrows it. The destructor stops and joins the
// helper and frees every chunk finish() did not hand over.
class DgBlockAlloc {
 public:
  using Alloc = std::function<void*(size_t chunk, uint64_t bytes)>;
  using Release = std::function<void(void*)>;
  DgBlockAlloc(std::vector<uint64_t> chunk_blocks, uint64_t stride, Alloc alloc, Release release);
  ~DgBlockAlloc();
  DgBlockAlloc(const DgBlockAlloc&) = delete;
  DgBlockAlloc& operator=(const DgBlockAlloc&) = delete;
  void start();  // the helper thread (once)
  void cancel();  // no further chunk is allocated
  size_t chunks() const { return counts_.size(); }
  uint64_t total() const;  // blocks
  size_t ready() const { return ready_.load(std::memory_order_acquire); }
  bool failed() const { return failed_.load(std::memory_order_acquire); }
  std::exception_ptr error() const { return failed() ? error_ : nullptr; }
  size_t chunk_of(uint64_t b) const;
  char* block(uint64_t b) const;  // its chunk is published
  // Called under the allocator's lock after every publish, after a failure and when the helper ends (the loader's
  // wake-up; it must not call back into the allocator). nullptr unsubscribes; once that returns no call is running.
  void subscribe(std::function<void()> notify);
  // Joins the helper, appends every allocated chunk and its blocks (in order) to *chunks and *blocks (the caller owns
  // them from then on), then rethrows the helper's error if any.
  void finish(std::vector<void*>* out_chunks, std::vector<char*>* out_blocks);
  double seconds() const { return seconds_; }  // the helper's allocation time (after finish)
  std::chrono::steady_clock::time_point done_at() const { return done_at_; }  // the helper's end (after finish)

 private:
  void run();
  std::vector<uint64_t> counts_, first_;
  uint64_t stride_;
  Alloc alloc_;
  Release release_;
  std::vector<void*> ptrs_;
  std::atomic<size_t> ready_{0};
  std::atomic<bool> failed_{false}, cancel_{false};
  std::exception_ptr error_;
  std::mutex mu_;
  std::function<void()> notify_;
  std::thread thread_;
  bool handed_ = false;
  double seconds_ = 0;
  std::chrono::steady_clock::time_point done_at_{};
};
// Buffers are caller-owned. recycle waits for the previous transfer from this buffer;
// submit must enqueue all copies before returning. Workers never publish placement.
// Optional context sources keep one shared MFile session alive across all worker adapters.
// blocks (the overlap): host units with host == nullptr land in their block, read only once its chunk is published;
// resident batches are taken first, a reader waits for a chunk only when no resident batch is left to take. A helper
// error stops the readers and is rethrown.
DgLoadStats dg_load_pipeline(const Desc& d, const std::vector<DgLoadUnit>& units,
    const std::vector<char*>& buffers, uint64_t buffer_bytes, uint32_t readers,
    bool direct, bool verify, const std::function<void(size_t)>& recycle,
    const std::function<void(size_t, const std::vector<DgLoadCopy>&)>& submit,
    const std::vector<std::unique_ptr<SourceFile>>* sources = nullptr, DgBlockAlloc* blocks = nullptr);

// One unit's bytes (its parts back to back) into dst, from the open sources of d. A part read in place (no direct I/O,
// or aligned offset, bytes and destination) lands directly; a part whose destination has its file offset's
// misalignment reads its aligned middle in place and only its head and tail blocks through `bounce`; any other goes
// through `bounce` (bounce_bytes, aligned) whole. `bounce` is the caller's own: concurrent readers pass their own
// buffers (nothing here is shared between calls but the open sources). parallel: the in-place parts of one
// multi-location session (MFileSource) are issued as one MFile::preadv, so they run on the drives' pools together;
// the bytes are the same. subread > 0 (DG_UNIT_SUBREAD_KIB): every in-place part, of any source, is cut into pieces
// of subread bytes (complete chunks subject to verification stay whole), and all pieces of the unit on one source are in flight together
// (SourceFile::read_pieces: overlapped reads on a file, one preadv on a session); 0 = one request per part. hash: the
// xxh64 of the unit's bytes into digest (computed once every part landed, in part order).
void dg_read_unit(const Desc& d, const std::vector<std::unique_ptr<SourceFile>>& files, int layer, int unit,
                  void* dst, void* bounce, uint64_t bounce_bytes, bool hash, uint64_t* digest,
                  DgLoadStats* stats = nullptr, bool parallel = true, uint64_t subread = 0,
                  char* const* slot_parts = nullptr);

// One unit read as a sequence of chunks (a landing read that yields its reader between them, dg_landing_chunk): the
// same bytes into the same destination as dg_read_unit, part by part in order, each part cut at file offsets that are
// multiples of the step (chunk rounded down to the source's alignment, at least one alignment unit; on a session that
// re-checks whole stripe chunks as they are read (SourceFile::verify_grid) a multiple of that chunk, at least one, so
// every stripe chunk a part covers whole is still read whole and checked). A chunk never spans two parts. Each chunk
// reads like a part of dg_read_unit: in place, its aligned middle in place and its head / tail sectors through the
// caller's bounce buffer, or bounced whole; subread > 0 cuts its in-place bytes into pieces in flight together. Cut at
// aligned file offsets, the head and tail sectors of an unaligned part are bounced once each, as in one read. hash:
// the xxh64 of the unit's bytes, fed chunk by chunk as each landed (the parts in order: the digest of dg_read_unit).
// parallel batching of several parts on one session (dg_read_unit's preadv) is not used: a chunk is one part's.
// One owner per submission. done counts bytes in submission order.
uint64_t dg_validate_spans(const std::vector<ts_dg_matrix_span>& spans, unsigned early, uint64_t total);
struct DgMatrixRead {
  uint64_t generation, gate_up_bytes;
  ts_dg_matrix_callback notify;
  void* user;
  ts_dg_fence prefix{}, full{};
  unsigned mask = 0;
  std::vector<ts_dg_matrix_span> spans{};
  size_t index = 0;
  uint64_t within = 0;

  void publish(int layer, int unit, const char* data, uint64_t done, uint64_t left) {
    if (!mask && done >= gate_up_bytes) {
      mask = DG_READY_GATE_UP;
      prefix = notify(user, layer, unit, generation, mask, data, gate_up_bytes);
    }
    if (mask == DG_READY_GATE_UP && !left) {
      mask = DG_READY_FULL;
      full = notify(user, layer, unit, generation, mask, data, done);
    }
  }
  ~DgMatrixRead() {
    if (prefix.wait) prefix.wait(prefix.data);
    if (full.wait) full.wait(full.data);
  }
};

struct DgUnitChunks {
  int layer = 0, unit = 0;
  char* dst = nullptr;
  uint64_t chunk = 0;  // bytes, a multiple of 4096
  bool hash = false;
  // progress: the part being read, the bytes of it read, the bytes of the unit read; the digest so far
  size_t part = 0;
  uint64_t at = 0, done = 0;
  Xxh64 digest;
  std::unique_ptr<DgMatrixRead> matrix;
  const uint64_t* expected_hash = nullptr;
};
// Reads c's next chunk (with `bounce`, the caller's own); returns the unit's bytes still to read (0: complete, its
// digest in *digest when c.hash, else the empty digest). Throws as dg_read_unit (the progress is then undefined).
uint64_t dg_read_unit_chunk(const Desc& d, const std::vector<std::unique_ptr<SourceFile>>& files, DgUnitChunks& c,
                            void* bounce, uint64_t bounce_bytes, uint64_t* digest, DgLoadStats* stats = nullptr,
                            uint64_t subread = 0);

// dg_disk_queue_adapt: the read depth an AUTO pool dispatches at, 1 or its bound U (the readers stay allocated and
// billed at U), chosen from measured read throughput. Fed one busy period at a time (the pool from idle to idle: in
// demand-only operation a layer's demand reads): its reads, bytes and elapsed ns at the current depth. Busy periods
// are summed into windows of at least min_reads reads; a window's rate = bytes / ns. Calibration runs four windows at
// U, 1, 1, U: the higher depth is kept only when both brackets (window 0 vs 1, 3 vs 2) show it at least `bar` faster,
// else depth 1 (a split verdict repeats the calibration once, then depth 1). Held at U, it recalibrates after
// recheck_u reads; held at 1, after backoff_1 reads, then backoff_max reads while U keeps losing. While held, two
// windows in a row whose rate is more than `drift` away from the held depth's calibrated rate recalibrate at once.
// Pure: no clock, no thread (the pool supplies the measurements); exactness never depends on it (only how many reads
// run at once changes).
class DgDepthCtl {
 public:
  struct Params {
    uint64_t min_reads = 32, recheck_u = 512, backoff_1 = 4096, backoff_max = 8192;
    double bar = 0.03, drift = 0.25;
  };
  enum Reason : uint8_t { kStart = 0, kKeepU, kKeep1, kSplit, kRecheck, kDrift };
  struct Decision {  // a calibration's verdict (the decision ring)
    uint64_t seq = 0, reads = 0;  // decision number, the reads completed before it
    uint32_t from = 0, to = 0;    // depth before, after
    double rate_u = 0, rate_1 = 0;  // the calibration's mean window rates (bytes / ns)
    Reason reason = kStart;
  };
  static constexpr size_t kRing = 16;
  explicit DgDepthCtl(uint32_t bound);
  DgDepthCtl(uint32_t bound, const Params& p);
  uint32_t depth() const { return depth_; }
  uint32_t bound() const { return u_; }
  // a busy period at depth() ended: its reads, bytes, elapsed ns; returns the depth for the next one
  uint32_t on_busy(uint64_t reads, uint64_t bytes, uint64_t ns);
  bool calibrating() const { return phase_ < 4; }
  // counters: depth changes, calibrations begun, windows measured, reads / bytes / busy ns at depth 1 and at U
  uint64_t changes = 0, calibrations = 0, windows = 0;
  uint64_t reads1 = 0, bytes1 = 0, ns1 = 0, readsu = 0, bytesu = 0, nsu = 0;
  // the last kRing decisions, oldest first (decisions - ring().size() were overwritten)
  std::vector<Decision> ring() const;
  uint64_t decisions() const { return seq_; }

 private:
  void calibrate(Reason why);
  void set_depth(uint32_t d);
  void decide();
  Params p_;
  uint32_t u_, depth_;
  uint32_t phase_ = 0;  // 0..3: calibration window index; 4: held
  bool repeated_ = false;
  Reason why_ = kStart;
  double cal_[4] = {0, 0, 0, 0};
  double held_rate_ = 0;
  uint32_t drift_n_ = 0;
  uint64_t win_reads_ = 0, win_bytes_ = 0, win_ns_ = 0;
  uint64_t total_reads_ = 0, held_reads_ = 0, hold_for_ = 0, backoff_ = 0;
  uint64_t seq_ = 0;
  std::vector<Decision> ring_;
};

// Production landings have dedicated readers and bounce buffers after the
// demand worker range. With zero isolated readers the legacy shared-worker
// mode remains available (including chunk-boundary yields). Jobs have stable
// handles until cancel or wait. Promotion splices the queued job in O(1) or
// refunds a running hint credit without restarting the read.
enum class DgPublication { Pending, Cancelled, Complete };

class DgReadPool {
 public:
  explicit DgReadPool(uint32_t threads, uint32_t landing_cap = 1, bool reserve = true, uint32_t isolated = 0);
  ~DgReadPool();
  DgReadPool(const DgReadPool&) = delete;
  DgReadPool& operator=(const DgReadPool&) = delete;
  void* submit(std::function<void()> read);
  // the same, the read given the index of the worker that runs it (0 .. threads - 1; e.g. its own bounce buffer);
  // landing: into the landing queue
  void* submit_indexed(std::function<void(uint32_t)> read, bool landing = false, uint64_t bytes = 0);
  // A read in steps (a chunked landing read): step(worker) reads the next chunk and returns the bytes still to read
  // (0: complete); bytes = the read's total. The steps of one read never run concurrently; each may run on another
  // worker (a worker's own buffers serve one step only).
  void* submit_steps(std::function<uint64_t(uint32_t)> step, uint64_t bytes, bool landing = true);
  // How a landing read ended: aborted (abort() stopped it before its end: its bytes are partial, aborted_bytes not
  // read); the times it yielded its worker to a demand read.
  struct End {
    uint64_t predicted = 0, inherited = 0, demanded = 0;
    uint64_t aborted_bytes = 0;
    uint32_t yields = 0;
    bool aborted = false;
  };
  // (`end` is filled before an error is rethrown; an aborted read waited for without `end` throws SS_E_IO: its bytes
  // are partial)
  // A maintenance drain waits without reclassifying speculative traffic.
  uint64_t wait(void* handle, End* end = nullptr, bool demand = true);
  void promote(void* handle);
  bool wait_slice(void* handle);
  bool done(void* handle);  // finished (wait would not block)
  // A landing read in the landing queue (never started, or yielded part-way) is removed: true, and the handle is gone
  // (never waited for; nothing writes into its destination any more; `end`: a part-way one's bytes not read and its
  // yields); false: it runs (or finished, or is a demand read): wait for it as usual.
  bool cancel(void* handle, End* end = nullptr) noexcept;
  // A landing read that is not a demand (never waited for) stops: still queued, at once; a chunked one running, at its
  // next chunk boundary (a whole read runs to its end). Then done; wait for it as usual (End::aborted).
  void abort(void* handle) noexcept;
  // Test observation: true while the read is a landing read (a wait has not made it a demand), queued or running.
  bool is_landing(void* handle);
  // Test observation: the reads running, the landing reads among them, the demand and landing reads queued.
  struct Counts {
    uint32_t running = 0, landing_running = 0;
    size_t queued = 0, landing_queued = 0;
  };
  Counts counts();
  // False leaves dst untouched: the caller uses its normal covering/batched path.
  struct Range { const SourceFile* file; char* dst; uint64_t off, bytes; };
  bool read_striped(const Range* parts, size_t count, int locations);
  bool can_land() {
    std::lock_guard<std::mutex> lk(mu_);
    if (isolated_) return queue_.empty() && landing_.size() + landing_running_ < landing_cap_;
    // Permit bounded queued hints alongside queued demand while leaving capacity for another demand.
    return landing_.size() < landing_cap_ && running_ + 1 < limit_ &&
           (reserve_ ? landing_running_ : running_) < landing_cap_;
  }
  // dg_disk_queue_adapt: demand reads dispatched at the controller's depth (1 or threads) instead of every thread;
  // measured per busy period (from idle to idle: no read queued or running) with the bytes given at submit. Off
  // (nullptr, the default): every thread. Set while idle (open, reset_open); the controller is read through adapt()
  // under the pool's lock.
  void set_adapt(std::unique_ptr<DgDepthCtl> ctl);
  template <class F>
  void adapt(F&& f) {
    std::lock_guard<std::mutex> lk(mu_);
    f(ctl_.get());
  }

 private:
  struct Job {
    size_t index = 0;
    ReadLease lease;
    ReadPromotion promotion;
    std::list<Job*>::iterator position;
    bool queued = false;
    std::function<void(uint32_t)> read;
    std::function<uint64_t(uint32_t)> step;  // chunked (read empty)
    std::exception_ptr error;
    uint64_t predicted = 0, inherited = 0, demanded = 0;
    uint64_t ns = 0, left = 0;  // left: a chunked read's bytes still to read
    uint32_t yields = 0;
    // landing: in the landing queue or running as a landing read (a wait made it a demand: false)
    bool done = false, landing = false, started = false, aborted = false;
    std::atomic<DgPublication> publication{DgPublication::Pending};
    void cancel_publication() {
      auto pending = DgPublication::Pending;
      publication.compare_exchange_strong(pending, DgPublication::Cancelled);
    }
  };
  void work(uint32_t worker);
  void* push(std::unique_ptr<Job> j);
  std::unique_ptr<Job> release_job(Job* p) noexcept;
  std::mutex mu_;
  std::condition_variable cv_, done_cv_;
  bool landing_ready() const {
    if (isolated_ && !landing_.empty() && landing_.front()->lease.traffic == ReadClass::Background)
      return queue_.empty() && running_ == landing_running_ && running_ < 2 && !running_hints_;
    if (isolated_) return !landing_.empty() && queue_.empty() && landing_running_ < landing_cap_;
    if (!queue_.empty() || landing_.empty()) return false;
    if (!reserve_) return running_ < landing_cap_;
    if (threads_n_ <= 1) return running_ == 0;
    return landing_running_ < landing_cap_ && landing_running_ + 1 < threads_n_;
  }
  std::list<Job*> queue_, landing_;  // demand reads, landing reads
  std::vector<std::unique_ptr<Job>> jobs_;  // submitted, not waited for yet
  bool stripe_demand_ = true;
  std::once_flag stripe_init_;
  std::unique_ptr<DgReadPool> stripe_workers_;
  uint32_t running_ = 0, landing_running_ = 0, landing_cap_ = 1, threads_n_ = 1;
  uint32_t isolated_ = 0, running_hints_ = 0;
  bool stop_ = false, reserve_ = true;
  // dg_disk_queue_adapt: demand reads run only while fewer than limit_ run; the busy period being measured
  bool demand_ready() const {
    if (queue_.empty()) return false;
    // Whole-file hints share demand workers. Reserve a worker at dispatch,
    // keeping admission and placement independent of the configured depth.
    if (queue_.front()->lease.traffic != ReadClass::Demand && threads_n_ > 1 &&
        running_ - landing_running_ >= threads_n_ - 1) return false;
    return isolated_ || running_ < limit_;
  }
  std::unique_ptr<DgDepthCtl> ctl_;
  uint32_t limit_ = 1;
  bool busy_ = false;
  std::chrono::steady_clock::time_point busy_t0_;
  uint64_t busy_reads_ = 0, busy_bytes_ = 0;
  std::vector<std::thread> threads_;
};
}  // namespace ts
