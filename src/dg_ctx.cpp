// Device-gated decode mode: the context (dg_ctx.hpp). CUDA transport, open (arena, blocks, fill), the token
// boundary with its completion edge, and close (design rev 3.2 §4.5, §5).

#include "dg_ctx.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <mutex>
#include <set>

#include "errors.hpp"

#if defined(SS_WITH_CUDA) || defined(TS_DG_HIP)
#ifdef TS_DG_HIP
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#else
#include <cuda.h>
#include <cuda_runtime.h>
#endif

#include <future>
#include <thread>

#include "budget.hpp"
#include "dg_core.hpp"
#include "dg_load.hpp"
#include "dg_kernels.hpp"
#include "dg_service.hpp"
#include "dg_steps.hpp"
#include "source_file.hpp"
#include "xxh64.hpp"
#endif

namespace ts {

#ifdef TS_DG_HIP
unsigned hip_slot_mem();
namespace dgk = hip_dgk;
#elif defined(SS_WITH_HIP)
std::unique_ptr<DgCtx> open_hip_dg_ctx(const Desc&, const Plan&, const ss_options&);
#endif

#if defined(SS_WITH_CUDA) || defined(TS_DG_HIP)
namespace {

#ifdef TS_DG_HIP
void ck(hipError_t e, const char* what) {
  if (e != hipSuccess)
    fail(e == hipErrorOutOfMemory ? SS_E_NOMEM : SS_E_BACKEND,
         std::string("device-gated: ") + what + ": " + hipGetErrorString(e));
}
void ck_launch(int e, const char* what) { ck(hipError_t(e), what); }

// The host writes mapped payloads and the slot table directly. Strix uses a single address space.
void mapped_alloc(void** p, size_t bytes, unsigned flags, const char* what) {
  ck(hipHostMalloc(p, bytes, flags), what);
  void* device = nullptr;
  const auto status = hipHostGetDevicePointer(&device, *p, 0);
  if (status != hipSuccess || device != *p) {
    (void)hipHostFree(*p);
    *p = nullptr;
    ck(status, what);
    fail(SS_E_UNSUPPORTED, "device-gated HIP requires identical host and device addresses");
  }
}
// Driver-owned HIP pages reject Linux direct I/O. Register ordinary pages
// instead, and publish only their device alias to kernels (HSA_USE_SVM=0).
void* io_alloc(size_t bytes, unsigned flags, void** device, const char* what) {
  if (!bytes) bytes = 1;
  void* host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (host == MAP_FAILED) fail(SS_E_NOMEM, what);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  // Best-effort transparent hugepages before mlock/hipHostRegister to cut 4 KiB
  // TLB and page-pinning overhead on multi-GB UMA arenas.
  (void)madvise(host, bytes, MADV_HUGEPAGE);
#endif
  // Registration alone allows reclaim during later GPU allocations.
  // A low RLIMIT_MEMLOCK still permits correct direct I/O.
  if (mlock(host, bytes)) std::fprintf(stderr, "dg_load %s: mlock unavailable, pages may swap\n", what);
  const unsigned reg = hipHostRegisterMapped | ((flags & hipHostMallocCoherent) ? 0u : hipExtHostRegisterCoarseGrained);
  auto status = hipHostRegister(host, bytes, reg);
  if (status == hipSuccess) {
    status = hipHostGetDevicePointer(device, host, 0);
    if (status == hipSuccess) return host;
    (void)hipHostUnregister(host);
  }
  (void)munmap(host, bytes);
  ck(status, what);
  return nullptr;
}

void io_free(void* host, size_t bytes) {
  if (hipHostUnregister(host) == hipSuccess) (void)munmap(host, bytes ? bytes : 1);
}

constexpr unsigned coherent = hipHostMallocMapped | hipHostMallocCoherent;

#else
void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    fail(e == cudaErrorMemoryAllocation ? SS_E_NOMEM : SS_E_BACKEND,
         std::string("device-gated: ") + what + ": " + cudaGetErrorString(e));
}
void ck_drv(CUresult r, const char* what) {
  if (r != CUDA_SUCCESS) {
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    fail(SS_E_BACKEND, std::string("device-gated: ") + what + ": " + (s ? s : "CUDA driver error"));
  }
}
void ck_launch(int e, const char* what) { ck(cudaError_t(e), what); }

#endif
char* at(void* p, uint64_t off) { return static_cast<char*>(p) + off; }

// Copies, publications, events: every operation on the core's own streams.
class DeviceTransport final : public DgTransport {
 public:
  DeviceTransport(const DgLayout& x, const std::vector<char*>& arena, int32_t* slot_of_dev, uint32_t* ready_dev,
                std::vector<char*>& blocks, char* staging, bool flush_ready)
      : x_(x), arena_(arena), slot_of_(slot_of_dev), ready_(ready_dev), blocks_(blocks), staging_(staging), flush_ready_(flush_ready) {
#ifdef TS_DG_HIP
  }
  void set_flush_ready(bool on) override { flush_ready_ = on; }
  // No DMA streams. File completion precedes publication on the service thread.
  uint64_t* generation = nullptr;
  void payload_written() {
    if (generation) __atomic_add_fetch(generation, uint64_t(1), __ATOMIC_RELEASE);
  }
  void write_entry(Stream, uint32_t key, int32_t v) override {
    dg_store_release(reinterpret_cast<uint32_t*>(slot_of_ + key), uint32_t(v));
  }
  void signal_ready(uint32_t g, uint32_t seq) override { dg_store_release(ready_ + g, seq); }
  void signal_ready_part(uint32_t part, uint32_t seq) override { dg_store_release(lm_ready_ + part, seq); }
  void set_lm_ready(uint32_t* p) { lm_ready_ = p; }
  uint32_t parts() const override { return uint32_t(x_.part_bytes.size()); }
  uint64_t part_bytes(uint32_t p) const override { return x_.part_bytes[p]; }
  char* payload(int32_t slot, uint32_t p) const { return at(arena_[p], uint64_t(slot) * part_bytes(p)); }
  std::function<void(uint32_t, uint32_t, int32_t)> slot_reader;
  bool stages_payload() const override { return false; }
  void* read_slot_begin(uint32_t key, int32_t, int32_t slot) override {
    if (pool)
      return pool->submit_indexed([this, key, slot](uint32_t w) { slot_reader(w + 1, key, slot); }, false, unit_bytes);
    slot_reader(0, key, slot);
    return nullptr;
  }
  void h2d(Stream, int32_t slot, int32_t block) override {
    // Disk stages are logical queue indices only. Reset scratch and explicit landings are real host buffers.
    if (block < 0 || uint32_t(block) >= x_.S) {
      for (uint32_t p = 0; p < parts(); ++p)
        std::memcpy(payload(slot, p), host_block(block) + x_.part_offset[p], size_t(part_bytes(p)));
    }
    payload_written();
  }
  void d2h_part(Stream, int32_t slot, int32_t block, uint32_t p) override {
    std::memcpy(host_block(block) + x_.part_offset[p], payload(slot, p), size_t(part_bytes(p)));
  }
  void d2h(int32_t slot, int32_t block) override {
    for (uint32_t p = 0; p < parts(); ++p) d2h_part(kDem, slot, block, p);
  }
  void d2d(int32_t src, int32_t dst) override {
    for (uint32_t p = 0; p < parts(); ++p)
      std::memmove(payload(dst, p), payload(src, p), size_t(part_bytes(p)));
    payload_written();
  }
  void h2h(int32_t src, int32_t dst) override {
    std::memmove(host_block(dst), host_block(src), size_t(x_.unit_bytes));
  }
#else
    try {
      int dev = 0, ce_count = 0;
      if (cudaGetDevice(&dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&ce_count, cudaDevAttrAsyncEngineCount, dev) == cudaSuccess) {
        full_duplex_ce_ = ce_count >= 2;
      }
      int lo = 0, hi = 0;
      ck(cudaDeviceGetStreamPriorityRange(&lo, &hi), "cudaDeviceGetStreamPriorityRange");
      ck(cudaStreamCreateWithPriority(&s_[kDem], cudaStreamNonBlocking, hi), "cudaStreamCreate (demand)");
      ck(cudaStreamCreateWithPriority(&s_[kDemB], cudaStreamNonBlocking, hi), "cudaStreamCreate (demand B)");
      ck(cudaEventCreateWithFlags(&demand_ev_, cudaEventDisableTiming), "cudaEventCreate (demand join)");
      ck(cudaStreamCreateWithPriority(&s_[kPf], cudaStreamNonBlocking, lo), "cudaStreamCreate (prefetch)");
      ck(cudaStreamCreateWithPriority(&s_[kD2h], cudaStreamNonBlocking, lo), "cudaStreamCreate (write-back)");
      ck(cudaHostAlloc(reinterpret_cast<void**>(&table_pin_), size_t(x_.keys ? x_.keys : 1) * 4, cudaHostAllocPortable),
         "cudaHostAlloc (table staging)");
    } catch (...) {  // the destructor does not run for a throwing constructor
      for (cudaStream_t s : s_)
        if (s) cudaStreamDestroy(s);
      if (demand_ev_) cudaEventDestroy(demand_ev_);
      if (table_pin_) cudaFreeHost(table_pin_);
      throw;
    }
  }
  bool full_duplex() const override { return full_duplex_ce_; }
  void* demand_fence() override { return demand_ev_; }
  ~DeviceTransport() override {
    cudaEventDestroy(demand_ev_);
    if (table_pin_) cudaFreeHost(table_pin_);
    for (cudaEvent_t e : dma_a_)
      if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : dma_b_)
      if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : dma_f_)
      if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : wb_end_)
      if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : lease_ev_)
      if (e) cudaEventDestroy(e);
    for (cudaStream_t s : s_)
      if (s) cudaStreamDestroy(s);
  }
  // dg_diag: two timing events per gated layer on the demand stream (separate from the protocol's untimed events).
  void enable_diag(uint32_t G) {
    dma_a_.assign(G, nullptr);
    dma_b_.assign(G, nullptr);
    dma_f_.assign(G, nullptr);
    dma_used_.assign(G, 0);
    dma_ms_.assign(G, -1);
    dma_first_ms_.assign(G, -1);
    wb_left_ms_.assign(G, -1);
    for (uint32_t g = 0; g < G; ++g) {
      ck(cudaEventCreate(&dma_a_[g]), "cudaEventCreate (dma)");
      ck(cudaEventCreate(&dma_b_[g]), "cudaEventCreate (dma)");
      ck(cudaEventCreate(&dma_f_[g]), "cudaEventCreate (dma)");
    }
    for (cudaEvent_t& e : wb_end_) ck(cudaEventCreate(&e), "cudaEventCreate (write-back end)");
  }
  // which: 0 before the layer's first demand copy, 2 after the first fetched unit's copies, 1 after the ready.
  void diag_mark(uint32_t g, int which) override {
    if (g >= dma_a_.size()) return;
    if (which == 2) join_demand();
    cudaEvent_t e = which == 0 ? dma_a_[g] : which == 2 ? dma_f_[g] : dma_b_[g];
    ck(cudaEventRecord(e, s_[kDem]), "cudaEventRecord (dma)");
    if (which == 0) {
      wait(kDemB, e);
      dma_used_[g] = 1;
    }
    if (which == 2) dma_used_[g] = 2;
  }
  // The boundary (no device calls): the write-back end event of the previous boundary becomes the one the token just
  // served is compared against; this boundary's write-backs, if any, record into the other event.
  void diag_boundary() override {
    wb_prev_ = wb_cur_;
    wb_prev_valid_ = wb_cur_valid_;
    wb_cur_ ^= 1u;
    wb_cur_valid_ = false;
  }
  void diag_writebacks_issued() override {
    if (!wb_end_[wb_cur_]) return;
    wb_cur_valid_ = cudaEventRecord(wb_end_[wb_cur_], s_[kD2h]) == cudaSuccess;
  }
  // After ss_end's boundary (the demand stream synced), never throwing: per marked layer its demand device time, the
  // time to the first fetched unit's copies, and how long the previous boundary's write-backs still ran after its
  // demand copies were submitted (0 = already done; -2 = still running at this boundary, not measurable; -1 = not
  // marked, none issued, or a timing error).
  void diag_collect() {
    int wb = 0;  // 1 measurable, -2 still running
    if (wb_prev_valid_) {
      const cudaError_t q = cudaEventQuery(wb_end_[wb_prev_]);
      wb = q == cudaSuccess ? 1 : q == cudaErrorNotReady ? -2 : 0;
    }
    auto elapsed = [](cudaEvent_t a, cudaEvent_t b) {
      float ms = 0;
      return cudaEventElapsedTime(&ms, a, b) == cudaSuccess ? double(ms) : -1.0;
    };
    for (size_t g = 0; g < dma_used_.size(); ++g) {
      dma_ms_[g] = dma_first_ms_[g] = wb_left_ms_[g] = -1;
      if (!dma_used_[g]) continue;
      dma_ms_[g] = elapsed(dma_a_[g], dma_b_[g]);
      if (dma_used_[g] == 2) dma_first_ms_[g] = elapsed(dma_a_[g], dma_f_[g]);
      dma_used_[g] = 0;
      if (wb == 1) {
        const double ms = elapsed(dma_a_[g], wb_end_[wb_prev_]);
        wb_left_ms_[g] = ms == -1.0 ? -1.0 : ms > 0 ? ms : 0.0;
      } else if (wb == -2) {
        wb_left_ms_[g] = -2;
      }
    }
  }
  double dma_ms(uint32_t g) const { return g < dma_ms_.size() ? dma_ms_[g] : -1; }
  double dma_first_ms(uint32_t g) const { return g < dma_first_ms_.size() ? dma_first_ms_[g] : -1; }
  double wb_left_ms(uint32_t g) const { return g < wb_left_ms_.size() ? wb_left_ms_[g] : -1; }
  void h2d(Stream s, int32_t slot, int32_t block) override {
    const size_t n = x_.part_bytes.size();
#if !defined(TS_DG_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    if (n > 1 && n <= kDgMaxParts) {
      void* dsts[kDgMaxParts];
      const void* srcs[kDgMaxParts];
      size_t sizes[kDgMaxParts];
      char* hb = host_block(block);
      for (size_t p = 0; p < n; ++p) {
        dsts[p] = at(arena_[p], uint64_t(slot) * x_.part_bytes[p]);
        srcs[p] = at(hb, x_.part_offset[p]);
        sizes[p] = size_t(x_.part_bytes[p]);
      }
      cudaMemcpyAttributes attr{};
      attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
      size_t attr_idx = 0;
      const cudaError_t err = cudaMemcpyBatchAsync(dsts, srcs, sizes, n, &attr, &attr_idx, 1, s_[s]);
      if (err == cudaSuccess) return;
      cudaGetLastError();
      if (batch_h2d_fallbacks_.fetch_add(1, std::memory_order_relaxed) == 0)
        std::fprintf(stderr, "tierstream: cudaMemcpyBatchAsync (h2d) failed (%s); falling back to per-part copies\n",
                     cudaGetErrorString(err));
    }
#endif
    for (size_t p = 0; p < n; ++p)
      ck(cudaMemcpyAsync(at(arena_[p], uint64_t(slot) * x_.part_bytes[p]), at(host_block(block), x_.part_offset[p]),
                         size_t(x_.part_bytes[p]), cudaMemcpyHostToDevice, s_[s]),
         "cudaMemcpyAsync (fetch)");
  }
  void d2h(int32_t slot, int32_t block) override {
    const size_t n = x_.part_bytes.size();
#if !defined(TS_DG_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    if (n > 1 && n <= kDgMaxParts) {
      void* dsts[kDgMaxParts];
      const void* srcs[kDgMaxParts];
      size_t sizes[kDgMaxParts];
      char* hb = host_block(block);
      for (size_t p = 0; p < n; ++p) {
        dsts[p] = at(hb, x_.part_offset[p]);
        srcs[p] = at(arena_[p], uint64_t(slot) * x_.part_bytes[p]);
        sizes[p] = size_t(x_.part_bytes[p]);
      }
      cudaMemcpyAttributes attr{};
      attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
      size_t attr_idx = 0;
      const cudaError_t err = cudaMemcpyBatchAsync(dsts, srcs, sizes, n, &attr, &attr_idx, 1, s_[kD2h]);
      if (err == cudaSuccess) return;
      cudaGetLastError();
      if (batch_d2h_fallbacks_.fetch_add(1, std::memory_order_relaxed) == 0)
        std::fprintf(stderr, "tierstream: cudaMemcpyBatchAsync (d2h) failed (%s); falling back to per-part copies\n",
                     cudaGetErrorString(err));
    }
#endif
    for (size_t p = 0; p < n; ++p)
      ck(cudaMemcpyAsync(at(host_block(block), x_.part_offset[p]), at(arena_[p], uint64_t(slot) * x_.part_bytes[p]),
                         size_t(x_.part_bytes[p]), cudaMemcpyDeviceToHost, s_[kD2h]),
         "cudaMemcpyAsync (write-back)");
  }
  void d2h_part(Stream s, int32_t slot, int32_t block, uint32_t p) override {
    ck(cudaMemcpyAsync(at(host_block(block), x_.part_offset[p]), at(arena_[p], uint64_t(slot) * x_.part_bytes[p]),
                       size_t(x_.part_bytes[p]), cudaMemcpyDeviceToHost, s_[s]),
       "cudaMemcpyAsync (write-back part)");
  }
  void d2d(int32_t src, int32_t dst) override {
    for (size_t p = 0; p < x_.part_bytes.size(); ++p)
      ck(cudaMemcpyAsync(at(arena_[p], uint64_t(dst) * x_.part_bytes[p]),
                         at(arena_[p], uint64_t(src) * x_.part_bytes[p]), size_t(x_.part_bytes[p]),
                         cudaMemcpyDeviceToDevice, s_[kDem]), "cudaMemcpyAsync (reset D2D)");
    sync(kDem);
  }
  void h2h(int32_t src, int32_t dst) override {
    std::memcpy(host_block(dst), host_block(src), size_t(x_.unit_bytes));
  }
  void set_flush_ready(bool on) override { flush_ready_ = on; }
  void diag_reset() override {
    std::fill(dma_used_.begin(), dma_used_.end(), uint8_t(0));
    std::fill(dma_ms_.begin(), dma_ms_.end(), -1);
    std::fill(dma_first_ms_.begin(), dma_first_ms_.end(), -1);
    std::fill(wb_left_ms_.begin(), wb_left_ms_.end(), -1);
    wb_cur_ = 0;
    wb_prev_ = 1;
    wb_cur_valid_ = wb_prev_valid_ = false;
  }
  uint32_t parts() const override { return uint32_t(x_.part_bytes.size()); }
  uint64_t part_bytes(uint32_t p) const override { return x_.part_bytes[p]; }
  // On kDem / kDemB, individual slot_of writes are followed by signal_ready / signal_ready_part's single
  // CU_STREAM_WRITE_VALUE_DEFAULT release fence on kDem (after kDemB joins via demand_ev_), so avoid per-expert
  // system-scope fences by using cuMemsetD32Async (CUDA 12+/13+ v2 cuStreamWriteValue32 rejects
  // CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER with CUDA_ERROR_INVALID_VALUE). Other streams (e.g. kPf) retain the
  // default system-scope release fence.
  void write_entry(Stream s, uint32_t key, int32_t v) override {
    if (s == kDem || s == kDemB) {
      ck_drv(cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(slot_of_ + key), static_cast<unsigned int>(v), 1,
                              reinterpret_cast<CUstream>(s_[s])),
             "cuMemsetD32Async (table)");
      return;
    }
    ck_drv(cuStreamWriteValue32(reinterpret_cast<CUstream>(s_[s]), reinterpret_cast<CUdeviceptr>(slot_of_ + key),
                                cuuint32_t(v), CU_STREAM_WRITE_VALUE_DEFAULT),
           "cuStreamWriteValue32 (table)");
  }
  void signal_ready(uint32_t g, uint32_t seq) override {
    ck_drv(cuStreamWriteValue32(reinterpret_cast<CUstream>(s_[kDem]), reinterpret_cast<CUdeviceptr>(ready_ + g),
                                cuuint32_t(seq), CU_STREAM_WRITE_VALUE_DEFAULT),
           "cuStreamWriteValue32 (ready)");
    if (flush_ready_) {  // submit now (WDDM batches); not ready yet is the normal answer
      const CUresult r = cuStreamQuery(reinterpret_cast<CUstream>(s_[kDem]));
      if (r != CUDA_ERROR_NOT_READY) ck_drv(r, "cuStreamQuery (ready flush)");
    }
  }
  void signal_ready_part(uint32_t part, uint32_t seq) override {
    ck_drv(cuStreamWriteValue32(reinterpret_cast<CUstream>(s_[kDem]), reinterpret_cast<CUdeviceptr>(lm_ready_ + part),
                                cuuint32_t(seq), CU_STREAM_WRITE_VALUE_DEFAULT),
           "cuStreamWriteValue32 (part ready)");
    if (flush_ready_) {
      const CUresult r = cuStreamQuery(reinterpret_cast<CUstream>(s_[kDem]));
      if (r != CUDA_ERROR_NOT_READY) ck_drv(r, "cuStreamQuery (ready flush)");
    }
  }
  void set_lm_ready(uint32_t* p) { lm_ready_ = p; }
  void flush(Stream s) override {
    const CUresult r = cuStreamQuery(reinterpret_cast<CUstream>(s_[s]));
    if (r != CUDA_ERROR_NOT_READY) ck_drv(r, "cuStreamQuery (prefetch flush)");
  }
#endif
  // three-tier: the context's synchronous file read of a key into a host block (staging buffers follow the blocks);
  // with a pool (dg_disk_queue > 1) the core's overlapped reads run on its threads
  std::function<void(uint32_t, char*)> reader;
  // (reader, key, block) on that reader's own bounce buffer: 0 = the context's thread, 1 + i = the pool's worker i
  std::function<void(uint32_t, uint32_t, char*)> pool_reader;
  // a chunked landing read (dg_landing_chunk; empty: whole reads) of (key, block): its total bytes and its step, run by
  // the pool on worker i with reader 1 + i's bounce buffer
  std::function<std::function<uint64_t(uint32_t)>(uint32_t, char*, uint64_t*)> landing_steps;
  std::unique_ptr<DgReadPool> pool;
  uint64_t unit_bytes = 0;  // (dg_disk_queue_adapt: a demand read's bytes, for the pool's throughput)
  void read_unit(uint32_t key, int32_t block) override {
    if (!reader) DgTransport::read_unit(key, block);
    reader(key, host_block(block));
  }
  void* read_unit_begin(uint32_t key, int32_t block) override {
    if (!pool) return DgTransport::read_unit_begin(key, block);
    if (!reader) DgTransport::read_unit(key, block);
    char* dst = host_block(block);
    return pool->submit_indexed([this, key, dst](uint32_t worker) { pool_reader(worker + 1, key, dst); }, false,
                                unit_bytes);
  }
  uint64_t read_unit_end(void* handle) override { return pool ? pool->wait(handle) : 0; }
  uint64_t finish_slot_read(void* handle, uint64_t* demanded) override {
    if (!pool) return 0;
    DgReadPool::End end;
    const auto ns = pool->wait(handle, &end, false);
    *demanded = end.demanded;
    return ns;
  }
  bool wait_slice(void* handle) override { return !pool || pool->wait_slice(handle); }
  bool read_unit_done(void* handle) override { return !pool || pool->done(handle); }
  // landings: the same read on the pool's landing queue (behind every demand read not started yet), in chunks that
  // yield to demand reads (landing_steps) or whole
  bool disk_idle() override {
    return pool && pool->can_land();
  }
  void* read_landing_begin(uint32_t key, int32_t block) override {
    if (!pool) return DgTransport::read_landing_begin(key, block);
    char* dst = host_block(block);
    if (landing_steps) {
      uint64_t bytes = 0;
      auto step = landing_steps(key, dst, &bytes);
      return pool->submit_steps(std::move(step), bytes, true);
    }
    return pool->submit_indexed([this, key, dst](uint32_t worker) { pool_reader(worker + 1, key, dst); }, true, unit_bytes);
  }
  void promote_read(void* handle) override { if (pool) pool->promote(handle); }
  bool read_unit_cancel(void* handle) noexcept override { return pool && pool->cancel(handle); }
  uint64_t read_landing_end(void* handle, LandingEnd* end) override {
    *end = LandingEnd{};
    if (!pool) return 0;
    DgReadPool::End e;
    auto copy = [&] {
      end->predicted = e.predicted;
      end->inherited = e.inherited;
      end->demanded = e.demanded;
      end->aborted_bytes = e.aborted_bytes;
      end->yields = e.yields;
      end->aborted = e.aborted;
    };
    try {
      const uint64_t ns = pool->wait(handle, &e, false);
      copy();
      return ns;
    } catch (...) {  // (a failed landing read still reports its yields)
      copy();
      throw;
    }
  }
  bool read_landing_cancel(void* handle, LandingEnd* end) noexcept override {
    *end = LandingEnd{};
    DgReadPool::End e;
    if (!pool || !pool->cancel(handle, &e)) return false;
    end->aborted_bytes = e.aborted_bytes;
    end->yields = e.yields;
    return true;
  }
  void read_landing_abort(void* handle) noexcept override {
    if (pool) pool->abort(handle);
  }
#ifdef TS_DG_HIP
  // All transfers are complete when recorded. A non-null token represents that completed event.
  void* event_create() override { return this; }
  void event_destroy(void*) override {}
  void record(void*, Stream) override {}
  void wait(Stream, void*) override {}
  bool done(void*) override { return true; }
  void event_sync(void*) override {}
  void sync(Stream) override {}
  void drain_all() noexcept {}
  void gate(Stream, void* ev) { ck(hipEventSynchronize(static_cast<hipEvent_t>(ev)), "hipEventSynchronize"); }
  void enable_diag(uint32_t) {}
  void diag_collect() {}
  double dma_ms(uint32_t) const { return -1; }
  double dma_first_ms(uint32_t) const { return -1; }
  double wb_left_ms(uint32_t) const { return -1; }
  void upload_table(const int32_t* t, uint32_t n) override {
    for (uint32_t k = 0; k < n; ++k) write_entry(kDem, k, t[k]);
  }
  void upload_table_ranges(const int32_t* t, const uint32_t* ranges, uint32_t n) override {
    for (uint32_t i = 0; i < n; ++i)
      for (uint32_t j = 0; j < ranges[2*i+1]; ++j) {
        const uint32_t k = ranges[2*i] + j;
        write_entry(kDem, k, t[k]);
      }
  }
  // Layer leases: UMA transport has no DMA streams, so ring copies and map uploads complete on the host before
  // lease_layer returns. Release synchronizes the caller's HIP stream before the slot or map buffer can be reused.
  void record_on(void*, void* stream) override {
    if (stream) ck(hipStreamSynchronize(static_cast<hipStream_t>(stream)), "hipStreamSynchronize (release)");
  }
  void set_lease_maps(int32_t* dev, int32_t* pin, uint32_t stride) {
    lease_dev_ = dev;
    lease_pin_ = pin;
    lease_stride_ = stride;
  }
  void upload_lease_map(uint32_t index, const int32_t* map, uint32_t n) override {
    require(lease_dev_ && index < DgCore::kMaxLeases && n <= lease_stride_, SS_E_BACKEND,
            "device-gated: lease map buffers missing or too small");
    int32_t* dst = lease_dev_ + size_t(index) * lease_stride_;
    for (uint32_t i = 0; i < n; ++i)
      dg_store_release(reinterpret_cast<uint32_t*>(dst + i), uint32_t(map[i]));
    payload_written();
  }
  int32_t* lease_map_dev(uint32_t index) const { return lease_dev_ + size_t(index) * lease_stride_; }
  bool has_lease_maps() const { return lease_dev_ != nullptr; }

#else
  void* event_create() override {
    cudaEvent_t e = nullptr;
    ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
    return e;
  }
  void event_destroy(void* ev) override {
    if (ev) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
  }
  void record(void* ev, Stream s) override { ck(cudaEventRecord(static_cast<cudaEvent_t>(ev), s_[s]), "cudaEventRecord"); }
  void wait(Stream s, void* ev) override {
    ck(cudaStreamWaitEvent(s_[s], static_cast<cudaEvent_t>(ev), 0), "cudaStreamWaitEvent");
  }
  bool done(void* ev) override {
    const cudaError_t e = cudaEventQuery(static_cast<cudaEvent_t>(ev));
    if (e == cudaErrorNotReady) return false;
    ck(e, "cudaEventQuery");
    return true;
  }
  void event_sync(void* ev) override { ck(cudaEventSynchronize(static_cast<cudaEvent_t>(ev)), "cudaEventSynchronize"); }
  void sync(Stream s) override {
    if (s == kDem) join_demand();
    ck(cudaStreamSynchronize(s_[s]), "cudaStreamSynchronize");
  }
  // From pinned staging (as the reference, cache.cpp:552-556): a pageable source would stage through the driver's
  // own buffer on every boundary.
  void upload_table(const int32_t* t, uint32_t n) override {
    std::memcpy(table_pin_, t, size_t(n) * 4);
    ck(cudaMemcpyAsync(slot_of_, table_pin_, size_t(n) * 4, cudaMemcpyHostToDevice, s_[kDem]), "cudaMemcpyAsync (table)");
    sync(kDem);
  }
  // The same staging, only the ranges' entries (each range staged and copied on its own: the rest of the device table
  // is never written, its readers unaffected). A copy that fails to enqueue first lets the ranges already enqueued
  // finish: they read table_pin_, which the retry (the marks are kept) stages again.
  void upload_table_ranges(const int32_t* t, const uint32_t* ranges, uint32_t n) override {
    try {
      for (uint32_t i = 0; i < n; ++i) {
        const size_t first = ranges[2 * i], count = ranges[2 * i + 1];
        std::memcpy(table_pin_ + first, t + first, count * 4);
        ck(cudaMemcpyAsync(slot_of_ + first, table_pin_ + first, count * 4, cudaMemcpyHostToDevice, s_[kDem]),
           "cudaMemcpyAsync (table range)");
      }
    } catch (...) {
      (void)cudaStreamSynchronize(s_[kDem]);
      throw;
    }
    sync(kDem);
  }
  void gate(Stream s, void* ev) {
    wait(s, ev);
    if (s == kDem) wait(kDemB, ev);
  }
  // Layer leases: the release event on the engine's stream; a lease map into its device buffer on kDem from its own
  // pinned staging (reused only after its previous copy landed).
  void record_on(void* ev, void* stream) override {
    ck(cudaEventRecord(static_cast<cudaEvent_t>(ev), static_cast<cudaStream_t>(stream)), "cudaEventRecord (release)");
  }
  void set_lease_maps(int32_t* dev, int32_t* pin, uint32_t stride) {
    lease_dev_ = dev;
    lease_pin_ = pin;
    lease_stride_ = stride;
  }
  void upload_lease_map(uint32_t index, const int32_t* map, uint32_t n) override {
    require(lease_dev_ && index < DgCore::kMaxLeases && n <= lease_stride_, SS_E_BACKEND,
            "device-gated: lease map buffers missing or too small");
    cudaEvent_t& e = lease_ev_[index];
    if (!e) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate (lease map)");
    else ck(cudaEventSynchronize(e), "cudaEventSynchronize (lease map)");
    int32_t* pin = lease_pin_ + size_t(index) * lease_stride_;
    std::memcpy(pin, map, size_t(n) * 4);
    ck(cudaMemcpyAsync(lease_dev_ + size_t(index) * lease_stride_, pin, size_t(n) * 4, cudaMemcpyHostToDevice, s_[kDem]),
       "cudaMemcpyAsync (lease map)");
    ck(cudaEventRecord(e, s_[kDem]), "cudaEventRecord (lease map)");
  }
  int32_t* lease_map_dev(uint32_t index) const { return lease_dev_ + size_t(index) * lease_stride_; }
  bool has_lease_maps() const { return lease_dev_ != nullptr; }
  std::vector<cudaEvent_t> dma_a_, dma_b_, dma_f_;
  std::vector<uint8_t> dma_used_;  // 0 unmarked, 1 marked, 2 marked with a first-fetch mark
  std::vector<double> dma_ms_, dma_first_ms_, wb_left_ms_;  // the last token's per-layer results (diag_collect)
  cudaEvent_t wb_end_[2] = {nullptr, nullptr};  // after a boundary's write-backs on kD2h, alternating
  uint32_t wb_cur_ = 0, wb_prev_ = 1;
  bool wb_cur_valid_ = false, wb_prev_valid_ = false;
  void drain_all() noexcept {
    for (cudaStream_t s : s_)
      if (s) cudaStreamSynchronize(s);
  }

#endif
 private:
  void swap_host_blocks(int32_t a, int32_t b) override {
    require(a >= 0 && b >= 0 && size_t(a) < blocks_.size() && size_t(b) < blocks_.size() &&
            blocks_[size_t(a)] && blocks_[size_t(b)], SS_E_BACKEND, "invalid pinned block swap");
    // chunks_ owns the allocations independently of this logical address table.
    std::swap(blocks_[size_t(a)], blocks_[size_t(b)]);
  }
  char* host_block(int32_t b) const { return b == -1 ? staging_ : blocks_[size_t(b)]; }
  const DgLayout& x_;
  std::vector<char*> arena_;
  int32_t* slot_of_;
  uint32_t* ready_;
  uint32_t* lm_ready_ = nullptr;  // layer tokens' part ready words (device address of the mapped words)
  std::vector<char*>& blocks_;
  char* staging_;
#ifndef TS_DG_HIP
  cudaStream_t s_[4]{};
  cudaEvent_t demand_ev_ = nullptr;
  int32_t* table_pin_ = nullptr;  // keys entries
  bool full_duplex_ce_ = false;
  std::atomic<uint64_t> batch_h2d_fallbacks_{0};
  std::atomic<uint64_t> batch_d2h_fallbacks_{0};
  cudaEvent_t lease_ev_[DgCore::kMaxLeases] = {};
#endif
  bool flush_ready_ = false;
  int32_t* lease_dev_ = nullptr;  // layer leases: kMaxLeases maps of lease_stride_ entries (device, pinned staging)
  int32_t* lease_pin_ = nullptr;
  uint32_t lease_stride_ = 0;
};

#ifndef TS_DG_HIP
// Startup resources cannot outlive their pending DMA, including exceptional exits.
struct LoadRing {
  cudaStream_t stream = nullptr;
  std::vector<char*> buffers;
  std::vector<cudaEvent_t> events;
  ~LoadRing() { release(); }
  void release() noexcept {
    if (stream) cudaStreamSynchronize(stream);
    for (auto e : events) if (e) cudaEventDestroy(e);
    for (auto p : buffers) cudaFreeHost(p);
    if (stream) cudaStreamDestroy(stream);
    buffers.clear(); events.clear(); stream = nullptr;
  }
  void allocate(const DgLayout& x) {
    if (x.load_serial) return;
    buffers.reserve(x.load_buffers); events.reserve(x.load_buffers);
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "startup stream");
    for (uint32_t i = 0; i < x.load_buffers; ++i) {
      void* p = nullptr;
      ck(cudaHostAlloc(&p, size_t(x.load_buffer_bytes), cudaHostAllocPortable), "startup staging");
      buffers.push_back(static_cast<char*>(p));
      cudaEvent_t e = nullptr;
      ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "startup event");
      events.push_back(e);
    }
  }
};

#endif
class DeviceDgCtx final : public DgCtx {
 public:
  DeviceDgCtx(const Desc& d, const Plan& p, const ss_options& o)
      : d_(d), o_(o), x_(dg_layout(d, p, o)), charges_(o.budget) {
    weight_dirs_ = o.weight_dirs ? o.weight_dirs : "";
    o_.weight_dirs = weight_dirs_.c_str();
    try {
      init();
    } catch (...) {
      // The overlap's helper is stopped (no further chunk) and joined first, the chunk in progress completing or
      // failing as in the serial order: its error is the open's error, as when every block was allocated before what
      // follows (then everything allocated is freed).
      try {
        if (block_alloc_) {
          const auto a = std::move(block_alloc_);
          a->cancel();
          a->finish(&chunks_, &blocks_);
        }
      } catch (...) {
        release_all(true);
        throw;
      }
      release_all(true);
      throw;
    }
  }
  ~DeviceDgCtx() override { close(); }

  const DgLayout& layout() const override { return x_; }
  bool poisoned() const override { return poisoned_; }
  void poison() override { poisoned_ = true; }
  int n_sources() const override { return int(files_.size()); }
  bool source_direct(int i) const override { return files_[size_t(i)]->physical_direct(); }

  void begin(const uint32_t* rows, int n_layers) override { begin(rows, n_layers, 0, 0); }
  void begin(const uint32_t* rows, int n_layers, uint32_t lm_g, uint32_t lm_parts) {
    require(!core_->leased(), SS_E_INVALID, "ss_begin: outstanding arena lease");
    require(!in_token_, SS_E_INVALID, "ss_begin: a gated token is already open (call ss_end)");
    require(!core_->ring_on(), SS_E_INVALID,
            "ss_begin: a prefill ring is reserved (release every lease and call ss_dg_return_ring first)");
    if (rows)
      require(n_layers == int(d_.layers.size()), SS_E_INVALID, "ss_begin: rows_per_layer must cover every layer");
    // The layers this step exports: rows > 0 (or no rows) and no ss_dg_make_resident set (a resident layer reads only
    // its kept units, through ss_dg_slot, and is never exported while the set is held).
    // A layer token (lm_parts > 0) exports gated layer lm_g only, through its part words.
    if (lm_parts) require(steps_.plan_layer(lm_g), SS_E_INVALID, "ss_dg_begin_layer: gated layer holds a resident set");
    else steps_.plan(rows, x_.gated);
    // design rev 3.4 §11.1: no step ran outside a pair (every word still holds the last token's sequence; a gated
    // layer's export flag the last sequence that exported it: an export of a layer the step did not announce shows here)
    bool clean = dg_load_acquire(m_.done) == seq_ && dg_load_acquire(m_.began) == seq_ &&
                 steps_.flags_clean(m_.flag, dg_load_acquire);
    for (size_t g = 0; clean && g < x_.gated.size(); ++g)
      clean = int32_t(dg_load_acquire(m_.pflag + g) - seq_) <= 0;
    if (!clean) {
      dg_store_release(m_.host_abort, 1);
      svc_->stop_join();
      poisoned_ = true;
      fail(SS_E_BACKEND, "device-gated: sequence desync at ss_begin: a gated step ran outside ss_begin / ss_end (done " +
                             std::to_string(dg_load_acquire(m_.done)) + ", began " +
                             std::to_string(dg_load_acquire(m_.began)) + ", last token " + std::to_string(seq_) +
                             "; the context is poisoned)");
    }
    ++seq_;
    steps_.begin(seq_);
    in_token_ = true;
    layer_token_ = lm_parts != 0;  // (device_error's reading of kDgDesync, until the next token)
    device_busy_ = true;  // until its end kernel is seen
    dg_store_release(m_.host_seq, seq_);  // the begin kernel authorizes exactly this sequence
    if (lm_parts) svc_->begin_layer(seq_, lm_g, lm_parts);
    else svc_->begin(seq_, &steps_.run());
  }

  void begin_layer(int g, int parts) override {
    check_g(g, "ss_dg_begin_layer");
    require(parts >= 1 && uint32_t(parts) <= kDgMaxParts, SS_E_INVALID,
            "ss_dg_begin_layer: parts must be 1.." + std::to_string(kDgMaxParts));
    require(!in_token_, SS_E_INVALID, "ss_dg_begin_layer: a gated token is already open (call ss_end)");
    require(!core_->ring_on(), SS_E_INVALID,
            "ss_dg_begin_layer: a prefill ring is reserved (release every lease and call ss_dg_return_ring first)");
    require(!steps_.resident(uint32_t(g)), SS_E_INVALID,
            "ss_dg_begin_layer: gated layer " + std::to_string(g) +
                " holds a ss_dg_make_resident set (never exported while held: release it first)");
    // every layer's keep (ss_dg_keep sets and held ss_dg_make_resident sets) is protected from the token's mid-token
    // evictions, as from its boundary (end_token(steps_.all_kept()))
    core_->set_layer_token(uint32_t(g), steps_.all_kept());
    core_->drop_window_hint();  // (after set_layer_token's refusals) no window hint: placement only, prior copies stay
    try {
      begin(nullptr, 0, uint32_t(g), uint32_t(parts));
    } catch (...) {
      if (!in_token_) {
        core_->set_layer_token_off();
        steps_.cancel_layer();
      }
      throw;
    }
  }

  void end(uint32_t rows = 1) override {
    require(rows > 0, SS_E_INVALID, "ss_dg_end_rows: rows must be positive");
    require(in_token_, SS_E_INVALID, "ss_end: no gated token is open");
    in_token_ = false;
    // One deadline for both waits.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(uint64_t(o_.dg_wait_timeout_ms) + 5000);
    auto left = [&] {
      const auto now = std::chrono::steady_clock::now();
      return now < deadline ? std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
                            : std::chrono::milliseconds(0);
    };
    // 1. The completion edge: the end kernel ran after every reader of the token (test mutation 2 skips it). A done
    //    past this token, or a later step's begin, is a step outside the pair: fail at once (design rev 3.4 §11.1).
    if (!skip_edge_) {
      const Seen w = wait_seq(m_.done, seq_, left());
      const uint32_t began = dg_load_acquire(m_.began);
      if (w != kAt || began != seq_) {
        const std::string device = device_error();  // (before the host's abort reaches the device)
        dg_store_release(m_.host_abort, 1);
        svc_->stop_join();
        poisoned_ = true;
        failed_timeline();
        if (w == kBefore)
          fail(SS_E_BACKEND, dg_token_failure(seq_, device, "the device did not finish it (no end kernel)"));
        fail(SS_E_BACKEND,
             dg_token_failure(seq_, device, "sequence desync at ss_end: another gated step ran in it (done " +
                                                std::to_string(dg_load_acquire(m_.done)) + ", began " +
                                                std::to_string(began) + ")"));
      }
    }
    device_busy_ = false;
    // 2. The service's terminal word for this token: the core is the engine thread's again.
    // The device's error word (written before done) is reported first: the service's error is often its consequence
    // (e.g. a wait that timed out on the device, then the service's own wait for that layer).
    const DgService::State st = svc_->wait_terminal(seq_, left());
    if (st != DgService::kServed) {
      const std::string device = device_error();  // (before the host's abort reaches the device)
      dg_store_release(m_.host_abort, 1);
      svc_->stop_join();
      poisoned_ = true;
      failed_timeline();
      const std::string why = svc_->error();
      fail(SS_E_BACKEND, dg_token_failure(seq_, device, "the service: " +
                                                            (why.empty() ? std::string("it did not finish") : why)));
    }
    // 3. The device's error word alone (the service served the token).
    const std::string device = device_error();
    if (!device.empty()) {
      poisoned_ = true;
      failed_timeline();
      fail(SS_E_BACKEND, dg_token_failure(seq_, device, std::string()));
    }
    // 4. The boundary.
    core_->end_token(steps_.all_kept(), rows);  // syncs the demand stream: the diagnostics marks have completed
    if (o_.dg_diag) {
      transport_->diag_collect();
      for (uint32_t g = 0; g < uint32_t(diag_.size()); ++g) {
        LayerDiag& d = diag_[g];
        if (!steps_.exported(g)) {  // not exported this token: nothing measured (its stamps are an older token's)
          d = LayerDiag{};
          continue;
        }
        d.dma_ms = transport_->dma_ms(g);
        d.dma_first_ms = transport_->dma_first_ms(g);
        d.wb_left_ms = transport_->wb_left_ms(g);
        // the device's stamps (the end kernel ran after every wait kernel; done was observed)
        const volatile unsigned long long* t = gts_h_ + 4u * g;
        const unsigned long long ex = t[0], in = t[1], rd = t[2];
        const bool ok = ex && in && rd && rd >= in && rd >= ex;
        d.gpu_wait_us = ok ? double(rd - in) / 1000.0 : -1;
        d.gpu_export_ready_us = ok ? double(rd - ex) / 1000.0 : -1;
        if (auto* e = ss_dg_capture_reserve(core_->capture_sink())) {
          *e = ss_dg_capture_event{};
          e->kind = 5; e->seq = seq_; e->layer = g;
          e->stamps[0] = ex; e->stamps[1] = in; e->stamps[2] = rd;
          e->valid = (ex ? 2u : 0u) | (in ? 4u : 0u) | (rd ? 8u : 0u) | 16u;
          e->times[0] = d.dma_ms; e->times[1] = d.dma_first_ms; e->times[2] = d.wb_left_ms;
          e->times[3] = d.gpu_wait_us; e->times[4] = d.gpu_export_ready_us;
        }
      }
      // winpf: the least queued first-copy time of the token -> the copy-rate estimate
      double best = -1;
      for (const LayerDiag& d : diag_)
        if (d.dma_first_ms > 0 && (best < 0 || d.dma_first_ms < best)) best = d.dma_first_ms;
      core_->observe_copy(best);
    }
    timeline_valid_ = true;
    fold();
  }

  // ---- layer leases (ss.h "Layer leases"; the core's dg_lease.cpp) ----
  // The state rules of ss_dg_make_resident: between tokens, the device and the service handed the core back.
  void quiescent(const char* what) {
    require(!in_token_, SS_E_INVALID, std::string(what) + ": between tokens only");
    require(!poisoned_, SS_E_BACKEND, std::string(what) + ": poisoned context");
    require(!device_busy_ && dg_load_acquire(m_.done) == seq_ && dg_load_acquire(m_.began) == seq_, SS_E_BACKEND,
            std::string(what) + ": device sequence desync");
    const auto state = svc_->wait_terminal(seq_, std::chrono::milliseconds(0));
    require(seq_ ? state == DgService::kServed : state == DgService::kIdle, SS_E_BACKEND,
            std::string(what) + ": service does not have terminal ownership");
  }
  // A core failure that poisoned the core poisons the context; anything else (a refusal, a read failure) only
  // publishes the counters.
  template <class F>
  void lease_call(F&& f) {
    try {
      f();
    } catch (...) {
      if (core_->poisoned()) poisoned_ = true;
      else fold(false);
      throw;
    }
    fold(false);  // publish the lease counters without reporting a token to the hook
  }
  void ring_plan(uint32_t depth, ss_dg_ring_sizing* out) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_ring_plan: between tokens only");
    const DgCore::RingSizing r = core_->ring_sizing(depth, steps_.all_kept());
    std::memset(out, 0, sizeof *out);
    out->struct_size = uint32_t(sizeof *out);
    out->persistent_slots = x_.persistent_slots;
    out->slot_bytes = x_.unit_bytes;
    out->reservable = r.reservable;
    out->free_slots = r.free_slots;
    out->max_layer_units = r.max_layer_units;
    out->max_layer_need = r.max_layer_need;
    out->plan = r.plan;
    out->ring_slots = core_->ring_size();
  }
  uint32_t reserve_ring(uint32_t n) override {
    quiescent("ss_dg_reserve_ring");
    if (!transport_->has_lease_maps()) {  // the lease maps, once (charged as the rest of the context)
      uint32_t stride = 1;
      for (uint32_t g = 0; g < core_->gated(); ++g) stride = std::max(stride, core_->units(g));
      const uint64_t bytes = uint64_t(DgCore::kMaxLeases) * stride * 4;
#ifdef TS_DG_HIP
      charges_.charge(SS_BUDGET_DEVICE, "dg lease maps", bytes);
      mapped_alloc(reinterpret_cast<void**>(&lease_dev_), size_t(bytes), coherent, "HIP lease maps");
#else
      charges_.charge(SS_BUDGET_DEVICE, "dg lease maps", bytes);
      charges_.charge(SS_BUDGET_PINNED, "dg lease map staging", bytes);
      ck(cudaMalloc(reinterpret_cast<void**>(&lease_dev_), size_t(bytes)), "cudaMalloc (lease maps)");
      ck(cudaHostAlloc(reinterpret_cast<void**>(&lease_pin_), size_t(bytes), cudaHostAllocPortable),
         "cudaHostAlloc (lease map staging)");
#endif
      transport_->set_lease_maps(lease_dev_, lease_pin_, stride);
    }
    uint32_t evicted = 0;
    lease_call([&] { evicted = core_->reserve_ring(n, steps_.all_kept()).evicted; });
    return evicted;
  }
  void return_ring() override {
    quiescent("ss_dg_return_ring");
    lease_call([&] { core_->return_ring(); });
  }
  void lease_layer(int g, const int32_t* ids, int n, uint32_t ring_slots, ss_dg_lease* out) override {
    quiescent("ss_dg_lease_layer");
    check_g(g, "ss_dg_lease_layer");
    const bool all = n == SS_DG_LEASE_ALL;
    require(all || (n >= 0 && (n == 0 || ids)), SS_E_INVALID, "ss_dg_lease_layer: bad arguments");
    std::vector<uint32_t> units;
    for (int i = 0; !all && i < n; ++i) {
      require(ids[i] >= 0, SS_E_INVALID, "ss_dg_lease_layer: id out of range");
      units.push_back(uint32_t(ids[i]));
    }
    DgCore::LeaseResult r;
    lease_call([&] { r = core_->lease_layer(uint32_t(g), units, all, ring_slots); });
    std::memset(out, 0, sizeof *out);
    out->struct_size = uint32_t(sizeof *out);
    out->id = int32_t(r.index);
    out->gated = g;
    out->n_units = core_->units(uint32_t(g));
    out->map_dev = transport_->lease_map_dev(r.index);
    out->map_host = r.map;
#ifdef TS_DG_HIP
    out->ready_event = nullptr;  // UMA transport completes ring copies and map uploads before lease_layer returns.
#else
    out->ready_event = r.ready;
#endif
    out->leased = r.leased;
    out->resident = r.resident;
    out->ring_hits = r.hits;
    out->ring_misses = r.misses;
    out->ring_waits = r.waits;
  }
  void enqueue_lease_wait(int lease, void* stream) override {
    require(stream != nullptr, SS_E_INVALID, "ss_dg_enqueue_lease_wait: null stream");
    require(lease >= 0 && core_->lease_active(uint32_t(lease)), SS_E_INVALID,
            "ss_dg_enqueue_lease_wait: not an active lease");
#ifdef TS_DG_HIP
    (void)stream;  // UMA transport completes ring copies and map uploads before lease_layer returns.
#else
    // (the lease's ready event: the core records it at every lease of this id)
    ck(cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(core_->lease_ready(uint32_t(lease))), 0),
       "cudaStreamWaitEvent (lease)");
#endif
  }
  void release_layer(int lease, void* stream) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_release_layer: between tokens only");
    require(lease >= 0, SS_E_INVALID, "ss_dg_release_layer: not an active lease");
    lease_call([&] { core_->release_layer(uint32_t(lease), stream); });
  }

  uint32_t residency(ss_dg_unit* out, uint32_t cap, bool seed, uint64_t* counts_out) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_residency: between tokens only");
    std::vector<uint64_t> counts;
    const std::vector<uint32_t> keys =
        seed ? core_->seed_order_with_counts(counts_out ? &counts : nullptr) : core_->residency();
    const uint32_t n = uint32_t(std::min<size_t>(keys.size(), cap));
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t g = core_->gated_of(keys[i]);
      out[i] = ss_dg_unit{int32_t(g), int32_t(keys[i] - core_->key(g, 0))};
      if (counts_out) counts_out[i] = seed ? counts[i] : 0;
    }
    return uint32_t(keys.size());
  }

  void set_epoch_scale(uint32_t scale) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_set_epoch_scale: between tokens only");
    require(!poisoned_, SS_E_BACKEND, "ss_dg_set_epoch_scale: poisoned context");
    core_->set_epoch_scale(scale);
  }

  void set_sched(uint32_t wb_defer, uint32_t flush_ready) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_set_sched: between tokens only");
    require(!poisoned_, SS_E_BACKEND, "ss_dg_set_sched: poisoned context");
    require(wb_defer <= 1 && flush_ready <= 1, SS_E_INVALID, "ss_dg_set_sched: flags are 0 or 1");
    try {
      core_->set_wb_defer(wb_defer != 0);
      transport_->set_flush_ready(flush_ready != 0);
      o_.dg_wb_defer = wb_defer;
      o_.dg_flush_ready = flush_ready;
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }

  void set_clean_evict(uint32_t on) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_set_clean_evict: between tokens only");
    require(!poisoned_, SS_E_BACKEND, "ss_dg_set_clean_evict: poisoned context");
    require(on <= 1, SS_E_INVALID, "ss_dg_set_clean_evict: on is 0 or 1");
    try {
      core_->set_clean_evict(on != 0);
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }

  void set_pf_revert_unused(uint32_t on) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_set_pf_revert_unused: between tokens only");
    require(!poisoned_, SS_E_BACKEND, "ss_dg_set_pf_revert_unused: poisoned context");
    require(on <= 1, SS_E_INVALID, "ss_dg_set_pf_revert_unused: on is 0 or 1");
    try {
      core_->set_pf_revert(on != 0);
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }

  void set_policy(ss_policy policy) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_set_policy: between tokens only");
    require(!poisoned_, SS_E_BACKEND, "ss_dg_set_policy: poisoned context");
    require(!core_->ring_on(), SS_E_INVALID,
            "ss_dg_set_policy: a prefill ring is reserved (release every lease and call ss_dg_return_ring first)");
    require(!device_busy_ && dg_load_acquire(m_.done) == seq_ && dg_load_acquire(m_.began) == seq_,
            SS_E_BACKEND, "ss_dg_set_policy: device sequence desync");
    const auto state = svc_->wait_terminal(seq_, std::chrono::milliseconds(0));
    require(seq_ ? state == DgService::kServed : state == DgService::kIdle,
            SS_E_BACKEND, "ss_dg_set_policy: service does not have terminal ownership");
    core_->set_policy(uint32_t(policy));
    fold(false);  // publish the drain's counters without reporting a synthetic token to the hook
  }

  void reset_open() override {
    require(!core_->leased(), SS_E_INVALID, "reset: outstanding arena lease");
    require(!in_token_, SS_E_INVALID, "ss_dg_reset_open: between tokens only");
    require(!poisoned_, SS_E_BACKEND, "ss_dg_reset_open: poisoned context");
    require(!core_->ring_on(), SS_E_INVALID,
            "ss_dg_reset_open: a prefill ring is reserved (release every lease and call ss_dg_return_ring first)");
    // ss_end has returned service ownership; at open the service has not been given a token yet.
    try {
      require(!device_busy_ && dg_load_acquire(m_.done) == seq_ && dg_load_acquire(m_.began) == seq_,
              SS_E_BACKEND, "ss_dg_reset_open: device sequence desync");
      const auto state = svc_->wait_terminal(seq_, std::chrono::milliseconds(0));
      require(seq_ ? state == DgService::kServed : state == DgService::kIdle,
              SS_E_BACKEND, "ss_dg_reset_open: service does not have terminal ownership");
      core_->reset_open();
      arm_adapt();  // (dg_disk_queue_adapt: a fresh calibration; the pool is idle, every read drained)
      steps_.reset();
      core_->set_range_uploads(steps_.any_held());
      svc_->invalidate_timeline();
      std::fill(diag_.begin(), diag_.end(), LayerDiag{});
      timeline_valid_ = false;
      if (gts_h_) std::memset(gts_h_, 0, x_.gated.size() * 4 * sizeof(unsigned long long));
      // Incorporate quiescence counters before rebasing; never zero the core's lifetime counters.
      fold_ = core_->stats();
      std::copy(core_->layer_counts().begin(), core_->layer_counts().end(), fold_l_.begin());
      std::copy(fold_l_.begin(), fold_l_.end(), prev_l_.begin());
      fold_free_slots_ = core_->free_slots();
      fold_free_blocks_ = core_->free_blocks();
      fold_wb_outstanding_ = core_->wb_outstanding_bytes();
      fold_disk_units_ = core_->file_units();
      fold_backed_units_ = core_->backed_units();
      stats_reset();
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }

  void seed(int layer, const int32_t* units, int n) override {
    require(!in_token_, SS_E_INVALID, "ss_seed: between tokens only");
    require(!core_->ring_on(), SS_E_INVALID,
            "ss_seed: a prefill ring is reserved (release every lease and call ss_dg_return_ring first)");
    const int g = gated_index(layer);
    require(g >= 0, SS_E_INVALID, "ss_seed: layer " + std::to_string(layer) + " is not gated");
    require(n >= 0 && (n == 0 || units), SS_E_INVALID, "ss_seed: bad arguments");
    std::vector<uint32_t> keys;
    for (int i = 0; i < n; ++i) {
      require(units[i] >= 0 && uint32_t(units[i]) < core_->units(uint32_t(g)), SS_E_INVALID, "ss_seed: unit out of range");
      keys.push_back(core_->key(uint32_t(g), uint32_t(units[i])));
    }
    core_->seed(keys);
  }

  void keep(int g, const int32_t* ids, int n) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_keep: between tokens only");
    require(!core_->ring_on(), SS_E_INVALID,
            "ss_dg_keep: a prefill ring is reserved (release every lease and call ss_dg_return_ring first)");
    require(g >= 0 && uint32_t(g) < x_.gated.size(), SS_E_INVALID, "ss_dg_keep: gated layer out of range");
    require(n >= 0 && (n == 0 || ids), SS_E_INVALID, "ss_dg_keep: bad arguments");
    std::vector<uint32_t> k;
    for (int i = 0; i < n; ++i) {
      require(ids[i] >= 0 && uint32_t(ids[i]) < core_->units(uint32_t(g)), SS_E_INVALID, "ss_dg_keep: id out of range");
      k.push_back(core_->key(uint32_t(g), uint32_t(ids[i])));
    }
    steps_.keep(uint32_t(g), std::move(k));  // a plain keep: g is exported again
    core_->set_range_uploads(steps_.any_held());
  }

  void deferred(int enable) override {
    require_boundary();
    require(enable == 0 || enable == 1, SS_E_INVALID, "invalid deferred mode");
    core_->set_deferred(enable != 0);
  }
  void admit_stats(ts_dg_admit_stats* out) override {
    require_boundary();
    require(out, SS_E_INVALID, "null admission stats");
    *out = core_->admit_stats();
  }
  void commit_admit(const ts_dg_unit* ids, unsigned n) override {
    require_boundary();
    try {
      core_->commit_admit(ids, n, steps_.protect());
    } catch (...) {
      if (core_->poisoned()) poisoned_ = true;
      else fold(false);
      throw;
    }
    fold(false);
  }

  void set_matrix_callback(uint64_t bytes, ts_dg_matrix_callback callback, void* user,
                           std::vector<ts_dg_matrix_span> spans, unsigned early) override {
    if (early) bytes = dg_validate_spans(spans, early, x_.unit_bytes);
    const uint32_t effective_chunk =
        x_.landing_chunk ? x_.landing_chunk : (o_.dg_landing_chunk == 0xFFFFFFFFu ? 0u : (1u << 20));
    require(!in_token_ && (!callback || (x_.L && effective_chunk && transport_->pool &&
            bytes && bytes < x_.unit_bytes)), SS_E_INVALID, "matrix readiness needs chunked landings and a valid prefix");
    require(!device_busy_ && dg_load_acquire(m_.done) == seq_ && dg_load_acquire(m_.began) == seq_,
            SS_E_INVALID, "matrix readiness requires an idle context");
    const auto state = svc_->wait_terminal(seq_, std::chrono::milliseconds(0));
    require(seq_ ? state == DgService::kServed : state == DgService::kIdle, SS_E_INVALID,
            "matrix readiness requires terminal ownership");
    // A cut inside a part must not duplicate a direct sector or split
    // a stripe that must be verified as one piece.
    auto check_cut = [&](uint64_t offset) {
      if (!offset) return;
      for (int layer : x_.gated) {
        const auto& l = d_.layers[size_t(layer)];
        uint64_t cut = offset;
        for (const auto& p : l.parts) {
          if (cut == p.bytes) break;
          if (cut < p.bytes) {
            const auto& f = *files_[size_t(p.source)];
            const auto al = f.alignment(d_.sources[size_t(p.source)].align);
            require(!f.verify_grid() && (!f.direct() || ((p.offset + cut) % al == 0 &&
                    (l.n_units == 1 || p.stride % al == 0))), SS_E_INVALID,
                    "matrix prefix must respect direct I/O and verified part boundaries");
            break;
          }
          cut -= p.bytes;
        }
      }
    };
    if (early) {
      for (auto s : spans) check_cut(s.offset);
    } else if (callback) check_cut(bytes);
    matrix_spans = std::move(spans);
    gate_up_bytes = bytes;
    matrix_callback = callback;
    matrix_user = user;
    if (x_.L && !x_.landing_chunk && transport_ && transport_->pool) {
      if (callback) transport_->landing_steps = make_landing_steps(effective_chunk);
      else transport_->landing_steps = nullptr;
    }
  }
  void prune_landings(int g, const int32_t* keep, int n) override {
    require_boundary();
    require(n >= 0 && (!n || keep), SS_E_INVALID, "prune: invalid list");
    std::vector<uint32_t> ids;
    for (int i = 0; i < n; ++i) ids.push_back(uint32_t(keep[i]));
    core_->prune_predictions(uint32_t(g), ids.data(), uint32_t(n));
  }

  void borrow_arena_tail(uint64_t minimum, void** ptr, uint64_t* bytes, uint32_t* slots) override {
    require_boundary();
    require(!steps_.any_held(), SS_E_INVALID, "borrow: held layers");
    ss_dg_device_view view{};
    device_view(&view);
    try {
      const auto cut = core_->borrow_arena_tail(minimum);
      *slots = x_.persistent_slots - cut;
      *bytes = *slots * view.parts[0].stride;
      *ptr = at(view.parts[0].base, cut * view.parts[0].stride);
    } catch (...) {
      if (core_->poisoned()) poisoned_ = true;
      throw;
    }
  }

  void return_arena_tail() override {
    require_boundary();
    require(!steps_.any_held(), SS_E_INVALID, "return: held layers");
    core_->return_arena_tail();
#ifdef TS_DG_HIP
    transport_->payload_written();
#endif
  }

  void prefetch_landings(int g, const int32_t* ids, int n) override {
    require_boundary();
    core_->prefetch_landings(g, ids, n);
  }

  void require_boundary() {
    require(!in_token_, SS_E_INVALID, "DG boundary: between tokens only");
    require(!poisoned_, SS_E_BACKEND, "DG boundary: poisoned context");
    require(!device_busy_ && dg_load_acquire(m_.done) == seq_ && dg_load_acquire(m_.began) == seq_, SS_E_BACKEND,
            "DG boundary: device sequence desync");
    const auto state = svc_->wait_terminal(seq_, std::chrono::milliseconds(0));
    require(seq_ ? state == DgService::kServed : state == DgService::kIdle, SS_E_BACKEND,
            "DG boundary: service does not have terminal ownership");
  }

  void make_resident(int g, const int32_t* ids, int n) override {
    make_resident_weighted(g, ids, nullptr, n);
  }

  void make_resident_weighted(int g, const int32_t* ids, const uint32_t* weights, int n) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_make_resident: between tokens only");
    require(!core_->ring_on(), SS_E_INVALID,
            "ss_dg_make_resident: a prefill ring is reserved (release every lease and call ss_dg_return_ring first)");
    require(!poisoned_, SS_E_BACKEND, "ss_dg_make_resident: poisoned context");
    require(g >= 0 && uint32_t(g) < x_.gated.size(), SS_E_INVALID, "ss_dg_make_resident: gated layer out of range");
    require(n >= 0 && (n == 0 || ids), SS_E_INVALID, "ss_dg_make_resident: bad arguments");
    std::vector<uint32_t> units, keys, wvec;
    if (weights && n > 0) wvec.reserve(size_t(n));
    std::vector<uint8_t> seen(core_->units(uint32_t(g)), 0);
    for (int i = 0; i < n; ++i) {
      require(ids[i] >= 0 && uint32_t(ids[i]) < core_->units(uint32_t(g)), SS_E_INVALID,
              "ss_dg_make_resident: id out of range");
      require(!seen[size_t(ids[i])], SS_E_INVALID, "ss_dg_make_resident: duplicate id " + std::to_string(ids[i]));
      seen[size_t(ids[i])] = 1;
      units.push_back(uint32_t(ids[i]));
      keys.push_back(core_->key(uint32_t(g), uint32_t(ids[i])));
      if (weights) wvec.push_back(weights[i]);
    }
    // the same state rules as ss_dg_set_policy / ss_dg_reset_open: the device and the service handed the core back
    require(!device_busy_ && dg_load_acquire(m_.done) == seq_ && dg_load_acquire(m_.began) == seq_, SS_E_BACKEND,
            "ss_dg_make_resident: device sequence desync");
    const auto state = svc_->wait_terminal(seq_, std::chrono::milliseconds(0));
    require(seq_ ? state == DgService::kServed : state == DgService::kIdle, SS_E_BACKEND,
            "ss_dg_make_resident: service does not have terminal ownership");
    if (n == 0) {  // nothing to make resident: the release (as ss_dg_keep(c, g, NULL, 0))
      steps_.keep(uint32_t(g), {});
      core_->set_range_uploads(steps_.any_held());
      return;
    }
    // every keep is protected during the call, g's current one included: a failed call leaves it, and its units, as
    // they were
    try {
      core_->make_resident(uint32_t(g), units, steps_.protect(), weights ? &wvec : nullptr);  // a capacity refusal changes nothing
    } catch (...) {
      // a read failure (SS_E_IO) leaves the cache consistent (the units moved so far stay); a device failure leaves
      // the core poisoned: so is the context
      if (core_->poisoned()) poisoned_ = true;
      else fold(false);
      throw;
    }
    steps_.hold(uint32_t(g), std::move(keys));
    core_->set_range_uploads(steps_.any_held());
    fold(false);  // publish the resident counters without reporting a token to the hook
  }

  // ss_dg_round: the state rules of ss_dg_make_resident; every keep (ss_dg_keep, held sets) is protected.
  void round(const DgRoundIn& in) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_round: between tokens only");
    require(!poisoned_, SS_E_BACKEND, "ss_dg_round: poisoned context");
    require(!device_busy_ && dg_load_acquire(m_.done) == seq_ && dg_load_acquire(m_.began) == seq_, SS_E_BACKEND,
            "ss_dg_round: device sequence desync");
    const auto state = svc_->wait_terminal(seq_, std::chrono::milliseconds(0));
    require(seq_ ? state == DgService::kServed : state == DgService::kIdle, SS_E_BACKEND,
            "ss_dg_round: service does not have terminal ownership");
    try {
      core_->round(in, steps_.protect());
    } catch (...) {
      // a read failure (SS_E_IO) leaves the cache consistent; a device failure leaves the core poisoned: so is the
      // context
      if (core_->poisoned()) poisoned_ = true;
      else fold(false);
      throw;
    }
    fold(false);  // publish the round counters without reporting a token to the hook
  }
  const DgRoundOut& last_round() const override { return core_->last_round(); }
  void round_cancel() override { core_->cancel_round(); }
  void round_seed_counts(const ss_dg_unit* units, const float* counts, uint32_t n) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_round_seed_counts: between tokens only");
    require(!poisoned_, SS_E_BACKEND, "ss_dg_round_seed_counts: poisoned context");
    std::vector<uint32_t> keys;
    std::vector<float> c;
    for (uint32_t i = 0; i < n; ++i) {
      const int g = units[i].gated;
      require(g >= 0 && uint32_t(g) < x_.gated.size(), SS_E_INVALID, "ss_dg_round_seed_counts: gated layer out of range");
      require(units[i].unit >= 0 && uint32_t(units[i].unit) < core_->units(uint32_t(g)), SS_E_INVALID,
              "ss_dg_round_seed_counts: unit out of range");
      keys.push_back(core_->key(uint32_t(g), uint32_t(units[i].unit)));
      c.push_back(counts[i]);
    }
    core_->seed_round_counts(keys, c);
  }

  void check_unit(int layer, int unit) override {
    require(!in_token_, SS_E_INVALID, "ss_check_unit: between tokens in device-gated mode");
    const int g = gated_index(layer);
    require(g >= 0, SS_E_INVALID, "ss_check_unit: layer " + std::to_string(layer) + " is not gated");
    require(unit >= 0 && uint32_t(unit) < core_->units(uint32_t(g)), SS_E_INVALID, "ss_check_unit: unit out of range");
    core_->drain();
    const uint32_t k = core_->key(uint32_t(g), uint32_t(unit));
    std::vector<char> got(size_t(x_.unit_bytes));
    if (core_->home(k) == DgCore::Home::File) {  // three-tier: its only copy is the file
      core_->check();
      return;
    }
    if (core_->home(k) == DgCore::Home::Landed) {  // landings (drained: landed): its landing block holds the bytes
      std::vector<char> expected(size_t(x_.unit_bytes));
      read_unit(layer, unit, expected.data(), false, nullptr);
      require(std::memcmp(blocks_[size_t(core_->landing_block_of(k))], expected.data(), expected.size()) == 0,
              SS_E_HASH, "check_unit: the landed copy of (" + std::to_string(layer) + ", " + std::to_string(unit) +
                             ") differs from the source");
      core_->check();
      return;
    }
    if (core_->backed(k)) {  // a clean copy: its block must hold the bytes too
      std::vector<char> expected(size_t(x_.unit_bytes));
      read_unit(layer, unit, expected.data(), false, nullptr);
      require(std::memcmp(blocks_[size_t(core_->block_of(k))], expected.data(), expected.size()) == 0, SS_E_HASH,
              "check_unit: the clean copy of (" + std::to_string(layer) + ", " + std::to_string(unit) +
                  ") differs from the source");
    }
    if (core_->slot_of(k) >= 0 &&
        (core_->home(k) == DgCore::Home::Device || core_->home(k) == DgCore::Home::Evicting)) {
      for (size_t p = 0; p < x_.part_bytes.size(); ++p)
#ifdef TS_DG_HIP
        std::memcpy(got.data() + x_.part_offset[p], transport_->payload(core_->slot_of(k), uint32_t(p)),
                    size_t(x_.part_bytes[p]));
#else
        ck(cudaMemcpy(got.data() + x_.part_offset[p], at(arena_[p], uint64_t(core_->slot_of(k)) * x_.part_bytes[p]),
                      size_t(x_.part_bytes[p]), cudaMemcpyDeviceToHost),
           "cudaMemcpy (check)");
#endif
    } else {
      std::memcpy(got.data(), blocks_[size_t(core_->block_of(k))], got.size());
    }
    std::vector<char> expected(size_t(x_.unit_bytes));
    read_unit(layer, unit, expected.data(), false, nullptr);
    require(std::memcmp(got.data(), expected.data(), got.size()) == 0, SS_E_HASH,
            "check_unit: the bytes of (" + std::to_string(layer) + ", " + std::to_string(unit) +
                ") differ from the source");
    core_->check();
  }

  void device_view(ss_dg_device_view* v) const override {
    std::memset(v, 0, sizeof *v);
    v->struct_size = uint32_t(sizeof *v);
    v->protocol = SS_DG_PROTOCOL;
    v->n_gated = uint32_t(x_.gated.size());
    v->n_parts = uint32_t(x_.part_bytes.size());
    v->guard_slot = x_.guard_slot;
    v->slots = x_.slots;
    v->slot_of = slot_of_;
    v->tier_of = dev_.tier_of;
    v->file_misses = dev_.file_misses;
    v->total_misses = dev_.total_misses;
#ifdef TS_DG_HIP
    v->arena_write_gen = transport_->generation;
#endif
    v->unit_base = dev_.unit_base;
    v->abort = dev_.abort;
#ifdef TS_DG_HIP
    const auto& device_arena = gpu_arena_;
#else
    const auto& device_arena = arena_;
#endif
    for (size_t p = 0; p < x_.part_bytes.size(); ++p) v->parts[p] = {device_arena[p], x_.part_bytes[p], x_.part_bytes[p]};
    v->absent_err = dev_.absent_err;
  }

  void enqueue_begin(void* s) override {
    require(s != nullptr, SS_E_INVALID, "ss_dg_enqueue_begin: null stream");
    ck_launch(dgk::launch_begin(dev_, s), "begin kernel");
  }
  void enqueue_export(int g, const int32_t* ids, int n, int n_pred, void* s) override {
    require(s && ids, SS_E_INVALID, "ss_dg_enqueue_export: null argument");
    check_g(g, "ss_dg_enqueue_export");
    require(n >= 1 && uint32_t(n) <= x_.B, SS_E_INVALID,
            "ss_dg_enqueue_export: n must be 1..dg_max_ids (" + std::to_string(x_.B) + ")");
    require(n_pred >= 0 && n_pred <= int(kDgMaxIds), SS_E_INVALID, "ss_dg_enqueue_export: n_pred must be 0..256");
    require(n_pred == 0 || uint32_t(g) + 1 < x_.gated.size(), SS_E_INVALID,
            "ss_dg_enqueue_export: the last gated layer cannot promise a prediction");
    ck_launch(dgk::launch_export(dev_, uint32_t(g), ids, uint32_t(n), uint32_t(n_pred), s), "export kernel");
  }
  void enqueue_predict(int g, const int32_t* ids, int n, void* s) override {
    require(s && ids, SS_E_INVALID, "ss_dg_enqueue_predict: null argument");
    check_g(g, "ss_dg_enqueue_predict");
    require(uint32_t(g) + 1 < x_.gated.size(), SS_E_INVALID, "ss_dg_enqueue_predict: the last gated layer has no next");
    require(n >= 1 && n <= int(kDgMaxIds), SS_E_INVALID, "ss_dg_enqueue_predict: n must be 1..256");
    ck_launch(dgk::launch_predict(dev_, uint32_t(g), ids, uint32_t(n), s), "predict kernel");
  }
  void enqueue_wait(int g, void* s) override {
    require(s != nullptr, SS_E_INVALID, "ss_dg_enqueue_wait: null stream");
    check_g(g, "ss_dg_enqueue_wait");
    ck_launch(dgk::launch_wait(dev_, uint32_t(g), s), "wait kernel");
  }
  void enqueue_end(void* s) override {
    require(s != nullptr, SS_E_INVALID, "ss_dg_enqueue_end: null stream");
    ck_launch(dgk::launch_end(dev_, s), "end kernel");
  }
  void enqueue_export_part(int g, int part, const int32_t* ids, int n, void* s) override {
    require(s && ids, SS_E_INVALID, "ss_dg_enqueue_export_part: null argument");
    check_g(g, "ss_dg_enqueue_export_part");
    require(part >= 0 && uint32_t(part) < kDgMaxParts, SS_E_INVALID, "ss_dg_enqueue_export_part: part outside 0..31");
    require(n >= 1 && uint32_t(n) <= x_.B, SS_E_INVALID,
            "ss_dg_enqueue_export_part: n must be 1..dg_max_ids (" + std::to_string(x_.B) + ")");
    ck_launch(dgk::launch_export_part(dev_, uint32_t(g), uint32_t(part), ids, uint32_t(n), s), "part export kernel");
  }
  void enqueue_wait_part(int g, int part, void* s) override {
    require(s != nullptr, SS_E_INVALID, "ss_dg_enqueue_wait_part: null stream");
    check_g(g, "ss_dg_enqueue_wait_part");
    require(part >= 0 && uint32_t(part) < kDgMaxParts, SS_E_INVALID, "ss_dg_enqueue_wait_part: part outside 0..31");
    ck_launch(dgk::launch_wait_part(dev_, uint32_t(part), s), "part wait kernel");
  }
  void enqueue_end_layer(void* s) override {
    require(s != nullptr, SS_E_INVALID, "ss_dg_enqueue_end_layer: null stream");
    ck_launch(dgk::launch_end_layer(dev_, s), "layer end kernel");
  }

  void winpf_set(const DgWinpf& w) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_winpf_set: between tokens only");
    core_->set_winpf(w);
  }
  void landing_hint(uint32_t target, const uint32_t* ids, uint32_t n) override {
    require(in_token_, SS_E_INVALID, "ss_dg_landing_hint: requires an active gated token");
    svc_->landing_hint(target, ids, n);
  }
  void window_hint(const int32_t* symbols, const float* weights, uint32_t rows) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_window_hint: between tokens only (after ss_end, before ss_begin)");
    require(!core_->ring_on(), SS_E_INVALID,
            "ss_dg_window_hint: a prefill ring is reserved (release every lease and call ss_dg_return_ring first)");
    for (uint32_t r = 0; weights && r < rows; ++r)
      require(weights[r] >= 0.0f && weights[r] <= 1.0f, SS_E_INVALID, "ss_dg_window_hint: weights must be in [0, 1]");
    require(core_->hinted_rows() + rows <= kDgMaxIds, SS_E_INVALID,
            "ss_dg_window_hint: more than 64 rows hinted for one window");
    core_->window_hint(symbols, weights, rows);
  }
  void set_budgets(uint32_t spare, uint32_t per_layer, uint32_t per_token) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_set_budgets: between tokens only");
    require(spare <= x_.D, SS_E_INVALID,
            "ss_dg_set_budgets: spare_target " + std::to_string(spare) + " above the billed spares (" +
                std::to_string(x_.D) + ")");
    core_->set_spare_target(spare);
    core_->set_prefetch_budget(per_layer, per_token);
  }

  void test_mutate(int m) override {
    hooks("test_mutate");
    require(!in_token_, SS_E_INVALID, "test_mutate: between tokens");
    core_->set_mutation(m);
  }
  void test_pressure(uint32_t f, uint32_t r) override {
    hooks("test_pressure");
    require(!in_token_, SS_E_INVALID, "test_pressure: between tokens");
    core_->set_pressure(f, r);
  }
  uint32_t test_coming() override {
    hooks("test_coming");
    require(!in_token_, SS_E_INVALID, "test_coming: between tokens");
    return core_->coming();
  }
  void test_check() override {
    hooks("test_check");
    require(!in_token_, SS_E_INVALID, "test_check: between tokens");
    core_->check();
  }
  void test_gate(int stream, void* ev) override {
    hooks("test_gate");
    require(!in_token_ && (stream == 0 || stream == 1), SS_E_INVALID, "test_gate: between tokens, stream 0 or 1");
    transport_->gate(stream == 0 ? DgTransport::kDem : DgTransport::kPf, ev);
  }
  void test_flags(uint32_t f) override {
    hooks("test_flags");
    dev_.test_flags = f & dgk::kSkipWait;
    skip_edge_ = (f & 2u) != 0;
  }
  void test_stop_service() override {
    hooks("test_stop_service");
    svc_->stop_join();
  }
  // Test-only hooks act only on a context opened with dg_test_hooks = 1 (design rev 3.4 §11.5).
  void hooks(const char* what) const {
    require(o_.dg_test_hooks != 0, SS_E_INVALID, std::string(what) + ": open the context with dg_test_hooks = 1");
  }

  void stats(ss_dg_stats* out) const override {
    const DgStats a = diff(fold_, base_);
    std::memset(out, 0, sizeof *out);
    out->struct_size = uint32_t(sizeof *out);
    out->tokens = a.tokens;
    out->lookups = a.lookups;
    out->misses = a.misses;
    out->covered = a.covered;
    out->fetched = a.fetched;
    out->prefetched = a.prefetched;
    out->prefetch_used = a.prefetch_used;
    out->pred_invalid = a.pred_invalid;
    out->resurrected = a.resurrected;
    out->bank_serves = a.bank_serves;
    out->collected_mid = a.collected_mid;
    out->evicted = a.evicted;
    out->evict_short = a.evict_short;
    out->writebacks_done = a.writebacks_done;
    out->stalled = a.stalled;
    out->free_slots = fold_free_slots_;
    out->blocks = x_.blocks;
    out->slots = x_.slots;
    out->predicted = a.predicted;
    out->predicted_true = a.predicted_true;
    out->miss_layers = a.miss_layers;
    out->covered_waits = a.covered_waits;
    out->wb_deferred = a.wb_deferred;
    out->wb_cancelled = a.wb_cancelled;
    out->wb_forced = a.wb_forced;
    out->wb_boundary_flushed = a.wb_boundary_flushed;
    out->expert_d2h_bytes = a.expert_d2h_bytes;
    out->wb_issued_bytes = a.wb_issued_bytes;
    out->wb_completed_bytes = a.wb_completed_bytes;
    out->wb_cancelled_bytes = a.wb_cancelled_bytes;
    out->wb_boundary_flushed_bytes = a.wb_boundary_flushed_bytes;
    out->wb_forced_wait_ns = a.wb_forced_wait_ns;
    out->winpf_hints = a.winpf_hints;
    out->winpf_hint_rows = a.winpf_hint_rows;
    out->prior_issued = a.prior_issued;
    out->prior_used = a.prior_used;
    out->prior_late = a.prior_late;
    out->prior_reverted = a.prior_reverted;
    out->l1_candidates = a.l1_candidates;
    out->l1_issued = a.l1_issued;
    out->l1_used = a.l1_used;
    out->l1_late = a.l1_late;
    out->l1_reverted = a.l1_reverted;
    out->l1_priced_out = a.l1_priced_out;
    out->l1_skipped_ahead = a.l1_skipped_ahead;
    out->prior_budget_stops = a.prior_budget_stops;
    out->score_fallbacks = a.score_fallbacks;
    out->scored_victims = a.scored_victims;
    out->score_layers = a.score_layers;
    out->score_candidates = a.score_candidates;
    out->score_saturated = a.score_saturated;
    out->score_ns = a.score_ns;
    out->score_deferred = a.score_deferred;
    out->score_last_ns = a.score_last_ns;
    out->lm_tokens = a.lm_tokens;
    out->lm_parts = a.lm_parts;
    out->lm_mid_evictions = a.lm_mid_evictions;
    out->lm_early_admits = a.lm_early_admits;
    out->wb_outstanding_bytes = fold_wb_outstanding_;
    out->disk_reads = a.disk_reads;
    out->disk_read_bytes = a.disk_read_bytes;
    out->disk_read_ns = a.disk_read_ns;
    out->disk_wait_ns = a.disk_wait_ns;
    out->disk_overlapped = a.disk_overlapped;
    out->disk_max_in_flight = a.disk_max_in_flight;
    out->disk_carried = a.disk_carried;
    out->disk_carried_bytes = a.disk_carried_bytes;
    out->disk_stage_waits = a.disk_stage_waits;
    out->cold_bypass = a.cold_bypass;
    out->ram_promotions = a.ram_promotions;
    out->hot_protected_skips = a.hot_protected_skips;
    out->disk_drops = a.disk_drops;
    out->disk_discards = a.disk_discards;
    out->inclusive_kept = a.inclusive_kept;
    out->inclusive_drops = a.inclusive_drops;
    out->disk_units = fold_disk_units_;
    out->backed_units = fold_backed_units_;
    out->free_host_blocks = fold_free_blocks_;
    out->resident_units = a.resident_units;
    out->resident_evicted = a.resident_evicted;
    out->resident_bytes = a.resident_bytes;
    out->resident_ns = a.resident_ns;
    out->round_count = a.round_count;
    out->round_units = a.round_units;
    out->round_bytes = a.round_bytes;
    out->round_ns = a.round_ns;
    out->round_cancelled = a.round_cancelled;
    out->clean_drops = a.clean_drops;
    out->clean_drop_bytes = a.clean_drop_bytes;
    out->mkres_file_reads = a.mkres_file_reads;
    out->mkres_file_bytes = a.mkres_file_bytes;
    out->mkres_read_ns = a.mkres_read_ns;
    out->mkres_h2d_bytes = a.mkres_h2d_bytes;
    out->mkres_wb_bytes = a.mkres_wb_bytes;
    out->pf_reverted = a.pf_reverted;
    out->pf_revert_bytes = a.pf_revert_bytes;
    out->pred_skipped_ahead = a.pred_skipped_ahead;
    out->pf_strict_refused = a.pf_strict_refused;
    out->pred_shadow_file_predicted = a.pred_shadow_file_predicted;
    out->pred_shadow_file_demanded = a.pred_shadow_file_demanded;
    out->pred_shadow_file_hit = a.pred_shadow_file_hit;
    out->pred_shadow_file_predicted_bytes = a.pred_shadow_file_predicted_bytes;
    out->pred_shadow_file_demanded_bytes = a.pred_shadow_file_demanded_bytes;
    out->pred_shadow_file_hit_bytes = a.pred_shadow_file_hit_bytes;
    out->landing_issued = a.landing_issued;
    out->landing_promoted = a.landing_promoted;
    out->landing_late = a.landing_late;
    out->landing_wait_ns = a.landing_wait_ns;
    out->landing_expired = a.landing_expired;
    out->landing_dropped_full = a.landing_dropped_full;
    out->landing_read_bytes = a.landing_read_bytes;
    out->landing_cancelled = a.landing_cancelled;
    out->landing_expired_layer = a.landing_expired_layer;
    out->landing_skipped_passed = a.landing_skipped_passed;
    out->landing_yields = a.landing_yields;
    out->landing_aborted_bytes = a.landing_aborted_bytes;
    out->landing_pruned = a.landing_pruned;
    out->landing_aborted_chunks = a.landing_aborted_chunks;
    out->bank_kept = a.bank_kept;
    out->cuda_module_loading = module_loading_;  // (a property of the open: never reset)
    out->disk_queue_resolved = x_.disk_queue;  // (properties of the open: SS_DG_DISK_QUEUE_AUTO resolved, dg_layout)
    out->disk_depth_adapt = adapt_;  // dg_disk_queue_adapt (since open / reset_open)
    out->disk_depth_active = x_.disk_tier ? x_.disk_queue : 0;
    if (adapt_ == 1)
      transport_->pool->adapt([&](const DgDepthCtl* c) {
        out->disk_depth_active = c->depth();
        out->disk_depth_changes = c->changes;
        out->disk_depth_calibrations = c->calibrations;
      });
    out->disk_locations = x_.disk_locations;
    out->lease_reserves = a.lease_reserves;
    out->lease_reserve_evicted = a.lease_reserve_evicted;
    out->lease_returns = a.lease_returns;
    out->lease_ring_slots = fold_ring_slots_;
    out->leases = a.leases;
    out->lease_units = a.lease_units;
    out->lease_resident = a.lease_resident;
    out->lease_ring_hits = a.lease_ring_hits;
    out->lease_ring_misses = a.lease_ring_misses;
    out->lease_bytes = a.lease_bytes;
    out->lease_disk_reads = a.lease_disk_reads;
    out->lease_disk_bytes = a.lease_disk_bytes;
    out->lease_ring_waits = a.lease_ring_waits;
    out->lease_return_wait_ns = a.lease_return_wait_ns;
    out->lease_ns = a.lease_ns;
    // the device's wait timeouts since open, live (a timed-out token is never folded: it poisons the context)
    out->device_timeouts = m_.err_count ? dg_load_acquire(m_.err_count) : 0;
  }
  void layer_stats(int layer, ss_layer_stats* out) const override {
    require(layer >= 0 && size_t(layer) < d_.layers.size(), SS_E_INVALID, "ss_stats_layer: layer out of range");
    *out = ss_layer_stats{};
    const int g = gated_index(layer);
    if (g >= 0) *out = to_layer(fold_l_[size_t(g)], base_l_[size_t(g)]);
  }
  ss_layer_stats total() const override {
    ss_layer_stats t{};
    for (size_t g = 0; g < fold_l_.size(); ++g) add(t, to_layer(fold_l_[g], base_l_[g]));
    return t;
  }
  ss_exclusive_stats exclusive_stats() const override {
    const DgStats& a = fold_;  // since open: the exclusive counters are never reset (ss.h)
    ss_exclusive_stats x{};
    x.struct_size = uint32_t(sizeof x);
    x.writebacks = dg_exclusive_writebacks(a);  // evictions that copied (not cancelled, not dropped)
    x.writeback_bytes = a.wb_issued_bytes;      // the bytes copied (a resurrected partial one: its sent parts)
    x.promoted = a.fetched - a.bank_serves + a.prefetched;  // copies into persistent slots
    x.free_blocks = fold_free_blocks_;
    x.min_free_blocks = min_free_blocks_;
    return x;
  }
  void stats_reset() override {
    require(!in_token_, SS_E_INVALID, "ss_stats_reset: inside a gated token (nothing changed)");
    base_ = fold_;
    std::copy(fold_l_.begin(), fold_l_.end(), base_l_.begin());
    publish();  // the exclusive counters and the minimum free blocks are not reset
  }
  void set_hook(ss_stats_hook h, void* user) override {
    hook_ = h;
    hook_user_ = user;
  }
  Json stats_json() const override {
    return format(diff(fold_, base_), fold_, layers_now(), fold_free_slots_, fold_free_blocks_, min_free_blocks_);
  }
  bool snapshot(ss_layer_stats* total, ss_snapshot_info* info) const override {
    snap_armed_.store(true, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (snap_.seq == 0) return false;
    ss_layer_stats t{};
    for (const ss_layer_stats& l : snap_.layers) add(t, l);
    if (total) *total = t;
    if (info) {
      *info = ss_snapshot_info{};
      info->struct_size = uint32_t(sizeof *info);
      info->sequence = snap_.seq;
      info->forwards = snap_.s.tokens;
      if (o_.backend == SS_BACKEND_HIP) return true;
      info->flags = SS_SNAPSHOT_EXCLUSIVE;
      info->exclusive_writebacks = dg_exclusive_writebacks(snap_.life);
      info->exclusive_writeback_bytes = snap_.life.wb_issued_bytes;
      info->exclusive_promoted = snap_.life.fetched - snap_.life.bank_serves + snap_.life.prefetched;
      info->exclusive_free_blocks = snap_.free_blocks;
      info->exclusive_min_free_blocks = snap_.min_free_blocks;
      info->exclusive_blocks = x_.blocks;
    }
    return true;
  }
  bool snapshot_json(Json* out) const override {
    snap_armed_.store(true, std::memory_order_relaxed);
    Published p;
    {
      std::lock_guard<std::mutex> lk(snap_mu_);
      if (snap_.seq == 0) return false;
      p = snap_;
    }
    *out = format(p.s, p.life, p.layers, p.free_slots, p.free_blocks, p.min_free_blocks);
    return true;
  }
  void boundary_timeline(ss_dg_boundary_timeline* out) const override {
    require(!in_token_, SS_E_INVALID, "ss_dg_boundary_timeline: between tokens only");
    require(o_.dg_diag, SS_E_INVALID, "ss_dg_boundary_timeline: open with dg_diag = 1");
    require(core_->boundary_times().boundaries > 0, SS_E_INVALID, "ss_dg_boundary_timeline: no token completed yet");
    const DgBoundaryTimes& b = core_->boundary_times();
    std::memset(out, 0, sizeof *out);
    out->struct_size = uint32_t(sizeof *out);
    out->writebacks = b.writebacks;
    out->sync_us = b.sync_us;
    out->select_us = b.select_us;
    out->upload_us = b.upload_us;
    out->issue_us = b.issue_us;
  }
  // The device's error word as text (empty while it holds none).
  std::string device_error() const {
    return dg_device_error(dg_load_acquire(m_.err_code), dg_load_acquire(m_.err_aux), layer_token_);
  }
  // dg_diag, a failed ss_end: the failed token's host timeline (the service published it; it is stopped or done)
  // stays readable through ss_dg_timeline; its device measurements are not collected (-1).
  void failed_timeline() {
    if (!o_.dg_diag) return;
    std::fill(diag_.begin(), diag_.end(), LayerDiag{});
    timeline_valid_ = true;
  }

  void capture_bind(ss_dg_capture_sink* sink, void* user) override {
    require(!in_token_, SS_E_INVALID, "ss_dg_capture_bind: between tokens only");
    (void)user;
    core_->capture_bind(sink);
  }
  void timeline(int g, ss_dg_layer_timeline* out) const override {
    require(!in_token_, SS_E_INVALID, "ss_dg_timeline: between tokens only");
    require(o_.dg_diag, SS_E_INVALID, "ss_dg_timeline: open with dg_diag = 1");
    check_g(g, "ss_dg_timeline");
    require(timeline_valid_, SS_E_INVALID, "ss_dg_timeline: no token completed since reset");
    const auto& tl = svc_->timeline();
    require(size_t(g) < tl.size(), SS_E_INVALID, "ss_dg_timeline: no token completed yet");
    const DgLayerTimeline& t = tl[size_t(g)];
    std::memset(out, 0, sizeof *out);
    out->struct_size = uint32_t(sizeof *out);
    out->layer = uint32_t(x_.gated[size_t(g)]);
    out->seen_us = t.seen_us;
    out->demand_us = t.demand_us;
    out->pred_wait_us = t.pred_wait_us;
    out->prefetch_us = t.prefetch_us;
    out->serve_us = t.serve_us;
    out->ids = t.ids;
    out->misses = t.misses;
    out->covered = t.covered;
    out->fetched = t.fetched;
    out->prefetched = t.prefetched;
    const LayerDiag d = size_t(g) < diag_.size() ? diag_[size_t(g)] : LayerDiag{};
    out->dma_ms = d.dma_ms;
    out->gpu_wait_us = d.gpu_wait_us;
    out->gpu_export_ready_us = d.gpu_export_ready_us;
    out->wb_left_ms = d.wb_left_ms;
    out->dma_first_ms = d.dma_first_ms;
    out->predicted_true = t.predicted_true;
    out->covered_waits = t.covered_waits;
  }

 private:

  // ---- stats: the engine-owned folded copy ----
  struct Published {
    uint64_t seq = 0;
    DgStats s;                           // since open or the last ss_stats_reset
    DgStats life;                        // since open (the exclusive counters are never reset)
    std::vector<ss_layer_stats> layers;  // per descriptor layer, since open or the last reset
    uint32_t free_slots = 0, free_blocks = 0, min_free_blocks = 0;
  };
  static DgStats diff(const DgStats& a, const DgStats& b) {
    DgStats d;
    d.tokens = a.tokens - b.tokens;
    d.lookups = a.lookups - b.lookups;
    d.misses = a.misses - b.misses;
    d.covered = a.covered - b.covered;
    d.fetched = a.fetched - b.fetched;
    d.prefetched = a.prefetched - b.prefetched;
    d.prefetch_used = a.prefetch_used - b.prefetch_used;
    d.resurrected = a.resurrected - b.resurrected;
    d.bank_serves = a.bank_serves - b.bank_serves;
    d.collected_mid = a.collected_mid - b.collected_mid;
    d.evicted = a.evicted - b.evicted;
    d.evict_short = a.evict_short - b.evict_short;
    d.writebacks_done = a.writebacks_done - b.writebacks_done;
    d.covered_waits = a.covered_waits - b.covered_waits;
    d.predicted = a.predicted - b.predicted;
    d.predicted_true = a.predicted_true - b.predicted_true;
    d.miss_layers = a.miss_layers - b.miss_layers;
    d.stalled = a.stalled - b.stalled;
    d.pred_invalid = a.pred_invalid - b.pred_invalid;
    d.wb_deferred = a.wb_deferred - b.wb_deferred;
    d.wb_cancelled = a.wb_cancelled - b.wb_cancelled;
    d.wb_forced = a.wb_forced - b.wb_forced;
    d.wb_boundary_flushed = a.wb_boundary_flushed - b.wb_boundary_flushed;
    d.expert_d2h_bytes = a.expert_d2h_bytes - b.expert_d2h_bytes;
    d.wb_issued_bytes = a.wb_issued_bytes - b.wb_issued_bytes;
    d.wb_completed_bytes = a.wb_completed_bytes - b.wb_completed_bytes;
    d.wb_cancelled_bytes = a.wb_cancelled_bytes - b.wb_cancelled_bytes;
    d.wb_boundary_flushed_bytes = a.wb_boundary_flushed_bytes - b.wb_boundary_flushed_bytes;
    d.wb_forced_wait_ns = a.wb_forced_wait_ns - b.wb_forced_wait_ns;
    d.disk_reads = a.disk_reads - b.disk_reads;
    d.disk_read_bytes = a.disk_read_bytes - b.disk_read_bytes;
    d.disk_read_ns = a.disk_read_ns - b.disk_read_ns;
    d.disk_wait_ns = a.disk_wait_ns - b.disk_wait_ns;
    d.disk_overlapped = a.disk_overlapped - b.disk_overlapped;
    d.disk_carried = a.disk_carried - b.disk_carried;
    d.disk_carried_bytes = a.disk_carried_bytes - b.disk_carried_bytes;
    d.disk_max_in_flight = a.disk_max_in_flight;  // a gauge
    d.disk_stage_waits = a.disk_stage_waits - b.disk_stage_waits;
    d.cold_bypass = a.cold_bypass - b.cold_bypass;
    d.ram_promotions = a.ram_promotions - b.ram_promotions;
    d.hot_protected_skips = a.hot_protected_skips - b.hot_protected_skips;
    d.disk_drops = a.disk_drops - b.disk_drops;
    d.disk_discards = a.disk_discards - b.disk_discards;
    d.inclusive_kept = a.inclusive_kept - b.inclusive_kept;
    d.inclusive_drops = a.inclusive_drops - b.inclusive_drops;
    d.winpf_hints = a.winpf_hints - b.winpf_hints;
    d.winpf_hint_rows = a.winpf_hint_rows - b.winpf_hint_rows;
    d.prior_issued = a.prior_issued - b.prior_issued;
    d.prior_used = a.prior_used - b.prior_used;
    d.prior_late = a.prior_late - b.prior_late;
    d.prior_reverted = a.prior_reverted - b.prior_reverted;
    d.l1_candidates = a.l1_candidates - b.l1_candidates;
    d.l1_issued = a.l1_issued - b.l1_issued;
    d.l1_used = a.l1_used - b.l1_used;
    d.l1_late = a.l1_late - b.l1_late;
    d.l1_reverted = a.l1_reverted - b.l1_reverted;
    d.l1_priced_out = a.l1_priced_out - b.l1_priced_out;
    d.l1_skipped_ahead = a.l1_skipped_ahead - b.l1_skipped_ahead;
    d.prior_budget_stops = a.prior_budget_stops - b.prior_budget_stops;
    d.score_fallbacks = a.score_fallbacks - b.score_fallbacks;
    d.scored_victims = a.scored_victims - b.scored_victims;
    d.score_layers = a.score_layers - b.score_layers;
    d.score_candidates = a.score_candidates - b.score_candidates;
    d.score_saturated = a.score_saturated - b.score_saturated;
    d.score_ns = a.score_ns - b.score_ns;
    d.score_deferred = a.score_deferred - b.score_deferred;
    d.score_last_ns = a.score_last_ns - b.score_last_ns;
    d.resident_units = a.resident_units - b.resident_units;
    d.resident_evicted = a.resident_evicted - b.resident_evicted;
    d.resident_bytes = a.resident_bytes - b.resident_bytes;
    d.resident_ns = a.resident_ns - b.resident_ns;
    d.round_count = a.round_count - b.round_count;
    d.round_units = a.round_units - b.round_units;
    d.round_bytes = a.round_bytes - b.round_bytes;
    d.round_ns = a.round_ns - b.round_ns;
    d.round_cancelled = a.round_cancelled - b.round_cancelled;
    d.clean_drops = a.clean_drops - b.clean_drops;
    d.clean_drop_bytes = a.clean_drop_bytes - b.clean_drop_bytes;
    d.mkres_file_reads = a.mkres_file_reads - b.mkres_file_reads;
    d.mkres_file_bytes = a.mkres_file_bytes - b.mkres_file_bytes;
    d.mkres_read_ns = a.mkres_read_ns - b.mkres_read_ns;
    d.mkres_h2d_bytes = a.mkres_h2d_bytes - b.mkres_h2d_bytes;
    d.mkres_wb_bytes = a.mkres_wb_bytes - b.mkres_wb_bytes;
    d.lm_tokens = a.lm_tokens - b.lm_tokens;
    d.lm_parts = a.lm_parts - b.lm_parts;
    d.lm_mid_evictions = a.lm_mid_evictions - b.lm_mid_evictions;
    d.lm_early_admits = a.lm_early_admits - b.lm_early_admits;
    d.pf_reverted = a.pf_reverted - b.pf_reverted;
    d.pf_revert_bytes = a.pf_revert_bytes - b.pf_revert_bytes;
    d.pred_skipped_ahead = a.pred_skipped_ahead - b.pred_skipped_ahead;
    d.pf_strict_refused = a.pf_strict_refused - b.pf_strict_refused;
    d.pred_shadow_file_predicted = a.pred_shadow_file_predicted - b.pred_shadow_file_predicted;
    d.pred_shadow_file_demanded = a.pred_shadow_file_demanded - b.pred_shadow_file_demanded;
    d.pred_shadow_file_hit = a.pred_shadow_file_hit - b.pred_shadow_file_hit;
    d.pred_shadow_file_predicted_bytes = a.pred_shadow_file_predicted_bytes - b.pred_shadow_file_predicted_bytes;
    d.pred_shadow_file_demanded_bytes = a.pred_shadow_file_demanded_bytes - b.pred_shadow_file_demanded_bytes;
    d.pred_shadow_file_hit_bytes = a.pred_shadow_file_hit_bytes - b.pred_shadow_file_hit_bytes;
    d.landing_issued = a.landing_issued - b.landing_issued;
    d.landing_promoted = a.landing_promoted - b.landing_promoted;
    d.landing_late = a.landing_late - b.landing_late;
    d.landing_wait_ns = a.landing_wait_ns - b.landing_wait_ns;
    d.landing_expired = a.landing_expired - b.landing_expired;
    d.landing_dropped_full = a.landing_dropped_full - b.landing_dropped_full;
    d.demand_bytes = a.demand_bytes - b.demand_bytes;
    d.useful_pred_bytes = a.useful_pred_bytes - b.useful_pred_bytes;
    d.wasted_pred_bytes = a.wasted_pred_bytes - b.wasted_pred_bytes;
    d.partial_inherited_bytes = a.partial_inherited_bytes - b.partial_inherited_bytes;
    d.landing_read_bytes = a.landing_read_bytes - b.landing_read_bytes;
    d.landing_failed = a.landing_failed - b.landing_failed;
    d.landing_cancelled = a.landing_cancelled - b.landing_cancelled;
    d.landing_expired_layer = a.landing_expired_layer - b.landing_expired_layer;
    d.landing_skipped_passed = a.landing_skipped_passed - b.landing_skipped_passed;
    d.landing_yields = a.landing_yields - b.landing_yields;
    d.landing_pruned = a.landing_pruned - b.landing_pruned;
    d.landing_aborted_chunks = a.landing_aborted_chunks - b.landing_aborted_chunks;
    d.landing_aborted_bytes = a.landing_aborted_bytes - b.landing_aborted_bytes;
    d.bank_kept = a.bank_kept - b.bank_kept;
    d.bank_keep_drops = a.bank_keep_drops - b.bank_keep_drops;
    d.bank_keep_rereads = a.bank_keep_rereads - b.bank_keep_rereads;
    d.lease_reserves = a.lease_reserves - b.lease_reserves;
    d.lease_reserve_evicted = a.lease_reserve_evicted - b.lease_reserve_evicted;
    d.lease_returns = a.lease_returns - b.lease_returns;
    d.leases = a.leases - b.leases;
    d.lease_units = a.lease_units - b.lease_units;
    d.lease_resident = a.lease_resident - b.lease_resident;
    d.lease_ring_hits = a.lease_ring_hits - b.lease_ring_hits;
    d.lease_ring_misses = a.lease_ring_misses - b.lease_ring_misses;
    d.lease_bytes = a.lease_bytes - b.lease_bytes;
    d.lease_disk_reads = a.lease_disk_reads - b.lease_disk_reads;
    d.lease_disk_bytes = a.lease_disk_bytes - b.lease_disk_bytes;
    d.lease_ring_waits = a.lease_ring_waits - b.lease_ring_waits;
    d.lease_return_wait_ns = a.lease_return_wait_ns - b.lease_return_wait_ns;
    d.lease_ns = a.lease_ns - b.lease_ns;
    return d;
  }
  // A gated layer's counters in the host contract's terms: every routed unit is a lookup, a demand copy into a
  // persistent slot is admitted, a bank serve is transient, a prefetch is a speculative read, every copy comes from
  // a pinned block and none from a file.
  ss_layer_stats to_layer(const DgLayerCounts& a, const DgLayerCounts& b) const {
    ss_layer_stats l{};
    l.routed = a.lookups - b.lookups;
    l.hits = l.routed - (a.misses - b.misses);
    l.transient = a.bank_serves - b.bank_serves;
    l.admitted = (a.fetched - b.fetched) - l.transient;
    l.evicted = a.evicted - b.evicted;
    l.spec_issued = a.prefetched - b.prefetched;
    l.spec_used = a.prefetch_used - b.prefetch_used;
    l.spec_dropped = l.spec_issued >= l.spec_used ? l.spec_issued - l.spec_used : 0;
    l.bytes_pinned = ((a.fetched - b.fetched) + (a.prefetched - b.prefetched)) * x_.unit_bytes;
    return l;
  }
  static void add(ss_layer_stats& t, const ss_layer_stats& l) {
    t.routed += l.routed;
    t.hits += l.hits;
    t.admitted += l.admitted;
    t.transient += l.transient;
    t.evicted += l.evicted;
    t.prefetched += l.prefetched;
    t.spec_issued += l.spec_issued;
    t.spec_used += l.spec_used;
    t.spec_dropped += l.spec_dropped;
    t.bytes_pinned += l.bytes_pinned;
    t.bytes_disk += l.bytes_disk;
    t.wait_ns += l.wait_ns;
  }
  // Into a vector sized at open (no allocation).
  void fill_layers(std::vector<ss_layer_stats>& v) const {
    std::fill(v.begin(), v.end(), ss_layer_stats{});
    for (size_t g = 0; g < fold_l_.size(); ++g) v[size_t(x_.gated[g])] = to_layer(fold_l_[g], base_l_[g]);
  }
  std::vector<ss_layer_stats> layers_now() const {
    std::vector<ss_layer_stats> v(d_.layers.size());
    fill_layers(v);
    return v;
  }
  // strix-stream/stats-v1 with the host contract's total / layers / exclusive objects, plus "device_gated".
  // s: resettable; life: since open (the exclusive object, as in the host contract).
  Json format(const DgStats& s, const DgStats& life, const std::vector<ss_layer_stats>& layers, uint32_t free_slots,
              uint32_t free_blocks, uint32_t min_free) const {
    auto one = [](const ss_layer_stats& l) {
      Json j = Json::object();
      j["routed"] = Json::number(l.routed);
      j["hits"] = Json::number(l.hits);
      j["admitted"] = Json::number(l.admitted);
      j["transient"] = Json::number(l.transient);
      j["evicted"] = Json::number(l.evicted);
      j["prefetched"] = Json::number(l.prefetched);
      j["spec_issued"] = Json::number(l.spec_issued);
      j["spec_used"] = Json::number(l.spec_used);
      j["spec_dropped"] = Json::number(l.spec_dropped);
      j["bytes_pinned"] = Json::number(l.bytes_pinned);
      j["bytes_disk"] = Json::number(l.bytes_disk);
      j["wait_ns"] = Json::number(l.wait_ns);
      return j;
    };
    Json j = Json::object();
    j["schema"] = Json::string("strix-stream/stats-v1");
    j["backend"] = Json::string(o_.backend == SS_BACKEND_HIP ? "hip" : "cuda");
    j["forwards"] = Json::number(s.tokens);
    Json direct = Json::array();
    for (const auto& f : files_) direct.push(Json::boolean(f->physical_direct()));
    j["sources_direct"] = direct;
    ss_layer_stats t{};
    Json ls = Json::array();
    for (const ss_layer_stats& l : layers) {
      add(t, l);
      ls.push(one(l));
    }
    j["total"] = one(t);
    j["layers"] = ls;
    Json x = Json::object();
    x["writebacks"] = Json::number(dg_exclusive_writebacks(life));
    x["writeback_bytes"] = Json::number(life.wb_issued_bytes);
    x["deferred"] = Json::number(life.evict_short);  // the host contract's: victims kept for want of a block
    x["wb_deferred"] = Json::number(life.wb_deferred);  // write-backs deferred into the next token (dg_wb_defer)
    x["rereads"] = Json::number(uint64_t(0));
    x["promoted"] = Json::number(life.fetched - life.bank_serves + life.prefetched);
    x["free_blocks"] = Json::number(uint64_t(free_blocks));
    x["min_free_blocks"] = Json::number(uint64_t(min_free));
    x["blocks"] = Json::number(uint64_t(x_.blocks));
    if (o_.backend == SS_BACKEND_CUDA) j["exclusive"] = x;
    Json g = Json::object();
    const std::pair<const char*, uint64_t> fields[] = {
        {"tokens", s.tokens},           {"lookups", s.lookups},           {"misses", s.misses},
        {"covered", s.covered},         {"fetched", s.fetched},           {"prefetched", s.prefetched},
        {"prefetch_used", s.prefetch_used}, {"pred_invalid", s.pred_invalid}, {"resurrected", s.resurrected},
        {"bank_serves", s.bank_serves}, {"collected_mid", s.collected_mid}, {"evicted", s.evicted},
        {"evict_short", s.evict_short}, {"writebacks_done", s.writebacks_done}, {"stalled", s.stalled},
        {"free_slots", uint64_t(free_slots)}, {"blocks", uint64_t(x_.blocks)}, {"slots", uint64_t(x_.slots)},
        {"wb_deferred", s.wb_deferred}, {"wb_cancelled", s.wb_cancelled}, {"wb_forced", s.wb_forced},
        {"wb_boundary_flushed", s.wb_boundary_flushed}, {"wb_issued_bytes", s.wb_issued_bytes},
        {"expert_d2h_bytes", s.expert_d2h_bytes},
        {"wb_completed_bytes", s.wb_completed_bytes}, {"wb_cancelled_bytes", s.wb_cancelled_bytes},
        {"wb_boundary_flushed_bytes", s.wb_boundary_flushed_bytes}, {"wb_forced_wait_ns", s.wb_forced_wait_ns},
        {"winpf_hints", s.winpf_hints},
        {"winpf_hint_rows", s.winpf_hint_rows},
        {"prior_issued", s.prior_issued},
        {"prior_used", s.prior_used},
        {"prior_late", s.prior_late},
        {"prior_reverted", s.prior_reverted},
        {"l1_candidates", s.l1_candidates},
        {"l1_issued", s.l1_issued},
        {"l1_used", s.l1_used},
        {"l1_late", s.l1_late},
        {"l1_reverted", s.l1_reverted},
        {"l1_priced_out", s.l1_priced_out},
        {"l1_skipped_ahead", s.l1_skipped_ahead},
        {"prior_budget_stops", s.prior_budget_stops},
        {"pf_reverted", s.pf_reverted},
        {"pf_revert_bytes", s.pf_revert_bytes},
        {"pf_revert_unused", uint64_t(core_->pf_revert())},
        {"pred_skipped_ahead", s.pred_skipped_ahead},
        {"pred_shadow_file_predicted", s.pred_shadow_file_predicted},
        {"pred_shadow_file_demanded", s.pred_shadow_file_demanded},
        {"pred_shadow_file_hit", s.pred_shadow_file_hit},
        {"pred_shadow_file_predicted_bytes", s.pred_shadow_file_predicted_bytes},
        {"pred_shadow_file_demanded_bytes", s.pred_shadow_file_demanded_bytes},
        {"pred_shadow_file_hit_bytes", s.pred_shadow_file_hit_bytes},
        {"pf_strict_refused", s.pf_strict_refused},
        {"pf_strict_admit", uint64_t(o_.dg_pf_strict_admit)},
        {"pf_legacy", uint64_t(x_.pf_legacy)},
        {"landing_blocks", uint64_t(x_.L)},
        {"landing_max_queued", uint64_t(x_.L ? x_.landing_queued : 0)},
        {"landing_ttl", uint64_t(x_.landing_ttl)},
        {"landing_issued", s.landing_issued},
        {"landing_promoted", s.landing_promoted},
        {"landing_late", s.landing_late},
        {"landing_wait_ns", s.landing_wait_ns},
        {"landing_expired", s.landing_expired},
        {"landing_dropped_full", s.landing_dropped_full},
        {"demand_bytes", s.demand_bytes},
        {"useful_pred_bytes", s.useful_pred_bytes},
        {"wasted_pred_bytes", s.wasted_pred_bytes},
        {"partial_inherited_bytes", s.partial_inherited_bytes},
        {"landing_read_bytes", s.landing_read_bytes},
        {"landing_failed", s.landing_failed},
        {"landing_cancelled", s.landing_cancelled},
        {"landing_expired_layer", s.landing_expired_layer},
        {"landing_skipped_passed", s.landing_skipped_passed},
        {"landing_yields", s.landing_yields},
        {"landing_pruned", s.landing_pruned},
        {"landing_aborted_chunks", s.landing_aborted_chunks},
        {"landing_aborted_bytes", s.landing_aborted_bytes},
        {"score_fallbacks", s.score_fallbacks},
        {"scored_victims", s.scored_victims},
        {"score_layers", s.score_layers},
        {"score_candidates", s.score_candidates},
        {"score_saturated", s.score_saturated},
        {"score_ns", s.score_ns},
        {"score_deferred", s.score_deferred},
        {"score_last_ns", s.score_last_ns},
        {"resident_units", s.resident_units},
        {"resident_evicted", s.resident_evicted},
        {"resident_bytes", s.resident_bytes},
        {"resident_ns", s.resident_ns},
        {"mkres_file_reads", s.mkres_file_reads},
        {"mkres_file_bytes", s.mkres_file_bytes},
        {"mkres_read_ns", s.mkres_read_ns},
        {"mkres_h2d_bytes", s.mkres_h2d_bytes},
        {"mkres_wb_bytes", s.mkres_wb_bytes},
        {"round_count", s.round_count},
        {"round_units", s.round_units},
        {"round_bytes", s.round_bytes},
        {"round_ns", s.round_ns},
        {"round_cancelled", s.round_cancelled},
        {"lm_tokens", s.lm_tokens},
        {"lm_parts", s.lm_parts},
        {"lm_mid_evictions", s.lm_mid_evictions},
        {"lm_early_admits", s.lm_early_admits}};
    for (const auto& f : fields) g[f.first] = Json::number(f.second);
    g["policy"] = Json::string(core_->policy() == 2 ? "auto" : core_->policy() == 1 ? "scored" : "lru");
    g["cuda_module_loading"] = Json::string(dg_module_loading_name(module_loading_));
    // the effective landing chunk: its bytes, or "whole" (dg_landing_chunk 0xFFFFFFFF: one whole read, never yielding)
    if (x_.L) g["landing_chunk"] = x_.landing_chunk ? Json::number(uint64_t(x_.landing_chunk)) : Json::string("whole");
    else g["landing_chunk"] = Json::number(uint64_t(0));
    if (!notices_.empty()) {
      Json n = Json::array();
      for (const std::string& text : notices_) n.push(Json::string(text));
      g["notices"] = n;
    }
    if (!core_->profile_provenance().empty()) g["score_profile"] = Json::string(core_->profile_provenance());
    if (x_.disk_tier || x_.I) {  // three-tier (SS_DG_DISK_TIER): only when on, so the two-tier document is unchanged
      Json tt = Json::object();
      const std::pair<const char*, uint64_t> tf[] = {
          {"free_host_blocks", free_blocks},
          {"cold_bypass", s.cold_bypass},
          {"ram_promotions", s.ram_promotions},
          {"hot_protected_skips", s.hot_protected_skips},
          {"disk_reads", s.disk_reads}, {"disk_read_bytes", s.disk_read_bytes}, {"disk_read_ns", s.disk_read_ns},
          {"disk_stage_waits", s.disk_stage_waits}, {"disk_drops", s.disk_drops}, {"disk_discards", s.disk_discards},
          {"inclusive_kept", s.inclusive_kept}, {"inclusive_drops", s.inclusive_drops},
          {"disk_wait_ns", s.disk_wait_ns}, {"disk_overlapped", s.disk_overlapped},
          {"disk_carried", s.disk_carried}, {"disk_carried_bytes", s.disk_carried_bytes},
          {"disk_max_in_flight", s.disk_max_in_flight}, {"unit_subread_bytes", x_.unit_subread},
          {"clean_drops", s.clean_drops}, {"clean_drop_bytes", s.clean_drop_bytes},
          {"clean_evict", uint64_t(core_->clean_evict())},
          {"bank_kept", s.bank_kept}, {"bank_keep", uint64_t(o_.dg_bank_keep)},
          {"bank_keep_drops", s.bank_keep_drops}, {"bank_keep_rereads", s.bank_keep_rereads},
          {"disk_queue", uint64_t(x_.disk_queue)},
          {"disk_queue_resolved", uint64_t(x_.disk_queue)}, {"disk_locations", uint64_t(x_.disk_locations)},
          {"disk_units_open", uint64_t(x_.F)}, {"staging", uint64_t(x_.S)}, {"inclusive_blocks", uint64_t(x_.I)}};
      for (const auto& f : tf) tt[f.first] = Json::number(f.second);
      // dg_disk_queue_adapt (properties of the open's controller since open / reset_open, never reset by stats_reset)
      tt["disk_queue_adapt"] = Json::string(adapt_ == 1 ? "on" : adapt_ == 2 ? std::string("declined: ") + adapt_why_
                                                                              : "off");
      if (adapt_ == 1) {
        transport_->pool->adapt([&](const DgDepthCtl* c) {
          Json a = Json::object();
          const std::pair<const char*, uint64_t> af[] = {
              {"depth", c->depth()}, {"bound", c->bound()}, {"calibrating", c->calibrating() ? 1u : 0u},
              {"changes", c->changes}, {"calibrations", c->calibrations}, {"windows", c->windows},
              {"decisions", c->decisions()}, {"reads_1", c->reads1}, {"bytes_1", c->bytes1}, {"busy_ns_1", c->ns1},
              {"reads_u", c->readsu}, {"bytes_u", c->bytesu}, {"busy_ns_u", c->nsu}};
          for (const auto& f : af) a[f.first] = Json::number(f.second);
          static const char* const why[] = {"start", "keep_u", "keep_1", "split", "recheck", "drift"};
          Json ring = Json::array();
          for (const DgDepthCtl::Decision& d : c->ring()) {
            Json e = Json::object();
            e["seq"] = Json::number(d.seq);
            e["reads"] = Json::number(d.reads);
            e["from"] = Json::number(uint64_t(d.from));
            e["to"] = Json::number(uint64_t(d.to));
            e["gbps_u"] = Json::number(d.rate_u);  // (bytes / ns = GB/s)
            e["gbps_1"] = Json::number(d.rate_1);
            e["reason"] = Json::string(why[d.reason]);
            ring.push(e);
          }
          a["ring"] = ring;
          tt["disk_depth"] = a;
        });
      }
      g["three_tier"] = tt;
    }
    if (fold_.lease_reserves) {  // layer leases: only once a ring was reserved, so other documents are unchanged
      Json lt = Json::object();
      const std::pair<const char*, uint64_t> lf[] = {
          {"reserves", s.lease_reserves}, {"reserve_evicted", s.lease_reserve_evicted}, {"returns", s.lease_returns},
          {"ring_slots", uint64_t(fold_ring_slots_)}, {"leases", s.leases},
          {"units", s.lease_units}, {"resident", s.lease_resident}, {"ring_hits", s.lease_ring_hits},
          {"ring_misses", s.lease_ring_misses}, {"bytes", s.lease_bytes}, {"disk_reads", s.lease_disk_reads},
          {"disk_bytes", s.lease_disk_bytes}, {"ring_waits", s.lease_ring_waits},
          {"return_wait_ns", s.lease_return_wait_ns}, {"ns", s.lease_ns}};
      for (const auto& f : lf) lt[f.first] = Json::number(f.second);
      g["layer_lease"] = lt;
    }
    j["device_gated"] = g;
    return j;
  }
  // After a successful boundary (and at open): copy the core's counters, call the hook with this token's numbers,
  // publish the snapshot when armed. Nothing here allocates (every buffer is sized at open), so a token whose ss_end
  // fails never shows in the stats.
  void fold(bool call_hook = true) {
    std::copy(fold_l_.begin(), fold_l_.end(), prev_l_.begin());
    fold_ = core_->stats();
    const std::vector<DgLayerCounts>& lc = core_->layer_counts();
    std::copy(lc.begin(), lc.end(), fold_l_.begin());
    fold_free_slots_ = core_->free_slots();
    fold_free_blocks_ = core_->free_blocks();
    fold_wb_outstanding_ = core_->wb_outstanding_bytes();
    fold_disk_units_ = core_->file_units();
    fold_backed_units_ = core_->backed_units();
    fold_ring_slots_ = core_->ring_size();
    min_free_blocks_ = std::min(min_free_blocks_, fold_free_blocks_);
    if (hook_ && call_hook) {
      std::fill(hook_fwd_.begin(), hook_fwd_.end(), ss_layer_stats{});
      ss_layer_stats tot{};
      for (size_t g = 0; g < fold_l_.size(); ++g) {
        hook_fwd_[size_t(x_.gated[g])] = to_layer(fold_l_[g], prev_l_[g]);
        add(tot, hook_fwd_[size_t(x_.gated[g])]);
      }
      hook_(hook_user_, &tot, hook_fwd_.data(), int(hook_fwd_.size()));
    }
    publish();
  }
  // A poisoned context publishes no more: the last successful publication stays.
  void publish() {
    if (!snap_armed_.load(std::memory_order_relaxed) || poisoned_) return;
    pending_.s = diff(fold_, base_);
    pending_.life = fold_;
    fill_layers(pending_.layers);
    pending_.free_slots = fold_free_slots_;
    pending_.free_blocks = fold_free_blocks_;
    pending_.min_free_blocks = min_free_blocks_;
    std::lock_guard<std::mutex> lk(snap_mu_);
    pending_.seq = snap_.seq + 1;
    std::swap(snap_, pending_);  // vectors of equal size: swapped, never reallocated
  }

  void check_g(int g, const char* what) const {
    require(g >= 0 && uint32_t(g) < x_.gated.size(), SS_E_INVALID, std::string(what) + ": gated layer out of range");
  }

  // A device-written sequence word against seq (signed): at it, past it (a later step), or still before at the limit.
  enum Seen { kBefore, kAt, kPast };
  static Seen wait_seq(const uint32_t* w, uint32_t seq, std::chrono::milliseconds limit) {
    const auto end = std::chrono::steady_clock::now() + limit;
    for (uint32_t spins = 0;; ++spins) {
      const int32_t d = int32_t(dg_load_acquire(w) - seq);
      if (d == 0) return kAt;
      if (d > 0) return kPast;
      if ((spins & 1023u) == 0 && std::chrono::steady_clock::now() > end) return kBefore;
      if (spins > 20000) std::this_thread::yield();
    }
  }

  // One unit's bytes (its parts back to back) into dst, with the covering aligned ranges through a bounce buffer when
  // the direct-I/O alignment rules are not met; the in-place parts of a multi-location session as one preadv
  // (dg_read_unit). reader: whose bounce buffer, 0 = the context's own thread (the service during a token, the engine
  // thread between tokens and at open: never both), 1 + i = disk reader i. No reader waits for another.
  void read_unit(int layer, int unit, void* dst, bool hash, uint64_t* digest, DgLoadStats* stats = nullptr,
                 uint32_t reader = 0, char* const* parts = nullptr) {
    DgBounce& b = *bounces_[reader];
    const auto& l = d_.layers[size_t(layer)];
    if (reader && !stats && !x_.unit_subread && l.unit_bytes >= (8ull << 20)) {
      DgReadPool::Range ranges[SS_DG_MAX_PARTS];
      int locations = INT_MAX;
      for (size_t i = 0; i < l.parts.size(); ++i) {
        const auto& part = l.parts[i];
        const auto& file = files_[size_t(part.source)];
        const auto session = file->session();
        locations = std::min(locations, session ? session->locations() : 1);
        auto* out = parts ? parts[i] : at(dst, x_.part_offset[i]);
        ranges[i] = {file.get(), out, part.offset + uint64_t(unit) * part.stride, part.bytes};
      }
      if (transport_->pool->read_striped(ranges, l.parts.size(), locations)) {
        Xxh64 h;
        if (hash)
          for (size_t i = 0; i < l.parts.size(); ++i) h.update(ranges[i].dst, size_t(ranges[i].bytes));
        if (digest) *digest = h.digest();
        return;
      }
    }
    dg_read_unit(d_, files_, layer, unit, dst, b.p, b.bytes, hash, digest, stats, true, x_.unit_subread, parts);
  }

  // A chunked landing read's next chunk (dg_read_unit_chunk) on reader `reader`'s bounce buffer: the unit's bytes still
  // to read; at the last chunk the digest of all of them checked as read_checked's.
  uint64_t read_chunk(DgUnitChunks& c, uint32_t reader) {
    DgBounce& b = *bounces_[reader];
    uint64_t digest = 0;
    if (c.hash) c.expected_hash = &d_.layers[size_t(c.layer)].hash[size_t(c.unit)];
    return dg_read_unit_chunk(d_, files_, c, b.p, b.bytes, &digest, nullptr, x_.unit_subread);
  }

  std::function<std::function<uint64_t(uint32_t)>(uint32_t, char*, uint64_t*)> make_landing_steps(uint32_t chunk) {
    return [this, chunk](uint32_t key, char* dst, uint64_t* bytes) {
      const uint32_t g = uint32_t(std::upper_bound(x_.unit_base.begin(), x_.unit_base.end(), key) -
                                  x_.unit_base.begin()) - 1;
      auto c = std::make_shared<DgUnitChunks>();
      c->layer = x_.gated[g];
      c->unit = int(key - x_.unit_base[g]);
      c->dst = dst;
      c->chunk = chunk;
      if (matrix_callback) {
        require(matrix_generation != UINT64_MAX, SS_E_BACKEND, "matrix generation exhausted");
        c->matrix.reset(new DgMatrixRead{++matrix_generation, gate_up_bytes, matrix_callback, matrix_user});
        c->matrix->spans = matrix_spans;
      }
      const Layer& l = d_.layers[size_t(c->layer)];
      c->hash = o_.verify_hash && !l.hash.empty();
      *bytes = 0;
      for (const Part& p : l.parts) *bytes += p.bytes;
      return std::function<uint64_t(uint32_t)>([this, c](uint32_t worker) { return read_chunk(*c, worker + 1); });
    };
  }

  void read_checked(int layer, int unit, void* dst, DgLoadStats* stats = nullptr, uint32_t reader = 0, char* const* parts = nullptr) {
    const Layer& l = d_.layers[size_t(layer)];
    const bool want = o_.verify_hash && !l.hash.empty();
    uint64_t digest = 0;
    read_unit(layer, unit, dst, want, &digest, stats, reader, parts);
    if (want && digest != l.hash[size_t(unit)])
      fail(SS_E_HASH, "unit (" + std::to_string(layer) + ", " + std::to_string(unit) +
                          ") bytes differ from the descriptor hash");
  }

#ifdef TS_DG_HIP
  void read_slot(uint32_t reader, uint32_t key, int32_t slot, DgLoadStats* stats = nullptr) {
    const auto it = std::upper_bound(x_.unit_base.begin(), x_.unit_base.end(), key);
    const size_t g = size_t(it - x_.unit_base.begin()) - 1;
    char* parts[SS_DG_MAX_PARTS];
    for (uint32_t p = 0; p < transport_->parts(); ++p) parts[p] = transport_->payload(slot, p);
    read_checked(x_.gated[g], int(key - x_.unit_base[g]), nullptr, stats, reader, parts);
  }
#endif

  void init() {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(Clock::now()-start).count(); };
    // Dense weights belong to the caller; entry is the expert-loader boundary.
    std::fprintf(stderr, "dg_load dense_done=external expert_start_s=0 mode=%s wait_ms=%u clean_evict=%u queue=%u\n",
                 x_.load_serial ? "serial" : "pipeline", o_.dg_wait_timeout_ms, o_.dg_clean_evict, x_.disk_queue);
    // Whole-device budgets (ss_options.budget): every allocation below is charged before it is made, so a cap refuses
    // the open naming it; the context's charges go back when it closes, the load ring's when the open ends.
#ifndef TS_DG_HIP
    BudgetCharges ring_charges(o_.budget);
    LoadRing ring;
#endif
    double pinned_alloc_s = 0;
    auto pin = [&](void** p, size_t n, unsigned flags, const char* what) {
      const auto t = Clock::now();
#ifdef TS_DG_HIP
      mapped_alloc(p, n, flags, what);
#else
      ck(cudaHostAlloc(p, n, flags), what);
#endif
      pinned_alloc_s += std::chrono::duration<double>(Clock::now()-t).count();
    };
    device_ = o_.device;
#ifdef TS_DG_HIP
    ck(hipSetDevice(device_), "hipSetDevice");
#else
    ck(cudaSetDevice(device_), "cudaSetDevice");
#endif
    ck_launch(dgk::preload(), "loading the kernels");
#ifndef TS_DG_HIP
    // The driver's module loading mode (CUDA_MODULE_LOADING): lazy loading can make the wait kernels of the gated
    // layers stall behind the engine's own first-use kernel loads (ours are loaded above). Reported, not changed.
    CUmoduleLoadingMode loading{};
    if (cuModuleGetLoadingMode(&loading) == CUDA_SUCCESS)
      module_loading_ = loading == CU_MODULE_EAGER_LOADING ? 1u : loading == CU_MODULE_LAZY_LOADING ? 2u : 0u;
    const std::string loading_notice = dg_module_loading_notice(module_loading_, x_.gated.size());
    if (!loading_notice.empty()) {
      notices_.push_back(loading_notice);
      std::fprintf(stderr, "dg_load notice: %s\n", loading_notice.c_str());
    }
#endif
    for (size_t i = 0; i < d_.sources.size(); ++i)
      files_.push_back(open_source(d_.sources[i].path, o_, expected_source_identity(o_, i)));
    o_.source_identity_n = 0;  // read only during ss_open
    o_.source_identities = nullptr;
    // the sizes admission billed (dg_layout): one pageable bounce buffer per reader
    charges_.charge(SS_BUDGET_PAGEABLE, "dg bounce", x_.bounce_bytes * x_.bounce_readers);
    charges_.charge(SS_BUDGET_PINNED, "dg staging", x_.staging_bytes);
    uint64_t max_align = 4096;
    for (const Source& src : d_.sources) max_align = std::max(max_align, src.align);
    for (uint32_t i = 0; i < x_.bounce_readers; ++i)
      bounces_.push_back(std::make_unique<DgBounce>(size_t(x_.bounce_bytes), size_t(max_align)));
#ifdef TS_DG_HIP
    if (o_.direct_io) {
      void* gpu = nullptr;
      staging_ = static_cast<char*>(io_alloc(size_t(x_.staging_bytes), coherent, &gpu, "HIP direct reset scratch"));
    } else {
      pin(reinterpret_cast<void**>(&staging_), size_t(x_.staging_bytes), coherent, "HIP reset scratch");
    }
    arena_.reserve(x_.part_bytes.size());
    gpu_arena_.reserve(x_.part_bytes.size());
    chunks_.reserve(x_.L);
#else
    pin(reinterpret_cast<void**>(&staging_), size_t(x_.staging_bytes), cudaHostAllocPortable,  // also the reset spare
        "cudaHostAlloc (staging)");

#endif
    // Device: the arena (one array per part; the guard slot last, zeroed), the table, the controls.
    for (uint64_t pb : x_.part_bytes) charges_.charge(SS_BUDGET_DEVICE, "dg arena", uint64_t(x_.slots) * pb);
    charges_.charge(SS_BUDGET_DEVICE, "dg slot table", uint64_t(x_.keys) * 4);
    charges_.charge(SS_BUDGET_DEVICE, "dg controls", uint64_t(DgLayout::ctl_words(uint32_t(x_.gated.size()))) * 4);
    for (uint64_t pb : x_.part_bytes) {
      void* a = nullptr;
#ifdef TS_DG_HIP
      void* gpu = nullptr;
      const auto bytes = size_t(uint64_t(x_.slots) * pb);
      if (o_.direct_io) a = io_alloc(bytes, hipHostMallocMapped | hipHostMallocNonCoherent, &gpu, "HIP direct arena");
      else {
        mapped_alloc(&a, bytes, hip_slot_mem(), "HIP arena");
        gpu = a;
      }
      gpu_arena_.push_back(static_cast<char*>(gpu));
      arena_.push_back(static_cast<char*>(a));
      std::memset(at(a, uint64_t(x_.guard_slot) * pb), 0, size_t(pb));
    }
    mapped_alloc(reinterpret_cast<void**>(&slot_of_), size_t(x_.keys) * 4, coherent, "HIP slot table");
#else
      ck(cudaMalloc(&a, size_t(uint64_t(x_.slots) * pb)), "cudaMalloc (arena)");
      arena_.push_back(static_cast<char*>(a));
      ck(cudaMemset(at(a, uint64_t(x_.guard_slot) * pb), 0, size_t(pb)), "cudaMemset (guard slot)");
    }
    ck(cudaMalloc(reinterpret_cast<void**>(&slot_of_), size_t(x_.keys) * 4), "cudaMalloc (slot table)");
#endif
    const uint32_t G = uint32_t(x_.gated.size());
    const size_t ctl_words = size_t(DgLayout::ctl_words(G));
#ifdef TS_DG_HIP
    mapped_alloc(reinterpret_cast<void**>(&ctl_), ctl_words * 4, coherent, "HIP controls");
    std::memset(ctl_, 0, ctl_words * 4);
#else
    ck(cudaMalloc(reinterpret_cast<void**>(&ctl_), ctl_words * 4), "cudaMalloc (controls)");
    ck(cudaMemset(ctl_, 0, ctl_words * 4), "cudaMemset (controls)");
#endif
    dev_.seq = ctl_;
    dev_.abort = ctl_ + 1;
    dev_.err_count = ctl_ + 2;
    dev_.err_code = ctl_ + 3;
    dev_.err_aux = ctl_ + 4;
    dev_.any_miss = ctl_ + 5;
    dev_.absent_err = ctl_ + 5 + G + (G + 1);  // design rev 3.4 §11.3
    dev_.lm_any_miss = ctl_ + 5 + G + (G + 1) + 1;  // [kDgMaxParts], the last control words
    dev_.file_misses = dev_.lm_any_miss + kDgMaxParts;
    dev_.total_misses = dev_.file_misses + G;
    dev_.n_gated = G;
    uint32_t* ub = ctl_ + 5 + G;
#ifdef TS_DG_HIP
    std::memcpy(ub, x_.unit_base.data(), (G + 1) * 4);
#else
    ck(cudaMemcpy(ub, x_.unit_base.data(), (G + 1) * 4, cudaMemcpyHostToDevice), "cudaMemcpy (unit_base)");
#endif
    dev_.unit_base = ub;
    dev_.slot_of = slot_of_;
    dev_.timeout_ns = uint64_t(o_.dg_wait_timeout_ms) * 1000000ull;

    // Mapped control area.
    void* mh = nullptr;
    charges_.charge(SS_BUDGET_PINNED, "dg mapped controls", x_.mapped_bytes);
#ifdef TS_DG_HIP
    pin(&mh, size_t(x_.mapped_bytes), coherent, "HIP mapped controls");
#else
    pin(&mh, size_t(x_.mapped_bytes), cudaHostAllocMapped | cudaHostAllocPortable, "cudaHostAlloc (mapped)");
#endif
    mapped_ = mh;
    std::memset(mh, 0, size_t(x_.mapped_bytes));
#ifdef TS_DG_HIP
    void* md = mh;
#else
    void* md = nullptr;
    ck(cudaHostGetDevicePointer(&md, mh, 0), "cudaHostGetDevicePointer");
#endif
    auto carve = [&](uint64_t& off, uint64_t bytes, auto** host, auto** devp) {
      using T = std::remove_pointer_t<std::remove_reference_t<decltype(*host)>>;
      *host = reinterpret_cast<T*>(at(mh, off));
      *devp = reinterpret_cast<T*>(at(md, off));
      off += (bytes + 63) / 64 * 64;
    };
    uint64_t off = 0;
    carve(off, uint64_t(G) * sizeof(DgRecord), &m_.rec, &dev_.rec);
    carve(off, uint64_t(G) * sizeof(DgPredRecord), &m_.prec, &dev_.prec);
    carve(off, uint64_t(G) * 4, &m_.flag, &dev_.flag);
    carve(off, uint64_t(G) * 4, &m_.pflag, &dev_.pflag);
    carve(off, uint64_t(G) * 4, &m_.ready, &dev_.ready);
    uint32_t* words_h = nullptr;
    uint32_t* words_d = nullptr;
    carve(off, 10 * 4, &words_h, &words_d);
    carve(off, uint64_t(kDgMaxParts) * sizeof(DgRecord), &m_.lm_rec, &dev_.lm_rec);
    carve(off, uint64_t(kDgMaxParts) * 4, &m_.lm_flag, &dev_.lm_flag);
    carve(off, uint64_t(kDgMaxParts) * 4, &m_.lm_ready, &dev_.lm_ready);
    uint8_t* tiers = reinterpret_cast<uint8_t*>(at(mh, off));
    dev_.tier_of = reinterpret_cast<const uint8_t*>(at(md, off));
    off += x_.keys;
    require(off <= x_.mapped_bytes, SS_E_BACKEND, "device-gated: mapped layout (internal)");
    m_.done = words_h;
    m_.err_code = words_h + 1;
    m_.err_aux = words_h + 2;
    m_.host_abort = words_h + 3;
    m_.host_seq = words_h + 4;
    m_.began = words_h + 5;
    m_.err_count = words_h + 6;
    dev_.done = words_d;
    dev_.m_err_code = words_d + 1;
    dev_.m_err_aux = words_d + 2;
    dev_.host_abort = words_d + 3;
    dev_.host_seq = words_d + 4;
    dev_.began = words_d + 5;
    dev_.m_err_count = words_d + 6;

#ifdef TS_DG_HIP
    // Queue indices have no backing buffers. Optional landing blocks follow them.
    blocks_.resize(x_.S);
    charges_.charge(SS_BUDGET_PINNED, "dg landing blocks", uint64_t(x_.L) * x_.host_stride);
    for (uint32_t i = 0; i < x_.L; ++i) {
      void* block = nullptr;
      void* gpu = nullptr;
      if (o_.direct_io) block = io_alloc(size_t(x_.host_stride), coherent, &gpu, "HIP direct landing");
      else pin(&block, size_t(x_.host_stride), coherent, "HIP landing block");
      chunks_.push_back(block);
      blocks_.push_back(static_cast<char*>(block));
    }
#else
    // Pinned blocks: P + Q of the host stride, in chunks of at most 1 GiB; three-tier: then one chunk of the file
    // reads' staging buffers, block indices blocks .. blocks + S - 1; then the landing blocks (dg_landing_blocks) in
    // chunks of at most 1 GiB, block indices blocks + S .. blocks + S + L - 1.
    const uint64_t hs = x_.host_stride;
    const uint64_t per_chunk = std::max<uint64_t>(1, (uint64_t(1) << 30) / hs);
    std::vector<uint64_t> chunk_blocks;
    for (uint64_t left = x_.blocks; left > 0;) {
      const uint64_t n = std::min(per_chunk, left);
      chunk_blocks.push_back(n);
      left -= n;
    }
    if (x_.S) chunk_blocks.push_back(x_.S);
    const size_t disk_staging_chunk = x_.S ? chunk_blocks.size() - 1 : chunk_blocks.size();
    const size_t landing_chunk = chunk_blocks.size();  // the landing blocks' chunks, the blocks' 1 GiB rule
    for (uint64_t left = x_.L; left > 0;) {
      const uint64_t n = std::min(per_chunk, left);
      chunk_blocks.push_back(n);
      left -= n;
    }
    charges_.charge(SS_BUDGET_PINNED, "dg pinned blocks", uint64_t(x_.blocks) * hs);
    if (x_.S) charges_.charge(SS_BUDGET_PINNED, "dg disk staging", uint64_t(x_.S) * hs);
    if (x_.L) charges_.charge(SS_BUDGET_PINNED, "dg landing blocks", uint64_t(x_.L) * hs);
    auto pin_chunk = [disk_staging_chunk, landing_chunk](size_t c, uint64_t bytes) {
      void* p = nullptr;
      ck(cudaHostAlloc(&p, size_t(bytes), cudaHostAllocPortable),
         c == disk_staging_chunk ? "cudaHostAlloc (disk staging)"
         : c >= landing_chunk    ? "cudaHostAlloc (landing blocks)"
                                 : "cudaHostAlloc (blocks)");
      return p;
    };
    // The shared RAM ledger may have less room than this context's own budget.
    // Permanent blocks are charged above. Reserve the later table and diagnostics too.
    if (o_.budget && !x_.load_serial) {
      const auto stats = ledger_stats(o_.budget);
      const uint64_t cap = stats.kind[SS_BUDGET_PINNED].cap;
      const uint64_t later = dg_table_and_diag_bytes(x_, o_.dg_diag != 0);
      if (cap) {
        const uint64_t room = cap - std::min(cap, stats.host_current);
        dg_fit_load_ring(x_, room - std::min(room, later), x_.load_buffer_bytes);
        if (x_.load_serial) std::fprintf(stderr, "dg_load mode=serial reason=ledger_headroom\n");
      }
    }
    auto pin_ring = [&] {
      const auto ring_start = Clock::now();
      if (!x_.load_serial)
        ring_charges.charge(SS_BUDGET_PINNED, "dg load staging", uint64_t(x_.load_buffers) * x_.load_buffer_bytes);
      ring.allocate(x_);
      pinned_alloc_s += std::chrono::duration<double>(Clock::now()-ring_start).count();
    };
    auto print_pinned = [&](double done_s) {
      std::fprintf(stderr, "dg_load pinned_alloc_done_s=%.6f pinned_alloc_s=%.6f readers=%u buffers=%u buffer_bytes=%llu\n",
                   done_s, pinned_alloc_s,
                   x_.load_readers, x_.load_buffers, (unsigned long long)x_.load_buffer_bytes);
    };
    // DG_LOAD_OVERLAP_ALLOC (dg_layout; pipeline only): the ring first, then the chunks on a helper thread while the
    // loader reads the residents (they need only the arena and the ring); a host unit is read once its chunk exists.
    // blocks_ is filled when the helper is joined, right after the loader: nothing before uses a block pointer (the
    // core places by index; the transport keeps a reference to blocks_ and first uses it from the service).
    const bool overlap = x_.load_overlap_alloc && !x_.load_serial;
    if (overlap) {
      pin_ring();
      const int dev = device_;
      block_alloc_ = std::make_unique<DgBlockAlloc>(
          chunk_blocks, hs,
          [dev, pin_chunk](size_t c, uint64_t bytes) {
            ck(cudaSetDevice(dev), "cudaSetDevice (blocks)");
            return pin_chunk(c, bytes);
          },
          [](void* p) { cudaFreeHost(p); });
      block_alloc_->start();
    } else {
      for (size_t c = 0; c < chunk_blocks.size(); ++c) {
        const auto t = Clock::now();
        void* p = pin_chunk(c, chunk_blocks[c] * hs);
        pinned_alloc_s += std::chrono::duration<double>(Clock::now()-t).count();
        chunks_.push_back(p);
        for (uint64_t i = 0; i < chunk_blocks[c]; ++i) blocks_.push_back(at(p, i * hs));
      }
      pin_ring();
      print_pinned(elapsed());
    }

#endif
    const auto touch_start = Clock::now();
    // Reads first-touch payload pages in parallel; spare blocks are filled on use.
    // cudaHostAlloc already locks the pages. No serial write sweep is needed.
    std::fprintf(stderr, "dg_load first_touch_done_s=%.6f first_touch_s=%.6f first_touch=read\n", elapsed(),
                 std::chrono::duration<double>(Clock::now()-touch_start).count());

    // The core: residents in slots 0..R-1, every other unit in a block (key order), spares free.
#ifndef TS_DG_HIP
    charges_.charge(SS_BUDGET_PINNED, "dg table staging", uint64_t(x_.keys ? x_.keys : 1) * 4);
#endif
    transport_ = std::make_unique<DeviceTransport>(x_, arena_, slot_of_, dev_.ready, blocks_, staging_, o_.dg_flush_ready != 0);
#ifdef TS_DG_HIP
    transport_->slot_reader = [this](uint32_t r, uint32_t k, int32_t slot) { read_slot(r, k, slot); };
    transport_->set_lm_ready(m_.lm_ready);
#else
    transport_->set_lm_ready(dev_.lm_ready);
#endif
    DgConfig c;
    for (int L : x_.gated) c.n_units.push_back(uint32_t(d_.layers[size_t(L)].n_units));
    c.persistent_slots = x_.persistent_slots;
    c.bank_slots = x_.B;
    c.blocks = x_.blocks;
    const uint32_t T = o_.dg_spare_target == 0xFFFFFFFFu ? x_.D : o_.dg_spare_target;
    require(T <= x_.D, SS_E_INVALID,
            "device-gated: dg_spare_target " + std::to_string(T) + " above the billed spares (" + std::to_string(x_.D) +
                ")");
    c.spare_target = T;
    c.prefetch_reserve_auto = o_.dg_prefetch_reserve == 0xFFFFFFFFu;  // follows the spare target (cache.cpp:171)
    c.prefetch_reserve = c.prefetch_reserve_auto ? std::min<uint32_t>(24, T / 4) : o_.dg_prefetch_reserve;
    c.prefetch_per_layer = o_.dg_prefetch_per_layer;
    c.prefetch_per_token = o_.dg_prefetch_per_token;
    c.wb_defer = o_.dg_wb_defer != 0;
    c.wb_on_d2h = o_.dg_wb_stream == 1;
    c.wb_layer_bytes = o_.dg_wb_layer_bytes;
    c.wb_max_outstanding = o_.dg_wb_max_outstanding;
    c.prefill_ring = x_.prefill_ring;
    c.prefill_promote_max = x_.prefill_promote_max;
    c.prefill_hot_protect_pct = x_.prefill_hot_protect_pct;
    c.hotpin = x_.hotpin;
    c.scored = x_.scored;  // scored eviction (dg_layout resolved and checked the weights)
    c.scored_auto = o_.policy == SS_POLICY_SCORED_AUTO;
    c.boundary_score = true;
    c.w_trans = x_.w_trans;
    c.w_freq = x_.w_freq;
    c.w_rec = x_.w_rec;
    c.max_ids = x_.B;
    c.disk_tier = x_.disk_tier;  // three-tier (SS_DG_DISK_TIER): all four stay 0 / false without dg_disk_tier
    c.disk_prefetch = x_.disk_prefetch;
    c.home_blocks = x_.disk_tier ? x_.P : 0;
    c.disk_staging = x_.S;
    c.inclusive = x_.I;
    c.disk_queue = x_.disk_queue;
    c.no_admit = o_.dg_no_admit != 0;  // (dg_layout checked the banks)
    c.file_backed = o_.dg_clean_evict == SS_DG_FILE_BACKED_EVICT && c.disk_tier;
    c.clean_evict = o_.dg_clean_evict != 0;  // (no effect without dg_disk_tier)
    c.bank_keep = o_.dg_bank_keep;  // (0..2, dg_layout; no effect without dg_disk_tier or with dg_no_admit)
    c.pf_revert = o_.dg_pf_revert_unused != 0;
    c.pf_strict = o_.dg_pf_strict_admit != 0;
    c.pf_legacy = x_.pf_legacy;  // DG_PF_LEGACY
    c.landing_blocks = x_.L;  // (dg_layout: 0 off or without a file tier)
    c.landing_ttl = x_.landing_ttl;
    if (x_.disk_tier) {
      // (the gated layer from the layout's bases: the pool's threads never touch the core)
      transport_->pool_reader = [this](uint32_t reader, uint32_t key, char* dst) {
        const uint32_t g = uint32_t(std::upper_bound(x_.unit_base.begin(), x_.unit_base.end(), key) -
                                    x_.unit_base.begin()) - 1;
        read_checked(x_.gated[g], int(key - x_.unit_base[g]), dst, nullptr, reader);
      };
      transport_->reader = [this](uint32_t key, char* dst) { transport_->pool_reader(0, key, dst); };
      if (x_.L && x_.landing_chunk)  // chunked landings: the unit's hash fed chunk by chunk, checked at its last one
        transport_->landing_steps = make_landing_steps(x_.landing_chunk);
      // Even whole-unit landings use separate workers and bounce buffers.
      if (x_.disk_queue > 1)
        transport_->pool = std::make_unique<DgReadPool>(x_.disk_queue, x_.landing_queued, x_.landing_chunk != 0,
                                                          hint_readers(x_.L));
      transport_->unit_bytes = x_.unit_bytes;
      // dg_disk_queue_adapt (AUTO only, dg_layout): demand-only reads over a pool of more than one reader
      if (o_.dg_disk_queue_adapt) {
        adapt_ = 2;
        if (!transport_->pool) adapt_why_ = "one reader";
        else if (x_.L) adapt_why_ = "landing blocks";
        else if (x_.disk_prefetch) adapt_why_ = "file prefetches";
        else adapt_ = 1;
      }
      arm_adapt();
    }
    core_ = std::make_unique<DgCore>(c, transport_.get());
    // design rev 3.4 §11.7: the seed (validated, duplicates skipped), then the plan's residents, then key order; place()
    // keeps the first persistent_slots - T distinct keys, and that order is the recency order.
    std::vector<uint32_t> order;
    if (o_.dg_seed_n) {
      require(o_.dg_seed != nullptr, SS_E_INVALID, "device-gated: dg_seed_n > 0 with a null dg_seed");
      for (uint32_t i = 0; i < o_.dg_seed_n; ++i) {
        const ss_dg_unit& e = o_.dg_seed[i];
        require(e.gated >= 0 && uint32_t(e.gated) < G && e.unit >= 0 && uint32_t(e.unit) < core_->units(uint32_t(e.gated)),
                SS_E_INVALID,
                "device-gated: dg_seed entry " + std::to_string(i) + " (" + std::to_string(e.gated) + ", " +
                    std::to_string(e.unit) + ") is out of range");
        order.push_back(core_->key(uint32_t(e.gated), uint32_t(e.unit)));
      }
    }
    o_.dg_seed = nullptr;  // read only during ss_open
    o_.dg_seed_n = 0;
    order.insert(order.end(), x_.residents.begin(), x_.residents.end());
    for (uint32_t k = 0; k < x_.keys; ++k) order.push_back(k);
    core_->place(order, x_.disk_tier ? &x_.disk : nullptr, x_.fixed_keys);
    core_->bind_tiers(tiers);
#ifdef TS_DG_HIP
    transport_->generation = reinterpret_cast<uint64_t*>(words_h + 8);
#endif
    if (o_.dg_prior_len) {  // winpf: validated and copied now, before the service starts (ss.h: Window prefetch)
      require(o_.dg_prior != nullptr, SS_E_INVALID, "device-gated: dg_prior_len > 0 with a null dg_prior");
      core_->set_prior(parse_hint_prior(o_.dg_prior, o_.dg_prior_len, d_, x_.gated));
    }
    o_.dg_prior = nullptr;  // read only during ss_open
    o_.dg_prior_len = 0;
    if (o_.dg_score_profile_len)  // scored eviction: into the context's tables before the service starts
      core_->load_profile(o_.dg_score_profile, o_.dg_score_profile_len, x_.score_identity);
    o_.dg_score_profile = nullptr;  // read only during ss_open
    o_.dg_score_profile_len = 0;
    if (o_.dg_diag) {
      transport_->enable_diag(G);
      core_->set_diag(true);
      // the kernels' stamps: a small mapped buffer of its own (diagnostics only, not billed)
      void* h = nullptr;
      charges_.charge(SS_BUDGET_PINNED, "dg diag stamps", uint64_t(G) * 4 * sizeof(unsigned long long));
#ifdef TS_DG_HIP
      pin(&h, size_t(G) * 4 * sizeof(unsigned long long), coherent, "HIP diag stamps");
      gts_h_ = static_cast<unsigned long long*>(h);
      std::memset(h, 0, size_t(G) * 4 * sizeof(unsigned long long));
      void* d = h;
#else
      ck(cudaHostAlloc(&h, size_t(G) * 4 * sizeof(unsigned long long), cudaHostAllocMapped | cudaHostAllocPortable),
         "cudaHostAlloc (diag stamps)");
      gts_h_ = static_cast<unsigned long long*>(h);
      std::memset(h, 0, size_t(G) * 4 * sizeof(unsigned long long));
      void* d = nullptr;
      ck(cudaHostGetDevicePointer(&d, h, 0), "cudaHostGetDevicePointer (diag stamps)");
#endif
      dev_.gts = static_cast<unsigned long long*>(d);
    }
    diag_.assign(G, LayerDiag{});

    const auto fill_start = Clock::now();
    auto read_start = fill_start;
    DgLoadStats load;
#ifdef TS_DG_HIP
    // Placement may differ from the planned keys when the engine supplies a seed.
    // The slot map is immutable until startup completes. Use the already
    // budgeted reader scratch and disjoint slots, without a host load ring.
    const uint32_t readers = std::max(1u, std::min(x_.disk_queue, x_.bounce_readers));
    std::fprintf(stderr, "dg_load HIP slot readers=%u\n", readers);
    std::atomic<uint32_t> next{0};
    auto fill = [&](uint32_t reader) {
      DgLoadStats local;
      for (;;) {
        const auto k = next.fetch_add(1, std::memory_order_relaxed);
        if (k >= x_.keys) break;
        const auto slot = core_->slot_of(k);
        if (slot >= 0) read_slot(reader, k, slot, &local);
      }
      return local;
    };
    // Futures join on unwinding too, before any captured state is destroyed.
    std::vector<std::future<DgLoadStats>> workers;
    for (uint32_t i = 1; i < readers; ++i)
      workers.push_back(std::async(std::launch::async, fill, i));
    load = fill(0);
    for (auto& worker : workers) {
      const auto local = worker.get();
      load.read_calls += local.read_calls;
      load.read_bytes += local.read_bytes;
      load.bounce_bytes += local.bounce_bytes;
      load.pieces += local.pieces;
      load.hash_seconds += local.hash_seconds;
    }
    load.payload_bytes = uint64_t(x_.keys - core_->file_units()) * x_.unit_bytes;
    load.read_seconds = std::chrono::duration<double>(Clock::now()-fill_start).count();
#else
    uint64_t pipeline_h2d_bytes = 0;
    if (x_.load_serial) {
      std::vector<DgLoadUnit> warm;
      for (uint32_t g = 0; g < G; ++g) {
        const int L = x_.gated[g];
        for (uint32_t u = 0; u < core_->units(g); ++u) {
          const uint32_t k = core_->key(g, u);
          if (core_->slot_of(k) >= 0) {
            read_checked(L, int(u), staging_, &load);
            for (size_t p = 0; p < x_.part_bytes.size(); ++p) {
              ck(cudaMemcpy(at(arena_[p], uint64_t(core_->slot_of(k)) * x_.part_bytes[p]), staging_ + x_.part_offset[p],
                            size_t(x_.part_bytes[p]), cudaMemcpyHostToDevice),
                 "cudaMemcpy (fill)");
              load.h2d_bytes += x_.part_bytes[p];
            }
          } else if (core_->block_of(k) >= 0) {  // (a file home is read when it is fetched)
            warm.push_back({L, int(u), -1, blocks_[size_t(core_->block_of(k))]});
          }
        }
      }
      if (!warm.empty()) {
        const auto host = dg_load_pipeline(d_, warm, {}, 0, 1, o_.direct_io != 0, o_.verify_hash != 0,
                                           {}, {}, &files_);
        load.read_bytes += host.read_bytes;
        load.read_calls += host.read_calls;
        load.hash_seconds += host.hash_seconds;
      }
      load.payload_bytes = uint64_t(x_.keys - core_->file_units()) * x_.unit_bytes;
      load.read_seconds = std::chrono::duration<double>(Clock::now()-fill_start).count();
    } else {
      std::vector<DgLoadUnit> units;
      units.reserve(x_.keys);
      for (uint32_t g = 0; g < G; ++g) {
        for (uint32_t u = 0; u < core_->units(g); ++u) {
          const uint32_t k = core_->key(g, u);
          const int32_t slot = core_->slot_of(k);
          if (slot < 0 && core_->block_of(k) < 0) continue;  // a file home (three-tier): read when it is fetched
          DgLoadUnit unit{x_.gated[g], int(u), slot, nullptr};
          if (slot < 0 && overlap) unit.block = core_->block_of(k);  // resolved when its chunk exists
          else if (slot < 0) unit.host = blocks_[size_t(core_->block_of(k))];
          units.push_back(unit);
        }
      }
      read_start = Clock::now();
      load = dg_load_pipeline(d_, units, ring.buffers, x_.load_buffer_bytes, x_.load_readers,
          o_.direct_io != 0, o_.verify_hash != 0,
          [&](size_t i) {
            thread_local int bound_dev = -1;
            if (bound_dev != device_) {
              ck(cudaSetDevice(device_), "startup reader device");
              bound_dev = device_;
            }
            ck(cudaEventSynchronize(ring.events[i]), "startup buffer reuse");
          },
          [&](size_t i, const std::vector<DgLoadCopy>& copies) {
            if (!copies.empty()) {
#if !defined(TS_DG_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
              if (copies.size() > 1) {
                std::vector<void*> dsts;
                std::vector<const void*> srcs;
                std::vector<size_t> sizes;
                dsts.reserve(copies.size());
                srcs.reserve(copies.size());
                sizes.reserve(copies.size());
                for (const auto& cpy : copies) {
                  dsts.push_back(at(arena_[cpy.part], uint64_t(cpy.slot) * cpy.bytes));
                  srcs.push_back(cpy.data);
                  sizes.push_back(size_t(cpy.bytes));
                  pipeline_h2d_bytes += cpy.bytes;
                }
                cudaMemcpyAttributes attr{};
                attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
                size_t attr_idx = 0;
                const cudaError_t err = cudaMemcpyBatchAsync(
                    dsts.data(), srcs.data(), sizes.data(), copies.size(),
                    &attr, &attr_idx, 1, ring.stream);
                if (err != cudaSuccess) {
                  cudaGetLastError();
                  for (size_t k = 0; k < copies.size(); ++k)
                    ck(cudaMemcpyAsync(dsts[k], srcs[k], sizes[k], cudaMemcpyHostToDevice, ring.stream),
                       "startup H2D");
                }
              } else {
                const auto& cpy = copies[0];
                ck(cudaMemcpyAsync(at(arena_[cpy.part], uint64_t(cpy.slot) * cpy.bytes), cpy.data,
                                   size_t(cpy.bytes), cudaMemcpyHostToDevice, ring.stream), "startup H2D");
                pipeline_h2d_bytes += cpy.bytes;
              }
#else
              for (const auto& cpy : copies) {
                ck(cudaMemcpyAsync(at(arena_[cpy.part], uint64_t(cpy.slot)*cpy.bytes), cpy.data,
                                   size_t(cpy.bytes), cudaMemcpyHostToDevice, ring.stream), "startup H2D");
                pipeline_h2d_bytes += cpy.bytes;
              }
#endif
            }
            ck(cudaEventRecord(ring.events[i], ring.stream), "startup buffer event");
          }, &files_, block_alloc_.get());
      if (overlap) {  // the join: every block exists (or the helper's error is the open's)
        const auto a = std::move(block_alloc_);
        a->finish(&chunks_, &blocks_);
        pinned_alloc_s += a->seconds();
        print_pinned(std::chrono::duration<double>(a->done_at()-start).count());
      }
      std::fprintf(stderr, "dg_load overlap_alloc=%d pinned_alloc_wait_s=%.6f resident_done_s=%.6f\n", overlap ? 1 : 0,
                   load.alloc_wait_seconds, std::chrono::duration<double>(read_start-start).count()+load.resident_seconds);
      load.h2d_bytes = pipeline_h2d_bytes;
      ck(cudaStreamSynchronize(ring.stream), "startup H2D done");
    }
#endif
    const double read_done = std::chrono::duration<double>(read_start-start).count()+load.read_seconds;
    std::fprintf(stderr, "dg_load expert_read_done_s=%.6f payload_bytes=%llu read_bytes=%llu read_calls=%llu read_s=%.6f read_GBps=%.3f payload_GBps=%.3f h2d_bytes=%llu h2d_done_s=%.6f bounce_bytes=%llu hash_s=%.6f\n",
                 read_done, (unsigned long long)load.payload_bytes,
                 (unsigned long long)load.read_bytes, (unsigned long long)load.read_calls,
                 load.read_seconds, load.read_seconds > 0 ? double(load.read_bytes)/load.read_seconds/1e9 : 0,
                 load.read_seconds > 0 ? double(load.payload_bytes)/load.read_seconds/1e9 : 0,
                 (unsigned long long)load.h2d_bytes, elapsed(),
                 (unsigned long long)load.bounce_bytes, load.hash_seconds);
    for (size_t i = 0; i < files_.size(); ++i)
      std::fprintf(stderr, "dg_load source=%llu direct=%d\n", (unsigned long long)i, files_[i]->physical_direct() ? 1 : 0);
#ifndef TS_DG_HIP
    ring.release();
#endif
    transport_->upload_table(core_->table().data(), x_.keys);
    core_->check();
    steps_.init(G);
    // Every stats buffer sized once: folding and publishing never allocate.
    fold_l_.assign(G, DgLayerCounts{});
    prev_l_.assign(G, DgLayerCounts{});
    base_l_.assign(G, DgLayerCounts{});
    hook_fwd_.assign(d_.layers.size(), ss_layer_stats{});
    pending_.layers.assign(d_.layers.size(), ss_layer_stats{});
    snap_.layers.assign(d_.layers.size(), ss_layer_stats{});
    fold();  // the open's state: zero counters, the free slots and blocks
    base_ = fold_;
    std::copy(fold_l_.begin(), fold_l_.end(), base_l_.begin());

    // The service.
    DgServiceConfig sc;
    sc.max_ids = x_.B;
    sc.timeout = std::chrono::milliseconds(o_.dg_wait_timeout_ms);
    sc.boost = int(o_.dg_service_boost);
    sc.diag = o_.dg_diag != 0;
    const int dev = device_;
#ifdef TS_DG_HIP
    sc.bind = [dev] { ck(hipSetDevice(dev), "hipSetDevice (service)"); };
#else
    sc.bind = [dev] { ck(cudaSetDevice(dev), "cudaSetDevice (service)"); };
#endif
    svc_ = std::make_unique<DgService>(core_.get(), m_, sc);
    svc_->start();
    std::fprintf(stderr, "dg_load total_s=%.6f\n", elapsed());
  }

  // Close (design §5): stop and join the service first; free only when the device is known to be done with the
  // last token; otherwise keep every allocation an outstanding operation may reach.
  void close() noexcept {
    if (closed_) return;
    closed_ = true;
    if (m_.host_abort) dg_store_release(m_.host_abort, 1);
    if (svc_) svc_->stop_join();
    bool device_done = !device_busy_;  // also after an ss_end that failed before seeing the end kernel
    if (!device_done && m_.done)
      device_done = wait_seq(m_.done, seq_, std::chrono::milliseconds(uint64_t(o_.dg_wait_timeout_ms) + 5000)) != kBefore;
    // a step that began and has not ended (outside any pair) may still reach the memory
    if (device_done && m_.began && int32_t(dg_load_acquire(m_.began) - dg_load_acquire(m_.done)) > 0) {
      const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(uint64_t(o_.dg_wait_timeout_ms) + 5000);
      while (int32_t(dg_load_acquire(m_.began) - dg_load_acquire(m_.done)) > 0 && std::chrono::steady_clock::now() < end)
        std::this_thread::yield();
      device_done = int32_t(dg_load_acquire(m_.began) - dg_load_acquire(m_.done)) <= 0;
    }
    release_all(device_done);
  }

  void release_all(bool free_memory) noexcept {
    if (!free_memory) {
      std::fprintf(stderr,
                   "strix-stream device-gated: closing while token %u may still run on the device: its arena, tables, "
                   "control words and pinned blocks are left allocated\n",
                   unsigned(seq_));
      // the disk readers use this context's files and options: queued reads are dropped and running ones joined now,
      // while those are alive (their staging blocks stay allocated with the rest)
      if (transport_) transport_->pool.reset();
      svc_.release();     // NOLINT: deliberately leaked with the memory it references
      core_.release();
      transport_.release();
      charges_.forget();  // the memory stays allocated: so do its charges
      return;
    }
    // dg_wb_defer, healthy or poisoned: no new copy here (noexcept, the device may be failing). Write-backs nothing was
    // submitted for are dropped (their blocks are freed below, never read); submitted copies, whole or partial, finish
    // in drain_all before any memory is freed. (A healthy drain that submits them all is DgCore::drain.)
    if (core_) core_->abandon_writebacks();
    if (transport_) transport_->drain_all();
    svc_.reset();
    core_.reset();
    transport_.reset();
#ifdef TS_DG_HIP
    for (size_t p = 0; p < arena_.size(); ++p) {
      if (o_.direct_io) io_free(arena_[p], size_t(uint64_t(x_.slots) * x_.part_bytes[p]));
      else (void)hipHostFree(arena_[p]);
    }
    gpu_arena_.clear();
    arena_.clear();
    if (slot_of_) (void)hipHostFree(slot_of_);
    if (ctl_) (void)hipHostFree(ctl_);
    if (mapped_) (void)hipHostFree(mapped_);
    for (void* c : chunks_) o_.direct_io ? io_free(c, size_t(x_.host_stride)) : (void)hipHostFree(c);
    if (staging_) o_.direct_io ? io_free(staging_, size_t(x_.staging_bytes)) : (void)hipHostFree(staging_);
    if (gts_h_) (void)hipHostFree(gts_h_);
    if (lease_dev_) (void)hipHostFree(lease_dev_);
    if (lease_pin_) (void)hipHostFree(lease_pin_);
    lease_dev_ = nullptr;
    lease_pin_ = nullptr;
#else
    for (char* a : arena_) cudaFree(a);
    arena_.clear();
    if (slot_of_) cudaFree(slot_of_);
    if (ctl_) cudaFree(ctl_);
    if (mapped_) cudaFreeHost(mapped_);
    for (void* c : chunks_) cudaFreeHost(c);
    if (staging_) cudaFreeHost(staging_);
    if (gts_h_) cudaFreeHost(gts_h_);
    if (lease_dev_) cudaFree(lease_dev_);
    if (lease_pin_) cudaFreeHost(lease_pin_);
    lease_dev_ = nullptr;
    lease_pin_ = nullptr;
#endif
    slot_of_ = nullptr;
    ctl_ = nullptr;
    mapped_ = nullptr;
    staging_ = nullptr;
    gts_h_ = nullptr;
    dev_.gts = nullptr;
    chunks_.clear();
  }

  const Desc& d_;
  ss_options o_;
  DgLayout x_;
  BudgetCharges charges_;  // ss_options.budget (none when NULL): released after release_all frees the memory
  int device_ = 0;
  std::string weight_dirs_;
  std::vector<std::unique_ptr<SourceFile>> files_;
  std::vector<std::unique_ptr<DgBounce>> bounces_;  // per reader (read_unit), pageable
  uint32_t module_loading_ = 0;                       // ss_dg_stats.cuda_module_loading (0 unknown, 1 eager, 2 lazy)
  std::vector<std::string> notices_;                  // the open's notices (the stats JSON)
  char* staging_ = nullptr;
#ifdef TS_DG_HIP
  std::vector<char*> gpu_arena_;
#endif
  std::vector<char*> arena_;
  int32_t* slot_of_ = nullptr;
  uint32_t* ctl_ = nullptr;
  void* mapped_ = nullptr;
  DgMapped m_;
  dgk::Dev dev_;
  std::vector<void*> chunks_;
  std::unique_ptr<DgBlockAlloc> block_alloc_;  // the overlap's helper, during the open only
  std::vector<char*> blocks_;
  std::unique_ptr<DeviceTransport> transport_;
  std::unique_ptr<DgCore> core_;
  // dg_disk_queue_adapt: 0 off, 1 adapting (the pool's controller), 2 declined (adapt_why_)
  uint32_t adapt_ = 0;
  const char* adapt_why_ = "";
  void arm_adapt() {
    if (adapt_ == 1) transport_->pool->set_adapt(std::make_unique<DgDepthCtl>(x_.disk_queue));
  }
  std::unique_ptr<DgService> svc_;
  DgSteps steps_;  // keeps, held resident sets, the exported layers, the export flags' expected values
  // dg_diag: the last token's per-layer device timings (-1 = not measured)
  struct LayerDiag {
    double dma_ms = -1, dma_first_ms = -1, wb_left_ms = -1, gpu_wait_us = -1, gpu_export_ready_us = -1;
  };
  std::vector<LayerDiag> diag_;
  bool timeline_valid_ = false;
  unsigned long long* gts_h_ = nullptr;  // dg_diag: the kernels' mapped stamps (dgk::Dev::gts), 4 per gated layer
  DgStats fold_, base_;
  std::vector<DgLayerCounts> fold_l_, prev_l_, base_l_;
  std::vector<ss_layer_stats> hook_fwd_;
  Published pending_;
  uint32_t fold_free_slots_ = 0, fold_free_blocks_ = 0, min_free_blocks_ = UINT32_MAX;
  uint64_t fold_wb_outstanding_ = 0;
  uint64_t fold_disk_units_ = 0, fold_backed_units_ = 0;  // three-tier gauges at the last fold
  uint32_t fold_ring_slots_ = 0;                          // layer leases: ring slots reserved at the last fold
  int32_t* lease_dev_ = nullptr;                          // layer leases: the maps (device) and their staging
  int32_t* lease_pin_ = nullptr;
  ss_stats_hook hook_ = nullptr;
  void* hook_user_ = nullptr;
  mutable std::atomic<bool> snap_armed_{false};
  mutable std::mutex snap_mu_;
  Published snap_;  // guarded by snap_mu_
  uint32_t seq_ = 0;
  bool in_token_ = false, device_busy_ = false, poisoned_ = false, closed_ = false, skip_edge_ = false;
  bool layer_token_ = false;  // the open (or last) token is a layer token (ss_dg_begin_layer)
};

}  // namespace

#endif

#ifdef TS_DG_HIP
std::unique_ptr<DgCtx> open_hip_dg_ctx(const Desc& d, const Plan& p, const ss_options& o) {
  return std::make_unique<DeviceDgCtx>(d, p, o);
}
#else
std::unique_ptr<DgCtx> open_dg_ctx(const Desc& d, const Plan& p, const ss_options& o) {
#ifdef SS_WITH_HIP
  if (o.backend == SS_BACKEND_HIP) return open_hip_dg_ctx(d, p, o);
#endif
#ifdef SS_WITH_CUDA
  if (o.backend == SS_BACKEND_CUDA) return std::make_unique<DeviceDgCtx>(d, p, o);
#endif
  (void)dg_layout(d, p, o);
  fail(SS_E_UNSUPPORTED, "device-gated: needs the CUDA backend or HIP backend enabled for the selected device");
}
#endif

}  // namespace ts
