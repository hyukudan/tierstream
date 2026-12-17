// CUDA backend (discrete GPU: RTX PRO 6000, 4090, any CUDA card). Resident pool and stream ring in VRAM, pinned host
// tier and staging ring in cudaHostAlloc memory, two non-blocking H2D streams joined at forward boundaries.
#include <cuda_runtime.h>

#include <string>

#include "backend.hpp"
#include "errors.hpp"

namespace ts {
namespace {

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    fail(e == cudaErrorMemoryAllocation ? SS_E_NOMEM : SS_E_BACKEND,
         std::string("cuda: ") + what + ": " + cudaGetErrorString(e));
}

class CudaBackend final : public Backend {
 public:
  explicit CudaBackend(int device) : device_(device) {
    ck(cudaSetDevice(device_), "cudaSetDevice");
    ck(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    try {
      ck(cudaStreamCreateWithFlags(&secondary_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
      ck(cudaEventCreateWithFlags(&joined_, cudaEventDisableTiming), "cudaEventCreateWithFlags");
    } catch (...) {
      if (secondary_) cudaStreamDestroy(secondary_);
      cudaStreamDestroy(copy_);
      throw;
    }
  }
  void* secondary_copy_stream() override { return secondary_; }
  void join_copies() override {
    event_record(joined_, secondary_);
    stream_wait(nullptr, joined_);
  }
  void* writeback_stream() override {
    if (!wb_) {
      ck(cudaSetDevice(device_), "cudaSetDevice");
      ck(cudaStreamCreateWithFlags(&wb_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    }
    return wb_;
  }
  ~CudaBackend() override {
    cudaSetDevice(device_);
    if (wb_) {
      cudaStreamSynchronize(wb_);
      cudaStreamDestroy(wb_);
    }
    cudaStreamSynchronize(secondary_);
    cudaStreamDestroy(secondary_);
    cudaEventDestroy(joined_);
    if (copy_) {
      cudaStreamSynchronize(copy_);
      cudaStreamDestroy(copy_);
    }
  }
  const char* name() const override { return "cuda"; }
  bool unified() const override { return false; }
  void bind_thread() override { ck(cudaSetDevice(device_), "cudaSetDevice"); }

  void* alloc_device(size_t bytes) override {
    ck(cudaSetDevice(device_), "cudaSetDevice");
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes ? bytes : 1), "cudaMalloc");
    return p;
  }
  void free_device(void* p) override {
    if (p) cudaFree(p);
  }
  void* alloc_pinned(size_t bytes) override {
    ck(cudaSetDevice(device_), "cudaSetDevice");
    void* p = nullptr;
    ck(cudaHostAlloc(&p, bytes ? bytes : 1, cudaHostAllocPortable), "cudaHostAlloc");
    return p;
  }
  void free_pinned(void* p) override {
    if (p) cudaFreeHost(p);
  }

  void* event_create() override {
    cudaEvent_t e = nullptr;
    ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
    return e;
  }
  void event_destroy(void* ev) override {
    if (ev) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
  }
  void event_record(void* ev, void* stream) override {
    ck(cudaEventRecord(static_cast<cudaEvent_t>(ev), s(stream)), "cudaEventRecord");
  }
  void event_sync(void* ev) override {
    if (ev) ck(cudaEventSynchronize(static_cast<cudaEvent_t>(ev)), "cudaEventSynchronize");
  }
  void stream_wait(void* stream, void* ev) override {
    if (ev) ck(cudaStreamWaitEvent(s(stream), static_cast<cudaEvent_t>(ev), 0), "cudaStreamWaitEvent");
  }
  void copy_h2d(void* dst, const void* src, size_t n, void* stream) override {
    ck(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s(stream)), "cudaMemcpyAsync H2D");
  }
  void copy_d2h(void* dst, const void* src, size_t n, void* stream) override {
    ck(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, s(stream)), "cudaMemcpyAsync D2H");
  }
  void copy_d2d(void* dst, const void* src, size_t n, void* stream) override {
    ck(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, s(stream)), "cudaMemcpyAsync D2D");
  }
  void stream_sync(void* stream) override {
    if (!stream) ck(cudaStreamSynchronize(secondary_), "cudaStreamSynchronize (secondary)");
    ck(cudaStreamSynchronize(s(stream)), "cudaStreamSynchronize");
  }

 private:
  // nullptr = the library's copy stream. The engine's legacy default stream must be passed as cudaStreamLegacy
  // (0 would be read as "copy stream").
  cudaStream_t s(void* stream) const { return stream ? static_cast<cudaStream_t>(stream) : copy_; }

  int device_;
  cudaStream_t copy_ = nullptr, secondary_ = nullptr;
  cudaEvent_t joined_ = nullptr;
  cudaStream_t wb_ = nullptr;
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend(int device) { return std::make_unique<CudaBackend>(device); }

}  // namespace ts
