// The GPU test compiled as HIP (ts-test-hip): the same source as ts-test-cuda, through tests/gpu_runtime.hpp.
#include "test_cuda.cu"

#include "dg_fixture.hpp"
#include "tierstream/ts.h"

namespace {
__global__ void read_slot_bytes(ts_dg_device_view view, uint32_t g, const int32_t* ids, uint8_t* out, uint64_t stride) {
  out += blockIdx.x * stride;
  const int32_t id = ids[blockIdx.x];
  const int32_t slot = ts_dg_slot(&view, g, id);
  if (ts_dg_slot_if_ready(&view, g, id) != slot) return;
  for (uint32_t p = 0; p < view.n_parts; ++p) {
    const auto& part = view.parts[p];
    const auto* src = static_cast<const uint8_t*>(part.base) + uint64_t(slot) * part.stride;
    for (uint64_t i = threadIdx.x; i < part.bytes; i += blockDim.x) out[i] = src[i];
    out += part.bytes;
  }
}

// Exercise repeated reuse, including launches with STRIX_TS_HIP_SLOT_MEM=noncoherent.
TEST(hip_device_gated_disk) {
  sstest::DgModel m("hip-dg", 3, 32);
  const auto json = m.json_hashed();
  ts_desc* d = nullptr;
  ts_plan* plan = nullptr;
  ts_ctx* ctx = nullptr;
  ts_budget b;
  ts_options o;
  sstest::dg_budget(b, m, 2, 4);
  b.tier_mode = TS_TIER_MODE_INCLUSIVE;
  b.host_pinned_bytes = 0;
  b.host_spare_units = 0;
  sstest::dg_options(o, 4, TS_BACKEND_HIP);
  o.dg_disk_tier = o.dg_disk_prefetch = 1;
  o.dg_disk_queue = 4;
  o.policy = TS_POLICY_SCORED;
  auto tiers = m.tiers(2);
  for (auto& t : tiers) if (t == TS_TIER_PINNED) t = TS_TIER_DISK;
  CHECK_OK(ts_desc_from_json(json.data(), json.size(), &d));
  CHECK_OK(ts_plan_from_tiers(d, &b, tiers.data(), tiers.size(), &plan));
  CHECK_OK(ts_open(d, &b, plan, &o, &ctx));
  if (ctx) {
    hipStream_t stream = nullptr;
    CU(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    ts_dg_device_view view{};
    CHECK_OK(ts_dg_get_device_view(ctx, &view));
    int32_t* ids = nullptr;
    uint8_t* bytes = nullptr;
    std::vector<uint8_t> got(m.unit() * 4 * m.G);
    CU(hipMalloc(&ids, 4 * sizeof(int32_t)));
    CU(hipMalloc(&bytes, got.size()));
    for (int step = 0; step < 32; ++step) {
      int32_t route[4] = {0, (step * 3 + 1) % 32, (step * 3 + 2) % 32, (step * 3 + 3) % 32};
      CU(hipMemcpy(ids, route, sizeof route, hipMemcpyHostToDevice));
      CHECK_OK(ts_begin(ctx, nullptr, 0));
      CHECK_OK(ts_dg_enqueue_begin(ctx, stream));
      for (int g = 0; g < m.G; ++g) {
        const bool predict = g + 1 < m.G;
        CHECK_OK(ts_dg_enqueue_export(ctx, g, ids, 4, predict ? 4 : 0, stream));
        if (predict) CHECK_OK(ts_dg_enqueue_predict(ctx, g, ids, 4, stream));
        CHECK_OK(ts_dg_enqueue_wait(ctx, g, stream));
        read_slot_bytes<<<4, 128, 0, stream>>>(view, g, ids, bytes + 4 * g * m.unit(), m.unit());
      }
      CHECK_OK(ts_dg_enqueue_end(ctx, stream));
      CHECK_OK(ts_end(ctx));
      CU(hipStreamSynchronize(stream));
      CU(hipMemcpy(got.data(), bytes, got.size(), hipMemcpyDeviceToHost));
      for (int g = 0; g < m.G; ++g)
        for (int i = 0; i < 4; ++i) {
          const auto expected = m.bytes(g, route[i]);
          CHECK(std::memcmp(got.data() + (4 * g + i) * m.unit(), expected.data(), expected.size()) == 0);
        }
    }
    CU(hipFree(bytes));
    CU(hipFree(ids));
    CU(hipStreamDestroy(stream));
  }
  ts_close(ctx);
  ts_plan_free(plan);
  ts_desc_free(d);
}
}  // namespace
