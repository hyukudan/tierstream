# Modular MoE placement

Include `tierstream/recipes/moe_tiers.hpp` and link TierStream. The CUDA and HIP
planners take free bytes after engine allocations. Use an expert-only descriptor
with one common unit size, as required by the device-gated runtime. Layer widths
may differ. Omitted geometry comes from the descriptor. For EP, pass the local
descriptor and local keys, set `rank` and `world`, and optionally set `experts`
to the global width. `plan_uma_ep` returns the contiguous equal slice.

```cpp
#include "tierstream/recipes/moe_tiers.hpp"
#include "tierstream/residency_seed.hpp"

// input is the seed stream, digest is the expected model SHA-256.
std::vector<uint32_t> widths;
for (int l = 0; l < ts_desc_n_layers(desc); ++l)
  widths.push_back(uint32_t(ts_desc_layer_units(desc, l)));
auto seed = tierstream::read_residency_seed(input, digest, widths);
tierstream::moe::MoeTierConfig config;
config.fixed_ids = seed.pinned;
config.weights = layer_weights;
ts_budget budget{};
ts_options options{};
ts_plan* plan = nullptr;
auto status = tierstream::moe::plan_uma(desc, free_uma, seed.order(),
                                       budget, options, &plan, max_rows, config);
```

For CUDA use `plan_discrete(desc, free_device, free_host, seed.order(), budget,
options, &plan, max_rows, profile, config)`. Pass the returned plan directly
to `ts_open` on success and release it with `ts_plan_free`. The in-memory plan
owns its permanent keys. Plan-v1 JSON carries only tier assignments, so reapply
the seed when rebuilding a plan. The legacy wrappers retain their device presets.

Use either `pin_planned = N` to fix the first N ranked keys or `fixed_ids` for
a specific set. They consume resident capacity first and take priority over
any runtime seed. Positive layer weights apportion the remaining device and
host slots separately by highest averages. Empty weights preserve global rank.
Host `TS_TIER_PINNED` entries remain evictable. Set `landings` for active landing
blocks or also set `reserve_only` to reserve UMA space for later activation.

## Seed files

`write_residency_seed(output, seed)` emits a header of the following form.

```text
tierstream-residency-v2 sha256=<64 hex digits> layers=3 experts=2,5,1 pinned=1 n=2
2:0
1:1
0:0
```

A single expert count denotes uniform layers. The first optional `pinned`
entries are permanent and the next `n` entries are ranked hottest first.
IDs are zero-based. The C++ vectors use flat keys in descriptor order.
`order()` appends unranked keys in model order. The reader also accepts
`ds41-residency-v1` with uniform widths and whitespace-separated flat keys.

## Multi-drive stripes

```powershell
python tools/stripe_ranges_v3.py --desc C:/model/desc.json --drives "C:/model:3.5,E:/stripe:5.5,D:/stripe:7" --guard-layers 0,1,13,14 --guard-exclude 2 --ts-stripe build-cuda/ts-stripe.exe
```

Drive zero holds the complete primary. Relative source paths resolve under
that directory. Use one to eight distinct locations and positive speeds.
Each secondary must be on a different volume from the primary. The generator
supports contiguous single-part packed expert banks, including files shared
by multiple layers. Each source needs one uniform stride compatible with
stripe-v2's eight sector-aligned extents. Repack split tensors first.

Weighted credits carry across experts and sources. Guard layers have their
own credits and exclude the slowest drive by default. Override with a
comma-separated list of drive indices. For Engram layer L, include L and
L−1 when present. An optional eight-index `--schedule` overrides normal
credits per expert. The native writer also accepts a `schedule` array in
stripe-ranges-v2. Each secondary manifest is published atomically by
`ts-stripe make`. A failure can leave completed manifests in place.
