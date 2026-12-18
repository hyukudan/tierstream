#pragma once
#include "ts.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { DG_READY_GATE_UP = 1, DG_READY_FULL = 3 };

/* Optional asynchronous consumers return a fence covering ALL their uses.
 * TierStream calls wait once before recycling the host buffer, including on
 * abort/error. Return {NULL,NULL} for synchronous use. Neither callback may
 * throw or reenter the context. Callbacks for distinct reads may overlap. */
typedef struct ts_dg_fence {
  void (*wait)(void*);
  void* data;
} ts_dg_fence;

/* Chunked disk landings only. The read-only host prefix (not device memory)
 * is identified by (context, generation), even when addresses are reused.
 * GATE_UP is provisional until FULL passes any whole-unit hash. A failed
 * or cancelled read may never send FULL. Never commit provisional results.
 * Register between tokens before submitting reads. Keep user alive through
 * close. gate_up_bytes = 2 * (unit_bytes / 3) for equal gate, up, down.
 * Use a part boundary or an aligned cut outside verified stripe interiors.
 * A null callback disables notifications for subsequent submissions. */
typedef ts_dg_fence (*ts_dg_matrix_callback)(void* user, int layer, int unit,
    uint64_t generation, unsigned mask, const void* host, uint64_t ready_bytes);
TS_API ss_status ts_dg_set_matrix_callback(ss_ctx* ctx, uint64_t gate_up_bytes,
                                         ts_dg_matrix_callback callback, void* user);
/* The two ordered lists must partition the unit exactly. Each nonempty
 * span uses logical host offsets. Interior cuts obey the prefix rules.
 * Lists are copied. At GATE_UP only early ranges are readable and ready_bytes
 * is their SUM. Use the prefix setter with a null callback to unregister. */
typedef struct ts_dg_matrix_span { uint64_t offset, bytes; } ts_dg_matrix_span;
TS_API ss_status ts_dg_set_matrix_spans(ss_ctx* ctx,
    const ts_dg_matrix_span* early, unsigned n_early,
    const ts_dg_matrix_span* late, unsigned n_late,
    ts_dg_matrix_callback callback, void* user);
#ifdef __cplusplus
}
#endif
