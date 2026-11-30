#pragma once

// Default logical batch (-b) of the server with --lm-prefill: each decode call sweeps every expert bank once, so a short batch costs extra disk sweeps (plans 11.13, 11.16, 12.32, 12.34).
// V4.1 and Laguna, -np 1, no -b / --lm-prefill-batch / --lm-prefill-canonical: min(context, cap). The cap bounds the pinned host slab. Pure arithmetic, host-tested.

#include <algorithm>
#include <cstdint>

namespace llama_lm_batch {

constexpr int32_t V41_CAP_TOKENS = 131072;
constexpr int32_t LM_PREFILL_BATCH_DEFAULT = 16384;   // common_params::lm_prefill_batch (common/common.h): the batch --lm-prefill uses when -b is not given

inline int32_t default_batch(bool sweep_bound, bool n_batch_set, bool canonical, int32_t n_parallel, int32_t n_batch, int32_t n_ctx, int32_t cap = V41_CAP_TOKENS) {
    // sweep_bound: DeepSeek V4.1 or Laguna (see the comment above)
    if (!sweep_bound || n_batch_set || canonical || n_parallel != 1 || n_batch != LM_PREFILL_BATCH_DEFAULT || n_ctx <= n_batch || cap <= n_batch) {
        return n_batch;
    }
    return std::min(n_ctx, cap);
}

} // namespace llama_lm_batch
