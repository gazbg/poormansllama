#pragma once

// Default logical batch (-b) of the server with --lm-prefill (private fork). Pure arithmetic: no ggml, no CUDA, so a host test covers it (tests/test-layer-streaming-lm-batch.cpp).
//
// WHY. A layer-major pass reads every expert bank ONCE per decode call, and the server hands a prompt over in calls of at most n_batch tokens. DeepSeek V4.1 keeps its 132 GB of banks out of
// memory, so every call is one full sweep of the disk (46-47 s from 187 to ~10.6k tokens, plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 11.13). With the --lm-prefill default of 16,384 a
// 25k-token prompt takes two sweeps (round 145: 99.7 / 100.5 s against 54.3 / 54.1 s in one pass), a 100k prompt seven; measured 2026-11-23 (11.16): one pass over 100k tokens 230.8 s against 285.5 s
// through -b 32768 (four passes plus a tail). The server already WARNS when -b is below the context; this chooses the default so that the warning is not needed.
//
// RULE. Only DeepSeek V4.1 and Laguna (the pass is bound by one sweep of the expert banks from disk: 132 GB, 22.6 s for Laguna's 64 GB, plan 12.34), only with -np 1, only when neither -b nor --lm-prefill-batch was given (the incoming batch is still the 16,384 default), only without --lm-prefill-canonical (it needs
// -b to be a multiple of its chunk size), and only when the context is longer than the current batch: the batch becomes min(context, cap). Everything else returns the batch unchanged.
// -np 1 only: with several sequences the pass declines its batches (one KV stream per sequence, plan 12.22), so a bigger batch would only block the server loop for longer on the ordinary path.
// The cap bounds the WORST batch: a prompt of that many tokens takes the pinned host-slab mode of the pass (about 8 GB per 100k tokens measured in 11.16, ~10.5 GB at the cap, plus the bank ring);
// the slab is sized per batch, not per context, so a long context with short prompts costs nothing, and a prompt longer than the cap simply takes one more sweep. If the pinned allocation fails the
// batch takes the ordinary path (a loud decline, not a wrong answer).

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
