#pragma once

// Default logical batch (-b) of the server with --lm-prefill (private fork). Pure arithmetic: no ggml, no CUDA, so a host test covers it (tests/test-layer-streaming-lm-batch.cpp).
//
// WHY. A layer-major pass reads every expert bank ONCE per decode call, and the server hands a prompt over in calls of at most n_batch tokens. DeepSeek V4.1 keeps its 132 GB of banks out of
// memory, so every call is one full sweep of the disk (46-47 s from 187 to ~10.6k tokens, plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 11.13). With the --lm-prefill default of 16,384 a
// 24k-token prompt takes two sweeps, a 100k prompt seven; measured 2026-11-23 (11.16): one pass over 100k tokens 230.8 s against 285.5 s through -b 32768 (four passes plus a tail). The server
// already WARNS when -b is below the context; this chooses the default so that the warning is not needed.
//
// RULE. Only DeepSeek V4.1, only when -b was not given, only without --lm-prefill-canonical (it needs -b to be a multiple of its chunk size), and only when the context is longer than the
// current -b: the batch becomes min(context, cap). An explicit -b is never touched and any other architecture keeps its default. The cap bounds the pinned host slab of a pass (about 8 GB per
// 100k tokens measured in 11.16), so a 262k context does not ask for a 20 GB pinned slab for a prompt that is not that long: a longer prompt simply takes one more sweep.

#include <algorithm>
#include <cstdint>

namespace llama_lm_batch {

constexpr int32_t V41_CAP_TOKENS = 131072;

inline int32_t default_batch(bool is_v41, bool n_batch_set, bool canonical, int32_t n_batch, int32_t n_ctx, int32_t cap = V41_CAP_TOKENS) {
    if (!is_v41 || n_batch_set || canonical || n_ctx <= n_batch || cap <= n_batch) {
        return n_batch;
    }
    return std::min(n_ctx, cap);
}

} // namespace llama_lm_batch
