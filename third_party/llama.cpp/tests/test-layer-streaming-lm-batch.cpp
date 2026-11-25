// Host-only test of the --lm-prefill default batch (include/llama-lm-batch.h, plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 12.32).
//
// WHAT IT PROVES. (1) DeepSeek V4.1 without -b gets min(context, cap) when the context is longer than the current batch (the measured case: -c 114688 -> 114688; -c 262144 -> 131072; -c 24576 -> 24576).
// (2) Nothing else changes: an explicit -b, another architecture, --lm-prefill-canonical, a context not longer than the batch, an unknown context (0) and a cap not above the batch all return the batch
// unchanged. (3) The result never exceeds the cap and never falls below the incoming batch. Negative controls: the broken rule that ignores 'was -b given' would overwrite an explicit -b, the broken rule
// that ignores the architecture would change Qwen: both are evaluated here and must DIFFER from the real rule on the cases that expose them.
// WHAT IT DOES NOT PROVE. That the server calls it, or that the larger batch is faster: that is the A/B of the plan (24k needle prompt, one pass against two).

#include "llama-lm-batch.h"

#include <cstdio>

static int n_fail = 0;

#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
            ++n_fail;                                       \
        }                                                   \
    } while (0)

using llama_lm_batch::default_batch;

// broken variants for the negative controls
static int32_t broken_ignores_explicit(bool is_v41, bool, bool canonical, int32_t n_batch, int32_t n_ctx, int32_t cap) {
    return default_batch(is_v41, false, canonical, n_batch, n_ctx, cap);
}
static int32_t broken_ignores_arch(bool, bool n_batch_set, bool canonical, int32_t n_batch, int32_t n_ctx, int32_t cap) {
    return default_batch(true, n_batch_set, canonical, n_batch, n_ctx, cap);
}

int main() {
    const int32_t DEF = 16384;   // the --lm-prefill default when -b is not given

    // (1) the cases that matter
    CHECK(default_batch(true, false, false, DEF, 114688) == 114688, "ctx 114688 -> one pass over the whole context");
    CHECK(default_batch(true, false, false, DEF, 262144) == 131072, "ctx 262144 is capped at 131072");
    CHECK(default_batch(true, false, false, DEF, 24576) == 24576, "ctx 24576 -> 24576");
    CHECK(default_batch(true, false, false, DEF, 131072) == 131072, "ctx at the cap");
    CHECK(default_batch(true, false, false, DEF, 16385) == 16385, "one token above the default");

    // (2) nothing else changes
    CHECK(default_batch(true, true, false, DEF, 114688) == DEF, "an explicit -b is never touched");
    CHECK(default_batch(true, true, false, 32768, 262144) == 32768, "an explicit -b 32768 stays");
    CHECK(default_batch(false, false, false, DEF, 114688) == DEF, "another architecture keeps its default");
    CHECK(default_batch(true, false, true, DEF, 114688) == DEF, "canonical mode keeps -b (a multiple of its chunk)");
    CHECK(default_batch(true, false, false, DEF, DEF) == DEF, "context equal to the batch");
    CHECK(default_batch(true, false, false, DEF, 8192) == DEF, "context below the batch");
    CHECK(default_batch(true, false, false, DEF, 0) == DEF, "unknown context (0)");
    CHECK(default_batch(true, false, false, DEF, -1) == DEF, "negative context");
    CHECK(default_batch(true, false, false, DEF, 114688, DEF) == DEF, "cap equal to the batch");
    CHECK(default_batch(true, false, false, DEF, 114688, 100) == DEF, "cap below the batch");

    // (3) bounds over a sweep
    for (int32_t ctx = 0; ctx <= 300000; ctx += 997) {
        const int32_t b = default_batch(true, false, false, DEF, ctx);
        CHECK(b >= DEF, "never below the incoming batch (ctx %d -> %d)", ctx, b);
        CHECK(b <= 131072 || b == DEF, "never above the cap (ctx %d -> %d)", ctx, b);
        CHECK(ctx <= DEF ? b == DEF : b == (ctx < 131072 ? ctx : 131072), "formula (ctx %d -> %d)", ctx, b);
    }

    // negative controls: the broken rules must differ from the real one on the case that exposes them
    CHECK(broken_ignores_explicit(true, true, false, 32768, 262144, 131072) != default_batch(true, true, false, 32768, 262144), "control: ignoring an explicit -b must be detectable");
    CHECK(broken_ignores_arch(false, false, false, DEF, 114688, 131072) != default_batch(false, false, false, DEF, 114688), "control: ignoring the architecture must be detectable");

    if (n_fail == 0) {
        std::printf("test-layer-streaming-lm-batch: all checks passed\n");
        return 0;
    }
    std::printf("test-layer-streaming-lm-batch: %d FAILED\n", n_fail);
    return 1;
}
