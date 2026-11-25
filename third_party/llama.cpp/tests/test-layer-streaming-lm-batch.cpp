// Host-only test of the --lm-prefill default batch (include/llama-lm-batch.h, plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 12.32).
//
// WHAT IT PROVES. (1) DeepSeek V4.1 with -np 1 and no -b gets min(context, cap) when the context is longer than the current batch (the measured case: -c 114688 -> 114688; -c 262144 -> 131072;
// -c 24576 -> 24576). (2) Nothing else changes: an explicit -b, an explicit --lm-prefill-batch (the incoming batch is not the 16,384 default), another architecture, -np other than 1 (the server's
// auto default is 4), --lm-prefill-canonical, a context not longer than the batch, an unknown context (0) and a cap not above the batch all return the batch unchanged. (3) The result never exceeds
// the cap and never falls below the incoming batch. Negative controls: the broken rules that ignore 'was -b given', the architecture, -np or the --lm-prefill-batch override are evaluated here and
// must DIFFER from the real rule on the case that exposes each.
// WHAT IT DOES NOT PROVE. That the server calls it, or that the larger batch is faster: that is the A/B of the plan (25k needle prompt, one pass against two).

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

static const int32_t DEF = llama_lm_batch::LM_PREFILL_BATCH_DEFAULT;   // the --lm-prefill default when -b is not given

// the rule as a caller sees it: V4.1, no -b, no canonical, -np 1 unless said otherwise
static int32_t rule(int32_t n_ctx, int32_t n_batch = DEF, int32_t cap = llama_lm_batch::V41_CAP_TOKENS) {
    return default_batch(true, false, false, 1, n_batch, n_ctx, cap);
}

// broken variants for the negative controls
static int32_t broken_ignores_explicit(bool is_v41, bool, bool canonical, int32_t n_parallel, int32_t n_batch, int32_t n_ctx) {
    return default_batch(is_v41, false, canonical, n_parallel, n_batch, n_ctx);
}
static int32_t broken_ignores_arch(bool, bool n_batch_set, bool canonical, int32_t n_parallel, int32_t n_batch, int32_t n_ctx) {
    return default_batch(true, n_batch_set, canonical, n_parallel, n_batch, n_ctx);
}
static int32_t broken_ignores_np(bool is_v41, bool n_batch_set, bool canonical, int32_t, int32_t n_batch, int32_t n_ctx) {
    return default_batch(is_v41, n_batch_set, canonical, 1, n_batch, n_ctx);
}
static int32_t broken_ignores_lm_batch(bool is_v41, bool n_batch_set, bool canonical, int32_t n_parallel, int32_t, int32_t n_ctx) {
    return default_batch(is_v41, n_batch_set, canonical, n_parallel, DEF, n_ctx);   // pretends the incoming batch is always the default
}

int main() {
    // (1) the cases that matter
    CHECK(rule(114688) == 114688, "ctx 114688 -> one pass over the whole context");
    CHECK(rule(262144) == 131072, "ctx 262144 is capped at 131072");
    CHECK(rule(24576) == 24576, "ctx 24576 -> 24576");
    CHECK(rule(26624) == 26624, "ctx 26624 (the round 145 shape) -> 26624");
    CHECK(rule(131072) == 131072, "ctx at the cap");
    CHECK(rule(16385) == 16385, "one token above the default");

    // (2) nothing else changes
    CHECK(default_batch(true, true, false, 1, DEF, 114688) == DEF, "an explicit -b is never touched");
    CHECK(default_batch(true, true, false, 1, 32768, 262144) == 32768, "an explicit -b 32768 stays");
    CHECK(default_batch(true, false, false, 1, 32768, 262144) == 32768, "an explicit --lm-prefill-batch 32768 (incoming batch is not the default) stays");
    CHECK(default_batch(true, false, false, 1, 8192, 262144) == 8192, "an explicit --lm-prefill-batch 8192 stays");
    CHECK(default_batch(false, false, false, 1, DEF, 114688) == DEF, "another architecture keeps its default");
    CHECK(default_batch(true, false, true, 1, DEF, 114688) == DEF, "canonical mode keeps -b (a multiple of its chunk)");
    CHECK(default_batch(true, false, false, 2, DEF, 114688) == DEF, "-np 2: the pass declines its batches, the batch stays");
    CHECK(default_batch(true, false, false, 4, DEF, 114688) == DEF, "-np 4 (the server's auto default for other models; V4.1 resolves to 1) keeps the batch");
    CHECK(default_batch(true, false, false, 0, DEF, 114688) == DEF, "-np 0 (nonsense) keeps the batch");
    CHECK(default_batch(true, false, false, -1, DEF, 114688) == DEF, "-np -1 (auto, unresolved) keeps the batch");
    CHECK(rule(DEF) == DEF, "context equal to the batch");
    CHECK(rule(8192) == DEF, "context below the batch");
    CHECK(rule(0) == DEF, "unknown context (0)");
    CHECK(rule(-1) == DEF, "negative context");
    CHECK(rule(114688, DEF, DEF) == DEF, "cap equal to the batch");
    CHECK(rule(114688, DEF, 100) == DEF, "cap below the batch");

    // (3) bounds over a sweep
    for (int32_t ctx = 0; ctx <= 300000; ctx += 997) {
        const int32_t b = rule(ctx);
        CHECK(b >= DEF, "never below the incoming batch (ctx %d -> %d)", ctx, b);
        CHECK(b <= 131072 || b == DEF, "never above the cap (ctx %d -> %d)", ctx, b);
        CHECK(ctx <= DEF ? b == DEF : b == (ctx < 131072 ? ctx : 131072), "formula (ctx %d -> %d)", ctx, b);
    }

    // negative controls: each broken rule must differ from the real one on the case that exposes it
    CHECK(broken_ignores_explicit(true, true, false, 1, DEF, 262144) != default_batch(true, true, false, 1, DEF, 262144), "control: ignoring an explicit -b must be detectable (-b equal to the default is the case that exposes it)");
    CHECK(broken_ignores_arch(false, false, false, 1, DEF, 114688) != default_batch(false, false, false, 1, DEF, 114688), "control: ignoring the architecture must be detectable");
    CHECK(broken_ignores_np(true, false, false, 4, DEF, 114688) != default_batch(true, false, false, 4, DEF, 114688), "control: ignoring -np must be detectable");
    CHECK(broken_ignores_lm_batch(true, false, false, 1, 32768, 262144) != default_batch(true, false, false, 1, 32768, 262144), "control: ignoring --lm-prefill-batch must be detectable");

    if (n_fail == 0) {
        std::printf("test-layer-streaming-lm-batch: all checks passed\n");
        return 0;
    }
    std::printf("test-layer-streaming-lm-batch: %d FAILED\n", n_fail);
    return 1;
}
