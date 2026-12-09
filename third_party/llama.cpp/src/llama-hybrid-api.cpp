#include "llama-hybrid.h"

#include "llama-context.h"
#include "llama-impl.h"

#ifdef LLAMA_LAYER_STREAMING
#include "llama-moe-hybrid.h"
#include "ggml-cuda.h"
#include "llama-hybrid-trim.h"        // the watcher's decisions (tested on the host: tests/test-layer-streaming-trim-gate.cpp)
extern void (*llama_kv_lazy_pressure_cb)(llama_context * lctx, int64_t commit_bytes);   // llama-kv-cache.cpp
extern void (*llama_hybrid_decode_hook)(llama_context * ctx, int32_t n_tokens);          // llama-context.cpp
extern void (*llama_hybrid_batch_hook)(llama_context * ctx, const llama_batch & batch);   // llama-context.cpp
extern bool (*llama_lm_vram_hook)(llama_context * ctx, int64_t need_bytes, int begin);   // llama-lm-prefill.cpp
extern bool (*llama_lm_window_hook)(llama_context * ctx, int64_t need_bytes, int window_slots, int begin);   // llama-lm-prefill.cpp (T-POOL-03)
extern bool (*llama_lm_seed_hook)(ggml_backend_sched_eval_callback * cb, void ** ud);   // llama-lm-prefill.cpp
extern thread_local bool llama_lm_prefill_pending;                                       // llama-lm-prefill.cpp
extern void (*llama_lm_stash_begin_hook)();                                              // llama-lm-prefill.cpp
extern void (*llama_lm_stash_copy_hook)(int il, const char * const * srcs, const ggml_tensor * const * members, int n);   // llama-lm-prefill.cpp
#endif

#include <atomic>
#include <chrono>
#include <exception>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <mutex>
#include <vector>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>
#include <psapi.h>
#pragma comment(lib, "dbghelp.lib")
#endif

bool llama_hybrid_available(void) {
#ifdef LLAMA_LAYER_STREAMING
    return true;
#else
    return false;
#endif
}

#ifdef LLAMA_LAYER_STREAMING
static void hybrid_setenv_default(const char * key, const char * value) {
    if (getenv(key) != nullptr) {
        return;
    }
#ifdef _WIN32
    _putenv_s(key, value);
#else
    setenv(key, value, 0);
#endif
}
#endif

void llama_hybrid_cpu_experts_below(int32_t n_tokens) {
#ifdef LLAMA_LAYER_STREAMING
    if (getenv("GGML_OP_OFFLOAD_MIN_BATCH") == nullptr) {
        ggml_backend_cuda_set_op_offload_min_batch(n_tokens);
    }
#else
    (void) n_tokens;
#endif
}

void llama_hybrid_prepare_env(int32_t initial_slots, const char * freq_path) {
#ifdef LLAMA_LAYER_STREAMING
    char slots[16];
    snprintf(slots, sizeof(slots), "%d", initial_slots > 0 ? initial_slots : 14);
    hybrid_setenv_default("LLAMA_MOE_HYBRID", slots);
    hybrid_setenv_default("LLAMA_MOE_HYBRID_B", "16");          // promotions budget per step
    hybrid_setenv_default("LLAMA_MOE_HYBRID_SCAN", "2");
    hybrid_setenv_default("LLAMA_MOE_HYBRID_LEAN", "1");        // lean host leg
    hybrid_setenv_default("LLAMA_MOE_HYBRID_LEAN_PF", "2");     // lean prefetch K = 2
    hybrid_setenv_default("LLAMA_CUDA_INPUT_BATCH", "1");       // batched small input uploads
    hybrid_setenv_default("LLAMA_FATTN_GQA8", "1");             // packed GQA decode attention (1-4 rows)
    hybrid_setenv_default("GGML_CUDA_GDN_QUAD", "1");           // 4-lane gated delta net prefill kernel (batches of 16 tokens or more; within the first-token KL floor, +5..6% prefill; H51)
    hybrid_setenv_default("LLAMA_KV_LAZY", "1");                // the KV cache commits its rows on demand (the expert cache gets the rest)
    hybrid_setenv_default("LLAMA_KV_LAZY_ONDEMAND", "1");       // ... and the cache itself does the committing (G31r; the runner commits its rows up front)
    if (freq_path != nullptr && *freq_path != '\0') {
        hybrid_setenv_default("LLAMA_MOE_HYBRID_FREQ", freq_path);
    }
#else
    GGML_UNUSED(initial_slots);
    GGML_UNUSED(freq_path);
#endif
}

#ifdef LLAMA_LAYER_STREAMING
// all state below is per instance thread: --gpu-instances runs one engine, one context and one decode thread per device (load_model and the loop run on that thread)
static thread_local int64_t g_hybrid_keep_free = 0;
static thread_local int64_t g_hybrid_safety    = 0;
static thread_local int64_t g_hybrid_slack     = 0;
static thread_local int     g_hybrid_min_slots = 8;
static thread_local llama_context * g_hybrid_ctx = nullptr;

#ifdef _WIN32
// diagnostic only (LLAMA_HYBRID_CRASH_TRACE=1): symbolised stack of an access violation
static LONG WINAPI hybrid_crash_filter(EXCEPTION_POINTERS * ep) {
    if (ep == nullptr || ep->ExceptionRecord == nullptr || ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    static std::atomic<bool> once{false};
    if (once.exchange(true)) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    HANDLE proc = GetCurrentProcess();
    SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
    SymInitialize(proc, nullptr, TRUE);
    const EXCEPTION_RECORD * er = ep->ExceptionRecord;
    fprintf(stderr, "CRASH-TRACE: access violation: %s of address %p at %p, thread %lu\n", er->ExceptionInformation[0] == 0 ? "read" : (er->ExceptionInformation[0] == 1 ? "write" : "execute"),
            (void *) er->ExceptionInformation[1], er->ExceptionAddress, (unsigned long) GetCurrentThreadId());
    void * frames[64];
    const USHORT n = CaptureStackBackTrace(0, 64, frames, nullptr);
    alignas(SYMBOL_INFO) char buf[sizeof(SYMBOL_INFO) + 512];
    for (USHORT i = 0; i < n; ++i) {
        SYMBOL_INFO * sym = (SYMBOL_INFO *) buf;
        memset(sym, 0, sizeof(SYMBOL_INFO));
        sym->SizeOfStruct = sizeof(SYMBOL_INFO);
        sym->MaxNameLen   = 511;
        DWORD64 disp = 0;
        IMAGEHLP_LINE64 line;
        memset(&line, 0, sizeof(line));
        line.SizeOfStruct = sizeof(line);
        DWORD ldisp = 0;
        IMAGEHLP_MODULE64 mod;
        memset(&mod, 0, sizeof(mod));
        mod.SizeOfStruct = sizeof(mod);
        const DWORD64 a = (DWORD64) frames[i];
        const bool has_mod = SymGetModuleInfo64(proc, a, &mod) != FALSE;
        if (SymFromAddr(proc, a, &disp, sym)) {
            if (SymGetLineFromAddr64(proc, a, &ldisp, &line)) {
                fprintf(stderr, "CRASH-TRACE: #%02u %s!%s+0x%llx (%s:%lu)\n", (unsigned) i, has_mod ? mod.ModuleName : "?", sym->Name, (unsigned long long) disp, line.FileName, (unsigned long) line.LineNumber);
            } else {
                fprintf(stderr, "CRASH-TRACE: #%02u %s!%s+0x%llx\n", (unsigned) i, has_mod ? mod.ModuleName : "?", sym->Name, (unsigned long long) disp);
            }
        } else {
            fprintf(stderr, "CRASH-TRACE: #%02u %s+0x%llx\n", (unsigned) i, has_mod ? mod.ModuleName : "?", has_mod ? (unsigned long long) (a - mod.BaseOfImage) : (unsigned long long) a);
        }
    }
    fflush(stderr);
    return EXCEPTION_CONTINUE_SEARCH;
}
#endif

// ---- G31o: the prefill window (see g31o_prefill_window_apply.py.txt)
struct hybrid_prefill_state {
    bool     on          = false;
    bool     active      = false;   // the big ubatch is in force
    bool     failed      = false;   // the big reserve failed once: the window is off for the rest of the run
    uint32_t big         = 0;
    uint32_t ub_base     = 0;
    int32_t  min_tokens  = 1024;
    int32_t  max_slots   = 256;
    double   mib_per_row = 0.0;     // measured growth of the compute buffers per extra ubatch row
    int64_t  n_begin     = 0;
};
static thread_local hybrid_prefill_state g_hp;
static thread_local int  g_lm_slots_before = 0;          // T-HX-12: the expert cache's slots per layer before the pass shrank it (0: it did not shrink)
static thread_local bool g_lm_regrow_pending = false;   // G32: the expert cache shrank for a layer-major pass and has not grown back yet

static bool hybrid_diag() {
    static const bool d = getenv("LLAMA_HYBRID_FREE_WATCH_MS") != nullptr;
    return d;
}

static int64_t hybrid_free_bytes() {
    {
        size_t f = 0, t = 0;
        if (llama_moe_hybrid_device_memory_impl(&f, &t)) {   // the device of this instance's engine, not the first GPU of the process
            return (int64_t) f;
        }
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(ggml_backend_dev_get(i), &free_b, &total_b);
            return (int64_t) free_b;
        }
    }
    return 0;
}

static void hybrid_prefill_regrow(llama_context * ctx) {
    g_lm_regrow_pending = false;
    int before = 0, after = 0;
    int64_t free_before = 0;
    llama_moe_hybrid_set_async_fill(true);   // H104: the regrow after a pass does not wait for its uploads
    llama_moe_hybrid_set_grow_keep(true);    // what survived the shrink is kept: only the new slots are uploaded, promotions re-rank later
    llama_moe_hybrid_auto_resize_impl(g_hybrid_keep_free, g_hybrid_safety + g_hybrid_slack, g_hybrid_min_slots, g_hp.max_slots, &before, &after, &free_before);
    llama_moe_hybrid_set_grow_keep(false);
    llama_moe_hybrid_set_async_fill(false);
    static const int stress = getenv("LLAMA_HYBRID_REGROW_STRESS") != nullptr ? atoi(getenv("LLAMA_HYBRID_REGROW_STRESS")) : 0;   // test: shrink and regrow again at once
    for (int k = 0; k < stress && after > g_hybrid_min_slots + 8; ++k) {
        llama_moe_hybrid_resize_impl(after - 8);
        llama_moe_hybrid_set_async_fill(true);
        llama_moe_hybrid_resize_impl(after);
        llama_moe_hybrid_set_async_fill(false);
    }
    ctx->drop_graph_reuse();
    if (hybrid_diag()) {
        LLAMA_LOG_WARN("hybrid-moe: prefill window: expert cache %d -> %d slots (free %lld MiB before)\n", before, after, (long long) (free_before/1048576));
    }
}

static void hybrid_prefill_begin(llama_context * ctx) {
    const int64_t t0 = ggml_time_us();
    g_hp.ub_base = ctx->get_cparams().n_ubatch;
    if (g_hp.big <= g_hp.ub_base) {
        g_hp.failed = true;
        return;
    }
    const int64_t rows  = (int64_t) g_hp.big - (int64_t) g_hp.ub_base;
    const double  per   = g_hp.mib_per_row > 0.0 ? g_hp.mib_per_row*1.08 : 0.80;   // MiB per extra row: measured after the first window, a safe guess before
    const int64_t need  = (int64_t) (rows*per*1048576.0);
    const int64_t margin_b = g_hybrid_keep_free + g_hybrid_safety;
    int64_t n_before = 0;
    int     slots_before = 0;
    llama_moe_hybrid_cache_info_impl(&n_before, &slots_before);
    bool shrunk = false;
    llama_moe_hybrid_make_room_impl(need + margin_b, 0, g_hybrid_min_slots, &shrunk);
    if (hybrid_free_bytes() < need + margin_b) {
        // even the smallest cache cannot make room: this prompt runs on the small ubatch
        LLAMA_LOG_WARN("hybrid-moe: prefill window skipped: %.0f MiB would be needed for -ub %u and the margin does not allow it\n", (double) need/1048576.0, g_hp.big);
        if (shrunk) {
            hybrid_prefill_regrow(ctx);
        }
        return;
    }
    int64_t freed = 0;
    const int64_t dev_free_before = hybrid_free_bytes();
    try {
        freed = ctx->reserve_ubatch(g_hp.big);
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("hybrid-moe: prefill window: reserving -ub %u failed (%s); the window is off\n", g_hp.big, e.what());
        g_hp.failed = true;
        try {
            ctx->reserve_ubatch(g_hp.ub_base);
        } catch (const std::exception & e2) {
            LLAMA_LOG_ERROR("hybrid-moe: prefill window: re-reserving -ub %u failed (%s)\n", g_hp.ub_base, e2.what());
        }
        hybrid_prefill_regrow(ctx);
        return;
    }
    GGML_UNUSED(freed);   // the sum over all backends (the host's compute buffer too): not what the device pays
    const int64_t growth = dev_free_before - hybrid_free_bytes();
    if (growth > 0) {
        g_hp.mib_per_row = (double) growth/1048576.0/(double) rows;
    }
    // the estimate may have been short: keep the margin
    bool shrunk2 = false;
    llama_moe_hybrid_make_room_impl(margin_b, 0, g_hybrid_min_slots, &shrunk2);
    ctx->drop_graph_reuse();
    g_hp.active = true;
    g_hp.n_begin++;
    if (hybrid_diag()) {
        int64_t n_after = 0;
        int     slots_after = 0;
        llama_moe_hybrid_cache_info_impl(&n_after, &slots_after);
        LLAMA_LOG_WARN("hybrid-moe: prefill window #%lld begin: -ub %u -> %u, compute buffers %+.1f MiB (%.3f MiB per row), expert cache %d -> %d slots, free %lld MiB, %.1f ms\n",
                       (long long) g_hp.n_begin, g_hp.ub_base, g_hp.big, (double) growth/1048576.0, g_hp.mib_per_row, slots_before, slots_after, (long long) (hybrid_free_bytes()/1048576), (ggml_time_us() - t0)/1000.0);
    }
}

static void hybrid_prefill_end(llama_context * ctx, bool regrow = true) {
    const int64_t t0 = ggml_time_us();
    g_hp.active = false;
    try {
        ctx->reserve_ubatch(g_hp.ub_base);
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("hybrid-moe: prefill window: re-reserving -ub %u failed (%s)\n", g_hp.ub_base, e.what());
        g_hp.failed = true;
    }
    if (regrow) {
        hybrid_prefill_regrow(ctx);
    } else {
        g_lm_regrow_pending = true;   // the cache grows back at the first small decode
    }
    if (hybrid_diag()) {
        LLAMA_LOG_WARN("hybrid-moe: prefill window end: -ub %u, %.1f ms\n", g_hp.ub_base, (ggml_time_us() - t0)/1000.0);
    }
}

// ---- G31s: the routing of the prompt's last tokens seeds the expert cache's popularity
struct hybrid_seed_state {
    bool                  on         = false;
    int                   K          = 32;
    int                   n_layer    = 0;
    int                   n_used     = 0;
    int                   filled     = 0;      // tokens captured by the last probed decode (<= K)
    bool                  valid      = false;  // a capture is waiting for the next small decode
    int                   n_layers_seen = 0;
    std::vector<int>      eng_of_abs;          // absolute layer -> engine layer, -1 for a dense layer
    std::vector<int32_t>  ids;                 // [K][n_layer][n_used]
    std::vector<uint8_t>  tmp;
    ggml_backend_sched_eval_callback orig_cb = nullptr;
    void *                orig_ud    = nullptr;
};
static thread_local hybrid_seed_state g_seed;

static bool hybrid_probe_cb(ggml_tensor * t, bool ask, void * ud) {
    GGML_UNUSED(ud);
    if (strncmp(t->name, "ffn_moe_topk-", 13) != 0) {
        return ask ? false : true;
    }
    if (ask) {
        return true;
    }
    const int il_abs = atoi(t->name + 13);
    if (il_abs < 0 || il_abs >= (int) g_seed.eng_of_abs.size() || g_seed.eng_of_abs[(size_t) il_abs] < 0) {
        return true;
    }
    const int il = g_seed.eng_of_abs[(size_t) il_abs];
    if (il < 0 || il >= g_seed.n_layer || t->type != GGML_TYPE_I32 || t->ne[0] != g_seed.n_used || t->ne[1] < 1) {
        return true;
    }
    const int64_t n_tok = t->ne[1];
    const int     Kc    = (int) std::min<int64_t>(g_seed.K, n_tok);
    const size_t  bytes = (size_t) ((n_tok - 1)*t->nb[1] + t->ne[0]*t->nb[0]);
    g_seed.tmp.resize(bytes);
    ggml_backend_tensor_get(t, g_seed.tmp.data(), 0, bytes);
    if (il == 0) {
        std::fill(g_seed.ids.begin(), g_seed.ids.end(), -1);
        g_seed.filled        = Kc;
        g_seed.n_layers_seen = 0;
    }
    if (Kc != g_seed.filled) {
        return true;
    }
    for (int j = 0; j < Kc; ++j) {
        const int64_t row = n_tok - Kc + j;
        for (int k = 0; k < g_seed.n_used; ++k) {
            g_seed.ids[((size_t) j*g_seed.n_layer + il)*g_seed.n_used + k] = *(const int32_t *) (g_seed.tmp.data() + row*t->nb[1] + k*t->nb[0]);
        }
    }
    if (++g_seed.n_layers_seen >= g_seed.n_layer) {
        g_seed.valid = true;
    }
    return true;
}

// the layer-major pass reads the router's top-k of the pieces of its last chunk through the same callback (llama_lm_seed_hook): a prompt that the pass took whole is never seen by an ordinary decode
static bool hybrid_lm_seed(ggml_backend_sched_eval_callback * cb, void ** ud) {
    // opt-in until measured (LLAMA_HYBRID_PASS_SEED=1): the capture makes the pass's last-chunk pieces run node by node (one sync per layer)
    static const bool pass_seed = getenv("LLAMA_HYBRID_PASS_SEED") != nullptr && atoi(getenv("LLAMA_HYBRID_PASS_SEED")) != 0;
    if (!pass_seed || !g_seed.on) {
        return false;
    }
    *cb = hybrid_probe_cb;
    *ud = &g_seed;
    return true;
}

// ---- T-HX-12: per-conversation expert manifests (plan docs/plans/dsv4-exclusive-expert-tiers-plan.md section 12). Opt-in: LLAMA_HYBRID_MANIFEST=1.
// A conversation is identified by a hash of the first tokens of its prompt (a batch of >= 64 tokens whose positions start at 0). When a new prompt starts, the popularity scores the previous
// conversation left in the engine are stored under ITS key and the scores stored under the new conversation's key (if any) are loaded, before the decode hook shrinks the cache for the pass,
// so the floor residents and the regrow follow the resumed conversation instead of whatever ran last. A prompt that continues the cache (positions > 0) leaves the scores alone.
struct hybrid_manifest_state {
    int                                   max_entries = 16;
    int                                   n_hash      = 2048;     // tokens hashed for the key
    uint64_t                              cur_key     = 0;
    bool                                  cur_valid   = false;
    std::map<uint64_t, std::vector<double>> store;
    std::list<uint64_t>                   lru;                    // most recent first
};
static thread_local hybrid_manifest_state g_mf;   // the conversation scores of this instance's engine (--gpu-instances)

static uint64_t hybrid_token_hash(const llama_token * tok, int n) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < n; ++i) {
        h ^= (uint64_t) (uint32_t) tok[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void hybrid_batch_hook(llama_context * ctx, const llama_batch & b) {
    if (ctx != g_hybrid_ctx || b.n_tokens < 64 || b.token == nullptr || b.pos == nullptr || b.pos[0] != 0) {
        return;
    }
    std::vector<double> cur;
    int nl = 0, ne = 0;
    if (!llama_moe_hybrid_scores_impl(&cur, nullptr, &nl, &ne)) {
        return;
    }
    if (g_mf.cur_valid) {
        g_mf.store[g_mf.cur_key] = cur;
        g_mf.lru.remove(g_mf.cur_key);
        g_mf.lru.push_front(g_mf.cur_key);
        while ((int) g_mf.lru.size() > g_mf.max_entries) {
            g_mf.store.erase(g_mf.lru.back());
            g_mf.lru.pop_back();
        }
    }
    const uint64_t key = hybrid_token_hash(b.token, std::min(b.n_tokens, g_mf.n_hash));
    const auto it = g_mf.store.find(key);
    if (it != g_mf.store.end() && llama_moe_hybrid_scores_impl(nullptr, &it->second, nullptr, nullptr)) {
        LLAMA_LOG_WARN("hybrid-moe: manifest: conversation %016llx resumed, its %d x %d popularity scores replace the previous conversation's (%zu stored)\n", (unsigned long long) key, nl, ne, g_mf.store.size());
    } else {
        LLAMA_LOG_WARN("hybrid-moe: manifest: conversation %016llx has no manifest (%zu stored), the previous scores stay\n", (unsigned long long) key, g_mf.store.size());
    }
    g_mf.cur_key   = key;
    g_mf.cur_valid = true;
}

// ---- T-HX-12 stash (opt-in: LLAMA_HYBRID_STASH=1; the cap is LLAMA_HYBRID_STASH_MIB, default 12288)
static std::vector<int> g_stash_eng_of_abs;
static void hybrid_lm_stash_begin() {
    if (g_lm_slots_before <= 0) {
        return;      // the cache did not shrink for this pass (it sits at its floor: the second pass of a request, a tail pass): the stash that the first pass built stays and serves the final regrow
    }
    llama_moe_hybrid_stash_poll_impl(true);                  // an older stash (of an earlier request) goes first
    static const int64_t cap_mib = getenv("LLAMA_HYBRID_STASH_MIB") != nullptr ? atoll(getenv("LLAMA_HYBRID_STASH_MIB")) : 12288;
    int64_t cap = std::min<int64_t>(cap_mib, (int64_t) 1 << 20) << 20;
    // The AVAILABLE memory is no guide here: with a model far larger than the RAM the mapping's clean file pages fill every
    // free page after the first decode (555 MiB available at the start of the second pass of the smoke run), and the OS gives
    // pinned memory back from exactly those pages, as it does for the bank ring. The bound is the INSTALLED memory: the
    // stash may use at most what is left above 24 GiB (the ring, the host slab, the engine's own pins and the OS), and
    // cudaHostAlloc refusing is handled by stash_begin (the regrow then reads the mapping).
    const int64_t total = llama_moe_hybrid_total_phys_impl();
    if (total >= 0) {
        cap = std::min<int64_t>(cap, std::max<int64_t>(0, total - ((int64_t) 24 << 30)));
    }
    if (cap <= 0 || !llama_moe_hybrid_layer_map_impl(g_stash_eng_of_abs)) {
        LLAMA_LOG_WARN("%s: hybrid-moe: no stash for this pass (cap %lld MiB)\n", __func__, (long long) (cap >> 20));
        return;
    }
    llama_moe_hybrid_stash_begin_impl(g_lm_slots_before + 2, cap);
}

static void hybrid_lm_stash_copy(int il, const char * const * srcs, const ggml_tensor * const * members, int n) {
    if (il < 0 || (size_t) il >= g_stash_eng_of_abs.size() || g_stash_eng_of_abs[(size_t) il] < 0) {
        return;
    }
    llama_moe_hybrid_stash_copy_impl(g_stash_eng_of_abs[(size_t) il], srcs, members, n);
}

// ---- idle trim (opt-in: LLAMA_HYBRID_IDLE_TRIM_S=<seconds>, default off; plans 12.13-12.14). The watcher trims the working set (SetProcessWorkingSetSize(-1, -1), no CUDA call, pages go to
// the standby list) once per burst of activity, after the server has been quiet (no decode, no pass) for that long
static std::thread *        g_idle_th = nullptr;      // heap, never destroyed at exit: a joinable static std::thread would call std::terminate when the process exits through exit() (second Ctrl-C of the server)
static std::atomic<int64_t> g_trim_at_us{0};          // a timed trim armed by a pass boundary (points 2 and 4 below), 0 = none
static int                  g_trim_pts      = 1;      // LLAMA_HYBRID_IDLE_TRIM_POINTS, a bit mask of the moments at which the working set is trimmed: 1 = between requests (every slot idle for the quiet time), 2 = the delay after a pass BEGINS, 4 = the delay after a pass ENDS (2 and 4 ignore the busy state). Default 1
static int64_t              g_trim_delay_us = 1000000; // LLAMA_HYBRID_IDLE_TRIM_DELAY_S for points 2 and 4 (the heartbeat version of rounds 98-103 trimmed 1.0-1.1 s after those boundaries)
static int                  g_trim_mode     = 0;      // LLAMA_HYBRID_IDLE_TRIM_MODE: 0 = SetProcessWorkingSetSize(-1,-1) on the whole process, 1 = VirtualUnlock over the mapped host expert pages only
static int64_t              g_trim_avail_mib = 0;     // LLAMA_HYBRID_TRIM_AVAIL_MIB: also trim whenever the machine's available memory falls below this (checked every 100 ms, at most once per 10 s), whatever the server is doing
static int64_t              g_trim_cool_us  = 0;
static int64_t              g_trim_cool_len_us = 10000000;
static std::atomic<int>     g_srv_busy{-1};           // -1: the server never said (decode-hook heartbeat only); 0: every slot idle; 1: a slot is processing
static double               g_pred_tau_s    = 0.0;    // LLAMA_HYBRID_TRIM_PREDICT_S: the predictive trigger (plan 12.25), the seconds a trim needs to give pages back; 0 = off
static int64_t              g_pred_floor_b  = 300LL << 20;   // LLAMA_HYBRID_TRIM_FLOOR_MIB: the level the available memory bottoms out at (0.29 GiB measured)
static int64_t              g_pred_cap_b    = 16384LL << 20; // the predictive trigger acts only below 16 GiB
static std::atomic<bool>    g_idle_started{false};
static std::atomic<bool>    g_idle_stop{false};
static std::atomic<int64_t> g_idle_last_us{0};
static std::atomic<bool>    g_idle_dirty{false};
static std::atomic<bool>    g_idle_on{false};

// a megabyte count from the environment: digits only (a trailing unit such as 'GiB' is refused, atoll would have read '4GiB' as 4 MiB), at most half of the installed memory
static int64_t hybrid_env_mib(const char * name) {
    const char * v = getenv(name);
    int64_t out = 0;
    switch (llama_hybrid_parse_mib(v, llama_moe_hybrid_total_phys_impl(), &out)) {
        case 2: LLAMA_LOG_WARN("hybrid-moe: %s=%s is not a number of MiB: ignored (the trigger then stays OFF: unset the variable to get the default)\n", name, v); break;
        case 3: LLAMA_LOG_WARN("hybrid-moe: %s=%s MiB is more than half of the installed memory: ignored (the trigger then stays OFF: unset the variable to get the default)\n", name, v); break;
        default: break;
    }
    return out;
}

static int64_t hybrid_idle_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static inline void hybrid_idle_touch() {
    if (g_idle_on.load(std::memory_order_relaxed)) {
        g_idle_last_us.store(hybrid_idle_now_us(), std::memory_order_relaxed);
        g_idle_dirty.store(true, std::memory_order_relaxed);
    }
}

static int64_t g_trim_prev_end_us = 0;           // the end of the previous trim, any trigger
static llama_hybrid_trim_pred g_pred;            // the predictive trigger's smoothed falling speed
static int64_t g_last_ws_drop    = 0;            // the last trim's working-set release and available-memory gain, bytes (the no-op self-check)
static int64_t g_last_avail_gain = 0;
static int     g_noop_streak     = 0;
static std::atomic<bool> g_in_prompt{false};     // the last decode call was a prompt batch (>= 64 tokens); cleared by a small decode and when the server goes idle
static std::atomic<bool> g_trim_in_prefill{false};        // LLAMA_HYBRID_TRIM_IN_PREFILL=1 allows pressure trims while a prompt batch is processed (default: not)
static bool    g_trim_selfcheck  = false;        // LLAMA_HYBRID_TRIM_SELFCHECK: default ON when the trigger was armed by default, OFF for an explicit threshold
#ifdef _WIN32
static void * g_debug_private = nullptr;        // LLAMA_HYBRID_DEBUG_PRIVATE_MIB: a measurement-only block of private pageable memory (plan 12.25)
static SIZE_T g_debug_touch_b = 0;              // LLAMA_HYBRID_DEBUG_PRIVATE_TOUCH_MIB: the part of that block read again every 5 s (a hot private set: the cost of a soft or hard fault after a trim)
static int    g_debug_tick    = 0;
static int64_t g_debug_touch_us = 0;
static int    g_debug_touch_n = 0;
#endif
static int64_t g_trim_min_avail   = INT64_MAX;   // the lowest available memory the watcher has seen since the previous trim

// the working set and the PRIVATE working set (resident private pages: pinned, compute buffers, saved prompts...) of this process, -1 when unknown
static void hybrid_ws_info(int64_t * ws, int64_t * pws) {
    *ws = -1;
    *pws = -1;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX2 pmc = {};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *) &pmc, sizeof(pmc))) {
        *ws  = (int64_t) pmc.WorkingSetSize;
        *pws = (int64_t) pmc.PrivateWorkingSetSize;
    }
#endif
}

static int64_t hybrid_idle_trim_now(const char * why, int64_t quiet_us, int64_t * trim_us_out = nullptr) {
    int64_t ws0, pws0, ws1, pws1;
    hybrid_ws_info(&ws0, &pws0);
    const int64_t a0      = llama_moe_hybrid_avail_phys_impl();
    const int64_t t_start = hybrid_idle_now_us();
    const int64_t us      = g_trim_mode == 1 ? llama_moe_hybrid_trim_expert_ranges_impl() : llama_moe_hybrid_trim_working_set_impl();
    const int64_t a1      = llama_moe_hybrid_avail_phys_impl();
    hybrid_ws_info(&ws1, &pws1);
    const double  since   = g_trim_prev_end_us > 0 ? (double) (t_start - g_trim_prev_end_us)/1e6 : -1.0;
    const int64_t lowest  = g_trim_min_avail == INT64_MAX ? a0 : std::min<int64_t>(g_trim_min_avail, a0);
    g_trim_prev_end_us = hybrid_idle_now_us();
    g_trim_min_avail   = INT64_MAX;
    g_pred             = llama_hybrid_trim_pred();      // every trim (any trigger) restarts the slope: the jump after it is not a trend
    g_last_ws_drop     = (ws0 >= 0 && ws1 >= 0) ? ws0 - ws1 : 0;
    g_last_avail_gain  = (a0 >= 0 && a1 >= 0) ? a1 - a0 : 0;
    if (trim_us_out != nullptr) {
        *trim_us_out = us;
    }
    const double G = 1073741824.0;
    if (us < 0) {
        LLAMA_LOG_WARN("hybrid-moe: idle trim: the trim FAILED (%s, code %lld), available %lld MiB\n", why, (long long) us, (long long) (a0 >> 20));
    } else {
        LLAMA_LOG_WARN("hybrid-moe: idle trim: working set trimmed in %.1f ms (%s%s%s), available %lld -> %lld MiB, working set %.1f -> %.1f GiB (private %.1f -> %.1f GiB), %.1f s since the previous trim, lowest available %lld MiB\n",
                       (double) us/1000.0, why, quiet_us > 0 ? ", after the trigger" : "", g_in_prompt.load() ? ", inside a prompt batch" : "", (long long) (a0 >> 20), (long long) (a1 >> 20), (double) ws0/G, (double) ws1/G, (double) pws0/G, (double) pws1/G, since, (long long) (lowest >> 20));
    }
    return a1;
}

static void hybrid_idle_watch(double idle_s) {
    const int64_t idle_us = (int64_t) (idle_s*1e6);
    LLAMA_LOG_WARN("hybrid-moe: idle trim: on, points %d (1 = between requests after %.1f s of quiet while the server reports every slot idle, 2 = %.1f s after a pass begins, 4 = %.1f s after a pass ends)\n", g_trim_pts, idle_s, (double) g_trim_delay_us/1e6, (double) g_trim_delay_us/1e6);
    while (!g_idle_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
#ifdef _WIN32
        if (g_debug_private != nullptr && g_debug_touch_b > 0 && (g_debug_tick++ % 50) == 0) {
            const int64_t t0 = hybrid_idle_now_us();
            unsigned char sink = 0;
            for (SIZE_T o = 0; o < g_debug_touch_b; o += 4096) {
                sink ^= ((volatile unsigned char *) g_debug_private)[o];
            }
            const int64_t dt = hybrid_idle_now_us() - t0;
            g_debug_touch_us += dt;
            ++g_debug_touch_n;
            if (dt > 50000 || sink == 255) {
                LLAMA_LOG_WARN("hybrid-moe: DEBUG: re-read of %lld MiB of the private block took %.0f ms (touch %d, mean %.0f ms)\n", (long long) (g_debug_touch_b >> 20), (double) dt/1000.0, g_debug_touch_n, (double) g_debug_touch_us/1000.0/g_debug_touch_n);
            }
        }
#endif
        llama_hybrid_trim_in s;
        s.now_us        = hybrid_idle_now_us();
        s.timed_at_us   = g_trim_at_us.load();
        s.thr_bytes     = g_trim_avail_mib*1048576;
        const int64_t eff_thr = s.thr_bytes > 0 ? s.thr_bytes : (g_pred_tau_s > 0.0 ? 4*g_pred_floor_b : 0);      // what 'recovered' and 'did not help' are measured against: the fixed threshold, or four floors with the predictive rule alone
        s.avail_bytes   = (s.thr_bytes > 0 || g_pred_tau_s > 0.0) ? llama_moe_hybrid_avail_phys_impl() : -1;      // read every tick when the pressure trigger is on: the lowest value since the last trim is logged and a recovery ends a back-off
        if (s.avail_bytes >= 0) {
            g_trim_min_avail = std::min<int64_t>(g_trim_min_avail, s.avail_bytes);
            llama_hybrid_trim_forgive(s.avail_bytes, eff_thr, &g_trim_cool_len_us, &g_trim_cool_us, g_trim_prev_end_us);
        }
        if (g_pred_tau_s > 0.0) {
            llama_hybrid_trim_pred_update(&g_pred, s.avail_bytes, s.now_us);
            s.pred_tau_s     = g_pred_tau_s;
            s.pred_eta_s     = llama_hybrid_trim_pred_eta(g_pred, s.avail_bytes, g_pred_floor_b);
            s.pred_cap_bytes = g_pred_cap_b;
            s.pred_hard_bytes = 4*g_pred_floor_b;
        }
        s.cool_until_us = g_trim_cool_us;
        s.pts           = g_trim_pts;
        s.dirty         = g_idle_dirty.load();
        s.lm_pending    = false;     // the pass flag is per decode thread (--gpu-instances) and set only around the decode hooks; this watcher thread cannot read it, srv_busy covers a server pass
        s.srv_busy      = g_srv_busy.load();
        s.in_prompt     = !g_trim_in_prefill.load() && g_in_prompt.load() && s.srv_busy == 1;      // srv_busy -1 = the server never said (a non-server caller): never suppress
        s.last_touch_us = g_idle_last_us.load();
        s.idle_us       = idle_us;
        switch (llama_hybrid_trim_decide(s)) {
            case LLAMA_HYBRID_TRIM_TIMED:
                g_trim_at_us.store(0);
                hybrid_idle_trim_now("pass boundary", g_trim_delay_us);
                break;
            case LLAMA_HYBRID_TRIM_PRESSURE: {
                int64_t trim_us = 0;
                const bool    predicted = s.pred_tau_s > 0.0 && !(s.thr_bytes > 0 && s.avail_bytes < s.thr_bytes);
                const double  slope0    = g_pred.slope_bps;
                const double  eta0      = s.pred_eta_s;
                const int64_t after = hybrid_idle_trim_now(predicted ? "predicted low memory" : "low available memory", 0, &trim_us);
                if (g_trim_selfcheck && !predicted && trim_us >= 0 && llama_hybrid_trim_noop_update(&g_noop_streak, g_last_ws_drop, g_last_avail_gain)) {
                    LLAMA_LOG_WARN("hybrid-moe: idle trim: the last 3 trims took memory out of the working set but the available memory did not follow (private or locked memory?): the pressure trigger is SWITCHED OFF (LLAMA_HYBRID_TRIM_SELFCHECK=0 keeps it)\n");
                    g_trim_avail_mib = 0;
                }
                if (predicted) {
                    LLAMA_LOG_WARN("hybrid-moe: idle trim: predictive rule: the available memory was falling at %.0f MiB/s (smoothed), the floor %lld MiB was %.1f s away (tau %.1f s)\n", slope0/1048576.0, (long long) (g_pred_floor_b >> 20), eta0, g_pred_tau_s);
                }
                // 10 s between trims and at least 3 times the trim's own duration (a duty cycle of at most 25%); when a trim leaves the available memory below the threshold anyway the gap doubles up to 2 minutes
                // (another process holds the memory) and is forgotten once the memory has recovered to twice the threshold
                g_trim_cool_len_us = llama_hybrid_trim_cool_gap(after, eff_thr, g_trim_cool_len_us, trim_us);
                g_trim_cool_us     = hybrid_idle_now_us() + g_trim_cool_len_us;
                break;
            }
            case LLAMA_HYBRID_TRIM_IDLE:
                g_idle_dirty.store(false);
                hybrid_idle_trim_now("idle", s.now_us - s.last_touch_us);
                break;
            default:
                break;
        }
    }
}

static void hybrid_decode_hook(llama_context * ctx, int32_t n_tokens) {
    if (ctx != g_hybrid_ctx) {
        return;
    }
    hybrid_idle_touch();
    g_in_prompt.store(n_tokens >= 64);
    llama_moe_hybrid_stash_poll_impl(false);      // T-HX-12: frees a stash whose uploads were all published
    // a capture from the previous (prompt-like) decode folds into the statistics before the window closes and the cache is refilled, and before the first generated token
    if (g_seed.on && g_seed.valid) {
        if (n_tokens <= 16 && g_seed.filled > 0) {
            LLAMA_LOG_WARN("hybrid-moe: seed: the routing of the prompt's last %d tokens (%d of %d layers) enters the expert popularity\n", g_seed.filled, g_seed.n_layers_seen, g_seed.n_layer);
            llama_moe_hybrid_seed_impl(g_seed.ids.data(), g_seed.filled, nullptr, nullptr);
        }
        g_seed.valid = false;
    }
    if (g_hp.on && !g_hp.failed) {
        if (!g_hp.active && n_tokens >= g_hp.min_tokens && !llama_lm_prefill_pending) {
            hybrid_prefill_begin(ctx);
        } else if (g_hp.active && n_tokens <= 16) {
            // the big ubatch stays for the chunks that follow the big batches (the 516-token checkpoint chunk); a decode step, a speculative step or the 4-token chunk closes the window
            hybrid_prefill_end(ctx);
        }
    }
    if (g_lm_regrow_pending && !llama_lm_prefill_pending && n_tokens <= 16) {
        hybrid_prefill_regrow(ctx);
    }
    if (g_seed.on) {
        // probe the prompt-like decodes below the window's size (the checkpoint chunk): the callback reads the router's top-k of the last K tokens; re-applied every call because a re-reserve replaces the scheduler
        const int32_t hi = g_hp.on ? g_hp.min_tokens : 1024;
        const bool    want = n_tokens >= 17 && n_tokens < hi;
        ctx->set_eval_cb(want ? hybrid_probe_cb : g_seed.orig_cb, want ? (void *) &g_seed : g_seed.orig_ud);
    }
}

static std::thread       g_watch;
static std::atomic<bool> g_watch_started{false};
static std::atomic<bool> g_watch_stop{false};

// measurement only: the runtime's free device memory while the engine exists (see g31e_free_watch_apply.py.txt)
static void hybrid_free_watch(int period_ms) {
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            dev = ggml_backend_dev_get(i);
            break;
        }
    }
    if (dev == nullptr) {
        LLAMA_LOG_WARN("hybrid-moe: free-watch: no GPU device found\n");
        return;
    }
    LLAMA_LOG_WARN("hybrid-moe: free-watch: started, period %d ms\n", period_ms);
    int64_t lowest = INT64_MAX, logged = INT64_MAX;
    int64_t cache_bytes = 0;
    int     n_slot = 0;
    while (!g_watch_stop.load()) {
        if (!llama_moe_hybrid_cache_info_impl(&cache_bytes, &n_slot)) {
            n_slot = 0;    // the cache is being rebuilt (or is gone): sample the memory anyway
        }
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        lowest = std::min<int64_t>(lowest, (int64_t) free_b);
        if (lowest < logged - 64*1048576) {
            logged = lowest;
            LLAMA_LOG_WARN("hybrid-moe: free-watch: new minimum of free device memory %lld MiB (expert cache %d slots)\n", (long long) (lowest/1048576), n_slot);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(period_ms));
    }
    LLAMA_LOG_WARN("hybrid-moe: free-watch: the engine is gone; lowest free device memory %lld MiB\n", (long long) (lowest/1048576));
}

// --hybrid-moe-prefill-free-all (env LLAMA_MOE_HYBRID_PREFILL_FREE_ALL=1, set by the server): a pass starts from the floor of the expert cache, whatever it needs
static bool hybrid_prefill_free_all() {
    static const bool on = [] { const char * v = getenv("LLAMA_MOE_HYBRID_PREFILL_FREE_ALL"); return v != nullptr && atoi(v) > 0; }();
    return on;
}

// G32: the layer-major prefill needs the slot window, the slab and the pass's compute buffer: the expert cache gives the room (begin) and takes it back (end)
static bool hybrid_lm_vram(llama_context * ctx, int64_t need_bytes, int begin) {
    if (ctx != g_hybrid_ctx) {
        return true;
    }
    hybrid_idle_touch();
    if (g_idle_on.load(std::memory_order_relaxed) && (g_trim_pts & (begin ? 2 : 4)) != 0) {
        g_trim_at_us.store(hybrid_idle_now_us() + g_trim_delay_us);
    }
    if (begin) {
        llama_moe_hybrid_ram_lock_pause_impl();
        if (g_hp.active) {
            // a window opened for an earlier batch of this request (one the pass could not take) holds ~0.8 GiB of compute buffers: close it, the pass takes this batch
            hybrid_prefill_end(ctx, false);
        }
        const int64_t margin_b = g_hybrid_keep_free + g_hybrid_safety;
        const int64_t target_b = need_bytes + margin_b;
        // the pass blocks the server loop, so no decode runs while it holds the room: the cache may drop below the decode floor for its duration (it regrows at the first small decode)
        const int     pass_floor = std::max(2, g_hybrid_min_slots/4);
        bool shrunk = false;
        int64_t cache_b0 = 0, cache_b1 = 0;
        int     slots0 = 0, slots1 = 0;
        llama_moe_hybrid_cache_info_impl(&cache_b0, &slots0);
        const int64_t free0 = hybrid_free_bytes();
        bool room_ok = true;
        // --hybrid-moe-prefill-free-all: whatever the pass needs, the whole cache goes (a pass reads its own slot window only; where it cannot be released it shrinks to the floor). No KV commit
        // inside the pass can shrink the cache then, and the cache comes back at the first small decode.
        const bool freed_all = hybrid_prefill_free_all() && slots0 > 0 && (llama_moe_hybrid_release_cache_impl() || (slots0 > pass_floor && llama_moe_hybrid_resize_impl(pass_floor)));
        if (freed_all) {
            shrunk = true;
        } else if (free0 < target_b) {
            // make_room estimates the freed bytes from the mean row size, so a shrink can land a MiB short of the target: aim above it, the check below stays at the target
            // the shrink uploads nothing: the survivors are experts that are on the card, and the pass copies them from there into its slots
            room_ok = llama_moe_hybrid_make_room_impl(target_b + (int64_t) 64*1048576, 0, pass_floor, &shrunk, true);
            if (hybrid_free_bytes() < target_b) {
                bool shrunk2 = false;
                room_ok = llama_moe_hybrid_make_room_impl(target_b + (int64_t) 256*1048576, 0, pass_floor, &shrunk2, true) && room_ok;
                shrunk = shrunk || shrunk2;
            }
            // not enough at the floor: the whole cache goes, as with --hybrid-moe-prefill-free-all
            if (hybrid_free_bytes() < target_b && llama_moe_hybrid_release_cache_impl()) {
                shrunk  = true;
                room_ok = true;
            }
        }
        if (shrunk) {
            ctx->drop_graph_reuse();
        }
        g_lm_slots_before = shrunk ? slots0 : 0;      // the stash is only worth building when the cache shrank (a regrow follows)
        if (hybrid_free_bytes() < target_b) {
            llama_moe_hybrid_cache_info_impl(&cache_b1, &slots1);
            LLAMA_LOG_WARN("hybrid-moe: lm-prefill: no room for %.0f MiB + margin %.0f MiB: free %lld -> %lld MiB, expert cache %d -> %d slots (min %d), make_room %s, shrunk %d\n",
                           (double) need_bytes/1048576.0, (double) margin_b/1048576.0, (long long) (free0/1048576), (long long) (hybrid_free_bytes()/1048576), slots0, slots1, g_hybrid_min_slots,
                           room_ok ? "true" : "false", shrunk ? 1 : 0);
            if (shrunk) {
                // not at once: with --lm-prefill-free-sched the caller has given the context's compute buffers back for this attempt and reserves them again now; a regrow here takes
                // that memory and the reservation fails (HTTP 500, "failed to allocate compute pp buffers"). The cache grows back at the first small decode, as after a pass.
                g_lm_regrow_pending = true;
            }
            return false;
        }
        if (hybrid_diag()) {
            LLAMA_LOG_WARN("hybrid-moe: lm-prefill: room for %.0f MiB made (%s), free %lld MiB\n", (double) need_bytes/1048576.0, shrunk ? "the expert cache shrank" : "no shrink needed", (long long) (hybrid_free_bytes()/1048576));
        }
        return true;
    }
    // the cache grows back at the first small decode (the checkpoint chunk of the server is not one; the first token of the answer is): consecutive passes of one request, and the chunks between them, share one shrink
    g_lm_regrow_pending = true;
    return true;
}

// T-POOL-03 (--hybrid-moe-pool): the room of a layer-major pass whose slot window lives in the expert pool: the pool gives the window and keeps a smaller decode cache above it, so
// that need_bytes (the pass without its window) and the margin stay free
static bool hybrid_lm_window(llama_context * ctx, int64_t need_bytes, int window_slots, int begin) {
    if (begin == -1) {
        return ctx == g_hybrid_ctx && llama_moe_hybrid_pool_window_ok_impl();
    }
    if (ctx != g_hybrid_ctx) {
        return false;
    }
    hybrid_idle_touch();
    if (g_idle_on.load(std::memory_order_relaxed) && (g_trim_pts & (begin == 1 ? 2 : 4)) != 0) {
        g_trim_at_us.store(hybrid_idle_now_us() + g_trim_delay_us);
    }
    if (begin != 1) {
        llama_moe_hybrid_window_leave_impl(begin == 2);
        g_lm_regrow_pending = true;     // the cache grows back (and releases what the window leaves) at the first small decode
        return true;
    }
    llama_moe_hybrid_ram_lock_pause_impl();
    if (g_hp.active) {
        hybrid_prefill_end(ctx, false);
    }
    const int64_t margin_b   = g_hybrid_keep_free + g_hybrid_safety;
    const int64_t target_b   = need_bytes + margin_b;
    const int     pass_floor = std::max(2, g_hybrid_min_slots/4);
    const int64_t free0      = hybrid_free_bytes();
    int slots0 = 0, slots1 = 0;
    bool ok = llama_moe_hybrid_window_enter_impl(window_slots, target_b, pass_floor, hybrid_prefill_free_all(), &slots0, &slots1);
    g_lm_slots_before = 0;
    if (!ok || hybrid_free_bytes() < target_b) {
        LLAMA_LOG_WARN("hybrid-moe: lm-prefill: no pool window of %d banks with %.0f MiB + margin %.0f MiB free: free %lld -> %lld MiB, expert cache %d -> %d slots (min %d)\n",
                       window_slots, (double) need_bytes/1048576.0, (double) margin_b/1048576.0, (long long) (free0/1048576), (long long) (hybrid_free_bytes()/1048576), slots0, slots1, pass_floor);
        if (ok) {
            llama_moe_hybrid_window_leave_impl(false);
            g_lm_regrow_pending = true;     // at the first small decode (see hybrid_lm_vram)
        }
        return false;
    }
    if (hybrid_diag() || getenv("LLAMA_LM_LOG") != nullptr) {
        LLAMA_LOG_WARN("hybrid-moe: lm-prefill: pool window of %d banks taken, %.0f MiB for the pass, expert cache %d -> %d slots, free %lld -> %lld MiB\n", window_slots,
                       (double) need_bytes/1048576.0, slots0, slots1, (long long) (free0/1048576), (long long) (hybrid_free_bytes()/1048576));
    }
    return true;
}

static void hybrid_kv_pressure(llama_context * lctx, int64_t commit_bytes) {
    GGML_UNUSED(lctx);   // not trusted: the registered context is the one whose graphs hold the old cache tensors
    if (g_hybrid_ctx == nullptr) {
        return;   // no instance registered on this thread (the hook pointers are process-wide, the state is per thread)
    }
    bool shrunk = false;
    if (!llama_moe_hybrid_make_room_impl(commit_bytes + g_hybrid_keep_free + g_hybrid_safety, g_hybrid_slack, g_hybrid_min_slots, &shrunk)) {
        LLAMA_LOG_WARN("%s: hybrid-moe: could not make room for a KV commit of %.1f MiB\n", __func__, (double) commit_bytes/1048576.0);
        return;
    }
    if (shrunk && g_hybrid_ctx != nullptr) {
        g_hybrid_ctx->drop_graph_reuse();
    }
}
#endif

void llama_hybrid_set_margin(struct llama_context * ctx, int32_t keep_free_mib, int32_t safety_mib, int32_t slack_mib, int32_t min_slots) {
#ifdef LLAMA_LAYER_STREAMING
    const int64_t MiB = 1048576;
    g_hybrid_keep_free = (int64_t) keep_free_mib*MiB;
    g_hybrid_safety    = (int64_t) safety_mib*MiB;
    g_hybrid_slack     = (int64_t) slack_mib*MiB;
    g_hybrid_min_slots = min_slots > 0 ? min_slots : 8;
    g_hybrid_ctx       = ctx;
    llama_moe_hybrid_set_keep_stats(true);
    llama_kv_lazy_pressure_cb = hybrid_kv_pressure;
    llama_lm_vram_hook        = hybrid_lm_vram;
    llama_lm_window_hook      = hybrid_lm_window;
    llama_lm_seed_hook        = hybrid_lm_seed;
    {
        static const bool stash_on = getenv("LLAMA_HYBRID_STASH") != nullptr && atoi(getenv("LLAMA_HYBRID_STASH")) != 0;
        llama_lm_stash_begin_hook = stash_on ? hybrid_lm_stash_begin : nullptr;
        llama_lm_stash_copy_hook  = stash_on ? hybrid_lm_stash_copy : nullptr;
    }
    {
        static const bool manifest_on = getenv("LLAMA_HYBRID_MANIFEST") != nullptr && atoi(getenv("LLAMA_HYBRID_MANIFEST")) != 0;
        g_mf = hybrid_manifest_state();
        llama_hybrid_batch_hook = manifest_on ? hybrid_batch_hook : nullptr;
    }
#ifdef _WIN32
    if (const char * c = getenv("LLAMA_HYBRID_CRASH_TRACE"); c != nullptr && atoi(c) > 0) {
        static std::atomic<bool> installed{false};
        if (!installed.exchange(true)) {
            AddVectoredExceptionHandler(1, hybrid_crash_filter);
        }
    }
#endif
#ifdef _WIN32
    const char * ws_lock = getenv("LLAMA_MOE_HYBRID_RAM_LOCK_MIB");
    if (const char * m = getenv("LLAMA_HYBRID_WS_MAX_GIB"); m != nullptr && atof(m) > 0.0 && ws_lock != nullptr && atoi(ws_lock) > 0) {
        // both set the process working-set quota, the second call undoes the first
        LLAMA_LOG_WARN("hybrid-moe: LLAMA_HYBRID_WS_MAX_GIB ignored: it conflicts with the expert memory lock (LLAMA_MOE_HYBRID_RAM_LOCK_MIB)\n");
    } else if (m != nullptr && atof(m) > 0.0) {
        // SOFT by default (plan 12.18: measured inert); LLAMA_HYBRID_WS_MAX_HARD=1 makes it a hard limit
        const bool   hard = getenv("LLAMA_HYBRID_WS_MAX_HARD") != nullptr && atoi(getenv("LLAMA_HYBRID_WS_MAX_HARD")) != 0;
        const SIZE_T mx   = (SIZE_T) (atof(m)*1073741824.0);
        const BOOL   ok   = SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T) (256ull << 20), mx, (hard ? QUOTA_LIMITS_HARDWS_MAX_ENABLE : QUOTA_LIMITS_HARDWS_MAX_DISABLE) | QUOTA_LIMITS_HARDWS_MIN_DISABLE);
        LLAMA_LOG_WARN("hybrid-moe: %s working-set maximum %.1f GiB: %s (error %lu)\n", hard ? "HARD" : "soft", atof(m), ok ? "set" : "FAILED", ok ? 0UL : (unsigned long) GetLastError());
    }
#endif
    // the watcher runs when either trigger is asked for: LLAMA_HYBRID_IDLE_TRIM_S (between requests, points 1/2/4) or LLAMA_HYBRID_TRIM_AVAIL_MIB (whenever the available memory is low; measured best at 4096 on a 61.7 GiB machine, plan 12.18-12.19)
    const double  idle_s_env = getenv("LLAMA_HYBRID_IDLE_TRIM_S") != nullptr ? atof(getenv("LLAMA_HYBRID_IDLE_TRIM_S")) : 0.0;
    const int64_t avail_env  = hybrid_env_mib("LLAMA_HYBRID_TRIM_AVAIL_MIB");
    const double  pred_env   = getenv("LLAMA_HYBRID_TRIM_PREDICT_S") != nullptr ? atof(getenv("LLAMA_HYBRID_TRIM_PREDICT_S")) : 0.0;      // plan 12.25: the predictive trigger, the seconds a trim needs (3 is a first guess: a trim takes 2-3 s to give pages back, plan 12.24; round 120 tests it)
#ifdef _WIN32
    if (const char * v = getenv("LLAMA_HYBRID_DEBUG_PRIVATE_MIB"); v != nullptr && atoll(v) > 0 && g_debug_private == nullptr) {
        // MEASUREMENT ONLY (plan 12.25): a block of private pageable memory that the process holds and never touches again, a stand-in for a large private set (saved prompts, host buffers) that a
        // whole-process trim sends to the modified list and the pagefile
        const SIZE_T n = (SIZE_T) atoll(v) << 20;
        g_debug_private = VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (g_debug_private != nullptr) {
            memset(g_debug_private, 1, n);
            LLAMA_LOG_WARN("hybrid-moe: DEBUG: %lld MiB of private pageable memory held (measurement only)\n", (long long) atoll(v));
            if (const char * tv = getenv("LLAMA_HYBRID_DEBUG_PRIVATE_TOUCH_MIB"); tv != nullptr && atoll(tv) > 0) {
                g_debug_touch_b = std::min<SIZE_T>(n, (SIZE_T) atoll(tv) << 20);
                g_debug_tick = 0;
                g_debug_touch_us = 0;
                g_debug_touch_n = 0;
                LLAMA_LOG_WARN("hybrid-moe: DEBUG: %lld MiB of it are read again every 5 s\n", (long long) (g_debug_touch_b >> 20));
            }
        } else {
            LLAMA_LOG_WARN("hybrid-moe: DEBUG: could not commit %lld MiB\n", (long long) atoll(v));
        }
    }
#endif
    // plan 12.30: with none of the trim variables set the pressure trigger is ARMED BY DEFAULT for a model that does not fit the RAM (llama_hybrid_trim_default_thr_mib); LLAMA_HYBRID_TRIM_AVAIL_MIB=0 turns it off
    int64_t avail_mib = avail_env;
    bool    trim_defaulted = false;
    {
        const char * ae = getenv("LLAMA_HYBRID_TRIM_AVAIL_MIB");
        if ((ae == nullptr || *ae == '\0') && getenv("LLAMA_HYBRID_TRIM_PREDICT_S") == nullptr && getenv("LLAMA_HYBRID_IDLE_TRIM_S") == nullptr && ctx != nullptr) {
#ifdef _WIN32
            const bool win = true;
#else
            const bool win = false;
#endif
            const int64_t ram   = llama_moe_hybrid_total_phys_impl();
            const int64_t model = (int64_t) llama_model_size(llama_get_model(ctx));
            avail_mib = llama_hybrid_trim_default_thr_mib(ram, model, win);
            trim_defaulted = avail_mib > 0;
            if (avail_mib > 0) {
                LLAMA_LOG_WARN("hybrid-moe: the working-set trim is ARMED BY DEFAULT: threshold %lld MiB (the model, %.1f GiB, does not fit the installed memory, %.1f GiB; LLAMA_HYBRID_TRIM_AVAIL_MIB=0 turns it off, plan 12.30)\n",
                               (long long) avail_mib, (double) model / 1073741824.0, (double) ram / 1073741824.0);
            }
        }
    }
    if ((idle_s_env > 0.0 || avail_mib > 0 || pred_env > 0.0) && !g_idle_started.exchange(true)) {
        g_pred_tau_s   = pred_env > 0.0 ? std::max(0.2, std::min(pred_env, 30.0)) : 0.0;      // below 0.2 s a 100 ms tick could not act on it, above 30 s it would trim at 16 GiB whatever the speed
        const int64_t floor_mib = hybrid_env_mib("LLAMA_HYBRID_TRIM_FLOOR_MIB");
        g_pred_floor_b = (floor_mib > 0 ? floor_mib : 300)*1048576;
        g_pred         = llama_hybrid_trim_pred();
        if (g_pred_tau_s > 0.0) {
            LLAMA_LOG_WARN("hybrid-moe: idle trim: predictive rule on: tau %.1f s, floor %lld MiB (hard level %lld MiB), acts below %lld MiB\n", g_pred_tau_s, (long long) (g_pred_floor_b >> 20), (long long) ((4*g_pred_floor_b) >> 20), (long long) (g_pred_cap_b >> 20));
        }
        g_idle_stop = false;
        g_idle_on   = true;
        g_trim_mode      = getenv("LLAMA_HYBRID_IDLE_TRIM_MODE") != nullptr ? atoi(getenv("LLAMA_HYBRID_IDLE_TRIM_MODE")) : 0;
        if (const char * rl = getenv("LLAMA_MOE_HYBRID_RAM_LOCK_MIB"); g_trim_mode == 1 && rl != nullptr && atoi(rl) > 0) {
            LLAMA_LOG_WARN("hybrid-moe: idle trim: mode 1 unlocks the expert pages, which would undo the expert memory lock: mode 0 is used\n");
            g_trim_mode = 0;
        }
        g_trim_avail_mib = avail_mib;
        g_noop_streak    = 0;
        g_trim_in_prefill = getenv("LLAMA_HYBRID_TRIM_IN_PREFILL") != nullptr && atoi(getenv("LLAMA_HYBRID_TRIM_IN_PREFILL")) != 0;
        g_trim_selfcheck = getenv("LLAMA_HYBRID_TRIM_SELFCHECK") != nullptr && *getenv("LLAMA_HYBRID_TRIM_SELFCHECK") != '\0' ? atoi(getenv("LLAMA_HYBRID_TRIM_SELFCHECK")) != 0 : trim_defaulted;
        g_trim_pts      = getenv("LLAMA_HYBRID_IDLE_TRIM_POINTS") != nullptr ? atoi(getenv("LLAMA_HYBRID_IDLE_TRIM_POINTS")) : (idle_s_env > 0.0 ? 1 : 0);      // the pressure trigger alone leaves the boundary points off
        g_trim_delay_us = getenv("LLAMA_HYBRID_IDLE_TRIM_DELAY_S") != nullptr ? (int64_t) (std::max(0.0, atof(getenv("LLAMA_HYBRID_IDLE_TRIM_DELAY_S")))*1e6) : 1000000;
        g_trim_at_us.store(0);
        hybrid_idle_touch();
        llama_hybrid_decode_hook = hybrid_decode_hook;
        g_idle_th = new std::thread(hybrid_idle_watch, std::max(0.5, idle_s_env > 0.0 ? idle_s_env : 1.0));      // not below 0.5 s: a smaller value would trim between the tokens of a decode
    }
    if (const char * w = getenv("LLAMA_HYBRID_FREE_WATCH_MS"); w != nullptr && atoi(w) > 0 && !g_watch_started.exchange(true)) {
        g_watch_stop = false;
        g_watch = std::thread(hybrid_free_watch, atoi(w));
    }
#else
    GGML_UNUSED(ctx); GGML_UNUSED(keep_free_mib); GGML_UNUSED(safety_mib); GGML_UNUSED(slack_mib); GGML_UNUSED(min_slots);
#endif
}

void llama_hybrid_set_prefill(struct llama_context * ctx, int32_t ubatch_big, int32_t min_tokens, int32_t max_slots) {
#ifdef LLAMA_LAYER_STREAMING
    g_hp = hybrid_prefill_state();
    if (ubatch_big <= 0 || ctx == nullptr || ctx != g_hybrid_ctx) {
        return;
    }
    g_hp.on         = true;
    g_hp.big        = (uint32_t) ubatch_big;
    g_hp.min_tokens = min_tokens > 0 ? min_tokens : 1024;
    g_hp.max_slots  = max_slots > 0 ? max_slots : 256;
    llama_hybrid_decode_hook = hybrid_decode_hook;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(ubatch_big); GGML_UNUSED(min_tokens); GGML_UNUSED(max_slots);
#endif
}

void llama_hybrid_set_seed(struct llama_context * ctx, int32_t n_tokens) {
#ifdef LLAMA_LAYER_STREAMING
    g_seed = hybrid_seed_state();
    if (n_tokens <= 0 || ctx == nullptr || ctx != g_hybrid_ctx) {
        return;
    }
    int n_layer = 0, n_used = 0;
    if (!llama_moe_hybrid_seed_impl(nullptr, 0, &n_layer, &n_used)) {
        return;
    }
    g_seed.on      = true;
    g_seed.K       = n_tokens;
    g_seed.n_layer = n_layer;
    g_seed.n_used  = n_used;
    if (!llama_moe_hybrid_layer_map_impl(g_seed.eng_of_abs)) {
        return;
    }
    g_seed.ids.assign((size_t) n_tokens*n_layer*n_used, -1);
    g_seed.orig_cb = ctx->get_cparams().cb_eval;
    g_seed.orig_ud = ctx->get_cparams().cb_eval_user_data;
    llama_hybrid_decode_hook = hybrid_decode_hook;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(n_tokens);
#endif
}

void llama_hybrid_set_busy(bool busy) {
#ifdef LLAMA_LAYER_STREAMING
    if (!g_idle_on.load(std::memory_order_relaxed)) {
        return;
    }
    const int v = busy ? 1 : 0;
    if (!busy) {
        g_in_prompt.store(false);
    }
    if (g_srv_busy.exchange(v) != v) {
        hybrid_idle_touch();      // busy -> idle starts the quiet time; idle -> busy marks the burst
    }
#else
    GGML_UNUSED(busy);
#endif
}

#ifdef LLAMA_LAYER_STREAMING
extern "C" {
#ifdef _WIN32
__declspec(dllimport)
#endif
void ggml_backend_cuda_lazy_set_thread_device(int device);   // ggml-cuda.cu
}
#endif

void llama_hybrid_bind_thread(int32_t cuda_ordinal) {
#ifdef LLAMA_LAYER_STREAMING
    ggml_backend_cuda_lazy_set_thread_device((int) cuda_ordinal);
    llama_moe_hybrid_set_instance_thread(true);
#else
    GGML_UNUSED(cuda_ordinal);
#endif
}

void llama_hybrid_shutdown(void) {
#ifdef LLAMA_LAYER_STREAMING
    static std::mutex shutdown_mtx;
    std::lock_guard<std::mutex> shutdown_lock(shutdown_mtx);   // --gpu-instances: instances can shut down at the same time and the watcher threads below are process-wide
    g_seed = hybrid_seed_state();   // the process-wide hook pointers stay: they are inert on a thread without a registered context (another instance may still run)
    llama_moe_hybrid_set_keep_stats(false);
    g_hp = hybrid_prefill_state();
    g_lm_slots_before = 0;
    g_mf = hybrid_manifest_state();
    g_watch_stop = true;
    if (g_watch.joinable()) {
        g_watch.join();
    }
    g_watch_started = false;
    g_idle_stop = true;
    g_idle_on   = false;
    if (g_idle_th != nullptr) {
        if (g_idle_th->joinable()) {
            g_idle_th->join();
        }
        delete g_idle_th;
        g_idle_th = nullptr;
    }
    g_srv_busy = -1;
    g_in_prompt.store(false);
    g_idle_started = false;
    g_noop_streak = 0;
    g_trim_selfcheck = false;
    g_pred_tau_s = 0.0;
    g_pred = llama_hybrid_trim_pred();
#ifdef _WIN32
    if (g_debug_private != nullptr) {
        VirtualFree(g_debug_private, 0, MEM_RELEASE);
        g_debug_private = nullptr;
        g_debug_touch_b = 0;
    }
#endif
    g_trim_cool_len_us = 10000000;
    g_trim_cool_us     = 0;
    llama_moe_hybrid_stash_poll_impl(true);
    g_hybrid_ctx = nullptr;
#endif
}

bool llama_hybrid_active(void) {
#ifdef LLAMA_LAYER_STREAMING
    int64_t cache_bytes = 0;
    int     n_slot      = 0;
    return llama_moe_hybrid_cache_info_impl(&cache_bytes, &n_slot);
#else
    return false;
#endif
}

// --mmproj-on-demand: room for the vision projector between two decodes. The cheapest memory goes first: the context's compute buffers (--lm-prefill-free-sched; reserving them again takes
// about 50 ms), then as much of the expert cache as is still missing (those experts have to be uploaded again), and the whole cache only when that is not enough.
#ifdef LLAMA_LAYER_STREAMING
static thread_local bool g_user_sched_freed = false;
#endif

bool llama_hybrid_vram_acquire(struct llama_context * ctx, int64_t need_bytes) {
#ifdef LLAMA_LAYER_STREAMING
    if (ctx != g_hybrid_ctx) {
        return true;
    }
    hybrid_idle_touch();
    llama_moe_hybrid_ram_lock_pause_impl();
    if (g_hp.active) {
        hybrid_prefill_end(ctx, false);
    }
    const int64_t margin_b = g_hybrid_keep_free + g_hybrid_safety;
    const int64_t target_b = need_bytes + margin_b;
    const int64_t free0    = hybrid_free_bytes();
    int64_t cache_b = 0;
    int     slots0 = 0, slots1 = 0;
    llama_moe_hybrid_cache_info_impl(&cache_b, &slots0);
    if (free0 < target_b) {
        g_user_sched_freed = ctx->lm_idle_sched_free();
    }
    if (hybrid_free_bytes() < target_b) {
        const int floor_slots = std::max(2, g_hybrid_min_slots/4);
        bool shrunk = false;
        llama_moe_hybrid_make_room_impl(target_b + (int64_t) 64*1048576, 0, floor_slots, &shrunk, true);     // the cache grows back right after the encode
        if (hybrid_free_bytes() < target_b) {
            shrunk = llama_moe_hybrid_release_cache_impl() || shrunk;
        }
        if (shrunk) {
            ctx->drop_graph_reuse();
            g_lm_regrow_pending = true;
        }
    }
    llama_moe_hybrid_cache_info_impl(&cache_b, &slots1);
    g_lm_slots_before = 0;
    if (hybrid_free_bytes() < target_b) {
        LLAMA_LOG_WARN("hybrid-moe: no room for %.0f MiB + margin %.0f MiB for the vision projector: free %lld -> %lld MiB, expert cache %d -> %d slots\n", (double) need_bytes/1048576.0,
                       (double) margin_b/1048576.0, (long long) (free0/1048576), (long long) (hybrid_free_bytes()/1048576), slots0, slots1);
        llama_hybrid_vram_release(ctx);
        return false;
    }
    if (hybrid_diag() || getenv("LLAMA_LM_LOG") != nullptr) {
        LLAMA_LOG_WARN("hybrid-moe: room for %.0f MiB for the vision projector: free %lld -> %lld MiB, expert cache %d -> %d slots%s\n", (double) need_bytes/1048576.0, (long long) (free0/1048576),
                       (long long) (hybrid_free_bytes()/1048576), slots0, slots1, g_user_sched_freed ? ", compute buffers given back" : "");
    }
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(need_bytes);
    return false;
#endif
}

void llama_hybrid_vram_release(struct llama_context * ctx) {
#ifdef LLAMA_LAYER_STREAMING
    if (ctx != g_hybrid_ctx) {
        return;
    }
    hybrid_idle_touch();
    if (g_user_sched_freed) {
        // before the cache grows back (at the first small decode), so that the buffers have their room
        g_user_sched_freed = false;
        ctx->lm_main_sched_back();
    }
    g_lm_regrow_pending = true;     // as after a pass: the cache grows back at the first small decode
#else
    GGML_UNUSED(ctx);
#endif
}

bool llama_hybrid_auto_size(struct llama_context * ctx, int32_t keep_free_mib, int32_t safety_mib, int32_t min_slots, int32_t max_slots,
                            int32_t * slots_before, int32_t * slots_after, int32_t * free_before_mib) {
#ifdef LLAMA_LAYER_STREAMING
    const int64_t MiB = 1048576;
    int     before = 0, after = 0;
    int64_t free_before = 0;
    if (!llama_moe_hybrid_auto_resize_impl((int64_t) keep_free_mib*MiB, (int64_t) safety_mib*MiB, (int) min_slots, (int) max_slots, &before, &after, &free_before)) {
        return false;
    }
    // G32s: the count the cache was sized with is also the ceiling of every later regrow (after a layer-major pass, after a prefill window); a fixed --hybrid-moe-slots N must stay N
    g_hp.max_slots = max_slots > 0 ? max_slots : 256;
    if (slots_before != nullptr) {
        *slots_before = before;
    }
    if (slots_after != nullptr) {
        *slots_after = after;
    }
    if (free_before_mib != nullptr) {
        *free_before_mib = (int32_t) (free_before / MiB);
    }
    if (ctx != nullptr && after != before) {
        ctx->drop_graph_reuse();
    }
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(keep_free_mib); GGML_UNUSED(safety_mib); GGML_UNUSED(min_slots); GGML_UNUSED(max_slots);
    GGML_UNUSED(slots_before); GGML_UNUSED(slots_after); GGML_UNUSED(free_before_mib);
    return false;
#endif
}
