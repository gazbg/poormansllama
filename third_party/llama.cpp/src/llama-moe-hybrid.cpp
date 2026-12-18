#include "llama-moe-hybrid.h"

#ifdef LLAMA_LAYER_STREAMING

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-lean.h"
#include "llama-moe-miss-read.h"
#include "llama-moe-ahead.h"
#include "llama-expert-pool.h"
#include "llama-expert-lock.h"
#include "gguf.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <array>
#include <unordered_map>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

// defined in ggml/src/ggml-cuda/moe-hybrid.cu (not in ggml-cuda.h: every CUDA translation unit includes that header)
extern "C" {
#ifdef _WIN32
__declspec(dllimport)
#endif
void ggml_backend_cuda_moe_hybrid_set_timeout_ms(int ms);
#ifdef _WIN32
__declspec(dllimport)
#endif
void ggml_backend_cuda_moe_hybrid_g1_in(ggml_backend_t backend, const float * x_src, const int32_t * ids_src, const float * w_src, float * x_dst, int32_t * ids_dst, float * w_dst, int n_embd, int m);
#ifdef _WIN32
__declspec(dllimport)
#endif
void ggml_backend_cuda_moe_hybrid_g1_out(ggml_backend_t backend, const float * y_src, float * y_dst, volatile int32_t * res_seq, int n_embd, int32_t seq);
#ifdef _WIN32
__declspec(dllimport)
#endif
int64_t ggml_backend_cuda_dbg_nodes_launched(void);
#ifdef _WIN32
__declspec(dllimport)
#endif
int ggml_backend_cuda_dbg_in_compute(void);
#ifdef _WIN32
__declspec(dllimport)
#endif
int ggml_backend_cuda_dbg_aux_idx(void);
#ifdef _WIN32
__declspec(dllimport)
#endif
void ggml_backend_cuda_moe_hybrid_set_xdump(void * dev_ptr, int n_tok);
// unified expert pool (--hybrid-moe-pool), defined in ggml-cuda.cu
#ifdef _WIN32
__declspec(dllimport)
#endif
ggml_backend_buffer_t ggml_backend_cuda_pool_buffer_new(ggml_backend_buffer_type_t buft, size_t size, size_t handle);
#ifdef _WIN32
__declspec(dllimport)
#endif
bool ggml_backend_cuda_pool_buffer_commit(ggml_backend_buffer_t buffer, size_t off, size_t bytes);
#ifdef _WIN32
__declspec(dllimport)
#endif
int64_t ggml_backend_cuda_pool_buffer_release(ggml_backend_buffer_t buffer, size_t off, size_t bytes);
#ifdef _WIN32
__declspec(dllimport)
#endif
bool ggml_backend_cuda_pool_buffer_clear(ggml_backend_buffer_t buffer, size_t off, size_t bytes);
#ifdef _WIN32
__declspec(dllimport)
#endif
size_t ggml_backend_cuda_pool_buffer_committed(ggml_backend_buffer_t buffer);
#ifdef _WIN32
__declspec(dllimport)
#endif
bool ggml_backend_cuda_pool_mmid_ok(ggml_backend_buffer_type_t buft, enum ggml_type type, int width);
}

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#define MOE_HYBRID_PAUSE() _mm_pause()
#else
#define MOE_HYBRID_PAUSE() std::this_thread::yield()
#endif

// T-Q36-AER experimental hybrid MoE decode, host side.
//
// Env (read once when the engine is created):
//   LLAMA_MOE_HYBRID          VRAM cache slots per MoE layer (> 0 enables)
//   LLAMA_MOE_HYBRID_FREQ     required: n_layer lines x n_expert expert counts (train split), used for the
//                             initial cache fill and as the EMA tie-break
//   LLAMA_MOE_HYBRID_B        max promotions per token (default 16, 0 = static cache, < 0 = unlimited)
//   LLAMA_MOE_HYBRID_LAMBDA   EMA decay (default 0.97)
//   LLAMA_MOE_HYBRID_THREADS  host engine threads (default: the physical cores the process may use, minus one)
//   LLAMA_MOE_HYBRID_FIRST    first logical CPU of the engine (default 0)
//   LLAMA_MOE_HYBRID_STRIDE   logical CPU stride between engine threads (default 2)
//   LLAMA_MOE_HYBRID_POLL     engine threadpool poll level (default 100)
//   LLAMA_MOE_HYBRID_SLOW_MS  host request or DMA submission slower than this many ms is logged (default 5, 0 = never)
//   LLAMA_MOE_HYBRID_LOG      optional JSONL path, one record per decoded token
//
// Policy (identical to build/q36-aer-verify/sim_policy.py "ema"): per layer the score of an expert is its
// routing EMA plus a 1e-6 frequency tie-break. Between tokens the up-to-8 best uncached experts are paired
// with the 8 worst cached ones; each pair with a positive score gain is a promotion candidate, and the B
// largest gains over all layers are promoted. A promoted expert takes its victim's slot: the victim leaves
// the published map at once, the newcomer is published only after its DMA (auxiliary stream) completed.
// The engine thread submits a token's promotion copies right after it answers that token's first host
// request: submitted earlier, the copies would hold the copy engine while the graph's inputs upload.

namespace {

using moe_clock = std::chrono::steady_clock;

constexpr int MOE_HYBRID_K = 8; // candidate pairs per layer and token

// the page-aligned ranges of the host (mapped) expert tensors, merged: filled by the engine's constructor, read by the trim that unlocks only these pages (llama_moe_hybrid_trim_expert_ranges_impl)
static std::vector<std::pair<uintptr_t, uintptr_t>> g_moe_hybrid_host_ranges;

static double moe_hybrid_us(moe_clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(moe_clock::now() - t0).count();
}

static int moe_hybrid_env_int(const char * name, int def) {
    const char * v = getenv(name);
    return v && *v ? atoi(v) : def;
}

// (A thread memory-priority knob for the threads that fault expert pages was tried and removed: it cured the slow pass but cost the next decodes 12-23%, plan 11.3.)

// The first logical CPU of each physical core, in the order of the OS (Windows; empty elsewhere). The team is pinned to these when the default CPU numbers do not exist.
static std::vector<int> moe_hybrid_core_cpus() {
    std::vector<int> cpus;
#if defined(_WIN32) && (_WIN32_WINNT >= 0x0601)
    DWORD len = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len) && GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        return cpus;
    }
    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
        return cpus;
    }
    for (DWORD off = 0; off < len; ) {
        const PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf.data() + off);
        for (int c = 0; c < 64; ++c) {
            if (info->Processor.GroupMask[0].Mask & ((KAFFINITY) 1 << c)) {
                cpus.push_back(c);
                break;
            }
        }
        off += info->Size;
    }
#endif
    return cpus;
}

// The default size of the expert team, from the physical cores this process may use: the cores MINUS ONE, at least 1, no cap
// (owner decision, later on 2026-11-09 than the tiered 1 / 2 / 3 rule of ac9f6e04, which it replaces; before both it was min(8, cores)).
// With the default pinning (logical CPU 2 up, stride 2) that is every physical core except core 0, the interrupt core (G16); the
// engine thread is the last team member. Measured on a 16-core machine with the tiered rule's session: team 3 about 107-109 tok/s,
// team 14 110.8; the 4-core i7-4770K's good size was 4, and cores - 1 gives 3 there (not measured).
// The workers busy-spin, so more of them than the physical cores makes them preempt each other and the decoding,
// engine and driver threads for a whole scheduler timeslice (2.4-3.7 ms in the stall log). When the topology
// cannot be read the default is 3.
static int moe_hybrid_physical_cores() {
    int cores = 0;
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        std::set<int> sets;   // the lowest logical CPU of each sibling group identifies the physical core
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &allowed)) {
                continue;
            }
            const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list";
            FILE * f = fopen(path.c_str(), "r");
            int first = -1;
            const bool ok = f != nullptr && fscanf(f, "%d", &first) == 1 && first >= 0;
            if (f != nullptr) {
                fclose(f);
            }
            if (!ok) {
                sets.clear();   // no usable topology
                break;
            }
            sets.insert(first);
        }
        cores = (int) sets.size();
    }
#elif defined(_WIN32) && (_WIN32_WINNT >= 0x0601)
    cores = (int) moe_hybrid_core_cpus().size();
#endif // defined(__linux__)
    return cores;
}

static int moe_hybrid_default_threads() {
    const int cores = moe_hybrid_physical_cores();
    if (cores <= 0) {
        return 3;
    }
    return std::max(1, cores - 1);
}

struct moe_hybrid_pf_abort_ctx {
    const volatile int32_t * req[GGML_MOE_HYBRID_MAX_WIDTH];
    const int32_t *          served;
};

// true when a mailbox holds a request that has not been answered: a prefetch in progress must give way to it
static bool moe_hybrid_pf_abort(void * p) {
    const moe_hybrid_pf_abort_ctx * c = (const moe_hybrid_pf_abort_ctx *) p;
    for (int k = 0; k < GGML_MOE_HYBRID_MAX_WIDTH; ++k) {
        if (*c->req[k] != c->served[k]) {
            return true;
        }
    }
    return false;
}

static double moe_hybrid_env_double(const char * name, double def) {
    const char * v = getenv(name);
    return v && *v ? strtod(v, nullptr) : def;
}

struct moe_hybrid_host_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_gallocr_t ga  = nullptr;
    ggml_tensor  * x   = nullptr; // F32 [n_embd, 1]
    ggml_tensor  * ids = nullptr; // I32 [m, 1]
    ggml_tensor  * w   = nullptr; // F32 [1, m, 1]
    ggml_tensor  * out = nullptr; // F32 [n_embd, 1]
};

struct moe_hybrid_promo {
    int l;
    int e;
    int s;
};

struct moe_hybrid_pair {
    double gain;
    int    l;
    int    cand;
    int    victim;
};

// G1: one request to the second GPU's expert tier, in pinned memory. The engine thread posts it (x points into the row's mailbox), the G1 thread serves it and writes y.
struct moe_hybrid_g1_req {
    volatile int32_t req_seq;
    int32_t          pad0[15];
    int32_t          layer;
    int32_t          m;
    int32_t          err;
    int32_t          pad1;
    int32_t          slots[GGML_MOE_HYBRID_MAX_USED];
    float            w[GGML_MOE_HYBRID_MAX_USED];
    const float *    x;
    int64_t          t_post;      // steady-clock ns when the engine thread posted it (diagnostics)
    int64_t          pad2[6];
    volatile int32_t res_seq;
    int32_t          pad3[15];
    float            y[GGML_MOE_HYBRID_MAX_EMBD];
};

std::atomic<bool> g_moe_hybrid_keep_stats{false};   // see llama_moe_hybrid_set_keep_stats()

static thread_local bool g_moe_hybrid_instance_thread = false;   // this thread serves one of several instances (--gpu-instances), see llama_moe_hybrid_set_instance_thread()

// moe_hybrid_get() compares LLAMA_MOE_HYBRID with the count of the engine, so write it at each change of n_slot. A released cache (0 slots) keeps the last value.
// An instance thread does not write it: another instance must not get it as its creation default.
static void moe_hybrid_publish_slots(int n_slot) {
    if (n_slot <= 0 || g_moe_hybrid_instance_thread) {
        return;
    }
    char v[16];
    snprintf(v, sizeof(v), "%d", n_slot);
#ifdef _WIN32
    _putenv_s("LLAMA_MOE_HYBRID", v);
#else
    setenv("LLAMA_MOE_HYBRID", v, 1);
#endif
}

struct moe_hybrid_engine {
    const llama_model * model = nullptr;
    ggml_backend_t      cuda  = nullptr;

    int n_layer  = 0;
    // T-FL-10: the engine's layers are the MoE layers of the model (a dense leading layer, as in flint, has no routed experts and no engine layer)
    std::vector<int> abs_of_eng;   // engine layer -> absolute layer [n_layer]
    std::vector<int> eng_of_abs;   // absolute layer -> engine layer, -1 for a dense layer [model layers]
    int n_expert = 0;
    int n_used   = 0;
    int n_slot   = 0;
    int n_embd   = 0;
    // read by OTHER threads (the server's free-memory watcher) while resize() runs: they must never touch cache_buf, which resize() frees and re-creates
    std::atomic<int64_t> info_cache_bytes{0};
    std::atomic<int>     info_n_slot{0};      // 0 while the cache is being rebuilt
    std::atomic<bool>    cache_hold{false};   // T-POOL-01: a layer-major pass copies experts from the cache; no resize while set

    int    budget     = 48;
    double lambda     = 0.97;
    int    n_threads  = 8;
    int    cpu_first  = 0;
    int    cpu_stride = 2;
    int    poll       = 100;
    int    pf_bytes   = 0; // LLAMA_MOE_HYBRID_PF: software-prefetch distance of the host mul_mat_id kernels in bytes (0 = off)
    int    timeout_ms = 0; // LLAMA_MOE_HYBRID_TIMEOUT_MS: device-side wait limit (0 = built-in 500 ms)
    FILE * trace_fp   = nullptr; // LLAMA_MOE_HYBRID_TRACE: per-token routing dump for offline policy replay
    int64_t dbg_stall_req = 0; // LLAMA_MOE_HYBRID_DEBUG_STALL=<request>:<ms>: test-only host stall at that request number
    int     dbg_stall_ms  = 0;

    // model host expert tensors per layer
    std::vector<ggml_tensor *> h_up, h_gate, h_down;
    // T-DV-11 (LLAMA_MOE_HYBRID_POOL_MIB > 0): the host banks come from llama_expert_pool, a RAM tier of expert slices read from the model files on demand (no mmap fault path);
    // h_up / h_gate / h_down are then engine-owned views over the pool's reserved ranges (same type and strides as the model's tensors). A slice is acquired before any host access
    // (a host-leg request, a promotion copy) and released after it; an unpinned slice may be evicted.
    std::unique_ptr<llama_expert_pool> pool;
    ggml_context *                     pool_ctx = nullptr;
    std::vector<ggml_backend_buffer_t> pool_bufs;
    std::vector<std::pair<int, int>>   pool_pins;        // (layer, expert) pinned for queued promotion copies, released when those copies are known complete
    double                             pool_wait_us = 0.0;
    int64_t                            pool_n_req   = 0;

    void pool_pin(int l, int e) {
        if (!pool) {
            return;
        }
        std::string perr;
        const int32_t id = e;
        if (!pool->acquire(l, &id, 1, perr)) {
            GGML_ABORT("moe_hybrid: expert pool: %s", perr.c_str());
        }
        pool_pins.emplace_back(l, e);
    }
    void pool_release_pins() {
        if (!pool) {
            return;
        }
        for (const auto & le : pool_pins) {
            const int32_t id = le.second;
            pool->release(le.first, &id, 1);
        }
        pool_pins.clear();
    }
    std::vector<float>         swiglu_lim;   // [n_layer] > 0: the layer's clamped SwiGLU limit (DeepSeek V4.1), 0 = plain SwiGLU; every host path applies the same function as the device
    std::vector<const void *>  registered;

    // G17: slots per layer. Uniform (n_slot everywhere) unless LLAMA_MOE_HYBRID_SPLIT names a file of n_layer weights (per-layer misses of a calibration replay); then layer l gets a share
    // proportional to weight^alpha, clipped to [split_min, split_max], with the same TOTAL n_slot*n_layer (so the VRAM is the same). `slot_off` indexes slot_expert.
    std::vector<int>              slots_l;      // [n_layer]
    std::vector<size_t>           slot_off;     // [n_layer + 1]
    std::string                   split_path;
    std::vector<double>           split_w;      // the file's weights, read once when the engine starts (split_for runs inside the resize loops)
    double                        split_alpha = 0.5;
    int                           split_min   = 24;
    int                           split_max   = 160;
    // G17: LLAMA_MOE_HYBRID_RECENCY=1: a promotion candidate must have been routed in the latest step (the cheap form of second-touch admission)
    bool                          recency = false;
    std::vector<uint8_t>          last_sel;     // [n_layer*n_expert], the experts routed in the latest ingested step (recency only)

    // VRAM cache per layer [ne0, ne1, slots_l[layer] + 1]; the last slot of a layer stays zero and absorbs the misses
    // one buffer per layer, so that resize() can move the slots a layer keeps into a smaller or larger buffer on the device and free the old one at once: the peak during a resize is the old cache plus ONE layer
    std::vector<ggml_context *>        cache_ctxs;
    std::vector<ggml_backend_buffer_t> cache_bufs;
    ggml_context *             state_ctx = nullptr;
    ggml_backend_buffer_t      state_buf = nullptr;
    // --hybrid-moe-pool (env LLAMA_MOE_HYBRID_UPOOL=1), docs/plans/unified-expert-pool-plan.md: one expert pool instead of one cache buffer per layer. A UNIT is one expert's up, gate and down slice,
    // held in three device arrays (up, gate, down) in reserved address ranges. Layers whose expert slices have the same types and sizes share a CLASS of arrays (one class for most models; T-POOL-04:
    // quants with another type in some layers have two or three). The cache tensors of a layer are its class's arrays [ne0, ne1, cap]; unit cap - 1 of a class is its zero unit, which absorbs the
    // misses (mapped and cleared once). Physical memory is mapped from the bottom in handles and given back on a shrink. The policy keeps its per-layer slot numbers; unit_of translates them.
    struct up_class_t {
        size_t                ub[3]  = {};   // bytes of one expert's up, gate and down slice
        int                   cap    = 0;    // units per array, the zero unit included
        int                   units  = 0;    // units usable (mapped in every array): everything below the top of the decode cache
        ggml_backend_buffer_t buf[3] = {};
        ggml_tensor *         t[3]   = {};
        std::vector<int>      layers;        // engine layers of the class, ascending
    };
    bool                       up_on         = false;
    size_t                     up_handle     = 0;
    std::vector<up_class_t>    upc;
    std::vector<int>           upc_of;                  // [n_layer] the class of a layer
    int                        up_region_lo  = 0;       // first unit of the decode cache (a prefill window sits below it; with one class only)
    ggml_context *             up_ctx        = nullptr;
    std::vector<int32_t>       unit_of;                 // [sum of slots_l] the unit (in its layer's class) of slot s of layer l, at slot_off[l] + s
    std::vector<int32_t>       map_units;               // map translated to units: the graph input
    static constexpr size_t    UP_GUARD      = 2u << 20;   // mapped memory kept past every used region: a read that runs past a unit never meets an unmapped address

    int64_t cache_total_bytes() const {
        int64_t n = state_buf ? (int64_t) ggml_backend_buffer_get_size(state_buf) : 0;
        for (ggml_backend_buffer_t b : cache_bufs) {
            n += b ? (int64_t) ggml_backend_buffer_get_size(b) : 0;
        }
        for (const up_class_t & c : upc) {
            for (ggml_backend_buffer_t b : c.buf) {
                n += b ? (int64_t) ggml_backend_cuda_pool_buffer_committed(b) : 0;   // mapped memory, never the reserved range
            }
        }
        return n;
    }
    bool cache_ready() const { return up_on ? !upc.empty() && upc[0].buf[0] != nullptr : !cache_bufs.empty() && cache_bufs[0] != nullptr; }
    std::vector<ggml_tensor *> c_up, c_gate, c_down;

    const up_class_t & up_cls(int l) const { return upc[(size_t) upc_of[(size_t) l]]; }
    char * slot_ptr(int l, int k, int s) const {        // device address of slot s of layer l in array k (0 up, 1 gate, 2 down)
        if (up_on) {
            const up_class_t & c = up_cls(l);
            return (char *) c.t[k]->data + (size_t) unit_of[slot_off[(size_t) l] + (size_t) s]*c.ub[k];
        }
        const ggml_tensor * t = k == 0 ? c_up[(size_t) l] : k == 1 ? c_gate[(size_t) l] : c_down[(size_t) l];
        return (char *) t->data + (size_t) s*t->nb[2];
    }
    size_t up_reserved(const up_class_t & c, int k) const { return ggml_backend_buffer_get_size(c.buf[k]); }
    size_t up_zero_begin(const up_class_t & c, int k) const { return (size_t) (c.cap - 1)*c.ub[k]/up_handle*up_handle; }   // the zero region [this, reserved) is mapped while any unit is in use
    bool up_zero_unmapped = false;   // a released pool maps nothing: its zero regions are mapped and cleared again before the next unit
    static bool up_none(const std::vector<int> & units) { return std::all_of(units.begin(), units.end(), [](int u) { return u <= 0; }); }
    size_t up_end(const up_class_t & c, int k, int units) const {   // mapped prefix of array k that covers `units` units and the guard, in whole handles
        if (units <= 0) {
            return 0;
        }
        const size_t n = (size_t) units*c.ub[k] + UP_GUARD;
        return std::min((n + up_handle - 1)/up_handle*up_handle, up_zero_begin(c, k));
    }
    std::vector<int> up_units_for(const std::vector<int> & per_layer, int lo) const {   // units of every class that a cache of these slots per layer occupies, from unit lo
        std::vector<int> u(upc.size(), lo);
        for (int l = 0; l < n_layer; ++l) {
            u[(size_t) upc_of[(size_t) l]] += per_layer[(size_t) l];
        }
        return u;
    }
    bool up_fits(const std::vector<int> & units) const { // every class stays below its zero unit
        for (size_t ci = 0; ci < upc.size(); ++ci) {
            if (units[ci] > upc[ci].cap - 1) {
                return false;
            }
        }
        return true;
    }
    int64_t up_bytes_for(const std::vector<int> & units) const {   // mapped bytes of the pool (and the state buffer) with these units per class usable
        int64_t n = state_buf ? (int64_t) ggml_backend_buffer_get_size(state_buf) : 0;
        for (size_t ci = 0; ci < upc.size(); ++ci) {
            for (int k = 0; k < 3; ++k) {
                n += (int64_t) (up_end(upc[ci], k, units[ci]) + (up_none(units) ? 0 : up_reserved(upc[ci], k) - up_zero_begin(upc[ci], k)));
            }
        }
        return n;
    }
    std::vector<int> up_units_at(int slots, int lo) const {   // the same for a cache of `slots` slots per layer (on average, with a split)
        std::vector<int> per_layer;
        split_for(slots, per_layer, false);
        return up_units_for(per_layer, lo);
    }
    bool up_commit(const std::vector<int> & units) {
        if (up_zero_unmapped && !up_none(units)) {
            for (size_t ci = 0; ci < upc.size(); ++ci) {
                for (int k = 0; k < 3; ++k) {
                    const size_t zb = up_zero_begin(upc[ci], k), n = up_reserved(upc[ci], k) - zb;
                    if (!ggml_backend_cuda_pool_buffer_commit(upc[ci].buf[k], zb, n) || !ggml_backend_cuda_pool_buffer_clear(upc[ci].buf[k], zb, n)) {
                        return false;
                    }
                }
            }
            up_zero_unmapped = false;
        }
        for (size_t ci = 0; ci < upc.size(); ++ci) {
            for (int k = 0; k < 3; ++k) {
                if (!ggml_backend_cuda_pool_buffer_commit(upc[ci].buf[k], 0, up_end(upc[ci], k, units[ci]))) {
                    return false;
                }
            }
        }
        return true;
    }
    int64_t up_release_above(const std::vector<int> & units) {      // unmap everything above the units and their guard; with no unit in use also the zero regions
        int64_t n = 0;
        for (size_t ci = 0; ci < upc.size(); ++ci) {
            for (int k = 0; k < 3; ++k) {
                const size_t from = up_end(upc[ci], k, units[ci]), zb = up_zero_begin(upc[ci], k);
                if (from >= zb) {
                    continue;
                }
                const int64_t r = ggml_backend_cuda_pool_buffer_release(upc[ci].buf[k], from, zb - from);
                if (r < 0) {
                    GGML_ABORT("moe_hybrid: expert pool: releasing %.1f MiB failed", (zb - from)/1048576.0);
                }
                n += r;
            }
        }
        if (up_none(units) && !up_zero_unmapped) {
            for (size_t ci = 0; ci < upc.size(); ++ci) {
                for (int k = 0; k < 3; ++k) {
                    const size_t zb = up_zero_begin(upc[ci], k);
                    const int64_t r = ggml_backend_cuda_pool_buffer_release(upc[ci].buf[k], zb, up_reserved(upc[ci], k) - zb);
                    if (r < 0) {
                        GGML_ABORT("moe_hybrid: expert pool: releasing the zero region failed");
                    }
                    n += r;
                }
            }
            up_zero_unmapped = true;
        }
        return n;
    }
    void up_init();
    const std::vector<int32_t> & graph_map() {          // what the publish kernel reads: slot numbers, or units with the pool
        if (!up_on) {
            return map;
        }
        map_units.resize(map.size());
        for (int l = 0; l < n_layer; ++l) {
            const size_t base = (size_t) l*n_expert;
            for (int e = 0; e < n_expert; ++e) {
                const int s = map[base + e];
                map_units[base + e] = s >= 0 ? unit_of[slot_off[(size_t) l] + (size_t) s] : -1;
            }
        }
        return map_units;
    }
    // T-POOL-03: a layer-major pass owns the units [0, up_window x n_expert) as its slot window; the decode cache then starts at up_region_lo = up_window x n_expert (one class only)
    int  up_window = 0;
    // T-POOL-04: per window slot of the last pass, the engine layer whose whole bank its units still hold (-1: none): the next resize takes those experts from there instead of the host
    std::vector<int> up_left;
    bool up_slack() const {   // mapped units nothing uses (a window left behind): the next resize gives them back
        if (!up_on) {
            return false;
        }
        const std::vector<int> need = up_units_for(slots_l, up_region_lo);
        for (size_t ci = 0; ci < upc.size(); ++ci) {
            if (upc[ci].units > need[ci]) {
                return true;
            }
        }
        return false;
    }
    bool window_enter(int window_slots, int64_t need_free_bytes, int min_slots, bool to_min);
    void window_leave();
    bool resize_settle();
    bool resize_prepare();
    bool resize_upool(int new_slots, bool async, int old_n_slot, bool keep_only, std::chrono::steady_clock::time_point t0);
    void resize_submit_async(std::vector<moe_hybrid_promo> && async_pend);
    void resize_verify();
    ggml_tensor *              state = nullptr; // I32[16]: [0] = publish sequence

    // pinned, device-mapped mailboxes (one per token of a step: a verify step of width W uses mbs[0 .. W)) + routing trace [token][n_layer][MAX_USED]
    ggml_backend_buffer_t     host_buf  = nullptr;
    ggml_moe_hybrid_mailbox * mb        = nullptr;     // = mbs[0]
    ggml_moe_hybrid_mailbox * mbs[GGML_MOE_HYBRID_MAX_WIDTH] = {};
    size_t                    mb_stride = 0;           // bytes between two mailboxes
    int32_t *                 trace     = nullptr;
    int                       trace_stride = 0;        // int32 entries per token row: n_layer*MAX_USED
    int                       prev_w    = 1;           // token rows the previous graph wrote into trace
    void *                    mb_dev    = nullptr;
    void *                    trace_dev = nullptr;

    // policy state
    std::vector<int32_t>          map;         // [n_layer*n_expert] published slot or -1 (graph input)
    std::vector<int32_t>          slot_of;     // [n_layer*n_expert] slot incl. pending, -1 if not resident
    std::vector<int32_t>          slot_expert; // [sum of slots_l], layer l at slot_off[l]
    std::vector<double>           ema;
    std::vector<double>           tie;
    std::vector<int64_t>          freq_;       // expert frequency prior (kept for resize)
    int64_t                       fmax_ = 0;
    std::vector<moe_hybrid_promo> pending;

    // T-HX-12 stash: pinned copies, made while a layer-major pass streams the banks through its ring, of the experts that the next regrow of the VRAM cache will upload. queue_expert takes its
    // source from here, so the regrow reads no expert through the (cold) model mapping. Built by stash_begin (main thread, before the pass), filled by stash_copy (the pass's feed thread, one layer at a
    // time while that layer's bank is resident in the ring), released by the main thread once every upload that used it has been published (stash_free_ok).
    struct stash_t {
        bool                                    on = false;
        bool                                    regrown = false;    // resize() has queued its uploads
        std::vector<ggml_backend_buffer_t>      lbuf;               // per engine layer: its pinned buffer (cudaHostAlloc, allocated inline by stash_begin)
        std::vector<char *>                     lbase;              // per engine layer: the base of lbuf[l]
        std::atomic<int64_t>                    alloc_us{0};        // wall time of the allocations (stash_begin, main thread, before the pass timer starts)
        std::vector<std::vector<int>>           experts;            // per engine layer: the target experts, best score first
        std::vector<std::vector<int16_t>>       idx;                // per engine layer: expert -> index in `experts`, -1 if not stashed
        std::vector<std::array<size_t, 3>>      unit;               // per engine layer: bytes of one expert's up, gate and down slice
        std::vector<uint8_t>                    filled;             // per engine layer: the copies of the layer are complete
        std::atomic<int64_t>                    n_copied{0};        // experts copied into the stash
        std::atomic<int64_t>                    n_used{0};          // slices handed to an upload
        void reset() {
            on = false;
            regrown = false;
            lbuf.clear();
            lbase.clear();
            alloc_us.store(0);
            experts.clear();
            idx.clear();
            unit.clear();
            filled.clear();
            n_copied.store(0);
            n_used.store(0);
        }
    } stash;
    std::atomic<bool> stash_free_ok{false};

    const char * stash_src(int l, int e, int k) const {
        if (!stash.on || l < 0 || (size_t) l >= stash.filled.size() || !stash.filled[(size_t) l]) {
            return nullptr;
        }
        const int16_t i = stash.idx[(size_t) l][(size_t) e];
        if (i < 0) {
            return nullptr;
        }
        const auto & u = stash.unit[(size_t) l];
        size_t off = (size_t) i*(u[0] + u[1] + u[2]);
        for (int j = 0; j < k; ++j) {
            off += u[(size_t) j];
        }
        return stash.lbase[(size_t) l] + off;
    }
    bool stash_begin(int target_slots, int64_t cap_bytes);
    void stash_copy(int l, const char * const * srcs, const ggml_tensor * const * members, int n);
    void stash_release();      // main thread only: frees the pinned buffers

    // opt-in (LLAMA_MOE_HYBRID_RAM_LOCK_MIB, --hybrid-moe-ram-lock-mib): a thread holds the most used experts that are NOT in the VRAM cache page-locked in system memory (VirtualLock on
    // the ranges of the mapped model file), so that the host leg and the promotions find them there. It reads a snapshot of the scores and of the residency that on_token hands over
    // (single producer, single consumer: on_token writes the buffers only while `want_snap` is set, the thread reads them only while `have_snap` is set); it makes no CUDA call.
    struct ram_lock_t {
        bool                                    on = false;
        uint64_t                                budget = 0;          // bytes
        uint64_t                                step   = 0;          // bytes of newly locked experts per update
        double                                  period_s = 5.0;
        double                                  min_score = 0.005;   // LLAMA_MOE_HYBRID_RAM_LOCK_MIN_SCORE: an expert whose smoothed score is below this is not locked
        std::unique_ptr<llama_page_locker>      locker;
        std::thread                             th;
        std::atomic<bool>                       stop{false};
        std::atomic<bool>                       pause{false};        // set when a layer-major pass begins, cleared by the next decode step
        std::atomic<bool>                       want_snap{true};
        std::atomic<bool>                       have_snap{false};
        std::vector<double>                     snap_ema;
        std::vector<uint8_t>                    snap_vram;
        std::unique_ptr<std::atomic<uint8_t>[]> locked;              // per expert: its pages are locked now
        std::atomic<int64_t>                    n_miss{0};           // expert activations that were not in the VRAM cache
        std::atomic<int64_t>                    n_miss_locked{0};    // of those, found locked
        std::atomic<int64_t>                    n_experts{0};        // locked now
        std::atomic<int64_t>                    bytes{0};            // locked now
    } rl;
    void ram_lock_start(bool host_unpinned);
    void ram_lock_loop();
    void ram_lock_stop();
    std::vector<moe_hybrid_pair>  pairs;

    // candidate scan placement (env LLAMA_MOE_HYBRID_SCAN, G11): 0 = inline in on_token, as it always was; 1 = "lag 1" inline, the deterministic reference of mode 2: the pairs
    // are scanned at the end of one on_token (against the state after its apply) and applied by the next, which has updated the EMA with one more token in between;
    // 2 = the same lag-1 pairs, scanned by a helper thread while the token's graph runs, so the scan (130-185 us) leaves the critical path between two tokens.
    // The helper reads ema / tie / slot_of only between a start_scan() and the join at the top of the next on_token, and the main thread writes them only after that join.
    int                           scan_mode = 0;
    // LLAMA_MOE_HYBRID_XDUMP (study tool): every layer's FFN input of the first xd_ntok decode steps, written to xd_path at shutdown
    ggml_backend_buffer_t         xd_buf  = nullptr;
    float *                       xd_host = nullptr;
    int                           xd_ntok = 0;
    std::string                   xd_path;
    int                           scan_mult = 1;        // token rows of the step the pairs will overlap: the promotion budget B is per token, so a verify step promotes up to B*scan_mult
    int                           scan_cpu  = 20;       // LLAMA_MOE_HYBRID_SCAN_CPU: logical CPU of the helper (-1 = unpinned); 20 was chosen on the second CCD, away from the engine's CPUs 0,2,..,14 of the first versions; the default team list (2,4,...,30) now includes CPU 20, and the helper is only used with LLAMA_MOE_HYBRID_SCAN > 0
    std::vector<moe_hybrid_pair>  scan_out;
    bool                          scan_have = false;    // main thread only: scan_out holds (or will hold, after the join) a result not yet applied
    std::thread                   scan_th;
    std::mutex                    scan_mtx;
    std::condition_variable       scan_cv;
    bool                          scan_req  = false;    // guarded by scan_mtx
    bool                          scan_stop = false;    // guarded by scan_mtx
    std::atomic<int>              scan_busy{0};
    double                        ot_join   = 0.0;      // time on_token spent waiting for the helper (us, summed)
    std::vector<void *>           dma_dst;
    std::vector<const void *>     dma_src;
    std::vector<size_t>           dma_size;
    // expert swap (LLAMA_MOE_HYBRID_SWAP=1, needs the expert pool): the pool holds only experts that are not on the card. on_token copies the slot of every victim back into a pinned
    // spare batch before the token's graph; the copy thread puts the victim into the pool when its copy has landed and then uploads the candidate; the pool drops a published candidate
    struct swap_pair { int l, victim, cand; };
    bool                          swap_on     = false;
    bool                          swap_verify = false;     // LLAMA_MOE_HYBRID_SWAP_VERIFY=1 (test): every expert copied back is compared with the model file
    std::vector<swap_pair>        sw_pairs;                // the queued batch, in the order of its upload regions (3 per pair)
    std::vector<const void *>     sw_src;                  // 3 per pair: the victim's slot
    std::vector<void *>           sw_dst;                  // 3 per pair: its place in the spare batch
    std::vector<size_t>           sw_size;
    ggml_backend_buffer_t         sw_buf      = nullptr;   // the pinned spare batch
    int64_t                       sw_batches = 0, sw_back = 0, sw_discarded = 0, sw_dropped = 0, sw_drop_refused = 0, sw_checked = 0, sw_differ = 0;
    int64_t                       sw_kept = 0, sw_keep_failed = 0;   // experts put into the pool by a resize (a shrink, or the pairs a resize gives up), puts that failed
    bool                          sw_slow_warned = false;
    int64_t                       sw_reserved = 0;   // victims reserved in the pool at on_token (a host request waits for their put)
    double                        sw_wait_us = 0.0, sw_put_us = 0.0, sw_read_us = 0.0, sw_keep_us = 0.0;
    int64_t                       pub_checked = 0, pub_differ = 0;   // LLAMA_MOE_HYBRID_PUBLISH_VERIFY: slots compared, banks that differ

    // LLAMA_MOE_HYBRID_SWAP_VERIFY: compare the copy of expert e of layer l that came back from the card with the model file
    void swap_verify_back(int l, int e, const void * const * back) {
        if (!swap_verify) {
            return;
        }
        std::string perr;
        bool same = false;
        if (!pool->compare(l, e, back, same, perr)) {
            GGML_ABORT("moe_hybrid: swap verify: %s", perr.c_str());
        }
        sw_checked++;
        if (!same) {
            sw_differ++;
            LLAMA_LOG_ERROR("moe_hybrid: swap verify: expert %d of layer %d copied back from the card differs from the model file\n", e, l);
        }
    }
    // a resize keeps an expert that leaves the card in the pool (copied back from the card), so the pool still holds every expert that is not on the card. A failed put loses the
    // expert to the model file again; it is counted and warned once, never fatal
    void swap_keep_put(int l, int e, const void * const * back) {
        swap_verify_back(l, e, back);
        std::string perr;
        if (pool->put(l, e, back, perr)) {
            sw_kept++;
            return;
        }
        pool->cancel(l, e);   // a reservation (on_token) that this put should have filled
        if (sw_keep_failed++ == 0) {
            LLAMA_LOG_WARN("%s: moe_hybrid: expert swap: expert %d of layer %d left the card and could not be kept in the pool (%s); it is read from the model file when needed\n", __func__, e, l, perr.c_str());
        }
    }
    // a resize: copy the experts `es` = (expert, slot) of layer l out of the cache tensors `o` (the cache that is about to be freed or overwritten) into the pool, through the pinned
    // spare batch (free: resize_settle has emptied it). The engine is at rest, nothing writes `o` meanwhile; the copy-backs of a chunk overlap the puts of the same chunk
    void swap_keep(int l, const ggml_tensor * const * o, const std::vector<std::pair<int, int>> & es) {
        if (!swap_on || es.empty()) {
            return;
        }
        GGML_ASSERT(sw_pairs.empty());
        const auto t0 = moe_clock::now();
        const ggml_tensor * h[3] = { h_up[l], h_gate[l], h_down[l] };
        size_t per_expert = 0;
        for (int k = 0; k < 3; ++k) {
            GGML_ASSERT(o[k] != nullptr && o[k]->nb[2] == h[k]->nb[2]);
            per_expert += GGML_PAD(h[k]->nb[2], 4096);
        }
        const size_t chunk = ggml_backend_buffer_get_size(sw_buf) / per_expert;
        GGML_ASSERT(chunk >= 1);
        char * base = (char *) ggml_backend_buffer_get_base(sw_buf);
        std::vector<void *>       dst;
        std::vector<const void *> src;
        std::vector<size_t>       sz;
        for (size_t i0 = 0; i0 < es.size(); i0 += chunk) {
            const size_t n = std::min(chunk, es.size() - i0);
            dst.clear();
            src.clear();
            sz.clear();
            size_t used = 0;
            for (size_t i = i0; i < i0 + n; ++i) {
                for (int k = 0; k < 3; ++k) {
                    dst.push_back(base + used);
                    src.push_back((const char *) o[k]->data + (size_t) es[i].second*o[k]->nb[2]);
                    sz.push_back(h[k]->nb[2]);
                    used += GGML_PAD(h[k]->nb[2], 4096);
                }
            }
            ggml_backend_cuda_copyback(cuda, dst.data(), src.data(), sz.data(), n, 3);
            for (size_t i = 0; i < n; ++i) {
                ggml_backend_cuda_copyback_wait(cuda, i);
                const void * back[3] = { dst[3*i], dst[3*i + 1], dst[3*i + 2] };
                swap_keep_put(l, es[i0 + i].first, back);
            }
        }
        sw_keep_us += moe_hybrid_us(t0);
    }
    // a resize: the experts of layer l that sit in the old cache (`omap`, `oslots`) and satisfy keep(e) go into the pool before that cache is freed
    template <typename F>
    void swap_keep_old(int l, const ggml_tensor * const * o, const std::vector<int32_t> & omap, int oslots, F keep) {
        if (!swap_on) {
            return;
        }
        std::vector<std::pair<int, int>> es;
        for (int e = 0; e < n_expert; ++e) {
            const int os = omap[(size_t) l*n_expert + e];
            if (os >= 0 && os < oslots && keep(e)) {
                es.emplace_back(e, os);
            }
        }
        swap_keep(l, o, es);
    }

    void swap_back_issue() {
        char * at = (char *) ggml_backend_buffer_get_base(sw_buf);
        size_t used = 0;
        sw_dst.clear();
        for (const size_t sz : sw_size) {
            sw_dst.push_back(at + used);
            used += GGML_PAD(sz, 4096);
        }
        GGML_ASSERT(used <= ggml_backend_buffer_get_size(sw_buf));
        ggml_backend_cuda_copyback(cuda, sw_dst.data(), sw_src.data(), sw_size.data(), sw_pairs.size(), 3);
        sw_batches++;
    }
    // copy thread (or on_token for a batch that no host request released): each upload is queued when the copy-back of its own slot has landed. No CUDA call is made with the pool's mutex held
    void submit_swap() {
        // first every victim into the pool (a host request may be waiting for one: on_token reserved them), then the candidates
        for (size_t i = 0; i < sw_pairs.size(); ++i) {
            const swap_pair & p = sw_pairs[i];
            const auto t0 = moe_clock::now();
            ggml_backend_cuda_copyback_wait(cuda, i);
            sw_wait_us += moe_hybrid_us(t0);
            const void * back[3] = { sw_dst[3*i], sw_dst[3*i + 1], sw_dst[3*i + 2] };
            std::string perr;
            const auto t1 = moe_clock::now();
            if (!pool->put(p.l, p.victim, back, perr)) {
                GGML_ABORT("moe_hybrid: swap: %s", perr.c_str());
            }
            sw_put_us += moe_hybrid_us(t1);
        }
        for (size_t i = 0; i < sw_pairs.size(); ++i) {
            const swap_pair & p = sw_pairs[i];
            const void * back[3] = { sw_dst[3*i], sw_dst[3*i + 1], sw_dst[3*i + 2] };
            swap_verify_back(p.l, p.victim, back);   // the spare batch still holds the copy-back
            const auto t2 = moe_clock::now();
            pool_pin(p.l, p.cand);   // reads the candidate from the model file when it is not in the pool
            sw_read_us += moe_hybrid_us(t2);
            for (size_t k = 3*i; k < 3*i + 3; ++k) {
                ggml_backend_cuda_memcpy_1d_aux(cuda, dma_dst[k], dma_src[k], dma_size[k]);
            }
            ggml_backend_cuda_aux_flush(cuda);
        }
        sw_back += (int64_t) sw_pairs.size();
        sw_pairs.clear();
        dma_dst.clear();
        dma_src.clear();
        dma_size.clear();
    }
    // what is on the card leaves the pool (after the start-up fill or a resize; promotions drop theirs when published)
    void swap_drop_resident() {
        if (!swap_on) {
            return;
        }
        for (int l = 0; l < n_layer; ++l) {
            for (int e = 0; e < n_expert; ++e) {
                if (map[(size_t) l*n_expert + e] >= 0 && pool->drop(l, e)) {
                    sw_dropped++;
                }
            }
        }
    }

    // swap probe (LLAMA_MOE_HYBRID_SWAP_DOWN=1|2|4|5, see ggml_backend_cuda_swap_down_begin; 3 = time the up copies only): each promotion also copies the slot it overwrites into a pinned host ring. The data is not used.
    // Modes 1 and 5 queue the up copies on the auxiliary stream without waiting for the down copies of the same slots (two streams, unordered): they time an ordering that a real swap
    // cannot use (the down copy may read the new expert). Mode 2 orders them on one stream, mode 4 waits on the host; the real swap (LLAMA_MOE_HYBRID_SWAP) waits for each copy-back
    // LLAMA_MOE_HYBRID_SWAP_DOWN_SEP=1: read the down copies from a separate device buffer instead
    ggml_backend_buffer_t         dn_sep     = nullptr;
    size_t                        dn_sep_off = 0;
    int                           swap_down = 0;
    bool                          dn_early  = false; // mode 4: the down copies of the queued batch are already issued (set by on_token before dma_state is released)
    std::vector<const void *>     dn_src;
    std::vector<void *>           dn_dst;
    std::vector<size_t>           dn_size;
    ggml_backend_buffer_t         dn_buf     = nullptr;
    size_t                        dn_off     = 0;
    int64_t                       dn_batches = 0;
    int64_t                       dn_timed   = 0;
    int64_t                       dn_bytes   = 0;
    double                        dn_ms[4]   = {};   // up, down, joint time and down start after up start, summed over the timed batches
    double                        dn_wait    = 0.0;  // mode 4: host time waited for the down copies before the up copies were queued (ms, summed)
    std::atomic<bool>             bulk_dma{false}; // H104: the batch the copy thread is submitting is a regrow's: on_token does not wait for it
    std::atomic<int>              dma_state{0}; // 0 idle, 1 copies queued by on_token, 2 being submitted
    ggml_backend_event_t          ev = nullptr;
    bool                          batch_ok = true;
    bool                          down     = false;

    // main-thread stats
    int64_t n_tokens      = 0;   // decode steps with a routing trace
    int64_t n_rows        = 0;   // token rows over those steps (a verify step has 1 + drafts rows)
    int64_t n_hits        = 0;
    int64_t n_lookups     = 0;
    int64_t n_promotions  = 0;
    int64_t n_waits       = 0;
    int64_t n_dma_main    = 0; // promotion batches the engine left to on_token (tokens without misses)
    double  on_token_sum  = 0.0;
    double  ot_sync = 0.0, ot_timeline = 0.0, ot_ema = 0.0, ot_pending = 0.0, ot_scan = 0.0, ot_apply = 0.0; // on_token section times (us, summed over the tokens)
    double  on_token_max  = 0.0;
    FILE *  log           = nullptr;

    // per-token GPU timeline sums in us (diagnostics only, from ggml_moe_hybrid_mailbox::prof)
    // span: first publish to last wait end; attn: wait end to next publish (attention, router);
    // ovl: publish to wait start (cached experts, shared expert); stall: GPU wait on the host;
    // hserve: host serve time; rt: publish to wait end of layers with misses; ydl: wait end to result
    // add end of layers with misses (host result load); gap: previous
    // token's last wait end to this token's first publish (head, launch, on_token)
    uint64_t prev_end   = 0; // globaltimer at the previous token's last wait end
    int64_t  n_prof     = 0;
    int64_t  n_gap      = 0;
    int64_t  n_ml       = 0; // layers with misses over the profiled tokens
    double   span_sum   = 0.0;
    double   stall_sum  = 0.0;
    double   hserve_sum = 0.0;
    double   rt_sum     = 0.0;
    double   ydl_sum    = 0.0;
    double   gap_sum    = 0.0;
    double   attn_sum   = 0.0;
    double   ovl_sum    = 0.0;

    // host miss engine (own thread; its stats are read only after join)
    std::thread                        th;
    std::atomic<bool>                  stop{false};
    std::atomic<uint32_t>              wake_gen{0};

    // default ON (LLAMA_MOE_HYBRID_DMA_THREAD=0 disables): the promotion copies are submitted by a thread of their own instead of by the request-serving engine thread, so a CUDA call
    // that blocks (the driver is shared with the main thread's kernel launches) can delay a promotion but never a reply the GPU is spinning on. dma_state 3 = handed over
    std::thread                        dma_th;
    std::mutex                         dma_mtx;
    std::condition_variable            dma_cv;
    bool                               dma_stop = false;     // guarded by dma_mtx
    bool                               dma_thread_on = false;

    // opt-in diagnostics (env LLAMA_MOE_HYBRID_WATCHDOG_MS > 0): a watchdog thread reports a host request that stays unanswered,
    // with the phase the host engine thread is in (0 polling for a request, 1 serving it, 2 submitting promotion copies)
    std::thread                        wd_th;
    std::atomic<bool>                  wd_stop{false};
    std::atomic<int>                   sv_phase{0};
    std::atomic<int64_t>               sv_t_ns{0};
    std::atomic<int32_t>               sv_seq{0};
    std::atomic<uint64_t>              sv_spins{0};  // heartbeat: +1 per 4096 polls of the request loop, so a thread that is not running stops counting
    std::atomic<int>                   sv_sub{0};    // inside a request: 11 copying inputs, 12 in the CPU graph compute, 13 copying the result
    int                                wd_ms = 0;
    double                             wd_max_ms = 0.0;  // worst pending time the watchdog observed (written by the watchdog thread only)
    int64_t                            wd_n_pend = 0;    // requests observed pending at two consecutive samples
    std::mutex                         mtx;
    std::condition_variable            cv;
    ggml_backend_t                     cpu = nullptr;
    ggml_threadpool *                  tp  = nullptr;
    std::vector<moe_hybrid_host_graph> graphs; // [n_layer*n_used], graph (l, m) serves m misses of layer l

    // G14 (env LLAMA_MOE_HYBRID_LEAN): the host leg that serves one request. 0 = the ggml graph above, as always (default); 1 = the lean team of llama-moe-lean.h: the same quantizers,
    // dot-product kernels and swiglu routine in ONE parallel region with three barriers instead of a graph of 8-12 nodes, so the result is bit-identical; 2 = both, compared bit for bit
    // on every request (a self-check: the graph's result is the one returned, every difference is counted and reported at shutdown). A model whose expert banks the lean team cannot
    // take keeps the graph. The engine thread is the team's thread 0.
    int                                lean_mode    = 0;
    int                                lean_spin_us = 4000;   // LLAMA_MOE_HYBRID_LEAN_SPIN_US: how long an idle worker spins before it parks
    int64_t                            slow_us      = 5000;   // LLAMA_MOE_HYBRID_SLOW_MS (default 5): host requests and DMA submissions slower than this (us) are logged, 0 = never
    int                                lean_prof    = 0;      // LLAMA_MOE_HYBRID_LEAN_PROF=1: stage times of the team (thread 0's view)
    std::string                        lean_cpus;             // LLAMA_MOE_HYBRID_LEAN_CPUS=a,b,c: logical CPUs of the team, the last one is the engine thread's (default: the engine's CPUs)
    int64_t                            lean_n_ff    = 0;
    std::vector<moe_lean::layer_banks> lean_lb;               // [n_layer]
    std::unique_ptr<moe_lean::team>    lean_team;
    std::vector<float>                 lean_y;                // mode 2: the lean result of the request
    moe_lean::stage_stats              lean_stats;
    int64_t                            n_lean = 0, n_lean_bad = 0;

    // G16 (env LLAMA_MOE_HYBRID_MAIN_CPU=n, Windows): the thread that decodes (it calls on_token between two tokens) is pinned to logical CPU n at the first decode step. Leaving core 0
    // (the machine's interrupt core) to the OS moved the decoding thread's wake-up after the logits copy onto it and made the gap between two tokens 230 us longer.
    int                                main_cpu     = -1;
    bool                               main_pinned  = false;

    // G15 (env LLAMA_MOE_HYBRID_LEAN_PF=K, needs the lean leg): after the reply to the request of layer l-1 the lean team predicts layer l's misses from the request's input row (a q8_0
    // copy of layer l's router, the first K experts of the top-POOL ranks that are not resident) and its workers prefetch those experts' row slices into their caches. No result can
    // change: a prefetch only touches memory. Counters below tell how good the prediction was in situ; the screen of tools/analyze-l2pf.py is their offline model.
    int                                lean_pf_k    = 0;
    int                                lean_pf_pool = 12;     // LLAMA_MOE_HYBRID_LEAN_PF_POOL
    int                                lean_pf_hint = 4;      // LLAMA_MOE_HYBRID_LEAN_PF_HINT: 0 prefetcht0, 1 prefetcht1 (L2), 2 prefetcht2, 3 prefetchnta, 4 plain loads
    std::vector<std::vector<char>>     pf_rw;                 // [n_layer] q8_0 router rows
    struct pf_rec {
        int32_t ids[moe_lean::MAX_PF] = {};
        int     n   = 0;
        int64_t tok = -1;                                      // decode step in which the post stage chose them
    };
    std::vector<pf_rec>                pf_last;               // [n_layer]
    int64_t                            pf_tok_no = 0;
    int64_t                            pf_trig = 0, pf_issued = 0, pf_useful = 0, pf_req_with_set = 0, pf_req_hit = 0, pf_miss_in_set_reqs = 0, pf_skipped = 0;
    double                             pf_post_sum = 0.0;
    // env LLAMA_MOE_HYBRID_MISS_READ=N (Windows, LEAN=1; default 0 = off): a request that needs at least N experts of which at least N are not in the working set reads them with one batched
    // call (llama_prefetch) before the team computes. No result can change: the call only brings pages in.
    int                                miss_read_min = 0;
    int64_t                            mr_checked = 0, mr_cold = 0, mr_calls = 0, mr_read = 0, mr_fail = 0;
    uint64_t                           mr_bytes = 0;
    double                             mr_check_us = 0.0, mr_read_us = 0.0;
    // env LLAMA_MOE_HYBRID_AHEAD_READ=H (1..3, Windows, LEAN=1; default 0 = off): when a request arrives, a predictor thread chooses the experts of the next layers from its input row; those of the
    // next H layers that are not in memory are read in chunks, nearest layer first, only while no demand read runs (llama-moe-ahead.h). Replaces the lean prefetch (LEAN_PF is forced to 0) and sets
    // MISS_READ to 1. LLAMA_MOE_HYBRID_AHEAD_K / _THREADS / _CHUNK_KB: experts per layer, fetch threads, bytes per read. _CORRECT (default 1): a newer prediction corrects the queue of its layer.
    // _TOUCH (default 1): the fetch threads also map the pages they read into the working set
    int                                ahead_h = 0, ahead_k = 2, ahead_threads = 2, ahead_chunk_kb = 2048, ahead_correct = 1, ahead_touch = 1;
    std::vector<float>                 ahead_bias;            // [n_layer*n_expert] router selection bias, empty if the model has none
    std::unique_ptr<moe_ahead::reader> ahead;
    int64_t                            n_requests = 0;
    double                             serve_sum  = 0.0;
    double                             serve_max  = 0.0;
    int64_t                            nmiss_hist[GGML_MOE_HYBRID_MAX_USED + 1] = {};
    double                             compute_sum[GGML_MOE_HYBRID_MAX_USED + 1] = {}; // CPU graph time by miss count
    int64_t                            single_n[GGML_MOE_HYBRID_MAX_USED + 1] = {};    // single-row jobs by miss count (the denominators of compute_sum)
    // LLAMA_MOE_HYBRID_LEAN_BATCH (default 1, lean leg only): the pending requests of one layer (the rows of a verify step) are served as one job; 0 = one job per request
    int                                lean_batch = 1;
    int64_t                            batch_n[GGML_MOE_HYBRID_MAX_WIDTH + 1]  = {};  // lean jobs by token rows
    double                             batch_us[GGML_MOE_HYBRID_MAX_WIDTH + 1] = {};
    int64_t                            batch_pairs = 0, batch_uniq = 0;                // (row, expert) pairs and distinct experts of the multi-row jobs
    int64_t                            n_dma_engine   = 0;
    double                             dma_submit_sum = 0.0;
    double                             dma_submit_max = 0.0;

    // G1 (env LLAMA_MOE_HYBRID_G1_SLOTS = N | auto, lean host leg only): a second expert tier in the VRAM of another GPU. An expert that misses the main cache but sits in tier 1 is computed there
    // (the same MUL_MAT_ID kernels as a main-cache hit) instead of by the host. Tier 1 has g1_slots experts per layer and its own copy of the promotion policy (swaps from host memory, at most
    // g1_budget per decode row); its tiers are disjoint except for the moment a main-cache promotion duplicates an expert, and a duplicate is the first victim. A G1 thread owns device 1 during decode.
    int                                g1_slots   = 0;         // slots per layer, 0 = tier 1 off
    int                                g1_device  = 1;
    int                                g1_budget  = 25;        // LLAMA_MOE_HYBRID_G1_B: swaps per decode row (< 0 = unlimited, 0 = static tier)
    int                                g1_check   = 0;         // LLAMA_MOE_HYBRID_G1_CHECK=1: every tier-1 result is also computed by the lean team and compared
    ggml_backend_t                     cuda1      = nullptr;
    ggml_backend_event_t               ev1        = nullptr;
    std::vector<ggml_context *>        g1_ctxs;
    std::vector<ggml_backend_buffer_t> g1_bufs;
    std::vector<ggml_tensor *>         g1_up, g1_gate, g1_down;
    std::vector<int32_t>               map1;          // [n_layer*n_expert] published tier-1 slot or -1
    std::vector<int32_t>               slot1_of;      // [n_layer*n_expert] tier-1 slot incl. pending, -1 if not in tier 1
    std::vector<int32_t>               slot1_expert;  // [n_layer*g1_slots]
    std::vector<int32_t>               pfmap;         // [n_layer*n_expert] >= 0 when the expert is resident in either tier (the lean prefetch skips those)
    std::vector<moe_hybrid_promo>      pending1;
    std::vector<moe_hybrid_pair>       pairs1, scan_out1;
    bool                               scan_have1 = false;   // main thread only, like scan_have
    int64_t                            n_hits_t1 = 0;        // lookups that missed the main cache and hit tier 1
    std::vector<void *>                dma1_dst;
    std::vector<const void *>          dma1_src;
    std::vector<size_t>                dma1_size;
    bool                               batch1_ok = true;
    std::vector<moe_hybrid_host_graph> g1_graphs;     // [n_layer*n_used], graph (l, m) serves m tier-1 experts of layer l
    ggml_backend_buffer_t              g1_rq_buf = nullptr;
    moe_hybrid_g1_req *                g1_rq[GGML_MOE_HYBRID_MAX_WIDTH] = {};
    int32_t                            g1_posted[GGML_MOE_HYBRID_MAX_WIDTH] = {};   // engine thread only
    int32_t                            g1_served[GGML_MOE_HYBRID_MAX_WIDTH] = {};   // G1 thread only
    std::thread                        g1_th;
    std::atomic<bool>                  g1_stop{false};
    std::atomic<int>                   g1_ready{0};   // 1 = graphs built and warm, -1 = failed
    int64_t                            g1_n_req = 0, g1_n_rows_t1 = 0, g1_n_hits1 = 0, g1_n_chk = 0, g1_n_chk_bad = 0, g1_n_prom = 0, g1_n_skip = 0;
    double                             g1_serve_sum = 0.0, g1_wait_sum = 0.0, g1_chk_max = 0.0;   // G1 thread service time, engine thread wait after its own host job (us)
    std::atomic<int64_t>               g1_thr_n{0};
    std::atomic<int64_t>               g1_thr_us{0};
    std::atomic<int64_t>               g1_pick_ns{0}, g1_set_ns{0}, g1_launch_ns{0}, g1_sync_ns{0};   // G1 thread: post -> pick-up, input copies, graph launch, wait for the result
    int64_t                            g1_m_hist[GGML_MOE_HYBRID_MAX_USED + 1] = {};
    std::vector<float>                 g1_chk_y;

    ~moe_hybrid_engine() { shutdown(); }

    void init(const llm_graph_context & g, const llama_model & mdl, ggml_backend_t be, int slots);
    void shutdown();
    void on_token(int n_new);
    bool resize(int new_slots, bool async_fill = false);
    // a layer-major pass reads its own slot window only: the whole cache (every slot and the zero slots) can be given back, resize() builds it again
    bool release_cache();
    std::atomic<bool> released{false};
    bool keep_next_shrink = false;      // a shrink that is undone right away keeps experts that are on the device and uploads nothing
    bool keep_next_grow   = false;      // the grow after such a shrink keeps the experts that are on the device and uploads only into the new slots
    // device bytes of one more slot per layer
    int64_t slot_row_bytes() const {
        int64_t n = 0;
        for (int il = 0; il < n_layer; ++il) {
            n += (int64_t) (h_up[il]->nb[2] + h_gate[il]->nb[2] + h_down[il]->nb[2]);
        }
        return n;
    }

    void wake() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            wake_gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_one();
    }

    // the three cache tensors of layer il (slots_l[il] experts and the zero slot) in a buffer of their own, zeroed; false when the allocation failed
    double al_us_ctx = 0.0, al_us_buf = 0.0, al_us_clr = 0.0;   // diagnostics of alloc_cache_layer (printed and reset by resize)
    bool alloc_cache_layer(int il, ggml_context *& ctx, ggml_backend_buffer_t & buf, ggml_tensor * (&t)[3]) {
        const auto t_a0 = moe_clock::now();
        ggml_init_params ip = { ggml_tensor_overhead()*3, nullptr, true };
        ctx = ggml_init(ip);
        if (ctx == nullptr) {
            GGML_ABORT("moe_hybrid: cache context allocation failed");
        }
        const ggml_tensor * src[3] = { h_up[il], h_gate[il], h_down[il] };
        for (int k = 0; k < 3; ++k) {
            t[k] = ggml_new_tensor_3d(ctx, src[k]->type, src[k]->ne[0], src[k]->ne[1], slots_l[(size_t) il] + 1);
            GGML_ASSERT(t[k]->nb[1] == src[k]->nb[1] && t[k]->nb[2] == src[k]->nb[2]);
            ggml_format_name(t[k], "moe_hybrid.%d.%d", il, k);
        }
        const auto t_a1 = moe_clock::now();
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(cuda));
        const auto t_a2 = moe_clock::now();
        al_us_ctx += std::chrono::duration<double, std::micro>(t_a1 - t_a0).count();
        al_us_buf += std::chrono::duration<double, std::micro>(t_a2 - t_a1).count();
        if (buf == nullptr) {
            ggml_free(ctx);
            ctx = nullptr;
            return false;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        // H112: only the zero slot (the last one: a miss points at it) must be zero; every other slot is filled by a device copy or an upload before it is published, so clearing the
        // whole buffer (a memset of ~2-3.7 GB per resize) is not needed. LLAMA_MOE_HYBRID_CLEAR_ALL=1 restores it.
        static const bool clear_all = moe_hybrid_env_int("LLAMA_MOE_HYBRID_CLEAR_ALL", 0) != 0;
        const auto t_a3 = moe_clock::now();
        if (clear_all) {
            ggml_backend_buffer_clear(buf, 0);
        } else {
            for (int k = 0; k < 3; ++k) {
                ggml_backend_tensor_memset(t[k], 0, (size_t) slots_l[(size_t) il]*t[k]->nb[2], t[k]->nb[2]);
            }
        }
        al_us_clr += moe_hybrid_us(t_a3);
        return true;
    }

    void queue_expert(int l, int e, int s) {
        pool_pin(l, e);
        queue_upload(l, e, s);
    }
    // the three upload regions of expert e into slot s; its host bytes must be resident when they are submitted
    void queue_upload(int l, int e, int s) {
        const ggml_tensor * src[3] = { h_up[l], h_gate[l], h_down[l] };
        for (int k = 0; k < 3; ++k) {
            const char * sp = stash_src(l, e, k);
            if (sp != nullptr) {
                stash.n_used.fetch_add(1, std::memory_order_relaxed);
            }
            dma_dst.push_back(slot_ptr(l, k, s));
            dma_src.push_back(sp != nullptr ? sp : (const char *) src[k]->data + (size_t) e*src[k]->nb[2]);
            dma_size.push_back(src[k]->nb[2]);
        }
    }

    void queue_expert1(int l, int e, int s) {
        pool_pin(l, e);
        const ggml_tensor * src[3] = { h_up[l], h_gate[l], h_down[l] };
        const ggml_tensor * dst[3] = { g1_up[l], g1_gate[l], g1_down[l] };
        for (int k = 0; k < 3; ++k) {
            dma1_dst.push_back((char *) dst[k]->data + (size_t) s*dst[k]->nb[2]);
            dma1_src.push_back((const char *) src[k]->data + (size_t) e*src[k]->nb[2]);
            dma1_size.push_back(src[k]->nb[2]);
        }
    }

    // the tier-1 copies go on device 1's auxiliary stream; ev1 marks their end
    void submit_dma1() {
        if (dma1_dst.empty()) {
            return;
        }
        if (!batch1_ok || !ggml_backend_cuda_copy_batch_aux(cuda1, dma1_dst.data(), dma1_src.data(), dma1_size.data(), dma1_dst.size())) {
            if (batch1_ok) {
                LLAMA_LOG_WARN("%s: batched copy to device %d unavailable, using one async copy per region\n", __func__, g1_device);
                batch1_ok = false;
            }
            for (size_t i = 0; i < dma1_dst.size(); ++i) {
                ggml_backend_cuda_memcpy_1d_aux(cuda1, dma1_dst[i], dma1_src[i], dma1_size[i]);
            }
        }
        ggml_backend_cuda_event_record_aux(cuda1, ev1);
        ggml_backend_cuda_aux_flush(cuda1);
        dma1_dst.clear();
        dma1_src.clear();
        dma1_size.clear();
    }

    void submit_dma() {
        submit_dma0();
        submit_dma1();
    }

    // swap probe: queue the down copies of the slots listed in dn_src (modes 1-3 at submission time, mode 4 from on_token, before the graph is launched)
    void swap_issue() {
        char * ring = (char *) ggml_backend_buffer_get_base(dn_buf);
        dn_dst.clear();
        for (const size_t sz : dn_size) {
            if (dn_off + GGML_PAD(sz, 4096) > ggml_backend_buffer_get_size(dn_buf)) {
                dn_off = 0;
            }
            dn_dst.push_back(ring + dn_off);
            dn_off   += GGML_PAD(sz, 4096);
            dn_bytes += (int64_t) sz;
        }
        if (dn_sep != nullptr) {
            const char * base = (const char *) ggml_backend_buffer_get_base(dn_sep);
            for (size_t i = 0; i < dn_src.size(); ++i) {
                if (dn_sep_off + GGML_PAD(dn_size[i], 4096) > ggml_backend_buffer_get_size(dn_sep)) {
                    dn_sep_off = 0;
                }
                dn_src[i]   = base + dn_sep_off;
                dn_sep_off += GGML_PAD(dn_size[i], 4096);
            }
        }
        if (swap_down == 3) {
            dn_bytes = 0;
        }
        double ms[4];
        ggml_backend_cuda_swap_down_begin(cuda, swap_down, dn_dst.data(), dn_src.data(), dn_size.data(), swap_down == 3 ? 0 : dn_dst.size(), ms);
        dn_batches++;
        if (ms[0] >= 0.0) {
            dn_timed++;
            for (int k = 0; k < 4; ++k) {
                dn_ms[k] += ms[k];
            }
        }
    }

    void submit_dma0() {
        if (dma_dst.empty()) {
            return;
        }
        if (!sw_pairs.empty()) {
            submit_swap();
            return;
        }
        const bool probe = dn_early || !dn_src.empty();
        if (dn_early) {
            dn_wait += ggml_backend_cuda_swap_up_begin(cuda, swap_down == 4);
        } else if (probe) {
            swap_issue();
        }
        if (!batch_ok || !ggml_backend_cuda_copy_batch_aux(cuda, dma_dst.data(), dma_src.data(), dma_size.data(), dma_dst.size())) {
            if (batch_ok) {
                LLAMA_LOG_WARN("%s: batched copy unavailable, using one async copy per region\n", __func__);
                batch_ok = false;
            }
            for (size_t i = 0; i < dma_dst.size(); ++i) {
                ggml_backend_cuda_memcpy_1d_aux(cuda, dma_dst[i], dma_src[i], dma_size[i]);
            }
        }
        if (probe) {
            ggml_backend_cuda_swap_down_end(cuda, swap_down);
            dn_src.clear();
            dn_size.clear();
            dn_early = false;
        }
        dma_dst.clear();
        dma_src.clear();
        dma_size.clear();
    }

    std::string build_host_graph(moe_hybrid_host_graph & hg, int l, int m);
    void        run(std::promise<std::string> ready);
    void        serve();
    void        dma_loop();
    void        watchdog();
    void        compute_split();
    void        split_for(int slots, std::vector<int> & out, bool log) const;
    void        compute_pairs(std::vector<moe_hybrid_pair> & out) const;
    void        scan_loop();
    void        start_scan();
    void        join_scan();
    void        seed(const int32_t * ids, int K);

    // G1
    void        g1_init(const std::vector<int64_t> & freq);
    std::string g1_build_graph(moe_hybrid_host_graph & hg, int l, int m);
    void        g1_loop();
    void        g1_serve_row(int k);
    void        g1_shutdown();
    void        compute_pairs1(std::vector<moe_hybrid_pair> & out) const;
    void        refresh_pfmap();
};

// host expert tensors must be plain, contiguous host memory the DMA can read and the CPU can compute on
static void moe_hybrid_check_host_tensor(const ggml_tensor * t, const char * what, int il) {
    if (t == nullptr) {
        GGML_ABORT("moe_hybrid: layer %d has no %s tensor", il, what);
    }
    if (t->data == nullptr || t->buffer == nullptr || t->extra != nullptr || !ggml_is_contiguous(t)) {
        GGML_ABORT("moe_hybrid: layer %d %s is not a plain contiguous host tensor (use --no-repack)", il, what);
    }
    const char * buf = ggml_backend_buffer_name(t->buffer);
    if (strcmp(buf, "CPU") != 0 && strcmp(buf, "CPU_Mapped") != 0 && strcmp(buf, "CUDA_Host") != 0) {
        GGML_ABORT("moe_hybrid: layer %d %s lives in buffer %s; the routed experts must stay in host memory (-ncmoe covering every layer)",
            il, what, buf);
    }
}

void moe_hybrid_engine::init(const llm_graph_context & g, const llama_model & mdl, ggml_backend_t be, int slots) {
    const auto t_init = moe_clock::now();

    model    = &mdl;
    cuda     = be;
    eng_of_abs.assign((size_t) g.n_layer, -1);
    abs_of_eng.clear();
    for (int il = 0; il < (int) g.n_layer; ++il) {
        if (mdl.layers[il].ffn_gate_inp != nullptr) {
            eng_of_abs[(size_t) il] = (int) abs_of_eng.size();
            abs_of_eng.push_back(il);
        }
    }
    n_layer  = (int) abs_of_eng.size();
    n_expert = (int) g.n_expert;
    n_used   = (int) g.hparams.n_expert_used();
    n_slot   = slots;
    n_embd   = (int) g.n_embd;

    budget     = moe_hybrid_env_int("LLAMA_MOE_HYBRID_B", 16);
    lambda     = moe_hybrid_env_double("LLAMA_MOE_HYBRID_LAMBDA", 0.97);
    n_threads  = moe_hybrid_env_int("LLAMA_MOE_HYBRID_THREADS", moe_hybrid_default_threads());
    if (const char * te = getenv("LLAMA_MOE_HYBRID_THREADS"); te == nullptr || *te == '\0') {
        LLAMA_LOG_INFO("%s: moe_hybrid: the expert team defaults to %d threads (%d physical cores; LLAMA_MOE_HYBRID_THREADS or --hybrid-moe-threads overrides)\n", __func__, n_threads, moe_hybrid_physical_cores());
    }
    cpu_first  = moe_hybrid_env_int("LLAMA_MOE_HYBRID_FIRST", 0);
    cpu_stride = moe_hybrid_env_int("LLAMA_MOE_HYBRID_STRIDE", 2);
    poll       = moe_hybrid_env_int("LLAMA_MOE_HYBRID_POLL", 100);
    pf_bytes   = moe_hybrid_env_int("LLAMA_MOE_HYBRID_PF", 0);
    timeout_ms = moe_hybrid_env_int("LLAMA_MOE_HYBRID_TIMEOUT_MS", 0);
    if (const char * xp = getenv("LLAMA_MOE_HYBRID_XDUMP"); xp != nullptr && *xp != '\0') {
        xd_path = xp;
        xd_ntok = moe_hybrid_env_int("LLAMA_MOE_HYBRID_XDUMP_TOKENS", 512);
    }
    scan_mode  = moe_hybrid_env_int("LLAMA_MOE_HYBRID_SCAN", 0);
    scan_cpu   = moe_hybrid_env_int("LLAMA_MOE_HYBRID_SCAN_CPU", 20);
    if (scan_mode < 0 || scan_mode > 2) {
        GGML_ABORT("moe_hybrid: LLAMA_MOE_HYBRID_SCAN must be 0, 1 or 2 (got %d)", scan_mode);
    }
    lean_mode    = moe_hybrid_env_int("LLAMA_MOE_HYBRID_LEAN", 0);
    lean_spin_us = moe_hybrid_env_int("LLAMA_MOE_HYBRID_LEAN_SPIN_US", 4000);
    slow_us      = (int64_t) moe_hybrid_env_int("LLAMA_MOE_HYBRID_SLOW_MS", 5) * 1000;
    lean_prof    = moe_hybrid_env_int("LLAMA_MOE_HYBRID_LEAN_PROF", 0);
    lean_batch   = moe_hybrid_env_int("LLAMA_MOE_HYBRID_LEAN_BATCH", 1);
    if (const char * lc = getenv("LLAMA_MOE_HYBRID_LEAN_CPUS"); lc != nullptr && *lc != '\0') {
        lean_cpus = lc;
    }
    if (lean_mode < 0 || lean_mode > 2) {
        GGML_ABORT("moe_hybrid: LLAMA_MOE_HYBRID_LEAN must be 0, 1 or 2 (got %d)", lean_mode);
    }
    main_cpu     = moe_hybrid_env_int("LLAMA_MOE_HYBRID_MAIN_CPU", -2);    // -2 = automatic (see run()), -1 = never pin
    if (const char * sp = getenv("LLAMA_MOE_HYBRID_SPLIT"); sp != nullptr && *sp != '\0') {
        split_path = sp;
        if (FILE * f = fopen(split_path.c_str(), "r")) {
            double v = 0.0;
            while (fscanf(f, "%lf", &v) == 1) {
                split_w.push_back(v);
            }
            fclose(f);
        }
    }
    split_alpha  = moe_hybrid_env_double("LLAMA_MOE_HYBRID_SPLIT_ALPHA", 0.5);
    split_min    = moe_hybrid_env_int("LLAMA_MOE_HYBRID_SPLIT_MIN", 24);
    split_max    = moe_hybrid_env_int("LLAMA_MOE_HYBRID_SPLIT_MAX", 160);
    recency      = moe_hybrid_env_int("LLAMA_MOE_HYBRID_RECENCY", 0) != 0;
    lean_pf_k    = moe_hybrid_env_int("LLAMA_MOE_HYBRID_LEAN_PF", 0);
    lean_pf_pool = moe_hybrid_env_int("LLAMA_MOE_HYBRID_LEAN_PF_POOL", 12);
    lean_pf_hint = moe_hybrid_env_int("LLAMA_MOE_HYBRID_LEAN_PF_HINT", 4);
    if (lean_pf_k < 0 || lean_pf_k > moe_lean::MAX_PF || lean_pf_pool < 1 || lean_pf_pool > 16 || lean_pf_hint < 0 || lean_pf_hint > 4) {
        GGML_ABORT("moe_hybrid: bad LLAMA_MOE_HYBRID_LEAN_PF settings (K %d of at most %d, pool %d of 1..16, hint %d of 0..4)", lean_pf_k, moe_lean::MAX_PF, lean_pf_pool, lean_pf_hint);
    }
    if (lean_pf_k > 0 && lean_mode == 0) {
        LLAMA_LOG_WARN("%s: moe_hybrid: LLAMA_MOE_HYBRID_LEAN_PF needs LLAMA_MOE_HYBRID_LEAN >= 1; ignored\n", __func__);
        lean_pf_k = 0;
    }
    miss_read_min = moe_hybrid_env_int("LLAMA_MOE_HYBRID_MISS_READ", 0);
    if (miss_read_min < 0 || miss_read_min > moe_lean::MAX_U) {
        GGML_ABORT("moe_hybrid: LLAMA_MOE_HYBRID_MISS_READ must be 0 .. %d (got %d)", moe_lean::MAX_U, miss_read_min);
    }
    if (miss_read_min > 0 && !moe_miss_read::SUPPORTED) {
        GGML_ABORT("moe_hybrid: LLAMA_MOE_HYBRID_MISS_READ needs Windows");
    }
    ahead_h       = moe_hybrid_env_int("LLAMA_MOE_HYBRID_AHEAD_READ", 0);
    ahead_k       = moe_hybrid_env_int("LLAMA_MOE_HYBRID_AHEAD_K", 2);
    ahead_threads = moe_hybrid_env_int("LLAMA_MOE_HYBRID_AHEAD_THREADS", 2);
    ahead_chunk_kb = moe_hybrid_env_int("LLAMA_MOE_HYBRID_AHEAD_CHUNK_KB", 2048);
    ahead_correct  = moe_hybrid_env_int("LLAMA_MOE_HYBRID_AHEAD_CORRECT", 1);
    ahead_touch    = moe_hybrid_env_int("LLAMA_MOE_HYBRID_AHEAD_TOUCH", 1);
    if (ahead_h < 0 || ahead_h > moe_ahead::MAX_H || ahead_k < 1 || ahead_k > moe_ahead::MAX_K || ahead_threads < 1 || ahead_threads > 8 || ahead_chunk_kb < 64 || ahead_chunk_kb > 16384 ||
        ahead_correct < 0 || ahead_correct > 1 || ahead_touch < 0 || ahead_touch > 1) {
        GGML_ABORT("moe_hybrid: bad LLAMA_MOE_HYBRID_AHEAD_* settings (READ %d of 0..%d, K %d of 1..%d, THREADS %d of 1..8, CHUNK_KB %d of 64..16384, CORRECT %d and TOUCH %d of 0..1)", ahead_h,
                   moe_ahead::MAX_H, ahead_k, moe_ahead::MAX_K, ahead_threads, ahead_chunk_kb, ahead_correct, ahead_touch);
    }
    if (ahead_h > 0 && !moe_miss_read::SUPPORTED) {
        GGML_ABORT("moe_hybrid: LLAMA_MOE_HYBRID_AHEAD_READ needs Windows");
    }
    if (const char * tp_path = getenv("LLAMA_MOE_HYBRID_TRACE"); tp_path != nullptr && *tp_path != '\0') {
        trace_fp = fopen(tp_path, "wb");
        if (trace_fp == nullptr) {
            GGML_ABORT("moe_hybrid: cannot open routing trace %s", tp_path);
        }
        const int32_t hdr[4] = { (int32_t) n_layer, (int32_t) g.hparams.n_expert_used(), (int32_t) g.n_expert, GGML_MOE_HYBRID_MAX_USED };
        fwrite("MOETRC01", 1, 8, trace_fp);
        fwrite(hdr, sizeof(int32_t), 4, trace_fp);
    }
#ifdef _WIN32
    if (const int prio = moe_hybrid_env_int("LLAMA_MOE_HYBRID_PRIO", 0); prio > 0) {
        const DWORD cls = prio >= 2 ? HIGH_PRIORITY_CLASS : ABOVE_NORMAL_PRIORITY_CLASS;
        if (SetPriorityClass(GetCurrentProcess(), cls)) {
            LLAMA_LOG_INFO("%s: moe_hybrid: process priority class raised (%s)\n", __func__, prio >= 2 ? "high" : "above normal");
        } else {
            LLAMA_LOG_WARN("%s: moe_hybrid: SetPriorityClass failed (%lu)\n", __func__, (unsigned long) GetLastError());
        }
    }
#endif
    ggml_backend_cuda_moe_hybrid_set_timeout_ms(timeout_ms);
    if (const char * ds = getenv("LLAMA_MOE_HYBRID_DEBUG_STALL"); ds != nullptr && *ds != '\0') {
        long long r = 0; int ms = 0;
        if (sscanf(ds, "%lld:%d", &r, &ms) == 2 && r > 0 && ms > 0) {
            dbg_stall_req = r;
            dbg_stall_ms  = ms;
            LLAMA_LOG_WARN("%s: moe_hybrid: DEBUG stall injection armed: host request %lld sleeps %d ms\n", __func__, r, ms);
        }
    }

    static_assert(moe_lean::MAX_M >= GGML_MOE_HYBRID_MAX_USED, "the lean host leg must take as many experts per request as the engine routes");
    if (n_used < 1 || n_used > GGML_MOE_HYBRID_MAX_USED || n_embd > GGML_MOE_HYBRID_MAX_EMBD || n_layer > GGML_MOE_HYBRID_MAX_LAYER) {
        GGML_ABORT("moe_hybrid: unsupported shape n_expert_used=%d n_embd=%d n_layer=%d", n_used, n_embd, n_layer);
    }
    if (n_slot > n_expert) {
        GGML_ABORT("moe_hybrid: %d slots exceed %d experts per layer", n_slot, n_expert);
    }
    if (!(lambda >= 0.0 && lambda < 1.0) || n_threads < 1 || cpu_first < 0 || cpu_stride < 1) {
        GGML_ABORT("moe_hybrid: bad config lambda=%g threads=%d first=%d stride=%d", lambda, n_threads, cpu_first, cpu_stride);
    }
    if (cpu_first + (n_threads - 1)*cpu_stride >= GGML_MAX_N_THREADS) {
        GGML_ABORT("moe_hybrid: engine CPU mask exceeds %d CPUs", GGML_MAX_N_THREADS);
    }
    if (g.loras != nullptr && !g.loras->empty()) {
        GGML_ABORT("moe_hybrid: LoRA adapters are not supported");
    }
    if (g.hparams.n_expert_groups > 1) {
        GGML_ABORT("moe_hybrid: expert groups are not supported");
    }
    if (!ggml_backend_cuda_aux_stream_ok(cuda)) {
        GGML_ABORT("moe_hybrid: CUDA auxiliary stream unavailable");
    }

    h_up.resize(n_layer);
    h_gate.resize(n_layer);
    h_down.resize(n_layer);
    swiglu_lim.assign((size_t) n_layer, 0.0f);
    for (int il = 0; il < n_layer; ++il) {
        const int ia = abs_of_eng[(size_t) il];   // the absolute layer of this engine layer
        const llama_layer & L = mdl.layers[ia];
        if (L.ffn_gate_inp == nullptr || L.ffn_gate_up_exps ||
            L.ffn_up_exps_b || L.ffn_gate_exps_b || L.ffn_down_exps_b || L.ffn_gate_up_exps_b || L.ffn_gate_inp_b) {
            GGML_ABORT("moe_hybrid: layer %d has an unsupported MoE tensor set", il);
        }
        // the selection bias (ffn_exp_probs_b) is applied by the hook's own router; a clamped SwiGLU (DeepSeek V4.1) by every path that computes an expert
        swiglu_lim[(size_t) il] = g.hparams.swiglu_clamp_exp[ia] > 1e-6f ? g.hparams.swiglu_clamp_exp[ia] : 0.0f;
        moe_hybrid_check_host_tensor(L.ffn_up_exps,   "ffn_up_exps",   il);
        moe_hybrid_check_host_tensor(L.ffn_gate_exps, "ffn_gate_exps", il);
        moe_hybrid_check_host_tensor(L.ffn_down_exps, "ffn_down_exps", il);
        h_up[il]   = L.ffn_up_exps;
        h_gate[il] = L.ffn_gate_exps;
        h_down[il] = L.ffn_down_exps;
        for (const ggml_tensor * t : { h_up[il], h_gate[il], h_down[il] }) {
            if (t->ne[2] != n_expert) {
                GGML_ABORT("moe_hybrid: layer %d %s has %lld experts, expected %d", il, t->name, (long long) t->ne[2], n_expert);
            }
        }
    }

    {
        // T-DV-11: the RAM pool of expert slices
        const int pool_mib = moe_hybrid_env_int("LLAMA_MOE_HYBRID_POOL_MIB", 0);
        if (pool_mib > 0) {
            if (mdl.src_paths.empty()) {
                GGML_ABORT("moe_hybrid: LLAMA_MOE_HYBRID_POOL_MIB needs a model loaded from files");
            }
            std::unordered_map<std::string, std::pair<int, uint64_t>> ext;
            for (size_t f = 0; f < mdl.src_paths.size(); ++f) {
                gguf_init_params gp = { true, nullptr };
                gguf_context * gg = gguf_init_from_file(mdl.src_paths[f].c_str(), gp);
                if (gg == nullptr) {
                    GGML_ABORT("moe_hybrid: expert pool: cannot read the GGUF header of %s", mdl.src_paths[f].c_str());
                }
                const size_t data0 = gguf_get_data_offset(gg);
                for (int64_t i = 0; i < gguf_get_n_tensors(gg); ++i) {
                    ext[gguf_get_tensor_name(gg, i)] = { (int) f, (uint64_t) (data0 + gguf_get_tensor_offset(gg, i)) };
                }
                gguf_free(gg);
            }
            std::vector<std::array<llama_expert_pool::bank_desc, 3>> banks((size_t) n_layer);
            for (int il = 0; il < n_layer; ++il) {
                const ggml_tensor * ts[3] = { h_up[il], h_gate[il], h_down[il] };
                for (int k = 0; k < 3; ++k) {
                    const auto it = ext.find(ggml_get_name(ts[k]));
                    if (it == ext.end()) {
                        GGML_ABORT("moe_hybrid: expert pool: no file extent for %s", ggml_get_name(ts[k]));
                    }
                    banks[(size_t) il][(size_t) k].file        = it->second.first;
                    banks[(size_t) il][(size_t) k].offset      = it->second.second;
                    banks[(size_t) il][(size_t) k].slice_bytes = ts[k]->nb[2];
                }
            }
            llama_expert_pool::config pc;
            pc.capacity_bytes = (uint64_t) pool_mib << 20;
            pc.n_readers      = std::max(1, moe_hybrid_env_int("LLAMA_MOE_HYBRID_POOL_READERS", 4));
            pc.direct         = true;
            pc.reserve_wait_ms = std::max(0, moe_hybrid_env_int("LLAMA_MOE_HYBRID_SWAP_RESERVE_MS", 20));   // swap: how long a host request waits for a victim's put
            pool.reset(new llama_expert_pool());
            std::string perr;
            if (!pool->open(mdl.src_paths, n_layer, n_expert, banks, pc, perr)) {
                GGML_ABORT("moe_hybrid: expert pool: %s", perr.c_str());
            }
            ggml_init_params ip = { (size_t) (3*n_layer + 8)*ggml_tensor_overhead(), nullptr, true };
            pool_ctx = ggml_init(ip);
            for (int il = 0; il < n_layer; ++il) {
                std::vector<ggml_tensor *> * hv[3] = { &h_up, &h_gate, &h_down };
                for (int k = 0; k < 3; ++k) {
                    const ggml_tensor * t = (*hv[k])[(size_t) il];
                    ggml_tensor * v = ggml_new_tensor(pool_ctx, t->type, GGML_MAX_DIMS, t->ne);
                    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                        v->nb[d] = t->nb[d];
                    }
                    ggml_set_name(v, ggml_get_name(t));
                    ggml_backend_buffer_t b = ggml_backend_cpu_buffer_from_ptr(pool->base(il, k), ggml_nbytes(t));
                    if (b == nullptr) {
                        GGML_ABORT("moe_hybrid: expert pool: cannot wrap the range of %s", ggml_get_name(t));
                    }
                    ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    v->buffer = b;
                    v->data   = pool->base(il, k);
                    pool_bufs.push_back(b);
                    (*hv[k])[(size_t) il] = v;
                }
            }
            lean_batch = 0;     // one request at a time: each acquires and releases its own experts
            LLAMA_LOG_INFO("%s: moe_hybrid: expert pool of %d MiB (%d readers): the host banks are read from the model files on demand, nothing from the mapping\n",
                           __func__, pool_mib, pc.n_readers);
        }
        swap_on = moe_hybrid_env_int("LLAMA_MOE_HYBRID_SWAP", 0) != 0;
        if (swap_on) {
            if (!pool) {
                GGML_ABORT("moe_hybrid: LLAMA_MOE_HYBRID_SWAP needs the expert pool (LLAMA_MOE_HYBRID_POOL_MIB)");
            }
            if (moe_hybrid_env_int("LLAMA_MOE_HYBRID_DMA_THREAD", 1) == 0 || moe_hybrid_env_int("LLAMA_MOE_HYBRID_SWAP_DOWN", 0) != 0 ||
                moe_hybrid_env_int("LLAMA_MOE_HYBRID_RESIZE_VERIFY", 0) != 0) {
                GGML_ABORT("moe_hybrid: LLAMA_MOE_HYBRID_SWAP does not work with LLAMA_MOE_HYBRID_DMA_THREAD=0, LLAMA_MOE_HYBRID_SWAP_DOWN or LLAMA_MOE_HYBRID_RESIZE_VERIFY");
            }
            swap_verify = moe_hybrid_env_int("LLAMA_MOE_HYBRID_SWAP_VERIFY", 0) != 0;
        }
    }

    if (lean_mode > 0) {
        lean_lb.resize((size_t) n_layer);
        lean_n_ff = h_up[0]->ne[1];
        for (int il = 0; il < n_layer; ++il) {
            moe_lean::layer_banks & lb = lean_lb[(size_t) il];
            lb.up   = moe_lean::bank_of(h_up[il]);
            lb.gate = moe_lean::bank_of(h_gate[il]);
            lb.down = moe_lean::bank_of(h_down[il]);
            lb.swiglu_limit = swiglu_lim[(size_t) il];
            if (!moe_lean::supported(lb) || lb.up.k != n_embd || lb.down.rows != n_embd || lb.up.rows != lean_n_ff) {
                LLAMA_LOG_WARN("%s: moe_hybrid: layer %d has expert banks the lean host leg cannot take (types %s / %s / %s); LLAMA_MOE_HYBRID_LEAN is ignored and the graph serves every request\n",
                               __func__, il, ggml_type_name(lb.up.type), ggml_type_name(lb.gate.type), ggml_type_name(lb.down.type));
                lean_mode = 0;
                lean_lb.clear();
                lean_pf_k = 0;
                break;
            }
        }
    }
    if (lean_mode > 0 && lean_pf_k > 0 && pool) {
        LLAMA_LOG_WARN("%s: moe_hybrid: the lean prefetch is off with the expert pool (it would touch slices that are not resident)\n", __func__);
        lean_pf_k = 0;
    }
    if (ahead_h > 0) {
        if (lean_mode != 1 || pool || n_embd % 32 != 0) {
            LLAMA_LOG_WARN("%s: moe_hybrid: LLAMA_MOE_HYBRID_AHEAD_READ needs LLAMA_MOE_HYBRID_LEAN=1, no expert pool and n_embd a multiple of 32 (n_embd %d); ignored\n", __func__, n_embd);
            ahead_h = 0;
        } else {
            lean_pf_k = 0;      // the reader threads replace the lean prefetch
            if (miss_read_min != 1) {
                // every demand read must be a batched read, so that the read-ahead knows when to wait
                LLAMA_LOG_WARN("%s: moe_hybrid: the predicted read-ahead sets LLAMA_MOE_HYBRID_MISS_READ to 1 (was %d)\n", __func__, miss_read_min);
                miss_read_min = 1;
            }
        }
    }
    if (miss_read_min > 0) {
        if (lean_mode != 1 || pool) {
            LLAMA_LOG_WARN("%s: moe_hybrid: LLAMA_MOE_HYBRID_MISS_READ needs LLAMA_MOE_HYBRID_LEAN=1 and no expert pool; ignored\n", __func__);
            miss_read_min = 0;
        } else {
            LLAMA_LOG_WARN("%s: moe_hybrid: batched read of missing experts is on: when at least %d experts of a request are not in memory\n", __func__, miss_read_min);
        }
    }
    if (lean_mode > 0 && (lean_pf_k > 0 || ahead_h > 0)) {
        if (n_embd % 32 != 0) {
            LLAMA_LOG_WARN("%s: moe_hybrid: n_embd %d is not a multiple of 32; the lean prefetch is off\n", __func__, n_embd);
            lean_pf_k = 0;
        } else {
            const auto t_rw = moe_clock::now();
            pf_rw.resize((size_t) n_layer);
            pf_last.assign((size_t) n_layer, pf_rec());
            std::vector<float> rows((size_t) n_expert*n_embd);
            for (int il = 0; il < n_layer && (lean_pf_k > 0 || ahead_h > 0); ++il) {
                const ggml_tensor * t = mdl.layers[abs_of_eng[(size_t) il]].ffn_gate_inp;
                if (t == nullptr || t->ne[0] != n_embd || t->ne[1] != n_expert || t->ne[2] != 1 || t->ne[3] != 1) {
                    LLAMA_LOG_WARN("%s: moe_hybrid: layer %d has no [n_embd, n_expert] router tensor; the lean prefetch is off\n", __func__, il);
                    lean_pf_k = 0;
                    ahead_h   = 0;
                    break;
                }
                if (t->type == GGML_TYPE_F32) {
                    ggml_backend_tensor_get(t, rows.data(), 0, ggml_nbytes(t));
                } else {
                    const ggml_type_traits * tt = ggml_get_type_traits(t->type);
                    if (tt == nullptr || tt->to_float == nullptr) {
                        LLAMA_LOG_WARN("%s: moe_hybrid: router type %s cannot be converted; the lean prefetch is off\n", __func__, ggml_type_name(t->type));
                        lean_pf_k = 0;
                        ahead_h   = 0;
                        break;
                    }
                    std::vector<char> raw(ggml_nbytes(t));
                    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
                    for (int e = 0; e < n_expert; ++e) {
                        tt->to_float(raw.data() + (size_t) e*t->nb[1], rows.data() + (size_t) e*n_embd, n_embd);
                    }
                }
                pf_rw[(size_t) il] = moe_lean::quantize_router_q8(rows.data(), n_expert, n_embd);
            }
            if (lean_pf_k > 0) {
                LLAMA_LOG_INFO("%s: moe_hybrid: lean prefetch K=%d pool %d hint %d, q8_0 router copies of %d layers (%.1f MiB) in %.1f ms\n", __func__, lean_pf_k, lean_pf_pool, lean_pf_hint,
                               n_layer, (double) n_layer*pf_rw[0].size()/1048576.0, moe_hybrid_us(t_rw)/1e3);
            } else if (ahead_h == 0) {
                pf_rw.clear();
                pf_last.clear();
            }
        }
    }
    if (ahead_h > 0) {
        moe_ahead::config c;
        c.n_layer   = n_layer;
        c.n_expert  = n_expert;
        c.n_embd    = n_embd;
        c.h_read    = ahead_h;
        c.k         = ahead_k;
        c.n_threads = ahead_threads;
        c.chunk     = (size_t) ahead_chunk_kb*1024;
        c.correct   = ahead_correct != 0;
        const int gating = (int) g.hparams.expert_gating_func;
        c.gate = gating == (int) LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ? moe_ahead::GATE_SIGMOID :
                 gating == (int) LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS ? moe_ahead::GATE_SQRT_SOFTPLUS : moe_ahead::GATE_LOGIT;
        // the selection bias of the router (DeepSeek V4.1 ranks on gate(logit) + bias)
        bool has_bias = c.gate != moe_ahead::GATE_LOGIT;
        for (int il = 0; il < n_layer && has_bias; ++il) {
            const ggml_tensor * b = mdl.layers[abs_of_eng[(size_t) il]].ffn_exp_probs_b;
            has_bias = b != nullptr && b->type == GGML_TYPE_F32 && ggml_nelements(b) == n_expert;
        }
        if (has_bias) {
            ahead_bias.resize((size_t) n_layer*n_expert);
            for (int il = 0; il < n_layer; ++il) {
                ggml_backend_tensor_get(mdl.layers[abs_of_eng[(size_t) il]].ffn_exp_probs_b, ahead_bias.data() + (size_t) il*n_expert, 0, (size_t) n_expert*sizeof(float));
            }
        }
        for (int il = 0; il < n_layer; ++il) {
            c.router.push_back(pf_rw[(size_t) il].data());
            c.bias.push_back(has_bias ? ahead_bias.data() + (size_t) il*n_expert : nullptr);
        }
        c.lb     = lean_lb.data();
        c.absent = moe_miss_read::not_resident;
        const bool touch = ahead_touch != 0;
        c.read   = [touch](const char * p, size_t n) {
            llama_prefetch({ { p, n } });
            if (touch) {
                // map the pages into the working set too: the demand check then sees them and the team does not fault on them
                volatile char sink = 0;
                for (size_t off = 0; off < n; off += 4096) {
                    sink = p[off];
                }
                sink = p[n - 1];
                (void) sink;
            }
        };
        ahead = std::make_unique<moe_ahead::reader>(std::move(c));
        LLAMA_LOG_WARN("%s: moe_hybrid: predicted read-ahead is on: %d layer(s) ahead are read in %d KiB chunks, %d experts per layer, %d fetch threads, router bias %s, queue correction %s, page touch %s; "
                       "it waits for demand reads; the lean prefetch is off\n", __func__, ahead_h, ahead_chunk_kb, ahead_k, ahead_threads, has_bias ? "used" : "not used", ahead_correct ? "on" : "off",
                       ahead_touch ? "on" : "off");
    }

    // expert frequencies: initial fill and tie-break
    std::vector<int64_t> freq((size_t) n_layer*n_expert);
    {
        const char * path = getenv("LLAMA_MOE_HYBRID_FREQ");
        if (path == nullptr || *path == '\0') {
            // G31: a server need not ship a calibration table: without one the initial fill and the tie-break use a uniform prior
            std::fill(freq.begin(), freq.end(), (int64_t) 1);
            LLAMA_LOG_INFO("%s: moe_hybrid: no LLAMA_MOE_HYBRID_FREQ table, uniform expert prior\n", __func__);
        } else {
            FILE * f = fopen(path, "r");
            if (f == nullptr) {
                GGML_ABORT("moe_hybrid: cannot open frequency file %s", path);
            }
            size_t n = 0;
            long long v = 0;
            while (n < freq.size() && fscanf(f, "%lld", &v) == 1) {
                freq[n++] = v;
            }
            const bool extra = fscanf(f, "%lld", &v) == 1;
            fclose(f);
            if (n != freq.size() || extra) {
                GGML_ABORT("moe_hybrid: frequency file %s must hold exactly %d x %d counts", path, n_layer, n_expert);
            }
        }
    }
    const int64_t fmax = *std::max_element(freq.begin(), freq.end());
    if (fmax <= 0 || *std::min_element(freq.begin(), freq.end()) < 0) {
        GGML_ABORT("moe_hybrid: invalid frequency counts");
    }
    freq_ = freq;
    fmax_ = fmax;

    // page-lock the host expert ranges so promotions DMA straight from the model's memory
    const auto t_reg = moe_clock::now();
    size_t reg_bytes = 0;
    bool host_unpinned = false;     // T-DV-10: set when the experts are too large to page-lock (see below)
    {
        struct range { uintptr_t lo, hi; };
        std::vector<range> rs;
        const uintptr_t page = 4096;
        for (int il = 0; il < n_layer; ++il) {
            for (const ggml_tensor * t : { h_up[il], h_gate[il], h_down[il] }) {
                if (strcmp(ggml_backend_buffer_name(t->buffer), "CUDA_Host") == 0) {
                    continue; // already pinned
                }
                const uintptr_t lo = (uintptr_t) t->data & ~(page - 1);
                const uintptr_t hi = ((uintptr_t) t->data + ggml_nbytes(t) + page - 1) & ~(page - 1);
                rs.push_back({ lo, hi });
            }
        }
        std::sort(rs.begin(), rs.end(), [](const range & a, const range & b) { return a.lo < b.lo; });
        std::vector<range> merged;
        for (const range & r : rs) {
            if (!merged.empty() && r.lo <= merged.back().hi) {
                merged.back().hi = std::max(merged.back().hi, r.hi);
            } else {
                merged.push_back(r);
            }
        }
        // T-DV-10: the page lock is a promise of the whole expert set; a model whose experts are larger than the RAM (DeepSeek V4.1: 123 GiB) cannot make it. Above the pin budget
        // (LLAMA_MOE_HYBRID_PIN_MIB, default 24 GiB) nothing is registered and the promotions and the host leg read the model's own (mapped, pageable) memory; the RAM tier of
        // docs/plans/deepseek-v41-support-plan.md (T-DV-11) replaces that source.
        size_t merged_bytes = 0;
        for (const range & r : merged) {
            merged_bytes += r.hi - r.lo;
        }
        const size_t pin_budget = (size_t) moe_hybrid_env_int("LLAMA_MOE_HYBRID_PIN_MIB", 24*1024) << 20;
        const bool   pin_all    = merged_bytes <= pin_budget && !pool;     // T-DV-11: the pool's ranges are reserved, not committed: nothing to page-lock
        host_unpinned = !pin_all;
        if (!pin_all) {
            LLAMA_LOG_WARN("%s: moe_hybrid: the host expert ranges are %.1f GiB, above the pin budget of %.1f GiB (LLAMA_MOE_HYBRID_PIN_MIB): nothing is page-locked, "
                           "promotions copy from pageable memory\n", __func__, (double) merged_bytes/1073741824.0, (double) pin_budget/1073741824.0);
        }
        g_moe_hybrid_host_ranges.clear();
        for (const range & r : merged) {
            g_moe_hybrid_host_ranges.push_back({ r.lo, r.hi });
        }
        for (const range & r : merged) {
            if (!pin_all) {
                break;
            }
            char err[256] = {};
            if (!ggml_backend_cuda_register_host_range((const void *) r.lo, r.hi - r.lo, err, sizeof(err))) {
                if (strstr(err, "already mapped") != nullptr) {
                    continue; // the layer-streaming runner pinned this range first; DMA works, and it stays the owner of the pin
                }
                GGML_ABORT("moe_hybrid: host range registration failed (%zu bytes): %s", (size_t) (r.hi - r.lo), err);
            }
            registered.push_back((const void *) r.lo);
            reg_bytes += r.hi - r.lo;
        }
    }
    const double reg_ms = moe_hybrid_us(t_reg)/1e3;
    if (host_unpinned && timeout_ms == 0) {
        // experts read from pageable, disk-backed memory: a miss can wait for the SSD (a cold request took 1.0 s in the first V4.1 runs) and the device-side wait limit of 500 ms then traps the context
        timeout_ms = 20000;
        ggml_backend_cuda_moe_hybrid_set_timeout_ms(timeout_ms);
        LLAMA_LOG_WARN("%s: moe_hybrid: the device-side wait limit is %d ms for disk-backed experts (LLAMA_MOE_HYBRID_TIMEOUT_MS overrides)\n", __func__, timeout_ms);
    }

    // VRAM cache
    up_on = moe_hybrid_env_int("LLAMA_MOE_HYBRID_UPOOL", 0) != 0;
    compute_split();
    {
        c_up.resize(n_layer);
        c_gate.resize(n_layer);
        c_down.resize(n_layer);
        cache_ctxs.assign(n_layer, nullptr);
        cache_bufs.assign(n_layer, nullptr);
        if (up_on) {
            up_init();
        }
        for (int il = 0; il < n_layer && !up_on; ++il) {
            ggml_tensor * t[3];
            if (!alloc_cache_layer(il, cache_ctxs[(size_t) il], cache_bufs[(size_t) il], t)) {
                GGML_ABORT("moe_hybrid: VRAM cache allocation failed (%d slots per layer)", n_slot);
            }
            c_up[il] = t[0];
            c_gate[il] = t[1];
            c_down[il] = t[2];
        }
        ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
        state_ctx = ggml_init(ip);
        if (state_ctx == nullptr) {
            GGML_ABORT("moe_hybrid: cache context allocation failed");
        }
        state = ggml_new_tensor_1d(state_ctx, GGML_TYPE_I32, 16);
        ggml_set_name(state, "moe_hybrid.state");
        state_buf = ggml_backend_alloc_ctx_tensors_from_buft(state_ctx, ggml_backend_get_default_buffer_type(cuda));
        if (state_buf == nullptr) {
            GGML_ABORT("moe_hybrid: VRAM cache allocation failed (%d slots per layer)", n_slot);
        }
        ggml_backend_buffer_set_usage(state_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_clear(state_buf, 0);
        info_cache_bytes.store(cache_total_bytes());
        info_n_slot.store(n_slot);
    }

    // mailboxes (one per token of a step) + trace
    {
        const size_t mb_size = GGML_PAD(sizeof(ggml_moe_hybrid_mailbox), 256);
        trace_stride = n_layer*GGML_MOE_HYBRID_MAX_USED;
        const size_t mb_all  = (size_t) GGML_MOE_HYBRID_MAX_WIDTH*mb_size;
        const size_t tr_size = (size_t) GGML_MOE_HYBRID_MAX_WIDTH*trace_stride*sizeof(int32_t);
        host_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), mb_all + tr_size);
        if (host_buf == nullptr) {
            GGML_ABORT("moe_hybrid: pinned mailbox allocation failed");
        }
        char * base = (char *) ggml_backend_buffer_get_base(host_buf);
        memset(base, 0, mb_all + tr_size);
        mb_stride = mb_size;
        for (int j = 0; j < GGML_MOE_HYBRID_MAX_WIDTH; ++j) {
            mbs[j] = (ggml_moe_hybrid_mailbox *) (base + (size_t) j*mb_size);
        }
        mb    = mbs[0];
        trace = (int32_t *) (base + mb_all);
        std::fill(trace, trace + (size_t) GGML_MOE_HYBRID_MAX_WIDTH*trace_stride, -1);
        char * dev = (char *) ggml_backend_cuda_host_device_ptr(base);
        if (dev == nullptr) {
            GGML_ABORT("moe_hybrid: mailbox is not device-mapped pinned memory");
        }
        mb_dev    = dev;
        trace_dev = dev + mb_all;
    }

    // policy state and initial fill: per layer the n_slot most frequent experts (ties -> lower id)
    const size_t ne = (size_t) n_layer*n_expert;
    map.assign(ne, -1);
    slot_of.assign(ne, -1);
    slot_expert.assign(slot_off[(size_t) n_layer], -1);
    last_sel.assign(recency ? ne : 0, 0);
    ema.assign(ne, 0.0);
    tie.resize(ne);
    for (size_t i = 0; i < ne; ++i) {
        tie[i] = (1e-6*(double) freq[i])/(double) fmax;
    }
    const auto t_fill = moe_clock::now();
    std::vector<int> order(n_expert);
    for (int il = 0; il < n_layer; ++il) {
        std::iota(order.begin(), order.end(), 0);
        const int64_t * fl = freq.data() + (size_t) il*n_expert;
        std::stable_sort(order.begin(), order.end(), [fl](int a, int b) { return fl[a] > fl[b]; });
        for (int s = 0; s < slots_l[(size_t) il]; ++s) {
            const int e = order[s];
            map[(size_t) il*n_expert + e]     = s;
            slot_of[(size_t) il*n_expert + e] = s;
            slot_expert[slot_off[(size_t) il] + s] = e;
            queue_expert(il, e, s);
        }
        submit_dma();
        if (pool) {
            // T-DV-11: one layer's slices pinned at a time (all layers at once would pin n_slot x n_layer slices, ~22 GiB at 47 slots)
            ggml_backend_cuda_aux_synchronize(cuda);
            pool_release_pins();
            if (swap_on) {
                for (int s = 0; s < slots_l[(size_t) il]; ++s) {
                    sw_dropped += pool->drop(il, order[s]) ? 1 : 0;
                }
            }
        }
    }
    ggml_backend_cuda_aux_synchronize(cuda);
    pool_release_pins();
    const double fill_ms = moe_hybrid_us(t_fill)/1e3;

    ev = ggml_backend_event_new(ggml_backend_get_device(cuda));
    if (ev == nullptr) {
        GGML_ABORT("moe_hybrid: event creation failed");
    }
    g1_init(freq);

    if (swap_on) {
        if (up_on || g1_slots > 0) {
            GGML_ABORT("moe_hybrid: LLAMA_MOE_HYBRID_SWAP does not work with the unified card pool or a second GPU tier");
        }
        size_t per_pair = 0;
        for (const std::vector<ggml_tensor *> * hv : { &h_up, &h_gate, &h_down }) {
            size_t most = 0;
            for (const ggml_tensor * t : *hv) {
                most = std::max(most, (size_t) GGML_PAD(t->nb[2], 4096));
            }
            per_pair += most;
        }
        const size_t pairs_max = (size_t) std::max(1, budget)*GGML_MOE_HYBRID_MAX_WIDTH;
        sw_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), pairs_max*per_pair);
        if (sw_buf == nullptr) {
            GGML_ABORT("moe_hybrid: swap: no pinned spare batch of %zu bytes", pairs_max*per_pair);
        }
        LLAMA_LOG_WARN("%s: moe_hybrid: expert swap: the pool holds only experts that are not on the card; spare batch of %zu experts (%.1f MiB pinned)%s\n", __func__,
                       pairs_max, pairs_max*per_pair/1048576.0, swap_verify ? ", every copy-back is compared with the model file" : "");
    }

    if (xd_ntok > 0) {
        const size_t xd_bytes = (size_t) xd_ntok*n_layer*n_embd*sizeof(float);
        xd_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), xd_bytes);
        if (xd_buf == nullptr) {
            GGML_ABORT("moe_hybrid: cannot allocate the %.1f MiB FFN-input capture ring", xd_bytes/1048576.0);
        }
        xd_host = (float *) ggml_backend_buffer_get_base(xd_buf);
        memset(xd_host, 0, xd_bytes);
        void * xd_dev = ggml_backend_cuda_host_device_ptr(xd_host);
        if (xd_dev == nullptr) {
            GGML_ABORT("moe_hybrid: the capture ring is not device-mapped pinned memory");
        }
        ggml_backend_cuda_moe_hybrid_set_xdump(xd_dev, xd_ntok);
        LLAMA_LOG_INFO("%s: moe_hybrid: capturing the FFN input of %d decode steps x %d layers (%.1f MiB) for %s\n", __func__, xd_ntok, n_layer, xd_bytes/1048576.0, xd_path.c_str());
    }

    if (const char * path = getenv("LLAMA_MOE_HYBRID_LOG"); path != nullptr && *path != '\0') {
        log = fopen(path, "w");
        if (log == nullptr) {
            GGML_ABORT("moe_hybrid: cannot open log %s", path);
        }
        fprintf(log, "{\"event\":\"config\",\"slots\":%d,\"B\":%d,\"lambda\":%.17g,\"threads\":%d,\"first\":%d,\"stride\":%d,\"poll\":%d,"
                     "\"n_layer\":%d,\"n_expert\":%d,\"n_used\":%d,\"cache_bytes\":%zu,\"reg_bytes\":%zu,\"reg_ms\":%.1f,\"fill_ms\":%.1f}\n",
                n_slot, budget, lambda, n_threads, cpu_first, cpu_stride, poll, n_layer, n_expert, n_used,
                (size_t) cache_total_bytes(), reg_bytes, reg_ms, fill_ms);
        fflush(log);
    }

    swap_down = moe_hybrid_env_int("LLAMA_MOE_HYBRID_SWAP_DOWN", 0);
    if (swap_down != 0) {
        if (swap_down < 0 || swap_down > 5) {
            GGML_ABORT("moe_hybrid: LLAMA_MOE_HYBRID_SWAP_DOWN must be 0 to 5");
        }
        if (moe_hybrid_env_int("LLAMA_MOE_HYBRID_SWAP_DOWN_SEP", 0) != 0) {
            dn_sep = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(cuda), (size_t) 128 << 20);
            if (dn_sep == nullptr) {
                GGML_ABORT("moe_hybrid: swap probe: no device source buffer of 128 MiB");
            }
        }
        dn_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), (size_t) 512 << 20);
        if (dn_buf == nullptr) {
            GGML_ABORT("moe_hybrid: swap probe: no pinned host ring of 512 MiB");
        }
        LLAMA_LOG_WARN("%s: moe_hybrid: swap probe mode %d: every promotion also copies the slot it overwrites to the host%s\n", __func__, swap_down,
                       swap_down == 1 || swap_down == 5 ? " (the up copy of a slot is NOT ordered after its down copy: the timing of an ordering a real swap cannot use, and the copied-down bytes may "
                                                          "already be the new expert; a timing probe only)" : swap_down == 4 ? " (the up copies wait on the host for the down copies)" :
                       swap_down == 2 ? " (down and up copies in order on one stream)" : " (no down copies: the up copies are timed alone)");
    }
    dma_thread_on = moe_hybrid_env_int("LLAMA_MOE_HYBRID_DMA_THREAD", 1) != 0; // default ON since G5 (see docs/plans/tg-beat-stock-8gb-262k.md)
    if (dma_thread_on) {
        dma_th = std::thread([this]() { dma_loop(); });
    }
    if (scan_mode == 2 && budget != 0) {
        scan_th = std::thread([this]() { scan_loop(); });
    }

    ram_lock_start(host_unpinned);

    // host miss engine
    std::promise<std::string> ready;
    std::future<std::string>  fut = ready.get_future();
    th = std::thread([this](std::promise<std::string> p) { run(std::move(p)); }, std::move(ready));
    const std::string err = fut.get();
    if (!err.empty()) {
        th.join();
        GGML_ABORT("moe_hybrid: host engine init failed: %s", err.c_str());
    }

    wd_ms = moe_hybrid_env_int("LLAMA_MOE_HYBRID_WATCHDOG_MS", 0);
    if (wd_ms > 0) {
        wd_th = std::thread([this]() { watchdog(); });
    }

    LLAMA_LOG_INFO("%s: moe_hybrid: %d slots x %d layers (%.1f MiB VRAM), B=%d lambda=%g, engine %d threads from CPU %d stride %d poll %d pf %d, "
                   "registered %.1f MiB in %.1f ms, fill %.1f ms, init %.1f ms\n", __func__,
                   n_slot, n_layer, cache_total_bytes()/1048576.0, budget, lambda, n_threads, cpu_first, cpu_stride, poll, pf_bytes,
                   reg_bytes/1048576.0, reg_ms, fill_ms, moe_hybrid_us(t_init)/1e3);
}

// one engine per process takes the lock budget (--gpu-instances builds several engines over the same mapped experts)
static std::atomic<bool> g_moe_hybrid_ram_lock_taken{false};

void moe_hybrid_engine::ram_lock_start(bool host_unpinned) {
    const int64_t want_mib = moe_hybrid_env_int("LLAMA_MOE_HYBRID_RAM_LOCK_MIB", 0);
    if (want_mib <= 0) {
        return;
    }
    if (pool || !host_unpinned) {
        LLAMA_LOG_WARN("%s: moe_hybrid: ram-lock: not used: %s\n", __func__,
                       pool ? "the expert pool (LLAMA_MOE_HYBRID_POOL_MIB) replaces the mapped experts" : "the expert banks are already page-locked as a whole");
        return;
    }
    const int64_t total = llama_moe_hybrid_total_phys_impl();
    // what stays for Windows, the layer-major pass's pinned buffers, the compute buffers and the other programs
    // LLAMA_MOE_HYBRID_RAM_LOCK_KEEP_MIB: memory left to Windows and the rest (default 32 GiB; a test knob for a larger lock)
    const int64_t keep_mib = std::max<int64_t>(0, moe_hybrid_env_int("LLAMA_MOE_HYBRID_RAM_LOCK_KEEP_MIB", 32*1024));
    const int64_t cap_mib  = total > 0 ? std::max<int64_t>(0, (total >> 20) - keep_mib) : 0;
    const int64_t use_mib  = std::min(want_mib, cap_mib);
    if (use_mib <= 0) {
        LLAMA_LOG_WARN("%s: moe_hybrid: ram-lock: not used: the installed memory minus %lld MiB leaves nothing to lock\n", __func__, (long long) keep_mib);
        return;
    }
    if (g_moe_hybrid_ram_lock_taken.exchange(true)) {
        LLAMA_LOG_WARN("%s: moe_hybrid: ram-lock: not used by this engine: another engine of the process holds it\n", __func__);
        return;
    }
    rl.budget   = (uint64_t) use_mib << 20;
    rl.step     = (uint64_t) std::max(64, moe_hybrid_env_int("LLAMA_MOE_HYBRID_RAM_LOCK_STEP_MIB", 1024)) << 20;
    rl.period_s = std::max(0.2, moe_hybrid_env_double("LLAMA_MOE_HYBRID_RAM_LOCK_S", 5.0));
    rl.min_score = moe_hybrid_env_double("LLAMA_MOE_HYBRID_RAM_LOCK_MIN_SCORE", 0.005);
    std::string err;
    if (!llama_page_lock_os_reserve(rl.budget, err)) {
        LLAMA_LOG_WARN("%s: moe_hybrid: ram-lock: not used: %s\n", __func__, err.c_str());
        g_moe_hybrid_ram_lock_taken = false;
        return;
    }
    const size_t ne = (size_t) n_layer*n_expert;
    rl.snap_ema.assign(ne, 0.0);
    rl.snap_vram.assign(ne, 0);
    rl.locked.reset(new std::atomic<uint8_t>[ne]);
    for (size_t i = 0; i < ne; ++i) {
        rl.locked[i].store(0);
    }
    rl.locker.reset(new llama_page_locker(llama_page_lock_os_ops(), llama_page_lock_os_page_bytes(), (uint64_t) 8 << 20));
    rl.on = true;
    rl.th = std::thread([this]() { ram_lock_loop(); });
    const std::string cap_note = use_mib < want_mib ? " (capped: installed memory minus " + std::to_string(keep_mib) + " MiB)" : "";
    LLAMA_LOG_WARN("%s: moe_hybrid: ram-lock: on, up to %lld MiB%s of the most used experts that are not in video memory, updated every %.1f s with at most %lld MiB of new ones\n", __func__,
                   (long long) use_mib, cap_note.c_str(), rl.period_s, (long long) (rl.step >> 20));
}

void moe_hybrid_engine::ram_lock_loop() {
    const size_t   ne   = (size_t) n_layer*n_expert;
    const uint64_t page = rl.locker->page_bytes();
    // the pages of expert e of layer l: its slice of the up, gate and down bank
    auto pages_of = [&](size_t i, int k) {
        const int l = (int) (i/n_expert);
        const ggml_tensor * t = k == 0 ? h_up[l] : k == 1 ? h_gate[l] : h_down[l];
        const uint64_t a = (uint64_t) (uintptr_t) t->data + (uint64_t) (i % n_expert)*t->nb[2];
        return std::pair<uint64_t, uint64_t>(a/page, (a + t->nb[2] + page - 1)/page);
    };
    std::vector<uint64_t> cost(ne, 0);
    for (size_t i = 0; i < ne; ++i) {
        for (int k = 0; k < 3; ++k) {
            const auto r = pages_of(i, k);
            cost[i] += (r.second - r.first)*page;
        }
    }
    std::vector<double>  score(ne, 0.0);
    std::vector<uint8_t> vram(ne, 0);
    std::vector<uint8_t> held(ne, 0);
    bool    have       = false;
    int     n_refused  = 0;
    uint64_t added = 0, dropped = 0;
    int64_t miss0 = 0, hit0 = 0;
    auto    next       = moe_clock::now();
    auto    last_log   = moe_clock::now() - std::chrono::seconds(3600);
    auto    last_hist  = moe_clock::now() - std::chrono::seconds(3600);
    while (!rl.stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (rl.pause.load() || moe_clock::now() < next) {
            continue;
        }
        next = moe_clock::now() + std::chrono::milliseconds((int64_t) (rl.period_s*1000.0));
        if (rl.have_snap.load(std::memory_order_acquire)) {
            // the engine's score follows ~33 decode steps; the lock changes slowly, so it is smoothed over several updates
            for (size_t i = 0; i < ne; ++i) {
                score[i] = have ? 0.8*score[i] + 0.2*rl.snap_ema[i] : rl.snap_ema[i];
            }
            vram = rl.snap_vram;
            have = true;
            rl.have_snap.store(false, std::memory_order_relaxed);
            rl.want_snap.store(true, std::memory_order_release);
        }
        if (!have) {
            continue;
        }
        llama_expert_lock_query q;
        q.n           = ne;
        q.score       = score.data();
        q.excluded    = vram.data();
        q.held        = held.data();
        q.cost        = cost.data();
        q.budget      = rl.budget;
        q.max_new     = rl.step;
        q.min_score   = rl.min_score;   // default 0.005: one use in about the last 60 decode steps
        q.keep_factor = 1.25;
        const std::vector<uint32_t> chosen = llama_expert_lock_choose(q);
        llama_page_runs want;
        want.reserve(chosen.size()*3);
        for (uint32_t i : chosen) {
            for (int k = 0; k < 3; ++k) {
                want.push_back(pages_of(i, k));
            }
        }
        llama_page_runs_normalize(want);
        const auto t0 = moe_clock::now();
        const bool ok = rl.locker->apply(want, [this]() { return rl.stop.load() || rl.pause.load(); });
        const double ms = moe_hybrid_us(t0)/1e3;
        added   += rl.locker->last_locked_pages()*page;
        dropped += rl.locker->last_unlocked_pages()*page;
        std::vector<uint8_t> now_held(ne, 0);
        int64_t n_held = 0;
        for (uint32_t i : chosen) {
            bool all = true;
            for (int k = 0; k < 3 && all; ++k) {
                const auto r = pages_of(i, k);
                all = llama_page_runs_covers(rl.locker->held(), r.first, r.second);
            }
            now_held[i] = all ? 1 : 0;
            n_held += all ? 1 : 0;
        }
        held.swap(now_held);
        for (size_t i = 0; i < ne; ++i) {
            rl.locked[i].store(held[i], std::memory_order_relaxed);
        }
        if (moe_clock::now() - last_hist >= std::chrono::seconds(30)) {
            // score histogram (diagnostic): how many experts are above each score, outside video memory and inside it
            last_hist = moe_clock::now();
            const double th[4] = { 0.005, 0.001, 0.0002, 0.00005 };
            int64_t c[4] = { 0, 0, 0, 0 }, cv = 0;
            for (size_t i = 0; i < ne; ++i) {
                if (vram[i] != 0) {
                    cv += score[i] >= 0.005 ? 1 : 0;
                    continue;
                }
                for (int b = 0; b < 4; ++b) {
                    c[b] += score[i] >= th[b] ? 1 : 0;
                }
            }
            LLAMA_LOG_WARN("moe_hybrid: ram-lock: score histogram, outside video memory: >=0.005 %lld, >=0.001 %lld, >=0.0002 %lld, >=0.00005 %lld experts; inside video memory >=0.005: %lld; min_score %.5f\n",
                           (long long) c[0], (long long) c[1], (long long) c[2], (long long) c[3], (long long) cv, rl.min_score);
        }
        const uint64_t bytes = llama_page_runs_count(rl.locker->held())*page;
        rl.n_experts.store(n_held);
        rl.bytes.store((int64_t) bytes);
        if ((added != 0 || dropped != 0 || rl.n_miss.load() != miss0) && moe_clock::now() - last_log >= std::chrono::seconds(30)) {
            const int64_t miss = rl.n_miss.load() - miss0;
            const int64_t hit  = rl.n_miss_locked.load() - hit0;
            LLAMA_LOG_WARN("moe_hybrid: ram-lock: %lld experts, %llu MiB locked; since the last line +%llu / -%llu MiB (last update %.0f ms); of %lld expert uses outside video memory %.1f%% found the expert locked\n",
                           (long long) n_held, (unsigned long long) (bytes >> 20), (unsigned long long) (added >> 20), (unsigned long long) (dropped >> 20), ms, (long long) miss, miss > 0 ? 100.0*hit/miss : 0.0);
            miss0 += miss;
            hit0  += hit;
            added = dropped = 0;
            last_log = moe_clock::now();
        }
        n_refused = ok ? 0 : n_refused + 1;
        if (!ok) {
            LLAMA_LOG_WARN("moe_hybrid: ram-lock: Windows refused a lock (%d in a row), %llu MiB stay locked\n", n_refused, (unsigned long long) (bytes >> 20));
        }
        if (n_refused >= 3) {
            LLAMA_LOG_WARN("moe_hybrid: ram-lock: switched off, everything is released\n");
            break;
        }
    }
    rl.locker->release_all();
    for (size_t i = 0; i < ne; ++i) {
        rl.locked[i].store(0, std::memory_order_relaxed);
    }
}

void moe_hybrid_engine::ram_lock_stop() {
    if (!rl.on) {
        return;
    }
    rl.stop.store(true);
    if (rl.th.joinable()) {
        rl.th.join();
    }
    const int64_t miss = rl.n_miss.load();
    LLAMA_LOG_INFO("moe_hybrid: ram-lock summary: %lld MiB (%lld experts) locked at the last update; of %lld expert uses outside video memory %.1f%% found the expert locked\n",
                   (long long) (rl.bytes.load() >> 20), (long long) rl.n_experts.load(), (long long) miss, miss > 0 ? 100.0*rl.n_miss_locked.load()/miss : 0.0);
    rl.locker.reset();
    rl.on = false;
    g_moe_hybrid_ram_lock_taken = false;
}

// Resize the VRAM cache between two decodes. The layer-streaming runner calls this right after prefill released its weight
// slots, so the decode phase can use that VRAM for a bigger cache. The caller guarantees that no hybrid graph is executing
// (host engine idle, nothing queued). The old cache is freed BEFORE the new one is allocated, so the two never coexist; the
// initial fill is the same frequency-ordered one init() does, and the publish sequence in `state` survives. Returns false
// and changes nothing when the request is invalid or the engine is not idle.
// ---- T-HX-12 stash (see the members in moe_hybrid_engine). The targets are the experts that the regrow will upload: per layer the best-scoring `target_slots` experts that are not resident now (the cache
// has been shrunk to its floor when the pass starts, so the floor residents are the ones that the regrow copies device to device). false when nothing can be stashed (the regrow then reads the mapping).
bool moe_hybrid_engine::stash_begin(int target_slots, int64_t cap_bytes) {
    stash_release();
    stash.reset();
    stash_free_ok.store(false);
    if (target_slots <= 0 || cap_bytes <= 0 || cuda == nullptr || swap_on) {
        return false;
    }
    static const bool regrow_async_env = moe_hybrid_env_int("LLAMA_MOE_HYBRID_REGROW_ASYNC", 0) != 0;
    if (regrow_async_env) {
        LLAMA_LOG_WARN("%s: moe_hybrid: no stash with LLAMA_MOE_HYBRID_REGROW_ASYNC=1 (the buffers could be freed while an asynchronous upload still reads them)\n", __func__);
        return false;
    }
    join_scan();
    stash.experts.assign((size_t) n_layer, {});
    stash.idx.assign((size_t) n_layer, std::vector<int16_t>((size_t) n_expert, -1));
    stash.unit.assign((size_t) n_layer, { 0, 0, 0 });
    stash.filled.assign((size_t) n_layer, 0);
    std::vector<int> order((size_t) n_expert);
    size_t total = 0;
    for (int l = 0; l < n_layer; ++l) {
        const ggml_tensor * src[3] = { h_up[l], h_gate[l], h_down[l] };
        auto & u = stash.unit[(size_t) l];
        for (int k = 0; k < 3; ++k) {
            u[(size_t) k] = src[k]->nb[2];
        }
        std::iota(order.begin(), order.end(), 0);
        const double * em = ema.data() + (size_t) l*n_expert;
        const double * tt = tie.data() + (size_t) l*n_expert;
        std::stable_sort(order.begin(), order.end(), [em, tt](int a, int b) { return em[a] + tt[a] > em[b] + tt[b]; });
        auto & ex = stash.experts[(size_t) l];
        for (int k = 0; k < target_slots && k < n_expert; ++k) {
            const int e = order[(size_t) k];
            if (map[(size_t) l*n_expert + e] < 0) {
                ex.push_back(e);
            }
        }
        total += ex.size()*(u[0] + u[1] + u[2]);
    }
    if (total == 0) {
        return false;
    }
    if ((int64_t) total > cap_bytes) {
        // keep the best experts of every layer: the same fraction from each, rounded down
        const double keep = (double) cap_bytes/(double) total;
        total = 0;
        for (int l = 0; l < n_layer; ++l) {
            auto & ex = stash.experts[(size_t) l];
            ex.resize((size_t) ((double) ex.size()*keep));
            const auto & u = stash.unit[(size_t) l];
            total += ex.size()*(u[0] + u[1] + u[2]);
        }
        if (total == 0) {
            return false;
        }
    }
    for (int l = 0; l < n_layer; ++l) {
        for (size_t i = 0; i < stash.experts[(size_t) l].size(); ++i) {
            stash.idx[(size_t) l][(size_t) stash.experts[(size_t) l][i]] = (int16_t) i;
        }
    }
    // One pinned buffer per layer (cudaHostAlloc), allocated inline. The allocation is the cost of this design on a machine whose RAM the model mapping has filled: 1.2 s for 8.2 GiB with free memory, 2.5-9 s
    // afterwards (rounds 88-90); the same bytes allocated on a background thread (round 91), lazily as pageable memory and pinned after the copy (round 92) or kept between passes (round 89) cost the pass or the
    // decode the same or more, so the plain form is kept (plan 12.6-12.10).
    stash.lbuf.assign((size_t) n_layer, nullptr);
    stash.lbase.assign((size_t) n_layer, nullptr);
    const auto t_alloc = moe_clock::now();
    for (int l = 0; l < n_layer; ++l) {
        const auto & u = stash.unit[(size_t) l];
        const size_t b = stash.experts[(size_t) l].size()*(u[0] + u[1] + u[2]);
        if (b == 0) {
            continue;
        }
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), b);
        if (buf == nullptr) {
            LLAMA_LOG_WARN("%s: moe_hybrid: the stash (%.1f MiB pinned for layer %d) could not be allocated: the regrow reads the mapping\n", __func__, (double) b/1048576.0, l);
            stash_release();
            stash.reset();
            return false;
        }
        stash.lbuf[(size_t) l]  = buf;
        stash.lbase[(size_t) l] = (char *) ggml_backend_buffer_get_base(buf);
    }
    stash.alloc_us.store((int64_t) moe_hybrid_us(t_alloc));
    stash.on = true;
    LLAMA_LOG_WARN("%s: moe_hybrid: stash of %.1f MiB pinned for the next regrow (%d experts per layer at most; allocated in %.1f s)\n", __func__, (double) total/1048576.0, target_slots, (double) stash.alloc_us.load()/1e6);
    return true;
}

void moe_hybrid_engine::stash_copy(int l, const char * const * srcs, const ggml_tensor * const * members, int n) {
    if (!stash.on || l < 0 || (size_t) l >= stash.filled.size() || stash.filled[(size_t) l]) {
        return;
    }
    const auto & u = stash.unit[(size_t) l];
    const auto & ex = stash.experts[(size_t) l];
    int seen = 0;
    for (int i = 0; i < n; ++i) {
        if (members[i] == nullptr || srcs[i] == nullptr) {
            continue;
        }
        const char * nm = ggml_get_name(members[i]);
        int k = -1;
        if (strstr(nm, "ffn_up_exps") != nullptr) {
            k = 0;
        } else if (strstr(nm, "ffn_gate_exps") != nullptr) {
            k = 1;
        } else if (strstr(nm, "ffn_down_exps") != nullptr) {
            k = 2;
        }
        if (k < 0) {
            continue;
        }
        if (members[i]->nb[2] != u[(size_t) k]) {
            LLAMA_LOG_WARN("%s: moe_hybrid: stash: layer %d member %s has a %zu-byte expert slice, the cache slot has %zu: the stash is dropped\n", __func__, l, nm, (size_t) members[i]->nb[2], u[(size_t) k]);
            stash.on = false;
            stash_free_ok.store(true, std::memory_order_release);       // nothing will read it: the next decode hook may free the buffers
            return;
        }
        seen |= 1 << k;
    }
    if (seen != 7) {
        return;     // a layer without the three banks (not a MoE layer of the engine): nothing to copy
    }
    for (size_t i = 0; i < ex.size(); ++i) {
        for (int m = 0; m < n; ++m) {
            if (members[m] == nullptr || srcs[m] == nullptr) {
                continue;
            }
            const char * nm = ggml_get_name(members[m]);
            const int k = strstr(nm, "ffn_up_exps") != nullptr ? 0 : strstr(nm, "ffn_gate_exps") != nullptr ? 1 : strstr(nm, "ffn_down_exps") != nullptr ? 2 : -1;
            if (k < 0) {
                continue;
            }
            // the layout of one expert in the stash is up | gate | down, the order queue_expert reads it in
            size_t off = i*(u[0] + u[1] + u[2]);
            for (int j = 0; j < k; ++j) {
                off += u[(size_t) j];
            }
            memcpy(stash.lbase[(size_t) l] + off, srcs[m] + (size_t) ex[i]*u[(size_t) k], u[(size_t) k]);
        }
    }
    stash.n_copied.fetch_add((int64_t) ex.size(), std::memory_order_relaxed);
    stash.filled[(size_t) l] = 1;
}

void moe_hybrid_engine::stash_release() {
    for (auto & b : stash.lbuf) {
        if (b != nullptr) {
            ggml_backend_buffer_free(b);
            b = nullptr;
        }
    }
    stash.lbuf.clear();
    stash.lbase.clear();
    stash.on = false;
    stash_free_ok.store(false);
}

bool moe_hybrid_engine::resize(int new_slots, bool async_fill) {
    const bool slack = up_slack();     // T-POOL-03: units that a window left mapped
    if (new_slots == n_slot && !slack) {
        return true;
    }
    if (new_slots < 1 || new_slots > n_expert || freq_.empty() || (!cache_ready() && !released)) {
        return false;
    }
    if (cache_hold.load()) {
        LLAMA_LOG_WARN("%s: moe_hybrid: cache resize %d -> %d slots per layer refused: a layer-major pass copies experts from the cache\n", __func__, n_slot, new_slots);
        return false;
    }
    if (up_on && !up_fits(up_units_at(new_slots, up_region_lo))) {
        LLAMA_LOG_WARN("%s: moe_hybrid: cache resize to %d slots per layer refused: it does not fit the address range of the expert pool\n", __func__, new_slots);
        return false;
    }
    const auto t0 = moe_clock::now();
    // H104: (S) a shrink keeps the best of the experts that are on the device and uploads nothing; (G) the uploads of a regrow after a layer-major pass are queued as one batch and published
    // through `pending` when their copy has completed (until then those experts are misses, computed on the host)
    const int         old_n_slot       = n_slot;
    static const bool shrink_keep_env  = moe_hybrid_env_int("LLAMA_MOE_HYBRID_SHRINK_KEEP_ONLY", 0) != 0;
    const bool        shrink_keep_only = shrink_keep_env || keep_next_shrink;
    static const bool regrow_async_on  = moe_hybrid_env_int("LLAMA_MOE_HYBRID_REGROW_ASYNC", 0) != 0;
    const bool        async            = async_fill && regrow_async_on && new_slots > old_n_slot;
    std::vector<moe_hybrid_promo> async_pend;
    if (!resize_prepare()) {
        return false;
    }
    released = false;
    if (up_on) {
        // compacting after a window (same size or smaller) keeps what is on the device
        const bool keep_only = slack ? new_slots <= old_n_slot || keep_next_grow : (shrink_keep_only && new_slots < old_n_slot) || (keep_next_grow && new_slots > old_n_slot);
        return resize_upool(new_slots, async, old_n_slot, keep_only, t0);
    }

    // The old cache stays on the device until its content has moved: a slot that the new policy keeps and that was published (its upload had finished) is copied device to device, the others
    // are uploaded from the host. Layer by layer, so the peak VRAM is the old cache plus one layer; LLAMA_MOE_HYBRID_RESIZE_KEEP=0 re-uploads everything, as before G43.
    static const bool keep_on_device = moe_hybrid_env_int("LLAMA_MOE_HYBRID_RESIZE_KEEP", 1) != 0;
    const std::vector<int32_t>          old_map   = map;
    const std::vector<int>              old_slots = slots_l;
    const std::vector<ggml_tensor *>    old_up = c_up, old_gate = c_gate, old_down = c_down;
    std::vector<ggml_context *>         old_ctxs = std::move(cache_ctxs);
    std::vector<ggml_backend_buffer_t>  old_bufs = std::move(cache_bufs);
    cache_ctxs.assign(n_layer, nullptr);
    cache_bufs.assign(n_layer, nullptr);
    n_slot = new_slots;
    moe_hybrid_publish_slots(n_slot);
    compute_split();

    // policy state and initial fill, exactly as init() does for the new slot count. With keep_stats (the server, G31j/G31q) the popularity statistics (ema, last_sel) are KEPT and the refill takes the experts with the
    // highest policy score, so a shrink keeps the experts the engine found hot; without it (the runner) the statistics are reset and the order is the frequency table's, as recorded
    const bool   keep_stats = g_moe_hybrid_keep_stats.load();
    const size_t ne = (size_t) n_layer*n_expert;
    map.assign(ne, -1);
    slot_of.assign(ne, -1);
    slot_expert.assign(slot_off[(size_t) n_layer], -1);
    if (!keep_stats) {
        last_sel.assign(recency ? ne : 0, 0);
        ema.assign(ne, 0.0);
    }
    pending.clear();
    pairs.clear();
    dma_dst.clear();
    dma_src.clear();
    dma_size.clear();
    dn_src.clear();
    dn_size.clear();
    dn_early = false;
    int64_t n_d2d = 0, n_h2d = 0;
    al_us_ctx = al_us_buf = al_us_clr = 0.0;
    double  us_alloc = 0.0, us_d2d = 0.0, us_free = 0.0;   // diagnostics: where the layer loop spends its time
    std::vector<int> order(n_expert);
    std::vector<void *>       cp_dst;
    std::vector<const void *> cp_src;
    std::vector<size_t>       cp_size;
    std::vector<std::pair<int, int>> cp_es;   // (expert, new slot) of the device copies, to upload them instead when the copies cannot be queued
    for (int il = 0; il < n_layer; ++il) {
        std::iota(order.begin(), order.end(), 0);
        if (keep_stats) {
            const double * em = ema.data() + (size_t) il*n_expert;
            const double * tt = tie.data() + (size_t) il*n_expert;
            std::stable_sort(order.begin(), order.end(), [em, tt](int a, int b) { return em[a] + tt[a] > em[b] + tt[b]; });
        } else {
            const int64_t * fl = freq_.data() + (size_t) il*n_expert;
            std::stable_sort(order.begin(), order.end(), [fl](int a, int b) { return fl[a] > fl[b]; });
        }
        bool have_old = keep_on_device && old_bufs[(size_t) il] != nullptr;
        ggml_tensor * t[3];
        const auto t_al0 = moe_clock::now();
        const bool alloc_first = alloc_cache_layer(il, cache_ctxs[(size_t) il], cache_bufs[(size_t) il], t);
        us_alloc += moe_hybrid_us(t_al0);
        if (!alloc_first) {
            // no room for one more layer next to the old cache: give the old layer up (its slots are uploaded from the host)
            if (old_bufs[(size_t) il] != nullptr) {
                ggml_backend_cuda_aux_synchronize(cuda);
                const ggml_tensor * oo[3] = { old_up[(size_t) il], old_gate[(size_t) il], old_down[(size_t) il] };
                swap_keep_old(il, oo, old_map, old_slots[(size_t) il], [](int) { return true; });   // swap: every expert of the old layer goes into the pool first
                ggml_backend_buffer_free(old_bufs[(size_t) il]);
                ggml_free(old_ctxs[(size_t) il]);
                old_bufs[(size_t) il] = nullptr;
                old_ctxs[(size_t) il] = nullptr;
                have_old = false;
            }
            if (!alloc_cache_layer(il, cache_ctxs[(size_t) il], cache_bufs[(size_t) il], t)) {
                GGML_ABORT("moe_hybrid: VRAM cache allocation failed (%d slots per layer)", n_slot);
            }
        }
        c_up[il]   = t[0];
        c_gate[il] = t[1];
        c_down[il] = t[2];
        const ggml_tensor * o[3] = { old_up[(size_t) il], old_gate[(size_t) il], old_down[(size_t) il] };
        cp_dst.clear();
        cp_src.clear();
        cp_size.clear();
        cp_es.clear();
        if (have_old && ((shrink_keep_only && new_slots < old_n_slot) || (keep_next_grow && new_slots > old_n_slot))) {
            // the experts on the device first (in score order), the rest after them: the first slots_l entries are then device copies whenever the old cache had enough of them
            std::vector<int> res, rest;
            for (int k = 0; k < n_expert; ++k) {
                const int e  = order[k];
                const int os = old_map[(size_t) il*n_expert + e];
                ((os >= 0 && os < old_slots[(size_t) il]) ? res : rest).push_back(e);
            }
            res.insert(res.end(), rest.begin(), rest.end());
            order.swap(res);
        }
        if (swap_on && old_bufs[(size_t) il] != nullptr) {
            // swap: an expert of the old layer that is not copied device to device into the new one (a shrink's evictions; all of them without RESIZE_KEEP) goes into the pool
            // before the old layer is freed, so the pool keeps every expert that is not on the card and an expert uploaded again finds its bytes there
            std::vector<char> stays((size_t) n_expert, 0);
            if (have_old) {
                for (int s = 0; s < slots_l[(size_t) il]; ++s) {
                    stays[(size_t) order[s]] = 1;
                }
            }
            swap_keep_old(il, o, old_map, old_slots[(size_t) il], [&stays](int e) { return stays[(size_t) e] == 0; });
        }
        for (int s = 0; s < slots_l[(size_t) il]; ++s) {
            const int e = order[s];
            const int os = have_old ? old_map[(size_t) il*n_expert + e] : -1;
            const bool on_device = os >= 0 && os < old_slots[(size_t) il];
            if (!on_device && async) {
                async_pend.push_back({ il, e, s });
            } else {
                map[(size_t) il*n_expert + e] = s;
            }
            slot_of[(size_t) il*n_expert + e] = s;
            slot_expert[slot_off[(size_t) il] + s] = e;
            if (on_device) {
                for (int k = 0; k < 3; ++k) {
                    cp_dst.push_back((char *) t[k]->data + (size_t) s*t[k]->nb[2]);
                    cp_src.push_back((const char *) o[k]->data + (size_t) os*o[k]->nb[2]);
                    cp_size.push_back(t[k]->nb[2]);
                }
                cp_es.emplace_back(e, s);
                n_d2d++;
            } else {
                queue_expert(il, e, s);
                n_h2d++;
            }
        }
        const auto t_dd0 = moe_clock::now();
        const bool d2d_failed = !cp_dst.empty() && !ggml_backend_cuda_copy_d2d_aux(cuda, cp_dst.data(), cp_src.data(), cp_size.data(), cp_dst.size());
        us_d2d += moe_hybrid_us(t_dd0);
        if (d2d_failed) {
            if (swap_on) {
                // the kept experts are uploaded from the host instead: put them into the pool first (they are not there while they were on the card)
                std::vector<std::pair<int, int>> kes;
                for (const auto & es : cp_es) {
                    kes.emplace_back(es.first, old_map[(size_t) il*n_expert + es.first]);
                }
                swap_keep(il, o, kes);
            }
            for (const auto & es : cp_es) {
                queue_expert(il, es.first, es.second);
                n_h2d++;
                n_d2d--;
            }
        }
        if (!async) {
            submit_dma();
        }
        if (old_bufs[(size_t) il] != nullptr) {
            const auto t_fr0 = moe_clock::now();
            ggml_backend_cuda_aux_synchronize(cuda);   // the copies out of the old layer have finished
            ggml_backend_buffer_free(old_bufs[(size_t) il]);
            ggml_free(old_ctxs[(size_t) il]);
            old_bufs[(size_t) il] = nullptr;
            old_ctxs[(size_t) il] = nullptr;
            us_free += moe_hybrid_us(t_fr0);
        }
    }
    const auto t_loop_end = moe_clock::now();
    ggml_backend_cuda_aux_synchronize(cuda);
    if (!async) {
        pool_release_pins();
        swap_drop_resident();
    }
    if (stash.on) {
        stash.regrown = true;
        if (!async || async_pend.empty()) {
            stash.on = false;
            stash_free_ok.store(true, std::memory_order_release);
        }
    }
    const double us_loop = moe_hybrid_us(t0), us_sync = moe_hybrid_us(t_loop_end);
    if (async) {
        resize_submit_async(std::move(async_pend));
    }
    info_cache_bytes.store(cache_total_bytes());
    refresh_pfmap();
    info_n_slot.store(n_slot);
    static const bool resize_diag = getenv("LLAMA_LM_LOG") != nullptr;   // the server drops the INFO lines of the library
    llama_log_internal(resize_diag ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO, "%s: moe_hybrid: cache resized to %d slots x %d layers (%.1f MiB VRAM) in %.1f ms (%lld slots kept on the device, %lld uploaded from the host%s; loop %.0f ms = alloc %.0f (context %.0f, device buffer %.0f, zero slot %.0f) + d2d queue %.0f + sync/free %.0f, final sync %.0f ms)\n", __func__,
                       n_slot, n_layer, cache_total_bytes()/1048576.0, moe_hybrid_us(t0)/1e3, (long long) n_d2d, (long long) n_h2d, async ? ", queued: published when copied" : "",
                       us_loop/1e3, us_alloc/1e3, al_us_ctx/1e3, al_us_buf/1e3, al_us_clr/1e3, us_d2d/1e3, us_free/1e3, us_sync/1e3);

    resize_verify();
    return true;
}

// G31n: promotion copies of the last decoded token may still be queued (state 1): they target slots that the resize is about to reuse or free, drop them; wait (<= 100 ms) for a submission in progress (2, 3)
bool moe_hybrid_engine::resize_settle() {
    const auto tw = moe_clock::now();
    for (int st = dma_state.load(std::memory_order_acquire); st != 0; st = dma_state.load(std::memory_order_acquire)) {
        int queued = 1;
        if (st == 1 && dma_state.compare_exchange_strong(queued, 2, std::memory_order_acquire)) {
            if (!sw_pairs.empty()) {
                // swap: the pairs are given up (their candidates stay uploads that never happened), but the victims' copy-backs have landed in the spare batch once the stream is
                // synchronized: the victims go into the pool (map already says they are not on the card), else a later use reads them from the model file
                ggml_backend_cuda_copyback_synchronize(cuda);
                const auto tk = moe_clock::now();
                for (size_t i = 0; i < sw_pairs.size(); ++i) {
                    const void * back[3] = { sw_dst[3*i], sw_dst[3*i + 1], sw_dst[3*i + 2] };
                    swap_keep_put(sw_pairs[i].l, sw_pairs[i].victim, back);
                }
                sw_keep_us += moe_hybrid_us(tk);
                sw_discarded += (int64_t) sw_pairs.size();
                sw_pairs.clear();
            }
            dma_dst.clear();
            dma_src.clear();
            dma_size.clear();
            dn_src.clear();
            dn_size.clear();
            dn_early = false;
            submit_dma1();   // tier 1 does not change with the main cache: its queued copies still go out
            dma_state.store(0, std::memory_order_release);
            break;
        }
        // a regrow's batch takes ~140 ms to submit. A swap batch pins its candidates and may read each from the SSD: it is bounded (one spare batch), so it is waited for up to 30 s
        // (refusing the resize would decline a layer-major pass or a KV commit for a batch that is about to finish), with a warning once it took longer than 1 s
        const double waited_us = moe_hybrid_us(tw);
        if (swap_on && waited_us > 1000000.0 && !sw_slow_warned) {
            sw_slow_warned = true;
            LLAMA_LOG_WARN("%s: moe_hybrid: expert swap: a resize waits for a swap batch that has taken more than 1 s (its candidates are read from the model file)\n", __func__);
        }
        if (waited_us > (swap_on ? 30000000.0 : bulk_dma.load(std::memory_order_acquire) ? 1000000.0 : 100000.0)) {
            return false;
        }
        MOE_HYBRID_PAUSE();
    }
    return true;
}

// the engine is brought to rest before the cache changes: queued promotions are dropped, submitted copies have landed, the helper thread is joined. False: a copy submission did not finish
// Not for the pooled cache, the swap pool, the second-GPU tier or while a stash is building: those keep their slots. The popularity statistics stay, so resize() brings back the hottest experts.
bool moe_hybrid_engine::release_cache() {
    if (released) {
        return true;
    }
    if (swap_on || g1_slots > 0 || stash.on || cache_hold.load() || cuda == nullptr || !cache_ready() || !g_moe_hybrid_keep_stats.load()) {
        return false;
    }
    const auto t0 = moe_clock::now();
    ggml_backend_synchronize(cuda);     // a graph of the ubatch before this one may still read the cache
    if (!resize_prepare()) {
        return false;
    }
    const int old_n_slot = n_slot;
    if (up_on) {     // the pool unmaps every unit; only its zero regions and state stay
        released = resize_upool(0, false, old_n_slot, false, t0);
        return released;
    }
    for (int il = 0; il < n_layer; ++il) {
        ggml_backend_buffer_free(cache_bufs[(size_t) il]);
        ggml_free(cache_ctxs[(size_t) il]);
        cache_bufs[(size_t) il] = nullptr;
        cache_ctxs[(size_t) il] = nullptr;
        c_up[(size_t) il]       = nullptr;
        c_gate[(size_t) il]     = nullptr;
        c_down[(size_t) il]     = nullptr;
    }
    const size_t ne = (size_t) n_layer*n_expert;
    map.assign(ne, -1);
    slot_of.assign(ne, -1);
    slot_expert.clear();
    slots_l.assign((size_t) n_layer, 0);
    slot_off.assign((size_t) n_layer + 1, 0);
    n_slot = 0;
    pending.clear();
    pairs.clear();
    dma_dst.clear();
    dma_src.clear();
    dma_size.clear();
    dn_src.clear();
    dn_size.clear();
    dn_early = false;
    released = true;
    info_cache_bytes.store(cache_total_bytes());
    static const bool diag = getenv("LLAMA_LM_LOG") != nullptr;
    llama_log_internal(diag ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO, "%s: moe_hybrid: the expert cache (%d slots x %d layers) is released in %.1f ms\n", __func__, old_n_slot, n_layer, moe_hybrid_us(t0)/1e3);
    return true;
}

bool moe_hybrid_engine::resize_prepare() {
    if (!resize_settle()) {
        return false;
    }
    info_n_slot.store(0);
    ggml_backend_cuda_aux_synchronize(cuda);
    join_scan();
    scan_have = false;
    scan_out.clear();
    scan_have1 = false;
    scan_out1.clear();
    pairs1.clear();
    return true;
}

// T-POOL-03, docs/plans/unified-expert-pool-plan.md 2.4: frees the units below window_slots x n_expert for the slot window of a layer-major pass. The decode cache moves above them and keeps
// as many slots per layer (never more than it has) as leaves need_free_bytes of device memory free; the experts on the device stay there. False (nothing changed): not even min_slots does
bool moe_hybrid_engine::window_enter(int window_slots, int64_t need_free_bytes, int min_slots, bool to_min) {
    if (!up_on || upc.size() != 1 || cache_hold.load() || window_slots < 1 || window_slots > 8) {
        return false;
    }
    const int W = window_slots*n_expert;
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(cuda), &free_b, &total_b);
    const int64_t avail = (int64_t) free_b + cache_total_bytes() - need_free_bytes;
    const auto fits = [&](int s) {
        const std::vector<int> u = up_units_at(s, W);
        return up_fits(u) && up_bytes_for(u) <= avail;
    };
    const int floor_slots = std::max(1, std::min(min_slots, n_slot));
    int s = to_min ? floor_slots : n_slot;
    while (s > floor_slots && !fits(s)) {
        s--;
    }
    if (!fits(s)) {
        return false;
    }
    const auto t0 = moe_clock::now();
    const int old_n_slot = n_slot;
    if (!resize_prepare()) {
        return false;
    }
    up_window    = window_slots;
    up_region_lo = W;
    up_left.clear();     // the pass writes the window
    return resize_upool(s, false, old_n_slot, true, t0);
}

// the window becomes part of the decode cache again; its units stay mapped until the next resize (the regrow at the first small decode, or a KV commit that needs memory) uses or releases them
void moe_hybrid_engine::window_leave() {
    up_window    = 0;
    up_region_lo = 0;
}

// H104: the uploads of a regrow are submitted as one batch; on_token publishes them when its event has completed
void moe_hybrid_engine::resize_submit_async(std::vector<moe_hybrid_promo> && async_pend) {
    pending = std::move(async_pend);
    static const bool inline_submit = moe_hybrid_env_int("LLAMA_MOE_HYBRID_RESIZE_VERIFY", 0) != 0 || moe_hybrid_env_int("LLAMA_MOE_HYBRID_REGROW_INLINE", 0) != 0;
    if (inline_submit) {
        submit_dma();
        ggml_backend_cuda_event_record_aux(cuda, ev);
        ggml_backend_cuda_aux_flush(cuda);
    } else {
        // the batch (a few thousand regions: ~140 ms of submission) goes to the copy thread now; state 1 would leave it to the first host request of the next token, and a token without one
        // makes on_token submit it inline on the decoding thread (measured: 137-225 ms). on_token settles the state before it looks at the event.
        if (dma_thread_on) {
            bulk_dma.store(true, std::memory_order_release);
            dma_state.store(3, std::memory_order_release);
            { std::lock_guard<std::mutex> lk(dma_mtx); }   // order the notify after the waiter's predicate check
            dma_cv.notify_one();
        } else {
            dma_state.store(1, std::memory_order_release);
        }
    }
}

// LLAMA_MOE_HYBRID_RESIZE_VERIFY=1 (test): read every slot back and compare it with the host bank it stands for
void moe_hybrid_engine::resize_verify() {
    if (moe_hybrid_env_int("LLAMA_MOE_HYBRID_RESIZE_VERIFY", 0) == 0) {
        return;
    }
    ggml_backend_cuda_aux_synchronize(cuda);   // queued uploads (H104) have landed
    int64_t checked = 0, bad = 0;
    std::vector<char> buf;
    for (int il = 0; il < n_layer; ++il) {
        const ggml_tensor * dst[3] = { c_up[il], c_gate[il], c_down[il] };
        const ggml_tensor * src[3] = { h_up[il], h_gate[il], h_down[il] };
        for (int s = 0; s < slots_l[(size_t) il]; ++s) {
            const int e = slot_expert[slot_off[(size_t) il] + s];
            if (e < 0) {
                continue;
            }
            for (int k = 0; k < 3; ++k) {
                buf.resize(src[k]->nb[2]);
                ggml_backend_tensor_get(dst[k], buf.data(), (size_t) (slot_ptr(il, k, s) - (char *) dst[k]->data), src[k]->nb[2]);
                bad += memcmp(buf.data(), (const char *) src[k]->data + (size_t) e*src[k]->nb[2], src[k]->nb[2]) != 0;
            }
            checked++;
        }
    }
    LLAMA_LOG_WARN("%s: moe_hybrid: resize verify: %lld slots read back, %lld banks differ from the host\n", __func__, (long long) checked, (long long) bad);
}

// --hybrid-moe-pool: the pool, its zero units and the cache of the first slot count (the experts are copied in by init())
void moe_hybrid_engine::up_init() {
    if (const char * v = getenv("LLAMA_MOE_HYBRID_G1_SLOTS"); v != nullptr && *v != '\0' && strcmp(v, "0") != 0) {
        GGML_ABORT("moe_hybrid: --hybrid-moe-pool does not work with a second expert tier (LLAMA_MOE_HYBRID_G1_SLOTS)");
    }
    for (const char * name : { "LLAMA_HYBRID_STASH", "LLAMA_HYBRID_MANIFEST" }) {
        if (const char * v = getenv(name); v != nullptr && atoi(v) != 0) {
            GGML_ABORT("moe_hybrid: --hybrid-moe-pool does not work with %s", name);
        }
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(cuda);
    // classes: the layers whose expert slices have the same types and sizes share one set of arrays
    upc.clear();
    upc_of.assign((size_t) n_layer, -1);
    std::vector<std::vector<const ggml_tensor *>> key;
    for (int il = 0; il < n_layer; ++il) {
        const std::vector<const ggml_tensor *> t = { h_up[(size_t) il], h_gate[(size_t) il], h_down[(size_t) il] };
        for (int k = 0; k < 3; ++k) {
            if (t[(size_t) k]->ne[2] != n_expert) {
                GGML_ABORT("moe_hybrid: --hybrid-moe-pool: %s has %lld experts, the model %d", t[(size_t) k]->name, (long long) t[(size_t) k]->ne[2], n_expert);
            }
        }
        size_t ci = 0;
        for (; ci < key.size(); ++ci) {
            bool same = true;
            for (int k = 0; k < 3; ++k) {
                const ggml_tensor * a = key[ci][(size_t) k];
                const ggml_tensor * b = t[(size_t) k];
                same = same && a->type == b->type && a->ne[0] == b->ne[0] && a->ne[1] == b->ne[1] && a->nb[2] == b->nb[2];
            }
            if (same) {
                break;
            }
        }
        if (ci == key.size()) {
            key.push_back(t);
            upc.emplace_back();
            for (int k = 0; k < 3; ++k) {
                if (!ggml_backend_cuda_pool_mmid_ok(buft, t[(size_t) k]->type, GGML_MOE_HYBRID_MAX_WIDTH)) {
                    GGML_ABORT("moe_hybrid: --hybrid-moe-pool: this device would run %s expert matmuls of %d tokens on a kernel whose cost grows with the pool size", ggml_type_name(t[(size_t) k]->type),
                               GGML_MOE_HYBRID_MAX_WIDTH);
                }
                upc.back().ub[k] = t[(size_t) k]->nb[2];
            }
        }
        upc_of[(size_t) il] = (int) ci;
        upc[ci].layers.push_back(il);
    }
    up_handle = (size_t) std::max(2, moe_hybrid_env_int("LLAMA_MOE_HYBRID_UPOOL_HANDLE_MIB", 16))*1048576;     // 16: T-POOL-00 probe, 27 ms per GiB released and mapped again; a zero region costs one handle per array
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(cuda), &free_b, &total_b);
    // the reserved address ranges cost nothing: every expert of the class (as far as the device could ever hold) and its zero unit; with one class also a prefill window of up to 8 banks below
    for (up_class_t & c : upc) {
        const size_t  unit      = c.ub[0] + c.ub[1] + c.ub[2];
        const int64_t max_cache = std::min<int64_t>((int64_t) c.layers.size()*n_expert, (int64_t) (total_b/unit) + 1);
        c.cap = (int) (max_cache + (upc.size() == 1 ? 8*(int64_t) n_expert : 0) + 1);
        // a few more units of (free) address range, so that the zero unit and its guard lie in one handle in all three arrays: the zero region then maps one handle per array, not two
        for (int g = 0; g < 4*n_expert; ++g) {
            bool one = true;
            for (int k = 0; k < 3; ++k) {
                one = one && (size_t) (c.cap + g - 1)*c.ub[k]/up_handle == ((size_t) (c.cap + g)*c.ub[k] + UP_GUARD - 1)/up_handle;
            }
            if (one) {
                c.cap += g;
                break;
            }
        }
    }
    ggml_init_params ip = { ggml_tensor_overhead()*3*upc.size(), nullptr, true };
    up_ctx = ggml_init(ip);
    if (up_ctx == nullptr) {
        GGML_ABORT("moe_hybrid: cache context allocation failed");
    }
    static const char * names[3] = { "up", "gate", "down" };
    double  reserved = 0.0;
    int64_t n_cap    = 0;
    for (size_t ci = 0; ci < upc.size(); ++ci) {
        up_class_t & c = upc[ci];
        for (int k = 0; k < 3; ++k) {
            const ggml_tensor * t0 = key[ci][(size_t) k];
            c.t[k] = ggml_new_tensor_3d(up_ctx, t0->type, t0->ne[0], t0->ne[1], c.cap);
            GGML_ASSERT(c.t[k]->nb[1] == t0->nb[1] && c.t[k]->nb[2] == c.ub[k]);
            if (upc.size() == 1) {
                ggml_format_name(c.t[k], "moe_hybrid.pool.%s", names[k]);
            } else {
                ggml_format_name(c.t[k], "moe_hybrid.pool%d.%s", (int) ci, names[k]);
            }
            const size_t res = ((size_t) c.cap*c.ub[k] + UP_GUARD + up_handle - 1)/up_handle*up_handle;
            c.buf[k] = ggml_backend_cuda_pool_buffer_new(buft, res, up_handle);
            if (c.buf[k] == nullptr) {
                GGML_ABORT("moe_hybrid: --hybrid-moe-pool: cannot reserve the expert pool (%.1f MiB, handles of %zu MiB)", res/1048576.0, up_handle/1048576);
            }
            ggml_backend_buffer_set_usage(c.buf[k], GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            if (ggml_backend_tensor_alloc(c.buf[k], c.t[k], ggml_backend_buffer_get_base(c.buf[k])) != GGML_STATUS_SUCCESS) {
                GGML_ABORT("moe_hybrid: --hybrid-moe-pool: cannot place the pool tensor");
            }
            reserved += (double) up_reserved(c, k);
        }
        // the zero region: mapped and cleared once, never released
        for (int k = 0; k < 3; ++k) {
            const size_t zb = up_zero_begin(c, k), n = up_reserved(c, k) - zb;
            if (!ggml_backend_cuda_pool_buffer_commit(c.buf[k], zb, n) || !ggml_backend_cuda_pool_buffer_clear(c.buf[k], zb, n)) {
                GGML_ABORT("moe_hybrid: --hybrid-moe-pool: cannot map the zero unit");
            }
        }
        n_cap += c.cap;
        if (upc.size() > 1) {
            LLAMA_LOG_WARN("%s: moe_hybrid: expert pool class %zu: %zu layers, %d units of %.3f MiB (%s/%s/%s)\n", __func__, ci, c.layers.size(), c.cap, (c.ub[0] + c.ub[1] + c.ub[2])/1048576.0,
                           ggml_type_name(c.t[0]->type), ggml_type_name(c.t[1]->type), ggml_type_name(c.t[2]->type));
        }
    }
    up_region_lo = 0;
    const std::vector<int> need = up_units_for(slots_l, 0);
    for (size_t ci = 0; ci < upc.size(); ++ci) {
        upc[ci].units = need[ci];
    }
    if (!up_fits(need) || !up_commit(need)) {
        GGML_ABORT("moe_hybrid: VRAM cache allocation failed (%d slots per layer)", n_slot);
    }
    unit_of.assign(slot_off[(size_t) n_layer], -1);
    std::vector<int> next(upc.size(), 0);
    for (int il = 0; il < n_layer; ++il) {
        const size_t ci = (size_t) upc_of[(size_t) il];
        for (int s = 0; s < slots_l[(size_t) il]; ++s) {
            unit_of[slot_off[(size_t) il] + (size_t) s] = next[ci]++;
        }
        c_up[il]   = upc[ci].t[0];
        c_gate[il] = upc[ci].t[1];
        c_down[il] = upc[ci].t[2];
    }
    LLAMA_LOG_WARN("%s: moe_hybrid: unified expert pool: %zu class%s, %lld units (%.1f MiB of address space reserved, handles of %zu MiB); %d slots x %d layers in use (%.1f MiB)\n", __func__,
                   upc.size(), upc.size() == 1 ? "" : "es", (long long) n_cap, reserved/1048576.0, up_handle/1048576, n_slot, n_layer, cache_total_bytes()/1048576.0);
}

// the resize of the pool (resize() has settled the queued copies and synchronized the auxiliary stream): the policy chooses the experts exactly as for the per-layer cache; a kept expert stays in its
// unit when that unit is still part of the cache and moves device to device otherwise, the others are uploaded; the units above the new top are unmapped
bool moe_hybrid_engine::resize_upool(int new_slots, bool async, int old_n_slot, bool keep_only, std::chrono::steady_clock::time_point t0) {
    static const bool keep_on_device = moe_hybrid_env_int("LLAMA_MOE_HYBRID_RESIZE_KEEP", 1) != 0;
    ggml_backend_synchronize(cuda);   // no graph is in flight: units may be rewritten and unmapped
    const double us_settle = moe_hybrid_us(t0);
    const std::vector<int32_t> old_map   = map;
    const std::vector<int>     old_slots = slots_l;
    const std::vector<size_t>  old_off   = slot_off;
    const std::vector<int32_t> old_unit  = unit_of;
    std::vector<int>           old_units(upc.size());
    for (size_t ci = 0; ci < upc.size(); ++ci) {
        old_units[ci] = upc[ci].units;
    }
    n_slot = new_slots;
    moe_hybrid_publish_slots(n_slot);     // window_enter() comes here without llama_moe_hybrid_resize_impl()
    compute_split();
    const bool   keep_stats = g_moe_hybrid_keep_stats.load();
    const size_t ne = (size_t) n_layer*n_expert;
    map.assign(ne, -1);
    slot_of.assign(ne, -1);
    slot_expert.assign(slot_off[(size_t) n_layer], -1);
    if (!keep_stats) {
        last_sel.assign(recency ? ne : 0, 0);
        ema.assign(ne, 0.0);
    }
    pending.clear();
    pairs.clear();
    dma_dst.clear();
    dma_src.clear();
    dma_size.clear();
    dn_src.clear();
    dn_size.clear();
    dn_early = false;

    const int              total = (int) slot_off[(size_t) n_layer];
    const int              lo    = up_region_lo;                      // nonzero only with one class (a prefill window)
    const std::vector<int> hi    = up_units_for(slots_l, lo);         // per class
    GGML_ASSERT(up_fits(hi));
    unit_of.assign((size_t) total, -1);
    // T-POOL-04: banks that the last pass left whole in its window slots
    std::vector<int> left_slot((size_t) n_layer, -1);
    for (size_t ws = 0; keep_on_device && upc.size() == 1 && ws < up_left.size(); ++ws) {
        if (up_left[ws] >= 0 && up_left[ws] < n_layer && ((int64_t) ws + 1)*n_expert <= (int64_t) upc[0].cap - 1) {
            left_slot[(size_t) up_left[ws]] = (int) ws;
        }
    }
    int64_t n_claimed = 0;
    struct pick_t { int l, e, s, old_u; };
    std::vector<pick_t>  picks;
    std::vector<std::vector<uint8_t>> taken(upc.size());
    for (size_t ci = 0; ci < upc.size(); ++ci) {
        taken[ci].assign((size_t) upc[ci].cap, 0);
    }
    picks.reserve((size_t) total);
    std::vector<int> order(n_expert);
    for (int il = 0; il < n_layer; ++il) {
        const size_t cl = (size_t) upc_of[(size_t) il];
        std::iota(order.begin(), order.end(), 0);
        if (keep_stats) {
            const double * em = ema.data() + (size_t) il*n_expert;
            const double * tt = tie.data() + (size_t) il*n_expert;
            std::stable_sort(order.begin(), order.end(), [em, tt](int a, int b) { return em[a] + tt[a] > em[b] + tt[b]; });
        } else {
            const int64_t * fl = freq_.data() + (size_t) il*n_expert;
            std::stable_sort(order.begin(), order.end(), [fl](int a, int b) { return fl[a] > fl[b]; });
        }
        if (keep_only && keep_on_device) {
            std::vector<int> res, rest;
            for (int k = 0; k < n_expert; ++k) {
                const int e  = order[k];
                const int os = old_map[(size_t) il*n_expert + e];
                ((os >= 0 && os < old_slots[(size_t) il]) ? res : rest).push_back(e);
            }
            res.insert(res.end(), rest.begin(), rest.end());
            order.swap(res);
        }
        for (int s = 0; s < slots_l[(size_t) il]; ++s) {
            const int e  = order[s];
            const int os = keep_on_device ? old_map[(size_t) il*n_expert + e] : -1;
            int       ou = os >= 0 && os < old_slots[(size_t) il] ? old_unit[old_off[(size_t) il] + (size_t) os] : -1;
            if (ou < 0 && left_slot[(size_t) il] >= 0) {
                ou = left_slot[(size_t) il]*n_expert + e;     // the pass's window still holds it
                n_claimed++;
            }
            slot_of[(size_t) il*n_expert + e] = s;
            slot_expert[slot_off[(size_t) il] + s] = e;
            if (ou >= lo && ou < hi[cl]) {
                GGML_ASSERT(!taken[cl][(size_t) ou]);
                unit_of[slot_off[(size_t) il] + s] = ou;
                taken[cl][(size_t) ou] = 1;
            }
            picks.push_back({ il, e, s, ou });
        }
    }
    up_left.clear();     // the units may be rewritten from here on
    std::vector<int> next(upc.size(), lo);
    for (const pick_t & p : picks) {
        int32_t & u = unit_of[slot_off[(size_t) p.l] + (size_t) p.s];
        if (u < 0) {
            const size_t cl = (size_t) upc_of[(size_t) p.l];
            while (taken[cl][(size_t) next[cl]]) {
                next[cl]++;
            }
            GGML_ASSERT(next[cl] < hi[cl]);
            u = next[cl];
            taken[cl][(size_t) next[cl]] = 1;
        }
    }

    const auto t_c0 = moe_clock::now();
    bool    grows = false, shrinks = false;
    int64_t n_old = 0, n_new = 0;
    for (size_t ci = 0; ci < upc.size(); ++ci) {
        grows        = grows || hi[ci] > old_units[ci];
        shrinks      = shrinks || hi[ci] < old_units[ci];
        n_old       += old_units[ci];
        n_new       += hi[ci];
        upc[ci].units = hi[ci];
    }
    if (grows && !up_commit(hi)) {
        GGML_ABORT("moe_hybrid: expert pool: mapping %lld units failed (out of device memory)", (long long) n_new);
    }
    const double us_commit = moe_hybrid_us(t_c0);

    // moves (per class: sources lie outside [lo, hi), destinations inside it, so the two never overlap) and uploads
    std::vector<void *>       cp_dst;
    std::vector<const void *> cp_src;
    std::vector<size_t>       cp_size;
    std::vector<const pick_t *>  moved;
    std::vector<moe_hybrid_promo> async_pend;
    int64_t n_kept = 0, n_h2d = 0;
    for (const pick_t & p : picks) {
        const int  nu = unit_of[slot_off[(size_t) p.l] + (size_t) p.s];
        const bool on_device = p.old_u >= 0;
        if (!on_device && async) {
            async_pend.push_back({ p.l, p.e, p.s });
        } else {
            map[(size_t) p.l*n_expert + p.e] = p.s;
        }
        if (!on_device) {
            queue_expert(p.l, p.e, p.s);
            n_h2d++;
        } else if (p.old_u != nu) {
            const up_class_t & c = up_cls(p.l);
            for (int k = 0; k < 3; ++k) {
                cp_dst.push_back((char *) c.t[k]->data + (size_t) nu*c.ub[k]);
                cp_src.push_back((const char *) c.t[k]->data + (size_t) p.old_u*c.ub[k]);
                cp_size.push_back(c.ub[k]);
            }
            moved.push_back(&p);
        } else {
            n_kept++;
        }
    }
    const auto t_m0 = moe_clock::now();
    int64_t n_moved = (int64_t) moved.size();
    if (!cp_dst.empty() && !ggml_backend_cuda_copy_d2d_aux(cuda, cp_dst.data(), cp_src.data(), cp_size.data(), cp_dst.size())) {
        for (const pick_t * p : moved) {
            if (async) {
                map[(size_t) p->l*n_expert + p->e] = -1;     // published only when its upload has landed
                async_pend.push_back({ p->l, p->e, p->s });
            }
            queue_expert(p->l, p->e, p->s);
        }
        n_h2d += n_moved;
        n_moved = 0;
    }
    if (!async) {
        submit_dma();
    }
    ggml_backend_cuda_aux_synchronize(cuda);   // the moves out of the units above the new top (and the uploads, unless queued for later) have finished
    if (!async) {
        pool_release_pins();
    }
    const double us_move = moe_hybrid_us(t_m0);
    const auto t_r0 = moe_clock::now();
    const int64_t released = shrinks ? up_release_above(hi) : 0;
    const double us_release = moe_hybrid_us(t_r0);
    if (async) {
        resize_submit_async(std::move(async_pend));
    }
    info_cache_bytes.store(cache_total_bytes());
    refresh_pfmap();
    info_n_slot.store(n_slot);
    static const bool resize_diag = getenv("LLAMA_LM_LOG") != nullptr;
    llama_log_internal(resize_diag ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO, "%s: moe_hybrid: cache resized to %d slots x %d layers from unit %d (pool units %lld -> %lld, %.1f MiB VRAM, %.1f MiB unmapped) in %.1f ms "
                       "(%lld kept in place, %lld moved on the device, %lld uploaded from the host%s, %lld of those kept or moved taken from the window banks; settle %.1f, map %.1f, move %.1f, unmap %.1f ms)\n", __func__,
                       n_slot, n_layer, up_region_lo, (long long) n_old, (long long) n_new, cache_total_bytes()/1048576.0, released/1048576.0, moe_hybrid_us(t0)/1e3, (long long) n_kept, (long long) n_moved, (long long) n_h2d,
                       async ? ", queued: published when copied" : "", (long long) n_claimed, us_settle/1e3, us_commit/1e3, us_move/1e3, us_release/1e3);
    resize_verify();
    return true;
}

std::string moe_hybrid_engine::build_host_graph(moe_hybrid_host_graph & hg, int l, int m) {
    ggml_init_params ip = { ggml_tensor_overhead()*64 + ggml_graph_overhead_custom(64, false), nullptr, true };
    hg.ctx = ggml_init(ip);
    if (hg.ctx == nullptr) {
        return "graph context allocation failed";
    }
    ggml_context * ctx = hg.ctx;
    hg.x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
    hg.ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, m, 1);
    hg.w   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, m, 1);
    ggml_set_input(hg.x);
    ggml_set_input(hg.ids);
    ggml_set_input(hg.w);

    // same op sequence as the stock separate gate/up SiLU path of build_moe_ffn
    ggml_tensor * cur  = ggml_reshape_3d(ctx, hg.x, n_embd, 1, 1);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, h_up[l],   cur, hg.ids); // [n_ff, m, 1]
    ggml_tensor * gate = ggml_mul_mat_id(ctx, h_gate[l], cur, hg.ids); // [n_ff, m, 1]
    ggml_tensor * act  = swiglu_lim[(size_t) l] > 0.0f ? ggml_swiglu_clamp(ctx, gate, up, swiglu_lim[(size_t) l]) : ggml_swiglu_split(ctx, gate, up);
    ggml_tensor * ex   = ggml_mul_mat_id(ctx, h_down[l], act, hg.ids); // [n_embd, m, 1]
    ((int32_t *) up->op_params)[0]   = pf_bytes; // opt-in prefetch distance, read by ggml-cpu's mul_mat_id
    ((int32_t *) gate->op_params)[0] = pf_bytes;
    ((int32_t *) ex->op_params)[0]   = pf_bytes;
    ex = ggml_mul(ctx, ex, hg.w);

    hg.gf = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(hg.gf, ex);
    ggml_tensor * views[GGML_MOE_HYBRID_MAX_USED];
    for (int i = 0; i < m; ++i) {
        views[i] = ggml_view_2d(ctx, ex, n_embd, 1, ex->nb[2], i*ex->nb[1]);
        ggml_build_forward_expand(hg.gf, views[i]);
    }
    ggml_tensor * out = views[0];
    for (int i = 1; i < m; ++i) {
        out = ggml_add(ctx, out, views[i]);
        ggml_build_forward_expand(hg.gf, out);
    }
    if (m == 1) {
        out = ggml_cont(ctx, out);
    }
    ggml_set_output(out);
    ggml_build_forward_expand(hg.gf, out);
    hg.out = out;

    hg.ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    if (hg.ga == nullptr || !ggml_gallocr_alloc_graph(hg.ga, hg.gf)) {
        return "graph allocation failed";
    }
    return "";
}

// G1: the request graph of tier 1, the op sequence of the main cache's hit path on device 1 (ids are tier-1 slots)
std::string moe_hybrid_engine::g1_build_graph(moe_hybrid_host_graph & hg, int l, int m) {
    ggml_init_params ip = { ggml_tensor_overhead()*64 + ggml_graph_overhead_custom(64, false), nullptr, true };
    hg.ctx = ggml_init(ip);
    if (hg.ctx == nullptr) {
        return "graph context allocation failed";
    }
    ggml_context * ctx = hg.ctx;
    hg.x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
    hg.ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, m, 1);
    hg.w   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, m, 1);
    ggml_set_input(hg.x);
    ggml_set_input(hg.ids);
    ggml_set_input(hg.w);

    ggml_tensor * cur  = ggml_reshape_3d(ctx, hg.x, n_embd, 1, 1);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, g1_up[l],   cur, hg.ids);
    ggml_tensor * gate = ggml_mul_mat_id(ctx, g1_gate[l], cur, hg.ids);
    ggml_tensor * act  = swiglu_lim[(size_t) l] > 0.0f ? ggml_swiglu_clamp(ctx, gate, up, swiglu_lim[(size_t) l]) : ggml_swiglu_split(ctx, gate, up);
    ggml_tensor * ex   = ggml_mul_mat_id(ctx, g1_down[l], act, hg.ids); // [n_embd, m, 1]
    ex = ggml_mul(ctx, ex, hg.w);
    ggml_tensor * p = ggml_cont(ctx, ggml_permute(ctx, ex, 1, 0, 2, 3)); // [m, n_embd, 1]
    hg.out = ggml_sum_rows(ctx, p);                                       // [1, n_embd, 1]
    ggml_set_output(hg.out);

    hg.gf = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(hg.gf, hg.out);
    hg.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cuda1));
    if (hg.ga == nullptr || !ggml_gallocr_alloc_graph(hg.ga, hg.gf)) {
        return "graph allocation failed";
    }
    return "";
}

void moe_hybrid_engine::refresh_pfmap() {
    if (g1_slots <= 0) {
        return;
    }
    const size_t ne = (size_t) n_layer*n_expert;
    for (size_t i = 0; i < ne; ++i) {
        pfmap[i] = map[i] >= 0 ? map[i] : (map1[i] >= 0 ? 0 : -1);
    }
}

// Called from init() after the main cache is filled. Tier 1 is optional: a setting that cannot work is reported and the engine runs without it.
void moe_hybrid_engine::g1_init(const std::vector<int64_t> & freq) {
    const char * gs = getenv("LLAMA_MOE_HYBRID_G1_SLOTS");
    if (gs == nullptr || *gs == '\0' || strcmp(gs, "0") == 0) {
        return;
    }
    if (lean_mode != 1) {
        LLAMA_LOG_WARN("%s: moe_hybrid: LLAMA_MOE_HYBRID_G1_SLOTS needs the lean host leg (LLAMA_MOE_HYBRID_LEAN=1); tier 1 is off\n", __func__);
        return;
    }
    g1_device = moe_hybrid_env_int("LLAMA_MOE_HYBRID_G1_DEVICE", 1);
    g1_budget = moe_hybrid_env_int("LLAMA_MOE_HYBRID_G1_B", 25);
    g1_check  = moe_hybrid_env_int("LLAMA_MOE_HYBRID_G1_CHECK", 0);
    if (g1_device < 0 || g1_device >= ggml_backend_cuda_get_device_count()) {
        LLAMA_LOG_WARN("%s: moe_hybrid: CUDA device %d does not exist (%d devices); tier 1 is off\n", __func__, g1_device, ggml_backend_cuda_get_device_count());
        return;
    }
    char want[32];
    snprintf(want, sizeof(want), "CUDA%d", g1_device);
    if (strcmp(ggml_backend_dev_name(ggml_backend_get_device(cuda)), want) == 0) {
        LLAMA_LOG_WARN("%s: moe_hybrid: tier 1 would sit on the main cache's own device %s; tier 1 is off\n", __func__, want);
        return;
    }
    const auto t_g1 = moe_clock::now();
    cuda1 = ggml_backend_cuda_init(g1_device);
    if (cuda1 == nullptr || !ggml_backend_cuda_aux_stream_ok(cuda1)) {
        LLAMA_LOG_WARN("%s: moe_hybrid: cannot initialise CUDA device %d; tier 1 is off\n", __func__, g1_device);
        cuda1 = nullptr;
        return;
    }
    size_t per_slot = 0;
    for (int il = 0; il < n_layer; ++il) {
        per_slot += h_up[il]->nb[2] + h_gate[il]->nb[2] + h_down[il]->nb[2];
    }
    size_t free_b = 0, total_b = 0;
    ggml_backend_cuda_get_device_memory(g1_device, &free_b, &total_b);
    int slots = 0;
    if (strcmp(gs, "auto") == 0) {
        const size_t reserve = (size_t) moe_hybrid_env_int("LLAMA_MOE_HYBRID_G1_RESERVE_MIB", 700)*1048576;
        slots = free_b > reserve ? (int) ((free_b - reserve)/per_slot) : 0;
    } else {
        slots = atoi(gs);
    }
    const int max_main = *std::max_element(slots_l.begin(), slots_l.end());
    slots = std::min(slots, n_expert - max_main);
    if (slots < 1 || (size_t) slots*per_slot > free_b) {
        LLAMA_LOG_WARN("%s: moe_hybrid: tier 1 of %s slots does not fit device %d (%.0f MiB free, %.2f MiB per slot over %d layers); tier 1 is off\n", __func__, gs, g1_device,
                       free_b/1048576.0, per_slot/1048576.0, n_layer);
        ggml_backend_free(cuda1);
        cuda1 = nullptr;
        return;
    }
    ev1 = ggml_backend_event_new(ggml_backend_get_device(cuda1));
    if (ev1 == nullptr) {
        GGML_ABORT("moe_hybrid: tier-1 event creation failed");
    }
    g1_ctxs.assign(n_layer, nullptr);
    g1_bufs.assign(n_layer, nullptr);
    g1_up.resize(n_layer);
    g1_gate.resize(n_layer);
    g1_down.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        ggml_init_params ip = { ggml_tensor_overhead()*3, nullptr, true };
        g1_ctxs[(size_t) il] = ggml_init(ip);
        const ggml_tensor * src[3] = { h_up[il], h_gate[il], h_down[il] };
        ggml_tensor *       t[3];
        for (int k = 0; k < 3; ++k) {
            t[k] = ggml_new_tensor_3d(g1_ctxs[(size_t) il], src[k]->type, src[k]->ne[0], src[k]->ne[1], slots);
            GGML_ASSERT(t[k]->nb[1] == src[k]->nb[1] && t[k]->nb[2] == src[k]->nb[2]);
            ggml_format_name(t[k], "moe_hybrid.g1.%d.%d", il, k);
        }
        g1_bufs[(size_t) il] = ggml_backend_alloc_ctx_tensors_from_buft(g1_ctxs[(size_t) il], ggml_backend_get_default_buffer_type(cuda1));
        if (g1_bufs[(size_t) il] == nullptr) {
            GGML_ABORT("moe_hybrid: tier-1 allocation failed at layer %d (%d slots per layer on device %d)", il, slots, g1_device);
        }
        ggml_backend_buffer_set_usage(g1_bufs[(size_t) il], GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        g1_up[(size_t) il] = t[0];
        g1_gate[(size_t) il] = t[1];
        g1_down[(size_t) il] = t[2];
    }
    g1_slots = slots;

    // initial fill: per layer the experts that follow the main cache's in frequency order
    const size_t ne = (size_t) n_layer*n_expert;
    map1.assign(ne, -1);
    slot1_of.assign(ne, -1);
    slot1_expert.assign((size_t) n_layer*slots, -1);
    pfmap.assign(ne, -1);
    std::vector<int> order(n_expert);
    for (int il = 0; il < n_layer; ++il) {
        std::iota(order.begin(), order.end(), 0);
        const int64_t * fl = freq.data() + (size_t) il*n_expert;
        std::stable_sort(order.begin(), order.end(), [fl](int a, int b) { return fl[a] > fl[b]; });
        for (int s = 0; s < slots; ++s) {
            const int e = order[(size_t) slots_l[(size_t) il] + s];
            map1[(size_t) il*n_expert + e]     = s;
            slot1_of[(size_t) il*n_expert + e] = s;
            slot1_expert[(size_t) il*slots + s] = e;
            queue_expert1(il, e, s);
        }
        submit_dma1();
    }
    ggml_backend_cuda_aux_synchronize(cuda1);
    refresh_pfmap();

    const size_t rq_size = GGML_PAD(sizeof(moe_hybrid_g1_req), 256);
    g1_rq_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), rq_size*GGML_MOE_HYBRID_MAX_WIDTH);
    if (g1_rq_buf == nullptr) {
        GGML_ABORT("moe_hybrid: tier-1 request buffer allocation failed");
    }
    char * rb = (char *) ggml_backend_buffer_get_base(g1_rq_buf);
    memset(rb, 0, rq_size*GGML_MOE_HYBRID_MAX_WIDTH);
    for (int k = 0; k < GGML_MOE_HYBRID_MAX_WIDTH; ++k) {
        g1_rq[k] = (moe_hybrid_g1_req *) (rb + (size_t) k*rq_size);
    }
    if (g1_check) {
        g1_chk_y.assign((size_t) n_embd, 0.0f);
    }

    g1_th = std::thread([this]() { g1_loop(); });
    while (g1_ready.load(std::memory_order_acquire) == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (g1_ready.load() < 0) {
        g1_th.join();
        GGML_ABORT("moe_hybrid: tier-1 graph setup failed");
    }
    LLAMA_LOG_INFO("%s: moe_hybrid: tier 1 on device %d: %d slots x %d layers (%.1f MiB), swaps per row %d, check %d, ready in %.1f ms\n", __func__, g1_device, slots, n_layer,
                   (double) slots*per_slot/1048576.0, g1_budget, g1_check, moe_hybrid_us(t_g1)/1e3);
}

void moe_hybrid_engine::g1_loop() {
    std::string err;
    g1_graphs.resize((size_t) n_layer*n_used);
    for (int l = 0; l < n_layer && err.empty(); ++l) {
        for (int m = 1; m <= n_used && err.empty(); ++m) {
            err = g1_build_graph(g1_graphs[(size_t) l*n_used + m - 1], l, m);
        }
    }
    if (err.empty()) {
        // the first runs load the kernels and capture the CUDA graphs: do it here, not during a decode
        std::vector<float> xz((size_t) n_embd, 0.0f), sink((size_t) n_embd);
        const int32_t      idz[GGML_MOE_HYBRID_MAX_USED] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
        const float        wz[GGML_MOE_HYBRID_MAX_USED]  = { 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f };
        for (int rep = 0; rep < 6; ++rep) {
            for (moe_hybrid_host_graph & hg : g1_graphs) {
                const int m = (int) hg.ids->ne[0];
                ggml_backend_tensor_set_async(cuda1, hg.x,   xz.data(), 0, xz.size()*sizeof(float));
                ggml_backend_tensor_set_async(cuda1, hg.ids, idz,       0, (size_t) m*sizeof(int32_t));
                ggml_backend_tensor_set_async(cuda1, hg.w,   wz,        0, (size_t) m*sizeof(float));
                if (ggml_backend_graph_compute_async(cuda1, hg.gf) != GGML_STATUS_SUCCESS) {
                    err = "warm-up graph compute failed";
                    break;
                }
                ggml_backend_tensor_get_async(cuda1, hg.out, sink.data(), 0, sink.size()*sizeof(float));
                ggml_backend_synchronize(cuda1);
            }
            if (!err.empty()) {
                break;
            }
        }
    }
    if (!err.empty()) {
        LLAMA_LOG_ERROR("%s: moe_hybrid: tier 1: %s\n", __func__, err.c_str());
        g1_ready.store(-1, std::memory_order_release);
        return;
    }
    g1_ready.store(1, std::memory_order_release);

    uint32_t seen_gen = wake_gen.load(std::memory_order_acquire);
    uint32_t spins    = 0;
    auto     active   = moe_clock::now();
    while (!g1_stop.load(std::memory_order_relaxed)) {
        bool did = false;
        for (int k = 0; k < GGML_MOE_HYBRID_MAX_WIDTH; ++k) {
            if (g1_rq[k]->req_seq != g1_served[k]) {
                g1_serve_row(k);
                did = true;
            }
        }
        if (did) {
            active = moe_clock::now();
            continue;
        }
        MOE_HYBRID_PAUSE();
        if ((++spins & 4095) == 0) {
            const uint32_t gen = wake_gen.load(std::memory_order_acquire);
            if (gen != seen_gen) {
                seen_gen = gen;
                active   = moe_clock::now();
            } else if (moe_clock::now() - active > std::chrono::milliseconds(50)) {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait_for(lk, std::chrono::milliseconds(10), [&] {
                    return g1_stop.load() || wake_gen.load() != seen_gen;
                });
            }
        }
    }
}

void moe_hybrid_engine::g1_serve_row(int k) {
    moe_hybrid_g1_req * r = g1_rq[k];
    std::atomic_thread_fence(std::memory_order_acquire);
    const int32_t seq = r->req_seq;
    const auto    t0  = moe_clock::now();
    const int64_t n0  = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t       n1 = n0, n2 = n0, n3 = n0;
    int32_t       err = 0;
    bool          replied = false;
    if (r->layer < 0 || r->layer >= n_layer || r->m < 1 || r->m > n_used) {
        err = 1;
    } else {
        const auto now_ns = [] { return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        moe_hybrid_host_graph & hg = g1_graphs[(size_t) r->layer*n_used + r->m - 1];
        ggml_backend_cuda_moe_hybrid_g1_in(cuda1, r->x, r->slots, r->w, (float *) hg.x->data, (int32_t *) hg.ids->data, (float *) hg.w->data, n_embd, r->m);
        n1 = now_ns();
        if (ggml_backend_graph_compute_async(cuda1, hg.gf) != GGML_STATUS_SUCCESS) {
            err = 2;
        } else {
            n2 = now_ns();
            // the GPU writes the result and then the reply flag itself: nothing here waits for it
            ggml_backend_cuda_moe_hybrid_g1_out(cuda1, (const float *) hg.out->data, r->y, &r->res_seq, n_embd, seq);
            n3 = now_ns();
            replied = true;
        }
    }
    g1_pick_ns.fetch_add(n0 - r->t_post, std::memory_order_relaxed);
    g1_set_ns.fetch_add(n1 - n0, std::memory_order_relaxed);
    g1_launch_ns.fetch_add(n2 - n1, std::memory_order_relaxed);
    g1_sync_ns.fetch_add(n3 - n2, std::memory_order_relaxed);
    g1_thr_us.fetch_add((int64_t) moe_hybrid_us(t0), std::memory_order_relaxed);
    g1_thr_n.fetch_add(1, std::memory_order_relaxed);
    g1_served[k] = seq;
    if (!replied) {
        r->err = err;
        std::atomic_thread_fence(std::memory_order_release);
        r->res_seq = seq;
    }
}

void moe_hybrid_engine::g1_shutdown() {
    if (g1_th.joinable()) {
        g1_stop.store(true);
        wake();
        g1_th.join();
    }
    dma1_dst.clear();
    dma1_src.clear();
    dma1_size.clear();
    if (cuda1) {
        ggml_backend_cuda_aux_synchronize(cuda1);
    }
    for (auto & hg : g1_graphs) {
        if (hg.ga) {
            ggml_gallocr_free(hg.ga);
        }
        if (hg.ctx) {
            ggml_free(hg.ctx);
        }
    }
    g1_graphs.clear();
    for (size_t il = 0; il < g1_bufs.size(); ++il) {
        if (g1_bufs[il]) {
            ggml_backend_buffer_free(g1_bufs[il]);
        }
        if (g1_ctxs[il]) {
            ggml_free(g1_ctxs[il]);
        }
    }
    g1_bufs.clear();
    g1_ctxs.clear();
    if (g1_rq_buf) {
        ggml_backend_buffer_free(g1_rq_buf);
        g1_rq_buf = nullptr;
    }
    if (ev1) {
        ggml_backend_event_free(ev1);
        ev1 = nullptr;
    }
    if (cuda1) {
        ggml_backend_free(cuda1);
        cuda1 = nullptr;
    }
    g1_slots = 0;
}

void moe_hybrid_engine::run(std::promise<std::string> ready) {
    std::string err;

    ggml_cpu_init();
    const bool need_graph = lean_mode != 1; // mode 1 serves every request with the lean team: no ggml thread pool and no host graphs
    if (need_graph) {
        cpu = ggml_backend_cpu_init();
        if (cpu == nullptr) {
            err = "CPU backend init failed";
        }
    }
    if (err.empty() && need_graph) {
        // created on this thread: in non-OpenMP builds the caller becomes worker 0 with the first CPU and the priority
        ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
        memset(tpp.cpumask, 0, sizeof(tpp.cpumask));
        for (int i = 0; i < n_threads; ++i) {
            tpp.cpumask[cpu_first + i*cpu_stride] = true;
        }
        tpp.strict_cpu = true;
        tpp.poll       = (uint32_t) poll;
        tpp.prio       = GGML_SCHED_PRIO_HIGH;
        tp = ggml_threadpool_new(&tpp);
        if (tp == nullptr) {
            err = "threadpool creation failed";
        }
    }
    if (err.empty() && need_graph) {
        ggml_backend_cpu_set_threadpool(cpu, tp);
        ggml_backend_cpu_set_n_threads(cpu, n_threads);
        graphs.resize((size_t) n_layer*n_used);
        for (int l = 0; l < n_layer && err.empty(); ++l) {
            for (int m = 1; m <= n_used && err.empty(); ++m) {
                err = build_host_graph(graphs[(size_t) l*n_used + m - 1], l, m);
            }
        }
    }
    if (err.empty() && lean_mode > 0) {
        std::vector<int> cpus;
        const int logical = (int) std::thread::hardware_concurrency();
        if (!lean_cpus.empty()) {
            size_t pos = 0;
            while (pos < lean_cpus.size()) {
                size_t nx = lean_cpus.find(',', pos);
                if (nx == std::string::npos) {
                    nx = lean_cpus.size();
                }
                cpus.push_back(atoi(lean_cpus.substr(pos, nx - pos).c_str()));
                pos = nx + 1;
            }
        } else {
            // core 0 (logical CPUs 0 and 1) takes the machine's interrupts and held the worker pinned to CPU 0 off for 0.6-100 ms in every stall the diagnostic ever reported (G16)
            const int first_eff = cpu_first == 0 ? 2 : cpu_first;
            const std::vector<int> cores = moe_hybrid_core_cpus();
            if (logical <= 0 || cores.empty() || first_eff + (n_threads - 1)*cpu_stride < logical) {
                for (int i = 0; i < n_threads; ++i) {
                    cpus.push_back(first_eff + i*cpu_stride);
                }
            } else {
                // the formula runs past the last logical CPU (n physical cores with SMT): one logical CPU per physical core, core 0 left out while the others suffice
                const size_t skip = cores.size() > (size_t) n_threads ? 1 : 0;
                for (int i = 0; i < n_threads; ++i) {
                    cpus.push_back(skip + (size_t) i < cores.size() ? cores[skip + (size_t) i] : -1);
                }
                if (skip + (size_t) n_threads > cores.size()) {
                    LLAMA_LOG_WARN("%s: moe_hybrid: %d team threads but %zu physical cores: the extra threads are not pinned\n", __func__, n_threads, cores.size());
                }
            }
        }
        if (main_cpu == -2) {
            // with the team off core 0 the scheduler put the decoding thread's wake-up after the logits copy onto it: the gap between two tokens grew by 230 us. Pin it away.
            main_cpu = (!cpus.empty() && cpus.back() >= 0 && cpus.back() + 2 < 64 && (logical <= 0 || cpus.back() + 2 < logical)) ? cpus.back() + 2 : -1;
        }
        if (cpus.empty()) {
            err = "LLAMA_MOE_HYBRID_LEAN_CPUS names no CPU";
        } else {
            // LLAMA_MOE_HYBRID_LEAN_PIN (plan 12.29): 2 = ideal processor only, a soft preference (DEFAULT since 2026-11-24), 1 = hard affinity mask (the behaviour of rounds 98-128), 0 = no affinity (the OS places the thread).
            // The stragglers of the decode sat on the team threads hard-pinned to logical CPUs 2/4/6/8 (plan 12.27); a hard mask keeps a readied thread on a CPU that something else holds. Measured on one machine
            // (Ryzen 9 9955HX): V4.1 decode +11..13% (122.9 s against 132.5 s per request with the trim, 3 runs per mode, 3 of 3 pairs), Qwen with a forced host leg +4.9% (114.3 against 109.0 tok/s).
            const int pin_mode = moe_hybrid_env_int("LLAMA_MOE_HYBRID_LEAN_PIN", 2);
            const auto pin = [pin_mode](int cpu_id) {
#ifdef _WIN32
                if (cpu_id >= 0 && cpu_id < 64) {
                    static std::atomic<int> n_failed{0};      // reported once: a hint or a mask the OS refused (a CPU outside the process affinity, a processor group)
                    bool ok = true;
                    if (pin_mode == 1) {
                        ok = SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu_id) != 0;
                    } else if (pin_mode == 2) {
                        ok = SetThreadIdealProcessor(GetCurrentThread(), (DWORD) cpu_id) != (DWORD) -1;
                    }
                    if (!ok && n_failed.fetch_add(1) == 0) {
                        LLAMA_LOG_WARN("moe_hybrid: the lean team's affinity call (mode %d) failed for logical CPU %d (error %lu); further failures are not reported\n", pin_mode, cpu_id, (unsigned long) GetLastError());
                    }
                }
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#else
                (void) cpu_id; (void) pin_mode;
#endif
            };
            lean_team = std::make_unique<moe_lean::team>((int) cpus.size(), n_embd, lean_n_ff, lean_pf_k > 0 ? n_expert : 0, [cpus, pin](int ith) { pin(cpus[(size_t) ith - 1]); }, lean_spin_us, lean_prof != 0);
            pin(cpus.back()); // the engine thread is thread 0 of the team
#ifdef _WIN32
            LLAMA_LOG_WARN("%s: moe_hybrid: lean team affinity mode %d (2 = ideal processor, 1 = hard mask, 0 = none; LLAMA_MOE_HYBRID_LEAN_PIN)\n", __func__, pin_mode);
#endif
            lean_team->set_stall_logger((double) moe_hybrid_env_int("LLAMA_MOE_HYBRID_LEAN_STALL_US", 3000), [](const char * s) { LLAMA_LOG_WARN("%s\n", s); });
            lean_y.assign((size_t) n_embd, 0.0f);
            std::string list;
            for (int c : cpus) {
                list += (list.empty() ? "" : ",") + std::to_string(c);
            }
            LLAMA_LOG_INFO("%s: moe_hybrid: lean host leg mode %d, %zu threads on CPUs %s, idle spin %d us%s\n", __func__, lean_mode, cpus.size(), list.c_str(), lean_spin_us,
                           lean_mode == 2 ? " (SELF-CHECK: every request is also served by the graph and compared bit for bit)" : "");
        }
    }

    const bool ok = err.empty();
    ready.set_value(err);
    if (ok) {
        serve();
    }
    if (lean_team) {
        lean_stats = lean_team->stats();
        lean_team.reset();
    }

    for (auto & hg : graphs) {
        if (hg.ga) {
            ggml_gallocr_free(hg.ga);
        }
        if (hg.ctx) {
            ggml_free(hg.ctx);
        }
    }
    graphs.clear();
    if (cpu) {
        ggml_backend_cpu_set_threadpool(cpu, nullptr);
    }
    if (tp) {
        ggml_threadpool_free(tp);
        tp = nullptr;
    }
    if (cpu) {
        ggml_backend_free(cpu);
        cpu = nullptr;
    }
}

void moe_hybrid_engine::serve() {
    int32_t  served[GGML_MOE_HYBRID_MAX_WIDTH] = {};
    moe_hybrid_pf_abort_ctx pf_ctx = {};
    for (int k = 0; k < GGML_MOE_HYBRID_MAX_WIDTH; ++k) {
        pf_ctx.req[k] = &mbs[k]->req_seq;
    }
    pf_ctx.served = served;
    uint32_t seen_gen = wake_gen.load(std::memory_order_acquire);
    uint32_t spins    = 0;
    auto     active   = moe_clock::now();

    while (!stop.load(std::memory_order_relaxed)) {
        // the lowest-numbered mailbox with an unanswered request goes first: a verify step posts one request per token and layer, all published together by the one launch
        int j = -1;
        for (int k = 0; k < GGML_MOE_HYBRID_MAX_WIDTH; ++k) {
            if (mbs[k]->req_seq != served[k]) {
                j = k;
                break;
            }
        }
        if (j < 0) {
            MOE_HYBRID_PAUSE();
            if ((++spins & 4095) == 0) {
                sv_spins.fetch_add(1, std::memory_order_relaxed);
                const uint32_t gen = wake_gen.load(std::memory_order_acquire);
                if (gen != seen_gen) {
                    seen_gen = gen;
                    active   = moe_clock::now();
                } else if (moe_clock::now() - active > std::chrono::milliseconds(50)) {
                    // idle between generations: sleep until the next token wakes us (or 10 ms)
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait_for(lk, std::chrono::milliseconds(10), [&] {
                        return stop.load() || wake_gen.load() != seen_gen;
                    });
                }
            }
            continue;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        ggml_moe_hybrid_mailbox * m = mbs[j];
        const int32_t seq = m->req_seq;
        const auto t0 = moe_clock::now();
        sv_seq.store(seq, std::memory_order_relaxed);
        sv_t_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count(), std::memory_order_relaxed);
        sv_phase.store(1, std::memory_order_relaxed);
        sv_sub.store(11, std::memory_order_relaxed);
        if (dbg_stall_ms > 0 && n_requests + 1 == dbg_stall_req) {
            std::this_thread::sleep_for(std::chrono::milliseconds(dbg_stall_ms)); // test-only
        }

        const int il    = m->layer;
        const int nmiss = m->nmiss;
        int32_t   err   = 0;
        double    in_us = 0.0, comp_us = 0.0;   // stage times of this request (diagnostics)
        if (il < 0 || il >= n_layer || nmiss < 1 || nmiss > n_used) {
            err = 1;
        } else {
            for (int i = 0; i < nmiss; ++i) {
                if (m->ids[i] < 0 || m->ids[i] >= n_expert) {
                    err = 1;
                }
            }
        }
        if (err == 0) {
            // the decode step: on_token (main thread, between two steps) counts them; a racy read of that counter is enough to tell a prediction of this step from a stale one
            pf_tok_no = *(volatile const int64_t *) &n_tokens;
            if (lean_pf_k > 0 && pf_last[(size_t) il].tok == pf_tok_no) {
                // the post stage of the previous request chose experts for THIS layer in this step: were they the ones that missed?
                const pf_rec & pr = pf_last[(size_t) il];
                int hits = 0;
                for (int i = 0; i < nmiss; ++i) {
                    for (int k = 0; k < pr.n; ++k) {
                        hits += m->ids[i] == pr.ids[k];
                    }
                }
                pf_req_with_set++;
                pf_useful += hits;
                pf_req_hit += hits > 0;
                pf_miss_in_set_reqs += nmiss;
                pf_last[(size_t) il].tok = -1;
            }
            if (ahead) {
                // predicted and read at arrival: the read runs while this layer is computed
                ahead->score(il, pf_tok_no, (const int32_t *) m->ids, nmiss);
                ahead->post(il, pf_tok_no, (const float *) m->x, map.data());
            }
        }
        // the other rows of a verify step post their requests for the same layer with the same launch: serve the ones already posted in the same job
        int     grp[GGML_MOE_HYBRID_MAX_WIDTH];
        int32_t grp_seq[GGML_MOE_HYBRID_MAX_WIDTH];
        int     ng = 0;
        if (err == 0 && lean_mode == 1 && lean_batch) {
            for (int k = j + 1; k < GGML_MOE_HYBRID_MAX_WIDTH && ng < moe_lean::MAX_R - 1; ++k) {
                ggml_moe_hybrid_mailbox * mk = mbs[k];
                const int32_t sk = mk->req_seq;
                if (sk == served[k]) {
                    continue;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                const int nk = mk->nmiss;
                bool      ok = mk->layer == il && nk >= 1 && nk <= n_used;
                for (int i = 0; ok && i < nk; ++i) {
                    ok = mk->ids[i] >= 0 && mk->ids[i] < n_expert;
                }
                if (ok) {
                    grp[ng]     = k;
                    grp_seq[ng] = sk;
                    ng++;
                }
            }
        }
        // T-DV-11: the requested experts' slices must be resident before any host access
        int32_t pool_ids[GGML_MOE_HYBRID_MAX_USED];
        int     pool_n = 0;
        if (err == 0 && pool) {
            for (int i = 0; i < nmiss; ++i) {
                pool_ids[i] = m->ids[i];
            }
            std::string perr;
            const auto tp = moe_clock::now();
            if (!pool->acquire(il, pool_ids, nmiss, perr)) {
                LLAMA_LOG_ERROR("moe_hybrid: expert pool: layer %d: %s\n", il, perr.c_str());
                err = 2;
            } else {
                pool_n = nmiss;
            }
            pool_wait_us += moe_hybrid_us(tp);
            pool_n_req++;
        }
        if (err == 0 && miss_read_min > 0 && g1_slots == 0) {
            // the distinct experts of the served rows
            int32_t ids[moe_lean::MAX_U], cold[moe_lean::MAX_U];
            int     n = 0;
            for (int r = -1; r < ng; ++r) {
                const ggml_moe_hybrid_mailbox * mr = r < 0 ? m : mbs[grp[r]];
                for (int i = 0; i < mr->nmiss; ++i) {
                    const int32_t e = mr->ids[i];
                    if (n < moe_lean::MAX_U && std::find(ids, ids + n, e) == ids + n) {
                        ids[n++] = e;
                    }
                }
            }
            if (n >= miss_read_min) {
                const moe_lean::layer_banks & lb = lean_lb[(size_t) il];
                const auto tm = moe_clock::now();
                const int  nc = moe_miss_read::not_resident(lb, ids, n, cold);
                mr_check_us += moe_hybrid_us(tm);
                mr_checked++;
                if (nc < 0) {
                    mr_fail++;
                } else {
                    mr_cold += nc;
                    if (nc >= miss_read_min) {
                        llama_memory_ranges ranges;
                        for (int i = 0; i < nc; ++i) {
                            moe_miss_read::add_ranges(lb, cold[i], ranges);
                            mr_bytes += lb.up.expert_bytes + lb.gate.expert_bytes + lb.down.expert_bytes;
                        }
                        const auto tr = moe_clock::now();
                        if (ahead) {
                            ahead->demand_begin();     // the read-ahead waits: this read goes first
                        }
                        llama_prefetch(std::move(ranges));
                        if (ahead) {
                            ahead->demand_end();
                        }
                        mr_read_us += moe_hybrid_us(tr);
                        mr_calls++;
                        mr_read += nc;
                    }
                }
            }
        }
        bool pf_job = false;
        if (err == 0 && lean_mode == 1 && g1_slots > 0) {
            // G1: the experts that sit in tier 1 go to device 1 (one request per row), the lean team computes the rest meanwhile, and the two partial sums are added
            constexpr int W = GGML_MOE_HYBRID_MAX_WIDTH;
            int           rows[W];
            int32_t       rseq[W];
            int           nr = 0;
            rows[nr] = j;
            rseq[nr++] = seq;
            for (int g = 0; g < ng; ++g) {
                rows[nr]   = grp[g];
                rseq[nr++] = grp_seq[g];
            }
            int             mh[W] = {}, m1[W] = {};
            int32_t         ids1[W][GGML_MOE_HYBRID_MAX_USED];
            const int32_t * pm1 = map1.data() + (size_t) il*n_expert;
            for (int r = 0; r < nr; ++r) {
                ggml_moe_hybrid_mailbox * mr = mbs[rows[r]];
                moe_hybrid_g1_req *       q  = g1_rq[rows[r]];
                const int                 nm = mr->nmiss;
                for (int i = 0; i < nm; ++i) {
                    const int     e  = mr->ids[i];
                    const float   we = mr->w[i];
                    const int32_t s1 = pm1[e];
                    if (s1 >= 0) {
                        q->slots[m1[r]] = s1;
                        q->w[m1[r]]     = we;
                        ids1[r][m1[r]]  = e;
                        m1[r]++;
                    } else {
                        mr->ids[mh[r]] = e;   // the host part moves to the front of the mailbox; only this thread reads it
                        mr->w[mh[r]]   = we;
                        mh[r]++;
                    }
                }
                if (m1[r] > 0) {
                    q->layer = il;
                    q->m     = m1[r];
                    q->x     = mr->x;
                    q->err   = 0;
                    q->t_post = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    std::atomic_thread_fence(std::memory_order_release);
                    q->req_seq = ++g1_posted[rows[r]];
                    g1_n_req++;
                    g1_n_hits1 += m1[r];
                    g1_m_hist[m1[r]]++;
                }
            }
            moe_lean::job jb;
            int           nj = 0, jr[W];
            for (int r = 0; r < nr; ++r) {
                if (mh[r] > 0) {
                    jr[nj++] = r;
                }
            }
            const auto tc = moe_clock::now();
            in_us = moe_hybrid_us(t0);
            sv_sub.store(12, std::memory_order_relaxed);
            if (nj > 0) {
                ggml_moe_hybrid_mailbox * m0 = mbs[rows[jr[0]]];
                jb.lb  = &lean_lb[(size_t) il];
                jb.m   = mh[jr[0]];
                jb.ids = (const int32_t *) m0->ids;
                jb.w   = (const float *) m0->w;
                jb.x   = (const float *) m0->x;
                jb.y   = (float *) m0->y;
                if (nj > 1) {
                    jb.nr = nj;
                    for (int i = 0; i < nj; ++i) {
                        ggml_moe_hybrid_mailbox * mk = mbs[rows[jr[i]]];
                        jb.rows[i] = { mh[jr[i]], (const int32_t *) mk->ids, (const float *) mk->w, (const float *) mk->x, (float *) mk->y };
                    }
                }
                if (lean_pf_k > 0 && il + 1 < n_layer && !g1_check) {
                    jb.pf_lb   = &lean_lb[(size_t) il + 1];
                    jb.pf_rw   = pf_rw[(size_t) il + 1].data();
                    jb.pf_map  = pfmap.data() + (size_t) (il + 1)*n_expert;
                    jb.pf_k    = lean_pf_k;
                    jb.pf_pool = lean_pf_pool;
                    jb.pf_hint = lean_pf_hint;
                    jb.pf_abort = moe_hybrid_pf_abort;
                    jb.pf_abort_ctx = &pf_ctx;
                    pf_job     = true;
                }
                lean_team->run(jb);
            }
            sv_sub.store(13, std::memory_order_relaxed);
            comp_us = moe_hybrid_us(tc);
            if (nj > 1) {
                batch_n[nj]++;
                batch_us[nj] += comp_us;
                for (int i = 0; i < nj; ++i) {
                    batch_pairs += mh[jr[i]];
                }
                batch_uniq += lean_team->last_unique();
            } else if (nj == 1) {
                batch_n[1]++;
                batch_us[1] += comp_us;
                compute_sum[mh[jr[0]]] += comp_us;
                single_n[mh[jr[0]]]++;
            }
            n_lean += nj;
            // the replies of device 1
            const auto tw = moe_clock::now();
            for (int r = 0; r < nr && err == 0; ++r) {
                if (m1[r] == 0) {
                    continue;
                }
                moe_hybrid_g1_req * q = g1_rq[rows[r]];
                uint32_t            spins1 = 0;
                while (q->res_seq != g1_posted[rows[r]]) {
                    MOE_HYBRID_PAUSE();
                    if ((++spins1 & 0xFFFF) == 0 && moe_hybrid_us(tw) > 2.0e6) {
                        LLAMA_LOG_ERROR("moe_hybrid: tier-1 request of layer %d row %d unanswered for 2 s\n", il, rows[r]);
                        err = 2;
                        break;
                    }
                }
                if (err != 0) {
                    break;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                if (q->err != 0) {
                    err = 2;
                    break;
                }
                float * y = mbs[rows[r]]->y;
                if (mh[r] > 0) {
                    for (int i = 0; i < n_embd; ++i) {
                        y[i] += q->y[i];
                    }
                } else {
                    memcpy(y, q->y, (size_t) n_embd*sizeof(float));
                }
                if (g1_check) {
                    moe_lean::job cj;
                    cj.lb  = &lean_lb[(size_t) il];
                    cj.m   = m1[r];
                    cj.ids = ids1[r];
                    cj.w   = q->w;
                    cj.x   = mbs[rows[r]]->x;
                    cj.y   = g1_chk_y.data();
                    lean_team->run(cj);
                    double num = 0.0, den = 0.0;
                    for (int i = 0; i < n_embd; ++i) {
                        const double d = (double) q->y[i] - (double) g1_chk_y[(size_t) i];
                        num += d*d;
                        den += (double) g1_chk_y[(size_t) i]*(double) g1_chk_y[(size_t) i];
                    }
                    const double rel = std::sqrt(num/std::max(den, 1e-30));
                    g1_n_chk++;
                    g1_chk_max = std::max(g1_chk_max, rel);
                    if (rel > 0.05) {
                        if (g1_n_chk_bad++ < 8) {
                            LLAMA_LOG_ERROR("moe_hybrid: TIER-1 CHECK: layer %d row %d, %d experts, relative error %.4f against the lean host leg\n", il, rows[r], m1[r], rel);
                        }
                    }
                }
            }
            g1_wait_sum += moe_hybrid_us(tw);
        } else if (err == 0 && lean_mode == 1) {
            // the lean team reads the request straight from the mailbox and writes the result straight into it
            moe_lean::job jb;
            jb.lb  = &lean_lb[(size_t) il];
            jb.m   = nmiss;
            jb.ids = (const int32_t *) m->ids;
            jb.w   = (const float *) m->w;
            jb.x   = (const float *) m->x;
            jb.y   = (float *) m->y;
            if (ng > 0) {
                jb.nr      = 1 + ng;
                jb.rows[0] = { nmiss, jb.ids, jb.w, jb.x, jb.y };
                for (int g = 0; g < ng; ++g) {
                    ggml_moe_hybrid_mailbox * mk = mbs[grp[g]];
                    jb.rows[1 + g] = { mk->nmiss, (const int32_t *) mk->ids, (const float *) mk->w, (const float *) mk->x, (float *) mk->y };
                }
            }
            if (lean_pf_k > 0 && il + 1 < n_layer) {
                jb.pf_lb   = &lean_lb[(size_t) il + 1];
                jb.pf_rw   = pf_rw[(size_t) il + 1].data();
                jb.pf_map  = map.data() + (size_t) (il + 1)*n_expert;
                jb.pf_k    = lean_pf_k;
                jb.pf_pool = lean_pf_pool;
                jb.pf_hint = lean_pf_hint;
                jb.pf_abort = moe_hybrid_pf_abort;
                jb.pf_abort_ctx = &pf_ctx;
                pf_job     = true;
            }
            const auto tc = moe_clock::now();
            in_us = moe_hybrid_us(t0);
            sv_sub.store(12, std::memory_order_relaxed);
            lean_team->run(jb);
            sv_sub.store(13, std::memory_order_relaxed);
            comp_us = moe_hybrid_us(tc);
            if (ng > 0) {
                batch_n[1 + ng]++;
                batch_us[1 + ng] += comp_us;
                for (int r = 0; r <= ng; ++r) {
                    batch_pairs += jb.rows[r].m;
                }
                batch_uniq += lean_team->last_unique();
            } else {
                batch_n[1]++;
                batch_us[1] += comp_us;
                compute_sum[nmiss] += comp_us;
                single_n[nmiss]++;
            }
            n_lean += 1 + ng;
        } else if (err == 0) {
            moe_hybrid_host_graph & hg = graphs[(size_t) il*n_used + nmiss - 1];
            memcpy(hg.x->data,   m->x,   (size_t) n_embd*sizeof(float));
            memcpy(hg.ids->data, m->ids, (size_t) nmiss*sizeof(int32_t));
            memcpy(hg.w->data,   m->w,   (size_t) nmiss*sizeof(float));
            const auto        tc = moe_clock::now();
            in_us = moe_hybrid_us(t0);
            sv_sub.store(12, std::memory_order_relaxed);
            const ggml_status st = ggml_backend_graph_compute(cpu, hg.gf);
            sv_sub.store(13, std::memory_order_relaxed);
            comp_us = moe_hybrid_us(tc);
            compute_sum[nmiss] += comp_us;
            single_n[nmiss]++;
            if (st != GGML_STATUS_SUCCESS) {
                err = 2;
            } else {
                if (lean_mode == 2) {
                    moe_lean::job jb;
                    jb.lb  = &lean_lb[(size_t) il];
                    jb.m   = nmiss;
                    jb.ids = (const int32_t *) m->ids;
                    jb.w   = (const float *) m->w;
                    jb.x   = (const float *) m->x;
                    jb.y   = lean_y.data();
                    if (lean_pf_k > 0 && il + 1 < n_layer) {
                        jb.pf_lb   = &lean_lb[(size_t) il + 1];
                        jb.pf_rw   = pf_rw[(size_t) il + 1].data();
                        jb.pf_map  = map.data() + (size_t) (il + 1)*n_expert;
                        jb.pf_k    = lean_pf_k;
                        jb.pf_pool = lean_pf_pool;
                        jb.pf_hint = lean_pf_hint;
                        jb.pf_abort = moe_hybrid_pf_abort;
                        jb.pf_abort_ctx = &pf_ctx;
                        pf_job     = true;
                    }
                    lean_team->run(jb);
                    n_lean++;
                    if (memcmp(lean_y.data(), hg.out->data, (size_t) n_embd*sizeof(float)) != 0) {
                        if (n_lean_bad++ < 8) {
                            const float * ref = (const float *) hg.out->data;
                            int first = -1, cnt = 0;
                            for (int i = 0; i < n_embd; ++i) {
                                if (memcmp(&lean_y[(size_t) i], &ref[i], sizeof(float)) != 0) {
                                    cnt += 1;
                                    if (first < 0) {
                                        first = i;
                                    }
                                }
                            }
                            LLAMA_LOG_ERROR("moe_hybrid: LEAN SELF-CHECK MISMATCH at request %lld: layer %d nmiss %d, %d of %d floats differ, first at %d (lean %.9g, graph %.9g)\n",
                                            (long long) n_requests + 1, il, nmiss, cnt, n_embd, first, (double) lean_y[(size_t) first], (double) ref[first]);
                        }
                    }
                }
                memcpy(m->y, hg.out->data, (size_t) n_embd*sizeof(float));
            }
        }
        if (il >= 0 && il < n_layer) {
            m->prof[il][3] = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(moe_clock::now() - t0).count();
        }
        m->err = err;
        std::atomic_thread_fence(std::memory_order_release);
        m->res_seq = seq;
        served[j] = seq;
        if (pool_n > 0) {
            pool->release(il, pool_ids, pool_n);
        }
        for (int g = 0; g < ng; ++g) {
            ggml_moe_hybrid_mailbox * mk = mbs[grp[g]];
            mk->prof[il][3] = m->prof[il][3];
            mk->err         = 0;
            std::atomic_thread_fence(std::memory_order_release);
            mk->res_seq     = grp_seq[g];
            served[grp[g]]  = grp_seq[g];
            nmiss_hist[mk->nmiss]++;
        }
        sv_phase.store(0, std::memory_order_relaxed);

        const double us = moe_hybrid_us(t0);
        n_requests += 1 + ng;
        serve_sum  += us*(1 + ng);
        serve_max   = std::max(serve_max, us);
        if (slow_us > 0 && us > (double) slow_us) {
            LLAMA_LOG_WARN("moe_hybrid: slow host request #%lld: layer %d token %d nmiss %d took %.1f ms (copy-in %.1f, graph compute %.1f, rest %.1f), dma_state %d\n",
                           (long long) n_requests, il, j, nmiss, us/1e3, in_us/1e3, comp_us/1e3, (us - in_us - comp_us)/1e3, dma_state.load());
        }
        nmiss_hist[err == 0 ? nmiss : 0]++;
        active = moe_clock::now();

        // G15: the reply is out; the workers spin until the GPU posts the next layer's request, so let them warm the caches for it (skipped when another request is already waiting)
        if (pf_job) {
            bool waiting = false;
            for (int k = 0; k < GGML_MOE_HYBRID_MAX_WIDTH; ++k) {
                waiting = waiting || mbs[k]->req_seq != served[k];
            }
            const auto tp0 = moe_clock::now();
            const bool ran = lean_team->post(!waiting);
            if (waiting) {
                pf_skipped++;
            } else if (ran) {
                const moe_lean::pf_choice & c = lean_team->last_choice();
                pf_last[(size_t) il + 1].n = c.n;
                for (int k = 0; k < c.n; ++k) {
                    pf_last[(size_t) il + 1].ids[k] = c.ids[k];
                }
                pf_last[(size_t) il + 1].tok = pf_tok_no;
                pf_trig++;
                pf_issued += c.n;
                pf_post_sum += moe_hybrid_us(tp0);
            }
            active = moe_clock::now();
        }

        // the token's inputs are uploaded by now: start the promotion copies queued by on_token
        int queued = 1;
        if (dma_thread_on) {
            if (dma_state.load(std::memory_order_relaxed) == 1 &&
                dma_state.compare_exchange_strong(queued, 3, std::memory_order_acquire)) {
                { std::lock_guard<std::mutex> lk(dma_mtx); } // order the notify after the waiter's predicate check
                dma_cv.notify_one();
            }
        } else if (dma_state.load(std::memory_order_relaxed) == 1 &&
            dma_state.compare_exchange_strong(queued, 2, std::memory_order_acquire)) {
            sv_t_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(moe_clock::now().time_since_epoch()).count(), std::memory_order_relaxed);
            sv_phase.store(2, std::memory_order_relaxed);
            sv_sub.store(21, std::memory_order_relaxed);
            submit_dma();
            sv_sub.store(22, std::memory_order_relaxed);
            ggml_backend_cuda_event_record_aux(cuda, ev);
            sv_sub.store(23, std::memory_order_relaxed);
            ggml_backend_cuda_aux_flush(cuda);
            sv_sub.store(24, std::memory_order_relaxed);
            n_dma_engine++;
            dma_submit_sum += moe_hybrid_us(active);
            dma_submit_max  = std::max(dma_submit_max, moe_hybrid_us(active));
            if (moe_hybrid_us(active) > 5000.0) {
                LLAMA_LOG_WARN("moe_hybrid: slow DMA submission #%lld took %.1f ms\n", (long long) n_dma_engine, moe_hybrid_us(active)/1e3);
            }
            dma_state.store(0, std::memory_order_release);
            sv_phase.store(0, std::memory_order_relaxed);
            active = moe_clock::now();
        }
    }
}

void moe_hybrid_engine::dma_loop() {
    std::unique_lock<std::mutex> lk(dma_mtx);
    for (;;) {
        dma_cv.wait(lk, [&] { return dma_stop || dma_state.load(std::memory_order_acquire) == 3; });
        if (dma_state.load(std::memory_order_acquire) == 3) {
            lk.unlock();
            const auto t0 = moe_clock::now();
            submit_dma();
            ggml_backend_cuda_event_record_aux(cuda, ev);
            ggml_backend_cuda_aux_flush(cuda);
            n_dma_engine++;
            const double us = moe_hybrid_us(t0);
            dma_submit_sum += us;
            dma_submit_max  = std::max(dma_submit_max, us);
            bulk_dma.store(false, std::memory_order_release);
            dma_state.store(0, std::memory_order_release);
            lk.lock();
            continue;
        }
        if (dma_stop) {
            break;
        }
    }
}

// Opt-in diagnostics. Polls the mailbox every 2 ms; when the same request stays unanswered for wd_ms it reports once, with the
// phase of the host engine thread. A device-side wait times out (and traps the context) after 500 ms; this says WHERE the host was.
void moe_hybrid_engine::watchdog() {
    int32_t  last_req[GGML_MOE_HYBRID_MAX_WIDTH]  = {};
    moe_clock::time_point since[GGML_MOE_HYBRID_MAX_WIDTH];
    bool     reported[GGML_MOE_HYBRID_MAX_WIDTH]      = {};
    bool     reported_pend[GGML_MOE_HYBRID_MAX_WIDTH] = {};
    int64_t  nodes_at_since[GGML_MOE_HYBRID_MAX_WIDTH] = {};
    for (auto & s : since) {
        s = moe_clock::now();
    }
    uint64_t hb_last  = 0;
    auto     hb_t     = moe_clock::now();
    while (!wd_stop.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        {   // keep the heartbeat age current even when no request is pending
            const uint64_t hb = sv_spins.load(std::memory_order_relaxed);
            if (hb != hb_last) {
                hb_last = hb;
                hb_t    = moe_clock::now();
            }
        }
        for (int j = 0; j < GGML_MOE_HYBRID_MAX_WIDTH; ++j) {
            ggml_moe_hybrid_mailbox * m = mbs[j];
            const int32_t req = m->req_seq;
            const int32_t res = m->res_seq;
            if (req != last_req[j]) {
                last_req[j] = req;
                since[j]    = moe_clock::now();
                reported[j] = false;
                reported_pend[j] = false;
                nodes_at_since[j] = ggml_backend_cuda_dbg_nodes_launched();
            }
            if (req == res) {
                continue;
            }
            const double pend_ms = moe_hybrid_us(since[j])/1e3;
            if (pend_ms > wd_max_ms) {
                wd_max_ms = pend_ms;
            }
            if (pend_ms >= 5.0 && !reported_pend[j]) {
                reported_pend[j] = true;
                wd_n_pend++;
            }
            if (pend_ms >= (double) wd_ms && !reported[j]) {
                reported[j] = true;
                const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(moe_clock::now().time_since_epoch()).count();
                // heartbeat age: how long ago the request loop last counted. Huge while the phase is 0 means the engine thread is NOT RUNNING
                // (descheduled); small means it is polling but does not see the request.
                const uint64_t hb_now = sv_spins.load(std::memory_order_relaxed);
                double hb_age_ms = 0.0;
                if (hb_now != hb_last) {
                    hb_last = hb_now;
                    hb_t    = moe_clock::now();
                } else {
                    hb_age_ms = moe_hybrid_us(hb_t)/1e3;
                }
                LLAMA_LOG_WARN("%s: moe_hybrid watchdog: token %d request %d unanswered for %.1f ms (res_seq %d, layer %d, nmiss %d); host engine phase %d.%d "
                               "for %.1f ms (last request seen %d), heartbeat age %.1f ms, dma_state %d, stop %d, wake_gen %u\n", __func__,
                               j, (int) req, pend_ms, (int) res, (int) m->layer, (int) m->nmiss, sv_phase.load(), sv_sub.load(),
                               (double) (now_ns - sv_t_ns.load())/1e6, (int) sv_seq.load(), hb_age_ms, dma_state.load(), (int) stop.load(),
                               (unsigned) wake_gen.load());
                LLAMA_LOG_WARN("%s: moe_hybrid watchdog (cont.): promotion copy index being submitted %d, graph nodes launched since the request went pending %lld, "
                               "main thread inside a graph compute %d\n", __func__, ggml_backend_cuda_dbg_aux_idx(),
                               (long long) (ggml_backend_cuda_dbg_nodes_launched() - nodes_at_since[j]), ggml_backend_cuda_dbg_in_compute());
            }
        }
    }
}

// The candidate scan of the policy: per layer the best uncached experts (EMA + tie-break, descending) against the worst cached ones (ascending), paired while the gain is
// positive, then the `budget` largest gains over all layers. Reads ema / tie / slot_of, writes only `out`.
// slots per layer for the current n_slot (see the members): the file's weights^alpha shared out over n_slot*n_layer slots, each layer within [split_min, split_max] and at most n_expert;
// the same procedure as split_from_weights() of tools/analyze-policy-replay.py, which scored it by exact replay of this policy
void moe_hybrid_engine::split_for(int slots, std::vector<int> & out, bool log) const {
    out.assign((size_t) n_layer, slots);
    if (!split_path.empty()) {
        const std::vector<double> w(split_w.begin(), split_w.begin() + std::min(split_w.size(), (size_t) n_layer));
        const int64_t total = (int64_t) slots*n_layer;
        const int     lo    = std::max(1, std::min(split_min, n_expert));
        const int     hi    = std::max(lo, std::min(split_max, n_expert));
        if ((int) w.size() != n_layer || total < (int64_t) lo*n_layer || total > (int64_t) hi*n_layer) {
            if (log) {
                LLAMA_LOG_WARN("%s: moe_hybrid: LLAMA_MOE_HYBRID_SPLIT=%s unusable (%zu weights for %d layers, or %d slots per layer outside [%d, %d]); uniform split\n", __func__,
                           split_path.c_str(), w.size(), n_layer, slots, lo, hi);
            }
        } else {
            std::vector<double> wa((size_t) n_layer);
            for (int l = 0; l < n_layer; ++l) {
                wa[(size_t) l] = std::pow(std::max(w[(size_t) l], 0.0) + 1e-9, split_alpha);
            }
            std::vector<double> alloc((size_t) n_layer, 0.0);
            std::vector<char>   active((size_t) n_layer, 1);
            double              free_slots = (double) (total - (int64_t) lo*n_layer);
            const double        cap = (double) (hi - lo);
            for (int iter = 0; iter < 20; ++iter) {
                double sum = 0.0;
                for (int l = 0; l < n_layer; ++l) {
                    sum += active[(size_t) l] ? wa[(size_t) l] : 0.0;
                }
                std::vector<double> want((size_t) n_layer, 0.0);
                bool any_over = false;
                for (int l = 0; l < n_layer; ++l) {
                    if (active[(size_t) l] && sum > 0.0) {
                        want[(size_t) l] = wa[(size_t) l]/sum*free_slots;
                        any_over = any_over || want[(size_t) l] > cap - alloc[(size_t) l];
                    }
                }
                if (!any_over) {
                    for (int l = 0; l < n_layer; ++l) {
                        alloc[(size_t) l] += want[(size_t) l];
                    }
                    break;
                }
                double used = 0.0;
                for (int l = 0; l < n_layer; ++l) {
                    if (active[(size_t) l] && want[(size_t) l] > cap - alloc[(size_t) l]) {
                        alloc[(size_t) l] = cap;
                        active[(size_t) l] = 0;
                    }
                    used += alloc[(size_t) l];
                }
                free_slots = (double) (total - (int64_t) lo*n_layer) - used;
            }
            int64_t sum_i = 0;
            std::vector<double> frac((size_t) n_layer);
            for (int l = 0; l < n_layer; ++l) {
                const double s = (double) lo + alloc[(size_t) l];
                out[(size_t) l] = (int) std::floor(s);
                frac[(size_t) l] = s - std::floor(s);
                sum_i += out[(size_t) l];
            }
            std::vector<int> ord((size_t) n_layer);
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return frac[(size_t) a] > frac[(size_t) b]; });
            for (int64_t i = 0, rem = total - sum_i; i < rem; ++i) {
                out[(size_t) ord[(size_t) (i % n_layer)]] += 1;
            }
            int mn = 1 << 30, mx = 0;
            for (int l = 0; l < n_layer; ++l) {
                out[(size_t) l] = std::min(out[(size_t) l], n_expert);
                mn = std::min(mn, out[(size_t) l]);
                mx = std::max(mx, out[(size_t) l]);
            }
            if (log) {
                LLAMA_LOG_INFO("%s: moe_hybrid: non-uniform slot split from %s (alpha %.2f): %d .. %d slots per layer, %d on average\n", __func__, split_path.c_str(), split_alpha, mn, mx, slots);
            }
        }
    }
}

void moe_hybrid_engine::compute_split() {
    split_for(n_slot, slots_l, true);
    slot_off.assign((size_t) n_layer + 1, 0);
    for (int l = 0; l < n_layer; ++l) {
        slot_off[(size_t) l + 1] = slot_off[(size_t) l] + (size_t) slots_l[(size_t) l];
    }
}

void moe_hybrid_engine::compute_pairs(std::vector<moe_hybrid_pair> & out) const {
    out.clear();
    for (int l = 0; l < n_layer; ++l) {
        double cs[MOE_HYBRID_K]; int ce[MOE_HYBRID_K]; int nc = 0; // best uncached, score desc
        double vs[MOE_HYBRID_K]; int ve[MOE_HYBRID_K]; int nv = 0; // worst cached, score asc
        const size_t base = (size_t) l*n_expert;
        for (int e = 0; e < n_expert; ++e) {
            const double s = ema[base + e] + tie[base + e];
            if (slot_of[base + e] < 0) {
                if (recency && !last_sel[base + e]) {
                    continue;
                }
                int p;
                if (nc < MOE_HYBRID_K) {
                    p = nc++;
                } else if (s > cs[MOE_HYBRID_K - 1]) {
                    p = MOE_HYBRID_K - 1;
                } else {
                    continue;
                }
                while (p > 0 && cs[p - 1] < s) {
                    cs[p] = cs[p - 1];
                    ce[p] = ce[p - 1];
                    --p;
                }
                cs[p] = s;
                ce[p] = e;
            } else {
                int p;
                if (nv < MOE_HYBRID_K) {
                    p = nv++;
                } else if (s < vs[MOE_HYBRID_K - 1]) {
                    p = MOE_HYBRID_K - 1;
                } else {
                    continue;
                }
                while (p > 0 && vs[p - 1] > s) {
                    vs[p] = vs[p - 1];
                    ve[p] = ve[p - 1];
                    --p;
                }
                vs[p] = s;
                ve[p] = e;
            }
        }
        const int n = std::min(nc, nv);
        for (int k = 0; k < n; ++k) {
            const double gain = cs[k] - vs[k];
            if (!(gain > 0.0)) {
                break;
            }
            out.push_back({ gain, l, ce[k], ve[k] });
        }
    }
    const int cap = budget > 0 ? budget*std::max(1, scan_mult) : budget;
    if (cap > 0 && (int) out.size() > cap) {
        std::stable_sort(out.begin(), out.end(), [](const moe_hybrid_pair & a, const moe_hybrid_pair & b) {
            return a.gain > b.gain;
        });
        out.resize(cap);
    }
}

// G1: swaps for tier 1. Candidates are the best experts held by neither tier, victims the worst tier-1 experts; an expert that the main cache holds too goes first.
void moe_hybrid_engine::compute_pairs1(std::vector<moe_hybrid_pair> & out) const {
    out.clear();
    for (int l = 0; l < n_layer; ++l) {
        double cs[MOE_HYBRID_K]; int ce[MOE_HYBRID_K]; int nc = 0;
        double vs[MOE_HYBRID_K]; int ve[MOE_HYBRID_K]; int nv = 0;
        const size_t base = (size_t) l*n_expert;
        for (int e = 0; e < n_expert; ++e) {
            const size_t i = base + e;
            double s = ema[i] + tie[i];
            int    p;
            if (slot1_of[i] < 0) {
                if (slot_of[i] >= 0) {
                    continue;
                }
                if (nc < MOE_HYBRID_K) {
                    p = nc++;
                } else if (s > cs[MOE_HYBRID_K - 1]) {
                    p = MOE_HYBRID_K - 1;
                } else {
                    continue;
                }
                while (p > 0 && cs[p - 1] < s) {
                    cs[p] = cs[p - 1];
                    ce[p] = ce[p - 1];
                    --p;
                }
                cs[p] = s;
                ce[p] = e;
            } else {
                if (slot_of[i] >= 0) {
                    s = -1e30;
                }
                if (nv < MOE_HYBRID_K) {
                    p = nv++;
                } else if (s < vs[MOE_HYBRID_K - 1]) {
                    p = MOE_HYBRID_K - 1;
                } else {
                    continue;
                }
                while (p > 0 && vs[p - 1] > s) {
                    vs[p] = vs[p - 1];
                    ve[p] = ve[p - 1];
                    --p;
                }
                vs[p] = s;
                ve[p] = e;
            }
        }
        const int n = std::min(nc, nv);
        for (int k = 0; k < n; ++k) {
            const double gain = cs[k] - vs[k];
            if (!(gain > 0.0)) {
                break;
            }
            out.push_back({ gain, l, ce[k], ve[k] });
        }
    }
    const int cap = g1_budget > 0 ? g1_budget*std::max(1, scan_mult) : g1_budget;
    if (cap > 0 && (int) out.size() > cap) {
        std::stable_sort(out.begin(), out.end(), [](const moe_hybrid_pair & a, const moe_hybrid_pair & b) {
            return a.gain > b.gain;
        });
        out.resize(cap);
    }
}

void moe_hybrid_engine::scan_loop() {
#ifdef _WIN32
    if (scan_cpu >= 0 && scan_cpu < 64) {
        if (SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << scan_cpu) == 0) {
            LLAMA_LOG_WARN("%s: moe_hybrid: scan helper could not be pinned to CPU %d (%lu), left unpinned\n", __func__, scan_cpu, (unsigned long) GetLastError());
        }
    }
#endif
    std::unique_lock<std::mutex> lk(scan_mtx);
    for (;;) {
        scan_cv.wait(lk, [&] { return scan_stop || scan_req; });
        if (scan_req) {
            scan_req = false;
            lk.unlock();
            compute_pairs(scan_out);
            if (g1_slots > 0 && g1_budget != 0) {
                compute_pairs1(scan_out1);
            }
            scan_busy.store(0, std::memory_order_release);
            lk.lock();
            continue;
        }
        if (scan_stop) {
            break;
        }
    }
}

// asks for a scan against the current state; in mode 1 the same scan runs inline (the reference), in mode 2 on the helper
void moe_hybrid_engine::start_scan() {
    scan_have  = true;
    scan_have1 = true;
    if (scan_mode == 1 || !scan_th.joinable()) {
        compute_pairs(scan_out);
        if (g1_slots > 0 && g1_budget != 0) {
            compute_pairs1(scan_out1);
        }
        return;
    }
    scan_busy.store(1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(scan_mtx);
        scan_req = true;
    }
    scan_cv.notify_one();
}

// G31s: fold the routing of K prompt tokens into the EMA as K decoded tokens would (ids: [K][n_layer][n_used], -1 = no entry)
void moe_hybrid_engine::seed(const int32_t * ids, int K) {
    if (K <= 0) {
        return;
    }
    join_scan();   // the helper's scan of the previous token reads the EMA
    const double decay = 1.0 - lambda;
    double scale = 1.0;
    for (int r = 0; r < K; ++r) {
        scale *= lambda;
    }
    for (double & v : ema) {
        v *= scale;
    }
    if (recency) {
        std::fill(last_sel.begin(), last_sel.end(), (uint8_t) 0);
    }
    for (int r = 0; r < K; ++r) {
        double wgt = decay;
        for (int q = r + 1; q < K; ++q) {
            wgt *= lambda;
        }
        for (int l = 0; l < n_layer; ++l) {
            for (int k = 0; k < n_used; ++k) {
                const int e = ids[((size_t) r*n_layer + l)*n_used + k];
                if (e < 0 || e >= n_expert) {
                    continue;
                }
                const size_t i = (size_t) l*n_expert + e;
                ema[i] += wgt;
                if (recency && r == K - 1) {
                    last_sel[i] = 1;
                }
            }
        }
    }
}

void moe_hybrid_engine::join_scan() {
    if (!scan_th.joinable()) {
        return;
    }
    uint32_t spins = 0;
    while (scan_busy.load(std::memory_order_acquire) != 0) {
        MOE_HYBRID_PAUSE();
        if ((++spins & 0xFFFF) == 0) {
            std::this_thread::yield();
        }
    }
}

void moe_hybrid_engine::on_token(int n_new) {
    bool swap_release = false;   // a swap batch was queued: the copy thread takes it at the end
#ifdef _WIN32
    if (main_cpu >= 0 && !main_pinned) {
        main_pinned = true;
        if (main_cpu < 64 && SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << main_cpu) != 0) {
            LLAMA_LOG_INFO("%s: moe_hybrid: the decoding thread is pinned to logical CPU %d\n", __func__, main_cpu);
        } else {
            LLAMA_LOG_WARN("%s: moe_hybrid: could not pin the decoding thread to logical CPU %d\n", __func__, main_cpu);
        }
    }
#endif
    wake();
    const auto t0 = moe_clock::now();

    // the previous token's graph (and every host reply it waited for) is complete after this
    ggml_backend_synchronize(cuda);

    // copies the engine did not take (no host request since they were queued) are submitted here
    const auto t_settle0 = moe_clock::now();
    const int  settle_st0 = dma_state.load(std::memory_order_acquire);
    // H104: the copy thread is submitting a regrow's batch (thousands of regions, ~140 ms): this token neither waits for it nor publishes or promotes anything
    const bool bulk_busy = bulk_dma.load(std::memory_order_acquire) && settle_st0 >= 2;
    for (int st = bulk_busy ? 0 : dma_state.load(std::memory_order_acquire); st != 0; st = dma_state.load(std::memory_order_acquire)) {
        int queued = 1;
        if (st == 1 && dma_state.compare_exchange_strong(queued, 2, std::memory_order_acquire)) {
            submit_dma();
            ggml_backend_cuda_event_record_aux(cuda, ev);
            ggml_backend_cuda_aux_flush(cuda);
            n_dma_main++;
            dma_state.store(0, std::memory_order_release);
            break;
        }
        MOE_HYBRID_PAUSE();
    }
    {
        static const bool settle_diag = getenv("LLAMA_LM_LOG") != nullptr;
        const double us_settle = moe_hybrid_us(t_settle0);
        if (settle_diag && us_settle > 1000.0) {
            LLAMA_LOG_WARN("%s: moe_hybrid: on_token waited %.1f ms for the DMA state (it was %d)\n", __func__, us_settle/1e3, settle_st0);
        }
    }

    // the helper's scan of the previous token must be finished before the EMA (which it reads) changes
    {
        const auto tj = moe_clock::now();
        join_scan();
        ot_join += moe_hybrid_us(tj);
    }

    const auto tA = moe_clock::now();
    // timeline of that graph in us (globaltimer ns in the mailbox, diagnostics only)
    double span = 0.0, stall = 0.0, hserve = 0.0, rt = 0.0, attn = 0.0, ovl = 0.0, ydl = 0.0, gap = -1.0;
    int    ml   = 0;
    bool   prof = false;
    {
        const uint64_t (* P)[5] = mb->prof;
        int first = -1;
        int prev  = -1;
        for (int l = 0; l < n_layer; ++l) {
            if (P[l][0] == 0 || P[l][2] == 0) {
                continue;
            }
            if (first < 0) {
                first = l;
            } else {
                attn += (double) (int64_t) (P[l][0] - P[prev][2]);
            }
            ovl   += (double) (int64_t) (P[l][1] - P[l][0]);
            stall += (double) (int64_t) (P[l][2] - P[l][1]);
            if (P[l][3] != 0) {
                hserve += (double) P[l][3];
                rt     += (double) (int64_t) (P[l][2] - P[l][0]);
                if (P[l][4] >= P[l][2]) {
                    ydl += (double) (int64_t) (P[l][4] - P[l][2]);
                }
                ml++;
            }
            prev = l;
        }
        if (first >= 0) {
            prof = true;
            span = (double) (int64_t) (P[prev][2] - P[first][0]);
            if (prev_end != 0) {
                gap = (double) (int64_t) (P[first][0] - prev_end)*1e-3;
            }
            prev_end = P[prev][2];
            span *= 1e-3; stall *= 1e-3; hserve *= 1e-3; rt *= 1e-3; attn *= 1e-3; ovl *= 1e-3; ydl *= 1e-3;
            for (int j = 0; j < GGML_MOE_HYBRID_MAX_WIDTH; ++j) {
                memset(mbs[j]->prof, 0, sizeof(mbs[j]->prof));
            }
        }
    }
    const auto tB = moe_clock::now();
    int  hits    = 0;
    int  hits1   = 0;
    int  lookups = 0;
    bool have    = false;
    const double decay = 1.0 - lambda;
    // rows: the token rows of the graph that just ran (one for a plain decode step, 1 + drafts for an MTP verify step). A row counts when any layer wrote it. The EMA takes
    // them in order, ema = lambda^rows*ema + sum_r decay*lambda^(rows-1-r)*[selected in row r], which for one row is exactly the single-token update.
    int rows_valid = 0;
    {
        bool row_has[GGML_MOE_HYBRID_MAX_WIDTH] = {};
        for (int r = 0; r < prev_w && r < GGML_MOE_HYBRID_MAX_WIDTH; ++r) {
            const int32_t * tb = trace + (size_t) r*trace_stride;
            for (int l = 0; l < n_layer; ++l) {
                if (tb[(size_t) l*GGML_MOE_HYBRID_MAX_USED] >= 0) {
                    row_has[r] = true;
                    break;
                }
            }
            rows_valid += row_has[r] ? 1 : 0;
        }
        if (rows_valid > 0) {
            have = true;
            double scale = 1.0;
            for (int r = 0; r < rows_valid; ++r) {
                scale *= lambda;
            }
            for (double & v : ema) {
                v *= scale;
            }
            if (recency) {
                std::fill(last_sel.begin(), last_sel.end(), (uint8_t) 0);
            }
            int ri = 0;
            for (int r = 0; r < prev_w && r < GGML_MOE_HYBRID_MAX_WIDTH; ++r) {
                if (!row_has[r]) {
                    continue;
                }
                double wgt = decay;
                for (int q = ri + 1; q < rows_valid; ++q) {
                    wgt *= lambda;
                }
                const int32_t * tb = trace + (size_t) r*trace_stride;
                if (trace_fp != nullptr) {
                    const int32_t tok = (int32_t) (n_rows + ri);
                    fwrite(&tok, sizeof(int32_t), 1, trace_fp);
                    fwrite(tb, sizeof(int32_t), (size_t) n_layer*GGML_MOE_HYBRID_MAX_USED, trace_fp);
                }
                ++ri;
                for (int l = 0; l < n_layer; ++l) {
                    const int32_t * tr = tb + (size_t) l*GGML_MOE_HYBRID_MAX_USED;
                    if (tr[0] < 0) {
                        continue;
                    }
                    for (int k = 0; k < n_used; ++k) {
                        const int e = tr[k];
                        if (e < 0 || e >= n_expert) {
                            GGML_ABORT("moe_hybrid: corrupt routing trace (token row %d, layer %d, entry %d = %d)", r, l, k, e);
                        }
                        const size_t i = (size_t) l*n_expert + e;
                        lookups++;
                        hits += map[i] >= 0;
                        hits1 += map[i] < 0 && g1_slots > 0 && map1[i] >= 0;
                        if (rl.on && map[i] < 0) {
                            rl.n_miss.fetch_add(1, std::memory_order_relaxed);
                            rl.n_miss_locked.fetch_add(rl.locked[i].load(std::memory_order_relaxed), std::memory_order_relaxed);
                        }
                        ema[i] += wgt;
                        if (recency) {
                            last_sel[i] = 1;
                        }
                    }
                }
            }
        }
    }
    std::fill(trace, trace + (size_t) GGML_MOE_HYBRID_MAX_WIDTH*trace_stride, -1);
    prev_w = std::max(1, std::min(n_new, (int) GGML_MOE_HYBRID_MAX_WIDTH));
    scan_mult = prev_w;

    if (rl.on) {
        rl.pause.store(false, std::memory_order_relaxed);
        if (have && rl.want_snap.load(std::memory_order_acquire)) {
            rl.snap_ema = ema;
            for (size_t i = 0; i < slot_of.size(); ++i) {
                rl.snap_vram[i] = slot_of[i] >= 0 ? 1 : 0;
            }
            rl.want_snap.store(false, std::memory_order_relaxed);
            rl.have_snap.store(true, std::memory_order_release);
        }
    }

    const auto tC = moe_clock::now();
    int  n_prom = 0;
    bool waited = false;
    if (bulk_busy) {
        waited = true;
    } else if (!pending.empty()) {
        if (!ggml_backend_cuda_event_ready(ev)) {
            waited = true;
        } else {
            static const bool pub_verify = moe_hybrid_env_int("LLAMA_MOE_HYBRID_PUBLISH_VERIFY", 0) != 0;
            if (pub_verify) {
                // test: whatever is published must already be in the slot, byte for byte (the event has completed, so the copies out of the aux stream are done)
                int64_t bad = 0;
                std::vector<char> buf;
                for (const moe_hybrid_promo & p : pending) {
                    const ggml_tensor * dst[3] = { c_up[p.l], c_gate[p.l], c_down[p.l] };
                    const ggml_tensor * src[3] = { h_up[p.l], h_gate[p.l], h_down[p.l] };
                    for (int k = 0; k < 3; ++k) {
                        buf.resize(src[k]->nb[2]);
                        ggml_backend_tensor_get(dst[k], buf.data(), (size_t) (slot_ptr(p.l, k, p.s) - (char *) dst[k]->data), src[k]->nb[2]);
                        bad += memcmp(buf.data(), (const char *) src[k]->data + (size_t) p.e*src[k]->nb[2], src[k]->nb[2]) != 0;
                    }
                }
                pub_checked += (int64_t) pending.size();
                pub_differ  += bad;
                if (pending.size() > 64 || bad != 0) {
                    LLAMA_LOG_WARN("%s: moe_hybrid: publish verify: %lld slots published, %lld banks differ from the host\n", __func__, (long long) pending.size(), (long long) bad);
                }
            }
            for (const moe_hybrid_promo & p : pending) {
                map[(size_t) p.l*n_expert + p.e] = p.s;
            }
            pool_release_pins();
            if (swap_on) {
                for (const moe_hybrid_promo & p : pending) {
                    if (pool->drop(p.l, p.e)) {
                        sw_dropped++;
                    } else if (pool->resident(p.l, p.e)) {
                        sw_drop_refused++;   // still pinned by a host request: it ages out of the pool
                    }
                }
            }
            pending.clear();
            if (stash.on && stash.regrown) {
                stash.on = false;           // every upload that read the stash has completed (the event is ready): the main thread may free it
                stash_free_ok.store(true, std::memory_order_release);
            }
        }
    }

    bool waited1 = false;
    if (bulk_busy) {
        waited1 = true;
    } else if (!pending1.empty()) {
        if (!ggml_backend_cuda_event_ready(ev1)) {
            waited1 = true;
        } else {
            for (const moe_hybrid_promo & p : pending1) {
                map1[(size_t) p.l*n_expert + p.e] = p.s;
            }
            pending1.clear();
        }
    }

    const auto tD = moe_clock::now();
    auto tE = tD;
    auto tF = tD;
    if (have && !waited && budget != 0) {
        if (scan_mode == 0) {
            compute_pairs(pairs);
        } else {
            // lag 1: the pairs scanned at the end of the previous on_token. Nothing but this loop changes slot_of, and the pending promotions were published above,
            // so the victims are still cached (and published) and the candidates still uncached.
            pairs.clear();
            if (scan_have) {
                pairs.swap(scan_out);
            }
            scan_have = false;
        }
        tE = moe_clock::now();
        sw_src.clear();
        sw_size.clear();
        for (const moe_hybrid_pair & c : pairs) {
            const size_t iv = (size_t) c.l*n_expert + c.victim;
            const size_t ic = (size_t) c.l*n_expert + c.cand;
            const int    s  = slot_of[iv];
            GGML_ASSERT(s >= 0 && map[iv] == s && slot_of[ic] < 0);
            map[iv]     = -1;
            slot_of[iv] = -1;
            slot_of[ic] = s;
            slot_expert[slot_off[(size_t) c.l] + s] = c.cand;
            pending.push_back({ c.l, c.cand, s });
            if (swap_on) {
                queue_upload(c.l, c.cand, s);   // the copy thread pins the candidate before it submits these
                sw_pairs.push_back({ c.l, c.victim, c.cand });
                const ggml_tensor * h[3] = { h_up[c.l], h_gate[c.l], h_down[c.l] };
                for (int k = 0; k < 3; ++k) {
                    sw_src.push_back(slot_ptr(c.l, k, s));
                    sw_size.push_back(h[k]->nb[2]);
                }
            } else {
                queue_expert(c.l, c.cand, s);
            }
            if (swap_down != 0) {
                const ggml_tensor * h[3] = { h_up[c.l], h_gate[c.l], h_down[c.l] };
                for (int k = 0; k < 3; ++k) {
                    dn_src.push_back(slot_ptr(c.l, k, s));
                    dn_size.push_back(h[k]->nb[2]);
                }
            }
        }
        if (swap_on && !sw_pairs.empty()) {
            swap_back_issue();              // before the token's graph: nothing reads the victims' slots any more
            // the victims' bytes are on their way: a host request for one of them waits for its put (briefly, then reads it itself) instead of reading the model file at once
            for (const swap_pair & p : sw_pairs) {
                sw_reserved += pool->reserve(p.l, p.victim) ? 1 : 0;
            }
        }
        if ((swap_down == 4 || swap_down == 5) && !dn_src.empty()) {
            swap_issue();
            dn_src.clear();
            dn_size.clear();
            dn_early = true;
        }
        if (!pairs.empty()) {
            if (swap_on && dma_thread_on && !sw_pairs.empty()) {
                swap_release = true;   // handed to the copy thread at the end of on_token (after the log line, which reads the swap counters)
            } else {
                dma_state.store(1, std::memory_order_release);
            }
        }
        n_prom = (int) pairs.size();
        tF = moe_clock::now();
    }
    if (g1_slots > 0 && g1_budget != 0 && have && !waited1) {
        // tier 1: the pairs of the same lag-1 scan; the main cache's apply above may have taken a candidate, which is then skipped
        if (scan_mode == 0) {
            compute_pairs1(pairs1);
        } else {
            pairs1.clear();
            if (scan_have1) {
                pairs1.swap(scan_out1);
            }
            scan_have1 = false;
        }
        int n1 = 0;
        for (const moe_hybrid_pair & c : pairs1) {
            const size_t iv = (size_t) c.l*n_expert + c.victim;
            const size_t ic = (size_t) c.l*n_expert + c.cand;
            if (slot_of[ic] >= 0 || slot1_of[ic] >= 0 || slot1_of[iv] < 0) {
                g1_n_skip++;
                continue;
            }
            const int s = slot1_of[iv];
            GGML_ASSERT(map1[iv] == s);
            map1[iv]     = -1;
            slot1_of[iv] = -1;
            slot1_of[ic] = s;
            slot1_expert[(size_t) c.l*g1_slots + s] = c.cand;
            pending1.push_back({ c.l, c.cand, s });
            queue_expert1(c.l, c.cand, s);
            n1++;
        }
        if (n1 > 0) {
            dma_state.store(1, std::memory_order_release);
            g1_n_prom += n1;
        }
    }
    if (g1_slots > 0 && lean_pf_k > 0) {
        refresh_pfmap();
    }
    if (scan_mode != 0 && have && budget != 0) {
        start_scan();   // against the state after this apply, for the next token
        tF = moe_clock::now();
    }
    if (xd_ntok > 0) {
        const int32_t idx = (int32_t) (n_rows + (have ? rows_valid : 0));   // the stats block below adds rows_valid; the step about to run is the next row
        ggml_backend_tensor_set(state, &idx, 12*sizeof(int32_t), sizeof(int32_t));
    }

    const double us = moe_hybrid_us(t0);
    if (have) {
        auto dur = [](moe_clock::time_point a, moe_clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
        ot_sync     += dur(t0, tA);
        ot_timeline += dur(tA, tB);
        ot_ema      += dur(tB, tC);
        ot_pending  += dur(tC, tD);
        ot_scan     += dur(tD, tE);
        ot_apply    += dur(tE, tF);
    }
    if (prof) {
        n_prof++;
        n_ml       += ml;
        span_sum   += span;
        stall_sum  += stall;
        hserve_sum += hserve;
        rt_sum     += rt;
        ydl_sum    += ydl;
        attn_sum   += attn;
        ovl_sum    += ovl;
        // a longer gap spans a prompt, a warmup or a run boundary rather than one token step
        if (gap >= 0.0 && gap < 50000.0) {
            n_gap++;
            gap_sum += gap;
        }
    }
    if (have) {
        n_tokens++;
        n_rows       += rows_valid;
        n_hits       += hits;
        n_hits_t1    += hits1;
        n_lookups    += lookups;
        n_promotions += n_prom;
        n_waits      += waited;
        on_token_sum += us;
        on_token_max  = std::max(on_token_max, us);
        if (log) {
            char swp[320] = "";
            if (swap_down != 0) {     // sums so far
                snprintf(swp, sizeof(swp), ",\"dn_batches\":%lld,\"dn_timed\":%lld,\"dn_bytes\":%lld,\"dn_up_ms\":%.3f,\"dn_down_ms\":%.3f,\"dn_joint_ms\":%.3f,\"dn_off_ms\":%.3f,\"dn_wait_ms\":%.3f",
                         (long long) dn_batches, (long long) dn_timed, (long long) dn_bytes, dn_ms[0], dn_ms[1], dn_ms[2], dn_ms[3], dn_wait);
            }
            char pst[1024] = "";
            if (pool) {               // sums so far
                const auto ps = pool->get_stats();
                int n = snprintf(pst, sizeof(pst), ",\"pool_hits\":%llu,\"pool_loads\":%llu,\"pool_read_gb\":%.3f,\"pool_res_gb\":%.3f,\"pool_evict\":%llu,\"pool_wait_ms\":%.1f",
                                 (unsigned long long) ps.hits, (unsigned long long) ps.loads, (double) ps.bytes_read/1e9, (double) ps.resident_bytes/1e9, (unsigned long long) ps.evictions, pool_wait_us/1e3);
                if (swap_on && n > 0 && n < (int) sizeof(pst)) {
                    snprintf(pst + n, sizeof(pst) - n, ",\"sw_back\":%lld,\"sw_late\":%llu,\"sw_drop\":%lld,\"sw_drop_refused\":%lld,\"sw_discarded\":%lld,\"sw_checked\":%lld,\"sw_differ\":%lld,\"sw_wait_ms\":%.1f,\"sw_put_ms\":%.1f,\"sw_read_ms\":%.1f,\"sw_kept\":%lld,\"sw_keep_failed\":%lld,\"sw_keep_ms\":%.1f,\"sw_reserved\":%lld,\"pool_rwait\":%llu,\"pool_takeover\":%llu,\"pool_rwait_ms\":%.1f",
                             (long long) sw_back, (unsigned long long) ps.put_resident, (long long) sw_dropped, (long long) sw_drop_refused, (long long) sw_discarded, (long long) sw_checked, (long long) sw_differ,
                             sw_wait_us/1e3, sw_put_us/1e3, sw_read_us/1e3, (long long) sw_kept, (long long) sw_keep_failed, sw_keep_us/1e3,
                             (long long) sw_reserved, (unsigned long long) ps.reserve_waits, (unsigned long long) ps.reserve_takeovers, ps.reserve_wait_s*1e3);
                }
            }
            if (pub_checked != 0) {
                const size_t n = strlen(pst);
                snprintf(pst + n, sizeof(pst) - n, ",\"pub_checked\":%lld,\"pub_differ\":%lld", (long long) pub_checked, (long long) pub_differ);
            }
            fprintf(log, "{\"t\":%lld,\"hits\":%d,\"lookups\":%d,\"prom\":%d,\"wait\":%d,\"us\":%.1f,"
                         "\"span\":%.1f,\"attn\":%.1f,\"ovl\":%.1f,\"stall\":%.1f,\"hserve\":%.1f,\"rt\":%.1f,\"ydl\":%.1f,\"ml\":%d,\"gap\":%.1f%s%s}\n",
                    (long long) n_tokens - 1, hits, lookups, n_prom, (int) waited, us,
                    span, attn, ovl, stall, hserve, rt, ydl, ml, gap, swp, pst);
            fflush(log);     // a harness reads the file between requests, and a killed server must not lose the last buffer (the first logs lost the tail)
        }
    }
    if (swap_release) {
        // swap: the copy thread takes the batch now, not at the token's first host request (which may already need a victim): it puts the victims first, and a host request
        // for a reserved victim waits for that put (briefly: the copy thread makes CUDA calls)
        dma_state.store(3, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(dma_mtx); }   // order the notify after the waiter's predicate check
        dma_cv.notify_one();
    }
}

void moe_hybrid_engine::shutdown() {
    if (down) {
        return;
    }
    down = true;
    ram_lock_stop();      // first: its thread locks ranges of the model's mapping, which outlives the engine
    wd_stop.store(true);
    if (scan_th.joinable()) {
        {
            std::lock_guard<std::mutex> lk(scan_mtx);
            scan_stop = true;
        }
        scan_cv.notify_one();
        scan_th.join();
    }
    if (wd_th.joinable()) {
        wd_th.join();
        LLAMA_LOG_INFO("%s: moe_hybrid watchdog summary: %lld requests observed pending for 5 ms or more, worst observed pending %.1f ms\n",
                       __func__, (long long) wd_n_pend, wd_max_ms);
    }
    if (th.joinable()) {
        stop.store(true);
        wake();
        th.join();
    }
    if (ahead) {
        ahead->stop();      // it reads the model's mapping
    }
    if (dma_th.joinable()) {
        {
            std::lock_guard<std::mutex> lk(dma_mtx);
            dma_stop = true;
        }
        dma_cv.notify_one();
        dma_th.join();
    }
    // copies still queued would only feed promotions that are never published
    dma_dst.clear();
    dma_src.clear();
    dma_size.clear();
    dn_src.clear();
    dn_size.clear();
    dn_early = false;
    dma_state.store(0);
    if (cuda) {
        ggml_backend_cuda_aux_synchronize(cuda);
    }
    if (sw_buf != nullptr) {
        ggml_backend_cuda_copyback_synchronize(cuda);
        for (const swap_pair & p : sw_pairs) {
            pool->cancel(p.l, p.victim);
        }
        sw_pairs.clear();
        LLAMA_LOG_WARN("%s: moe_hybrid: expert swap: %lld batches, %lld experts copied back (%lld compared with the model file, %lld differ), %lld dropped from the pool when published "
                       "(%lld refused), %lld pairs given up by a resize; copy thread: %.1f ms waiting for copy-backs, %.1f ms putting, %.1f ms pinning candidates; resizes kept %lld experts that left the card in the pool (%lld failed, %.1f ms)\n", __func__,
                       (long long) sw_batches, (long long) sw_back, (long long) sw_checked, (long long) sw_differ, (long long) sw_dropped, (long long) sw_drop_refused,
                       (long long) sw_discarded, sw_wait_us/1e3, sw_put_us/1e3, sw_read_us/1e3, (long long) sw_kept, (long long) sw_keep_failed, sw_keep_us/1e3);
        ggml_backend_buffer_free(sw_buf);
        sw_buf = nullptr;
    }
    if (dn_buf != nullptr) {
        LLAMA_LOG_WARN("%s: moe_hybrid: swap probe mode %d: %lld batches, %.2f GiB copied down; per batch over %lld timed: up %.3f ms, down %.3f ms, both %.3f ms\n", __func__, swap_down,
                       (long long) dn_batches, (double) dn_bytes/1073741824.0, (long long) dn_timed, dn_timed ? dn_ms[0]/dn_timed : 0.0, dn_timed ? dn_ms[1]/dn_timed : 0.0, dn_timed ? dn_ms[2]/dn_timed : 0.0);
        ggml_backend_buffer_free(dn_buf);
        dn_buf = nullptr;
    }
    if (dn_sep != nullptr) {
        ggml_backend_buffer_free(dn_sep);
        dn_sep = nullptr;
    }
    if (g1_slots > 0) {
        const int64_t gn = g1_thr_n.load();
        LLAMA_LOG_INFO("moe_hybrid: tier 1 (device %d, %d slots): %lld lookups hit it (%.4f of all, main cache %.4f), %lld requests (%.2f experts each), G1 thread %.1f us per request, engine waited %.1f us per request after its own host job, "
                       "%lld swaps queued (%lld skipped)\n", g1_device, g1_slots, (long long) n_hits_t1, n_lookups ? (double) n_hits_t1/n_lookups : 0.0, n_lookups ? (double) n_hits/n_lookups : 0.0,
                       (long long) g1_n_req, g1_n_req ? (double) g1_n_hits1/g1_n_req : 0.0, gn ? (double) g1_thr_us.load()/gn : 0.0, g1_n_req ? g1_wait_sum/g1_n_req : 0.0,
                       (long long) g1_n_prom, (long long) g1_n_skip);
        if (gn > 0) {
            LLAMA_LOG_INFO("moe_hybrid: tier 1 request anatomy, mean us over %lld requests: post -> pick-up %.1f, input kernel launch %.1f, graph launch %.1f, result kernel launch %.1f\n", (long long) gn,
                           g1_pick_ns.load()*1e-3/gn, g1_set_ns.load()*1e-3/gn, g1_launch_ns.load()*1e-3/gn, g1_sync_ns.load()*1e-3/gn);
        }
        if (g1_check) {
            LLAMA_LOG_INFO("moe_hybrid: tier-1 check: %lld results compared with the lean host leg, %lld above 5%% relative error, largest %.4f\n", (long long) g1_n_chk, (long long) g1_n_chk_bad, g1_chk_max);
        }
        g1_shutdown();
    }
    if (n_tokens > 0 || n_requests > 0) {
        char hist[256];
        int  off = 0;
        for (int m = 0; m <= n_used && off < (int) sizeof(hist); ++m) {
            off += snprintf(hist + off, sizeof(hist) - off, "%s%lld", m ? "," : "", (long long) nmiss_hist[m]);
        }
        if (n_tokens > 0) {
            LLAMA_LOG_INFO("moe_hybrid: on_token breakdown (scan mode %d), avg us per token: sync + dma wait %.1f (of which helper join %.1f), timeline %.1f, trace + ema %.1f, pending check %.1f, candidate scan %.1f, apply + queue %.1f\n",
                           scan_mode, ot_sync/n_tokens, ot_join/n_tokens, ot_timeline/n_tokens, ot_ema/n_tokens, ot_pending/n_tokens, ot_scan/n_tokens, ot_apply/n_tokens);
        }
        LLAMA_LOG_INFO("moe_hybrid: tokens %lld, hit rate %.4f (%lld/%lld), promotions/token %.2f, pending waits %lld, "
                       "on_token avg %.1f max %.1f us | host requests %lld, serve avg %.1f max %.1f us, nmiss hist [err,1..%d] %s | "
                       "promotion batches engine %lld (submit avg %.1f max %.1f us) main %lld\n",
                       (long long) n_tokens, n_lookups ? (double) n_hits/n_lookups : 0.0, (long long) n_hits, (long long) n_lookups,
                       n_tokens ? (double) n_promotions/n_tokens : 0.0, (long long) n_waits,
                       n_tokens ? on_token_sum/n_tokens : 0.0, on_token_max,
                       (long long) n_requests, n_requests ? serve_sum/n_requests : 0.0, serve_max, n_used, hist,
                       (long long) n_dma_engine, n_dma_engine ? dma_submit_sum/n_dma_engine : 0.0, dma_submit_max, (long long) n_dma_main);
        if (log) {
            fprintf(log, "{\"event\":\"summary\",\"tokens\":%lld,\"hits\":%lld,\"lookups\":%lld,\"promotions\":%lld,\"waits\":%lld,"
                         "\"on_token_avg_us\":%.2f,\"on_token_max_us\":%.1f,\"requests\":%lld,\"serve_avg_us\":%.2f,\"serve_max_us\":%.1f,"
                         "\"nmiss_hist\":[%s],\"dma_engine\":%lld,\"dma_submit_avg_us\":%.2f,\"dma_main\":%lld}\n",
                    (long long) n_tokens, (long long) n_hits, (long long) n_lookups, (long long) n_promotions, (long long) n_waits,
                    n_tokens ? on_token_sum/n_tokens : 0.0, on_token_max, (long long) n_requests,
                    n_requests ? serve_sum/n_requests : 0.0, serve_max, hist,
                    (long long) n_dma_engine, n_dma_engine ? dma_submit_sum/n_dma_engine : 0.0, (long long) n_dma_main);
        }
        char cmp[256];
        off = 0;
        for (int m = 1; m <= n_used && off < (int) sizeof(cmp); ++m) {
            off += snprintf(cmp + off, sizeof(cmp) - off, "%s%.1f", m > 1 ? "," : "",
                            single_n[m] ? compute_sum[m]/single_n[m] : 0.0);
        }
        const double np = n_prof ? (double) n_prof : 1.0;
        LLAMA_LOG_INFO("moe_hybrid: timeline per token over %lld tokens (us): span %.1f = attn %.1f + ovl %.1f + stall %.1f, "
                       "gap %.1f (%lld) | miss layers %.2f, host serve %.1f, publish->result %.1f, result load %.1f | cpu graph avg by miss count [1..%d] %s\n",
                       (long long) n_prof, span_sum/np, attn_sum/np, ovl_sum/np, stall_sum/np,
                       n_gap ? gap_sum/n_gap : -1.0, (long long) n_gap, n_ml/np, hserve_sum/np, rt_sum/np, ydl_sum/np, n_used, cmp);
        if (lean_mode > 0) {
            LLAMA_LOG_INFO("moe_hybrid: lean host leg mode %d: %lld requests through the lean team%s", lean_mode, (long long) n_lean,
                           lean_mode == 2 ? "" : "\n");
            if (lean_mode == 1) {
                char bj[256];
                int  bo = 0;
                for (int r = 1; r <= GGML_MOE_HYBRID_MAX_WIDTH && bo < (int) sizeof(bj); ++r) {
                    bo += snprintf(bj + bo, sizeof(bj) - bo, "%s%d rows: %lld jobs, %.1f us", r > 1 ? "; " : "", r, (long long) batch_n[r], batch_n[r] ? batch_us[r]/batch_n[r] : 0.0);
                }
                LLAMA_LOG_INFO("moe_hybrid: lean jobs (batching %s): %s | multi-row jobs read %lld distinct experts for %lld (row, expert) pairs\n",
                               lean_batch ? "on" : "off", bj, (long long) batch_uniq, (long long) batch_pairs);
            }
            if (lean_mode == 2) {
                LLAMA_LOG_INFO(", each compared bit for bit with the graph: %lld DIFFER\n", (long long) n_lean_bad);
            }
            if (lean_pf_k > 0) {
                LLAMA_LOG_INFO("moe_hybrid: lean prefetch K=%d: %lld post stages (%lld skipped because another request was waiting), %.1f us each on thread 0; %lld experts chosen, %lld of them "
                               "were misses of the next request (precision %.3f); %lld requests had a prediction, %lld of them contained a prefetched expert, %.3f of their %lld misses were prefetched; "
                               "useful prefetches per token %.2f\n",
                               lean_pf_k, (long long) pf_trig, (long long) pf_skipped, pf_trig ? pf_post_sum/pf_trig : 0.0, (long long) pf_issued, (long long) pf_useful,
                               pf_issued ? (double) pf_useful/pf_issued : 0.0, (long long) pf_req_with_set, (long long) pf_req_hit,
                               pf_miss_in_set_reqs ? (double) pf_useful/pf_miss_in_set_reqs : 0.0, (long long) pf_miss_in_set_reqs, n_tokens ? (double) pf_useful/n_tokens : 0.0);
            }
            if (ahead) {
                const moe_ahead::stats a = ahead->get();
                LLAMA_LOG_INFO("moe_hybrid: predicted read-ahead (%d ahead read, %d per layer): %lld tasks (%lld dropped, %.1f us to predict); %lld experts queued, %lld read completely, %lld dropped "
                               "because their layer asked first, %lld already queued or read; %lld chunks (%.1f us each), %.2f GB; %lld checks failed\n",
                               ahead_h, ahead_k, (long long) a.tasks, (long long) a.dropped, a.tasks ? a.predict_us/a.tasks : 0.0, (long long) a.queued, (long long) a.fetched, (long long) a.cancelled,
                               (long long) a.already, (long long) a.chunks, a.chunks ? a.read_us/a.chunks : 0.0, (double) a.bytes/1e9, (long long) a.absent_fail);
                LLAMA_LOG_INFO("moe_hybrid: read-ahead against demand: %lld experts needed from the host, %lld read ahead completely and %lld partly before their layer asked; %lld demand reads "
                               "(%.1f us each)\n", (long long) a.needed, (long long) a.needed_fetched, (long long) a.needed_partial, (long long) a.demands, a.demands ? a.demand_us/a.demands : 0.0);
                LLAMA_LOG_INFO("moe_hybrid: queue correction %s: %lld queued experts chosen again by a newer prediction (%.3f of them needed), %lld removed (%.3f of them needed after all); "
                               "%lld requests held the queue for chunks in flight\n", ahead_correct ? "on" : "off", (long long) a.confirmed, a.confirmed ? (double) a.confirmed_needed/a.confirmed : 0.0,
                               (long long) a.removed, a.removed ? (double) a.removed_needed/a.removed : 0.0, (long long) a.held);
                for (int h = 0; h < moe_ahead::MAX_H; ++h) {
                    const moe_ahead::horizon_stats & s = a.h[h];
                    LLAMA_LOG_INFO("moe_hybrid: ahead %d: %lld predictions, %lld scored; precision %.3f (%lld of %lld chosen were needed), coverage %.3f (of %lld needed), %.3f of the hits read in time\n",
                                   h + 1, (long long) s.predicted, (long long) s.requests, s.chosen ? (double) s.hits/s.chosen : 0.0, (long long) s.hits, (long long) s.chosen,
                                   s.needed ? (double) s.hits/s.needed : 0.0, (long long) s.needed, s.hits ? (double) s.hits_fetched/s.hits : 0.0);
                }
            }
            if (miss_read_min > 0) {
                LLAMA_LOG_INFO("moe_hybrid: batched read of missing experts (>= %d): %lld requests checked (%.1f us each), %lld experts not in memory (%.2f per checked request), "
                               "%lld calls (%.1f us each) for %lld experts, %.2f GB; %lld checks failed\n",
                               miss_read_min, (long long) mr_checked, mr_checked ? mr_check_us/mr_checked : 0.0, (long long) mr_cold, mr_checked ? (double) mr_cold/mr_checked : 0.0,
                               (long long) mr_calls, mr_calls ? mr_read_us/mr_calls : 0.0, (long long) mr_read, (double) mr_bytes/1e9, (long long) mr_fail);
            }
            if (lean_prof && lean_stats.n > 0) {
                LLAMA_LOG_INFO("moe_hybrid: lean team stages (thread 0's view, mean per request over %lld requests, us): quantize x %.2f, up+gate %.2f, swiglu+quantize %.2f, down+sum %.2f\n",
                               (long long) lean_stats.n, lean_stats.a_us/lean_stats.n, lean_stats.b_us/lean_stats.n, lean_stats.c_us/lean_stats.n, lean_stats.d_us/lean_stats.n);
            }
        }
        if (log) {
            fprintf(log, "{\"event\":\"timeline\",\"tokens\":%lld,\"span_us\":%.2f,\"attn_us\":%.2f,\"ovl_us\":%.2f,\"stall_us\":%.2f,"
                         "\"gap_us\":%.2f,\"gaps\":%lld,\"miss_layers\":%.3f,\"hserve_us\":%.2f,\"rt_us\":%.2f,\"ydl_us\":%.2f,\"cpu_graph_us\":[%s]}\n",
                    (long long) n_prof, span_sum/np, attn_sum/np, ovl_sum/np, stall_sum/np,
                    n_gap ? gap_sum/n_gap : -1.0, (long long) n_gap, n_ml/np, hserve_sum/np, rt_sum/np, ydl_sum/np, cmp);
        }
    }
    if (log) {
        fclose(log);
        log = nullptr;
    }
    if (trace_fp) {
        fclose(trace_fp);
        trace_fp = nullptr;
    }
    if (ev) {
        ggml_backend_event_free(ev);
        ev = nullptr;
    }
    if (xd_buf) {
        const int rec = (int) std::min<int64_t>(n_rows, xd_ntok);
        if (FILE * f = fopen(xd_path.c_str(), "wb")) {
            const int32_t hdr[4] = { rec, n_layer, n_embd, 0 };
            fwrite("MOEXD001", 1, 8, f);
            fwrite(hdr, sizeof(int32_t), 4, f);
            fwrite(xd_host, sizeof(float), (size_t) rec*n_layer*n_embd, f);
            fclose(f);
            LLAMA_LOG_INFO("%s: moe_hybrid: wrote the FFN inputs of %d decode steps to %s\n", __func__, rec, xd_path.c_str());
        } else {
            LLAMA_LOG_WARN("%s: moe_hybrid: cannot write %s\n", __func__, xd_path.c_str());
        }
        ggml_backend_cuda_moe_hybrid_set_xdump(nullptr, 0);
        ggml_backend_buffer_free(xd_buf);
        xd_buf = nullptr;
    }
    for (size_t il = 0; il < cache_bufs.size(); ++il) {
        if (cache_bufs[il]) {
            ggml_backend_buffer_free(cache_bufs[il]);
        }
        if (cache_ctxs[il]) {
            ggml_free(cache_ctxs[il]);
        }
    }
    cache_bufs.clear();
    cache_ctxs.clear();
    if (up_on && cuda) {
        ggml_backend_synchronize(cuda);   // unlike cudaFree, unmapping the pool does not wait for the device
    }
    for (up_class_t & c : upc) {
        for (int k = 0; k < 3; ++k) {
            if (c.buf[k]) {
                ggml_backend_buffer_free(c.buf[k]);
                c.buf[k] = nullptr;
            }
        }
    }
    upc.clear();
    if (up_ctx) {
        ggml_free(up_ctx);
        up_ctx = nullptr;
    }
    if (state_buf) {
        ggml_backend_buffer_free(state_buf);
        state_buf = nullptr;
    }
    if (state_ctx) {
        ggml_free(state_ctx);
        state_ctx = nullptr;
    }
    if (host_buf) {
        ggml_backend_buffer_free(host_buf);
        host_buf = nullptr;
    }
    for (const void * p : registered) {
        ggml_backend_cuda_unregister_host_range(p);
    }
    registered.clear();
    if (pool) {
        const auto ps = pool->get_stats();
        LLAMA_LOG_INFO("moe_hybrid: expert pool: %lld host requests waited %.1f ms in total; slices: %llu hits, %llu loads (%.2f GB in %.1f s), %llu evictions, %.2f GB resident\n",
                       (long long) pool_n_req, pool_wait_us/1e3, (unsigned long long) ps.hits, (unsigned long long) ps.loads, (double) ps.bytes_read/1e9, ps.read_s,
                       (unsigned long long) ps.evictions, (double) ps.resident_bytes/1e9);
        pool_pins.clear();
        pool.reset();
    }
    for (ggml_backend_buffer_t b : pool_bufs) {
        ggml_backend_buffer_free(b);
    }
    pool_bufs.clear();
    if (pool_ctx != nullptr) {
        ggml_free(pool_ctx);
        pool_ctx = nullptr;
    }
    cuda = nullptr;
}

static std::mutex                                                     g_moe_hybrid_mtx;
static std::map<ggml_backend_t, std::unique_ptr<moe_hybrid_engine>> g_moe_hybrid_engines;

// One engine per CUDA backend, so one per inference instance (--gpu-instances: one thread, one context and one device each). The thread that built an engine's graphs
// (moe_hybrid_get) is the one that serves it in the _impl calls below; a thread that never built one falls back to the only engine of the process.
static thread_local ggml_backend_t g_moe_hybrid_tl_cuda = nullptr;

static moe_hybrid_engine * moe_hybrid_pick() {
    std::lock_guard<std::mutex> lk(g_moe_hybrid_mtx);
    if (g_moe_hybrid_tl_cuda != nullptr) {
        auto it = g_moe_hybrid_engines.find(g_moe_hybrid_tl_cuda);
        if (it != g_moe_hybrid_engines.end()) {
            return it->second.get();
        }
    }
    return g_moe_hybrid_engines.size() == 1 ? g_moe_hybrid_engines.begin()->second.get() : nullptr;
}

static moe_hybrid_engine * moe_hybrid_get(const llm_graph_context & g, const llama_model & model, int n_slot) {
    ggml_backend_t cuda   = nullptr;
    int            n_cuda = 0;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(g.sched); ++i) {
        ggml_backend_t b = ggml_backend_sched_get_backend(g.sched, i);
        if (ggml_backend_is_cuda(b)) {
            cuda = b;
            n_cuda++;
        }
    }
    if (n_cuda != 1) {
        GGML_ABORT("moe_hybrid: needs exactly one CUDA backend, the scheduler has %d", n_cuda);
    }

    std::lock_guard<std::mutex> lk(g_moe_hybrid_mtx);
    g_moe_hybrid_tl_cuda = cuda;
    auto it = g_moe_hybrid_engines.find(cuda);
    if (it != g_moe_hybrid_engines.end()) {
        // the env value LLAMA_MOE_HYBRID is the slot count the (single) engine was last resized to; an instance thread (--gpu-instances) keeps its count in its own engine
        // a released cache has no slots while the env value keeps the configured count
        if (it->second->model != &model || (!g_moe_hybrid_instance_thread && !it->second->released && it->second->n_slot != n_slot)) {
            GGML_ABORT("moe_hybrid: engine of this backend was created for another model or slot count");
        }
        return it->second.get();
    }
    auto eng = std::make_unique<moe_hybrid_engine>();
    eng->init(g, model, cuda, n_slot);
    return (g_moe_hybrid_engines[cuda] = std::move(eng)).get();
}

// published slot map, refreshed (and the policy stepped) once per decoded step (one token, or a verify step of 1 + drafts tokens)
class llm_graph_input_moe_hybrid : public llm_graph_input_i {
public:
    llm_graph_input_moe_hybrid(moe_hybrid_engine * engine, int n_tokens) : eng(engine), n_tok(n_tokens) {}

    void set_input(const llama_ubatch * ubatch) override {
        eng->on_token((int) ubatch->n_tokens);
        ggml_backend_tensor_set(map, eng->graph_map().data(), 0, ggml_nbytes(map));
    }

    // a graph is built for one width; any other width is a different graph (its own publish / wait ops and mailbox rows)
    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.n_tokens == (uint32_t) n_tok;
    }

    moe_hybrid_engine * eng;
    int                 n_tok;
    ggml_tensor *       map = nullptr; // I32 [n_layer*n_expert]
};

} // namespace

void llama_moe_hybrid_set_instance_thread(bool on) {
    g_moe_hybrid_instance_thread = on;
}

bool llama_moe_hybrid_layer_map_impl(std::vector<int> & eng_of_abs_out) {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    if (eng == nullptr) {
        return false;
    }
    eng_of_abs_out = eng->eng_of_abs;
    return true;
}

void llama_moe_hybrid_hold_cache_impl(bool on) {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    if (eng != nullptr) {
        eng->cache_hold.store(on);
    }
}

bool llama_moe_hybrid_pool_active_impl() {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    return eng != nullptr && eng->up_on && eng->cache_ready() && eng->cuda != nullptr;
}

bool llama_moe_hybrid_pool_window_ok_impl() {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    return eng != nullptr && eng->up_on && eng->cache_ready() && eng->cuda != nullptr && eng->upc.size() == 1;
}

bool llama_moe_hybrid_window_enter_impl(int window_slots, int64_t need_free_bytes, int min_slots, bool to_min, int * slots_before, int * slots_after) {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    if (eng == nullptr || !eng->cache_ready() || eng->cuda == nullptr) {
        return false;
    }
    if (slots_before != nullptr) {
        *slots_before = eng->n_slot;
    }
    const bool ok = eng->window_enter(window_slots, need_free_bytes, min_slots, to_min);
    if (slots_after != nullptr) {
        *slots_after = eng->n_slot;
    }
    return ok;
}

void llama_moe_hybrid_window_keep_impl(const ggml_tensor * const * slot_up_bank, int n) {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    if (eng == nullptr || !eng->up_on || n > eng->up_window) {
        return;
    }
    eng->up_left.assign((size_t) std::max(n, 0), -1);
    for (int ws = 0; ws < n; ++ws) {
        for (int il = 0; il < eng->n_layer; ++il) {
            if (slot_up_bank[ws] != nullptr && eng->h_up[(size_t) il] == slot_up_bank[ws]) {
                eng->up_left[(size_t) ws] = il;
                break;
            }
        }
    }
}

void llama_moe_hybrid_window_leave_impl(bool compact_now) {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    if (eng == nullptr || !eng->up_on) {
        return;
    }
    eng->window_leave();
    if (compact_now && eng->up_slack() && !llama_moe_hybrid_resize_impl(eng->n_slot)) {
        LLAMA_LOG_WARN("%s: moe_hybrid: the window units could not be given back yet\n", __func__);
    }
}

bool llama_moe_hybrid_window_bind_impl(const ggml_tensor * host_bank, int window_slot, ggml_backend_buffer_t * buf, void ** addr) {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    if (eng == nullptr || !eng->up_on || eng->upc.size() != 1 || window_slot < 0 || window_slot >= eng->up_window) {
        return false;
    }
    const auto & c = eng->upc[0];
    for (int il = 0; il < eng->n_layer; ++il) {
        const ggml_tensor * h[3] = { eng->h_up[(size_t) il], eng->h_gate[(size_t) il], eng->h_down[(size_t) il] };
        for (int k = 0; k < 3; ++k) {
            if (h[k] != host_bank) {
                continue;
            }
            if (host_bank->ne[2] != eng->n_expert || host_bank->nb[2] != c.ub[k]) {
                return false;
            }
            *buf  = c.buf[k];
            *addr = (char *) c.t[k]->data + (size_t) window_slot*eng->n_expert*c.ub[k];
            return true;
        }
    }
    return false;
}

bool llama_moe_hybrid_resident_impl(std::unordered_map<const ggml_tensor *, std::vector<const void *>> & out, int64_t * n_experts_out) {
    out.clear();
    if (n_experts_out != nullptr) {
        *n_experts_out = 0;
    }
    moe_hybrid_engine * eng = moe_hybrid_pick();
    if (eng == nullptr || !eng->cache_ready() || eng->cuda == nullptr) {
        return false;
    }
    // every submitted copy into the cache has landed after this; a copy that is still only queued targets a slot that is not published (its victim was unmapped first)
    ggml_backend_cuda_aux_synchronize(eng->cuda);
    int64_t n = 0;
    for (int il = 0; il < eng->n_layer; ++il) {
        const ggml_tensor * src[3] = { eng->h_up[il], eng->h_gate[il], eng->h_down[il] };
        const ggml_tensor * dst[3] = { eng->c_up[il], eng->c_gate[il], eng->c_down[il] };
        for (int k = 0; k < 3; ++k) {
            if (dst[k]->type != src[k]->type || dst[k]->nb[2] != src[k]->nb[2] || src[k]->ne[2] != eng->n_expert) {
                continue;
            }
            std::vector<const void *> & v = out[src[k]];
            v.assign((size_t) eng->n_expert, nullptr);
            for (int e = 0; e < eng->n_expert; ++e) {
                const int s = eng->map[(size_t) il*eng->n_expert + e];
                if (s >= 0 && s < eng->slots_l[(size_t) il]) {
                    v[(size_t) e] = eng->slot_ptr(il, k, s);
                    n += k == 0;
                }
            }
        }
    }
    if (n_experts_out != nullptr) {
        *n_experts_out = n;
    }
    return true;
}

bool llama_moe_hybrid_seed_impl(const int32_t * ids, int K, int * n_layer, int * n_used) {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    if (eng == nullptr) {
        return false;
    }
    if (ids == nullptr) {
        // the caller asks for the geometry
        if (n_layer != nullptr) {
            *n_layer = eng->n_layer;
        }
        if (n_used != nullptr) {
            *n_used = eng->n_used;
        }
        return true;
    }
    eng->seed(ids, K);
    return true;
}

bool llama_moe_hybrid_stash_begin_impl(int target_slots, int64_t cap_bytes) {
    moe_hybrid_engine * eng = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_moe_hybrid_mtx);
        if (g_moe_hybrid_engines.size() != 1) {
            return false;
        }
        eng = g_moe_hybrid_engines.begin()->second.get();
    }
    return eng->stash_begin(target_slots, cap_bytes);
}

void llama_moe_hybrid_stash_copy_impl(int engine_layer, const char * const * srcs, const ggml_tensor * const * members, int n) {
    moe_hybrid_engine * eng = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_moe_hybrid_mtx);
        if (g_moe_hybrid_engines.size() != 1) {
            return;
        }
        eng = g_moe_hybrid_engines.begin()->second.get();
    }
    eng->stash_copy(engine_layer, srcs, members, n);
}

// main thread, between decodes: frees a stash whose uploads have all been published; returns the bytes of experts that were uploaded from it (for the log)
void llama_moe_hybrid_stash_poll_impl(bool force_release) {
    moe_hybrid_engine * eng = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_moe_hybrid_mtx);
        if (g_moe_hybrid_engines.size() != 1) {
            return;
        }
        eng = g_moe_hybrid_engines.begin()->second.get();
    }
    if (!eng->stash.lbuf.empty() && (force_release || eng->stash_free_ok.load(std::memory_order_acquire))) {
        LLAMA_LOG_WARN("%s: moe_hybrid: stash released: %lld experts were copied during the pass, %lld expert slices were uploaded from it\n", __func__,
            (long long) eng->stash.n_copied.load(), (long long) eng->stash.n_used.load()/3);
        eng->stash_release();
    }
}

bool llama_moe_hybrid_scores_impl(std::vector<double> * get, const std::vector<double> * set, int * n_layer, int * n_expert) {
    moe_hybrid_engine * eng = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_moe_hybrid_mtx);
        if (g_moe_hybrid_engines.size() != 1) {
            return false;
        }
        eng = g_moe_hybrid_engines.begin()->second.get();
    }
    if (n_layer != nullptr) {
        *n_layer = eng->n_layer;
    }
    if (n_expert != nullptr) {
        *n_expert = eng->n_expert;
    }
    eng->join_scan();
    if (set != nullptr) {
        if (set->size() != eng->ema.size()) {
            return false;
        }
        eng->ema = *set;
    }
    if (get != nullptr) {
        *get = eng->ema;
    }
    return true;
}

// T-HX-8: hand the process's resident pages (the expert pages the host leg faulted in through the model mapping) back to the standby list, so that the next big reader (the layer-major pass)
// finds free memory at once instead of waiting for the working-set trimmer; the pages stay in the cache and a later decode takes them back with soft faults. Returns the time taken in us.
// Returns -2 when the call failed.
// VirtualUnlock on pages that are not locked removes them from the working set (the documented side effect: it fails with ERROR_NOT_LOCKED): the file-backed expert pages only, the private memory stays
int64_t llama_moe_hybrid_trim_expert_ranges_impl() {
#ifdef _WIN32
    if (g_moe_hybrid_host_ranges.empty()) {
        return -3;
    }
    const auto t0 = moe_clock::now();
    for (const auto & r : g_moe_hybrid_host_ranges) {
        VirtualUnlock((LPVOID) r.first, (SIZE_T) (r.second - r.first));
    }
    return (int64_t) moe_hybrid_us(t0);
#else
    return 0;
#endif
}

void llama_moe_hybrid_ram_lock_pause_impl() {
    if (moe_hybrid_engine * eng = moe_hybrid_pick()) {
        eng->rl.pause.store(true);
    }
}

int64_t llama_moe_hybrid_trim_working_set_impl() {
#ifdef _WIN32
    const auto t0 = moe_clock::now();
    if (!SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1)) {
        return -2;
    }
    return (int64_t) moe_hybrid_us(t0);
#else
    return 0;
#endif
}

// available physical memory in bytes (the machine's, not the process's), -1 when unknown
int64_t llama_moe_hybrid_avail_phys_impl() {
#ifdef _WIN32
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return (int64_t) ms.ullAvailPhys;
    }
#endif
    return -1;
}

int64_t llama_moe_hybrid_total_phys_impl() {
#ifdef _WIN32
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return (int64_t) ms.ullTotalPhys;
    }
#endif
    return -1;
}

void llama_moe_hybrid_set_keep_stats(bool keep) {
    g_moe_hybrid_keep_stats.store(keep);
}

// free / total bytes of the device the calling instance's engine lives on (false: no engine to ask)
bool llama_moe_hybrid_device_memory_impl(size_t * free_b, size_t * total_b) {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    if (eng == nullptr || eng->cuda == nullptr) {
        return false;
    }
    ggml_backend_dev_memory(ggml_backend_get_device(eng->cuda), free_b, total_b);
    return true;
}

bool llama_moe_hybrid_cache_info_impl(int64_t * cache_bytes, int * n_slot) {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    if (eng == nullptr) {
        return false;
    }
    const int slots = eng->info_n_slot.load();
    if (slots <= 0 && !eng->released) {
        return false;   // no cache yet, or resize() is rebuilding it (a released cache is there, with no slots)
    }
    *cache_bytes = eng->info_cache_bytes.load();
    *n_slot      = slots;
    return true;
}

bool llama_moe_hybrid_make_room_impl(int64_t need_free_bytes, int64_t slack_bytes, int min_slots, bool * shrunk, bool keep_only) {
    if (shrunk != nullptr) {
        *shrunk = false;
    }
    moe_hybrid_engine * eng = moe_hybrid_pick();
    if (eng == nullptr) {
        return false;
    }
    if ((!eng->cache_ready() && !eng->released) || eng->cuda == nullptr) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(eng->cuda);
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    if ((int64_t) free_b >= need_free_bytes) {
        return true;
    }
    if (eng->released) {
        return false;     // there is no cache to shrink
    }
    const int64_t cache_bytes = eng->cache_total_bytes();
    const int64_t deficit     = need_free_bytes - (int64_t) free_b + slack_bytes;
    int new_slots = 0;
    if (eng->up_on) {
        // the pool gives memory back in whole handles: the largest slot count whose mapped size frees the deficit
        const int floor_slots = std::max(1, min_slots);
        new_slots = eng->n_slot;
        while (new_slots > floor_slots && eng->up_bytes_for(eng->up_units_at(new_slots, eng->up_region_lo)) > cache_bytes - deficit) {
            new_slots--;
        }
    } else {
        const int64_t row_bytes = cache_bytes / (eng->n_slot + 1);
        if (row_bytes <= 0) {
            return false;
        }
        const int64_t drop_rows = (deficit + row_bytes - 1) / row_bytes;
        new_slots = (int) std::max<int64_t>(std::max(1, min_slots), (int64_t) eng->n_slot - drop_rows);
    }
    if (new_slots >= eng->n_slot && !eng->up_slack()) {
        return true;   // already at the floor: the caller tries the commit anyway
    }
    ggml_backend_synchronize(eng->cuda);   // a graph of the ubatch before this one may still read the cache
    // WARN so that it shows in the server log (the library's INFO lines are filtered there); a shrink is rare: it follows the growth of the context
    LLAMA_LOG_WARN("%s: moe_hybrid: device memory is short by %.1f MiB (a KV commit, the prefill window or a layer-major pass): expert cache %d -> %d slots per layer\n", __func__, (double) (need_free_bytes - (int64_t) free_b)/1048576.0, eng->n_slot, new_slots);
    eng->keep_next_shrink = keep_only;
    const bool resized = llama_moe_hybrid_resize_impl(new_slots);
    eng->keep_next_shrink = false;
    if (!resized) {
        return false;
    }
    if (shrunk != nullptr) {
        *shrunk = true;
    }
    return true;
}

// G31: size the cache to a keep-free target (the rule of the runner's tg_transition(), plus shrinking). All sizes in bytes; slots clamp to [min_slots, min(max_slots, n_expert)].
bool llama_moe_hybrid_auto_resize_impl(int64_t keep_free_bytes, int64_t safety_bytes, int min_slots, int max_slots, int * slots_before, int * slots_after, int64_t * free_before_bytes) {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    if (eng == nullptr) {
        return false;
    }
    if ((!eng->cache_ready() && !eng->released) || eng->cuda == nullptr) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(eng->cuda);
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    const int64_t cache_bytes = eng->cache_total_bytes();
    const int64_t room = (int64_t) free_b + cache_bytes - keep_free_bytes - safety_bytes;
    int64_t slots = 0;
    if (eng->up_on) {
        slots = std::min<int64_t>(max_slots, eng->n_expert);
        while (slots > std::max(1, min_slots)) {
            const std::vector<int> u = eng->up_units_at((int) slots, eng->up_region_lo);
            if (eng->up_fits(u) && eng->up_bytes_for(u) <= room) {
                break;
            }
            slots--;
        }
    } else {
        const int64_t row_bytes = eng->released ? eng->slot_row_bytes() : cache_bytes / (eng->n_slot + 1);
        if (row_bytes <= 0) {
            return false;
        }
        slots = room / row_bytes - 1;
        slots = std::min<int64_t>(slots, std::min<int64_t>(max_slots, eng->n_expert));
    }
    slots = std::max<int64_t>(slots, std::max(1, min_slots));
    if (slots_before != nullptr) {
        *slots_before = eng->n_slot;
    }
    if (free_before_bytes != nullptr) {
        *free_before_bytes = (int64_t) free_b;
    }
    if (slots_after != nullptr) {
        *slots_after = (int) slots;
    }
    if ((int) slots == eng->n_slot && !eng->up_slack()) {
        return true;
    }
    return llama_moe_hybrid_resize_impl((int) slots);
}

static thread_local bool g_moe_hybrid_async_fill = false;   // per instance thread
static thread_local bool g_moe_hybrid_grow_keep  = false;

void llama_moe_hybrid_set_grow_keep(bool on) {
    static const bool enabled = moe_hybrid_env_int("LLAMA_MOE_HYBRID_REGROW_KEEP", 1) != 0;
    g_moe_hybrid_grow_keep = on && enabled;
}

void llama_moe_hybrid_set_async_fill(bool on) {
    g_moe_hybrid_async_fill = on;
}

bool llama_moe_hybrid_release_cache_impl() {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    return eng != nullptr && eng->release_cache();
}

bool llama_moe_hybrid_resize_impl(int n_slot) {
    moe_hybrid_engine * eng = moe_hybrid_pick();
    if (eng == nullptr) {
        return false;
    }
    eng->keep_next_grow = g_moe_hybrid_grow_keep;
    const bool resized = eng->resize(n_slot, g_moe_hybrid_async_fill);
    eng->keep_next_grow = false;
    return resized;
}

ggml_tensor * llama_moe_hybrid_build_ffn(const llm_graph_context & g, const llama_model & model, int il,
                                         ggml_tensor * cur, ggml_tensor ** pub, ggml_tensor * logits_in, ggml_tensor * exp_probs_b) {
    *pub = nullptr;

    const int     n_slot = moe_hybrid_env_int("LLAMA_MOE_HYBRID", 0);
    const int64_t n_tok  = g.n_tokens;   // 1 for a decode step; 1 + drafts for an MTP verify step
    if (n_slot <= 0 || n_tok < 1 || n_tok > GGML_MOE_HYBRID_MAX_WIDTH || cur->ne[1] != n_tok || g.layer_streaming != nullptr || il < 0 || il >= g.n_layer ||
        g.n_expert_used != (int64_t) g.hparams.n_expert_used() || model.no_alloc() || model.no_hybrid) {
        return nullptr;
    }

    if (model.has_weight_keyed_transforms()) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            LLAMA_LOG_ERROR("moe-hybrid: refused: the model has per-weight scale tensors or Hadamard-folded weights, which the expert cache cannot carry; the stock graph runs\n");
        }
        return nullptr;
    }

    moe_hybrid_engine * eng = moe_hybrid_get(g, model, n_slot);

    // the cache is released (a layer-major pass): the stock graph runs. It is built again before the next decode step.
    if (eng->released) {
        return nullptr;
    }
    // a dense layer (flint's leading layers) has no routed experts: the stock graph runs it
    if (il >= (int) eng->eng_of_abs.size() || eng->eng_of_abs[(size_t) il] < 0) {
        return nullptr;
    }
    // the router gating of this hook: softmax (Qwen), sigmoid (flint) or sqrt(softplus) (DeepSeek V4.1); any other gating is left to the stock graph
    const int gating = (int) g.hparams.expert_gating_func;
    if (gating != 0 && gating != (int) LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX && gating != (int) LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID &&
        gating != (int) LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
        return nullptr;
    }
    // every table of the engine is indexed by its own layer numbering
    const int ie = eng->eng_of_abs[(size_t) il];

    llm_graph_input_moe_hybrid * inp = nullptr;
    for (auto & p : g.res->inputs) {
        if (auto * cand = dynamic_cast<llm_graph_input_moe_hybrid *>(p.get())) {
            inp = cand;
            break;
        }
    }
    if (inp == nullptr) {
        auto owned = std::make_unique<llm_graph_input_moe_hybrid>(eng, (int) n_tok);
        owned->map = ggml_new_tensor_1d(g.ctx0, GGML_TYPE_I32, (int64_t) eng->n_layer*eng->n_expert);
        ggml_set_input(owned->map);
        ggml_set_name(owned->map, "moe_hybrid_map");
        inp = static_cast<llm_graph_input_moe_hybrid *>(g.res->add_input(std::move(owned)));
    }

    ggml_context * ctx0 = g.ctx0;
    const llama_layer & L = model.layers[il];
    if (L.ffn_exp_probs_b != nullptr && exp_probs_b == nullptr) {
        // the engine accepts a router bias since T-DV-10, but only a caller that passes it to the hook may use the engine: a silent difference in the routing is not an option
        GGML_ABORT("moe_hybrid: layer %d has a router selection bias that the caller did not pass to the hook", il);
    }
    const int64_t n_embd        = cur->ne[0];
    const int64_t n_expert      = g.n_expert;
    const int64_t n_expert_used = g.n_expert_used;

    // router: identical to build_moe_ffn (the gating, the selection bias, norm_w, expert_weights_scale), so the topk-moe fusion still applies.
    // DeepSeek V4.1 (T-DV-10): the caller passes the F32-accumulated logits it computed (the stock graph hands the same tensor to build_moe_ffn), the router bias is added to the
    // scores the top-k SELECTS on but not to the weights, and the weights are normalised by (sum + 1e-20) only when more than one expert is used.
    const bool v41 = g.model.arch == LLM_ARCH_DEEPSEEK41;
    // Laguna (plan 12.33): build_moe_ffn normalises the weights only when the model says so (expert_weights_norm, an optional key), whatever the number of experts used; the other non-V4.1
    // callers (Qwen, flint) always have it on
    const bool lag = g.model.arch == LLM_ARCH_LAGUNA;
    ggml_tensor * logits = logits_in != nullptr ? logits_in : g.build_lora_mm(L.ffn_gate_inp, cur); // [n_expert, T]
    g.cb(logits, "ffn_moe_logits", il);

    auto gate_fn = [&](ggml_tensor * lg) -> ggml_tensor * {
        switch (gating) {
            case (int) LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:      return ggml_sigmoid(ctx0, lg);
            case (int) LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: return ggml_sqrt(ctx0, ggml_softplus(ctx0, lg));
            default:                                               return ggml_soft_max(ctx0, lg);
        }
    };

    ggml_tensor * probs = gate_fn(logits);
    g.cb(probs, "ffn_moe_probs", il);

    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, probs, exp_probs_b);
        g.cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    ggml_tensor * selected = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used); // [n_expert_used, T]
    g.cb(selected->src[0], "ffn_moe_argsort", il);
    g.cb(selected, "ffn_moe_topk", il);

    probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tok);
    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected); // [1, n_expert_used, T]
    g.cb(weights, "ffn_moe_weights", il);

    weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tok);
    if ((!v41 && !lag) || (g.hparams.expert_weights_norm && (lag || n_expert_used > 1))) {
        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights);
        g.cb(weights_sum, "ffn_moe_weights_sum", il);
        if (v41) {
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, 1e-20f);   // model.py Gate.forward: weights / (sum + 1e-20), as build_moe_ffn does for this arch
        } else {
            weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        }
        g.cb(weights_sum, "ffn_moe_weights_sum_clamped", il);
        weights = ggml_div(ctx0, weights, weights_sum);
        g.cb(weights, "ffn_moe_weights_norm", il);
    }
    weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tok);

    // check mode (LLAMA_MOE_HYBRID_ROUTE_CHECK=1): the stock router of build_moe_ffn on the same input; the debug callback of llama-context.cpp compares it
    // with the hook's ffn_moe_topk and ffn_moe_weights_norm of the same step (bit identity of ids and weights, the FL-5 gate)
    static const bool route_check = getenv("LLAMA_MOE_HYBRID_ROUTE_CHECK") != nullptr;
    if (route_check) {
        ggml_format_name(selected, "route_hook_ids-%d", il);
        ggml_format_name(weights, "route_hook_w-%d", il);
        ggml_tensor * sl = logits_in != nullptr ? logits_in : g.build_lora_mm(L.ffn_gate_inp, cur);
        ggml_tensor * sp = gate_fn(sl);
        ggml_tensor * sq = exp_probs_b != nullptr ? ggml_add(ctx0, sp, exp_probs_b) : sp;
        ggml_tensor * ss = ggml_argsort_top_k(ctx0, sq, n_expert_used);
        ggml_tensor * sw = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, sp, 1, n_expert, n_tok), ss);
        sw = ggml_reshape_2d(ctx0, sw, n_expert_used, n_tok);
        if ((!v41 && !lag) || (g.hparams.expert_weights_norm && (lag || n_expert_used > 1))) {
            sw = ggml_div(ctx0, sw, v41 ? ggml_scale_bias(ctx0, ggml_sum_rows(ctx0, sw), 1.0f, 1e-20f) : ggml_clamp(ctx0, ggml_sum_rows(ctx0, sw), 6.103515625e-5, INFINITY));
        }
        g.cb(ss, "route_stock_ids", il);
        g.cb(sw, "route_stock_w", il);
        ggml_build_forward_expand(g.gf, ss);
        ggml_build_forward_expand(g.gf, sw);
    }
    const float w_scale = g.hparams.expert_weights_scale;
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        g.cb(weights, "ffn_moe_weights_scaled", il);
    }
    ggml_build_forward_expand(g.gf, weights);

    // cache slots for the selected experts (miss -> zero slot) and the host requests for the misses, one mailbox per token
    // the zero slot a miss points at: the layer's own last slot, or (pool) the top unit, whose index never changes with the cache size
    ggml_tensor * p = ggml_moe_hybrid_publish(ctx0, selected, weights, cur, inp->map, eng->state, ie,
                                              (int32_t) n_expert, eng->up_on ? eng->up_cls(ie).cap - 1 : eng->slots_l[(size_t) ie], eng->mb_dev, (int32_t) eng->mb_stride, eng->trace_dev, eng->trace_stride);
    g.cb(p, "ffn_moe_hybrid_pub", il);
    ggml_build_forward_expand(g.gf, p);

    ggml_tensor * ids  = ggml_view_2d(ctx0, p, n_expert_used, n_tok, p->nb[1], 0);
    ggml_tensor * cur3 = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tok);

    // every miss in `ids` is the zero slot, so a token's ids repeat a slot: every output of such a node must still be written (see GGML_MOE_HYBRID_ID_FLAG_DUP in ggml.h)
    auto mark_dup_ids = [](ggml_tensor * mm) {
        ((int32_t *) mm->op_params)[GGML_MOE_HYBRID_ID_FLAG_IDX] = GGML_MOE_HYBRID_ID_FLAG_DUP;
        return mm;
    };
    ggml_tensor * up = mark_dup_ids(ggml_mul_mat_id(ctx0, eng->c_up[(size_t) ie], cur3, ids)); // [n_ff, n_expert_used, T]
    g.cb(up, "ffn_moe_up", il);
    ggml_tensor * gate = mark_dup_ids(ggml_mul_mat_id(ctx0, eng->c_gate[(size_t) ie], cur3, ids));
    g.cb(gate, "ffn_moe_gate", il);
    const float swiglu_limit = g.hparams.swiglu_clamp_exp[il] > 1e-6f ? g.hparams.swiglu_clamp_exp[il] : 0.0f;
    ggml_tensor * act = swiglu_limit > 0.0f ? ggml_swiglu_clamp(ctx0, gate, up, swiglu_limit) : ggml_swiglu_split(ctx0, gate, up);
    g.cb(act, "ffn_moe_swiglu", il);
    // flint and Laguna: the rescale of the down-projection input of llm_graph_context::build_moe_ffn, undone after the down projection (on the device only: the host leg
    // computes the same product in its own arithmetic, a rounding-level difference that the routing does not see)
    ggml_tensor * amax_scale = nullptr;
    if (g.model.arch == LLM_ARCH_FLINT || lag) {
        llm_graph_amax_src1 amax = g.build_amax_src1_f16(act);
        act = amax.res;
        amax_scale = amax.scale_s;
    }
    ggml_tensor * experts = mark_dup_ids(ggml_mul_mat_id(ctx0, eng->c_down[(size_t) ie], act, ids)); // [n_embd, n_expert_used, T]
    if (amax_scale != nullptr) {
        experts = ggml_mul(ctx0, experts, amax_scale);
    }
    g.cb(experts, "ffn_moe_down", il);
    experts = ggml_mul(ctx0, experts, weights);
    g.cb(experts, "ffn_moe_weighted", il);
    ggml_build_forward_expand(g.gf, experts);

    ggml_tensor * views[GGML_MOE_HYBRID_MAX_USED];
    for (uint32_t i = 0; i < g.hparams.n_expert_used(); ++i) {
        views[i] = ggml_view_2d(ctx0, experts, n_embd, n_tok, experts->nb[2], i*experts->nb[1]);
        ggml_build_forward_expand(g.gf, views[i]);
    }
    ggml_tensor * moe_out = views[0];
    for (uint32_t i = 1; i < g.hparams.n_expert_used(); ++i) {
        moe_out = ggml_add(ctx0, moe_out, views[i]);
        ggml_build_forward_expand(g.gf, moe_out);
    }
    if (g.hparams.n_expert_used() == 1) {
        moe_out = ggml_cont(ctx0, moe_out);
    }

    *pub = p;
    return moe_out;
}

ggml_tensor * llama_moe_hybrid_build_wait(const llm_graph_context & g, ggml_tensor * cur, ggml_tensor * pub) {
    ggml_tensor * out = ggml_moe_hybrid_wait_add(g.ctx0, cur, pub, pub->src[4]);
    g.cb(out, "ffn_moe_hybrid_out", ((const int32_t *) pub->op_params)[0]);
    return out;
}

void llama_moe_hybrid_release(ggml_backend_t backend) {
    std::unique_ptr<moe_hybrid_engine> eng;
    {
        std::lock_guard<std::mutex> lk(g_moe_hybrid_mtx);
        auto it = g_moe_hybrid_engines.find(backend);
        if (it == g_moe_hybrid_engines.end()) {
            return;
        }
        eng = std::move(it->second);
        g_moe_hybrid_engines.erase(it);
    }
    eng->shutdown();
}

#endif // LLAMA_LAYER_STREAMING
