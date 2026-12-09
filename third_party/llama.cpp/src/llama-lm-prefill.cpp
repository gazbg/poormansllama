// G32: layer-major prefill for the server (llama-server --lm-prefill).
//
// A llama_decode() whose batch is one sequence's next >= min_tokens prompt tokens is not split into ubatches that each run all layers (every ubatch would copy all expert banks from the host).
// It runs layer-major instead: the batch is cut into chunks of `ubatch` tokens, and for every decoder layer in turn the layer's expert bank is copied ONCE into a VRAM slot window while
// all chunks go through that layer in ascending order. The chunks hand their hidden state to the next layer through an activation slab.
//
// Unlike the runner's layer_major_pp (llama-layer-streaming.cpp), which runs prebuilt persistent graph sets for one fixed layout, every piece (embed, one layer of one chunk, the head) is built
// by the ordinary graph machinery when it is launched (llm_graph_lm in llama-graph.h): the positions, the KV slots, the recurrent state and the attention window of a chunk therefore come from
// the chunk's own memory context, for any batch size and any starting position. The slot protocol (copy stream, events, async feed of the next bank) is the runner's (llama_layer_streaming).
//
// Two architectures: the Qwen3.5/3.6 MoE models (the streamed package is the routed-expert bank of a layer; everything else is device resident) and the dense Qwen3.5/3.8 models (the streamed package
// is the WHOLE decoder layer: attention or Gated DeltaNet block, FFN and norms; a layer is either entirely on the device or entirely in host memory). The KV cache and the recurrent state of a dense
// model must be on the device for every layer, whatever the placement of its weights (-ngl 99 with the host layers placed by tensor overrides).
//
// What it does NOT do (the batch then takes the ordinary decode path): several sequences in one batch, embeddings / backend samplers / MTP, logits for other than the last token, a KV cache whose
// cells are not laid out cell == position (the implicit causal mask of the flash attention kernel needs that). A context with rollback snapshots (n_rs_seq > 0, MTP) is run in the plain mode, an rs_replay one keeps its rollback and runs the replay graphs.

#include "llama-hybrid.h"

#include "llama-context.h"

#ifdef LLAMA_LAYER_STREAMING

#include "llama-batch.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-graph.h"
#include "llama-expert-source.h"
#include "gguf.h"
#include <unordered_map>
#include <deque>
#include "llama-layer-streaming.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "llama-lm-prefill.h"
#include "llama-lm-epf.h"
#include "llama-dense-stream.h"
#include "llama-io.h"
#include "models/models.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

bool llama_fattn_head_tile_on();     // llama-dense-stream.cpp

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

// set by llama-hybrid-api.cpp when the VRAM expert cache exists: begin = make room for `need_bytes` (false: cannot, the pass is not run), end = give the room back
bool (*llama_lm_vram_hook)(llama_context * ctx, int64_t need_bytes, int begin) = nullptr;
// T-POOL-03 (--hybrid-moe-pool): the same for a pass whose slot window lives in the expert pool (need_bytes without the window). begin = 1: take a window of `window_slots` banks (false:
// cannot); 0: give it back; 2: give it back and release its memory at once; -1: does this context's pass use the pool
bool (*llama_lm_window_hook)(llama_context * ctx, int64_t need_bytes, int window_slots, int begin) = nullptr;

int64_t llama_moe_hybrid_trim_working_set_impl();   // llama-moe-hybrid.cpp
int64_t llama_moe_hybrid_avail_phys_impl();         // llama-moe-hybrid.cpp
bool llama_moe_hybrid_resident_impl(std::unordered_map<const ggml_tensor *, std::vector<const void *>> & out, int64_t * n_experts_out);   // llama-moe-hybrid.cpp
void llama_moe_hybrid_hold_cache_impl(bool on);     // llama-moe-hybrid.cpp
bool llama_moe_hybrid_window_bind_impl(const ggml_tensor * host_bank, int window_slot, ggml_backend_buffer_t * buf, void ** addr);     // llama-moe-hybrid.cpp
void llama_moe_hybrid_window_keep_impl(const ggml_tensor * const * slot_up_bank, int n);     // llama-moe-hybrid.cpp
bool llama_moe_hybrid_pool_active_impl();     // llama-moe-hybrid.cpp

// set by llama-hybrid-api.cpp when the expert cache is seeded from the prompt (G31s): fills in the callback that reads the router's top-k of a piece and returns true when seeding is on.
// The pass installs it on the pieces of the batch's last chunk, so the tokens that precede the first generated one seed the cache although no ordinary decode ever sees them.
bool (*llama_lm_seed_hook)(ggml_backend_sched_eval_callback * cb, void ** ud) = nullptr;

// T-HX-12 stash (set by llama-hybrid-api.cpp when LLAMA_HYBRID_STASH=1): begin = before the sweep of a pass (the stash plan and its pinned buffer), copy = after the bank of layer `il` is resident in the
// ring (srcs[i] points at the whole bank of members[i]); the hybrid engine copies the experts its next regrow will upload
void (*llama_lm_stash_begin_hook)() = nullptr;
void (*llama_lm_stash_copy_hook)(int il, const char * const * srcs, const ggml_tensor * const * members, int n) = nullptr;

// true while llama_context::decode() has taken the batch for the layer-major pass (the hybrid prefill window must not open for it)
thread_local bool llama_lm_prefill_pending = false;   // per decode thread: one instance per device decodes on its own thread

llama_lm_state::~llama_lm_state() = default;

// T-DV-07: the DeepSeek V4.1 banks read straight from the GGUF shards (unbuffered, a few reader threads, 64 MiB requests) into a slot's pinned staging buffer. The file
// extent of every tensor comes from the shards' own headers; a bank is never touched through the mapping, so neither the mmap fault path (0.5 GB/s, measured) nor the
// page cache is involved.
struct llama_lm_bank_src {
    llama_expert_source                                       src;
    std::unordered_map<std::string, std::pair<int, uint64_t>> ext;      // tensor name -> (file index, absolute offset)
    std::atomic<uint64_t>                                     bytes{0};
    std::atomic<int64_t>                                      read_us{0};
    std::atomic<int64_t>                                      n_banks{0};
    std::atomic<int64_t>                                      take_wait_us{0};   // T-DV-07b: time the feed waited for a bank still being read (the disk bound, measured)

    // T-DV-07b read-ahead ring: a reader thread reads the packages of a sweep in layer order into R pinned buffers, ahead of the slots; the slot feed takes a buffer, copies it
    // to the slot and releases it once the copy completed. The disk then never waits for a slot to free or for a copy to finish.
    struct ring_slot {
        ggml_backend_buffer_ptr   buf;
        size_t                    cap    = 0;
        int                       layer  = -1;
        int                       state  = 0;      // 0 free, 1 being read, 2 ready, 3 taken (its copy is in flight)
        bool                      sticky = false;  // T-DV-13a: a cache buffer: it keeps its layer across sweeps (released back to ready, never reset), and later sweeps skip that layer's read
        std::vector<const char *> srcs;
    };
    std::atomic<int64_t>                      n_cached{0};    // T-DV-13a: banks a sweep took from the cache instead of the disk
    std::vector<ring_slot>                    ring;
    std::mutex                                rm;
    std::condition_variable                   rcv;
    std::vector<int>                          order;          // the sweep's layers, ascending
    size_t                                    next     = 0;   // index into order of the next layer to read
    bool                                      sweep_on = false;
    bool                                      stop     = false;
    std::string                               ring_err;
    const std::vector<llama_ls_package> *     pkgs     = nullptr;
    std::thread                               th;
    // T-RT-2: the shape start_ring was given, kept so the buffers can be freed between passes and allocated again (LLAMA_LM_RING_RELEASE)
    int                                       cfg_ring = 0;
    size_t                                    cfg_cap  = 0;

    bool start_ring(int n_ring, size_t cap, const std::vector<llama_ls_package> * pk, std::string & err, int n_sticky = 0);
    bool stop_ring(std::string & err);     // T-RT-2: end the reader thread and free every buffer; start_ring allocates them again
    void reader_loop();
    void begin_sweep(const std::vector<int> & layers);
    void end_sweep();
    bool take(int il, std::vector<const char *> & out, std::string & err);
    void release(int il);

    ~llama_lm_bank_src() {
        {
            std::lock_guard<std::mutex> lk(rm);
            stop = true;
        }
        rcv.notify_all();
        if (th.joinable()) {
            th.join();
        }
    }
};

void llama_lm_state_deleter::operator()(llama_lm_state * s) const {
    delete s;
}

static bool lm_bank_src_open(const std::vector<std::string> & paths, llama_lm_bank_src & bs, std::string & err) {
    for (size_t f = 0; f < paths.size(); ++f) {
        gguf_init_params gp = { true, nullptr };
        gguf_context * g = gguf_init_from_file(paths[f].c_str(), gp);
        if (g == nullptr) {
            err = "cannot read the GGUF header of " + paths[f];
            return false;
        }
        const size_t data0 = gguf_get_data_offset(g);
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
            bs.ext[gguf_get_tensor_name(g, i)] = { (int) f, (uint64_t) (data0 + gguf_get_tensor_offset(g, i)) };
        }
        gguf_free(g);
    }
    llama_expert_source::config cfg;
    const char * e_rd = getenv("LLAMA_LM_BANK_READERS");
    cfg.n_readers = e_rd != nullptr ? std::max(1, atoi(e_rd)) : 4;
    cfg.direct    = true;
    return bs.src.open(paths, cfg, err);
}

// fill `staging` with the members of one package: each member starts on a 4 KiB boundary (an unbuffered read needs an aligned address), the reader widens its
// extent to whole sectors, so a member's bytes begin `skew` bytes into its region. Requests are cut at 64 MiB in FILE coordinates (aligned), so neighbouring requests
// never write over each other's bytes and the reader threads run in parallel.
static bool lm_bank_plan(llama_lm_bank_src & bs, int il, const llama_ls_package & pkg, char * staging, size_t cap, std::vector<const char *> & srcs,
                         std::vector<llama_expert_source::request> & reqs, std::string & err) {
    constexpr uint64_t AL = llama_expert_source::ALIGN;
    constexpr uint64_t CH = (uint64_t) 64 << 20;
    if (((uintptr_t) staging % AL) != 0) {
        err = "the staging buffer is not 4 KiB aligned";
        return false;
    }
    srcs.assign(pkg.members.size(), nullptr);
    reqs.clear();
    size_t off = 0;
    for (size_t i = 0; i < pkg.members.size(); ++i) {
        const ggml_tensor * t = pkg.members[i].src;
        if (t == nullptr) {
            continue;
        }
        const auto it = bs.ext.find(ggml_get_name(t));
        if (it == bs.ext.end()) {
            err = std::string("no file extent for tensor ") + ggml_get_name(t);
            return false;
        }
        const int      f    = it->second.first;
        const uint64_t o    = it->second.second;
        const uint64_t n    = ggml_nbytes(t);
        const uint64_t skew = o % AL;
        const uint64_t base = o - skew;
        const uint64_t region = (skew + n + AL - 1) / AL * AL;
        if (off + region > cap) {
            err = "the staging buffer (" + std::to_string(cap) + " bytes) is too small for layer " + std::to_string(il) + "'s package";
            return false;
        }
        srcs[i] = staging + off + skew;
        for (uint64_t k = 0; base + k*CH < o + n; ++k) {
            const uint64_t a = std::max(o, base + k*CH);
            const uint64_t b = std::min(o + n, base + (k + 1)*CH);
            llama_expert_source::request r;
            r.file    = f;
            r.offset  = a;
            r.length  = b - a;
            r.dst     = staging + off + k*CH;
            r.dst_cap = llama_expert_source::aligned_len(a, b - a);
            reqs.push_back(r);
        }
        off += region;
    }
    return true;
}

static bool lm_bank_read(llama_lm_bank_src & bs, int il, const llama_ls_package & pkg, char * staging, size_t cap, std::vector<const char *> & srcs, std::string & err) {
    std::vector<llama_expert_source::request> reqs;
    if (!lm_bank_plan(bs, il, pkg, staging, cap, srcs, reqs, err)) {
        return false;
    }
    const int64_t t0 = ggml_time_us();
    if (!reqs.empty() && !bs.src.read(reqs.data(), reqs.size(), err)) {
        return false;
    }
    uint64_t sum = 0;
    for (const auto & r : reqs) {
        sum += r.length;
    }
    bs.bytes.fetch_add(sum);
    bs.read_us.fetch_add(ggml_time_us() - t0);
    bs.n_banks.fetch_add(1);
    return true;
}

bool llama_lm_bank_src::start_ring(int n_ring, size_t cap, const std::vector<llama_ls_package> * pk, std::string & err, int n_sticky) {
    pkgs     = pk;
    cfg_ring = n_ring;
    cfg_cap  = cap;
    ring.resize((size_t) n_ring);
    for (auto & r : ring) {
        r.buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), cap));
        if (!r.buf) {
            err = "the bank read-ahead ring (" + std::to_string(n_ring) + " x " + std::to_string(cap >> 20) + " MiB pinned) could not be allocated";
            ring.clear();
            return false;
        }
        r.cap = cap;
    }
    // T-DV-13a: the cache buffers (pinned like the ring); one that cannot be allocated ends the cache there (the pass works without it)
    for (int k = 0; k < n_sticky; ++k) {
        ring_slot r;
        r.buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), cap));
        if (!r.buf || ggml_backend_buffer_get_type(r.buf.get()) != ggml_backend_cuda_host_buffer_type()) {
            LLAMA_LOG_WARN("%s: lm-prefill: bank cache: %d of %d buffers of %zu MiB could be page-locked\n", __func__, k, n_sticky, cap >> 20);
            break;
        }
        r.cap    = cap;
        r.sticky = true;
        ring.push_back(std::move(r));
    }
    th = std::thread([this] { reader_loop(); });
    return true;
}

bool llama_lm_bank_src::stop_ring(std::string & err) {
    {
        std::lock_guard<std::mutex> lk(rm);
        for (const auto & r : ring) {
            if (r.state == 3) {     // its copy may still read the buffer: freeing it would be a use after free
                err = "a ring buffer is still being copied";
                return false;
            }
        }
        stop = true;
    }
    rcv.notify_all();
    if (th.joinable()) {
        th.join();      // waits for the reads in flight, which target these buffers
    }
    std::lock_guard<std::mutex> lk(rm);
    ring.clear();
    order.clear();
    ring_err.clear();
    next     = 0;
    sweep_on = false;
    stop     = false;
    return true;
}

void llama_lm_bank_src::reader_loop() {
    // T-DV-07c: up to two packages in flight. A package is one batch of 64 MiB requests; with one batch at a time the readers idled at the tail of every batch (the reader ran at
    // 2.85 GB/s inside the pass against 3.45 GB/s when a benchmark queued four layers at once): the next package is submitted before the oldest is waited for.
    struct job {
        int                                       slot  = -1;
        int                                       layer = -1;
        std::vector<llama_expert_source::request> reqs;
        std::vector<const char *>                 srcs;
        uint64_t                                  batch = 0;
        int64_t                                   t0    = 0;
    };
    std::deque<job> q;
    // measured 2026-11-22: two in flight (ring 3) 48.2 s against 48.0 s with one (ring 2) on pp2k: the device is at its ceiling inside the pass, so the default is one
    static const size_t max_inflight = getenv("LLAMA_LM_BANK_INFLIGHT") != nullptr ? (size_t) std::max(1, atoi(getenv("LLAMA_LM_BANK_INFLIGHT"))) : 1;
    auto cached = [&](int il) {
        for (const auto & r : ring) {
            if (r.sticky && r.layer == il && (r.state == 2 || r.state == 3)) {
                return true;
            }
        }
        return false;
    };
    // the buffer layer il is read into: a free cache buffer first (the first layers of a sweep: needed first, and the next sweep's reads start right behind them), else a free ring buffer
    auto pick = [&]() -> int {
        for (size_t k = 0; k < ring.size(); ++k) {
            if (ring[k].sticky && ring[k].state == 0 && ring[k].layer < 0) {
                return (int) k;
            }
        }
        for (size_t k = 0; k < ring.size(); ++k) {
            if (!ring[k].sticky && ring[k].state == 0) {
                return (int) k;
            }
        }
        return -1;
    };
    auto can_claim = [&]() {
        if (!sweep_on || !ring_err.empty()) {
            return false;
        }
        while (next < order.size() && cached(order[next])) {
            next++;
            n_cached.fetch_add(1);
        }
        return next < order.size() && pick() >= 0;
    };
    for (;;) {
        // 1. claim free buffers and submit their packages, while fewer than max_inflight are in flight
        for (;;) {
            int j = -1, il = -1;
            {
                std::unique_lock<std::mutex> lk(rm);
                if (q.empty()) {
                    rcv.wait(lk, [&] { return stop || can_claim(); });
                }
                if (stop) {
                    lk.unlock();
                    for (auto & jb : q) {
                        std::string e;
                        if (jb.batch != 0) {
                            src.wait(jb.batch, e);
                        }
                    }
                    return;
                }
                if (q.size() >= max_inflight || !can_claim()) {
                    break;
                }
                j  = pick();
                il = order[next++];
                ring[(size_t) j].state = 1;
                ring[(size_t) j].layer = il;
            }
            job jb;
            jb.slot  = j;
            jb.layer = il;
            std::string err;
            bool ok = lm_bank_plan(*this, il, (*pkgs)[(size_t) il], (char *) ggml_backend_buffer_get_base(ring[(size_t) j].buf.get()), ring[(size_t) j].cap, jb.srcs, jb.reqs, err);
            jb.t0 = ggml_time_us();
            if (ok && !jb.reqs.empty()) {
                jb.batch = src.submit(jb.reqs.data(), jb.reqs.size(), err);
                ok = jb.batch != 0;
            }
            if (!ok) {
                {
                    std::lock_guard<std::mutex> lk(rm);
                    ring_err = err.empty() ? std::string("bank read failed") : err;
                    ring[(size_t) j].state = 0;
                    ring[(size_t) j].layer = -1;
                }
                rcv.notify_all();
                continue;
            }
            q.push_back(std::move(jb));     // the request vector moves with its buffer: the readers' pointers into it stay valid
        }
        if (q.empty()) {
            continue;
        }
        // 2. the oldest package
        job & jb = q.front();
        std::string err;
        const bool ok = jb.batch == 0 || src.wait(jb.batch, err);
        if (ok) {
            uint64_t sum = 0;
            for (const auto & r : jb.reqs) {
                sum += r.length;
            }
            bytes.fetch_add(sum);
            read_us.fetch_add(ggml_time_us() - jb.t0);
            n_banks.fetch_add(1);
        }
        {
            std::lock_guard<std::mutex> lk(rm);
            if (ok) {
                ring[(size_t) jb.slot].srcs  = std::move(jb.srcs);
                ring[(size_t) jb.slot].state = 2;
            } else {
                ring_err = err.empty() ? std::string("bank read failed") : err;
                ring[(size_t) jb.slot].state = 0;
                ring[(size_t) jb.slot].layer = -1;
            }
        }
        rcv.notify_all();
        q.pop_front();
    }
}

void llama_lm_bank_src::begin_sweep(const std::vector<int> & layers) {
    std::unique_lock<std::mutex> lk(rm);
    rcv.wait(lk, [&] {      // a read of the previous sweep finishes first
        for (const auto & r : ring) {
            if (r.state == 1) {
                return false;
            }
        }
        return true;
    });
    for (auto & r : ring) {
        if (r.state != 3 && !(r.sticky && r.state == 2)) {     // a taken buffer is released by its copy; a ready one the previous sweep never used is dropped (a cache buffer keeps it)
            r.state = 0;
            r.layer = -1;
        }
    }
    order    = layers;
    next     = 0;
    sweep_on = true;
    ring_err.clear();
    lk.unlock();
    rcv.notify_all();
}

void llama_lm_bank_src::end_sweep() {
    std::unique_lock<std::mutex> lk(rm);
    sweep_on = false;
    rcv.notify_all();     // a take() waiting for a bank of this sweep gives up with an error instead of waiting forever
    rcv.wait(lk, [&] {
        for (const auto & r : ring) {
            if (r.state == 1) {
                return false;
            }
        }
        return true;
    });
    for (auto & r : ring) {
        if (r.state != 3 && !(r.sticky && r.state == 2)) {
            r.state = 0;
            r.layer = -1;
        }
    }
}

bool llama_lm_bank_src::take(int il, std::vector<const char *> & out, std::string & err) {
    const int64_t t0 = ggml_time_us();
    std::unique_lock<std::mutex> lk(rm);
    for (;;) {
        for (auto & r : ring) {
            if (r.layer == il && r.state == 2) {
                r.state = 3;
                out = r.srcs;
                take_wait_us.fetch_add(ggml_time_us() - t0);
                return true;
            }
        }
        if (!ring_err.empty()) {
            err = ring_err;
            return false;
        }
        bool coming = false;
        for (const auto & r : ring) {
            coming = coming || (r.layer == il && r.state == 1);
        }
        for (size_t k = next; k < order.size() && !coming; ++k) {
            coming = order[k] == il;
        }
        if (!sweep_on || !coming) {
            err = "layer " + std::to_string(il) + " was asked for outside the read-ahead order of the sweep";
            return false;
        }
        rcv.wait(lk);
    }
}

void llama_lm_bank_src::release(int il) {
    {
        std::lock_guard<std::mutex> lk(rm);
        for (auto & r : ring) {
            if (r.layer == il && r.state == 3) {
                if (r.sticky) {
                    r.state = 2;        // T-DV-13a: the cache keeps it for the next sweep
                } else {
                    r.state = 0;
                    r.layer = -1;
                }
                break;
            }
        }
    }
    rcv.notify_all();
}

static bool lm_log_on() {
    static const bool on = getenv("LLAMA_LM_LOG") != nullptr;
    return on;
}

// qwen4exp: the attention group size of the running pass (0: whole chunks); LLAMA_LM_QSA_GROUP=N forces one, to compare the answers with and without groups
static int32_t lm_qsa_group(const llama_lm_state & S) {
    static const int32_t forced = getenv("LLAMA_LM_QSA_GROUP") != nullptr ? atoi(getenv("LLAMA_LM_QSA_GROUP")) : 0;
    return forced > 0 ? forced : S.qsa_group;
}

// T-POOL-01 (LLAMA_LM_REUSE_RESIDENT=1, on by default for Qwen4): the banks are staged with the experts that the hybrid expert cache already holds copied card to card instead of over PCIe. The cache is held (no resize)
// from the moment its table is built until the copies out of it have completed. LLAMA_LM_REUSE_CORRUPT=1 (test of the equivalence check): in every bank one resident expert's source is
// another resident expert's slice.
static bool lm_reuse_on(const llama_model & model) {
    static const char * env = getenv("LLAMA_LM_REUSE_RESIDENT");
    return env != nullptr ? atoi(env) != 0 : model.arch == LLM_ARCH_QWEN4EXP;
}

// T-POOL-04 (LLAMA_LM_POOL_INPLACE=1): in a pool window the resident experts are not copied into the window: the matmul reads them from their cache units (expert remap). Only the banks
// staged inside a decode: the idle-time preparation releases the cache afterwards, which could then move the units under its staged banks, so it copies them like any other
static bool lm_inplace_wanted(const llama_model & model) {
    static const bool on = getenv("LLAMA_LM_POOL_INPLACE") != nullptr && atoi(getenv("LLAMA_LM_POOL_INPLACE")) != 0;
    if (!on) {
        return false;
    }
    for (const auto & l : model.layers) {
        for (const ggml_tensor * t : { l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps }) {
            if (t != nullptr && !ggml_is_quantized(t->type)) {
                return false;     // only the quantized kernels read through the remap
            }
        }
    }
    return true;
}

// T-POOL: with the hybrid expert pool the pass takes the experts that are on the card from the pool whether or not LLAMA_LM_REUSE_RESIDENT asks for it
static bool lm_reuse_wanted(const llama_lm_state & S) {
    return S.reuse_on || S.pool_win || llama_moe_hybrid_pool_active_impl();
}

static bool lm_reuse_begin(llama_lm_state & S) {
    if (!lm_reuse_wanted(S) || !S.ls || S.bank) {
        return false;     // not asked for, or the banks come from the model files (V4.1, Laguna)
    }
    S.reuse.clear();
    if (!llama_moe_hybrid_resident_impl(S.reuse, &S.reuse_n) || S.reuse_n == 0) {
        S.reuse.clear();
        return false;
    }
    static const bool corrupt = getenv("LLAMA_LM_REUSE_CORRUPT") != nullptr && atoi(getenv("LLAMA_LM_REUSE_CORRUPT")) != 0;
    if (corrupt) {
        for (auto & kv : S.reuse) {
            const void ** first = nullptr;
            for (const void *& p : kv.second) {
                if (p == nullptr) {
                    continue;
                }
                if (first == nullptr) {
                    first = &p;
                } else {
                    *first = p;
                    break;
                }
            }
        }
    }
    llama_moe_hybrid_hold_cache_impl(true);
    S.reuse_card0 = S.ls->lm_card_bytes.load();
    S.reuse_host0 = S.ls->lm_host_bytes.load();
    S.reuse_inplace0 = S.ls->lm_inplace_bytes.load();
    S.ls->lm_resident = &S.reuse;
    return true;
}

static void lm_reuse_end(llama_lm_state & S) {
    if (!S.ls || S.ls->lm_resident == nullptr) {
        return;
    }
    S.ls->lm_settle_staging();     // the copies out of the cache have completed: it may be resized again
    S.ls->lm_resident = nullptr;
    llama_moe_hybrid_hold_cache_impl(false);
}

// what the table holds and what the staging since lm_reuse_begin moved
static void lm_reuse_log(const llama_lm_state & S) {
    if (!S.ls || S.ls->lm_resident == nullptr || !lm_log_on()) {
        return;
    }
    double table = 0.0, banks = 0.0;
    for (const auto & kv : S.reuse) {
        banks += (double) ggml_nbytes(kv.first);
        for (const void * p : kv.second) {
            table += p != nullptr ? (double) kv.first->nb[2] : 0.0;
        }
    }
    LLAMA_LOG_WARN("lm-prefill: reuse: %lld resident experts in the cache (%.1f MiB of %.1f MiB of banks); staged %.1f MiB card to card and %.1f MiB from the host, read %.1f MiB in place%s\n",
                   (long long) S.reuse_n, table/1048576.0, banks/1048576.0, (double) (S.ls->lm_card_bytes.load() - S.reuse_card0)/1048576.0,
                   (double) (S.ls->lm_host_bytes.load() - S.reuse_host0)/1048576.0, (double) (S.ls->lm_inplace_bytes.load() - S.reuse_inplace0)/1048576.0,
                   S.ls->lm_window_inplace ? " (in-place window)" : "");
}

// The context's memory as the pass sees it. Two shapes are served: the hybrid memory of the Qwen3.5/3.6 models (an attention cache and a recurrent cache) and the interleaved sliding-window memory of
// flint (a base cache for the full-attention layers and a window cache for the others, no recurrent state). `attn` is the cache whose layout the plan checks and whose cells the pass forces to
// c0 + position: the attention cache of the hybrid memory, the base cache of the window memory.
struct lm_mem_t {
    llama_memory_hybrid *    mh   = nullptr;
    llama_kv_cache_iswa *    iswa = nullptr;
    llama_kv_cache *         attn = nullptr;
    llama_kv_cache *         swa  = nullptr;     // iswa only
    llama_memory_recurrent * recr = nullptr;     // hybrid only
    // DeepSeek V4.1 (T-DV-06): the dsv4 memory. `attn` is its raw cache's base half (no layer reads it, but its cells are placed at c0 + position like every other pass's), `dsv4_swa` the raw
    // window ring every layer reads; the compressed caches and the compressor rings are indexed by position and need nothing from the pass (their plans are per chunk). `swa` stays null: the
    // window mask of a chunk is captured by the dsv4 branch, not by the flint one.
    llama_kv_cache_dsv4 *    dsv4     = nullptr;
    llama_kv_cache *         dsv4_swa = nullptr;
};

static lm_mem_t lm_mem_of(llama_memory_i * m) {
    lm_mem_t r;
    if ((r.mh = dynamic_cast<llama_memory_hybrid *>(m)) != nullptr) {
        r.attn = r.mh->get_mem_attn();
        r.recr = r.mh->get_mem_recr();
    } else if ((r.iswa = dynamic_cast<llama_kv_cache_iswa *>(m)) != nullptr) {
        r.attn = r.iswa->get_base();
        r.swa  = r.iswa->get_swa();
    } else if ((r.dsv4 = dynamic_cast<llama_kv_cache_dsv4 *>(m)) != nullptr) {
        r.attn     = r.dsv4->get_raw()->get_base();
        r.dsv4_swa = r.dsv4->get_raw()->get_swa();
    }
    return r;
}

// T-DV-08 host slab mode: LLAMA_LM_HOST_SLAB=1 always, =0 never, unset: automatic (a V4.1 batch longer than one segment, which would otherwise need one sweep of the banks
// per segment). LLAMA_LM_HOST_SLAB_MAX_MIB caps the pinned memory (default 24 GiB): a longer batch is cut into segments of that many rows.
static int lm_host_slab_mode() {
    static const int m = getenv("LLAMA_LM_HOST_SLAB") != nullptr ? (atoi(getenv("LLAMA_LM_HOST_SLAB")) != 0 ? 1 : 0) : -1;
    return m;
}
// T-DV-08i: LLAMA_LM_INPLACE=1: with the row store a piece writes its result over its own input rows (one chunk buffer instead of two, and no device copy back for the
// device rows). Safe only while every node that reads the piece's input runs before the last node writes its output (one stream, the output copy expanded last)
static bool lm_inplace_on() {
    static const bool on = getenv("LLAMA_LM_INPLACE") != nullptr && atoi(getenv("LLAMA_LM_INPLACE")) != 0;
    return on;
}
static size_t lm_host_slab_cap() {
    static const size_t c = (size_t) (getenv("LLAMA_LM_HOST_SLAB_MAX_MIB") != nullptr ? std::max(256, atoi(getenv("LLAMA_LM_HOST_SLAB_MAX_MIB"))) : 24576) << 20;
    return c;
}

// the width of one slab row: the HC state (n_embd x hc floats) for V4.1, the embedding otherwise
static int64_t lm_row_elems(const llama_model & model) {
    if (model.arch == LLM_ARCH_DEEPSEEK41 || model.arch == LLM_ARCH_QWEN4EXP) {
        return (int64_t) model.hparams.n_embd*(int64_t) model.hparams.dsv4_hc_mult;
    }
    return model.hparams.n_embd_inp();
}

// G42: the serializer of a snapshot. llama_memory_recurrent::state_write writes the rows through write_tensor(); this writer serves them from the host copies taken inside the pass, so the blob has the format
// llama_state_seq_get_data_ext() gives (the serializer is the real one, nothing is duplicated)
static constexpr uint32_t k_lm_io_magic = 0xaf143cd8;     // io_magic of llama-context.cpp

class llama_io_write_lm_snap : public llama_io_write_i {
public:
    llama_io_write_lm_snap(std::vector<uint8_t> & out_, const std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> & rows_) : out(out_), rows(rows_) {}

    void write(const void * src, size_t size) override {
        const uint8_t * p = (const uint8_t *) src;
        out.insert(out.end(), p, p + size);
    }
    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        GGML_UNUSED(offset);
        for (const auto & r : rows) {
            if (r.first == tensor) {
                if (r.second.size() != size) {
                    throw std::runtime_error("lm snapshot: the row of a tensor has another size than the serializer asks for");
                }
                out.insert(out.end(), r.second.begin(), r.second.end());
                return;
            }
        }
        throw std::runtime_error("lm snapshot: no snapshot row for a tensor the serializer writes");
    }
    size_t n_bytes() override {
        return out.size();
    }

private:
    std::vector<uint8_t> & out;
    const std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> & rows;
};

static uint64_t lm_fnv64(const uint8_t * p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

//
// plan
//

llama_lm_plan llama_context::lm_make_plan(const llama_batch & b) const {
    llama_lm_plan pl;
    if (lm_role == 2 && getenv("LLAMA_LM_PEER_DECLINE") != nullptr) {      // test hook: the follower declines its half of a kicked batch (the leader must fail the request, not wait)
        pl.why = "LLAMA_LM_PEER_DECLINE";
        return pl;
    }

    if (lm_state == nullptr) {
        return pl;
    }
    const auto & P = lm_state->p;

    // the follower takes whatever batch the leader kicked (the leader decided; a follower that declined would leave the leader waiting for its hops)
    if (b.n_tokens < P.min_tokens && lm_role != 2 && !(lm_state->armed_batch && lm_state->armed_n == b.n_tokens)) {
        pl.why = "below --lm-prefill-min";
        return pl;
    }
    // VOD-4 (docs/plans/vision-on-demand-plan.md): a batch of embeddings ONLY (the rows of an image chunk, as mtmd_helper_decode_image_chunk() decodes them) is taken as well. A batch that mixes
    // token rows and embedding rows is not (the server's image flow does not produce one), and neither is an embedding batch on a split (two-GPU) pass or on a window-cache model.
    // DL-20: all of it is behind P.mm_batches (the server sets it with --mmproj-on-demand). Without it the decisions below are the ones taken before VOD-4: an embedding batch is declined, the positions
    // must continue the sequence exactly, the sequence's cells must equal its positions (so the text behind an image is declined too), and the chunk grid is the absolute one.
    const bool mm = P.mm_batches != 0;
    pl.embd = mm && b.token == nullptr && b.embd != nullptr;
    if (!mm && (b.token == nullptr || b.embd != nullptr)) {
        pl.why = "the batch carries embeddings";
        return pl;
    }
    if (!pl.embd && (b.token == nullptr || b.embd != nullptr)) {
        pl.why = b.token != nullptr ? "the batch mixes token and embedding rows" : "the batch has neither token ids nor embeddings";
        return pl;
    }
    if (pl.embd && (lm_role != 0 || lm_state->peer_ctx != nullptr)) {
        pl.why = "an embedding batch is not taken by a split (two-GPU) pass";
        pl.embd = false;
        return pl;
    }
    bool layer_inp = false;
    for (const bool e : cparams.embeddings_layer_inp) {
        layer_inp = layer_inp || e;
    }
    if (cparams.embeddings || cparams.embeddings_nextn || layer_inp || !sampling.samplers.empty() || !cparams.causal_attn || !cparams.flash_attn) {
        pl.why = "the context asks for embeddings / backend sampling, or has no causal flash attention";
        return pl;
    }
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || layer_streaming != nullptr) {
        pl.why = "not a default context";
        return pl;
    }

    const int32_t n = b.n_tokens;

    llama_seq_id seq = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (b.n_seq_id != nullptr && b.n_seq_id[i] != 1) {
            pl.why = "a token belongs to several sequences";
            return pl;
        }
        const llama_seq_id s = b.seq_id != nullptr ? b.seq_id[i][0] : 0;
        if (i == 0) {
            seq = s;
        } else if (s != seq) {
            pl.why = "the batch holds several sequences";
            return pl;
        }
    }
    if (seq < 0 || (uint32_t) seq >= cparams.n_seq_max) {
        pl.why = "invalid sequence id";
        return pl;
    }

    const lm_mem_t mem = lm_mem_of(memory.get());
    if (mem.attn == nullptr) {
        pl.why = "no hybrid memory";
        return pl;
    }
    if (pl.embd && mem.swa != nullptr) {
        pl.why = "an embedding batch is not taken by a window-cache model";
        pl.embd = false;
        return pl;
    }
    if (mem.dsv4 != nullptr) {
        // T-DV-06: the V4.1 pass takes plain token batches of one sequence, without rollback snapshots
        if (pl.embd) {
            pl.why = "an embedding batch is not taken by the V4.1 pass";
            pl.embd = false;
            return pl;
        }
        if (cparams.n_rs_seq != 0) {
            pl.why = "rollback snapshots (MTP) are not taken by the V4.1 pass";
            return pl;
        }
        if (mem.dsv4_swa->get_has_shift()) {
            pl.why = "a K-shift is pending";
            return pl;
        }
    }

    if (model.arch == LLM_ARCH_QWEN4EXP) {
        // G43: token batches only (the slab row is the wide residual, not an embedding), and no in-pass checkpoints (their writer serves two recurrent rows per layer; qwen4exp has a third, and an indexer cache)
        if (pl.embd) {
            pl.why = "an embedding batch is not taken by the qwen4exp pass";
            pl.embd = false;
            return pl;
        }
        if (!lm_state->snap_req.empty()) {
            pl.why = "in-pass checkpoints are not taken by the qwen4exp pass (drop --lm-prefill-fuse)";
            return pl;
        }
    }

    // rollback snapshots (MTP): the pass runs in the plain mode (see lm_run), so the state of the seq must stand in the plain plane
    if (cparams.n_rs_seq != 0 && mem.recr != nullptr && mem.recr->rs_idx[seq] != 0) {
        pl.why = "a recurrent rollback is pending";
        return pl;
    }

    const llama_pos p0 = memory->seq_pos_max(seq) + 1;
    llama_pos pos0 = p0;
    if (b.pos != nullptr) {
        // section 0 of the positions: a token batch advances by one per token. The rows of an image chunk share the temporal position of the image (VOD-4): their x / y sections order them inside the
        // image in raster order, which is their cell order, so the pass's causal attention by cell index equals the ordinary path's 2-D mask.
        pos0 = b.pos[0];
        bool advancing = true;
        bool shared    = true;
        for (int32_t i = 0; i < n; ++i) {
            advancing = advancing && b.pos[i] == pos0 + i;
            shared    = shared    && b.pos[i] == pos0;
        }
        if (!(advancing || (pl.embd && shared))) {
            pl.why = "the positions do not continue the sequence";
            return pl;
        }
        // where the batch starts: right behind the sequence, or - on an M-RoPE model, where an image advances the position by its extent and its rows share one position - further ahead (token
        // rows: newest position < first position, embedding rows: newest <= first, the rule of llama_batch_allocr::init())
        const bool mrope = mm && model.hparams.n_pos_per_embd() > 1;
        const bool start_ok = pos0 == p0 || (mrope && (pl.embd ? pos0 >= p0 - 1 : pos0 > p0));
        if (!start_ok) {
            pl.why = "the positions do not continue the sequence";
            return pl;
        }
    }

    // logits: none, or the last token's only
    if (b.logits != nullptr) {
        for (int32_t i = 0; i + 1 < n; ++i) {
            if (b.logits[i] != 0) {
                pl.why = "logits are wanted for more than the last token";
                return pl;
            }
        }
        pl.want_logits = b.logits[n - 1] != 0;
    } else {
        pl.want_logits = true;
    }

    // a pending K-shift would be applied by memory_update after the plan is made
    if (mem.attn->get_has_shift() || (mem.swa != nullptr && mem.swa->get_has_shift())) {
        pl.why = "a K-shift is pending";
        return pl;
    }

    // the sequence's cells must be one contiguous block (cell == c0 + position) with room behind it, and the recurrent state must stand exactly at p0
    uint32_t n_old = 0;
    const int64_t c0 = mem.attn->lm_block(seq, p0, (uint32_t) n, &pl.why_detail, &n_old);
    if (c0 < 0) {
        pl.why = "the sequence's KV cells are not one contiguous block with room behind it (interleaved with another sequence's, a shift, a restored state)";
        return pl;
    }
    if (n_old != (uint32_t) p0 && !mm) {
        // without --mmproj-on-demand: the cells equal the positions or the pass declines (what lm_block's strict rule did before VOD-4)
        pl.why = "the sequence's KV cells are not one contiguous block with room behind it (interleaved with another sequence's, a shift, a restored state)";
        return pl;
    }
    if (n_old != (uint32_t) p0 && (mem.swa != nullptr || lm_role != 0 || lm_state->peer_ctx != nullptr)) {
        // behind an M-RoPE image the cells and the positions differ: the split (two-GPU) pass and the window cache count cells by position
        pl.why = "the sequence has image rows (more cells than positions), which a split pass or a window-cache model does not take";
        return pl;
    }

    // the chunk layout: chunk boundaries sit at multiples of `ubatch` in ABSOLUTE position (a pass that resumes at p0 starts with the short chunk that reaches the next multiple), so a pass
    // behind a cached prefix cuts its chunks where a fresh pass over the same prompt cuts them.
    // VOD-4 (DL-18): the rows of an image chunk, and any batch behind an image, are cut from the START OF THE BATCH, as the ordinary path cuts a batch into ubatches. The server decodes such a batch
    // after a few text tokens (an image at position 4 would otherwise be cut 508 / 512 / 4 where the ordinary path cuts 512 / 512), so the absolute grid would make the pass's chunks differ from
    // the ordinary path's at an equal chunk width (stock placement, pass at 512 against ordinary at 512: first-token deltas up to 0.56, as large as the ordinary path's own shape change, 0.73;
    // the single-chunk comparison at 2,048 is exact to 0.06).
    const int32_t W = P.ubatch;
    const llama_pos grid0 = (pl.embd || n_old != (uint32_t) p0) ? 0 : p0;
    {
        // G42: a chunk boundary at every requested cut as well (the cuts are ascending); a cut that sits on a multiple of W costs nothing
        const std::vector<int32_t> & cuts = lm_state->snap_req;
        size_t ci = 0;
        for (int32_t t = 0; t < n;) {
            int32_t w = std::min(W - (int32_t) ((grid0 + t) % W), n - t);
            while (ci < cuts.size() && cuts[ci] <= t) {
                ci++;
            }
            if (ci < cuts.size() && cuts[ci] < t + w) {
                w = cuts[ci] - t;
            }
            pl.widths.push_back(w);
            t += w;
            if (ci < cuts.size() && cuts[ci] == t && t < n) {
                pl.snap_cuts.push_back(t);
                pl.snap_chunk.push_back((int32_t) pl.widths.size() - 1);
                ci++;
            }
        }
    }
    if (mem.recr != nullptr && mem.recr->seq_pos_max(seq) != p0 - 1) {
        pl.why = "the recurrent state is not at the batch's first position";
        return pl;
    }
    if (mem.swa != nullptr) {
        // a sliding-window cache is a ring of n_swa + n_ubatch cells: a chunk of the pass plus the window behind its first token must fit, as it does for the ordinary path's ubatch
        int32_t wmax = 1;
        for (const int32_t w : pl.widths) {
            wmax = std::max(wmax, w);
        }
        if ((uint64_t) mem.swa->get_size() < (uint64_t) model.hparams.n_swa + (uint64_t) wmax) {
            pl.why = "the window cache is smaller than the window plus a chunk of the pass (raise -ub to the chunk size)";
            return pl;
        }
    }
    if (mem.dsv4 != nullptr) {
        if (!pl.snap_cuts.empty()) {
            pl.why = "checkpoint cuts inside the batch are not taken by the V4.1 pass";
            return pl;
        }
        int32_t wmax = 1;
        for (const int32_t w : pl.widths) {
            wmax = std::max(wmax, w);
        }
        if ((uint64_t) mem.dsv4_swa->get_size() < (uint64_t) model.hparams.n_swa + (uint64_t) wmax) {
            pl.why = "the raw window cache is smaller than the window plus a chunk of the pass (raise -ub to the chunk size)";
            return pl;
        }
    }

    pl.ok  = true;
    pl.seq = seq;
    pl.p0  = p0;
    pl.pos0  = pos0;
    pl.n_old = n_old;
    pl.c0  = c0;
    pl.n   = n;
    return pl;
}

// LLAMA_LM_LOG=1: say why a batch that is big enough was not taken
void llama_context::lm_note(const llama_batch & b, const llama_lm_plan & pl) const {
    if (lm_state != nullptr && !pl.ok && lm_log_on() && b.n_tokens >= lm_state->p.min_tokens) {
        LLAMA_LOG_WARN("lm-prefill: a batch of %d tokens takes the ordinary path: %s%s%s%s\n", (int) b.n_tokens, pl.why != nullptr ? pl.why : "?",
                       pl.why_detail.empty() ? "" : " [", pl.why_detail.c_str(), pl.why_detail.empty() ? "" : "]");
    }
}

//
// resources of one pass
//

static int64_t lm_dev_free(int cuda_ordinal = -1) {
    if (cuda_ordinal >= 0) {
        size_t f = 0, t = 0;
        ggml_backend_cuda_get_device_memory(cuda_ordinal, &f, &t);
        return (int64_t) f;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t f = 0, t = 0;
            ggml_backend_dev_memory(d, &f, &t);
            return (int64_t) f;
        }
    }
    return 0;
}

void llama_context::lm_sched_restore() {
    // called from destructors (scope guards): a failed re-reservation (device memory taken meanwhile by another process) must not terminate the process; the next decode retries it
    sched_need_reserve = true;
    try {
        sched_reserve();
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: lm-prefill: re-reserving the context's scheduler failed (%s); the next decode tries again\n", __func__, e.what());
        sched_need_reserve = true;
    }
}

bool llama_context::lm_window_wanted() const {
    const auto & S = *lm_state;
    return llama_lm_window_hook != nullptr && !lm_follower && !S.bank && S.p.n_slots >= 1 && S.p.n_slots <= 8 &&
           dynamic_cast<llama_memory_hybrid *>(memory.get()) != nullptr && llama_lm_window_hook(const_cast<llama_context *>(this), 0, S.p.n_slots, -1);
}

bool llama_context::lm_acquire(const llama_lm_plan & pl) {
    auto & S = *lm_state;
    int32_t wmax = 1;
    for (const int32_t w : pl.widths) {
        wmax = std::max(wmax, w);
    }
    if (S.armed) {
        // G42: the resources were prepared (in the idle time, or for this very batch): adopt them when they are big enough, else give them back and acquire again (the cache is shrunk already: no new shrink)
        const bool deep_enough = model.arch != LLM_ARCH_QWEN4EXP || (int64_t) pl.c0 + pl.n_old + pl.n <= S.acq_depth;
        if (S.slab_tokens >= std::min<int64_t>(pl.n, S.p.segment) && S.armed_w >= wmax && deep_enough) {
            S.armed        = false;
            S.armed_batch  = false;
            S.cur_w        = wmax;
            // kept from the last pass: its compute buffer is allocated already, so there is nothing to measure
            S.free_pre     = S.carried ? 0 : lm_dev_free(S.p.device) + S.slot_total + (int64_t) S.slab_halves*(int64_t) S.slab_half + (int64_t) S.slab_extra + (int64_t) S.swa_alloc_bytes;
            S.carried      = false;
            S.t_acquire_us = 0;
            S.n_arm_used++;
            return true;
        }
        S.free_pre = 0;     // no pass ran: nothing to measure
        lm_release();
    }
    S.plan_depth = (int64_t) pl.p0 + pl.n;     // T-DV-08: the V4.1 compute buffer grows with the depth of the batch's last token
    S.plan_cells = (int64_t) pl.c0 + pl.n_old + pl.n;
    if (lm_window_wanted()) {
        // T-POOL-03: the KV rows of the whole batch are committed before the window is taken, so that the cache size chosen for the pass accounts for them (a commit that needs memory
        // shrinks the cache; the chunks' apply() would commit the same rows one chunk at a time)
        const lm_mem_t m = lm_mem_of(memory.get());
        if (m.attn != nullptr && m.attn->is_lazy()) {
            const int64_t rows_end = (int64_t) pl.c0 + pl.n_old + pl.n;
            m.attn->lazy_commit_rows((uint32_t) std::min<int64_t>(rows_end, (int64_t) m.attn->get_size()), this);
        }
    }
    if (S.carry_n >= S.p.min_tokens) {
        // the next decode takes these resources over: make them big enough for it too
        const int64_t n_alloc = std::max<int64_t>(pl.n, S.carry_n);
        const int32_t w_alloc = std::max<int32_t>(wmax, (int32_t) std::min<int64_t>(S.carry_n, S.p.ubatch));
        if (lm_acquire_n(n_alloc, w_alloc, true)) {
            S.cur_w = wmax;
            return true;
        }
        S.carry_n = 0;
    }
    return lm_acquire_n(pl.n, wmax, true);
}

// Opt-in (--lm-prefill-free-sched; the setup's 8g profile passes it), tried only when the memory guard cannot make room for a pass: the context's own scheduler holds ~1 GiB of compute buffers (a reserve for -ub 512 and the
// decode graphs) that a pass does not use, because it runs on a scheduler of its own. An empty scheduler takes its place for the duration of the pass; lm_release reserves the real one again
// (about 1.3 s). Only inside decode(): nothing else runs on this context meanwhile.
void llama_context::lm_main_sched_free() {
    auto & S = *lm_state;
    synchronize();
    const int64_t f0 = lm_dev_free(S.p.device);
    const size_t max_nodes = gf_res_reserve ? gf_res_reserve->get_max_nodes() : this->graph_max_nodes();
    sched.reset();                       // frees the compute buffers (the persistent decode graphs point into them: dropped below)
    reset_graph_reuse();
    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });                                 // empty: no buffer until something is allocated on it
    S.main_freed = true;
    LLAMA_LOG_WARN("lm-prefill: gave the context's compute buffers back for the pass: free %lld -> %lld MiB\n", (long long) (f0/1048576), (long long) (lm_dev_free(S.p.device)/1048576));
}

bool llama_context::lm_idle_sched_free() {
    if (lm_state == nullptr || lm_state->p.free_main_sched == 0 || lm_state->main_freed || lm_state->armed || lm_state->live || sched_need_reserve || !sched) {
        return false;
    }
    lm_main_sched_free();
    return true;
}

void llama_context::lm_main_sched_back() {
    auto & S = *lm_state;
    if (!S.main_freed) {
        return;
    }
    S.main_freed = false;
    const int64_t t0 = ggml_time_us();
    sched_need_reserve = true;
    sched_reserve();
    LLAMA_LOG_WARN("lm-prefill: the context's compute buffers are reserved again (%.0f ms), free %lld MiB\n", (double) (ggml_time_us() - t0)/1e3, (long long) (lm_dev_free(S.p.device)/1048576));
}

// T-RT-2 (LLAMA_LM_RING_RELEASE=1): the bank ring's pinned buffers exist only while a pass holds its resources, so during decode the OS file cache gets that memory back.
// Both buffers or nothing: a failed allocation fails the decode (never fewer buffers, never silently the ordinary path).
bool llama_context::lm_ring_ensure() {
    auto & S = *lm_state;
    if (!S.ring_release || !S.bank || !S.bank->ring.empty()) {
        return true;
    }
    const int64_t t0 = ggml_time_us();
    std::string err;
    bool ok = false;
    if (++S.ring_alloc_n == S.ring_fail_at) {
        err = "LLAMA_LM_RING_FAIL_ALLOC";     // test hook
    } else {
        ok = S.bank->start_ring(S.bank->cfg_ring, S.bank->cfg_cap, S.bank->pkgs, err);
    }
    if (!ok) {
        S.ring_failed = true;
        LLAMA_LOG_ERROR("%s: lm-prefill: ring release: the read-ahead ring could not be allocated again after %.0f ms (%s); this decode fails\n",
                        __func__, (double) (ggml_time_us() - t0)/1e3, err.c_str());
        return false;
    }
    LLAMA_LOG_WARN("lm-prefill: ring release: %d x %.0f MiB pinned allocated again in %.0f ms\n",
                   S.bank->cfg_ring, (double) S.bank->cfg_cap/1048576.0, (double) (ggml_time_us() - t0)/1e3);
    return true;
}

void llama_context::lm_ring_drop() {
    auto & S = *lm_state;
    if (!S.ring_release || !S.bank || S.bank->ring.empty()) {
        return;
    }
    const double  mib = (double) (S.bank->ring.size()*S.bank->cfg_cap)/1048576.0;
    const int64_t t0  = ggml_time_us();
    std::string err;
    if (!S.bank->stop_ring(err)) {
        LLAMA_LOG_WARN("%s: lm-prefill: ring release: the ring is kept (%s)\n", __func__, err.c_str());
        return;
    }
    LLAMA_LOG_WARN("lm-prefill: ring release: %.0f MiB pinned freed in %.0f ms\n", mib, (double) (ggml_time_us() - t0)/1e3);
}

bool llama_context::lm_ring_take_failure() {
    if (lm_state == nullptr || !lm_state->ring_failed) {
        return false;
    }
    lm_state->ring_failed = false;
    return true;
}

bool llama_context::lm_acquire_n(int64_t n_tokens, int32_t wmax, bool in_decode) {
    auto & S = *lm_state;
    const auto & P = S.p;

    // test hook: the resources are refused, the batch takes the ordinary path
    static const bool fail_acquire = getenv("LLAMA_LM_FAIL_ACQUIRE") != nullptr;
    if (fail_acquire) {
        LLAMA_LOG_WARN("%s: lm-prefill: LLAMA_LM_FAIL_ACQUIRE: refusing the resources\n", __func__);
        return false;
    }
    if (!lm_ring_ensure()) {
        return false;
    }

    const int64_t t_a0 = ggml_time_us();
    synchronize();

    // T-DV-08: the context's scheduler sits idle while a pass runs (the pass has its own), but its compute buffer (~2 GB for V4.1 at -ub 2048) stays allocated: for V4.1 it is
    // dropped here, before the room is measured, and lm_release recreates and re-reserves it (LLAMA_LM_FREE_CTX_SCHED=0 keeps it)
    {
        static const bool free_ctx_sched = getenv("LLAMA_LM_FREE_CTX_SCHED") == nullptr || atoi(getenv("LLAMA_LM_FREE_CTX_SCHED")) != 0;
        if (free_ctx_sched && model.arch == LLM_ARCH_DEEPSEEK41 && !S.ctx_sched_freed && sched) {
            sched.reset();
            S.ctx_sched_freed  = true;
            sched_need_reserve = false;     // review 2026-11-22: decode() reserves after this call; a pending reservation (sampler or embeddings change, a failed restore) would ask for
                                            // the whole compute buffer while the pass holds the memory. lm_release (or a decline) reserves again with the current parameters
        }
    }
    // a batch declined from here on takes the ORDINARY path, which needs the context's scheduler back (the paths that call lm_release get it back there; found by review 2026-11-22)
    struct decline_guard_t {
        llama_context  * ctx;
        llama_lm_state * st;
        bool             ok = false;
        ~decline_guard_t() {
            if (!ok && st->ctx_sched_freed) {
                st->ctx_sched_freed = false;
                ctx->lm_sched_restore();
            }
        }
    } decline_guard { this, &S };

    // T-DV-08 host slab (DeepSeek V4.1, LLAMA_LM_HOST_SLAB=1): the HC state of every row of the batch lives in pinned host memory, the device holds one chunk in and one out;
    // the whole batch is one segment, so a long prompt needs ONE sweep of the banks (a device slab of 16,384 rows forced a second sweep at 25k tokens, 47 s of 121 s)
    const size_t  elt        = ggml_type_size(S.act_type);
    const size_t  row_b      = (size_t) lm_row_elems(model) * elt;
    const int     hs_mode    = lm_host_slab_mode();
    const bool    hslab      = lm_mem_of(memory.get()).dsv4 != nullptr && (hs_mode == 1 || (hs_mode == -1 && n_tokens > P.segment));
    // the host slab holds ONE half: a piece copies its chunk's rows to the device before its result overwrites them (in place), so the rows of layer il + 1 replace those of il
    const int64_t hs_rows    = hslab ? std::max<int64_t>(std::min<int64_t>(n_tokens, (int64_t) (lm_host_slab_cap() / row_b)), (int64_t) wmax) : 0;
    const int64_t seg_tokens = hslab ? hs_rows : std::min<int64_t>(n_tokens, P.segment);
    const size_t  half       = row_b * (size_t) (hslab ? (int64_t) wmax : seg_tokens);
    const int     n_halves   = hslab && lm_inplace_on() ? 1 : 2;
    // the row store's rows: the first S.drows on the device (T-DV-08g, decided once the room is known), the rest in the pinned host slab (allocated then)
    S.hslab_rows = hs_rows;
    S.hslab_on   = hslab;
    S.drows      = 0;
    S.hrow0      = 0;

    size_t slot_bytes = 0;
    for (const auto & slot : S.ls->slots) {
        for (const auto & kv : slot.layer_bytes) {
            slot_bytes = std::max(slot_bytes, kv.second);
        }
    }
    // T-POOL-03: a window in the expert pool is taken from the pool (the window hook), not allocated: it is no part of the memory asked for here
    S.pool_win = lm_window_wanted();
    const int64_t slot_total = S.pool_win ? 0 : (int64_t) (slot_bytes + 4096) * P.n_slots;
    // a model with a sliding-window cache: one window mask per chunk of a segment (f16 [n_kv, chunk]; n_kv is at most the ring). A resumed pass starts with a short chunk, so one chunk more than
    // segment/ubatch can share a segment; two more are reserved.
    const lm_mem_t mem_ = lm_mem_of(memory.get());
    size_t  swa_slot  = 0;
    int32_t swa_slots = 0;
    if (mem_.swa != nullptr) {
        swa_slots = (int32_t) (P.segment / P.ubatch) + 2;
        swa_slot  = GGML_PAD((size_t) mem_.swa->get_size() * (size_t) wmax * sizeof(ggml_fp16_t), (size_t) 256);
    }
    // behind the masks: per chunk the positions (up to 4 values of 4 bytes per token), four index vectors (I64) and, once, the rotation matrices of the two caches (F32, up to 128 x 128 each)
    const size_t inp_slot  = mem_.swa != nullptr ? 6*GGML_PAD((size_t) wmax*8, (size_t) 256) : 0;     // six units of 8 bytes per token: the positions take two, each index vector one
    const int64_t swa_mask_total = (int64_t) swa_slot * swa_slots;
    const int64_t swa_total = swa_mask_total + (int64_t) (inp_slot * (size_t) swa_slots);
    int64_t sched_est = S.sched_est > 0 ? (int64_t) S.sched_est : (int64_t) ((double) P.ubatch/2048.0*560.0*1048576.0) + (int64_t) 96*1048576;
    const bool dense = model.arch == LLM_ARCH_QWEN35;
    if (dense) {
        // a dense layer's pieces hold the FFN activations (gate, up and their product: 3 x n_ff floats per token), the widest projection output pair and a few residual-stream copies.
        // The formula bounds the footprint from above; measured on Qwen3.8-27B (all samples of 12 logs): 63 MiB at 256 tokens, 125-126 at 512, 244-304 at 1024, 282-599 at 2048, 1108 at 4096, i.e.
        // at most 0.29 MiB per token against the formula's 0.37. The first pass (nothing measured yet) asks for 0.8 x the formula + 16 MiB, which is above every one of those samples (the
        // 160 MiB of margin sits on top); the next ones use what the pass really took. At 1.0 x + 64 MiB a card with ~640 MiB to spare never ran a single pass at chunk 1024.
        const int64_t per_tok = 4*(3*(int64_t) model.hparams.n_ff(0) + 2*(int64_t) std::max<int64_t>(2*model.hparams.n_head(0)*model.hparams.n_embd_head_k(0), (int64_t) model.hparams.ssm_d_inner + 2*model.hparams.ssm_n_group*model.hparams.ssm_d_state) + 4*(int64_t) model.hparams.n_embd);
        sched_est = (int64_t) (0.8*(double) per_tok*(double) wmax) + (int64_t) 16*1048576;
    }
    // G40: the scheduler's buffer is not all a pass costs (CUDA pools, graph temporaries): ask for what the last pass really took, scaled to this plan's widest chunk.
    // The footprint is ~0.25 MiB per token of the widest chunk plus a fixed ~8 MiB (measured: 4 tokens 8 MiB, 256 -> 63, 512 -> 125, 1024 -> 246, 2048 -> 525, 4096 -> 1108), so the scale goes both
    // ways (a narrower pass needs less) and carries its own fixed term; only passes of >= 256 tokens calibrate it (see lm_release)
    if (S.var_meas > 0 && S.var_w > 0) {
        const double scale = (double) wmax/(double) S.var_w;
        const int64_t meas = (int64_t) ((double) S.var_meas*scale) + (int64_t) 16*1048576 + (int64_t) 32*1048576;
        sched_est = dense ? meas : std::max(sched_est, meas);
    }
    // DeepSeek V4.1: the carries (FFN pre-mix, indexer top-k, candidate blocks) per row of the segment, and a compute buffer sized for its wide layer (64 heads, HC state of 4 x 5120). The first
    // pass of a context has no measurement of its own yet: 1,292 MiB beyond the slot window and the slab were measured at chunk 2048 (2,465 tokens, 2026-11-22), so 1,400 MiB per 2,048-token
    // chunk is asked for (the stock graph's 2,282 MiB at ubatch 2048 holds all 40 layers and declined a 19k-token prompt that fits)
    size_t dsv4_pre_half = 0, dsv4_topk_off = 0, dsv4_cand_off = 0, dsv4_carry_bytes = 0;
    size_t hcarry_hb = 0, hcarry_hb_cand = 0;
    int32_t dsv4_topk_max = 0, dsv4_cand_max = 0;
    if (mem_.dsv4 != nullptr) {
        dsv4_topk_max    = (int32_t) model.hparams.indexer_top_k;
        dsv4_cand_max    = model.hparams.dsv41_cand_src >= 0 ? (int32_t) model.hparams.dsv41_cand_topk_blocks : 0;
        // T-DV-08e host carries: with the host slab the top-k and candidate rows (2 + 8 KiB per row, 248 MiB at 25k rows) live in pinned host memory as well and the device holds one
        // chunk of them; a piece copies in the rows its layer reads and copies out the rows it writes (LLAMA_LM_HOST_CARRY=0 keeps them on the device)
        static const bool host_carry_env = getenv("LLAMA_LM_HOST_CARRY") == nullptr || atoi(getenv("LLAMA_LM_HOST_CARRY")) != 0;
        const bool    hcarry   = hslab && host_carry_env;
        const int64_t kc_rows  = hcarry ? (int64_t) wmax : seg_tokens;
        const size_t  topk_row = (size_t) std::max(dsv4_topk_max, 1)*sizeof(int32_t);
        const size_t  cand_row = (size_t) std::max(dsv4_cand_max, 1)*sizeof(int32_t);
        dsv4_pre_half    = GGML_PAD((size_t) model.hparams.dsv4_hc_mult*sizeof(float)*(size_t) seg_tokens, (size_t) 256);
        dsv4_topk_off    = 2*dsv4_pre_half;
        dsv4_cand_off    = dsv4_topk_off + GGML_PAD(topk_row*(size_t) kc_rows, (size_t) 256);
        dsv4_carry_bytes = dsv4_cand_off + GGML_PAD(cand_row*(size_t) kc_rows, (size_t) 256);
        if (hcarry) {
            hcarry_hb_cand = GGML_PAD(topk_row*(size_t) seg_tokens, (size_t) 256);
            hcarry_hb      = hcarry_hb_cand + cand_row*(size_t) seg_tokens;     // allocated below, once the device rows are known
        }
        S.hcarry_on = hcarry;
        // compute buffer grows with the depth of the batch's last token: a fitted quadratic per chunk width, x 1.05 + 96 MiB (docs/plans/deepseek-v41-support-plan.md, rounds 27-28)
        // a larger measurement of this context (var_meas at var_depth) is scaled by the same model and wins
        const auto dsv4_model = [&](double depth, double w) {
            const double f2 = std::max(190.0 + 0.53*2048.0, 677.0 + 0.0218*depth + 1.59e-7*depth*depth);
            const double f4 = std::max(2540.0, 1548.0 + 0.0341*depth + 2.05e-7*depth*depth);
            if (w <= 2048.0) {
                return std::max(190.0 + 0.53*w, 190.0 + (f2 - 190.0)*w/2048.0);
            }
            if (w <= 4096.0) {
                return f2 + (f4 - f2)*(w - 2048.0)/2048.0;
            }
            return f4*w/4096.0;
        };
        const double depth = (double) std::max<int64_t>(S.plan_depth, n_tokens);
        int64_t est = (int64_t) ((1.05*dsv4_model(depth, (double) wmax) + 96.0)*1048576.0);
        if (S.var_meas > 0 && S.var_w > 0 && S.var_depth > 0) {
            const double ratio = dsv4_model(depth, (double) wmax)/dsv4_model((double) S.var_depth, (double) S.var_w);
            est = std::max<int64_t>(est, (int64_t) ((double) S.var_meas*ratio) + (int64_t) 48*1048576);
        }
        sched_est = est;
    }
    // qwen4exp: every attention layer builds the QSA selection mask [n_kv, chunk] (f16) and the pooled indexer scores [n_kv/4, chunk] (f32), and a quantized KV cache is read through an f16 copy of
    // one layer's K and V (one KV head at a time with --fattn-head-tile). That grows with history x chunk, so the footprint of the last (shallower) pass is no guide and a pass that runs out of device
    // memory half way cannot recover: size it from the history. On GTX 1070 the formula was 8..180 MiB above every footprint measured from 32k to 196k tokens (docs/plans/qwen4-layer-major.md).
    int64_t qsa_cell = 0;     // qwen4exp: bytes of the estimate that each query token of an attention group costs
    if (model.arch == LLM_ARCH_QWEN4EXP && mem_.attn != nullptr) {
        // in a decode the end of the batch is known; an idle preparation expects its tokens behind what sequence 0 holds now (lm_acquire checks that the batch is not deeper)
        const int64_t depth = (in_decode ? std::max<int64_t>(S.plan_cells, n_tokens) : (int64_t) memory->seq_pos_max(0) + 1 + n_tokens) + 256;
        int64_t kv_per_cell = 0;     // bytes of one cell in the attention cache: lazily committed rows come out of the free device memory while the pass runs
        int64_t n_head_kv   = 1;
        for (int il = 0; il < (int) model.hparams.n_layer(); ++il) {
            if (!model.hparams.is_recr(il)) {
                kv_per_cell += (int64_t) (ggml_row_size(mem_.attn->type_k(), model.hparams.n_embd_k_gqa(il)) + ggml_row_size(mem_.attn->type_v(), model.hparams.n_embd_v_gqa(il)));
                n_head_kv    = std::max<int64_t>(n_head_kv, model.hparams.n_head_kv(il));
            }
        }
        int64_t copy_per_cell = (ggml_is_quantized(mem_.attn->type_k()) ? 2*(int64_t) model.hparams.n_embd_k_gqa_max() : 0) +
                                (ggml_is_quantized(mem_.attn->type_v()) ? 2*(int64_t) model.hparams.n_embd_v_gqa_max() : 0);
        if (llama_fattn_head_tile_on()) {
            copy_per_cell /= n_head_kv;
        }
        sched_est = (int64_t) ((48.0 + 0.135*(double) wmax)*1048576.0) + depth*(3*(int64_t) wmax + copy_per_cell) + (mem_.attn->is_lazy() ? n_tokens*kv_per_cell : 0) + S.est_extra;
        S.acq_depth = depth;
        qsa_cell    = 3*depth;
    }
    int64_t need = slot_total + (int64_t) n_halves*(int64_t) half + swa_total + (int64_t) dsv4_carry_bytes + sched_est + (int64_t) 64*1048576;

    // qwen4exp: when there is no room for whole chunks, the attention of each layer piece takes its queries in groups (the score and mask tables then exist for one group only). A query token
    // selects and attends on its own, so groups compute the same attention; each group reads the cache again, so the largest group that fits is taken.
    S.qsa_group = 0;
    std::vector<int32_t> groups;
    for (const int32_t g : { 1024, 512, 256, 128 }) {
        // not for an idle preparation: in a decode the context's compute buffers can be given back first, which costs no speed
        if (qsa_cell > 0 && g < wmax && in_decode) {
            groups.push_back(g);
        }
    }
    const int64_t need_whole  = need;
    const int64_t sched_whole = sched_est;
    const auto use_group = [&](int32_t g) {     // 0: whole chunks
        const int64_t less = g > 0 ? qsa_cell*(int64_t) (wmax - g) : 0;
        need        = need_whole  - less;
        sched_est   = sched_whole - less;
        S.qsa_group = g;
    };

    auto * const vram_hook = lm_follower ? nullptr : llama_lm_vram_hook;     // H94: the follower's GPU has no hybrid expert cache
    static const int64_t dev_rows_env = getenv("LLAMA_LM_DEV_ROWS") != nullptr ? (int64_t) atoll(getenv("LLAMA_LM_DEV_ROWS")) : -1;
    const auto take_room = [&]() { return S.pool_win ? llama_lm_window_hook(this, need, P.n_slots, 1) : vram_hook(this, need, 1); };
    if ((S.pool_win || vram_hook != nullptr) && !take_room()) {
        bool made  = false;
        bool freed = false;
        if (P.free_main_sched != 0 && in_decode && !S.main_freed && !sched_need_reserve && sched) {
            lm_main_sched_free();
            freed = true;
            made  = take_room();
        }
        for (size_t i = 0; i < groups.size() && !made; ++i) {
            use_group(groups[i]);
            made = take_room();
        }
        if (!made) {
            use_group(0);
            if (freed) {
                lm_main_sched_back();
            }
            // review 2026-11-22: device rows through the hybrid hook (ask for need + rows, fall back to need) sized the rows from all free memory after a refusal (inside the server's keep-free
            // margin) and cost a shrink, a regrow and a second shrink per pass; with the hook the rows stay on the host until that path can be validated
            LLAMA_LOG_WARN("%s: lm-prefill: could not make %.0f MiB of device memory available; this batch takes the ordinary path\n", __func__, (double) need/1048576.0);
            return false;
        }
    }
    if (!S.pool_win && vram_hook == nullptr) {
        // no expert cache to shrink (dense models, MoE without the hybrid engine): the room has to exist already. A pass that runs out of device memory half way has changed the cache, and the
        // allocator of ggml does not survive a failed reservation, so the check is made BEFORE anything is touched
        // T-DV-08: LLAMA_LM_KEEP_FREE_MIB keeps that much device memory free while the pass runs (the crowded rule, e.g. 16000); the default margin is 96 MiB
        static const int64_t keep_free = getenv("LLAMA_LM_KEEP_FREE_MIB") != nullptr ? (int64_t) atoll(getenv("LLAMA_LM_KEEP_FREE_MIB"))*1048576 : 0;
        const int64_t margin = std::max<int64_t>((int64_t) 96*1048576, keep_free);
        const int64_t held   = dstream ? (int64_t) dstream->held_bytes() : 0;     // the decode ring of slots gives its memory back for the pass
        const int64_t free_b = lm_dev_free(P.device) + held;
        for (size_t i = 0; i < groups.size() && free_b < need + margin; ++i) {
            use_group(groups[i]);
        }
        if (free_b < need + margin) {
            LLAMA_LOG_WARN("%s: lm-prefill: %.0f MiB of device memory are free, the pass needs %.0f MiB (slot window %.0f + slab %.0f + compute buffer %.0f + margin %.0f); this batch takes the ordinary path\n",
                           __func__, (double) free_b/1048576.0, (double) (need + margin)/1048576.0, (double) slot_total/1048576.0, 2*(double) half/1048576.0, (double) sched_est/1048576.0, (double) (margin + 64*1048576)/1048576.0);
            return false;
        }
    }
    S.est_pass = mem_.dsv4 != nullptr || model.arch == LLM_ARCH_QWEN4EXP ? sched_est : 0;
    if (S.qsa_group > 0 && lm_log_on()) {
        LLAMA_LOG_WARN("%s: lm-prefill: the attention takes %d query tokens at a time (%.0f MiB less than with chunks of %d)\n", __func__, (int) S.qsa_group,
                       (double) (need_whole - need)/1048576.0, (int) wmax);
    }
    if (dstream && dstream->held_bytes() > 0) {
        dstream->suspend();
        reset_graph_reuse();     // a graph built while the ring is away has no markers and must not be reused after it is back
    }
    S.free_pre   = lm_dev_free(P.device);
    S.slot_total = slot_total;
    S.cur_w      = wmax;
    S.alloc_w    = wmax;
    S.vram_hooked = vram_hook != nullptr || S.pool_win;
    if (S.pool_win) {
        S.ls->lm_window_bind = llama_moe_hybrid_window_bind_impl;
    } else {
        S.ls->lm_window_bind = nullptr;
    }
    S.ls->lm_window_inplace = S.pool_win && lm_inplace_wanted(model);     // T-POOL-04: remaps for every pool window ...
    S.ls->lm_inplace_now    = S.ls->lm_window_inplace && in_decode;       // ... read in place only for what is staged inside a decode

    S.slots_live = true;    // also for a window that is only partly allocated: lm_release frees what exists
    if (!S.ls->lm_alloc_slots()) {
        LLAMA_LOG_WARN("%s: lm-prefill: the slot window could not be allocated (%s); this batch takes the ordinary path\n", __func__, S.ls->error_msg.c_str());
        lm_release();
        return false;
    }

    // T-DV-08g device row store: the rows of the row store that fit in the device memory left beyond the pass's own need (and a margin: LLAMA_LM_KEEP_FREE_MIB, at least 1 GiB) stay on the
    // device, behind the two chunk buffers of the slab, and a piece reads them in place and copies its result back device to device; only the rest goes through the pinned host slab (a 25k-token
    // pass spent 12.7 s of 69 s in those host copies). LLAMA_LM_DEV_ROWS: -1 = as many as fit (default), 0 = none (all rows on the host), N = at most N rows
    int64_t drows = 0;
    if (hslab && vram_hook == nullptr) {
        static const int64_t keep_free_d  = getenv("LLAMA_LM_KEEP_FREE_MIB") != nullptr ? (int64_t) atoll(getenv("LLAMA_LM_KEEP_FREE_MIB"))*1048576 : 0;
        if (dev_rows_env != 0) {
            // the slot window is allocated already (lm_alloc_slots above); the slab's chunk buffers, the masks, the carries and the compute buffer are still to come
            const int64_t avail = lm_dev_free(P.device) - (int64_t) n_halves*(int64_t) half - swa_total - (int64_t) dsv4_carry_bytes - sched_est
                                - std::max<int64_t>((int64_t) 1024*1048576, keep_free_d);
            drows = std::min<int64_t>(hs_rows, std::max<int64_t>(avail, 0)/(int64_t) row_b);
            if (dev_rows_env > 0) {
                drows = std::min<int64_t>(drows, dev_rows_env);
            }
            if (drows < (int64_t) wmax) {
                drows = 0;      // not one chunk: all rows on the host
            }
            if (S.hcarry_on && drows >= hs_rows && mem_.dsv4 != nullptr) {
                const size_t topk_row = (size_t) std::max(dsv4_topk_max, 1)*sizeof(int32_t);
                const size_t cand_row = (size_t) std::max(dsv4_cand_max, 1)*sizeof(int32_t);
                const size_t full     = 2*dsv4_pre_half + GGML_PAD(topk_row*(size_t) seg_tokens, (size_t) 256) + GGML_PAD(cand_row*(size_t) seg_tokens, (size_t) 256);
                if ((int64_t) (full - dsv4_carry_bytes) <= avail - (int64_t) drows*(int64_t) row_b) {
                    S.hcarry_on      = false;
                    dsv4_topk_off    = 2*dsv4_pre_half;
                    dsv4_cand_off    = dsv4_topk_off + GGML_PAD(topk_row*(size_t) seg_tokens, (size_t) 256);
                    dsv4_carry_bytes = full;
                }
            }
        }
    }
    if (hslab) {
        // a chunk is on the device only when all its rows are, so the host slab starts at most one chunk below the device rows' end
        const int64_t hrow0  = drows >= hs_rows ? hs_rows : std::max<int64_t>(0, drows - (int64_t) wmax);
        const size_t  hbytes = row_b * (size_t) (hs_rows - hrow0);
        if (hbytes > 0 && (!S.hslab || S.hslab_half < hbytes)) {
            S.hslab.reset();
            S.hslab.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), hbytes));
            if (!S.hslab) {
                LLAMA_LOG_WARN("%s: lm-prefill: the host slab (%.1f MiB pinned) could not be allocated; this batch takes the ordinary path\n", __func__, (double) hbytes/1048576.0);
                S.hslab_half = 0;
                lm_release();
                return false;
            }
            S.hslab_half = hbytes;
        }
        S.drows = drows;
        S.hrow0 = hrow0;
    }
    if (S.hcarry_on) {
        if (!S.hcarry || S.hcarry_bytes < hcarry_hb) {
            S.hcarry.reset();
            S.hcarry.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), hcarry_hb));
            if (!S.hcarry) {
                LLAMA_LOG_WARN("%s: lm-prefill: the host carries (%.1f MiB pinned) could not be allocated; this batch takes the ordinary path\n", __func__, (double) hcarry_hb/1048576.0);
                S.hcarry_bytes = 0;
                lm_release();
                return false;
            }
            S.hcarry_bytes = hcarry_hb;
        }
        S.hcarry_cand_off = hcarry_hb_cand;
    }
    {
        // T-DV-08k: opt-in (LLAMA_LM_HS_ASYNC=1). Measured 2026-11-22: crowded 24k 67.1 s against 67.9 s synchronous (the single slot's package copy is the bound there), two slots with
        // host rows 61.1 s against 61.8 s: the hidden row copies (13.2 s) come back as slower pieces (+12 ms each: the pieces' own small input uploads queue behind the 160 MB prefetch on
        // the copy engine, the G23 effect). It pays only once the prefetch is paced in small pieces and where host-row copies are a large share of the pass.
        static const bool hs_async_env = getenv("LLAMA_LM_HS_ASYNC") != nullptr && atoi(getenv("LLAMA_LM_HS_ASYNC")) != 0;
        S.hs_pipe = hslab && drows < hs_rows && n_halves == 2 && hs_async_env;     // device rows (a split store) run in place and leave the chunk buffers to the host pieces
        if (S.hs_pipe && !S.copy_be) {
            S.copy_be.reset(ggml_backend_cuda_init(P.device));
            S.copy_be2.reset(ggml_backend_cuda_init(P.device));
            if (S.copy_be && S.copy_be2) {
                ggml_backend_dev_t cdev = ggml_backend_get_device(S.copy_be.get());
                for (auto & e : S.pipe_ev) {
                    e.reset(ggml_backend_event_new(cdev));
                }
                for (auto & e : S.pipe_ev_out) {
                    e.reset(ggml_backend_event_new(cdev));
                }
                S.pipe_ev_cout.reset(ggml_backend_event_new(cdev));
                S.pipe_ev_cin.reset(ggml_backend_event_new(cdev));
            }
            if (!S.copy_be || !S.copy_be2 || !S.pipe_ev[0] || !S.pipe_ev[1] || !S.pipe_ev_out[0] || !S.pipe_ev_out[1] || !S.pipe_ev_cout || !S.pipe_ev_cin) {
                LLAMA_LOG_WARN("%s: lm-prefill: the copy streams of the host row store could not be created; its copies stay synchronous\n", __func__);
                for (auto & e : S.pipe_ev) {
                    e.reset();
                }
                for (auto & e : S.pipe_ev_out) {
                    e.reset();
                }
                S.pipe_ev_cout.reset();
                S.pipe_ev_cin.reset();
                S.copy_be.reset();
                S.copy_be2.reset();
            }
        }
        S.hs_pipe = S.hs_pipe && S.copy_be != nullptr;
    }
    S.slab.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(P.device), (size_t) n_halves*half + (size_t) drows*row_b));
    if (!S.slab) {
        LLAMA_LOG_WARN("%s: lm-prefill: the activation slab (%.1f MiB) could not be allocated; this batch takes the ordinary path\n", __func__, (2*(double) half + (double) drows*(double) row_b)/1048576.0);
        lm_release();
        return false;
    }
    S.slab_half   = half;
    S.slab_halves = n_halves;
    S.slab_extra  = (size_t) drows*row_b;
    S.slab_tokens = seg_tokens;
    if (swa_total > 0) {
        S.swa_mask.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(P.device), (size_t) swa_total));
        if (!S.swa_mask) {
            LLAMA_LOG_WARN("%s: lm-prefill: the window masks (%.1f MiB) could not be allocated; this batch takes the ordinary path\n", __func__, (double) swa_total/1048576.0);
            lm_release();
            return false;
        }
        S.swa_mask_slot  = swa_slot;
        S.swa_mask_slots = swa_slots;
        S.swa_inp_off    = (size_t) swa_mask_total;
        S.swa_inp_slot   = inp_slot;
        S.swa_alloc_bytes = (size_t) swa_total;
    }
    if (dsv4_carry_bytes > 0) {
        S.dsv4_carry.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(P.device), dsv4_carry_bytes));
        if (!S.dsv4_carry) {
            LLAMA_LOG_WARN("%s: lm-prefill: the V4.1 carries (%.1f MiB) could not be allocated; this batch takes the ordinary path\n", __func__, (double) dsv4_carry_bytes/1048576.0);
            lm_release();
            return false;
        }
        S.dsv4_carry_bytes = dsv4_carry_bytes;
        S.dsv4_pre_half    = dsv4_pre_half;
        S.dsv4_topk_off    = dsv4_topk_off;
        S.dsv4_cand_off    = dsv4_cand_off;
        S.dsv4_topk_max    = dsv4_topk_max;
        S.dsv4_cand_max    = dsv4_cand_max;
    }
    S.pass_done    = false;
    S.t_acquire_us = ggml_time_us() - t_a0;

    // the pass runs on its own scheduler: its compute buffer is allocated by the pass and returned with it, and the context's persistent decode graphs keep the buffer they were planned on.
    // It is swapped in by lm_run (decode() reserves the context's own scheduler first).
    S.sched_pp.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), 8192, false, cparams.op_offload));
    if (!S.sched_pp) {
        LLAMA_LOG_WARN("%s: lm-prefill: the pass scheduler could not be created; this batch takes the ordinary path\n", __func__);
        lm_release();
        return false;
    }
    S.pass_cb    = cparams.cb_eval;
    S.pass_cb_ud = cparams.cb_eval_user_data;
    if (cparams.cb_eval != nullptr) {
        ggml_backend_sched_set_eval_callback(S.sched_pp.get(), cparams.cb_eval, cparams.cb_eval_user_data);     // the debug hash callback (LLAMA_DEBUG_LAYER_HASH) sees the pass's pieces too
    }

    S.live = true;
    decline_guard.ok = true;
    return true;
}

void llama_context::lm_pass_measure() {
    auto & S = *lm_state;

    // G40: what this pass really took on the device besides the slot window and the slab (the next pass asks for it)
    if (S.live && S.free_pre > 0) {
        // the V4.1 carries are part of the footprint here but are asked for apart (need), so they are taken out of the measurement (review 2026-11-22: counted twice before)
        const int64_t var = S.free_pre - lm_dev_free(S.p.device) - S.slot_total - (int64_t) S.slab_halves*(int64_t) S.slab_half - (int64_t) S.slab_extra - (int64_t) S.swa_alloc_bytes
                          - (int64_t) S.dsv4_carry_bytes;
        // a pass of a few tokens (the 4-token tail behind a checkpoint) measures only the fixed cost; scaled by the width ratio it asked for 2 GB and starved the next pass (found 2026-10-20)
        if (var > 0 && S.cur_w >= 256) {
            S.var_meas  = var;
            S.var_w     = S.cur_w;
            S.var_depth = S.plan_depth;
        }
        if (lm_log_on()) {
            LLAMA_LOG_WARN("lm-prefill: footprint beyond the slot window and the slab: %.0f MiB (widest chunk %d)\n", (double) var/1048576.0, (int) S.cur_w);
        }
        if (S.est_pass > 0 && var > S.est_pass && model.arch == LLM_ARCH_QWEN4EXP) {
            S.est_extra += var - S.est_pass;
        }
        if (S.est_pass > 0 && var > S.est_pass) {
            LLAMA_LOG_WARN("lm-prefill: the pass took %.0f MiB beyond its compute-buffer estimate of %.0f MiB (widest chunk %d, depth %lld): the device rows and a keep-free margin were sized on the estimate\n",
                           (double) (var - S.est_pass)/1048576.0, (double) S.est_pass/1048576.0, (int) S.cur_w, (long long) S.plan_depth);
        }
    }
    S.free_pre = 0;
    S.est_pass = 0;
}

void llama_context::lm_pass_sched_out() {
    auto & S = *lm_state;
    if (S.sched_swapped) {
        ggml_backend_sched_synchronize(sched.get());
        S.sched_est = 0;
        for (auto * b : backend_ptrs) {
            if (ggml_backend_is_cuda(b)) {
                S.sched_est = std::max<size_t>(S.sched_est, ggml_backend_sched_get_buffer_size(sched.get(), b));
            }
        }
        std::swap(sched, S.sched_pp);
        S.sched_swapped = false;
    }
}

void llama_context::lm_pass_end() {
    auto & S = *lm_state;
    if (!(S.keep && S.live && S.pass_done)) {
        lm_release();
        return;
    }
    // the next decode adopts the slot window (the first banks are being copied into it), the slab and the pass scheduler; the expert cache stays small
    lm_pass_measure();
    lm_pass_sched_out();
    S.keep        = false;
    S.pass_done   = false;
    S.carried     = true;
    S.armed       = true;
    S.armed_batch = false;
    S.armed_n     = 0;
    S.armed_w     = S.alloc_w;
    S.n_carry++;
    if (lm_log_on()) {
        LLAMA_LOG_WARN("lm-prefill: resources kept for the next pass (%lld so far)\n", (long long) S.n_carry);
    }
}

void llama_context::lm_expect_more(int64_t n_tokens) {
    if (lm_state != nullptr) {
        lm_state->expect_n = n_tokens;
    }
}

void llama_context::lm_ple_hint(const llama_token * tokens, int64_t n_tokens, bool next) {
    // a few tokens read few rows: the input of the graph asks for them in time
    if (lm_state == nullptr || lm_follower || tokens == nullptr || n_tokens < 64) {
        return;
    }
    static const bool on = getenv("LLAMA_LM_PLE_PF") == nullptr || atoi(getenv("LLAMA_LM_PLE_PF")) != 0;
    if (!on || model.arch != LLM_ARCH_QWEN4EXP || model.per_layer_tok_embd == nullptr || model.can_prefetch.count(model.per_layer_tok_embd) == 0) {
        return;
    }
    auto & S = *lm_state;
    if (!S.ple_ra) {
        const auto * m = static_cast<const llama_model_qwen4exp *>(&model);
        S.ple_ra = std::make_unique<llama_ple_readahead>(model.per_layer_tok_embd,
                [m](const llama_token * t, size_t i0, size_t i1, std::vector<int32_t> & rows) { m->ple_rows(t, i0, i1, rows); }, lm_log_on());
    }
    // rows that are read long before they are used can leave the cache again, so one job is bounded
    S.ple_ra->hint(tokens, (size_t) std::min<int64_t>(n_tokens, 65536), next);
}

void llama_context::lm_release() {
    auto & S = *lm_state;
    const int64_t t_r0 = ggml_time_us();

    lm_pass_measure();
    lm_pass_sched_out();
    S.sched_pp.reset();     // frees the pass's compute buffer
    if (S.slots_live) {
        if (S.pool_win && S.pass_done) {
            // T-POOL-04: the banks the pass left in its window slots stay usable: the cache takes experts from them instead of the host
            std::vector<const ggml_tensor *> left((size_t) S.p.n_slots, nullptr);
            for (int s = 0; s < S.p.n_slots && s < (int) S.ls->slots.size(); ++s) {
                const auto & slot = S.ls->slots[(size_t) s];
                if (slot.logical_layer >= 0 && slot.logical_layer < (int) model.layers.size() && slot.generation > 0) {
                    left[(size_t) s] = model.layers[(size_t) slot.logical_layer].ffn_up_exps;
                }
            }
            llama_moe_hybrid_window_keep_impl(left.data(), (int) left.size());
        }
        S.ls->lm_release_slots();
        S.slots_live = false;
    }
    S.pass_done = false;
    lm_reuse_end(S);    // T-POOL-01: the expert cache may be resized again (before the hook below)
    lm_ring_drop();     // T-RT-2: after the feed is idle (lm_release_slots waits), before the expert cache regrows
    S.slab.reset();
    // T-HS-1: the pinned host slab and the pinned host carries are per-pass scratch. Every row is written before a later piece reads it, inside the same pass (the embed piece
    // writes the rows; each layer's carry producer runs before its consumers), and decode never reads them. They are freed here and allocated again by the next pass that needs them
    // (about 0.26 s per 2 GiB pinned). LLAMA_LM_HOST_SLAB_RELEASE=0 keeps them resident, the previous behaviour.
    {
        static const bool hs_release = getenv("LLAMA_LM_HOST_SLAB_RELEASE") == nullptr || atoi(getenv("LLAMA_LM_HOST_SLAB_RELEASE")) != 0;
        if (hs_release) {
            S.hslab.reset();
            S.hcarry.reset();
            S.hcarry_bytes = 0;
        }
    }
    S.slab_halves = 2;
    S.slab_extra = 0;
    S.drows      = 0;
    S.hrow0      = 0;
    S.dsv4_carry.reset();
    S.dsv4_carry_bytes = 0;
    S.swa_mask.reset();
    S.swa_mask_slot  = 0;
    S.swa_mask_slots = 0;
    S.swa_inp_off = S.swa_inp_slot = S.swa_alloc_bytes = 0;
    if (S.ctx_sched_freed) {
        // T-DV-08: the context's scheduler comes back (after the slots and the slab are gone) before anything outside the pass can use it
        S.ctx_sched_freed  = false;
        lm_sched_restore();
    }
    S.live = false;
    S.armed = false;
    S.armed_batch = false;
    S.keep = false;
    S.carried = false;

    if (dstream && dstream->is_suspended()) {
        if (!dstream->resume()) {
            LLAMA_LOG_ERROR("%s: dense-stream: could not take the ring of slots back from the pass\n", __func__);
        }
        reset_graph_reuse();
    }
    if (S.vram_hooked && S.pool_win && S.main_freed) {
        llama_lm_window_hook(this, 0, 0, 2);     // the context's compute buffers need the window's memory back now
    }
    lm_main_sched_back();     // before the expert cache takes the room back
    const int64_t t_r1 = ggml_time_us();
    if (S.vram_hooked && S.pool_win) {
        llama_lm_window_hook(this, 0, 0, 0);
    } else if (S.vram_hooked && llama_lm_vram_hook != nullptr) {
        llama_lm_vram_hook(this, 0, 0);
    }
    S.vram_hooked = false;
    if (lm_log_on()) {
        LLAMA_LOG_WARN("lm-prefill: resources: acquire %.0f ms, release %.0f ms (+ %.0f ms for the expert cache)\n", (double) S.t_acquire_us/1e3, (double) (t_r1 - t_r0)/1e3, (double) (ggml_time_us() - t_r1)/1e3);
    }
}

//
// the pass
//

// returns 0 when the batch is done, 1 when nothing was run (the caller takes the ordinary path), < 0 on a failure after the memory was changed
//
// H94: the sequence split over two GPUs (plan H94)
//

extern "C" {
#ifdef _WIN32
__declspec(dllimport)
#endif
bool ggml_backend_cuda_peer_copy(void * dst, int dst_dev, const void * src, int src_dev, size_t nbytes);
}

// the tensors of recurrent layer il with one row per cell: r, s and, with rs_replay, the pending gdn inputs (null otherwise)
static std::array<ggml_tensor *, 5> lm_rs_rows(const llama_memory_recurrent_context * rc, int il) {
    return { rc->get_r_l(il), rc->get_s_l(il), rc->get_spk_l(il), rc->get_spv_l(il), rc->get_spgb_l(il) };
}

// copy n_rows rows (row = nb[1] bytes, a KV cell or a recurrent cell) of one tensor into another, through host memory
static void lm_copy_rows(ggml_tensor * src, int64_t src_row, ggml_tensor * dst, int64_t dst_row, int64_t n_rows, std::vector<uint8_t> & stage) {
    const size_t rb = src->nb[1];
    GGML_ASSERT(dst->nb[1] == rb);
    stage.resize((size_t) n_rows*rb);
    ggml_backend_tensor_get(src, stage.data(), (size_t) src_row*rb, stage.size());
    ggml_backend_tensor_set(dst, stage.data(), (size_t) dst_row*rb, stage.size());
}

llama_lm_peer_worker::~llama_lm_peer_worker() {
    {
        std::lock_guard<std::mutex> lk(m);
        stop = true;
    }
    cv.notify_all();
    if (th.joinable()) {
        th.join();
    }
    std::free(prefix_buf);
}

// H121: with the default the buffer is kept between passes and not zeroed (its pages stay resident); LLAMA_LM_PREFIX_PERSIST=0 allocates a zeroed one per pass, as before
static bool lm_prefix_persist() {
    static const bool v = getenv("LLAMA_LM_PREFIX_PERSIST") == nullptr || atoi(getenv("LLAMA_LM_PREFIX_PERSIST")) != 0;
    return v;
}

uint8_t * llama_lm_peer_worker::prefix_reserve(size_t n) {
    if (lm_prefix_persist()) {
        if (n > prefix_cap) {
            constexpr size_t step = (size_t) 128 << 20;
            std::free(prefix_buf);
            prefix_cap = (n + step - 1) / step * step;
            prefix_buf = static_cast<uint8_t *>(std::malloc(prefix_cap));
            if (prefix_buf == nullptr) {
                prefix_cap = 0;
            }
        }
    } else {
        std::free(prefix_buf);
        prefix_buf = static_cast<uint8_t *>(std::malloc(n > 0 ? n : 1));
        prefix_cap = prefix_buf != nullptr ? n : 0;
        if (prefix_buf != nullptr) {
            std::memset(prefix_buf, 0, n);      // what a freshly resized vector does: this is the cost the default avoids
        }
    }
    return prefix_buf;
}

void llama_lm_peer_worker::start(llama_context * follower) {
    ctx = follower;
    th = std::thread([this]() {
        std::unique_lock<std::mutex> lk(m);
        for (;;) {
            cv.wait(lk, [&] { return stop || have; });
            if (stop) {
                return;
            }
            have = false;
            lk.unlock();
            int rc = -9;
            try {
                llama_batch b = {};
                b.n_tokens = (int32_t) tokens.size();
                b.token    = tokens.data();
                b.pos      = pos.data();
                b.n_seq_id = n_seq_id.data();
                b.seq_id   = seq_id_ptr.data();
                b.logits   = logits_flag.data();
                llama_memory_clear(llama_get_memory(ctx), true);     // the follower holds nothing between passes
                bool prefix_ok = true;
                if (prefix_n > 0) {
                    // the batch continues a sequence: the K/V cells and the recurrent state of the earlier batches go over in one piece (plan H93: exact)
                    const size_t n_in = prefix_n;
                    prefix_n  = 0;
                    prefix_ok = llama_state_seq_set_data_ext(ctx, prefix_buf, n_in, 0, LLAMA_STATE_SEQ_FLAGS_NONE) == n_in;
                    if (!lm_prefix_persist()) {
                        std::free(prefix_buf);
                        prefix_buf = nullptr;
                        prefix_cap = 0;
                    }
                }
                if (prefix_ok) {
                    ctx->lm_role = 2;
                    ctx->lm_link = link;
                    link->joined.store(false);
                    rc = llama_decode(ctx, b);
                    if (rc == 0 && !link->joined.load()) {
                        // the follower's decode returned without running the pass (it took the ordinary path): the leader would wait for hops that never come
                        LLAMA_LOG_ERROR("lm-prefill: the follower did not take the batch into the pass\n");
                        rc = -9;
                    }
                } else {
                    LLAMA_LOG_ERROR("lm-prefill: the follower could not take the sequence state of the earlier batches\n");
                }
            } catch (const std::exception & e) {
                LLAMA_LOG_ERROR("lm-prefill: the follower failed: %s\n", e.what());
            }
            ctx->lm_role = 0;
            ctx->lm_link = nullptr;
            link->fstate.store(rc == 0 && link->fstate.load() != -1 ? 1 : -1);
            if (rc != 0) {
                link->abort.store(true);
                link->cv.notify_all();
            }
            lk.lock();
            result.store(rc);
            done.store(1);
            cv_done.notify_all();
        }
    });
}

void llama_lm_peer_worker::kick(llama_lm_link * l, const llama_batch & b, bool want_logits, size_t prefix_bytes) {
    const int32_t n = b.n_tokens;
    tokens.assign(b.token, b.token + n);
    pos.assign(b.pos, b.pos + n);
    n_seq_id.assign((size_t) n, 1);
    seq_ids.assign((size_t) n, 0);
    seq_id_ptr.resize((size_t) n);
    for (int32_t i = 0; i < n; ++i) {
        seq_id_ptr[(size_t) i] = &seq_ids[(size_t) i];
    }
    logits_flag.assign((size_t) n, 0);
    logits_flag[(size_t) n - 1] = want_logits ? 1 : 0;
    link     = l;
    prefix_n = prefix_bytes;
    {
        std::lock_guard<std::mutex> lk(m);
        done.store(0);
        have = true;
    }
    cv.notify_all();
}

int llama_lm_peer_worker::wait() {
    std::unique_lock<std::mutex> lk(m);
    cv_done.wait(lk, [&] { return done.load() == 1; });
    return result.load();
}

extern bool llama_kv_lazy_suppress;   // llama-kv-cache.cpp

void llama_lm_prefill_follower_scope(bool on) {
    llama_kv_lazy_suppress = on;
}

bool llama_context::lm_set_peer(llama_context * follower, int32_t min_tokens) {
    if (follower == nullptr || follower == this || lm_state == nullptr || follower->lm_state == nullptr || lm_follower) {
        return false;
    }
    // the recurrent rows go from one card to the other as they are: with rs_replay both contexts need the same layout
    if (follower->cparams.rs_replay != cparams.rs_replay || (cparams.rs_replay && follower->cparams.n_rs_seq != cparams.n_rs_seq)) {
        LLAMA_LOG_ERROR("%s: lm-prefill: the two contexts have different recurrent state layouts (n_rs_seq %u and %u)\n", __func__, cparams.n_rs_seq, follower->cparams.n_rs_seq);
        return false;
    }
    auto & S = *lm_state;
    follower->lm_follower = true;
    // H102: the follower's banks are the leader's bytes, already page-locked (portable) by the hybrid engine: read them there instead of page-locking the follower's own mapping bank by bank
    // (the registration of 432 MiB cost ~80 ms of every bank's stage, 117 ms against 69 ms of the copy itself)
    if (getenv("LLAMA_LM_PEER_OWN_SRC") == nullptr && follower->lm_state->ls) {
        int n_re = 0, n_all = 0, n_bad = 0;
        static const bool verify = getenv("LLAMA_LM_PEER_VERIFY") != nullptr;
        for (auto & pkg : follower->lm_state->ls->pkg_cache) {
            for (auto & m : pkg.members) {
                if (m.src == nullptr || m.src->buffer == nullptr || !ggml_backend_buffer_is_host(m.src->buffer)) {
                    continue;
                }
                n_all++;
                const ggml_tensor * t = model.get_tensor(ggml_get_name(m.src));
                if (t != nullptr && t != m.src && t->data != nullptr && t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer) &&
                    t->type == m.src->type && ggml_nbytes(t) == ggml_nbytes(m.src) && ggml_are_same_shape(t, m.src)) {
                    if (verify && m.src->data != nullptr && std::memcmp(t->data, m.src->data, ggml_nbytes(t)) != 0) {
                        n_bad++;
                        LLAMA_LOG_WARN("%s: lm-prefill: %s differs between the leader and the follower mapping\n", __func__, ggml_get_name(t));
                    }
                    m.src = t;
                    n_re++;
                }
            }
        }
        LLAMA_LOG_INFO("%s: lm-prefill: %d of %d host sources of the follower read the leader's banks\n", __func__, n_re, n_all);
        if (verify) {
            LLAMA_LOG_WARN("%s: lm-prefill: %d of %d host sources of the follower read the leader's banks, %d differ in content\n", __func__, n_re, n_all, n_bad);
        }
    }
    S.peer_ctx    = follower;
    S.peer_min    = min_tokens;
    S.peer_worker = std::make_unique<llama_lm_peer_worker>();
    S.peer_worker->start(follower);

    // warm the follower up with one ordinary pass of its own (kernel loading, first allocations): the first split pass would otherwise pay them
    {
        const int32_t n_warm = std::min<int32_t>({ 2*follower->lm_state->p.ubatch + 64, (int32_t) follower->get_cparams().n_batch, (int32_t) follower->get_cparams().n_ctx - 64 });
        if (n_warm >= follower->lm_state->p.min_tokens) {
            std::vector<llama_token> toks((size_t) n_warm, 1);
            std::vector<llama_pos>   pos((size_t) n_warm);
            std::vector<int32_t>     nsid((size_t) n_warm, 1);
            std::vector<llama_seq_id> sid((size_t) n_warm, 0);
            std::vector<llama_seq_id *> sidp((size_t) n_warm);
            std::vector<int8_t>      lg((size_t) n_warm, 0);
            for (int32_t i = 0; i < n_warm; ++i) {
                pos[(size_t) i]  = i;
                sidp[(size_t) i] = &sid[(size_t) i];
            }
            llama_batch b = {};
            b.n_tokens = n_warm; b.token = toks.data(); b.pos = pos.data(); b.n_seq_id = nsid.data(); b.seq_id = sidp.data(); b.logits = lg.data();
            const int64_t t_w0 = ggml_time_us();
            const int rc = llama_decode(follower, b);
            llama_memory_clear(llama_get_memory(follower), true);
            LLAMA_LOG_INFO("%s: lm-prefill: the follower's warm-up pass of %d tokens: %d, %.0f ms\n", __func__, (int) n_warm, rc, (double) (ggml_time_us() - t_w0)/1e3);
        }
    }
    return true;
}

bool llama_lm_prefill_set_peer(struct llama_context * leader, struct llama_context * follower, int32_t min_tokens) {
    return leader != nullptr && leader->lm_set_peer(follower, min_tokens);
}

int llama_context::lm_run(const llama_lm_plan & pl, uint32_t n_outputs_all) {
    auto & S  = *lm_state;
    auto & ls = *S.ls;
    const auto & P = S.p;
    const auto & hparams = model.hparams;

    // low free memory after a decode makes the pass slow (plan 11.11): the Engram prefetch window is 1 while memory stays tight (mem_tight, else 8), and a V4.1 pass of >= 16 chunks trims
    // the working set first (LLAMA_LM_TRIM_WS=0/1 decides, skipped while LLAMA_LM_TRIM_AVAIL_MIB, default 8192, is available)
    const bool   is_v41   = model.arch == LLM_ARCH_DEEPSEEK41;
    const char * trim_env = getenv("LLAMA_LM_TRIM_WS");
    const bool   trim_ws  = trim_env != nullptr ? atoi(trim_env) != 0 : (is_v41 && pl.widths.size() >= 16);
    bool         mem_tight = false;      // the machine is still short of free memory after the (optional) trim: the Engram prefetch thread then runs just in time (window 1)
    if ((is_v41 || trim_ws) && !lm_follower) {
        const auto env_mib = [](const char * name, int64_t def) {
            const char * v = getenv(name);
            return std::min<int64_t>(v != nullptr && *v ? atoll(v) : def, (int64_t) 1 << 30);
        };
        const int64_t floor_mib  = env_mib("LLAMA_LM_TRIM_AVAIL_MIB", 8192);
        const int64_t tight_mib  = env_mib("LLAMA_LM_TIGHT_AVAIL_MIB", 8192);
        const int64_t avail0     = llama_moe_hybrid_avail_phys_impl();
        if (!trim_ws) {
            LLAMA_LOG_WARN("%s: lm-prefill: %lld MiB available at the start of the pass (working-set trim off)\n", __func__, (long long) (avail0 >> 20));
        } else if (avail0 < 0 || (floor_mib > 0 && avail0 >= floor_mib*1048576)) {
            LLAMA_LOG_WARN("%s: lm-prefill: %lld MiB available at the start of the pass, working set not trimmed (>= %lld)\n", __func__, (long long) (avail0 >> 20), (long long) floor_mib);
        } else {
            const int64_t us = llama_moe_hybrid_trim_working_set_impl();
            if (us < 0) {
                LLAMA_LOG_WARN("%s: lm-prefill: working-set trim failed (%lld MiB available)\n", __func__, (long long) (avail0 >> 20));
            } else {
                LLAMA_LOG_WARN("%s: lm-prefill: working set trimmed in %.1f ms, available %lld -> %lld MiB\n", __func__, (double) us/1000.0, (long long) (avail0 >> 20),
                               (long long) (llama_moe_hybrid_avail_phys_impl() >> 20));
            }
        }
        const int64_t avail_now = llama_moe_hybrid_avail_phys_impl();
        mem_tight = tight_mib > 0 && avail_now >= 0 && avail_now < tight_mib*1048576;
    }

    if (llama_lm_stash_begin_hook != nullptr && !lm_follower) {
        llama_lm_stash_begin_hook();      // after the trim and the cache shrink, before the first bank is read
    }

    const int64_t t_start = ggml_time_us();

    const int      n_layer   = (int) hparams.n_layer();
    const int64_t  n_embd_io = lm_row_elems(model);
    const size_t   elt       = ggml_type_size(S.act_type);
    const size_t   row_bytes = (size_t) n_embd_io * elt;
    const bool     output_all = cparams.embeddings;
    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;
    const llama_batch & B = balloc->get_batch();

    ggml_backend_t backend_cuda = nullptr;
    for (auto * b : backend_ptrs) {
        if (ggml_backend_is_cuda(b)) {
            backend_cuda = b;
            break;
        }
    }
    if (backend_cuda == nullptr) {
        return 1;
    }
    ls.backend_compute = backend_cuda;
    ls.phase           = 0;

    // test hooks: LLAMA_LM_FAIL_RUN=1 declines before anything is changed (the ordinary path takes the batch), =2 fails after the first layer of the first chunk (the memory was changed)
    static const int fail_mode = getenv("LLAMA_LM_FAIL_RUN") != nullptr ? atoi(getenv("LLAMA_LM_FAIL_RUN")) : 0;
    static const int fail_at   = getenv("LLAMA_LM_FAIL_AT") != nullptr ? atoi(getenv("LLAMA_LM_FAIL_AT")) : 1;     // the n-th pass attempt (1-based) fails; 0 = every attempt
    S.n_attempt++;
    const int fail_run = (fail_at == 0 || S.n_attempt == fail_at) ? fail_mode : 0;
    if (fail_run == 1) {
        LLAMA_LOG_WARN("%s: lm-prefill: LLAMA_LM_FAIL_RUN=1: declining the batch\n", __func__);
        return 1;
    }

    // A context with rollback snapshots (MTP, n_rs_seq > 0) keeps the state in (1 + n_rs_seq) planes and builds the snapshot-writing graph. The pass writes plane 0 with the plain graph
    // and splits its chunks without the keep-tail rule, so the graphs and the memory see n_rs_seq == 0 until the pass is over (the plan checked that the seq stands in plane 0).
    // rs_replay (delta-net archs) has one plane, but another row layout and no plain graph with rollback: the pass keeps n_rs_seq, runs the replay graphs and takes the pending rows with the state.
    const lm_mem_t lmem = lm_mem_of(memory.get());

    // T-DV-08: the context resolved V4.1's fused HC ops against the stock placement. With every layer in host memory (crowded mode) the reserve put them on the CPU and turned
    // HC comb / HC post off, so the pass's pieces - which run every layer on the device, on the slot's weights - would take the unfused path: a different computation, and a first token
    // that differed from the stock (fused) one by 0.6 nats in the first crowded run. The pass uses the device's fused ops (CUDA has them: the bank-mode context enables all three)
    // and gives the context its own values back on every way out.
    struct fused_guard_t {
        llama_cparams * cp = nullptr;
        bool pre = false, comb = false, post = false;
        ~fused_guard_t() { if (cp != nullptr) { cp->fused_dsv4_hc_pre = pre; cp->fused_dsv4_hc_comb = comb; cp->fused_dsv4_hc_post = post; } }
    } fused_guard;
    if (lmem.dsv4 != nullptr) {
        fused_guard.cp   = &cparams;
        fused_guard.pre  = cparams.fused_dsv4_hc_pre;
        fused_guard.comb = cparams.fused_dsv4_hc_comb;
        fused_guard.post = cparams.fused_dsv4_hc_post;
        cparams.fused_dsv4_hc_pre = cparams.fused_dsv4_hc_comb = cparams.fused_dsv4_hc_post = true;
    }
    const bool     rs_replay = cparams.rs_replay && lmem.recr != nullptr;
    uint32_t       rs_dummy = 0;      // a memory without a recurrent cache (flint) has no snapshot count to make plain
    struct rs_plain_t {
        uint32_t * cp;
        uint32_t * mem;
        uint32_t   cp0;
        uint32_t   mem0;
        rs_plain_t(uint32_t * cp, uint32_t * mem) : cp(cp), mem(mem), cp0(*cp), mem0(*mem) { *cp = 0; *mem = 0; }
        ~rs_plain_t() { *cp = cp0; *mem = mem0; }
    } rs_plain { rs_replay ? &rs_dummy : &cparams.n_rs_seq, !rs_replay && lmem.recr != nullptr ? &lmem.recr->n_rs_seq : &rs_dummy };

    // the outputs the ordinary decode would reserve (and reset), before anything is changed
    if (output_reserve(n_outputs_all) < n_outputs_all || (n_outputs_all > 0 && logits.data == nullptr)) {
        return 1;
    }

    // from here on `sched` is the pass's scheduler (S.sched_pp holds the context's own until lm_release swaps back)
    std::swap(sched, S.sched_pp);
    S.sched_swapped = true;

    const int n_chunks = (int) pl.widths.size();
    std::vector<int64_t> chunk_t0(n_chunks);
    {
        int64_t t = 0;
        for (int c = 0; c < n_chunks; ++c) {
            chunk_t0[c] = t;
            t += pl.widths[c];
        }
    }
    // segments: as many whole chunks as fit in `segment` rows (the slab half has that many rows); the first chunk of a resumed pass can be short
    std::vector<int> seg_first;
    {
        int64_t rows = 0;
        for (int c = 0; c < n_chunks; ++c) {
            if (c == 0 || rows + pl.widths[c] > (S.hslab_on ? S.hslab_rows : P.segment)) {
                seg_first.push_back(c);
                rows = 0;
            }
            rows += pl.widths[c];
        }
        seg_first.push_back(n_chunks);
    }
    const int n_segs = (int) seg_first.size() - 1;

    // H94: the sequence split. role 0: the ordinary pass; 1: the leader of a split pass (it computes the chunks before kc); 2: the follower (the chunks from kc, the head)
    int            role = lm_role;
    llama_lm_link  link_own;
    llama_lm_link * link = lm_link;
    int            kc   = n_chunks;
    bool           ilv  = false;      // H102: the layer interleave (a batch too small for the token split: the pass is bound by the bank stream of one link)
    static const int ilv_min = getenv("LLAMA_LM_ILV_MIN") != nullptr ? atoi(getenv("LLAMA_LM_ILV_MIN")) : 128;     // 0 = off (128 since H114b: a fused pass of 200 tokens is 11% faster interleaved, 140 tokens 2%)
    const bool peer_base = role == 0 && !lm_follower && S.peer_ctx != nullptr && S.peer_worker && S.peer_worker->done.load() == 1 && n_segs == 1
        && (int64_t) pl.p0 + pl.n + 64 <= (int64_t) S.peer_ctx->get_cparams().n_ctx && getenv("LLAMA_LM_PEER_OFF") == nullptr;
    // H108: the split takes a fused pass as well (each GPU captures the rows of the cuts inside its own chunks, for every layer)
    static const bool split_snap = getenv("LLAMA_LM_SPLIT_NOSNAP") == nullptr;
    // H122: a deep fused batch below the split threshold goes to the token split: the attention of a deep batch is a serial chain in the interleave (and in the one-GPU pass), the split halves it
    // (measured at depth 8k-102k, plan H122: 2,900+ tokens from position 8,000 and 1,490+ tokens from position 90,000 are 7-10% faster than the default; everything else keeps its mode)
    static const auto env_int = [](const char * key, int def) { const char * v = getenv(key); return v != nullptr ? atoi(v) : def; };
    static const bool deep_rule = env_int("LLAMA_LM_PEER_DEEP_RULE", 1) != 0;
    static const int  deep_a_n  = env_int("LLAMA_LM_PEER_DEEP_A_N", 2900);
    static const int  deep_a_p  = env_int("LLAMA_LM_PEER_DEEP_A_P", 8000);
    static const int  deep_b_n  = env_int("LLAMA_LM_PEER_DEEP_B_N", 1490);
    static const int  deep_b_p  = env_int("LLAMA_LM_PEER_DEEP_B_P", 90000);
    const bool deep_split = deep_rule && peer_base && split_snap && !pl.snap_cuts.empty() && n_chunks >= 2 && pl.n < S.peer_min
        && ((pl.n >= deep_a_n && pl.p0 >= deep_a_p) || (pl.n >= deep_b_n && pl.p0 >= deep_b_p));
    if (deep_split && lm_log_on()) {
        LLAMA_LOG_WARN("lm-prefill: deep rule: %d tokens at position %d go to the token split\n", (int) pl.n, (int) pl.p0);
    }
    const bool split_mode = peer_base && (pl.snap_cuts.empty() || split_snap) && n_chunks >= 2 && (pl.n >= S.peer_min || deep_split);
    // a fused pass (snapshot cuts) is interleaved up to ILV_SNAP_MAX tokens: the interleave halves the bank stream of each GPU but computes every layer once, so it ties with one GPU
    // where the compute chain reaches the one-GPU stream (measured 2026-11-01: x0.62 at 800 tokens, x0.77 at 2,048, x0.97 at 2,800, x1.02 at 3,000)
    static const bool ilv_snap     = getenv("LLAMA_LM_ILV_NOSNAP") == nullptr;      // set: the interleave refuses a pass with snapshot cuts, as before H107
    static const int  ilv_snap_max = getenv("LLAMA_LM_ILV_SNAP_MAX") != nullptr ? atoi(getenv("LLAMA_LM_ILV_SNAP_MAX")) : 2816;
    const bool ilv_mode   = (pl.snap_cuts.empty() ? peer_base : (peer_base && ilv_snap && pl.n < ilv_snap_max)) && ilv_min > 0 && pl.n >= ilv_min && pl.n < S.peer_min && !deep_split;
    if (split_mode || ilv_mode) {
        auto * mh = static_cast<llama_memory_hybrid *>(memory.get());
        if (!mh->get_mem_attn()->get_v_trans() && mh->get_mem_attn()->get_n_stream() == 1) {
            static const double frac = getenv("LLAMA_LM_PEER_FRAC") != nullptr ? atof(getenv("LLAMA_LM_PEER_FRAC")) : 0.5;
            const double target = frac*(double) pl.n;
            int64_t t = 0;
            kc = n_chunks - 1;
            for (int c = 1; c < n_chunks; ++c) {
                t += pl.widths[c - 1];
                if ((double) t >= target) {
                    kc = c;
                    break;
                }
            }
            if (ilv_mode) {
                ilv = true;
                kc  = n_chunks;
            }
            link_own.ilv         = ilv;
            link_own.kc          = kc;
            link_own.widths      = pl.widths;
            link_own.lead_kv     = mh->get_mem_attn();
            link_own.lead_c0     = pl.c0;
            link_own.p0          = pl.p0;
            link_own.lead_tokens = 0;
            for (int c = 0; c < (ilv ? 0 : kc); ++c) {
                link_own.lead_tokens += pl.widths[c];
            }
            link_own.lead_logits   = logits.data;
            link_own.lead_logits_n = (size_t) model.vocab.n_tokens();
            link = &link_own;
            role = 1;
            S.n_split++;
            if (!pl.snap_cuts.empty()) {
                // H107: the follower plans the same chunks (it cuts where the leader does) and keeps the rows of its own recurrent layers
                S.peer_ctx->lm_state->snap_req.assign(pl.snap_cuts.begin(), pl.snap_cuts.end());   // the request itself is consumed (cleared) by lm_decode_begin; the plan keeps the cuts that became boundaries
                link_own.fol_snap.assign(pl.snap_cuts.size(), {});
            }
            size_t prefix_bytes = 0;
            if (pl.p0 > 0) {
                const int64_t t_x0 = ggml_time_us();
                const size_t  need = llama_state_seq_get_size_ext(this, pl.seq, LLAMA_STATE_SEQ_FLAGS_NONE);
                uint8_t *     buf  = S.peer_worker->prefix_reserve(need);
                if (buf == nullptr) {
                    throw std::bad_alloc();
                }
                prefix_bytes = llama_state_seq_get_data_ext(this, buf, need, pl.seq, LLAMA_STATE_SEQ_FLAGS_NONE);
                if (lm_log_on()) {
                    LLAMA_LOG_WARN("lm-prefill: split pass: the state of the %d earlier tokens (%.1f MiB) exported in %.0f ms\n", (int) pl.p0, (double) prefix_bytes/1048576.0, (double) (ggml_time_us() - t_x0)/1e3);
                }
            }
            S.peer_worker->kick(link, B, pl.want_logits, prefix_bytes);
        }
    }
    if (role == 2) {
        if (link == nullptr || link->widths != pl.widths || link->kc <= 0 || (!link->ilv && link->kc >= n_chunks)) {
            LLAMA_LOG_ERROR("%s: lm-prefill: the follower's chunk plan differs from the leader's\n", __func__);
            return -3;
        }
        kc  = link->kc;
        ilv = link->ilv;
        link->joined.store(true);      // from here the follower is in the pass; the worker checks it when the decode returns
    }
    // whatever way the leader leaves, the follower must be done with the leader's memory first
    struct peer_guard_t {
        llama_lm_link *        link = nullptr;
        llama_lm_peer_worker * w    = nullptr;
        bool                   wait_done = false;
        ~peer_guard_t() {
            if (link != nullptr && w != nullptr && !wait_done) {
                link->abort.store(true);
                link->cv.notify_all();
                w->wait();
            }
        }
    } peer_guard;
    if (role == 1) {
        peer_guard.link = link;
        peer_guard.w    = S.peer_worker.get();
    }
    // H102: pairs of layers alternate between the GPUs (0,1 leader; 2,3 follower; ...), so that il % n_slots still names a slot of the owner's window
    const bool ilv_run = ilv && (role == 1 || role == 2);
    auto owner_leader  = [&](int il) { return ((il / 2) % 2) == 0; };
    auto mine          = [&](int il) { return !ilv_run || ((role == 1) == owner_leader(il)); };
    struct exec_guard_t {
        llama_layer_streaming * ls = nullptr;
        ~exec_guard_t() { if (ls != nullptr) { ls->exec_layers.clear(); } }
    } exec_guard;

    // one result object for every piece of the pass
    llm_graph_result_ptr res(new llm_graph_result(4096));

    double t_embed = 0.0, t_build = 0.0, t_alloc = 0.0, t_inputs = 0.0, t_compute = 0.0, t_slotwait = 0.0, t_head = 0.0;
    double t_loadwait = 0.0;     // T-DV-07: the time load_layer took on this thread (a bank the feed worker had not finished yet: the disk is the bound)
    double t_hopwait = 0.0, t_hopcopy = 0.0, t_first = -1.0;
    static const bool ilv_trace = getenv("LLAMA_LM_ILV_TRACE") != nullptr;
    std::vector<std::array<int, 5>> ilv_tl;      // layer, start, slot ready, hop done, end (ms since the pass began)
    int64_t n_launch = 0;
    int64_t n_recurrent_prep = 0;
    static const bool input_prof = getenv("LLAMA_LM_INPUT_PROF") != nullptr && atoi(getenv("LLAMA_LM_INPUT_PROF")) != 0;
    std::map<std::string, double> input_us;

    struct chunk_t {
        llama_memory_context_ptr mctx;
        int32_t                  n = 0;
        int64_t                  t0 = 0;       // first token of the chunk inside the batch
        int64_t                  slab_row = 0; // first row of the chunk inside the segment's slab half
        std::vector<uint8_t>     raw_mask;     // V4.1: the raw window mask as the stock graph of this ubatch would see it (captured right after apply)
        std::vector<llama_token> prev;         // V4.1: the Engram token history of the chunk (captured right after apply)
        llm_graph_lm_kpool       kpool;        // qwen4exp: the QSA k-pool inputs of the chunk (captured right after apply)
    };
    std::vector<chunk_t> chunks((size_t) n_chunks);

    // G42: the recurrent state at the plan's cuts: rows copied to the host when the chunk that ends at a cut has gone through a recurrent layer
    struct snap_rows_t {
        std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> rows;
        uint32_t rs_pend = 0;   // rs_replay: the pending tokens at the cut
    };
    std::vector<snap_rows_t> snap_rows(pl.snap_chunk.size());
    std::vector<int>         snap_of_chunk((size_t) n_chunks, -1);
    for (size_t k = 0; k < pl.snap_chunk.size(); ++k) {
        snap_of_chunk[(size_t) pl.snap_chunk[k]] = (int) k;
    }
    double t_snap_copy = 0.0;

    const llama_memory_context_i * last_mctx = nullptr;
    const llama_ubatch *           last_ub   = nullptr;

    bool memory_changed = false;
    auto fail = [&](const char * what, int code) -> int {
        LLAMA_LOG_ERROR("%s: lm-prefill: %s\n", __func__, what);
        if (memory_changed) {
            // the cache is in an unknown state: drop the sequence, the caller reports the failure
            memory->seq_rm(pl.seq, -1, -1);
            n_outputs = 0;
            return code < 0 ? code : -3;
        }
        return code;
    };

    // build, allocate, set the inputs and run one piece; the piece is synchronised before the call returns (the next piece reuses the compute buffer)
    auto run_piece = [&](const llm_graph_lm & lmi, const llama_ubatch & ub, const llama_memory_context_i * mc, double & t_piece_compute) -> bool {
        const int64_t t0 = ggml_time_us();
        res->reset();
        ggml_backend_sched_reset(sched.get());
        n_outputs = lmi.kind == 2 ? 1 : 0;
        llm_graph_params gp = graph_params(res.get(), ub, mc, LLM_GRAPH_TYPE_DEFAULT);
        gp.layer_streaming = nullptr;
        gp.lm              = &lmi;
        ggml_cgraph * gf = model.build_graph(gp);
        if (gf == nullptr) {
            LLAMA_LOG_ERROR("%s: lm-prefill: graph build failed (kind %d, layer %d)\n", __func__, lmi.kind, lmi.il);
            return false;
        }
        const int64_t t1 = ggml_time_us();
        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: lm-prefill: graph allocation failed (kind %d, layer %d)\n", __func__, lmi.kind, lmi.il);
            return false;
        }
        const int64_t t2 = ggml_time_us();
        if (input_prof) {
            // LLAMA_LM_INPUT_PROF=1: the time of every input class, summed over the pass (printed with the pass line)
            for (auto & input : res->inputs) {
                const int64_t ti = ggml_time_us();
                input->set_input(&ub);
                input_us[typeid(*input).name()] += (double) (ggml_time_us() - ti);
            }
        } else {
            res->set_inputs(&ub);
        }
        const int64_t t3 = ggml_time_us();
        const ggml_status st = graph_compute(gf, true);
        if (st != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: lm-prefill: graph compute failed (kind %d, layer %d, status %d)\n", __func__, lmi.kind, lmi.il, (int) st);
            return false;
        }
        ggml_backend_sched_synchronize(sched.get());
        const int64_t t4 = ggml_time_us();
        t_build        += (double) (t1 - t0);
        t_alloc        += (double) (t2 - t1);
        t_inputs       += (double) (t3 - t2);
        t_piece_compute = (double) (t4 - t3);
        t_compute      += t_piece_compute;
        n_launch++;
        return true;
    };

    char * slab_base = (char *) ggml_backend_buffer_get_base(S.slab.get());

    // find_slot places every chunk at exactly the cells the plan checked (c0 + position); cleared on every way out of the pass
    struct force_guard_t {
        llama_kv_cache * kv;
        ~force_guard_t() { kv->lm_force(-1); }
    } force_guard { lmem.attn };

    auto half_ptr = [&](int which, int64_t row) -> void * {
        return slab_base + (size_t) which*S.slab_half + (size_t) row*row_bytes;
    };

    // T-DV-08 host slab: the device slab holds one chunk in (half 0) and one out (half 1); the rows of the batch live in the pinned host slab and move per piece
    char * hslab_base = S.hslab_on && S.hslab && S.hrow0 < S.hslab_rows ? (char *) ggml_backend_buffer_get_base(S.hslab.get()) : nullptr;   // null: every row on the device
    auto host_row = [&](int which, int64_t row) -> char * {
        GGML_UNUSED(which);     // one half, written in place (see lm_acquire_n)
        GGML_ASSERT(hslab_base != nullptr && row >= S.hrow0 && row < S.hslab_rows);
        return hslab_base + (size_t) (row - S.hrow0)*row_bytes;
    };
    // T-DV-08g: the device rows of the row store sit behind the slab's two chunk buffers; a chunk is on the device when all its rows are
    auto dev_row = [&](int64_t row) -> char * {
        return slab_base + (size_t) S.slab_halves*S.slab_half + (size_t) row*row_bytes;
    };
    auto chunk_on_dev = [&](int64_t row, int64_t n) -> bool {
        return S.hslab_on && row + n <= S.drows;
    };
    double t_d2d = 0.0;
    auto d2d = [&](void * dst, void * src, size_t bytes) {
        const int64_t t0 = ggml_time_us();
        ggml_tensor ts = {};
        ts.buffer = S.slab.get();
        ts.data   = src;
        ts.type   = GGML_TYPE_I8;
        ts.ne[0]  = (int64_t) bytes;
        ts.ne[1]  = ts.ne[2] = ts.ne[3] = 1;
        ts.nb[0]  = 1;
        ts.nb[1]  = ts.nb[2] = ts.nb[3] = bytes;
        ggml_tensor td = ts;
        td.data = dst;
        ggml_backend_tensor_copy(&ts, &td);
        t_d2d += (double) (ggml_time_us() - t0);
    };
    double t_hslab = 0.0;
    auto hs_copy_buf = [&](bool to_dev, ggml_backend_buffer_t buf, void * dev, char * host, size_t bytes) {
        if (bytes == 0) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        ggml_tensor tmp = {};
        tmp.buffer = buf;
        tmp.data   = dev;
        tmp.type   = GGML_TYPE_I8;
        tmp.ne[0] = (int64_t) bytes;
        tmp.ne[1] = tmp.ne[2] = tmp.ne[3] = 1;
        tmp.nb[0] = 1;
        tmp.nb[1] = tmp.nb[2] = tmp.nb[3] = bytes;
        if (to_dev) {
            ggml_backend_tensor_set(&tmp, host, 0, bytes);
        } else {
            ggml_backend_tensor_get(&tmp, host, 0, bytes);
        }
        t_hslab += (double) (ggml_time_us() - t0);
    };
    auto hs_copy = [&](bool to_dev, void * dev, char * host, size_t bytes) {
        hs_copy_buf(to_dev, S.slab.get(), dev, host, bytes);
    };
    void * const dev_in  = slab_base;
    void * const dev_out = S.slab_halves == 1 ? slab_base : slab_base + S.slab_half;     // T-DV-08i in place: one chunk buffer
    const bool   inplace = S.hslab_on && S.slab_halves == 1;
    // T-DV-08k: piece k (counted over the host pieces of the pass) computes in place in chunk buffer k & 1; its input went in on the copy stream during piece k - 1 (unless the two
    // pieces read the same chunk, one chunk per layer: then it goes in after the previous result came out, in stream order), its result goes out on the copy stream during piece k + 1
    const bool pipe = S.hs_pipe && S.copy_be != nullptr && S.hslab_on && !ilv_run && role == 0;
    int64_t pipe_k      = 0;
    int     pipe_pend_c = -1;     // the chunk / layer whose rows are in flight to buffer (pipe_k & 1)
    int     pipe_pend_l = -1;
    double  t_pipewait  = 0.0;
    auto pipe_buf = [&](int64_t k) -> void * {
        return (k & 1) ? (void *) (slab_base + S.slab_half) : (void *) slab_base;
    };
    auto pipe_copy_buf = [&](ggml_backend_buffer_t buf, bool to_dev, void * dev, char * host, size_t bytes, int ev) {
        ggml_tensor tmp = {};
        tmp.buffer = buf;
        tmp.data   = dev;
        tmp.type   = GGML_TYPE_I8;
        tmp.ne[0]  = (int64_t) bytes;
        tmp.ne[1]  = tmp.ne[2] = tmp.ne[3] = 1;
        tmp.nb[0]  = 1;
        tmp.nb[1]  = tmp.nb[2] = tmp.nb[3] = bytes;
        if (to_dev) {
            ggml_backend_tensor_set_async(S.copy_be.get(), &tmp, host, 0, bytes);
            if (ev >= 0) {
                ggml_backend_event_record(S.pipe_ev[ev].get(), S.copy_be.get());
            }
        } else {
            ggml_backend_tensor_get_async(S.copy_be2.get(), &tmp, host, 0, bytes);
            if (ev >= 0) {
                ggml_backend_event_record(S.pipe_ev_out[ev].get(), S.copy_be2.get());
            }
        }
    };
    auto pipe_copy = [&](bool to_dev, void * dev, char * host, size_t bytes, int ev) {
        pipe_copy_buf(S.slab.get(), to_dev, dev, host, bytes, ev);
    };
    struct pipe_sync_t {
        ggml_backend_t be  = nullptr;
        ggml_backend_t be2 = nullptr;
        ~pipe_sync_t() {
            if (be2 != nullptr) {
                ggml_backend_synchronize(be2);
            }
            if (be != nullptr) {
                ggml_backend_synchronize(be);
            }
        }
    } pipe_sync { pipe ? S.copy_be.get() : nullptr, pipe ? S.copy_be2.get() : nullptr };

    // V4.1 (T-DV-06): the carries of a chunk. The FFN pre-mix alternates halves like the slab (layer il reads half il & 1, writes the other); the top-k and the candidate blocks have one region
    // per row (a source layer overwrites it, its consumers read it; a later source overwrites it again, all in layer order)
    char * carry_base = S.dsv4_carry ? (char *) ggml_backend_buffer_get_base(S.dsv4_carry.get()) : nullptr;
    auto dsv4_fill = [&](llm_graph_lm & lmi, int il, int64_t row, int which_pre_in) {
        lmi.dsv4_carry_buf = S.dsv4_carry.get();
        lmi.dsv4_pre_in    = il == 0 ? nullptr : carry_base + (size_t) which_pre_in*S.dsv4_pre_half + (size_t) row*hparams.dsv4_hc_mult*sizeof(float);
        lmi.dsv4_pre_out   = carry_base + (size_t) (which_pre_in ^ 1)*S.dsv4_pre_half + (size_t) row*hparams.dsv4_hc_mult*sizeof(float);
        const int64_t krow = S.hcarry_on ? 0 : row;     // host carries: the device holds the running chunk's rows only
        lmi.dsv4_topk      = carry_base + S.dsv4_topk_off + (size_t) krow*(size_t) std::max(S.dsv4_topk_max, 1)*sizeof(int32_t);
        lmi.dsv4_topk_max  = S.dsv4_topk_max;
        lmi.dsv4_cand      = carry_base + S.dsv4_cand_off + (size_t) krow*(size_t) std::max(S.dsv4_cand_max, 1)*sizeof(int32_t);
        lmi.dsv4_cand_max  = S.dsv4_cand_max;
    };
    // T-DV-08e host carries: which carries layer il reads and writes (the graph builds the same rules, deepseek41.cpp build_lm_graph; a chunk without compressed rows touches none, and its
    // rows are then copied without being read)
    char * hcarry_base = S.hcarry_on ? (char *) ggml_backend_buffer_get_base(S.hcarry.get()) : nullptr;
    const size_t topk_row_b = (size_t) std::max(S.dsv4_topk_max, 1)*sizeof(int32_t);
    const size_t cand_row_b = (size_t) std::max(S.dsv4_cand_max, 1)*sizeof(int32_t);
    // async: on the pipeline's copy stream, in order with the chunk copies (a synchronous copy waited behind the 160 MB chunk prefetch on the copy engine); ev >= 0 is recorded after it
    auto carry_io = [&](bool before, int il, int64_t row, int64_t n, bool async, int ev) {
        if (!S.hcarry_on || hparams.dsv4_compress_ratios[il] == 0) {
            return;
        }
        const int32_t tsrc = hparams.dsv41_topk_src[il];
        const int32_t csrc = hparams.dsv41_cand_src;
        const bool topk_rd = tsrc >= 0 && tsrc != il;
        const bool topk_wr = tsrc == il;
        const bool cand_rd = tsrc == il && csrc >= 0 && csrc < il;
        const bool cand_wr = csrc == il;
        auto cp = [&](void * dev, char * host, size_t bytes) {
            if (async) {
                pipe_copy_buf(S.dsv4_carry.get(), before, dev, host, bytes, -1);
            } else {
                hs_copy_buf(before, S.dsv4_carry.get(), dev, host, bytes);
            }
        };
        if (before ? topk_rd : topk_wr) {
            cp(carry_base + S.dsv4_topk_off, hcarry_base + (size_t) row*topk_row_b, (size_t) n*topk_row_b);
        }
        if (before ? cand_rd : cand_wr) {
            cp(carry_base + S.dsv4_cand_off, hcarry_base + S.hcarry_cand_off + (size_t) row*cand_row_b, (size_t) n*cand_row_b);
        }
        if (async && before && ev >= 0) {
            ggml_backend_event_record(S.pipe_ev[ev].get(), S.copy_be.get());
        }
        if (async && !before) {
            ggml_backend_event_record(S.pipe_ev_cout.get(), S.copy_be2.get());
        }
    };

    // is layer il computed from the model's own (already device-resident) experts?
    auto is_native = [&](int il) { return S.native[(size_t) il] != 0 || !mine(il); };
    if (ilv_run) {
        // this GPU streams only its own layers: the feed visits them in order, the other GPU's layers count as already there
        ls.exec_layers.clear();
        for (int il = 0; il < n_layer; ++il) {
            if (!is_native(il)) {
                ls.exec_layers.push_back(il);
            }
        }
        exec_guard.ls = &ls;
        link->slab_base[role - 1] = slab_base;
        link->slab_half[role - 1] = S.slab_half;
        link->dev[role - 1]       = S.p.device;
    }
    auto layer_of  = [&](int il) -> const llama_layer & { return is_native(il) ? model.layers[il] : ls.slot_layer(il); };

    // H94: the hand-off between the two contexts. Before layer il the follower waits for the leader to finish it and takes the K/V cells of the leader's chunks (attention layers) or the
    // recurrent cell after them (delta-net layers); after the layer it hands the K/V cells of its own chunks back. The recurrent cells and the logits go back at the very end, so that a
    // follower that fails half way leaves the leader's state at the end of its own chunks, where the leader's fallback sweep needs it.
    bool                 split_ok = false;
    std::vector<uint8_t> peer_stage;
    static const int peer_fail_layer = getenv("LLAMA_LM_PEER_FAIL") != nullptr ? atoi(getenv("LLAMA_LM_PEER_FAIL")) : -1;   // test hook: the follower fails before this layer
    // H102: before the first layer of a block that follows the other GPU's, wait for the layer before and bring its output rows over
    auto ilv_hop_in = [&](int il) -> bool {
        const int64_t t_h0 = ggml_time_us();
        {
            std::unique_lock<std::mutex> lk(link->m);
            link->cv.wait(lk, [&] { return link->ilv_done.load() >= il || link->abort.load(); });
        }
        const int64_t t_h1 = ggml_time_us();
        t_hopwait += (double) (t_h1 - t_h0);
        if (link->abort.load()) {
            return false;
        }
        const int other = role == 1 ? 1 : 0;
        char *       dst = slab_base + (size_t) (il & 1)*S.slab_half;
        const char * src = link->slab_base[other] + (size_t) (il & 1)*link->slab_half[other];
        const bool ok = src != nullptr && ggml_backend_cuda_peer_copy(dst, S.p.device, src, link->dev[other], (size_t) pl.n*row_bytes);
        t_hopcopy += (double) (ggml_time_us() - t_h1);
        return ok;
    };
    auto peer_pull = [&](int il) -> bool {
        {
            std::unique_lock<std::mutex> lk(link->m);
            link->cv.wait(lk, [&] { return link->layers_done.load() > il || link->abort.load(); });
        }
        if (link->abort.load()) {
            return false;
        }
        auto * mh = static_cast<llama_memory_hybrid *>(memory.get());
        if (hparams.is_recr(il)) {
            const auto * fr = static_cast<const llama_memory_hybrid_context *>(chunks[(size_t) kc].mctx.get())->get_recr();
            const auto from = lm_rs_rows(link->lead_rc, il);
            const auto to   = lm_rs_rows(fr, il);
            for (size_t k = 0; k < from.size(); ++k) {
                ggml_tensor * src = from[k];
                ggml_tensor * dst = to[k];
                if (src != nullptr && dst != nullptr) {
                    lm_copy_rows(src, (int64_t) link->lead_rc->get_head(), dst, (int64_t) fr->get_head(), 1, peer_stage);
                }
            }
        } else if (mh->get_mem_attn()->has_layer(il)) {
            llama_kv_cache * kvf = mh->get_mem_attn();
            lm_copy_rows(link->lead_kv->get_k_storage(il), link->lead_c0 + link->p0, kvf->get_k_storage(il), pl.c0 + pl.p0, link->lead_tokens, peer_stage);
            lm_copy_rows(link->lead_kv->get_v_storage(il), link->lead_c0 + link->p0, kvf->get_v_storage(il), pl.c0 + pl.p0, link->lead_tokens, peer_stage);
        }
        return true;
    };
    auto peer_push_kv = [&](int il) -> bool {
        auto * mh = static_cast<llama_memory_hybrid *>(memory.get());
        if (hparams.is_recr(il) || !mh->get_mem_attn()->has_layer(il)) {
            return true;
        }
        llama_kv_cache * kvf = mh->get_mem_attn();
        const int64_t n_f = (int64_t) pl.n - link->lead_tokens;
        lm_copy_rows(kvf->get_k_storage(il), pl.c0 + pl.p0 + link->lead_tokens, link->lead_kv->get_k_storage(il), link->lead_c0 + link->p0 + link->lead_tokens, n_f, peer_stage);
        lm_copy_rows(kvf->get_v_storage(il), pl.c0 + pl.p0 + link->lead_tokens, link->lead_kv->get_v_storage(il), link->lead_c0 + link->p0 + link->lead_tokens, n_f, peer_stage);
        return true;
    };
    auto peer_push_final = [&]() -> bool {
        const auto * fr = static_cast<const llama_memory_hybrid_context *>(chunks[(size_t) n_chunks - 1].mctx.get())->get_recr();
        for (int il = 0; il < n_layer; ++il) {
            if (!hparams.is_recr(il) || (ilv_run && owner_leader(il))) {
                continue;
            }
            const auto from = lm_rs_rows(fr, il);
            const auto to   = lm_rs_rows(link->lead_rc, il);
            for (size_t k = 0; k < from.size(); ++k) {
                ggml_tensor * src = from[k];
                ggml_tensor * dst = to[k];
                if (src != nullptr && dst != nullptr) {
                    lm_copy_rows(src, (int64_t) fr->get_head(), dst, (int64_t) link->lead_rc->get_head(), 1, peer_stage);
                }
            }
        }
        if (pl.want_logits && link->lead_logits != nullptr) {
            memcpy(link->lead_logits, logits.data, link->lead_logits_n*sizeof(float));
        }
        return true;
    };

    // a model with a sliding-window cache (flint): host staging for the window mask of one chunk, which is filled with the cache's own function and uploaded to the pass's persistent buffer
    ggml_backend_buffer_ptr swa_host;
    if (lmem.swa != nullptr) {
        swa_host.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), S.swa_mask_slot));
        if (!swa_host || !S.swa_mask) {
            return fail("could not allocate the window mask staging buffer", 1);
        }
    }

    // T-DV-07b: the read-ahead ring sweeps the streamed layers once per segment; whatever way the pass ends, the ring's reader stops before the slots go
    struct ring_guard_t {
        llama_lm_bank_src * bs = nullptr;
        ~ring_guard_t() { if (bs != nullptr) { bs->end_sweep(); } }
    } ring_guard;
    const bool ring_on = S.bank && !S.bank->ring.empty();
    if (ring_on) {
        ring_guard.bs = S.bank.get();
    }

    // T-DV-08f: the Engram rows (a 105 GB lazily read table, 24 random rows per token in each Engram layer) are prefetched by a background thread, in the order the layers read them, instead of
    // inside the piece's input, where the prefetch held the GPU idle for ~350 ms per 2,048-token chunk (9 s of a 25k-token pass). LLAMA_LM_ENGRAM_PF: 0 = no prefetch, 1 = inline (the stock
    // input's own), 2 = background thread (default); a piece of an Engram layer waits until its chunk's rows were issued
    static const int engram_pf_mode = getenv("LLAMA_LM_ENGRAM_PF") != nullptr ? atoi(getenv("LLAMA_LM_ENGRAM_PF")) : 2;
    const llama_model_deepseek41 * m41 = (model.arch == LLM_ARCH_DEEPSEEK41 && hparams.ple_n_heads > 0 && model.per_layer_tok_embd != nullptr && model.can_prefetch.count(model.per_layer_tok_embd) != 0)
        ? static_cast<const llama_model_deepseek41 *>(&model) : nullptr;
    // The thread must not run far ahead of the compute: the rows of an Engram layer are read ~1 s (layer 1) and ~15 s (layer 14) after a pass starts, each (layer, chunk) unit is ~0.4 GB, and with
    // ~1 GB of free memory (after a decode of >= 50 tokens) prefetched pages are repurposed before they are used: the pass then demand-faults them one at a time (155 s instead of 50 s for 10k tokens;
    // the inline mode, which prefetches right before each piece, was fast in the same state). So the thread issues unit u only while the compute is within LLAMA_LM_ENGRAM_PF_LAYERS layers of
    // that Engram layer (default 1; < 0 = no layer gate) and u < started + LLAMA_LM_ENGRAM_PF_AHEAD, started = the unit the compute is waiting for (default 8, 1 = just in time while memory is tight; both <= 0 / < 0 together = the old unbounded thread).
    static const int engram_pf_ahead  = getenv("LLAMA_LM_ENGRAM_PF_AHEAD") != nullptr ? atoi(getenv("LLAMA_LM_ENGRAM_PF_AHEAD")) : 8;
    static const int engram_pf_layers = getenv("LLAMA_LM_ENGRAM_PF_LAYERS") != nullptr ? atoi(getenv("LLAMA_LM_ENGRAM_PF_LAYERS")) : 1;
    // The window is also capped in bytes of page footprint (LLAMA_LM_ENGRAM_PF_AHEAD_MIB, default 3072; 0 = no cap). A unit's rows are 7-14 MiB of data (round 78, chunk 2,048 / 4,096) but each random row touches
    // a 4 KiB page: ~0.2 GB at chunk 2,048 and ~0.4 GB at 4,096 (rows x 4 KiB, an estimate: the real page-in cluster may be larger), so 8 units are ~1.5-3 GB and the cap binds only for chunks above 4,096.
    static const int64_t engram_pf_cap_bytes = std::min<int64_t>(getenv("LLAMA_LM_ENGRAM_PF_AHEAD_MIB") != nullptr ? (int64_t) atoll(getenv("LLAMA_LM_ENGRAM_PF_AHEAD_MIB")) : 3072, (int64_t) 1 << 30) << 20;
    struct engram_pf_t {
        std::thread       th;
        std::atomic<int>  done{0};
        std::atomic<int>  started{0};     // the unit the compute waits for (units before it are consumed)
        std::atomic<int>  layer{-1};      // the layer the compute is on
        std::atomic<bool> stop{false};
        std::atomic<int>     n_units{0};      // units the thread issued (all segments)
        std::atomic<int64_t> us_work{0};      // time in engram_hash + the prefetch hint
        std::atomic<int64_t> us_gate{0};      // time parked behind the gates
        std::atomic<int64_t> unit_bytes{0};   // the page footprint of all units issued (rows x 4 KiB), summed
        int               ahead_eff = 0;      // the window and the layer gate this pass runs with (0 / -1 = unbounded)
        int               gate_eff  = -1;
        bool              on = false;
        int               ca = 0;
        int               cb = 0;
        void join() {
            stop = true;
            if (th.joinable()) {
                th.join();
            }
            on = false;
        }
        ~engram_pf_t() { join(); }
    } epf;
    double t_epfwait = 0.0;
    double t_pc_first = 0.0, t_pc_rest = 0.0;     // compute of each layer's first piece (a slot copy that is still running waits inside it) and of the others
    int64_t n_pc_first = 0, n_pc_rest = 0;
    // LLAMA_LM_LAYER_TRACE=1: per layer the load wait, the slot wait, the first piece's compute and the other pieces' mean compute (ms), printed with the pass line
    static const bool layer_trace = getenv("LLAMA_LM_LAYER_TRACE") != nullptr && atoi(getenv("LLAMA_LM_LAYER_TRACE")) != 0;
    std::vector<std::array<double, 5>> ltr(layer_trace ? (size_t) n_layer : 0, std::array<double, 5>{ 0.0, 0.0, 0.0, 0.0, 0.0 });   // load, slot, first, rest sum, rest count
    double t_embed_first = -1.0;

    // T-DV-08h: the token-embedding rows of the batch (a mapped host tensor) are faulted in BEFORE the bank reader starts its sweep: behind its 64 MiB reads every page fault of the first
    // embed piece waited ~4 ms (the piece took 4.9 s for 2,465 tokens). One prefetch of the unique rows, then one touch per page. LLAMA_LM_EMBED_WARM=0 skips it.
    double t_embwarm = -1.0;
    {
        static const bool embed_warm = getenv("LLAMA_LM_EMBED_WARM") == nullptr || atoi(getenv("LLAMA_LM_EMBED_WARM")) != 0;
        const ggml_tensor * te = model.tok_embd;
        if (embed_warm && S.bank && B.token != nullptr && te != nullptr && te->buffer != nullptr && te->data != nullptr && ggml_backend_buffer_is_host(te->buffer) && ggml_is_matrix(te)) {
            const int64_t t_w0 = ggml_time_us();
            std::vector<int32_t> rows(B.token, B.token + B.n_tokens);
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
            rows.erase(std::remove_if(rows.begin(), rows.end(), [&](int32_t r) { return r < 0 || r >= te->ne[1]; }), rows.end());
            llama_prefetch_rows(te, rows.data(), rows.size());
            const size_t rb = ggml_row_size(te->type, te->ne[0]);
            uint8_t acc = 0;
            for (const int32_t r : rows) {
                const volatile uint8_t * p = (const volatile uint8_t *) te->data + (size_t) r*te->nb[1];
                for (size_t off = 0; off < rb; off += 4096) {
                    acc ^= p[off];
                }
                acc ^= p[rb - 1];
            }
            static volatile uint8_t sink;
            sink = acc;
            t_embwarm = (double) (ggml_time_us() - t_w0);
        }
    }

    // The bank feed goes round: behind the last layers of a sweep, the first banks of the next sweep are staged into the free slots. LLAMA_LM_WRAP=0 turns this off.
    static const bool wrap_env = getenv("LLAMA_LM_WRAP") == nullptr || atoi(getenv("LLAMA_LM_WRAP")) != 0;
    const bool wrap_ok = wrap_env && !S.bank && role == 0 && !lm_follower;
    // another decode follows right behind: its first banks are staged behind the last layers of this one, and the resources stay.
    // Not for qwen4exp: its attention mask grows with the depth, and a kept pass is not checked for room again (it failed on 8 GiB cards)
    bool carry = wrap_ok && S.carry_n >= P.min_tokens && !S.pool_win && !S.main_freed && !S.hslab_on && S.peer_ctx == nullptr && !(dstream && dstream->is_suspended()) &&
        model.arch != LLM_ARCH_QWEN4EXP;
    S.keep = false;
    if (wrap_ok && (n_segs > 1 || carry) && lmem.attn != nullptr && lmem.attn->is_lazy()) {
        // all KV rows of the batch (and of the next one) now: a commit is slow while bank copies run, and the expert cache cannot shrink once the staging copies from it
        const int64_t rows_end = (int64_t) pl.c0 + pl.n_old + chunk_t0[n_chunks - 1] + pl.widths[n_chunks - 1] + (carry ? S.carry_n : 0);
        if (!lmem.attn->lazy_commit_rows((uint32_t) std::min<int64_t>(rows_end, (int64_t) lmem.attn->get_size()), this)) {
            carry = false;
        }
    }

    // T-POOL-01: the experts that the expert cache holds are copied from the card. The KV rows of the whole batch are committed first (a commit that needs memory shrinks the cache,
    // which must not happen while the staging copies from it); the chunks' apply() would commit the same rows one chunk at a time.
    if (lm_reuse_wanted(S) && !lm_follower && lm_role == 0 && lmem.dsv4 == nullptr && !S.bank) {
        if (lmem.attn != nullptr && lmem.attn->is_lazy()) {
            const int64_t rows_end = (int64_t) pl.c0 + pl.n_old + chunk_t0[n_chunks - 1] + pl.widths[n_chunks - 1];
            lmem.attn->lazy_commit_rows((uint32_t) std::min<int64_t>(rows_end, (int64_t) lmem.attn->get_size()), this);
        }
        if (lmem.swa != nullptr && lmem.swa->is_lazy()) {
            lmem.swa->lazy_commit_rows(lmem.swa->get_size(), this);     // the sliding-window ring is written anywhere: all of it before the cache is held
        }
        lm_reuse_end(S);
        lm_reuse_begin(S);
        S.ls->lm_inplace_now = S.ls->lm_window_inplace;     // T-POOL-04: inside the decode now, also for a pass prepared in the idle time (nothing is being staged at this point)
    }

    // statistics for the caller (llama_lm_prefill_set_progress)
    const auto progress = [&](int layers_done, int seg, double fraction, double seconds, bool done) {
        if (S.progress_cb == nullptr || lm_follower) {
            return;
        }
        llama_lm_prefill_progress p = {};
        p.n_tokens   = (int32_t) pl.n;
        p.layer      = layers_done;
        p.n_layer    = (int32_t) hparams.n_layer();
        p.segment    = seg + 1;
        p.n_segments = n_segs;
        p.fraction   = (float) fraction;
        p.seconds    = seconds;
        p.done       = done;
        S.progress_cb(&p, S.progress_ud);
    };

    for (int seg = 0; seg < n_segs; ++seg) {
        const int c0 = seg_first[(size_t) seg];
        const int c1 = seg_first[(size_t) seg + 1];

        epf.join();     // the previous segment's prefetch reads its chunks' contexts: it stops before they go
        ls.af_new_sweep();

        // the previous segment is complete for every layer: its memory contexts go, the next chunks are applied behind it (KV cells and recurrent state continue where it left them)
        for (int c = 0; c < c0; ++c) {
            chunks[c].mctx.reset();
        }
        if (ring_on) {
            std::vector<int> sweep_layers;
            for (int il = 0; il < n_layer; ++il) {
                if (!is_native(il)) {
                    sweep_layers.push_back(il);
                }
            }
            if (seg > 0) {
                ls.af_wait_idle();     // the previous sweep's last banks are staged before the ring starts over
                S.bank->end_sweep();
            }
            S.bank->begin_sweep(sweep_layers);
        }

        // 0. preload the first n_slots streamed layers, seed the async feed
        auto preload_banks = [&]() -> bool {
            std::vector<uint8_t> slot_taken((size_t) ls.n_slots, 0);
            int preloaded = 0;
            int last_pre  = -1;
            for (int il = 0; il < n_layer && preloaded < ls.n_slots; ++il) {
                if (is_native(il) || slot_taken[(size_t) (il % ls.n_slots)]) {
                    continue;
                }
                slot_taken[(size_t) (il % ls.n_slots)] = 1;
                if (ls.af && ls.pp_copy_piece_bytes > 0) {
                    // paced copies: the feed worker stages the first banks (smallest layer first) while the resident layers at the head of the sweep compute; the loop below waits for each bank's event.
                    // Staged here on the main thread they delayed the first layer by the copy time of n_slots banks (about 100 ms for the Flint banks).
                    ls.af_push(il);
                } else {
                    bool copied = false;
                    if (!ls.load_layer(il, copied)) {
                        return false;
                    }
                }
                last_pre = il;
                preloaded++;
            }
            if (ls.af && last_pre >= 0) {
                const int nxt = ls.af_next_layer(last_pre);
                if (nxt >= 0) {
                    ls.af_push(nxt);
                }
            }
            return true;
        };
        // with paced copies the feed worker is started BEFORE the chunks are applied: step 1 builds one window mask per chunk on this thread (about 95 ms for the Flint 8.6k prompt) and the copy engine
        // idled for all of it, although the pass is copy-bound when crowded (nsys fl3b-p8-prefill: the first bank copy started at 95 ms), so those milliseconds were lost one for one (FL-3)
        const bool banks_early = ls.af && ls.pp_copy_piece_bytes > 0;
        if (banks_early && lmem.attn != nullptr && lmem.attn->is_lazy()) {
            // commit the segment's KV rows BEFORE the first bank copy is queued: the driver's map / access calls took 60 ms with the copy engine busy and about 10 ms without (FL-3: layer 0 started
            // at 157 ms with the banks queued first, at 110 ms after them). The same rows the chunks' apply() would commit one chunk at a time.
            const int64_t rows_end = (int64_t) pl.c0 + pl.n_old + chunk_t0[c1 - 1] + pl.widths[c1 - 1];
            lmem.attn->lazy_commit_rows((uint32_t) std::min<int64_t>(rows_end, (int64_t) lmem.attn->get_size()), this);
        }
        if (banks_early && !preload_banks()) {
            return fail(ls.error_msg.c_str(), -3);
        }

        // 1. apply the chunks' memory contexts: the KV cells, the recurrent cell and the inputs of every chunk are fixed here
        int64_t row = 0;
        const int64_t su_t0 = ggml_time_us();
        double su_apply = 0.0, su_mask = 0.0, su_up = 0.0;     // LLAMA_LM_LOG: where the setup before the first layer goes
        for (int c = c0; c < c1; ++c) {
            const int32_t n_c = pl.widths[c];
            // VOD-4: an embedding chunk takes its rows of B.embd and its own section-major positions ([n_pos_per_embd][n_c]): B.pos is section-major over the WHOLE batch, a pointer into it would
            // read the wrong sections of every chunk but the first. The compat layer copies both into the chunk's batch_ext, so the vector can die with the iteration.
            std::vector<llama_pos> cpos;
            if (pl.embd) {
                const uint32_t np = hparams.n_pos_per_embd();
                cpos.resize((size_t) np * n_c);
                for (uint32_t j = 0; j < np; ++j) {
                    for (int32_t i = 0; i < n_c; ++i) {
                        cpos[(size_t) j * n_c + i] = B.pos[(size_t) j * B.n_tokens + chunk_t0[c] + i];
                    }
                }
            }
            llama_batch cb = {
                /*.n_tokens =*/ n_c,
                /*.token    =*/ pl.embd ? nullptr : B.token + chunk_t0[c],
                /*.embd     =*/ pl.embd ? B.embd + (size_t) chunk_t0[c] * (size_t) n_embd_io : nullptr,
                /*.pos      =*/ pl.embd ? cpos.data() : B.pos + chunk_t0[c],
                /*.n_seq_id =*/ B.n_seq_id + chunk_t0[c],
                /*.seq_id   =*/ B.seq_id + chunk_t0[c],
                /*.logits   =*/ nullptr,
            };
            llama_batch_allocr vballoc(hparams.n_pos_per_embd());
            llama_batch_compat vcompat(this, cb);   // llama_batch_ext since upstream #24669
            if (!vballoc.init(*vcompat.batch_ext, model.vocab, output_all)) {
                return fail("could not initialise a chunk batch", 1);
            }
            const int64_t su_a0 = ggml_time_us();
            force_guard.kv->lm_force(pl.c0 + pl.n_old + chunk_t0[c]);
            // the chunk is one ubatch: no keep-tail split here. apply() needs the real n_rs_seq again for the pending count (rs_replay)
            const uint32_t n_rs_mem = rs_replay ? std::exchange(lmem.recr->n_rs_seq, 0) : 0;
            auto vmctx = memory->init_batch(vballoc, n_c, output_all);
            if (rs_replay) {
                lmem.recr->n_rs_seq = n_rs_mem;
            }
            if (!vmctx || vmctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
                return fail("the memory could not take a chunk", 1);
            }
            memory_changed = true;
            if (!vmctx->apply()) {
                return fail("the memory could not apply a chunk", -3);
            }
            su_apply += (double) (ggml_time_us() - su_a0);
            if (rs_replay) {
                const auto * rc = static_cast<const llama_memory_hybrid_context *>(vmctx.get())->get_recr();
                rc->lm_freeze_rs_rep();
                if (snap_of_chunk[(size_t) c] >= 0) {
                    snap_rows[(size_t) snap_of_chunk[(size_t) c]].rs_pend = lmem.recr->cells[rc->get_head()].rs_pend;
                }
            }

            if (lmem.swa != nullptr) {
                // the window mask of this chunk, from the cell metadata as it stands right now (this chunk is applied and no later one is: exactly the state the ordinary path's graph for this ubatch sees),
                // kept for every window layer. The cells of a later chunk may reuse this chunk's, so the mask cannot be made later.
                const int slot = c - c0;
                if (slot < 0 || slot >= S.swa_mask_slots) {
                    return fail("the window masks of the segment do not fit their buffer", -3);
                }
                const auto * ic = static_cast<const llama_kv_cache_iswa_context *>(vmctx.get());
                const llama_kv_cache_context * sc = ic->get_swa();
                const int64_t n_kv  = sc->get_n_kv();
                const size_t  bytes = (size_t) n_kv * (size_t) n_c * sizeof(ggml_fp16_t);
                if (bytes > S.swa_mask_slot) {
                    return fail("a window mask is larger than its slot", -3);
                }
                ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
                ggml_context_ptr hc(ggml_init(ip));
                ggml_tensor * ht = ggml_new_tensor_4d(hc.get(), GGML_TYPE_F16, n_kv, n_c, 1, 1);
                ggml_tensor * dt = ggml_new_tensor_4d(hc.get(), GGML_TYPE_F16, n_kv, n_c, 1, 1);
                ggml_backend_tensor_alloc(swa_host.get(), ht, ggml_backend_buffer_get_base(swa_host.get()));
                ggml_backend_tensor_alloc(S.swa_mask.get(), dt, (char *) ggml_backend_buffer_get_base(S.swa_mask.get()) + (size_t) slot*S.swa_mask_slot);
                const int64_t su_m0 = ggml_time_us();
                llm_attn_mask am;
                am.raw = ht;
                sc->set_input_attn_mask(am, &vmctx->get_ubatch(), cparams.causal_attn);
                const int64_t su_m1 = ggml_time_us();
                ggml_backend_tensor_set(dt, ht->data, 0, bytes);
                su_mask += (double) (su_m1 - su_m0);
                su_up   += (double) (ggml_time_us() - su_m1);

                // the small inputs of this chunk (positions, the cell indices of the two caches), once, into the persistent buffer: a piece then uploads nothing, so no bank copy delays it
                static const bool persist_inputs = getenv("LLAMA_LM_PERSIST_INPUTS") == nullptr || atoi(getenv("LLAMA_LM_PERSIST_INPUTS")) != 0;
                const llama_ubatch & ub   = vmctx->get_ubatch();
                if (persist_inputs) {
                char *               pbase = (char *) ggml_backend_buffer_get_base(S.swa_mask.get());
                const size_t         unit = S.swa_inp_slot/6;
                char *               reg  = pbase + S.swa_inp_off + (size_t) slot*S.swa_inp_slot;
                GGML_ASSERT(ub.token != nullptr && ub.pos != nullptr && (size_t) ub.n_tokens*8 <= unit && (size_t) ub.n_tokens*hparams.n_pos_per_embd()*sizeof(llama_pos) <= 2*unit);
                ggml_init_params ip2 = { 64*ggml_tensor_overhead(), nullptr, true };
                ggml_context_ptr hc2(ggml_init(ip2));
                {
                    ggml_tensor * pd = ggml_new_tensor_1d(hc2.get(), GGML_TYPE_I32, (int64_t) ub.n_tokens*hparams.n_pos_per_embd());
                    ggml_backend_tensor_alloc(S.swa_mask.get(), pd, reg);
                    ggml_backend_tensor_set(pd, ub.pos, 0, ggml_nbytes(pd));
                }
                auto fill_idxs = [&](const llama_kv_cache_context * cc, char * k_addr, char * v_addr) {
                    ggml_tensor * kd = cc->build_input_k_idxs(hc2.get(), ub);
                    ggml_tensor * vd = cc->build_input_v_idxs(hc2.get(), ub);
                    GGML_ASSERT(ggml_nbytes(kd) <= unit && ggml_nbytes(vd) <= unit && "the layer-major pass of a window-cache model needs the V cache not transposed");
                    ggml_tensor * kh = ggml_new_tensor_1d(hc2.get(), GGML_TYPE_I64, kd->ne[0]);
                    ggml_tensor * vh = ggml_new_tensor_1d(hc2.get(), GGML_TYPE_I64, vd->ne[0]);
                    ggml_backend_tensor_alloc(swa_host.get(), kh, ggml_backend_buffer_get_base(swa_host.get()));
                    ggml_backend_tensor_alloc(swa_host.get(), vh, (char *) ggml_backend_buffer_get_base(swa_host.get()) + GGML_PAD(ggml_nbytes(kh), (size_t) 256));
                    ggml_backend_tensor_alloc(S.swa_mask.get(), kd, k_addr);
                    ggml_backend_tensor_alloc(S.swa_mask.get(), vd, v_addr);
                    cc->set_input_k_idxs(kh, &ub);
                    cc->set_input_v_idxs(vh, &ub);
                    ggml_backend_tensor_set(kd, kh->data, 0, ggml_nbytes(kd));
                    ggml_backend_tensor_set(vd, vh->data, 0, ggml_nbytes(vd));
                };
                fill_idxs(ic->get_base(), reg + 2*unit, reg + 3*unit);
                fill_idxs(ic->get_swa(),  reg + 4*unit, reg + 5*unit);
                }   // persist_inputs
            }

            if (lmem.dsv4 != nullptr) {
                // T-DV-06: what the stock graph of this ubatch reads from the cell metadata, taken now (this chunk is applied, no later one is): the raw window mask and the Engram history.
                // Everything else a V4.1 piece needs comes from the chunk's own memory context (the compressed-cache plans are functions of the positions only).
                const int64_t su_m0 = ggml_time_us();
                if (!llm_graph_dsv4_capture_raw_mask(vmctx.get(), vmctx->get_ubatch(), cparams, chunks[c].raw_mask)) {
                    return fail("could not capture the raw window mask of a chunk", -3);
                }
                chunks[c].prev.clear();
                if (hparams.ple_n_heads > 0) {
                    static_cast<const llama_kv_cache_dsv4_context *>(vmctx.get())->get_raw()->get_prev_tokens(vmctx->get_ubatch(), hparams.ple_ngram_size - 1, chunks[c].prev);
                }
                su_mask += (double) (ggml_time_us() - su_m0);
            }

            if (model.arch == LLM_ARCH_QWEN4EXP) {
                // G43: the k-pool inputs come from the memory-wide pool layout, which holds the later chunks' pools by the time the pass runs a layer: take them now
                if (!llm_graph_qwen4exp_capture_kpool(vmctx.get(), model, vmctx->get_ubatch(), chunks[c].kpool)) {
                    return fail("could not capture the k-pool inputs of a chunk", -3);
                }
            }

            if (c == 0 && lmem.mh != nullptr) {
                // the first chunk of the pass: make the recurrent state cell what the in-graph "zero this cell, then gather from src" would have made it, and let every
                // chunk (this one included) run with the identity gather it will see once all chunks are applied
                const auto * mh = static_cast<const llama_memory_hybrid_context *>(vmctx.get());
                const auto * rc = mh->get_recr();
                const int32_t  rs_z = rc->get_rs_z();
                const uint32_t head = rc->get_head();
                const int32_t  src0 = rc->s_copy(0);
                if (rc->get_n_rs() != 1) {
                    return fail("unexpected recurrent cell range", -3);
                }
                if (rs_z >= 0 || src0 != (int32_t) head) {
                    n_recurrent_prep++;
                    std::vector<uint8_t> tmp;
                    for (int il = 0; il < n_layer; ++il) {
                        if (!hparams.is_recr(il)) {
                            continue;
                        }
                        // qwen4exp: a PLE layer has a second convolution history (p), in the same cells
                        const auto rows = lm_rs_rows(rc, il);
                        std::vector<ggml_tensor *> state(rows.begin(), rows.end());
                        state.push_back(model.arch == LLM_ARCH_QWEN4EXP && hparams.is_ple(il) ? rc->get_p_l(il) : nullptr);
                        for (ggml_tensor * t : state) {
                            if (t == nullptr) {
                                continue;
                            }
                            const size_t rb = t->nb[1];
                            if (rs_z >= 0) {
                                ggml_backend_tensor_memset(t, 0, (size_t) rs_z*rb, rb);
                            }
                            if (src0 != (int32_t) head) {
                                tmp.resize(rb);
                                ggml_backend_tensor_get(t, tmp.data(), (size_t) src0*rb, rb);
                                ggml_backend_tensor_set(t, tmp.data(), (size_t) head*rb, rb);
                            }
                        }
                    }
                }
            }

            chunks[c].mctx     = std::move(vmctx);
            chunks[c].n        = n_c;
            chunks[c].t0       = chunk_t0[c];
            chunks[c].slab_row = row;
            row += n_c;
            last_mctx = chunks[c].mctx.get();
            last_ub   = &chunks[c].mctx->get_ubatch();
        }

        auto sweep = [&](int ca, int cb) -> int {
            if (lm_log_on()) {
                LLAMA_LOG_WARN("%s: lm-prefill: setup of %d chunks: %.1f ms (apply %.1f, window mask fill %.1f, mask upload %.1f)\n", __func__, c1 - c0,
                               (double) (ggml_time_us() - su_t0)/1000.0, su_apply/1000.0, su_mask/1000.0, su_up/1000.0);
            }

            // 2. embed every chunk (slab half 0); in the interleave only the owner of layer 0 does
            if (!(ilv_run && role == 2)) {
                const int64_t t_e0 = ggml_time_us();
                for (int c = ca; c < cb; ++c) {
                    llm_graph_lm lmi;
                    lmi.kind     = 0;
                    lmi.act_buf  = S.slab.get();
                    lmi.act_type = S.act_type;
                    const bool e_on_dev = chunk_on_dev(chunks[c].slab_row, chunks[c].n);
                    lmi.act_out  = S.hslab_on ? (e_on_dev && (inplace || pipe) ? (void *) dev_row(chunks[c].slab_row) : dev_out) : half_ptr(0, chunks[c].slab_row);
                    double tc = 0.0;
                    const int64_t t_ep0 = ggml_time_us();
                    if (!run_piece(lmi, chunks[c].mctx->get_ubatch(), chunks[c].mctx.get(), tc)) {
                        return fail("embedding failed", -3);
                    }
                    if (t_embed_first < 0.0) {
                        t_embed_first = (double) (ggml_time_us() - t_ep0);
                    }
                    if (e_on_dev) {
                        if (!inplace && !pipe) {
                            d2d(dev_row(chunks[c].slab_row), dev_out, (size_t) chunks[c].n*row_bytes);
                        }
                    } else if (S.hslab_on) {
                        hs_copy(false, dev_out, host_row(0, chunks[c].slab_row), (size_t) chunks[c].n*row_bytes);
                    }
                }
                t_embed += (double) (ggml_time_us() - t_e0);
            }

            // 3. preload the first n_slots streamed layers, seed the async feed (already done before step 1 when the copies are paced)
            if (!banks_early && !preload_banks()) {
                return fail(ls.error_msg.c_str(), -3);
            }

            // 4. layers on the outside, chunks on the inside (ascending)
            for (int il = 0; il < n_layer; ++il) {
                if (ilv_run && !mine(il)) {
                    continue;
                }
                if (t_first < 0.0) {
                    t_first = (double) (ggml_time_us() - t_start);
                }
                epf.layer.store(il, std::memory_order_release);     // the Engram prefetch thread's gate
                const bool native = is_native(il);
                const int  tl_a   = (int) ((ggml_time_us() - t_start)/1000);
                if (!native) {
                    bool copied = false;
                    const int64_t t_lw0 = ggml_time_us();
                    if (!ls.load_layer(il, copied)) {
                        return fail(ls.error_msg.c_str(), -3);
                    }
                    t_loadwait += (double) (ggml_time_us() - t_lw0);
                    if (layer_trace) {
                        ltr[(size_t) il][0] += (double) (ggml_time_us() - t_lw0);
                    }
                    double wait_us = 0.0, host_submit_us = 0.0, ready_latency_us = 0.0;
                    if (!ls.wait_slot_ready(il, wait_us, host_submit_us, ready_latency_us)) {
                        return fail(ls.error_msg.c_str(), -3);
                    }
                    t_slotwait += wait_us;
                    if (layer_trace) {
                        ltr[(size_t) il][1] += wait_us;
                    }
                    {
                        // one layer ahead; with paced copies (the queue is de-duplicated and served in layer order) as many as there are free slots, so the copy stream does not wait for this thread to see a bank arrive
                        const int ahead = ls.pp_copy_piece_bytes > 0 ? std::max(1, ls.n_slots - 1) : 1;
                        int nxt = il;
                        for (int k = 0; k < ahead && ls.af; ++k) {
                            nxt = ls.af_next_layer(nxt);
                            if (nxt < 0) {
                                break;
                            }
                            ls.af_push(nxt);
                        }
                    }
                    ggml_backend_event_wait(backend_cuda, (ggml_backend_event_t) ls.slots[il % ls.n_slots].ev_copy_ready);
                    static const bool slot_verify = getenv("LLAMA_LM_SLOT_VERIFY") != nullptr;
                    if (slot_verify) {
                        // debug: the slot must hold exactly the source bytes when the layer starts
                        ggml_backend_synchronize(backend_cuda);
                        const llama_layer & sl = ls.slot_layer(il);
                        std::vector<uint8_t> back;
                        for (const auto & m : ls.pkg_cache[(size_t) il].members) {
                            const ggml_tensor * d = m.dst_base != nullptr ? sl.*(m.dst_base) : nullptr;
                            if (d == nullptr || m.src == nullptr || m.src->data == nullptr) {
                                continue;
                            }
                            back.resize(ggml_nbytes(m.src));
                            ggml_backend_tensor_get(d, back.data(), 0, back.size());
                            if (std::memcmp(back.data(), m.src->data, back.size()) != 0) {
                                size_t first = 0;
                                while (first < back.size() && back[first] == ((const uint8_t *) m.src->data)[first]) {
                                    first++;
                                }
                                LLAMA_LOG_WARN("lm-prefill: SLOT MISMATCH role %d layer %d %s: first differing byte %zu of %zu\n", role, il, ggml_get_name(m.src), first, back.size());
                            }
                        }
                    }
                }

                const int tl_b = (int) ((ggml_time_us() - t_start)/1000);
                if (ilv_run && il > 0 && !mine(il - 1) && !ilv_hop_in(il)) {
                    return fail("the other GPU's layer did not arrive", -3);
                }
                const int tl_c = (int) ((ggml_time_us() - t_start)/1000);
                static std::atomic<int>  peer_fail_seen{0};
                static std::atomic<bool> peer_fail_fired{false};
                static const bool        peer_fail_once  = getenv("LLAMA_LM_PEER_FAIL_ONCE") != nullptr;      // test hook: only one pass fails
                static const int         peer_fail_after = getenv("LLAMA_LM_PEER_FAIL_AFTER") != nullptr ? atoi(getenv("LLAMA_LM_PEER_FAIL_AFTER")) : 0;   // ... after this many follower passes
                if (role == 2 && il == peer_fail_layer && peer_fail_seen.fetch_add(1) >= peer_fail_after && !(peer_fail_once && peer_fail_fired.exchange(true))) {
                    return fail("LLAMA_LM_PEER_FAIL: injected failure of the follower", -3);
                }
                if (role == 2 && !ilv_run && !peer_pull(il)) {
                    return fail("the leader's layer did not arrive", -3);
                }
                if (fail_run == 2 && il == 1) {
                    return fail("LLAMA_LM_FAIL_RUN=2: injected failure", -3);
                }
                for (int c = ca; c < cb; ++c) {
                    llm_graph_lm lmi;
                    lmi.kind       = 1;
                    lmi.il         = il;
                    lmi.layer      = &layer_of(il);
                    if (model.arch == LLM_ARCH_QWEN4EXP) {
                        lmi.kpool = &chunks[c].kpool;
                        lmi.qsa_group = lm_qsa_group(S);
                    }
                    lmi.act_buf    = S.slab.get();
                    lmi.act_type   = S.act_type;
                    const bool on_dev = chunk_on_dev(chunks[c].slab_row, chunks[c].n);     // T-DV-08g: read the device rows in place, write the chunk buffer, copy back
                    lmi.act_in     = S.hslab_on ? (on_dev ? (void *) dev_row(chunks[c].slab_row) : dev_in) : half_ptr(il & 1, chunks[c].slab_row);
                    lmi.act_out    = S.hslab_on ? (on_dev && (inplace || pipe) ? (void *) dev_row(chunks[c].slab_row) : dev_out) : half_ptr((il + 1) & 1, chunks[c].slab_row);
                    lmi.q_pos_base = (int32_t) (pl.n_old + chunks[c].t0);     // the cell index of the chunk's first row relative to the sequence's first cell (VOD-4: not the position, behind image rows)
                    lmi.n_kv_valid = lmi.q_pos_base + chunks[c].n;
                    lmi.kv_cell0   = (int32_t) pl.c0;
                    {
                        // debug (bisecting a difference to the ordinary path): LLAMA_LM_NO_IMPLICIT=1 gives the full-attention layers the ordinary masked attention instead of the mask-free causal op
                        static const bool no_implicit = getenv("LLAMA_LM_NO_IMPLICIT") != nullptr;
                        lmi.implicit_causal = !no_implicit;
                    }
                    if (lmem.dsv4 != nullptr) {
                        lmi.dsv4_raw_mask       = chunks[c].raw_mask.data();
                        lmi.dsv4_raw_mask_bytes = chunks[c].raw_mask.size();
                        lmi.dsv4_prev           = &chunks[c].prev;
                        dsv4_fill(lmi, il, chunks[c].slab_row, il & 1);
                        if (m41 != nullptr) {
                            lmi.dsv4_engram_nopf = engram_pf_mode != 1;
                            const int e = m41->engram_index(il);
                            if (e >= 0 && epf.on && c >= epf.ca && c < epf.cb) {
                                const int u = e*(epf.cb - epf.ca) + (c - epf.ca);
                                epf.started.store(u, std::memory_order_release);     // before the wait: the thread may issue this unit and the next ones inside the window
                                if (epf.done.load(std::memory_order_acquire) <= u) {
                                    const int64_t t_w0 = ggml_time_us();
                                    while (epf.done.load(std::memory_order_acquire) <= u && epf.th.joinable()) {
                                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                                    }
                                    t_epfwait += (double) (ggml_time_us() - t_w0);
                                }
                            }
                        }
                    }
                    if (lmem.swa != nullptr) {
                        // the chunk's window mask (see the apply loop): slot (c - first chunk of the segment) of the persistent buffer
                        lmi.swa_buf  = S.swa_mask.get();
                        lmi.swa_mask = (char *) ggml_backend_buffer_get_base(S.swa_mask.get()) + (size_t) (c - c0)*S.swa_mask_slot;
                        static const bool persist_inputs_p = getenv("LLAMA_LM_PERSIST_INPUTS") == nullptr || atoi(getenv("LLAMA_LM_PERSIST_INPUTS")) != 0;
                        if (persist_inputs_p) {
                            char *       pbase = (char *) ggml_backend_buffer_get_base(S.swa_mask.get());
                            const size_t unit  = S.swa_inp_slot/6;
                            char *       reg   = pbase + S.swa_inp_off + (size_t) (c - c0)*S.swa_inp_slot;
                            lmi.inp_pos        = reg;
                            lmi.inp_k_idxs     = reg + 2*unit;
                            lmi.inp_v_idxs     = reg + 3*unit;
                            lmi.inp_k_idxs_swa = reg + 4*unit;
                            lmi.inp_v_idxs_swa = reg + 5*unit;
                        }
                    }
                    double tc = 0.0;
                    const bool piped = pipe && !on_dev;
                    if (piped) {
                        void * const cur = pipe_buf(pipe_k);
                        const int    ev  = (int) (pipe_k & 1);
                        // the in-stream waits for the out-stream: the device carry region is refilled only after the last piece's carries went out
                        ggml_backend_event_wait(S.copy_be.get(), S.pipe_ev_cout.get());
                        if (pipe_pend_c != c || pipe_pend_l != il) {
                            // not prefetched (the first piece, or the previous piece read this chunk): every earlier result is out before these rows are read
                            ggml_backend_event_wait(S.copy_be.get(), S.pipe_ev_out[0].get());
                            ggml_backend_event_wait(S.copy_be.get(), S.pipe_ev_out[1].get());
                            pipe_copy(true, cur, host_row(il & 1, chunks[c].slab_row), (size_t) chunks[c].n*row_bytes, ev);
                        }
                        carry_io(true, il, chunks[c].slab_row, chunks[c].n, true, ev);     // in stream order: the wait on ev below covers it
                        // recorded again after the waits above: a prefetched piece's event predates the wait for the last carries out, and this piece writes the device carry region
                        ggml_backend_event_record(S.pipe_ev[ev].get(), S.copy_be.get());
                        // the next host piece: the next chunk of this layer, else the first chunk of the next layer; its rows go in now unless it reads this chunk's rows
                        int c_host0 = ca;
                        while (c_host0 < cb && chunk_on_dev(chunks[c_host0].slab_row, chunks[c_host0].n)) {
                            ++c_host0;
                        }
                        const int nc = c + 1 < cb ? c + 1 : c_host0;
                        const int nl = c + 1 < cb ? il : il + 1;
                        pipe_pend_c = -1;
                        pipe_pend_l = -1;
                        if (nl < n_layer && nc != c) {
                            // buffer ev ^ 1 held the previous piece's result: it is out first (and, the out-stream being in order, every earlier result, so the rows read here are final)
                            ggml_backend_event_wait(S.copy_be.get(), S.pipe_ev_out[ev ^ 1].get());
                            pipe_copy(true, pipe_buf(pipe_k + 1), host_row(nl & 1, chunks[nc].slab_row), (size_t) chunks[nc].n*row_bytes, ev ^ 1);
                            pipe_pend_c = nc;
                            pipe_pend_l = nl;
                        }
                        const int64_t t_pw0 = ggml_time_us();
                        ggml_backend_event_synchronize(S.pipe_ev[ev].get());
                        t_pipewait += (double) (ggml_time_us() - t_pw0);
                        lmi.act_in  = cur;
                        lmi.act_out = cur;
                    } else if (S.hslab_on && !on_dev) {
                        hs_copy(true, dev_in, host_row(il & 1, chunks[c].slab_row), (size_t) chunks[c].n*row_bytes);
                    }
                    // a device-row piece of a pipelined pass: no rows move, but its carries go through the copy streams too (a synchronous copy queues behind the chunk copies)
                    const bool pcarry_dev = pipe && on_dev;
                    if (pcarry_dev && S.hcarry_on) {
                        ggml_backend_event_wait(S.copy_be.get(), S.pipe_ev_cout.get());
                        carry_io(true, il, chunks[c].slab_row, chunks[c].n, true, -1);
                        ggml_backend_event_record(S.pipe_ev_cin.get(), S.copy_be.get());
                        const int64_t t_pw0 = ggml_time_us();
                        ggml_backend_event_synchronize(S.pipe_ev_cin.get());
                        t_pipewait += (double) (ggml_time_us() - t_pw0);
                    }
                    if (!piped && !pcarry_dev) {
                        carry_io(true, il, chunks[c].slab_row, chunks[c].n, false, -1);
                    }
                    // the last chunk's pieces carry the router's top-k of the prompt's tail to the hybrid expert cache (llama_lm_seed_hook)
                    ggml_backend_sched_eval_callback seed_cb = nullptr;
                    void *                           seed_ud = nullptr;
                    const bool seed_piece = c == n_chunks - 1 && !lm_follower && llama_lm_seed_hook != nullptr && llama_lm_seed_hook(&seed_cb, &seed_ud);
                    if (seed_piece) {
                        ggml_backend_sched_set_eval_callback(sched.get(), seed_cb, seed_ud);
                    }
                    const bool piece_ok = run_piece(lmi, chunks[c].mctx->get_ubatch(), chunks[c].mctx.get(), tc);
                    if (seed_piece) {
                        ggml_backend_sched_set_eval_callback(sched.get(), S.pass_cb, S.pass_cb_ud);     // what the pass scheduler was created with, not the context's current callback (the decode hook may have changed it since)
                    }
                    if (!piece_ok) {
                        return fail("layer failed", -3);
                    }
                    if (c == ca) {
                        t_pc_first += tc;
                        n_pc_first++;
                    } else {
                        t_pc_rest += tc;
                        n_pc_rest++;
                    }
                    if (layer_trace) {
                        if (c == ca) {
                            ltr[(size_t) il][2] += tc;
                        } else {
                            ltr[(size_t) il][3] += tc;
                            ltr[(size_t) il][4] += 1.0;
                        }
                    }
                    if (piped) {
                        carry_io(false, il, chunks[c].slab_row, chunks[c].n, true, -1);
                        pipe_copy(false, pipe_buf(pipe_k), host_row((il + 1) & 1, chunks[c].slab_row), (size_t) chunks[c].n*row_bytes, (int) (pipe_k & 1));
                        pipe_k++;
                    } else if (on_dev) {
                        if (!inplace && !pipe) {
                            d2d(dev_row(chunks[c].slab_row), dev_out, (size_t) chunks[c].n*row_bytes);
                        }
                        if (pcarry_dev && S.hcarry_on) {
                            carry_io(false, il, chunks[c].slab_row, chunks[c].n, true, -1);
                        }
                    } else if (S.hslab_on) {
                        hs_copy(false, dev_out, host_row((il + 1) & 1, chunks[c].slab_row), (size_t) chunks[c].n*row_bytes);
                    }
                    if (!piped && !pcarry_dev) {
                        carry_io(false, il, chunks[c].slab_row, chunks[c].n, false, -1);
                    }
                    if (snap_of_chunk[(size_t) c] >= 0 && hparams.is_recr(il)) {
                        // G42: the layer's state now is the state at the end of this chunk (the piece is synchronised)
                        const int64_t t_s0 = ggml_time_us();
                        const auto * rcs = static_cast<const llama_memory_hybrid_context *>(chunks[c].mctx.get())->get_recr();
                        const uint32_t hd = rcs->get_head();
                        auto & sr = snap_rows[(size_t) snap_of_chunk[(size_t) c]];
                        int kind = 0;
                        for (ggml_tensor * t : lm_rs_rows(rcs, il)) {
                            const int this_kind = kind++;
                            if (t == nullptr) {
                                continue;
                            }
                            const size_t rb = t->nb[1];
                            sr.rows.emplace_back(t, std::vector<uint8_t>(rb));
                            ggml_backend_tensor_get(t, sr.rows.back().second.data(), (size_t) hd*rb, rb);
                            if (role == 2 && link != nullptr && (size_t) snap_of_chunk[(size_t) c] < link->fol_snap.size()) {
                                link->fol_snap[(size_t) snap_of_chunk[(size_t) c]].push_back({ il, this_kind, sr.rows.back().second });   // handed to the leader, which writes the blobs
                            }
                        }
                        t_snap_copy += (double) (ggml_time_us() - t_s0);
                    }
                }

                static const bool act_hash = getenv("LLAMA_LM_ACT_HASH") != nullptr;
                if (act_hash && cb > ca) {
                    // debug: FNV-1a of the layer's output rows (the slab half that holds them), to find the first layer where two runs differ
                    ggml_backend_synchronize(backend_cuda);
                    const int64_t r0   = chunks[ca].slab_row;
                    const int64_t rows = chunks[cb - 1].slab_row + chunks[cb - 1].n - r0;
                    std::vector<uint8_t> h((size_t) rows*row_bytes);
                    ggml_tensor tmp = {};
                    tmp.buffer = S.slab.get();
                    tmp.data   = half_ptr((il + 1) & 1, r0);
                    tmp.type   = GGML_TYPE_I8;
                    tmp.ne[0] = (int64_t) h.size();
                    tmp.ne[1] = tmp.ne[2] = tmp.ne[3] = 1;
                    tmp.nb[0] = 1;
                    tmp.nb[1] = tmp.nb[2] = tmp.nb[3] = h.size();
                    ggml_backend_tensor_get(&tmp, h.data(), 0, h.size());
                    uint64_t fnv = 1469598103934665603ull;
                    for (uint8_t b : h) {
                        fnv = (fnv ^ b)*1099511628211ull;
                    }
                    LLAMA_LOG_WARN("lm-prefill: ACT p0 %d n %d layer %d hash %016llx\n", (int) pl.p0, (int) pl.n, il, (unsigned long long) fnv);
                }
                if (role == 1 && !ilv_run) {
                    {
                        std::lock_guard<std::mutex> lk(link->m);
                        link->layers_done.store(il + 1);
                    }
                    link->cv.notify_all();
                }
                if (ilv_run) {
                    {
                        std::lock_guard<std::mutex> lk(link->m);
                        link->ilv_done.store(il + 1);
                    }
                    link->cv.notify_all();
                }
                if (role == 2 && !peer_push_kv(il)) {
                    return fail("could not hand the follower's K/V to the leader", -3);
                }
                if (ilv_trace) {
                    ilv_tl.push_back({ il, tl_a, tl_b, tl_c, (int) ((ggml_time_us() - t_start)/1000) });
                }

                if (!native) {
                    ls.record_consumer_done(il, backend_cuda);
                    int next = il + ls.n_slots;
                    while (next < n_layer && is_native(next)) {
                        next += ls.n_slots;
                    }
                    bool next_sweep = false;
                    if (next >= n_layer && wrap_ok && (seg + 1 < n_segs || carry)) {
                        int w = il % ls.n_slots;
                        while (w < il && is_native(w)) {
                            w += ls.n_slots;
                        }
                        if (w < il) {
                            next = w;
                            next_sweep = true;
                        }
                    }
                    if (next < n_layer) {
                        if (ls.af) {
                            ls.af_push(next, next_sweep);
                        } else {
                            bool c2 = false;
                            if (!ls.load_layer(next, c2)) {
                                return fail(ls.error_msg.c_str(), -3);
                            }
                        }
                    }
                }

                {
                    const int64_t seg_t0  = chunk_t0[(size_t) c0];
                    const int64_t seg_end = c1 < n_chunks ? chunk_t0[(size_t) c1] : (int64_t) pl.n;
                    const double  frac    = ((double) seg_t0 + (double) (seg_end - seg_t0)*(double) (il + 1)/(double) n_layer)/(double) pl.n;
                    progress(il + 1, seg, frac, (double) (ggml_time_us() - t_start)/1e6, false);
                }
            }

            if (pipe) {
                const int64_t t_pw0 = ggml_time_us();
                ggml_backend_synchronize(S.copy_be2.get());
                ggml_backend_synchronize(S.copy_be.get());
                t_pipewait += (double) (ggml_time_us() - t_pw0);
                pipe_pend_c = -1;
                pipe_pend_l = -1;
            }
            return 0;
        };
        {
            // the follower computes from chunk kc, the leader up to it
            const int ca = (role == 2 && !ilv_run) ? kc : c0;      // the interleave: both GPUs take every chunk, each through its own layers
            const int cb = (role == 1 && !ilv_run) ? std::min(kc, c1) : c1;
            if (role == 1) {
                link->lead_rc = static_cast<const llama_memory_hybrid_context *>(chunks[(size_t) kc - 1].mctx.get())->get_recr();
            }
            if (m41 != nullptr && engram_pf_mode == 2 && cb > ca) {
                epf.join();
                epf.done    = 0;
                epf.started = 0;
                epf.layer   = -1;
                epf.stop    = false;
                epf.ca      = ca;
                epf.cb      = cb;
                epf.on      = true;
                // The window: 1 (just in time: the thread issues only the unit the compute already waits on) while the machine is short of free memory (a 2-unit window left request 3 of a trim-off run
                // at 70 s, a 1-unit window kept it at 50 s; at 24k the 1-unit window costs 3.4 s, a 2-unit window +2% at 50k and +3.1% at 100k against the unbounded thread), 8 otherwise.
                // The interleave and the peer split (two GPUs) keep the unbounded thread: the compute there never waits on the units of layers it does not own, so a window would park the thread behind them.
                const bool bounded = !ilv_run && role == 0;
                const int  ahead   = !bounded ? 0 : ((mem_tight && getenv("LLAMA_LM_ENGRAM_PF_AHEAD") == nullptr) ? 1 : engram_pf_ahead);
                const int  gate    = bounded ? engram_pf_layers : -1;
                epf.ahead_eff = ahead;
                epf.gate_eff  = gate;
                epf.th   = std::thread([&epf, &chunks, m41, n_layer, ca, cb, ahead, gate]() {
                    std::vector<int32_t> ids;
                    int u = 0;
                    int64_t last_bytes = 0;
                    for (int il = 0; il < n_layer; ++il) {
                        const int e = m41->engram_index(il);
                        if (e < 0) {
                            continue;
                        }
                        for (int c = ca; c < cb; ++c, ++u) {
                            // bounded lookahead (see the declaration): wait for the compute to come close
                            const int64_t t_g0 = ggml_time_us();
                            const int ahead_now = (ahead > 0 && engram_pf_cap_bytes > 0 && last_bytes > 0) ? (int) std::max<int64_t>(1, std::min<int64_t>(ahead, engram_pf_cap_bytes / last_bytes)) : ahead;
                            while (!epf.stop.load() && llama_lm_epf_parked(epf.layer.load(std::memory_order_acquire), il, gate, u, epf.started.load(std::memory_order_acquire), ahead_now)) {
                                std::this_thread::sleep_for(std::chrono::microseconds(200));
                            }
                            epf.us_gate.fetch_add(ggml_time_us() - t_g0, std::memory_order_relaxed);
                            if (epf.stop.load()) {
                                return;
                            }
                            const int64_t t_w0 = ggml_time_us();
                            m41->engram_hash(e, chunks[(size_t) c].mctx->get_ubatch(), chunks[(size_t) c].prev, ids);
                            llama_prefetch_rows(m41->per_layer_tok_embd, ids.data(), ids.size());
                            // the page footprint, not the logical size: every random row touches at least one 4 KiB page (measured: 14 MiB of rows per unit at chunk 4096, ~100k pages)
                            const int64_t unit_b = (int64_t) ids.size()*std::max<int64_t>(4096, (int64_t) ggml_row_size(m41->per_layer_tok_embd->type, m41->per_layer_tok_embd->ne[0]));
                            last_bytes = std::max(last_bytes, unit_b);      // the largest unit so far: a short last chunk must not make the window look wide
                            epf.unit_bytes.fetch_add(unit_b, std::memory_order_relaxed);
                            epf.us_work.fetch_add(ggml_time_us() - t_w0, std::memory_order_relaxed);
                            epf.n_units.fetch_add(1, std::memory_order_relaxed);
                            epf.done.store(u + 1, std::memory_order_release);
                        }
                    }
                });
            }
            const int rc_sw = sweep(ca, cb);
            if (rc_sw != 0) {
                return rc_sw;
            }
        }
        if (role == 1) {
            const int fr = S.peer_worker->wait();
            peer_guard.wait_done = true;
            if (fr == 0 && link->fstate.load() == 1) {
                split_ok = true;
            } else if (ilv_run) {
                // the leader's state is advanced on its own layers only: there is nothing to fall back to
                return fail("the second GPU failed in the layer interleave", -3);
            } else {
                // the follower failed: the leader does the follower's chunks itself, layer by layer from the start (its state after its own chunks is intact)
                LLAMA_LOG_WARN("%s: lm-prefill: the split pass failed on the follower (%d): the leader computes the rest\n", __func__, fr);
                S.n_split_fallback++;
                role = 0;
                link->fol_snap.assign(link->fol_snap.size(), {});   // H108: the follower's partial rows go; the leader's sweep takes the cuts of those chunks itself
                const int rc_fb = sweep(kc, c1);
                if (rc_fb != 0) {
                    return rc_fb;
                }
            }
        }

        // 5. the head of the last token of the last segment
        if (seg == n_segs - 1 && pl.want_logits && !split_ok) {
            const int64_t t_h0 = ggml_time_us();
            const auto & lc = chunks[c1 - 1];
            llm_graph_lm lmi;
            lmi.kind     = 2;
            lmi.act_buf  = S.slab.get();
            lmi.act_type = S.act_type;
            const bool last_on_dev = chunk_on_dev(lc.slab_row, lc.n);
            lmi.act_in   = S.hslab_on ? (last_on_dev ? (void *) dev_row(lc.slab_row + lc.n - 1) : dev_in) : half_ptr(n_layer & 1, lc.slab_row + lc.n - 1);
            if (S.hslab_on && !last_on_dev) {
                hs_copy(true, dev_in, host_row(n_layer & 1, lc.slab_row + lc.n - 1), row_bytes);
            }
            if (lmem.dsv4 != nullptr) {
                dsv4_fill(lmi, n_layer, lc.slab_row + lc.n - 1, n_layer & 1);   // the last layer's FFN pre-mix collapses the HC state
            }
            double tc = 0.0;
            if (!run_piece(lmi, lc.mctx->get_ubatch(), lc.mctx.get(), tc)) {
                return fail("head failed", -3);
            }
            ggml_tensor * t_logits = res->get_logits();
            GGML_ASSERT(t_logits != nullptr && t_logits->ne[0] == (int64_t) model.vocab.n_tokens() && t_logits->ne[1] == 1);
            ggml_backend_tensor_get(t_logits, logits.data, 0, ggml_nbytes(t_logits));
            t_head += (double) (ggml_time_us() - t_h0);
        }
        if (role == 2 && seg == n_segs - 1 && !peer_push_final()) {
            return fail("could not hand the follower's state to the leader", -3);
        }
    }

    // the feed worker and the copy stream are idle before the slot window goes (a window that is kept goes on receiving the next pass's first banks)
    epf.join();     // the Engram prefetch thread reads the chunks' contexts: it is done before they are reset below (round-8 review: the join used to come after the reset)
    if (!carry) {
        ls.af_wait_idle();
        ls.ls_stage_drain();
    }
    for (auto & c : chunks) {
        c.mctx.reset();
    }
    (void) last_mctx;
    (void) last_ub;

    // G42: the snapshots become the blobs the caller stores as checkpoints (the real serializer, the host rows and the cell position substituted)
    S.snaps.clear();
    if (!snap_rows.empty() && role != 2 && lmem.mh != nullptr) {
        const int64_t t_b0 = ggml_time_us();
        llama_memory_recurrent * mr = static_cast<llama_memory_hybrid *>(memory.get())->get_mem_recr();
        bool snap_ok = true;
        if (link != nullptr && !link->fol_snap.empty()) {
            // H107/H108: the rows the follower took at the cuts (its recurrent layers in the interleave, every layer of its chunks in the split), onto this memory's tensors of the same layers
            for (size_t k = 0; k < snap_rows.size() && k < link->fol_snap.size(); ++k) {
                for (auto & fr : link->fol_snap[k]) {
                    const size_t  il_s = (size_t) fr.il;
                    ggml_tensor * of_kind[] = { mr->r_l[il_s], mr->s_l[il_s], mr->spk_l[il_s], mr->spv_l[il_s], mr->spgb_l[il_s] };   // the order of lm_rs_rows
                    ggml_tensor * t = of_kind[fr.kind];
                    if (t == nullptr || fr.bytes.size() != (size_t) t->nb[1]) {
                        snap_ok = false;
                        break;
                    }
                    snap_rows[k].rows.emplace_back(t, std::move(fr.bytes));
                }
            }
        }
        for (size_t k = 0; k < snap_rows.size() && snap_ok; ++k) {
            llama_lm_state::snap_t sn;
            sn.cut = pl.snap_cuts[k];
            {
                size_t est = 4096;      // the blob is the rows plus a few headers: one allocation, no regrowth
                for (const auto & r : snap_rows[k].rows) {
                    est += r.second.size();
                }
                sn.blob.reserve(est);
            }
            llama_io_write_lm_snap io(sn.blob, snap_rows[k].rows);
            io.write(&k_lm_io_magic, sizeof(k_lm_io_magic));
            io.write(&pl.seq, sizeof(pl.seq));
            mr->state_pos_override = pl.pos0 + pl.snap_cuts[k] - 1;
            mr->state_pend_override = rs_replay ? (int64_t) snap_rows[k].rs_pend : -1;
            try {
                mr->state_write(io, pl.seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            } catch (const std::exception & e) {
                LLAMA_LOG_ERROR("%s: lm-prefill: snapshot %d at %d tokens could not be written: %s\n", __func__, (int) k, (int) pl.snap_cuts[k], e.what());
                snap_ok = false;
            }
            mr->state_pos_override = -1;
            mr->state_pend_override = -1;
            if (snap_ok) {
                if (lm_log_on()) {
                    static const bool hash_on = getenv("LLAMA_LM_HASH") != nullptr;     // a byte loop over 63 MiB: ~100 ms, never in a timing run
                    LLAMA_LOG_WARN("lm-prefill: snapshot %d: %d tokens into the batch (position %d), %zu bytes, fnv %016llx\n", (int) k, (int) pl.snap_cuts[k], (int) (pl.pos0 + pl.snap_cuts[k] - 1), sn.blob.size(),
                                   (unsigned long long) (hash_on ? lm_fnv64(sn.blob.data(), sn.blob.size()) : 0));
                }
                S.snaps.push_back(std::move(sn));
            }
        }
        if (!snap_ok) {
            S.snaps.clear();
        }
        S.n_snap += (int64_t) S.snaps.size();
        if (lm_log_on()) {
            LLAMA_LOG_WARN("lm-prefill: %d snapshots: copies %.0f ms, blobs %.0f ms\n", (int) S.snaps.size(), t_snap_copy/1e3, (double) (ggml_time_us() - t_b0)/1e3);
        }
    }

    // outputs as the ordinary decode would leave them
    n_outputs = n_outputs_all;
    if (n_outputs_all > 0) {
        GGML_ASSERT(n_outputs_all == 1 && pl.want_logits);
        output_ids[pl.n - 1] = 0;
    }

    if (getenv("LLAMA_LM_STATE_HASH") != nullptr && !lm_follower) {
        // debug: the leader's sequence state after the pass (K/V of every layer, recurrent state), hashed per MiB
        std::vector<uint8_t> blob(llama_state_seq_get_size_ext(this, pl.seq, LLAMA_STATE_SEQ_FLAGS_NONE));
        blob.resize(llama_state_seq_get_data_ext(this, blob.data(), blob.size(), pl.seq, LLAMA_STATE_SEQ_FLAGS_NONE));
        std::string hs;
        for (size_t o = 0; o < blob.size(); o += (1u << 20)) {
            uint64_t fnv = 1469598103934665603ull;
            for (size_t i = o; i < std::min(blob.size(), o + (1u << 20)); ++i) {
                fnv = (fnv ^ blob[i])*1099511628211ull;
            }
            char b[24];
            snprintf(b, sizeof b, " %04llx", (unsigned long long) (fnv & 0xffff));
            hs += b;
        }
        LLAMA_LOG_WARN("lm-prefill: STATE p0 %d n %d bytes %zu blocks:%s\n", (int) pl.p0, (int) pl.n, blob.size(), hs.c_str());
    }
    epf.join();     // review 2026-11-22: the Engram prefetch thread is done before anything below can touch the chunks
    const double wall_s = (double) (ggml_time_us() - t_start) / 1e6;
    S.n_pass++;
    S.n_tok   += pl.n;
    S.t_total += wall_s;
    progress(n_layer, n_segs - 1, 1.0, wall_s, true);
    if (ilv_trace && !ilv_tl.empty()) {
        std::string tl;
        for (const auto & e : ilv_tl) {
            tl += " " + std::to_string(e[0]) + ":" + std::to_string(e[1]) + "/" + std::to_string(e[2]) + "/" + std::to_string(e[3]) + "/" + std::to_string(e[4]);
        }
        LLAMA_LOG_WARN("lm-prefill: ilv timeline (role %d; layer:start/slot-ready/hop-done/end ms):%s\n", role, tl.c_str());
    }
    if (lm_log_on()) {
        LLAMA_LOG_WARN("lm-prefill: pass %lld: %d tokens at position %d in %d chunks / %d segments: %.3f s (%.0f t/s); embed %.0f ms, load wait %.0f ms, slot wait %.0f ms, head %.0f ms, %lld launches: build %.0f ms, alloc %.0f ms, inputs %.0f ms, compute %.0f ms (sum), recurrent prep %lld, hop wait %.0f ms, hop copy %.0f ms, first layer at %.0f ms%s\n",
                       (long long) S.n_pass, (int) pl.n, (int) pl.p0, n_chunks, n_segs, wall_s, (double) pl.n/wall_s, t_embed/1e3, t_loadwait/1e3, t_slotwait/1e3, t_head/1e3, (long long) n_launch,
                       t_build/1e3, t_alloc/1e3, t_inputs/1e3, t_compute/1e3, (long long) n_recurrent_prep, t_hopwait/1e3, t_hopcopy/1e3, t_first/1e3,
                       lm_qsa_group(S) > 0 ? (", attention in groups of " + std::to_string(lm_qsa_group(S))).c_str() : "");
        lm_reuse_log(S);
        if (S.hslab_on) {
            LLAMA_LOG_WARN("lm-prefill: row store: %lld rows, %lld on the device (%.1f MiB, copies %.0f ms), from row %lld in the host slab (%.1f MiB pinned), host copies %.0f ms; pipelined %s (%lld pieces, waited %.0f ms)\n",
                           (long long) S.hslab_rows, (long long) S.drows, (double) S.slab_extra/1048576.0, t_d2d/1e3, (long long) S.hrow0,
                           (double) S.hslab_half/1048576.0, t_hslab/1e3, pipe ? "on" : "off", (long long) pipe_k, t_pipewait/1e3);
        }
        for (const auto & kv : input_us) {
            LLAMA_LOG_WARN("lm-prefill: inputs: %s %.0f ms\n", kv.first.c_str(), kv.second/1e3);
        }
        if (m41 != nullptr) {
            LLAMA_LOG_WARN("lm-prefill: engram prefetch mode %d (window %d, layer gate %d): %d units of %.0f MiB mean page footprint, thread work %.0f ms (%.0f ms per unit), parked %.0f ms; pieces waited %.0f ms; embedding rows warmed in %.0f ms, first embed piece %.0f ms; host carries %s\n",
                           engram_pf_mode, epf.ahead_eff, epf.gate_eff, epf.n_units.load(), epf.n_units.load() > 0 ? (double) epf.unit_bytes.load()/1048576.0/epf.n_units.load() : 0.0, epf.us_work.load()/1e3, epf.n_units.load() > 0 ? epf.us_work.load()/1e3/epf.n_units.load() : 0.0, epf.us_gate.load()/1e3,
                           t_epfwait/1e3, t_embwarm/1e3, t_embed_first/1e3, S.hcarry_on ? "on" : "off");
        }
        if (layer_trace) {
            std::string tl;
            for (int il = 0; il < (int) ltr.size(); ++il) {
                char b[96];
                snprintf(b, sizeof(b), " %d:%.0f/%.0f/%.0f/%.0f", il, ltr[(size_t) il][0]/1e3, ltr[(size_t) il][1]/1e3, ltr[(size_t) il][2]/1e3,
                         ltr[(size_t) il][4] > 0 ? ltr[(size_t) il][3]/1e3/ltr[(size_t) il][4] : 0.0);
                tl += b;
            }
            LLAMA_LOG_WARN("lm-prefill: layer trace (layer:load/slot-wait/first-piece/other-pieces-mean ms):%s\n", tl.c_str());
        }
        LLAMA_LOG_WARN("lm-prefill: layer pieces: first of each layer %.0f ms over %lld (%.1f ms each), the others %.0f ms over %lld (%.1f ms each)\n",
                       t_pc_first/1e3, (long long) n_pc_first, n_pc_first > 0 ? t_pc_first/1e3/(double) n_pc_first : 0.0,
                       t_pc_rest/1e3, (long long) n_pc_rest, n_pc_rest > 0 ? t_pc_rest/1e3/(double) n_pc_rest : 0.0);
        if (S.bank) {
            const double rd_s = (double) S.bank->read_us.load()/1e6;
            if (!S.bank->ring.empty()) {
                LLAMA_LOG_WARN("lm-prefill: bank ring: the feed waited %.0f ms for banks still being read (since enable)\n", (double) S.bank->take_wait_us.load()/1e3);
            }
            LLAMA_LOG_WARN("lm-prefill: bank reader (since enable): %lld banks, %.2f GB in %.1f s of reads (%.2f GB/s while reading)\n",
                           (long long) S.bank->n_banks.load(), (double) S.bank->bytes.load()/1e9, rd_s, rd_s > 0 ? (double) S.bank->bytes.load()/1e9/rd_s : 0.0);
            if (S.bank->n_cached.load() > 0) {
                LLAMA_LOG_WARN("lm-prefill: bank cache (since enable): %lld banks taken from pinned memory instead of the disk\n", (long long) S.bank->n_cached.load());
            }
        }
    }
    S.pass_done = true;     // T-POOL-04: the window slots hold whole banks
    S.keep      = carry;
    return 0;
}

//
// G42: the pass prepared in the idle time, and the snapshots
//

void llama_context::lm_set_progress(void (*cb)(const struct llama_lm_prefill_progress *, void *), void * user_data) {
    if (lm_state) {
        lm_state->progress_cb = cb;
        lm_state->progress_ud = user_data;
    }
}

bool llama_context::lm_stage_first() {
    auto & S  = *lm_state;
    auto & ls = *S.ls;
    ggml_backend_t backend_cuda = nullptr;
    for (auto * b : backend_ptrs) {
        if (ggml_backend_is_cuda(b)) {
            backend_cuda = b;
            break;
        }
    }
    if (backend_cuda == nullptr) {
        return false;
    }
    ls.backend_compute = backend_cuda;
    ls.phase           = 0;
    // T-POOL-01: the experts that the expert cache holds are copied from the card here too; the table lives only while these copies run (nothing resizes the cache afterwards
    // that could free a source: they have completed when the guard goes)
    struct reuse_guard_t {
        llama_lm_state * s = nullptr;
        ~reuse_guard_t() { if (s != nullptr) { lm_reuse_end(*s); } }
    } reuse_guard;
    if (!lm_follower && lm_role == 0 && (dynamic_cast<llama_memory_hybrid *>(memory.get()) != nullptr || dynamic_cast<llama_kv_cache_iswa *>(memory.get()) != nullptr) &&
        lm_reuse_begin(S)) {
        reuse_guard.s = &S;
    }
    // the same layers the pass preloads at the start of a segment: the first n_slots streamed ones, one per slot
    std::vector<uint8_t> slot_taken((size_t) ls.n_slots, 0);
    int preloaded = 0;
    for (int il = 0; il < S.n_layer && preloaded < ls.n_slots; ++il) {
        if (S.native[(size_t) il] != 0 || slot_taken[(size_t) (il % ls.n_slots)]) {
            continue;
        }
        slot_taken[(size_t) (il % ls.n_slots)] = 1;
        bool copied = false;
        if (!ls.load_layer(il, copied)) {
            LLAMA_LOG_WARN("%s: lm-prefill: the first banks could not be staged: %s\n", __func__, ls.error_msg.c_str());
            return false;
        }
        preloaded++;
    }
    return true;
}

bool llama_context::lm_prearm(llama_seq_id seq, int64_t n_tokens) {
    if (lm_state == nullptr || n_tokens < 1) {
        return false;
    }
    if (model.arch == LLM_ARCH_DEEPSEEK41 || (lm_state->ls && lm_state->ls->bank_release)) {
        // no idle preparation: a bank ring serves layers only inside a sweep, and V4.1's host-slab pass would adopt a segment-sized slab
        return false;
    }
    auto & S = *lm_state;
    const auto & P = S.p;
    if (S.live && !S.armed) {
        return false;     // a pass is running
    }
    if (S.carried) {
        lm_reuse_end(S);  // finish the copies out of the expert cache now
    }
    S.p.ubatch  = S.ubatch_cfg;
    S.p.segment = S.segment_cfg;
    // H106: rollback snapshots (MTP, n_rs_seq > 0) are no reason to refuse: the pass runs the plain graphs on plane 0 (its plan declines a sequence that stands elsewhere), and a recurrent blob
    // holds the one plane the sequence stands in, so the blobs it keeps are the ones the live state would give. An rs_replay blob also holds the pending rows and their count at the cut.
    if (cparams.embeddings || cparams.embeddings_nextn || !sampling.samplers.empty() || !cparams.causal_attn || !cparams.flash_attn ||
        cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || layer_streaming != nullptr) {
        return false;
    }
    auto * mh = dynamic_cast<llama_memory_hybrid *>(memory.get());
    if (mh == nullptr && seq >= 0) {
        return false;   // the batch arm reads the attention and recurrent layout; the idle arm needs the room, the window and the banks only (lm_acquire_n handles a window cache)
    }
    if (seq >= 0) {
        // the checks lm_make_plan makes for the batch itself
        std::string detail;
        const llama_pos p0 = memory->seq_pos_max(seq) + 1;
        const bool ok = (uint32_t) seq < cparams.n_seq_max && !mh->get_mem_attn()->get_has_shift() &&
                        mh->get_mem_attn()->lm_block(seq, p0, (uint32_t) n_tokens, &detail) >= 0 && mh->get_mem_recr()->seq_pos_max(seq) == p0 - 1;
        if (!ok) {
            if (lm_log_on()) {
                LLAMA_LOG_WARN("lm-prefill: not armed for %lld tokens of sequence %d at position %d: %s\n", (long long) n_tokens, (int) seq, (int) p0, detail.empty() ? "the recurrent state or the cache layout" : detail.c_str());
            }
            return false;
        }
    }
    if (seq >= 0 && (output_reserve(1) < 1 || logits.data == nullptr)) {
        // lm_run declines a batch whose outputs cannot be reserved: find out now, while the caller can still cut the batch at its checkpoints
        return false;
    }
    const int64_t rows = std::min<int64_t>(n_tokens, P.segment);
    const int32_t wmax = (int32_t) std::min<int64_t>(n_tokens, P.ubatch);
    if (S.armed) {
        if (S.slab_tokens >= rows && S.armed_w >= wmax) {
            S.armed_batch = S.armed_batch || seq >= 0;
            if (seq >= 0) {
                S.armed_n = n_tokens;
            }
            return true;
        }
        S.free_pre = 0;
        lm_release();      // too small for this batch: acquire again (the cache is shrunk already)
    }
    const int64_t t0 = ggml_time_us();
    if (!lm_acquire_n(n_tokens, wmax)) {
        return false;
    }
    if (!lm_stage_first()) {
        S.free_pre = 0;
        lm_release();
        return false;
    }
    // idle preparation: the copies are queued on the copy stream, but a WDDM driver keeps the command buffer until a synchronising call, so the banks would arrive only with the next request's first
    // synchronisation (73 ms for a checkpoint restore that takes 10 ms otherwise, k5453): wait for them here, in the idle time
    static const bool no_sync = getenv("LLAMA_LM_ARM_NOSYNC") != nullptr;
    if (seq < 0 && !no_sync) {
        const int64_t t_s0 = ggml_time_us();
        S.ls->ls_stage_drain();
        if (lm_log_on()) {
            LLAMA_LOG_WARN("lm-prefill: the staged banks of the arm are in place after %.1f ms more\n", (double) (ggml_time_us() - t_s0)/1e3);
        }
    }
    S.armed       = true;
    S.armed_batch = seq >= 0;
    S.armed_n     = seq >= 0 ? n_tokens : 0;
    S.armed_w     = wmax;
    S.n_arm++;
    S.t_arm_us    = ggml_time_us() - t0;
    if (lm_log_on()) {
        LLAMA_LOG_WARN("lm-prefill: armed for %lld tokens (%s): %.0f ms (room and allocation %.0f ms)\n", (long long) n_tokens, seq >= 0 ? "a batch" : "the idle time", (double) S.t_arm_us/1e3, (double) S.t_acquire_us/1e3);
    }
    return true;
}

void llama_context::lm_disarm() {
    if (lm_state != nullptr && lm_state->armed) {
        lm_state->n_arm_wasted++;
        if (lm_log_on()) {
            LLAMA_LOG_WARN("lm-prefill: disarmed: the prepared pass was not used\n");
        }
        lm_state->free_pre = 0;
        lm_release();
    }
}

bool llama_context::lm_decode_begin(const llama_batch & b, llama_lm_plan & plan) {
    auto & S = *lm_state;
    if (S.carried) {
        lm_reuse_end(S);                   // before anything may resize the expert cache: the copies out of it complete
    }
    S.carry_n  = S.expect_n;
    S.expect_n = 0;
    S.snaps.clear();                       // the snapshots of an earlier decode go
    S.ring_failed = false;                 // T-RT-2: a failure belongs to one decode
    S.p.ubatch  = S.ubatch_cfg;            // the last pass may have run with a shorter segment or narrower chunks
    S.p.segment = S.segment_cfg;
    lm_ple_hint(b.token, b.n_tokens, false);   // before the room is made: the reads run beside it
    plan = lm_make_plan(b);
    bool on = plan.ok && lm_acquire(plan);
    // qwen4exp: a long history may leave no room for the pass (its memory grows with history x chunk width, see lm_acquire_n), so smaller ones are tried before the ordinary path. A shorter slab
    // segment goes first: its HC state is 4 x n_embd per token (1 GiB for 16k tokens in f32) and it costs only one more sweep of the banks, while a narrower chunk costs compute speed.
    if (model.arch == LLM_ARCH_QWEN4EXP) {
        const std::pair<int32_t, int32_t> steps[] = { { 1, 2 }, { 2, 2 }, { 4, 2 }, { 4, 4 }, { 8, 4 }, { 8, 8 } };     // divisors of the chunk width and of the segment
        for (const auto & step : steps) {
            const int32_t ub  = S.ubatch_cfg/step.first;
            const int32_t seg = S.segment_cfg/step.second;
            const bool same = ub == S.p.ubatch && std::min<int64_t>(b.n_tokens, seg) == std::min<int64_t>(b.n_tokens, S.p.segment);
            if (on || !plan.ok || same || ub < 256 || seg < ub || seg % ub != 0) {
                continue;
            }
            S.p.ubatch  = ub;
            S.p.segment = seg;
            llama_lm_plan smaller = lm_make_plan(b);
            if (!smaller.ok) {
                break;
            }
            LLAMA_LOG_WARN("lm-prefill: trying chunks of %d tokens, segments of %d\n", (int) ub, (int) seg);
            plan = std::move(smaller);
            on = lm_acquire(plan);
        }
    }
    S.snap_req.clear();                    // a request holds for one decode
    if (!plan.ok) {
        S.armed_batch = false;             // the batch armed for was not this one
    }
    lm_note(b, plan);
    if (plan.ok) {
        plan.ok = on;
        if (!on) {
            lm_ring_drop();                // T-RT-2: a declined batch holds nothing
        }
        return on;
    }
    if (S.armed && (S.carried || b.n_tokens <= 16 || b.n_tokens >= S.p.min_tokens)) {
        // a decode step (the cache must be whole again) or a big batch the pass cannot take (the prefill window may open): the prepared resources go back
        lm_disarm();
    }
    return false;
}

void llama_context::lm_release_if_live() {
    if (lm_state != nullptr && lm_state->live) {
        lm_state->free_pre = 0;
        lm_release();
    }
}

void llama_context::lm_snap_request(const int32_t * cuts, int32_t n_cuts) {
    if (lm_state == nullptr) {
        return;
    }
    auto & v = lm_state->snap_req;
    v.clear();
    for (int32_t i = 0; cuts != nullptr && i < n_cuts; ++i) {
        if (cuts[i] > 0) {
            v.push_back(cuts[i]);
        }
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

int32_t llama_context::lm_snap_count() const {
    return lm_state != nullptr ? (int32_t) lm_state->snaps.size() : 0;
}

int32_t llama_context::lm_snap_cut(int32_t i) const {
    return lm_state != nullptr && i >= 0 && (size_t) i < lm_state->snaps.size() ? lm_state->snaps[(size_t) i].cut : -1;
}

bool llama_context::lm_snap_take(int32_t i, std::vector<uint8_t> & out) {
    if (lm_state == nullptr || i < 0 || (size_t) i >= lm_state->snaps.size()) {
        return false;
    }
    out.swap(lm_state->snaps[(size_t) i].blob);
    return true;
}

size_t llama_context::lm_snap_data(int32_t i, uint8_t * dst, size_t size) const {
    if (lm_state == nullptr || i < 0 || (size_t) i >= lm_state->snaps.size()) {
        return 0;
    }
    const auto & b = lm_state->snaps[(size_t) i].blob;
    if (dst == nullptr) {
        return b.size();
    }
    if (size < b.size()) {
        return 0;
    }
    memcpy(dst, b.data(), b.size());
    return b.size();
}

int64_t llama_context::lm_n_pass() const {
    return lm_state != nullptr ? lm_state->n_pass : 0;
}

bool llama_context::lm_is_armed() const {
    return lm_state != nullptr && lm_state->armed;
}

//
// enable / disable
//

bool llama_context::lm_prefill_enable(const llama_lm_prefill_params & p, std::string & err) {
    if (lm_state != nullptr) {
        err = "already enabled";
        return false;
    }
    if (model.has_weight_keyed_transforms()) {
        err = "the model has per-weight scale tensors or Hadamard-folded weights, which the pass's bank copies cannot carry";
        return false;
    }
    const bool dense = model.arch == LLM_ARCH_QWEN35;
    const bool flint  = model.arch == LLM_ARCH_FLINT;
    const bool laguna = model.arch == LLM_ARCH_LAGUNA;   // plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 12.34: a sliding-window MoE like Flint (base + window cache, dense leading layers, a shared expert)
    const bool swa_moe = flint || laguna;
    const bool dsv41  = model.arch == LLM_ARCH_DEEPSEEK41;
    const bool qwen4  = model.arch == LLM_ARCH_QWEN4EXP;
    if (model.arch != LLM_ARCH_QWEN35MOE && !qwen4 && !dense && !swa_moe && !dsv41) {
        err = "the layer-major prefill supports the Qwen3.5/3.6 MoE, the Qwen4 MoE, the dense Qwen3.5/3.8, the Flint MoE, the Laguna MoE and the DeepSeek V4.1 architectures only";
        return false;
    }
    const lm_mem_t mem = lm_mem_of(memory.get());
    if (dsv41 ? mem.dsv4 == nullptr : (swa_moe ? mem.iswa == nullptr : mem.mh == nullptr)) {
        err = dsv41 ? "the context has no DeepSeek V4 (raw window + compressed) memory" :
              swa_moe ? "the context has no sliding-window (base + window cache) memory" : "the context has no hybrid (attention + recurrent) memory";
        return false;
    }
    if (dsv41) {
        // T-DV-06: the HC state (4 x 5120 per token) goes through an F32 slab; a bf16 slab is a separate decision once the equality bar holds in F32
        if (p.act_bf16) {
            err = "the DeepSeek V4.1 pass keeps the HC state in an F32 slab (drop --lm-prefill-bf16)";
            return false;
        }
        const uint64_t need_cells = (uint64_t) model.hparams.n_swa + (uint64_t) std::max<int32_t>(p.ubatch, 1);
        if ((uint64_t) mem.dsv4_swa->get_size() < need_cells) {
            err = "the raw window cache has " + std::to_string(mem.dsv4_swa->get_size()) + " cells, the pass needs " + std::to_string(need_cells) + " (the window " + std::to_string(model.hparams.n_swa) +
                  " + a chunk of " + std::to_string(p.ubatch) + " tokens): raise -ub to at least the chunk size or lower --lm-prefill-ubatch";
            return false;
        }
        if (cparams.n_rs_seq != 0) {
            err = "the DeepSeek V4.1 pass does not take a context with rollback snapshots (MTP / --spec)";
            return false;
        }
    }
    // plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 12.34 (rounds 165-178). Several slots work with a UNIFIED KV cache (-kvu, the server's default at -np auto): the wrong answers of rounds 165-166 were an
    // unfilled mask of the unified cache's prompt ubatch (fixed), and the merged two-prompt batch of round 173 was the server's isolation test counting a launched slot's previous cache (fixed); verified at -np 2 and
    // -np 4 -kvu with two concurrent conversations (4 passes, 4 correct answers, no declined batch) and with two concurrent hybrid decodes (coherent text). Without -kvu every slot has its own KV stream and the pass
    // declines every batch (130-355 s on the ordinary path): refused here by name. LLAMA_LM_ALLOW_MULTI_SEQ=1 lifts the refusal for research.
    static const bool allow_multi_seq = getenv("LLAMA_LM_ALLOW_MULTI_SEQ") != nullptr && atoi(getenv("LLAMA_LM_ALLOW_MULTI_SEQ")) != 0;
    if (swa_moe && cparams.n_seq_max > 1 && !cparams.kv_unified && !allow_multi_seq) {
        err = std::string("the ") + (laguna ? "Laguna" : "Flint") + " layer-major pass needs a unified KV cache with several slots (-np " + std::to_string(cparams.n_seq_max) +
              " without -kvu gives every slot its own KV stream and the pass would decline every batch, plan 12.34): use -kvu (the server's default at -np auto) or -np 1";
        return false;
    }
    // DeepSeek V4.1 keeps one KV stream per sequence even with a unified cache, and the pass needs one contiguous block (lm_block refuses n_stream != 1): with several slots EVERY batch was declined
    // (a 10k-token prompt took 22.7 minutes on the ordinary path, 27 times slower, plan 12.22): refused here by name. LLAMA_LM_ALLOW_MULTI_SEQ=1 lifts the refusal for research.
    if (dsv41 && cparams.n_seq_max > 1 && !allow_multi_seq) {
        err = "the DeepSeek V4.1 layer-major pass needs one slot (-np " + std::to_string(cparams.n_seq_max) + " gives every sequence its own KV stream, with or without -kvu, and the pass would decline every batch): use -np 1";
        return false;
    }
    if (qwen4 && cparams.n_rs_seq != 0) {
        err = "the qwen4exp pass does not take a context with rollback snapshots (MTP / --spec)";
        return false;
    }
    if (!cparams.flash_attn || !cparams.causal_attn) {
        err = "flash attention is required (the prefill uses its implicit causal mask)";
        return false;
    }
    if (mem.swa != nullptr) {
        // the window cache is a ring of n_swa + n_ubatch cells: a chunk plus the window behind its first token has to fit
        const uint64_t need_cells = (uint64_t) model.hparams.n_swa + (uint64_t) std::max<int32_t>(p.ubatch, 1);
        if ((uint64_t) mem.swa->get_size() < need_cells) {
            err = "the window cache has " + std::to_string(mem.swa->get_size()) + " cells, the pass needs " + std::to_string(need_cells) + " (the window " + std::to_string(model.hparams.n_swa) +
                  " + a chunk of " + std::to_string(p.ubatch) + " tokens): raise -ub to at least the chunk size or lower --lm-prefill-ubatch";
            return false;
        }
    }
    if (p.n_slots < 1 || p.n_slots > 16 || p.ubatch < 1 || p.segment < p.ubatch || p.segment % p.ubatch != 0 || p.min_tokens < 1) {
        err = "invalid parameters (slots 1..16, ubatch >= 1, segment a multiple of ubatch, min_tokens >= 1)";
        return false;
    }
    bool have_cuda = false;
    for (auto * b : backend_ptrs) {
        have_cuda = have_cuda || ggml_backend_is_cuda(b);
    }
    if (!have_cuda) {
        err = "no CUDA backend";
        return false;
    }

    auto S = std::unique_ptr<llama_lm_state, llama_lm_state_deleter>(new llama_lm_state());
    S->p        = p;
    S->ubatch_cfg = p.ubatch;
    S->segment_cfg = p.segment;
    S->reuse_on = lm_reuse_on(model);
    S->act_type = p.act_bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    S->n_layer  = (int) model.hparams.n_layer();

    // T-DV-08: DeepSeek V4.1 crowded mode. When layer 0's weights are in host memory (all layer tensors placed on the CPU by a tensor override, the statics on the device),
    // every layer is streamed as a whole (the full-layer packages: attention, indexer, compressors, HC, router, shared expert, Engram projections and the banks), one slot each.
    bool dsv41_full = false;
    if (dsv41) {
        const ggml_tensor * n0 = model.layers[0].attn_norm;
        dsv41_full = n0 != nullptr && n0->buffer != nullptr && ggml_backend_buffer_is_host(n0->buffer);
    }

    // which layers stream their routed experts from the host, which already have them on the device
    S->native.assign((size_t) S->n_layer, 0);
    std::vector<int> native_list, streamed_list;
    for (int il = 0; il < S->n_layer && !dense; ++il) {
        const llama_layer & ly = model.layers[il];
        if (dsv41_full) {
            // every per-layer tensor must be in host memory: the full-layer package is staged as one unit
            for (const ggml_tensor * t : { ly.attn_norm, ly.wq_a, ly.wkv, ly.ffn_gate_inp, ly.ffn_gate_exps }) {
                if (t != nullptr && t->buffer != nullptr && !ggml_backend_buffer_is_host(t->buffer)) {
                    err = "layer " + std::to_string(il) + " has weights on the device while layer 0's are in host memory: the V4.1 crowded pass streams whole layers, so every layer's tensors "
                          "must be in host memory (one override such as -ot \"blk\\.=CPU\"), the statics (token_embd, output) on the device";
                    return false;
                }
            }
            streamed_list.push_back(il);
            continue;
        }
        const ggml_tensor * ln = qwen4 ? ly.hc_attn_norm : ly.attn_norm;     // qwen4exp: hyper-connections in place of the layer norms
        if (ln == nullptr || ln->buffer == nullptr || ggml_backend_buffer_is_host(ln->buffer)) {
            err = "layer " + std::to_string(il) + " is not offloaded to the device (its attention weights are on the host): the layer-major pass computes everything but the routed experts on the device";
            return false;
        }
        if (swa_moe && il < (int) model.hparams.n_layer_dense_lead) {
            // a leading dense layer has no routed experts: it is resident, nothing to stream
            S->native[(size_t) il] = 1;
            native_list.push_back(il);
            continue;
        }
        const ggml_tensor * t = ly.ffn_gate_exps != nullptr ? ly.ffn_gate_exps : ly.ffn_gate_up_exps;
        if (t == nullptr || t->buffer == nullptr) {
            err = "layer " + std::to_string(il) + " has no routed-expert bank";
            return false;
        }
        if (swa_moe || dsv41 || qwen4) {
            // the stock fit may put some tensors of a layer's expert bank on the device and the rest on the host (a partial layer); the pass stages a bank as one package, so a bank must be wholly on one side
            const ggml_tensor * bank[] = { ly.ffn_gate_exps, ly.ffn_up_exps, ly.ffn_down_exps, ly.ffn_gate_up_exps };
            int n_host = 0, n_dev = 0;
            for (const ggml_tensor * b : bank) {
                if (b != nullptr && b->buffer != nullptr) {
                    (ggml_backend_buffer_is_host(b->buffer) ? n_host : n_dev)++;
                }
            }
            if (n_host > 0 && n_dev > 0) {
                err = "layer " + std::to_string(il) + " has " + std::to_string(n_dev) + " routed-expert tensors on the device and " + std::to_string(n_host) +
                      " on the host (the stock fit split the layer): the layer-major pass needs a bank wholly on one side; place whole layers with -ncmoe N or --cpu-moe and -fit off";
                return false;
            }
        }
        if (ggml_backend_buffer_is_host(t->buffer)) {
            streamed_list.push_back(il);
        } else {
            S->native[(size_t) il] = 1;
            native_list.push_back(il);
        }
    }
    if (streamed_list.empty() && !dense) {
        err = "every routed-expert bank is already on the device: there is nothing to stream";
        return false;
    }

    if (dsv41) {
        // every cache (raw window, compressed rows, compressor rings) stays on the device: a buffer in host memory would put the attention of every piece on the CPU
        for (const auto & kv : memory->memory_breakdown()) {
            if (kv.second > 0 && ggml_backend_buft_is_host(kv.first)) {
                err = "the DeepSeek V4 cache has " + std::to_string(kv.second/1048576) + " MiB in host memory (" + ggml_backend_buft_name(kv.first) +
                      "): the layer-major pass needs it on the device for every layer (-ngl 99, no --no-kv-offload, the experts placed by tensor overrides such as --cpu-moe, -fit off)";
                return false;
            }
        }
    }
    if (swa_moe) {
        // a K cache and a V cache of different types have no device flash-attention kernel (the scheduler would run every attention piece on the CPU): refuse it by name
        if (mem.attn != nullptr && mem.attn->type_k() != mem.attn->type_v()) {
            err = std::string("the K cache type (") + ggml_type_name(mem.attn->type_k()) + ") and the V cache type (" + ggml_type_name(mem.attn->type_v()) +
                  ") differ: the layer-major pass needs one type for both (use -ctk and -ctv with the same value)";
            return false;
        }
        // both caches stay on the device for every layer: a KV buffer in host memory would put the flash attention on the CPU and copy the cache every chunk
        for (const auto & kv : memory->memory_breakdown()) {
            if (kv.second > 0 && ggml_backend_buft_is_host(kv.first)) {
                err = "the KV cache has " + std::to_string(kv.second/1048576) + " MiB in host memory (" + ggml_backend_buft_name(kv.first) +
                      "): the layer-major pass needs it on the device for every layer (all layers offloaded, no --no-kv-offload, and the stock fit must not have moved layers to the CPU: use -fit off with the experts placed by tensor overrides)";
                return false;
            }
        }
    }
    if (dense) {
        // the KV cache and the recurrent state are the model context's and stay on the device for every layer: a layer whose weights are streamed computes its attention on the device
        // (a KV buffer in host memory would put the flash attention on the CPU and copy the whole cache every chunk)
        for (const auto & kv : memory->memory_breakdown()) {
            if (kv.second > 0 && ggml_backend_buft_is_host(kv.first)) {
                err = "the KV cache / recurrent state has " + std::to_string(kv.second/1048576) + " MiB in host memory (" + ggml_backend_buft_name(kv.first) +
                      "): the layer-major pass of a dense model needs them on the device for every layer (use -ngl 99 and place the host layers with tensor overrides, not with a smaller -ngl; no --no-kv-offload)";
                return false;
            }
        }
        if (model.output == nullptr || model.output->buffer == nullptr || ggml_backend_buffer_is_host(model.output->buffer)) {
            LLAMA_LOG_WARN("%s: lm-prefill: the output projection is in host memory: the head of every pass runs on the CPU\n", __func__);
        }
    }

    S->ls.reset(new llama_layer_streaming());
    llama_layer_streaming & ls = *S->ls;
    // T-DV-07: V4.1 reads its banks straight from the GGUF shards into each slot's pinned staging buffer (LLAMA_LM_BANK_READER=0: copy from the pageable mapping instead,
    // the T-DV-06 feed). Either way the banks are not page-locked (see the registration below), so the slots do not use registered source spans.
    bool bank_reader_on = false;
    // Laguna (plan 12.34): 59.9 GiB of banks, above the pin ceiling and above what the page cache holds next to them: the same direct reader
    if ((dsv41 || laguna) && (getenv("LLAMA_LM_BANK_READER") == nullptr || atoi(getenv("LLAMA_LM_BANK_READER")) != 0)) {
        if (model.src_paths.empty()) {
            err = "the pass reads the expert banks from the model files, but this model was not loaded from files";
            return false;
        }
        S->bank.reset(new llama_lm_bank_src());
        std::string berr;
        if (!lm_bank_src_open(model.src_paths, *S->bank, berr)) {
            err = "the bank reader could not be opened: " + berr;
            return false;
        }
        llama_lm_bank_src * bs = S->bank.get();
        ls.bank_reader = [bs](int il, const llama_ls_package & pkg, char * staging, size_t cap, std::vector<const char *> & srcs, std::string & e) {
            const bool ok = !bs->ring.empty() ? bs->take(il, srcs, e)       // T-DV-07b: read ahead by the ring's thread
                                              : lm_bank_read(*bs, il, pkg, staging, cap, srcs, e);
            if (ok && llama_lm_stash_copy_hook != nullptr && srcs.size() == pkg.members.size()) {
                std::vector<const ggml_tensor *> members(pkg.members.size());
                for (size_t i = 0; i < members.size(); ++i) {
                    members[i] = pkg.members[i].src;
                }
                llama_lm_stash_copy_hook(il, srcs.data(), members.data(), (int) members.size());
            }
            return ok;
        };
        bank_reader_on = true;
    }
    // T-DV-07b: LLAMA_LM_BANK_RING = number of pinned read-ahead buffers (default 2; 0 = read each bank into its slot's staging buffer, the T-DV-07 feed)
    const int bank_ring = bank_reader_on ? (getenv("LLAMA_LM_BANK_RING") != nullptr ? std::max(0, atoi(getenv("LLAMA_LM_BANK_RING"))) : 2) : 0;
    // T-RT-2: LLAMA_LM_RING_RELEASE=1 (default off) frees the ring's pinned buffers after every pass and allocates them again for the next one
    S->ring_release = getenv("LLAMA_LM_RING_RELEASE") != nullptr && atoi(getenv("LLAMA_LM_RING_RELEASE")) != 0;
    S->ring_fail_at = getenv("LLAMA_LM_RING_FAIL_ALLOC") != nullptr ? std::max(0, atoi(getenv("LLAMA_LM_RING_FAIL_ALLOC"))) : 0;
    if (S->ring_release && bank_ring == 0) {
        LLAMA_LOG_WARN("%s: lm-prefill: LLAMA_LM_RING_RELEASE ignored: this model has no bank read-ahead ring\n", __func__);
        S->ring_release = false;
    }
    if (S->ring_release && getenv("LLAMA_LM_BANK_CACHE") != nullptr && atoi(getenv("LLAMA_LM_BANK_CACHE")) > 0) {
        err = "LLAMA_LM_RING_RELEASE cannot be used with LLAMA_LM_BANK_CACHE";
        return false;
    }
    if (dsv41_full) {
        ls.adapter_override = llama_ls_deepseek41_full_adapter();
    }
    // T-DV-08j: init allocates the whole slot window once to bind the bundles (the pass allocates it again per pass and it is released below); with the context's compute buffer still
    // held (~2.9 GB at -ub 2048 and a 26k context) that moment was the run's device-memory peak: 7,679 MiB for ~1.2 s at start-up in the crowded runs, against 6,507 MiB for the pass itself.
    // V4.1 drops the context's scheduler around init and reserves it again once the window is gone (on every way out). LLAMA_LM_FREE_CTX_SCHED=0 keeps it.
    struct sched_back_t {
        llama_context * ctx     = nullptr;
        bool            dropped = false;
        void restore() {
            if (dropped) {
                dropped = false;
                ctx->lm_sched_restore();
            }
        }
        ~sched_back_t() { restore(); }
    } sched_back { this, false };
    {
        static const bool free_ctx_sched_init = getenv("LLAMA_LM_FREE_CTX_SCHED") == nullptr || atoi(getenv("LLAMA_LM_FREE_CTX_SCHED")) != 0;
        if (dsv41 && free_ctx_sched_init && sched) {
            sched.reset();
            sched_back.dropped = true;
        }
    }
    if (!ls.init(model, p.n_slots, p.device, nullptr, 64, 256, LLAMA_PP_SCHEDULE_BATCH_MAJOR, 0, bank_reader_on && bank_ring == 0, 10, false, false, S->act_type, 1, !(dsv41 || laguna), model.no_hybrid)) {   // H94: the follower registers a layer's host bank only while it is staged (the leader's hybrid engine holds the pin of the whole file: the driver counts a second pin of the same pages)
        err = "layer streaming init failed: " + ls.error_msg;
        return false;
    }
    if (bank_ring > 0) {
        // one buffer holds the largest package, every member on its own 4 KiB boundary with a sector of widening
        size_t cap = 0;
        for (const auto & pkg : ls.pkg_cache) {
            size_t c = 4096;
            for (const auto & m : pkg.members) {
                if (m.src != nullptr) {
                    c += GGML_PAD(ggml_nbytes(m.src), (size_t) 4096) + 2*4096;
                }
            }
            cap = std::max(cap, c);
        }
        std::string rerr;
        // T-DV-13a: LLAMA_LM_BANK_CACHE = number of banks kept in pinned host memory across sweeps (default 0): the first layers of a sweep, read once, then copied from memory
        const int bank_cache = getenv("LLAMA_LM_BANK_CACHE") != nullptr ? std::max(0, atoi(getenv("LLAMA_LM_BANK_CACHE"))) : 0;
        if (!S->bank->start_ring(bank_ring, cap, &ls.pkg_cache, rerr, bank_cache)) {
            err = rerr;
            return false;
        }
        llama_lm_bank_src * bs = S->bank.get();
        ls.bank_release = [bs](int il) { bs->release(il); };
        LLAMA_LOG_INFO("%s: lm-prefill: bank read-ahead ring: %d x %.0f MiB pinned\n", __func__, bank_ring, (double) cap/1048576.0);
        if (S->ring_release) {
            LLAMA_LOG_WARN("%s: lm-prefill: ring release: on, the ring is freed after every pass\n", __func__);
        }
    }

    if (dense) {
        // a dense layer is streamed as a whole: its package (attention or recurrent block, FFN, norms) is either entirely on the device (native: no slot, no copy) or entirely in host memory
        for (int il = 0; il < S->n_layer; ++il) {
            size_t n_dev = 0, n_host = 0;
            for (const auto & m : ls.pkg_cache[(size_t) il].members) {
                if (m.src == nullptr || m.src->buffer == nullptr) {
                    continue;
                }
                (ggml_backend_buffer_is_host(m.src->buffer) ? n_host : n_dev)++;
            }
            if (n_dev > 0 && n_host > 0) {
                err = "layer " + std::to_string(il) + " has " + std::to_string(n_dev) + " weight tensors on the device and " + std::to_string(n_host) +
                      " in host memory: the layer-major pass streams a dense layer as a whole (place all of its tensors with one tensor override)";
                return false;
            }
            if (n_dev + n_host == 0) {
                err = "layer " + std::to_string(il) + " has no weight tensors";
                return false;
            }
            if (n_host == 0) {
                S->native[(size_t) il] = 1;
                native_list.push_back(il);
            } else {
                streamed_list.push_back(il);
            }
        }
        if (streamed_list.empty()) {
            err = "every layer is already on the device: there is nothing to stream";
            return false;
        }
    }
    if (!native_list.empty() && !ls.set_pp_cpu_layers(native_list)) {
        err = "layer streaming: " + ls.error_msg;
        return false;
    }
    if (p.n_slots >= 2 && !ls.set_pp_async_feed(1)) {
        err = "layer streaming: " + ls.error_msg;
        return false;
    }
    {
        // G22/G23 paced bank copies: a small copy of the compute stream (positions, KV indices) waits for every earlier command on the one copy engine, so an attention layer waits behind the whole
        // bank that is being copied for the next layer. Cutting the bank into pieces with at most `window` in flight lets it through.
        // default: on for the Flint pass (whose layers compute for less time than a bank takes to copy: 64 MiB pieces, window 2; 2 MiB pieces left a 20 us gap per piece on the copy engine, 13% of the crowded pass,
        // and the crowded 8.6k prefill rose from 3,698 (8 MiB) to 3,755 tok/s (64 MiB); 128 MiB is lower and 256 MiB collapses, FL-3), off for the Qwen models (unchanged).
        // Order: the parameter (--lm-prefill-copy-piece / --lm-prefill-copy-window), then LLAMA_LM_COPY_PIECE_MIB / LLAMA_LM_COPY_WINDOW, then the default. A piece of 0 turns the pacing off.
        const char * e_piece = getenv("LLAMA_LM_COPY_PIECE_MIB");
        const char * e_win   = getenv("LLAMA_LM_COPY_WINDOW");
        // Qwen4: 16 MiB pieces; with the card reuse the prefill was 43-76% faster than without either (2k to 24k tokens, 2026-12-07)
        const int piece_def  = (swa_moe || dsv41) ? 64 : (model.arch == LLM_ARCH_QWEN4EXP ? 16 : 0);
        const int piece_mib  = p.copy_piece_mib >= 0 ? p.copy_piece_mib : (e_piece != nullptr ? atoi(e_piece) : piece_def);
        const int window     = p.copy_window > 0 ? p.copy_window : (e_win != nullptr ? atoi(e_win) : 2);
        if (piece_mib > 0 && p.n_slots >= 2 && !ls.set_pp_copy_pacing(((size_t) piece_mib) << 20, window)) {
            err = "layer streaming: " + ls.error_msg;
            return false;
        }
    }
    // the banks are read straight from the host mapping: page-lock the streamed ones once (spans that the hybrid engine pinned already count as pinned)
    ls.exec_layers = streamed_list;
    int64_t reg_bytes = 0;
    double  reg_us    = 0.0;
    // V4.1: 123 GiB of banks cannot be page-locked in host memory (and the mapping would have to be resident first): the banks are copied from the pageable mapping (T-DV-06) until the
    // pass's own reader fills a pinned ring (T-DV-07)
    const bool reg_ok = (model.no_hybrid || dsv41 || laguna) ? true : ls.register_all_pkg_sources(reg_bytes, reg_us);   // H94: the follower registers each bank while it is staged (churn mode)
    ls.exec_layers.clear();
    if (!reg_ok) {
        err = "page-locking the expert banks failed: " + ls.error_msg;
        return false;
    }
    // the window is held only while a pass runs
    ls.lm_release_slots();
    sched_back.restore();       // T-DV-08j: the context's scheduler comes back once the window is gone

    LLAMA_LOG_INFO("%s: lm-prefill: %s: %zu streamed layers, %zu with their %s on the device, %d slots, chunks of %d tokens, segments of %d tokens, %s slab, from batches of %d tokens (%.1f MiB page-locked here, %.0f ms)\n",
                   __func__, dense ? "dense" : (flint ? "Flint MoE" : (laguna ? "Laguna MoE" : (dsv41 ? (dsv41_full ? "DeepSeek V4.1 (whole layers streamed)" : "DeepSeek V4.1") : "MoE"))), streamed_list.size(), native_list.size(), dense ? "weights" : "experts", p.n_slots, p.ubatch, p.segment, p.act_bf16 ? "bf16" : "f32", p.min_tokens, (double) reg_bytes/1048576.0, reg_us/1e3);

    lm_state = std::move(S);
    if (mem.attn != nullptr) {
        mem.attn->lm_set_affinity(true);
    }
    return true;
}

void llama_context::lm_prefill_disable() {
    if (lm_state == nullptr) {
        return;
    }
    if (lm_state->live) {
        lm_release();
    }
    synchronize();
    lm_state.reset();
    if (auto * attn = lm_mem_of(memory.get()).attn) {
        attn->lm_set_affinity(false);
    }
}

//
// C API
//

struct llama_lm_prefill_params llama_lm_prefill_default_params(void) {
    llama_lm_prefill_params p;
    p.n_slots    = 2;
    p.ubatch     = 2048;
    p.segment    = 16384;
    p.min_tokens = 1024;
    p.act_bf16   = 0;
    p.device     = 0;
    p.copy_piece_mib = -1;
    p.copy_window    = -1;
    p.mm_batches     = 0;
    p.free_main_sched = 0;
    return p;
}

bool llama_lm_prefill_enable(struct llama_context * ctx, const struct llama_lm_prefill_params * p, char * err, size_t err_len) {
    std::string e;
    bool ok = false;
    try {
        ok = ctx != nullptr && p != nullptr && ctx->lm_prefill_enable(*p, e);
    } catch (const std::exception & ex) {
        e = ex.what();
        ok = false;
    }
    if (!ok && err != nullptr && err_len > 0) {
        snprintf(err, err_len, "%s", e.c_str());
    }
    return ok;
}

void llama_lm_prefill_disable(struct llama_context * ctx) {
    if (ctx != nullptr) {
        ctx->lm_prefill_disable();
    }
}

bool llama_lm_prefill_active(const struct llama_context * ctx) {
    return ctx != nullptr && ctx->lm_prefill_is_enabled();
}

void llama_lm_prefill_snap_request(struct llama_context * ctx, const int32_t * cuts, int32_t n_cuts) {
    if (ctx != nullptr) {
        ctx->lm_snap_request(cuts, n_cuts);
    }
}

int32_t llama_lm_prefill_snap_count(const struct llama_context * ctx) {
    return ctx != nullptr ? ctx->lm_snap_count() : 0;
}

int32_t llama_lm_prefill_snap_cut(const struct llama_context * ctx, int32_t i) {
    return ctx != nullptr ? ctx->lm_snap_cut(i) : -1;
}

size_t llama_lm_prefill_snap_data(struct llama_context * ctx, int32_t i, uint8_t * dst, size_t size) {
    return ctx != nullptr ? ctx->lm_snap_data(i, dst, size) : 0;
}
bool llama_lm_prefill_snap_take(struct llama_context * ctx, int32_t i, std::vector<uint8_t> & out) {
    return ctx != nullptr && ctx->lm_snap_take(i, out);
}

bool llama_lm_prefill_arm(struct llama_context * ctx, llama_seq_id seq_id, int32_t n_tokens) {
    bool ok = false;
    try {
        ok = ctx != nullptr && ctx->lm_prearm(seq_id, n_tokens);
    } catch (const std::exception & ex) {
        LLAMA_LOG_ERROR("%s: lm-prefill: %s\n", __func__, ex.what());
        ok = false;
    }
    return ok;
}

void llama_lm_prefill_disarm(struct llama_context * ctx) {
    if (ctx != nullptr) {
        ctx->lm_disarm();
    }
}

bool llama_lm_prefill_armed(const struct llama_context * ctx) {
    return ctx != nullptr && ctx->lm_is_armed();
}

void llama_lm_prefill_expect_more(struct llama_context * ctx, int32_t n_tokens) {
    if (ctx != nullptr) {
        ctx->lm_expect_more(n_tokens);
    }
}

void llama_lm_prefill_next_tokens(struct llama_context * ctx, const llama_token * tokens, int32_t n_tokens) {
    if (ctx != nullptr) {
        ctx->lm_ple_hint(tokens, n_tokens, true);
    }
}

int64_t llama_lm_prefill_n_pass(const struct llama_context * ctx) {
    return ctx != nullptr ? ctx->lm_n_pass() : 0;
}

void llama_lm_prefill_set_progress(struct llama_context * ctx, llama_lm_prefill_progress_cb cb, void * user_data) {
    if (ctx != nullptr) {
        ctx->lm_set_progress(cb, user_data);
    }
}

#else // LLAMA_LAYER_STREAMING

struct llama_lm_prefill_params llama_lm_prefill_default_params(void) {
    llama_lm_prefill_params p = {};
    return p;
}

bool llama_lm_prefill_enable(struct llama_context *, const struct llama_lm_prefill_params *, char * err, size_t err_len) {
    if (err != nullptr && err_len > 0) {
        snprintf(err, err_len, "%s", "this build has no layer-streaming (CUDA) support");
    }
    return false;
}

void llama_lm_prefill_disable(struct llama_context *) {}

bool llama_lm_prefill_active(const struct llama_context *) {
    return false;
}

void llama_lm_prefill_snap_request(struct llama_context *, const int32_t *, int32_t) {}
int32_t llama_lm_prefill_snap_count(const struct llama_context *) { return 0; }
int32_t llama_lm_prefill_snap_cut(const struct llama_context *, int32_t) { return -1; }
size_t llama_lm_prefill_snap_data(struct llama_context *, int32_t, uint8_t *, size_t) { return 0; }
bool llama_lm_prefill_snap_take(struct llama_context *, int32_t, std::vector<uint8_t> &) { return false; }
bool llama_lm_prefill_arm(struct llama_context *, llama_seq_id, int32_t) { return false; }
void llama_lm_prefill_disarm(struct llama_context *) {}
bool llama_lm_prefill_armed(const struct llama_context *) { return false; }
void llama_lm_prefill_expect_more(struct llama_context *, int32_t) {}
void llama_lm_prefill_next_tokens(struct llama_context *, const llama_token *, int32_t) {}
int64_t llama_lm_prefill_n_pass(const struct llama_context *) { return 0; }
void llama_lm_prefill_set_progress(struct llama_context *, llama_lm_prefill_progress_cb, void *) {}
void llama_lm_prefill_follower_scope(bool) {}
bool llama_lm_prefill_set_peer(struct llama_context *, struct llama_context *, int32_t) { return false; }

#endif // LLAMA_LAYER_STREAMING
