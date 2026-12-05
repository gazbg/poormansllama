// Expert swap probe: can "one expert up, one expert down" overlap on this card?
//
// Today both directions use the copy engine, and a swap costs the SUM of the two copies (swap_bench.py, 2026-11-22: 0.60 ms each way, 1.21-1.33 ms per
// swap at 8.6 MB, pinned host memory). Question: if the DOWN copy is a copy KERNEL (compute engine) while the copy engine does the UP copy, do the two
// directions of the link run at the same time?
//
// Buffers are independent: spare VRAM slots receive the newcomers, victims are read from other slots, and host memory has separate source and spare regions.
// Each measurement issues a batch of B swaps (the engine's promotion batch), flushes the streams (cudaStreamQuery, because WDDM defers submission), and
// times first enqueue -> both streams idle. CUDA events give the start and end of each direction on a common clock. Every case is first run once into
// zeroed destinations and the copied bytes are verified.
//
// A second block repeats the main cases while a backlog of VRAM-reading kernels runs on a compute stream (a SYNTHETIC stand-in for decode work).
//
// Build: tools\swap-overlap-bench\build.bat. Run under the GPU mutex:
//   powershell -NoProfile -File tools\with-gpu-lock.ps1 -VerdictTag swap-overlap -Command "tools\swap-overlap-bench\swap-overlap-bench.exe"
//   swap-overlap-bench.exe [--n 64] [--batch 16] [--trials 15] [--latency 1] [--strategy 1]
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

using clk = std::chrono::steady_clock;

__global__ void k_copy(const uint4 * __restrict__ src, uint4 * __restrict__ dst, size_t n) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void k_load(const float4 * __restrict__ src, size_t n, float * out) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    float s = 0.0f;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float4 v = src[i];
        s += v.x + v.y + v.z + v.w;
    }
    if (s == 1.2345e38f) {
        out[0] = s;     // never true; keeps the reads
    }
}

enum How { NONE = 0, CE = 1, KERNEL = 2 };

struct Cfg {
    const char * name;
    How up, down;
    int gu, gd;             // blocks of the copy kernel (256 threads each)
    bool flush;
    bool same_stream;       // both directions on one stream, one after the other
    bool down_high_prio;
    bool load;              // compute backlog running at the same time
    int pend = 0;           // with load: a small device-to-host copy queued on the compute stream behind the backlog (as the logits copy of a decode step); 1 = queued before the swap copies, 2 = after them
};

struct Res {
    double wall_ms = 0, us = 0, ue = 0, ds = 0, de = 0, ls = 0, le = 0;
};

static const size_t MiB = 1024ull * 1024ull;
static const int    BLOCK = 256;
static const size_t LOAD_BYTES = 1024 * MiB;
static const int    LOAD_KERNELS = 96;
static const size_t LOAD_SLICE = 128 * MiB;

static int g_n = 64, g_b = 16, g_trials = 15;
static bool g_latency = false;

static char * g_h_up = nullptr, * g_h_dn = nullptr;             // pinned host: newcomers / spare room for victims
static char * g_hd_up = nullptr, * g_hd_dn = nullptr;           // their device pointers
static char * g_d_up = nullptr, * g_d_dn = nullptr;             // VRAM: spare slots / victims
static char * g_d_load = nullptr;
static float * g_d_out = nullptr;
static const size_t PEND_BYTES = 1024 * 1024;
static char * g_h_pend = nullptr;
static cudaStream_t g_base, g_sup, g_sdn, g_sdn_hi, g_scomp;
static cudaEvent_t ev_base, ev_us, ev_ue, ev_ds, ev_de, ev_ls, ev_le;

static uint32_t pat(uint32_t seed, size_t word) {
    return (uint32_t) (word * 2654435761u) ^ seed ^ (uint32_t) (word >> 32);
}

static void fill(char * p, size_t bytes, uint32_t seed) {
    uint32_t * w = (uint32_t *) p;
    for (size_t i = 0; i < bytes / 4; ++i) {
        w[i] = pat(seed, i);
    }
}

static bool check(const char * p, size_t byte_off, size_t bytes, uint32_t seed) {
    const uint32_t * w = (const uint32_t *) p;
    const size_t base = byte_off / 4;
    for (size_t i = 0; i < bytes / 4; ++i) {
        if (w[i] != pat(seed, base + i)) {
            return false;
        }
    }
    return true;
}

static void sync_all() {
    CK(cudaStreamSynchronize(g_scomp));
    CK(cudaStreamSynchronize(g_sup));
    CK(cudaStreamSynchronize(g_sdn));
    CK(cudaStreamSynchronize(g_sdn_hi));
    CK(cudaStreamSynchronize(g_base));
}

static void flush(cudaStream_t s) {
    const cudaError_t e = cudaStreamQuery(s);
    if (e != cudaSuccess && e != cudaErrorNotReady) {
        CK(e);
    }
}

static Res run_once(const Cfg & c, size_t eb, int first) {
    cudaStream_t su = g_sup;
    cudaStream_t sd = c.same_stream ? g_sup : (c.down_high_prio ? g_sdn_hi : g_sdn);
    sync_all();
    const auto t0 = clk::now();
    CK(cudaEventRecord(ev_base, g_base));
    auto queue_load = [&]() {
        if (!c.load) return;
        CK(cudaEventRecord(ev_ls, g_scomp));
        for (int j = 0; j < LOAD_KERNELS; ++j) {
            const size_t off = ((size_t) j * LOAD_SLICE) % LOAD_BYTES;
            k_load<<<656, BLOCK, 0, g_scomp>>>((const float4 *) (g_d_load + off), LOAD_SLICE / 16, g_d_out);
        }
        CK(cudaGetLastError());
        CK(cudaEventRecord(ev_le, g_scomp));
        if (c.pend) {
            CK(cudaMemcpyAsync(g_h_pend, g_d_load, PEND_BYTES, cudaMemcpyDeviceToHost, g_scomp));
            flush(g_scomp);
        }
    };
    if (c.pend != 2) queue_load();
    if (c.up != NONE) CK(cudaEventRecord(ev_us, su));
    if (c.down != NONE) CK(cudaEventRecord(ev_ds, sd));
    for (int i = 0; i < g_b; ++i) {
        const size_t o = (size_t) (first + i) * eb;
        if (c.down == CE) {
            CK(cudaMemcpyAsync(g_h_dn + o, g_d_dn + o, eb, cudaMemcpyDeviceToHost, sd));
        } else if (c.down == KERNEL) {
            k_copy<<<c.gd, BLOCK, 0, sd>>>((const uint4 *) (g_d_dn + o), (uint4 *) (g_hd_dn + o), eb / 16);
        }
        if (c.up == CE) {
            CK(cudaMemcpyAsync(g_d_up + o, g_h_up + o, eb, cudaMemcpyHostToDevice, su));
        } else if (c.up == KERNEL) {
            k_copy<<<c.gu, BLOCK, 0, su>>>((const uint4 *) (g_hd_up + o), (uint4 *) (g_d_up + o), eb / 16);
        }
    }
    CK(cudaGetLastError());
    if (c.up != NONE) CK(cudaEventRecord(ev_ue, su));
    if (c.down != NONE) CK(cudaEventRecord(ev_de, sd));
    if (c.flush) {
        if (c.load) flush(g_scomp);
        flush(sd);
        flush(su);
    }
    if (c.pend == 2) queue_load();
    sync_all();
    Res r;
    r.wall_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    auto at = [](cudaEvent_t e) { float ms = 0; CK(cudaEventElapsedTime(&ms, ev_base, e)); return (double) ms; };
    if (c.up != NONE) { r.us = at(ev_us); r.ue = at(ev_ue); }
    if (c.down != NONE) { r.ds = at(ev_ds); r.de = at(ev_de); }
    if (c.load) { r.ls = at(ev_ls); r.le = at(ev_le); }
    return r;
}

static bool verify(const Cfg & c, size_t eb) {
    const size_t bytes = (size_t) g_b * eb;
    memset(g_h_dn, 0, bytes);
    CK(cudaMemset(g_d_up, 0, bytes));
    CK(cudaDeviceSynchronize());
    run_once(c, eb, 0);
    bool ok = true;
    if (c.down != NONE) {
        ok = ok && check(g_h_dn, 0, bytes, 0x22222222u);
    }
    if (c.up != NONE) {
        std::vector<char> back(bytes);
        CK(cudaMemcpy(back.data(), g_d_up, bytes, cudaMemcpyDeviceToHost));
        ok = ok && check(back.data(), 0, bytes, 0x11111111u);
    }
    return ok;
}

static Res median_run(const Cfg & c, size_t eb) {
    std::vector<Res> v;
    const int windows = std::max(1, g_n / g_b);
    for (int t = 0; t < g_trials; ++t) {
        v.push_back(run_once(c, eb, (t % windows) * g_b));
    }
    std::sort(v.begin(), v.end(), [](const Res & a, const Res & b) { return a.wall_ms < b.wall_ms; });
    return v[v.size() / 2];
}

__global__ void k_nop(float * out) {
    if (threadIdx.x > 1000000u) {
        out[0] = 0.0f;
    }
}

// what the submitting thread pays for small steps right after it has queued and flushed a batch of down copies: wall time of one step
static void latency_block(size_t eb) {
    static const char * names[] = { "4 KiB h2d on per-thread stream + sync", "1 MiB h2d on per-thread stream + sync",
                                    "empty kernel on compute stream + sync", "sync of the idle compute stream", "4 KiB d2h on per-thread stream + sync" };
    printf("\n== step after a flushed down batch of %.1f MB (own stream): median wall ms without / with the batch; batch alone ends after ==\n", eb * (double) g_b / 1e6);
    for (int op = 0; op < 5; ++op) {
        double med[2];
        double batch_ms = 0;
        for (int with = 0; with < 2; ++with) {
            std::vector<double> v, bt;
            for (int t = 0; t < g_trials; ++t) {
                sync_all();
                CK(cudaStreamSynchronize(cudaStreamPerThread));
                const auto tb = clk::now();
                if (with) {
                    for (int i = 0; i < g_b; ++i) {
                        CK(cudaMemcpyAsync(g_h_dn + i * eb, g_d_dn + i * eb, eb, cudaMemcpyDeviceToHost, g_sdn));
                    }
                    flush(g_sdn);
                }
                const auto t0 = clk::now();
                if (op == 0 || op == 1) {
                    CK(cudaMemcpyAsync(g_d_up, g_h_pend, op == 0 ? 4096 : PEND_BYTES, cudaMemcpyHostToDevice, cudaStreamPerThread));
                    CK(cudaStreamSynchronize(cudaStreamPerThread));
                } else if (op == 2) {
                    k_nop<<<1, 64, 0, g_scomp>>>(g_d_out);
                    CK(cudaStreamSynchronize(g_scomp));
                } else if (op == 3) {
                    CK(cudaStreamSynchronize(g_scomp));
                } else {
                    CK(cudaMemcpyAsync(g_h_pend, g_d_load, 4096, cudaMemcpyDeviceToHost, cudaStreamPerThread));
                    CK(cudaStreamSynchronize(cudaStreamPerThread));
                }
                v.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
                CK(cudaStreamSynchronize(g_sdn));
                bt.push_back(std::chrono::duration<double, std::milli>(clk::now() - tb).count());
            }
            std::sort(v.begin(), v.end());
            std::sort(bt.begin(), bt.end());
            med[with] = v[v.size() / 2];
            if (with) batch_ms = bt[bt.size() / 2];
        }
        printf("  %-40s %7.3f / %7.3f ms; batch %7.3f ms\n", names[op], med[0], med[1], batch_ms);
        fflush(stdout);
    }
}

// the submit order of the engine's early down copy: down copies (own stream, flushed), then a decode step on the compute stream (kernels, then a small
// device-to-host copy), then, from the same thread after delay_ms, the up copies on a third stream. How the up copies learn that the downs are done varies
static void order_block(size_t eb) {
    static const char * names[] = { "up stream waits for the down event", "no wait", "host waits for the down event, then submits",
                                    "stream wait, no pending d2h", "no wait, no pending d2h" };
    const double delay_ms = 1.0;
    printf("\n== early down copies, batch %.1f MB per direction, up copies submitted %.1f ms later: ms after the first down copy was queued (median of %d) ==\n",
           eb * (double) g_b / 1e6, delay_ms, g_trials);
    cudaEvent_t ev_uw;
    CK(cudaEventCreate(&ev_uw));
    for (int v = 0; v < 5; ++v) {
        const bool pend = v < 3, swait = v == 0 || v == 3, hwait = v == 2;
        std::vector<std::vector<double>> r(5);
        for (int t = 0; t < g_trials; ++t) {
            sync_all();
            CK(cudaEventRecord(ev_base, g_base));
            const auto t0 = clk::now();
            CK(cudaEventRecord(ev_ds, g_sdn));
            for (int i = 0; i < g_b; ++i) {
                CK(cudaMemcpyAsync(g_h_dn + i * eb, g_d_dn + i * eb, eb, cudaMemcpyDeviceToHost, g_sdn));
            }
            CK(cudaEventRecord(ev_de, g_sdn));
            flush(g_sdn);
            CK(cudaEventRecord(ev_ls, g_scomp));
            for (int j = 0; j < LOAD_KERNELS / 2; ++j) {
                k_load<<<656, BLOCK, 0, g_scomp>>>((const float4 *) (g_d_load + ((size_t) j * LOAD_SLICE) % LOAD_BYTES), LOAD_SLICE / 16, g_d_out);
            }
            CK(cudaGetLastError());
            CK(cudaEventRecord(ev_le, g_scomp));
            if (pend) {
                CK(cudaMemcpyAsync(g_h_pend, g_d_load, PEND_BYTES, cudaMemcpyDeviceToHost, g_scomp));
            }
            flush(g_scomp);
            while (std::chrono::duration<double, std::milli>(clk::now() - t0).count() < delay_ms) {
            }
            if (hwait) {
                CK(cudaEventSynchronize(ev_de));
            }
            CK(cudaEventRecord(ev_uw, g_sup));
            if (swait) {
                CK(cudaStreamWaitEvent(g_sup, ev_de, 0));
            }
            CK(cudaEventRecord(ev_us, g_sup));
            for (int i = 0; i < g_b; ++i) {
                CK(cudaMemcpyAsync(g_d_up + i * eb, g_h_up + i * eb, eb, cudaMemcpyHostToDevice, g_sup));
            }
            CK(cudaEventRecord(ev_ue, g_sup));
            flush(g_sup);
            sync_all();
            const cudaEvent_t e[5] = { ev_de, ev_uw, ev_us, ev_ue, ev_le };
            for (int k = 0; k < 5; ++k) {
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, ev_ds, e[k]));
                r[k].push_back(ms);
            }
        }
        for (auto & x : r) {
            std::sort(x.begin(), x.end());
        }
        const int m = g_trials / 2;
        printf("  %-46s down end %7.3f | up stream starts %7.3f, copies %7.3f..%7.3f | kernels end %7.3f\n", names[v], r[0][m], r[1][m], r[2][m], r[3][m], r[4][m]);
        fflush(stdout);
    }
    CK(cudaEventDestroy(ev_uw));
}

static int g_bad = 0;

static void report(const Cfg & c, size_t eb) {
    const bool ok = verify(c, eb);
    if (!ok) ++g_bad;
    const Res r = median_run(c, eb);
    const int dirs = (c.up != NONE) + (c.down != NONE);
    const double moved = (double) eb * g_b * dirs;
    const double span = (c.up != NONE && c.down != NONE) ? std::max(r.ue, r.de) - std::min(r.us, r.ds)
                      : (c.up != NONE ? r.ue - r.us : r.de - r.ds);
    printf("  %-34s %s per-batch wall %7.3f ms | per %s %6.3f ms | events: span %7.3f ms, %5.1f GB/s", c.name, ok ? "ok " : "BAD", r.wall_ms,
           dirs == 2 ? "swap  " : "expert", span / g_b, span, moved / span / 1e6);
    if (c.up != NONE && c.down != NONE && !c.same_stream) {
        const double both = std::max(0.0, std::min(r.ue, r.de) - std::max(r.us, r.ds));
        const double shorter = std::min(r.ue - r.us, r.de - r.ds);
        printf(" | up %6.3f..%6.3f down %6.3f..%6.3f overlap %3.0f%%", r.us, r.ue, r.ds, r.de, shorter > 0 ? 100.0 * both / shorter : 0.0);
    }
    if (c.load) {
        printf(" | compute backlog %7.3f ms (%.3f..%.3f)", r.le - r.ls, r.ls, r.le);
    }
    printf("\n");
    fflush(stdout);
}

// Swap strategies (--strategy 1): how the up and down copies of a batch are ordered when free slots are scarce.
//   ALL_FREE  every swap has its own free slot on both sides; everything is queued at once
//   GROUPS    k free slots on each side: k swaps at a time, the next group writes into the slots the previous one freed;
//             the host waits for a group (host = true) or the streams wait for each other's events (host = false)
//   OWN_DOWN  no free card slot: all downs queued, each up goes into its victim's slot after that victim's down (host or stream wait)
//   ALL_DOWN  no free card slot: all downs, the host waits for the last one, all ups
//   ONE_QUEUE no free card slot: down, up, down, up ... on one stream
// "engine-like": after the first copies are queued, the compute backlog and a 1 MiB device-to-host copy behind it follow (decode step
// and logits copy); what the host drives itself is submitted after that.
enum Kind { NOSWAP, ALL_FREE, GROUPS, OWN_DOWN, ALL_DOWN, ONE_QUEUE };

struct Strat {
    const char * name;
    Kind kind;
    int  k;     // GROUPS: free slots per side
    bool host;  // GROUPS / OWN_DOWN: the host waits instead of the streams
};

struct SRes { double done = 0, kern = 0, logits = 0; };

static cudaEvent_t ev_pe;
static bool g_kern_first = false;   // engine-like B: the kernels are submitted before the logits copy is queued
static std::vector<cudaEvent_t> evs_u, evs_d;

static void load_after_first() {
    CK(cudaEventRecord(ev_ls, g_scomp));
    for (int j = 0; j < LOAD_KERNELS; ++j) {
        k_load<<<656, BLOCK, 0, g_scomp>>>((const float4 *) (g_d_load + ((size_t) j * LOAD_SLICE) % LOAD_BYTES), LOAD_SLICE / 16, g_d_out);
    }
    CK(cudaGetLastError());
    CK(cudaEventRecord(ev_le, g_scomp));
    if (g_kern_first) {
        flush(g_scomp);
    }
    CK(cudaMemcpyAsync(g_h_pend, g_d_load, PEND_BYTES, cudaMemcpyDeviceToHost, g_scomp));
    CK(cudaEventRecord(ev_pe, g_scomp));
    flush(g_scomp);
}

static void up_copy(void * dst, const void * src, size_t eb) { CK(cudaMemcpyAsync(dst, src, eb, cudaMemcpyHostToDevice, g_sup)); }
static void dn_copy(void * dst, const void * src, size_t eb, cudaStream_t s) { CK(cudaMemcpyAsync(dst, src, eb, cudaMemcpyDeviceToHost, s)); }

static SRes run_strategy(const Strat & st, size_t eb, bool engine) {
    sync_all();
    CK(cudaEventRecord(ev_base, g_base));
    CK(cudaStreamSynchronize(g_base));  // submitted now: an unflushed start event reaches the card after the copies (WDDM)
    auto V =[&](int i) { return g_d_dn + (size_t) i * eb; };   // victim slot on the card
    auto S = [&](int i) { return g_d_up + (size_t) i * eb; };   // free slot on the card
    auto N = [&](int i) { return g_h_up + (size_t) i * eb; };   // newcomer in host memory
    auto R = [&](int i) { return g_h_dn + (size_t) i * eb; };   // free slot in host memory
    bool loaded = !engine;
    auto load_once = [&]() { if (!loaded) { load_after_first(); loaded = true; } };

    if (st.kind == NOSWAP) {
        load_once();
    } else if (st.kind == ALL_FREE) {
        for (int i = 0; i < g_b; ++i) {
            dn_copy(R(i), V(i), eb, g_sdn);
            up_copy(S(i), N(i), eb);
        }
        CK(cudaEventRecord(ev_ue, g_sup));
        CK(cudaEventRecord(ev_de, g_sdn));
        flush(g_sdn);
        flush(g_sup);
        load_once();
    } else if (st.kind == GROUPS) {
        const int steps = (g_b + st.k - 1) / st.k;
        for (int j = 0; j < steps; ++j) {
            if (j > 0 && !st.host) {
                CK(cudaStreamWaitEvent(g_sdn, evs_u[j - 1], 0));
                CK(cudaStreamWaitEvent(g_sup, evs_d[j - 1], 0));
            }
            for (int i = j * st.k; i < std::min(g_b, (j + 1) * st.k); ++i) {
                dn_copy(j == 0 ? R(i) : N(i - st.k), V(i), eb, g_sdn);
                up_copy(j == 0 ? S(i) : V(i - st.k), N(i), eb);
            }
            CK(cudaEventRecord(evs_d[j], g_sdn));
            CK(cudaEventRecord(evs_u[j], g_sup));
            if (st.host) {
                flush(g_sdn);
                flush(g_sup);
                load_once();
                CK(cudaEventSynchronize(evs_d[j]));
                CK(cudaEventSynchronize(evs_u[j]));
            }
        }
        CK(cudaEventRecord(ev_ue, g_sup));
        CK(cudaEventRecord(ev_de, g_sdn));
        flush(g_sdn);
        flush(g_sup);
        load_once();
    } else if (st.kind == OWN_DOWN || st.kind == ALL_DOWN) {
        for (int i = 0; i < g_b; ++i) {
            dn_copy(R(i), V(i), eb, g_sdn);
            CK(cudaEventRecord(evs_d[i], g_sdn));
        }
        CK(cudaEventRecord(ev_de, g_sdn));
        flush(g_sdn);
        if (st.kind == ALL_DOWN || st.host) {
            load_once();
            if (st.kind == ALL_DOWN) {
                CK(cudaEventSynchronize(evs_d[g_b - 1]));
            }
            for (int i = 0; i < g_b; ++i) {
                if (st.kind == OWN_DOWN) {
                    CK(cudaEventSynchronize(evs_d[i]));
                }
                up_copy(V(i), N(i), eb);
                if (st.kind == OWN_DOWN) {
                    flush(g_sup);
                }
            }
        } else {
            for (int i = 0; i < g_b; ++i) {
                CK(cudaStreamWaitEvent(g_sup, evs_d[i], 0));
                up_copy(V(i), N(i), eb);
            }
        }
        CK(cudaEventRecord(ev_ue, g_sup));
        flush(g_sup);
        load_once();
    } else { // ONE_QUEUE
        for (int i = 0; i < g_b; ++i) {
            dn_copy(R(i), V(i), eb, g_sup);
            up_copy(V(i), N(i), eb);
        }
        CK(cudaEventRecord(ev_ue, g_sup));
        CK(cudaEventRecord(ev_de, g_sup));
        flush(g_sup);
        load_once();
    }
    sync_all();
    auto at = [](cudaEvent_t e) { float ms = 0; CK(cudaEventElapsedTime(&ms, ev_base, e)); return (double) ms; };
    SRes r;
    if (st.kind != NOSWAP) {
        r.done = std::max(at(ev_ue), at(ev_de));
    }
    if (engine) {
        r.kern = at(ev_le);
        r.logits = at(ev_pe);
    }
    return r;
}

// one run into fresh buffers, then both destinations byte for byte: the newcomer on the card, the victim in host memory
static bool verify_strategy(const Strat & st, size_t eb, bool engine) {
    const size_t bytes = (size_t) g_b * eb;
    fill(g_h_up, bytes, 0x22222222u);
    CK(cudaMemcpy(g_d_dn, g_h_up, bytes, cudaMemcpyHostToDevice));
    fill(g_h_up, bytes, 0x11111111u);
    memset(g_h_dn, 0, bytes);
    CK(cudaMemset(g_d_up, 0, bytes));
    CK(cudaDeviceSynchronize());
    run_strategy(st, eb, engine);
    if (st.kind == NOSWAP) {
        return true;
    }
    std::vector<char> up(bytes), dn(bytes);
    CK(cudaMemcpy(up.data(), g_d_up, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dn.data(), g_d_dn, bytes, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int i = 0; i < g_b; ++i) {
        const size_t o = (size_t) i * eb;
        const char * card;
        const char * host;
        if (st.kind == ALL_FREE) {
            card = up.data() + o;
            host = g_h_dn + o;
        } else if (st.kind == GROUPS) {
            card = i < st.k ? up.data() + o : dn.data() + (size_t) (i - st.k) * eb;
            host = i < st.k ? g_h_dn + o : g_h_up + (size_t) (i - st.k) * eb;
        } else {
            card = dn.data() + o;
            host = g_h_dn + o;
        }
        ok = ok && check(card, o, eb, 0x11111111u) && check(host, o, eb, 0x22222222u);
    }
    return ok;
}

static void strategy_block() {
    CK(cudaEventCreate(&ev_pe));
    evs_u.resize(g_b);
    evs_d.resize(g_b);
    for (int i = 0; i < g_b; ++i) {
        CK(cudaEventCreate(&evs_u[i]));
        CK(cudaEventCreate(&evs_d[i]));
    }
    const Strat list[] = {
        { "no swap copies",                             NOSWAP,    0, false },
        { "free slots for all, queued at once",         ALL_FREE,  0, false },
        { "pairs: 1 free slot a side, host waits",      GROUPS,    1, true  },
        { "pairs: 1 free slot a side, stream waits",    GROUPS,    1, false },
        { "2 free slots a side, host waits",            GROUPS,    2, true  },
        { "2 free slots a side, stream waits",          GROUPS,    2, false },
        { "4 free slots a side, host waits",            GROUPS,    4, true  },
        { "4 free slots a side, stream waits",          GROUPS,    4, false },
        { "8 free slots a side, host waits",            GROUPS,    8, true  },
        { "8 free slots a side, stream waits",          GROUPS,    8, false },
        { "no free card slot: up after own down, host",   OWN_DOWN,  0, true  },
        { "no free card slot: up after own down, stream", OWN_DOWN,  0, false },
        { "no free card slot: all downs, then all ups",   ALL_DOWN,  0, true  },
        { "no free card slot: one queue, down up down",   ONE_QUEUE, 0, false },
    };
    const size_t sizes[] = { 2162688, 6291456, 8601600 };
    for (size_t eb : sizes) {
        for (int engine = 0; engine < 3; ++engine) {
            g_kern_first = engine == 2;
            printf("\n== strategies, expert %.2f MB, batch of %d swaps, %s ==\n", eb / 1e6, g_b, engine == 2 ? "engine-like B (kernels submitted first)" : engine ? "engine-like A (one submission)" : "quiet");
            double base_logits = 0, base_end = 0, best = 0;
            for (const Strat & st : list) {
                if (!engine && st.kind == NOSWAP) {
                    continue;
                }
                const bool ok = verify_strategy(st, eb, engine != 0);
                if (!ok) {
                    ++g_bad;
                }
                std::vector<double> done, kern, lg;
                for (int t = 0; t < g_trials; ++t) {
                    const SRes r = run_strategy(st, eb, engine != 0);
                    done.push_back(r.done);
                    kern.push_back(r.kern);
                    lg.push_back(r.logits - r.kern);
                }
                std::sort(done.begin(), done.end());
                std::sort(kern.begin(), kern.end());
                std::sort(lg.begin(), lg.end());
                const int m = g_trials / 2;
                if (st.kind == NOSWAP) {
                    base_logits = lg[m];
                    base_end = kern[m] + lg[m];
                }
                if (st.kind == ALL_FREE) {
                    best = done[m];
                }
                printf("  %-46s %s batch %8.3f ms (%5.2f x, min %7.3f max %7.3f)", st.name, ok ? "ok " : "BAD", done[m], best > 0 ? done[m] / best : 0.0, done[0], done.back());
                if (engine) {
                    printf(" | compute ends %7.3f, logits copy ends %6.3f ms after it (%+.3f), %+7.3f ms later than with no swap", kern[m], lg[m], lg[m] - base_logits, kern[m] + lg[m] - base_end);
                }
                printf("\n");
                fflush(stdout);
            }
        }
    }
}

static int g_strategy = 0;

int main(int argc, char ** argv) {
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--n")) g_n = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--batch")) g_b = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--trials")) g_trials = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--latency")) g_latency = atoi(argv[i + 1]) != 0;
        else if (!strcmp(argv[i], "--strategy")) g_strategy = atoi(argv[i + 1]);
        else { fprintf(stderr, "unknown flag %s\n", argv[i]); return 2; }
    }
    if (g_b < 1 || g_n < g_b || g_trials < 1) { fprintf(stderr, "bad arguments\n"); return 2; }

    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    int engines = 0;
    CK(cudaDeviceGetAttribute(&engines, cudaDevAttrAsyncEngineCount, 0));
    printf("device: %s, %d SMs, asyncEngineCount %d; pool %d experts, batch %d swaps, %d trials (median), pinned host memory\n",
           p.name, p.multiProcessorCount, engines, g_n, g_b, g_trials);

    // sizes in bytes: V4.1 expert (8.6 MB, as in swap_bench.py), about a Laguna expert (5 MiB), a Qwen3.6-35B Q5_K expert (2.0625 MiB)
    const size_t sizes[] = { 8601600, 5 * MiB, 2162688 };
    const size_t max_eb = 8601600;
    const size_t pool = max_eb * (size_t) g_n;

    CK(cudaHostAlloc(&g_h_up, pool, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&g_h_dn, pool, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostGetDevicePointer(&g_hd_up, g_h_up, 0));
    CK(cudaHostGetDevicePointer(&g_hd_dn, g_h_dn, 0));
    CK(cudaMalloc(&g_d_up, pool));
    CK(cudaMalloc(&g_d_dn, pool));
    CK(cudaMalloc(&g_d_load, LOAD_BYTES));
    CK(cudaMalloc(&g_d_out, 16));
    CK(cudaHostAlloc(&g_h_pend, PEND_BYTES, cudaHostAllocPortable));
    CK(cudaMemset(g_d_load, 0, LOAD_BYTES));

    CK(cudaStreamCreateWithFlags(&g_base, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&g_sup, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&g_sdn, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&g_scomp, cudaStreamNonBlocking));
    int prio_lo = 0, prio_hi = 0;
    CK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    CK(cudaStreamCreateWithPriority(&g_sdn_hi, cudaStreamNonBlocking, prio_hi));
    for (cudaEvent_t * e : { &ev_base, &ev_us, &ev_ue, &ev_ds, &ev_de, &ev_ls, &ev_le }) {
        CK(cudaEventCreate(e));
    }

    // victims' pattern lives in VRAM, newcomers' pattern in host memory
    fill(g_h_up, pool, 0x22222222u);
    CK(cudaMemcpy(g_d_dn, g_h_up, pool, cudaMemcpyHostToDevice));
    fill(g_h_up, pool, 0x11111111u);

    if (g_strategy) {
        strategy_block();
        printf("\nverification failures: %d\n", g_bad);
        return g_bad ? 1 : 0;
    }
    if (g_latency) {
        order_block(2162688);
        latency_block(2162688);
        return 0;
    }
    for (size_t eb : sizes) {
        // patterns are indexed from the pool start, so every size verifies against the same fill
        printf("\n== expert %.3f MB (%zu bytes), batch %.1f MB per direction ==\n", eb / 1e6, eb, eb * (double) g_b / 1e6);
        report({ "up, copy engine",                 CE, NONE, 0, 0, true, false, false, false }, eb);
        report({ "down, copy engine",               NONE, CE, 0, 0, true, false, false, false }, eb);
        const int gd_sweep[] = { 1, 2, 4, 8, 16, 32, 82 };
        static char names[64][48];
        int k = 0;
        for (int g : gd_sweep) {
            snprintf(names[k], sizeof(names[k]), "down, kernel %d blocks", g);
            report({ names[k++], NONE, KERNEL, 0, g, true, false, false, false }, eb);
        }
        for (int g : { 8, 32, 82 }) {
            snprintf(names[k], sizeof(names[k]), "up, kernel %d blocks", g);
            report({ names[k++], KERNEL, NONE, g, 0, true, false, false, false }, eb);
        }
        report({ "swap: one stream, copy engine",   CE, CE, 0, 0, true, true, false, false }, eb);
        report({ "swap: CE up + CE down, no flush", CE, CE, 0, 0, false, false, false, false }, eb);
        report({ "swap: CE up + CE down",           CE, CE, 0, 0, true, false, false, false }, eb);
        for (int g : { 2, 4, 8, 16, 32 }) {
            snprintf(names[k], sizeof(names[k]), "swap: CE up + kernel down %d", g);
            report({ names[k++], CE, KERNEL, 0, g, true, false, false, false }, eb);
        }
        report({ "swap: kernel up 32 + CE down",    KERNEL, CE, 32, 0, true, false, false, false }, eb);
        report({ "swap: kernel up 32 + kernel down 8", KERNEL, KERNEL, 32, 8, true, false, false, false }, eb);

        printf("  -- with a synthetic compute backlog (%d kernels, each reading %zu MiB of VRAM on all SMs) --\n", LOAD_KERNELS, LOAD_SLICE / MiB);
        report({ "backlog + up, copy engine",          CE, NONE, 0, 0, true, false, false, true }, eb);
        report({ "backlog + down, copy engine",        NONE, CE, 0, 0, true, false, false, true }, eb);
        report({ "backlog + swap: one stream CE",      CE, CE, 0, 0, true, true, false, true }, eb);
        report({ "backlog + swap: CE up + CE down",    CE, CE, 0, 0, true, false, false, true }, eb);
        report({ "backlog + swap: CE+CE, no flush",    CE, CE, 0, 0, false, false, false, true }, eb);
        report({ "backlog + swap: CE up + kernel 4",   CE, KERNEL, 0, 4, true, false, false, true }, eb);
        report({ "backlog + swap: CE up + kernel 8",   CE, KERNEL, 0, 8, true, false, false, true }, eb);
        report({ "backlog + swap: CE up + kernel 8 hi", CE, KERNEL, 0, 8, true, false, true, true }, eb);
        printf("  -- the same with a 1 MiB device-to-host copy pending on the compute stream --\n");
        report({ "pending d2h, then up, CE",            CE, NONE, 0, 0, true, false, false, true, 1 }, eb);
        report({ "pending d2h, then down, CE",          NONE, CE, 0, 0, true, false, false, true, 1 }, eb);
        report({ "pending d2h, then swap: CE + CE",     CE, CE, 0, 0, true, false, false, true, 1 }, eb);
        report({ "swap: CE + CE first, then pending d2h", CE, CE, 0, 0, true, false, false, true, 2 }, eb);
    }

    // the compute backlog alone
    {
        std::vector<double> v;
        for (int t = 0; t < g_trials; ++t) {
            sync_all();
            CK(cudaEventRecord(ev_base, g_base));
            CK(cudaEventRecord(ev_ls, g_scomp));
            for (int j = 0; j < LOAD_KERNELS; ++j) {
                const size_t off = ((size_t) j * LOAD_SLICE) % LOAD_BYTES;
                k_load<<<656, BLOCK, 0, g_scomp>>>((const float4 *) (g_d_load + off), LOAD_SLICE / 16, g_d_out);
            }
            CK(cudaGetLastError());
            CK(cudaEventRecord(ev_le, g_scomp));
            sync_all();
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, ev_ls, ev_le));
            v.push_back(ms);
        }
        std::sort(v.begin(), v.end());
        printf("\ncompute backlog alone: %.3f ms (median), %.0f GB/s of VRAM reads\n", v[v.size() / 2], (double) LOAD_KERNELS * LOAD_SLICE / v[v.size() / 2] / 1e6);
    }

    printf("verification failures: %d\n", g_bad);
    return g_bad ? 1 : 0;
}
