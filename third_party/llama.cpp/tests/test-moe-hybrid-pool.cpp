// Unit test of the expert-pool buffer of --hybrid-moe-pool (ggml-cuda.cu, docs/plans/unified-expert-pool-plan.md): a device buffer whose address range is reserved and whose memory is
// mapped and unmapped in handles.
//
// Also checked: MUL_MAT_ID over a pool window read in place through an expert remap is bit-identical to the same graph over a plain full bank.
//
// Checked: map and unmap return device memory; host copies, device-to-device copies and a MUL_MAT_ID kernel read across a handle border give the same bytes as a normal buffer / the
// CPU backend; a cleared range reads zero; unmapping the upper handles keeps the lower ones, and mapping them again gives a usable range.
//
// Needs a CUDA device with virtual memory management; without a CUDA device it prints SKIP and returns 0. It initializes CUDA, so run it under tools/with-gpu-lock.ps1.
//
//   test-moe-hybrid-pool
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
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
bool ggml_backend_cuda_set_expert_remap(const ggml_tensor * bank, const int32_t * map);
#ifdef _WIN32
__declspec(dllimport)
#endif
void ggml_backend_cuda_clear_expert_remap();
#ifdef _WIN32
__declspec(dllimport)
#endif
void ggml_backend_cuda_write_expert_remap(ggml_backend_t backend, int stream_no, int32_t * dst, const int32_t * values, int n);
}

static int n_checks   = 0;
static int n_failures = 0;

#define CHECK(cond, ...)                                     \
    do {                                                     \
        ++n_checks;                                          \
        if (!(cond)) {                                       \
            ++n_failures;                                    \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                        \
            std::printf("\n");                               \
        }                                                    \
    } while (0)

static const size_t MiB    = 1024*1024;
static const size_t HANDLE = 32*MiB;
static const int    K      = 256;   // contraction length of the bank rows
static const int    N_ROWS = 64;    // output rows of one unit
static const int    N_USED = 8;

static size_t free_mem(ggml_backend_t backend) {
    size_t f = 0, t = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend), &f, &t);
    return f;
}

static std::vector<uint8_t> pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < n; ++i) {
        v[i] = (uint8_t) rng();
    }
    return v;
}

// A layer-major pass window read in place: a window bank at unit 0 of a pool holds the experts that are not resident; the resident ones are held in cache units above it and their window
// slices hold garbage; the expert remap says where each expert is read. MUL_MAT_ID (alone, and as the fused gate / up GLU) must give bit for bit what the same graph gives over a plain
// full bank, for token counts that take the per-token kernel (mmvq) and the batched one (mmq), with a broadcast and with a per-expert activation. A remap with two entries swapped must
// be noticed.
static const int E_WIN   = 64;      // experts of the window bank
static const int E_CACHE = 48;      // cache units above the window
static const int R_ROWS  = 256;

struct inplace_bank_t {
    ggml_backend_buffer_t pool = nullptr;
    ggml_backend_buffer_t ref  = nullptr;
    ggml_context *        ctx  = nullptr;
    ggml_tensor *         all  = nullptr;     // window and cache units, for the host writes
    ggml_tensor *         win  = nullptr;     // the window bank: [K, R_ROWS, E_WIN] at the base of the pool
    ggml_tensor *         full = nullptr;     // the plain bank
};

static bool make_inplace_bank(ggml_backend_t backend, ggml_type type, const std::vector<int> & cache_unit, uint32_t seed, inplace_bank_t & b) {
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    const size_t unit  = ggml_row_size(type, K)*R_ROWS;
    const size_t bytes = (size_t) (E_WIN + E_CACHE)*unit;
    b.pool = ggml_backend_cuda_pool_buffer_new(buft, bytes + 2*HANDLE, HANDLE);
    if (b.pool == nullptr || !ggml_backend_cuda_pool_buffer_commit(b.pool, 0, bytes)) {
        return false;
    }
    ggml_init_params ip = { ggml_tensor_overhead()*4, nullptr, true };
    b.ctx  = ggml_init(ip);
    b.all  = ggml_new_tensor_3d(b.ctx, type, K, R_ROWS, E_WIN + E_CACHE);
    b.win  = ggml_new_tensor_3d(b.ctx, type, K, R_ROWS, E_WIN);
    b.full = ggml_new_tensor_3d(b.ctx, type, K, R_ROWS, E_WIN);
    if (ggml_backend_tensor_alloc(b.pool, b.all, ggml_backend_buffer_get_base(b.pool)) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(b.pool, b.win, ggml_backend_buffer_get_base(b.pool)) != GGML_STATUS_SUCCESS) {
        return false;
    }
    b.ref = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, b.full));   // the device pads quantized rows
    if (b.ref == nullptr || ggml_backend_tensor_alloc(b.ref, b.full, ggml_backend_buffer_get_base(b.ref)) != GGML_STATUS_SUCCESS) {
        return false;
    }
    std::vector<uint8_t> q((size_t) E_WIN*unit);
    {
        std::vector<float> f((size_t) K*R_ROWS);
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        const ggml_type_traits * tt = ggml_get_type_traits(type);
        for (int e = 0; e < E_WIN; ++e) {
            for (auto & v : f) {
                v = nd(rng);
            }
            for (int r = 0; r < R_ROWS; ++r) {
                tt->from_float_ref(f.data() + (size_t) r*K, q.data() + (size_t) e*unit + (size_t) r*ggml_row_size(type, K), K);
            }
        }
    }
    const std::vector<uint8_t> garbage = pattern(unit, seed + 1000);    // what the window slice of a resident expert holds
    ggml_backend_tensor_set(b.full, q.data(), 0, q.size());
    for (int e = 0; e < E_WIN; ++e) {
        const bool resident = cache_unit[(size_t) e] >= 0;
        ggml_backend_tensor_set(b.all, resident ? garbage.data() : q.data() + (size_t) e*unit, (size_t) e*unit, unit);
        if (resident) {
            ggml_backend_tensor_set(b.all, q.data() + (size_t) e*unit, (size_t) cache_unit[(size_t) e]*unit, unit);
        }
    }
    return true;
}

static void free_inplace_bank(inplace_bank_t & b) {
    if (b.ref != nullptr) {
        ggml_backend_buffer_free(b.ref);
    }
    if (b.pool != nullptr) {
        ggml_backend_buffer_free(b.pool);
    }
    if (b.ctx != nullptr) {
        ggml_free(b.ctx);
    }
    b = inplace_bank_t();
}

// MUL_MAT_ID over `up`; with `gate`, the pair under a split GLU (the CUDA backend fuses it)
static std::vector<float> run_expert(ggml_backend_t backend, ggml_tensor * gate, ggml_tensor * up, const std::vector<float> & x, const std::vector<int32_t> & ids, int ne1, int T) {
    ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead_custom(16, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * X   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne1, T);
    ggml_tensor * IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, T);
    ggml_tensor * Y   = ggml_mul_mat_id(ctx, up, X, IDS);
    if (gate != nullptr) {
        ggml_tensor * G = ggml_mul_mat_id(ctx, gate, X, IDS);
        Y = ggml_swiglu_split(ctx, Y, G);
    }
    ggml_set_output(Y);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(gf, Y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(X, x.data(), 0, x.size()*sizeof(float));
    ggml_backend_tensor_set(IDS, ids.data(), 0, ids.size()*sizeof(int32_t));
    std::vector<float> out;
    if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
        out.resize(ggml_nelements(Y));
        ggml_backend_tensor_get(Y, out.data(), 0, ggml_nbytes(Y));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static void check_inplace(ggml_backend_t backend) {
    std::mt19937 rng(99);
    // half of the experts are resident, in shuffled cache units above the window
    std::vector<int> cache_unit((size_t) E_WIN, -1);
    {
        std::vector<int> es((size_t) E_WIN), us((size_t) E_CACHE);
        for (int i = 0; i < E_WIN; ++i) {
            es[(size_t) i] = i;
        }
        for (int i = 0; i < E_CACHE; ++i) {
            us[(size_t) i] = E_WIN + i;
        }
        std::shuffle(es.begin(), es.end(), rng);
        std::shuffle(us.begin(), us.end(), rng);
        for (int i = 0; i < E_WIN/2; ++i) {
            cache_unit[(size_t) es[(size_t) i]] = us[(size_t) i];
        }
    }
    std::vector<int32_t> remap((size_t) E_WIN);
    for (int e = 0; e < E_WIN; ++e) {
        remap[(size_t) e] = cache_unit[(size_t) e] >= 0 ? cache_unit[(size_t) e] : e;
    }
    std::vector<int32_t> wrong = remap;     // two resident experts swapped
    {
        int a = -1;
        for (int e = 0; e < E_WIN; ++e) {
            if (cache_unit[(size_t) e] < 0) {
                continue;
            }
            if (a < 0) {
                a = e;
                continue;
            }
            std::swap(wrong[(size_t) a], wrong[(size_t) e]);
            break;
        }
    }
    ggml_backend_buffer_t rbuf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), 2*E_WIN*sizeof(int32_t));
    CHECK(rbuf != nullptr, "cannot allocate the remap");
    if (rbuf == nullptr) {
        return;
    }
    int32_t * dremap = (int32_t *) ggml_backend_buffer_get_base(rbuf);
    int32_t * dwrong = dremap + E_WIN;
    ggml_backend_cuda_write_expert_remap(backend, 0, dremap, remap.data(), E_WIN);
    ggml_backend_cuda_write_expert_remap(backend, 0, dwrong, wrong.data(), E_WIN);
    ggml_backend_synchronize(backend);

    const ggml_type types[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 };
    const int widths[] = { 1, 4, 8, 16, 64, 700 };
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (ggml_type type : types) {
        inplace_bank_t up, gate;
        const bool made = make_inplace_bank(backend, type, cache_unit, 21, up) && make_inplace_bank(backend, type, cache_unit, 22, gate);
        CHECK(made, "%s: cannot build the banks", ggml_type_name(type));
        if (!made) {
            free_inplace_bank(up);
            free_inplace_bank(gate);
            continue;
        }
        int n_cases = 0, n_equal = 0, n_noticed = 0;
        for (int T : widths) {
            for (int variant = 0; variant < 3; ++variant) {     // 0: broadcast activation, 1: one activation per used expert, 2: gate / up under a split GLU
                const int ne1 = variant == 1 ? N_USED : 1;
                std::vector<float> x((size_t) K*ne1*T);
                for (auto & v : x) {
                    v = nd(rng);
                }
                std::vector<int32_t> ids((size_t) N_USED*T);
                std::vector<int32_t> es((size_t) E_WIN);
                for (int i = 0; i < E_WIN; ++i) {
                    es[(size_t) i] = i;
                }
                for (int t = 0; t < T; ++t) {
                    std::shuffle(es.begin(), es.end(), rng);
                    std::copy(es.begin(), es.begin() + N_USED, ids.begin() + (size_t) t*N_USED);
                }
                ggml_backend_cuda_clear_expert_remap();
                const std::vector<float> ref = run_expert(backend, variant == 2 ? gate.full : nullptr, up.full, x, ids, ne1, T);
                CHECK(ggml_backend_cuda_set_expert_remap(up.win, dremap) && ggml_backend_cuda_set_expert_remap(gate.win, dremap), "%s: the banks cannot be registered", ggml_type_name(type));
                const std::vector<float> got = run_expert(backend, variant == 2 ? gate.win : nullptr, up.win, x, ids, ne1, T);
                CHECK(ggml_backend_cuda_set_expert_remap(up.win, dwrong) && ggml_backend_cuda_set_expert_remap(gate.win, dwrong), "%s: the banks cannot be registered", ggml_type_name(type));
                const std::vector<float> bad = run_expert(backend, variant == 2 ? gate.win : nullptr, up.win, x, ids, ne1, T);
                ggml_backend_cuda_clear_expert_remap();
                const bool equal  = !ref.empty() && ref.size() == got.size() && std::memcmp(ref.data(), got.data(), ref.size()*sizeof(float)) == 0;
                const bool differ = !bad.empty() && bad.size() == ref.size() && std::memcmp(ref.data(), bad.data(), ref.size()*sizeof(float)) != 0;
                CHECK(equal, "%s T=%d variant %d: the window read in place differs from the full bank", ggml_type_name(type), T, variant);
                n_cases++;
                n_equal += equal;
                n_noticed += differ;
            }
        }
        // a swapped pair changes the result when a token routes to one of the two: certain at the wide token counts, not at the narrow ones
        CHECK(n_noticed >= n_cases/2, "%s: a wrong remap was noticed in only %d of %d cases", ggml_type_name(type), n_noticed, n_cases);
        std::printf("in place %-5s: %d of %d cases bit-identical to the full bank, wrong remap noticed in %d\n", ggml_type_name(type), n_equal, n_cases, n_noticed);
        free_inplace_bank(up);
        free_inplace_bank(gate);
    }
    ggml_backend_buffer_free(rbuf);
}

int main() {
    if (ggml_backend_cuda_get_device_count() < 1) {
        std::printf("SKIP: no CUDA device\n");
        return 0;
    }
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    ggml_backend_t cpu     = ggml_backend_cpu_init();
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);

    // the expert bank [K, N_ROWS, n_unit] of a quantized type in a pool that spans several handles
    const ggml_type type      = GGML_TYPE_Q4_0;
    const size_t    unit      = ggml_row_size(type, K)*N_ROWS;
    const int       n_unit    = (int) (3*HANDLE/unit);          // ends inside the third handle
    const int       border    = (int) (HANDLE/unit);            // this unit straddles the first handle border
    const size_t    reserved  = 8*HANDLE;

    ggml_backend_buffer_t pool = ggml_backend_cuda_pool_buffer_new(buft, reserved, HANDLE);
    CHECK(pool != nullptr, "cannot reserve a pool");
    if (pool == nullptr) {
        return 1;
    }
    CHECK(ggml_backend_cuda_pool_buffer_committed(pool) == 0, "a new pool has memory mapped");

    ggml_init_params ip = { ggml_tensor_overhead()*4, nullptr, true };
    ggml_context * pctx = ggml_init(ip);
    ggml_tensor *  W    = ggml_new_tensor_3d(pctx, type, K, N_ROWS, n_unit);
    CHECK(W->nb[2] == unit, "unit size %zu, expected %zu", (size_t) W->nb[2], unit);
    CHECK(ggml_backend_tensor_alloc(pool, W, ggml_backend_buffer_get_base(pool)) == GGML_STATUS_SUCCESS, "cannot place the tensor");

    const size_t f0 = free_mem(backend);
    CHECK(ggml_backend_cuda_pool_buffer_commit(pool, 0, ggml_nbytes(W)), "commit failed");
    const size_t f1 = free_mem(backend);
    const size_t committed = ggml_backend_cuda_pool_buffer_committed(pool);
    CHECK(committed == ((ggml_nbytes(W) + HANDLE - 1)/HANDLE)*HANDLE, "committed %zu MiB", committed/MiB);
    std::printf("committed %zu MiB: free memory %zu -> %zu MiB\n", committed/MiB, f0/MiB, f1/MiB);

    // a cleared range reads zero
    CHECK(ggml_backend_cuda_pool_buffer_clear(pool, 0, committed), "clear failed");
    {
        std::vector<uint8_t> back(2*MiB);
        ggml_backend_tensor_get(W, back.data(), HANDLE - MiB, back.size());
        CHECK(std::all_of(back.begin(), back.end(), [](uint8_t b) { return b == 0; }), "cleared range is not zero");
    }

    // random weights in every unit but the last (the zero unit), written across the borders
    std::vector<float> wf((size_t) K*N_ROWS);
    std::vector<uint8_t> wq((size_t) n_unit*unit, 0);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const ggml_type_traits * tt = ggml_get_type_traits(type);
    for (int u = 0; u < n_unit - 1; ++u) {
        for (auto & v : wf) {
            v = nd(rng);
        }
        for (int r = 0; r < N_ROWS; ++r) {
            tt->from_float_ref(wf.data() + (size_t) r*K, wq.data() + (size_t) u*unit + (size_t) r*ggml_row_size(type, K), K);
        }
    }
    ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
    {
        std::vector<uint8_t> back(wq.size());
        ggml_backend_tensor_get(W, back.data(), 0, back.size());
        CHECK(std::memcmp(back.data(), wq.data(), wq.size()) == 0, "host copy round trip differs");
    }

    // MUL_MAT_ID over the pool: ids around the handle borders, high units and the zero unit repeated (the hybrid's miss), 1..4 tokens
    for (int T = 1; T <= 4; ++T) {
        std::vector<float> x((size_t) K*T);
        for (auto & v : x) {
            v = nd(rng);
        }
        const int zero = n_unit - 1;
        std::vector<int32_t> ids((size_t) N_USED*T);
        const int pick[N_USED] = { 0, border, border + 1, 2*border, n_unit - 2, zero, zero, zero };
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < N_USED; ++j) {
                ids[(size_t) t*N_USED + j] = pick[(j + t) % N_USED];
            }
        }
        std::vector<float> out[2];
        for (int b = 0; b < 2; ++b) {
            ggml_init_params gp = { ggml_tensor_overhead()*16 + ggml_graph_overhead_custom(16, false), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * Wc  = b == 0 ? nullptr : ggml_new_tensor_3d(gctx, type, K, N_ROWS, n_unit);
            ggml_tensor * X   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, K, 1, T);
            ggml_tensor * IDS = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, N_USED, T);
            ggml_tensor * Y   = ggml_mul_mat_id(gctx, b == 0 ? W : Wc, X, IDS);
            ((int32_t *) Y->op_params)[GGML_MOE_HYBRID_ID_FLAG_IDX] = GGML_MOE_HYBRID_ID_FLAG_DUP;
            ggml_set_output(Y);
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 16, false);
            ggml_build_forward_expand(gf, Y);
            ggml_backend_t be = b == 0 ? backend : cpu;
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, be);
            if (b == 1) {
                ggml_backend_tensor_set(Wc, wq.data(), 0, wq.size());
            }
            ggml_backend_tensor_set(X, x.data(), 0, x.size()*sizeof(float));
            ggml_backend_tensor_set(IDS, ids.data(), 0, ids.size()*sizeof(int32_t));
            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "graph failed (backend %d)", b);
            out[b].resize(ggml_nelements(Y));
            ggml_backend_tensor_get(Y, out[b].data(), 0, ggml_nbytes(Y));
            ggml_backend_buffer_free(buf);
            ggml_free(gctx);
        }
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < out[0].size(); ++i) {
            num += (double) (out[0][i] - out[1][i])*(out[0][i] - out[1][i]);
            den += (double) out[1][i]*out[1][i];
        }
        const double rel = den > 0.0 ? std::sqrt(num/den) : std::sqrt(num);
        std::printf("mul_mat_id over the pool, %d tokens: relative difference to the CPU %.2e\n", T, rel);
        CHECK(rel < 2e-2, "mul_mat_id over the pool differs from the CPU: %g", rel);
    }

    // a device-to-device copy that crosses both borders
    {
        const size_t n = 3*unit;
        const size_t dst = (size_t) (n_unit - 5)*unit, src = (size_t) (border - 1)*unit;
        void * dp = (char *) W->data + dst;
        const void * sp = (const char *) W->data + src;
        CHECK(ggml_backend_cuda_copy_d2d_aux(backend, &dp, &sp, &n, 1), "device copy failed");
        ggml_backend_cuda_aux_synchronize(backend);
        std::vector<uint8_t> back(n);
        ggml_backend_tensor_get(W, back.data(), dst, n);
        CHECK(std::memcmp(back.data(), wq.data() + src, n) == 0, "device copy across a border differs");
        std::memcpy(wq.data() + dst, wq.data() + src, n);
    }

    // unmap everything above the first handle: the memory returns, the first handle keeps its bytes
    ggml_backend_synchronize(backend);
    const size_t f2 = free_mem(backend);
    const int64_t released = ggml_backend_cuda_pool_buffer_release(pool, HANDLE, reserved - HANDLE);
    const size_t f3 = free_mem(backend);
    CHECK(released == (int64_t) (committed - HANDLE), "released %lld bytes, expected %zu", (long long) released, committed - HANDLE);
    CHECK(ggml_backend_cuda_pool_buffer_committed(pool) == HANDLE, "committed %zu MiB after the release", ggml_backend_cuda_pool_buffer_committed(pool)/MiB);
    std::printf("released %lld MiB: free memory %zu -> %zu MiB\n", (long long) (released/(int64_t) MiB), f2/MiB, f3/MiB);
    CHECK(f3 >= f2 + (size_t) released*9/10, "released memory did not become free");
    {
        std::vector<uint8_t> back(HANDLE);
        ggml_backend_tensor_get(W, back.data(), 0, back.size());
        CHECK(std::memcmp(back.data(), wq.data(), back.size()) == 0, "the first handle changed");
    }

    // map again and use the upper handles
    CHECK(ggml_backend_cuda_pool_buffer_commit(pool, 0, ggml_nbytes(W)), "recommit failed");
    {
        const std::vector<uint8_t> p = pattern(4*MiB, 11);
        const size_t at = 2*HANDLE - 2*MiB;
        ggml_backend_tensor_set(W, p.data(), at, p.size());
        std::vector<uint8_t> back(p.size());
        ggml_backend_tensor_get(W, back.data(), at, back.size());
        CHECK(back == p, "round trip after the recommit differs");
        std::vector<uint8_t> low(unit);
        ggml_backend_tensor_get(W, low.data(), 0, low.size());
        CHECK(std::memcmp(low.data(), wq.data(), unit) == 0, "the first unit changed across release and recommit");
    }

    ggml_backend_synchronize(backend);
    ggml_backend_cuda_aux_synchronize(backend);
    ggml_backend_buffer_free(pool);
    ggml_free(pctx);

    check_inplace(backend);
    ggml_backend_free(cpu);
    ggml_backend_free(backend);

    std::printf("%d checks, %d failures\n", n_checks, n_failures);
    return n_failures == 0 ? 0 : 1;
}
