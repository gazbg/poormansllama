#pragma once

// Opt-in decode attention for one query token (G30: up to four, the rows of an MTP verify step), head_dim 256, q8_0 or q5_0 K and V (both the same type), 8 query heads per
// KV head (LLAMA_FATTN_GQA8=1). q5_0 (2026-12-14): each 32-value block is rebuilt in registers as the same signed int8 words a q8_0 block holds, so the dp4a / f32
// dot products, the softmax and the PV stage are the q8_0 code; the q8_0 path itself is unchanged.
// G30: blockIdx.x is the row (token) of the step; every row is its own CTA, the K/V tiles of the rows are read by neighbouring CTAs and hit in L2.
// The vector kernel gives each query head its own CTA, so a KV head is read and dequantized 8 times, and each key costs a warp
// shuffle reduction per head. Here one CTA serves one KV head: QK is one thread per key (dp4a against the q8_1 Q of the 8 heads,
// no cross-lane reduction), PV is one warp per key (lane = 8 dims, the V row is dequantized once for the 8 heads).
// Tiles of 128 keys are dealt round-robin over gridDim.y like in the vector kernel and the partial results use the same
// dst_tmp / meta layout, so flash_attn_combine_results finishes the job.

#include "common.cuh"
#include "fattn-common.cuh"

#include <atomic>

namespace fattn_gqa8 {

constexpr int D    = 256;
constexpr int NH   = 8;         // query heads per KV head
constexpr int NW   = 4;         // warps per CTA
constexpr int TILE = 32 * NW;   // keys per CTA iteration
constexpr int NBLK = D / 32;    // q8_0 blocks per row
static_assert(FATTN_KQ_STRIDE % TILE == 0, "a KV length that is a multiple of FATTN_KQ_STRIDE must hold whole tiles");

static __device__ __forceinline__ int sx8(uint32_t x, int i) {   // signed byte i of x
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return (int) (int8_t) (x >> (8 * i));
#else
    int r;
    asm("bfe.s32 %0, %1, %2, 8;" : "=r"(r) : "r"(x), "r"(8 * i));
    return r;
#endif
}

// K/V types this kernel serves (template parameter kvt)
constexpr int KVT_Q8_0 = 0;
constexpr int KVT_Q5_0 = 1;
template <int kvt> struct kv_traits;
// BLK: bytes per 32-value block; ROW: bytes of one KV head's row of 256 values
template <> struct kv_traits<KVT_Q8_0> { static constexpr int BLK = 34; static constexpr int ROW = NBLK * BLK; };   // ggml_half d + 32 x int8: 272 B
template <> struct kv_traits<KVT_Q5_0> { static constexpr int BLK = 22; static constexpr int ROW = NBLK * BLK; };   // ggml_half d + 32 high bits + 16 B of nibbles: 176 B

// the 32-bit word at byte offset o of a register copy of a row (o is a compile-time constant once the block loops are unrolled)
template <int NWORD>
static __device__ __forceinline__ uint32_t row_word(const uint32_t (&w)[NWORD], const int o) {
    return (o & 3) == 0 ? w[o >> 2] : __funnelshift_r(w[o >> 2], w[(o >> 2) + 1], 8 * (o & 3));
}

// 4 bits (bits 0..3 of h4) to bit 4 of the 4 bytes of a word
static __device__ __forceinline__ uint32_t q5_spread4(const uint32_t h4) {
    return ((h4 & 1u) << 4) | ((h4 & 2u) << 11) | ((h4 & 4u) << 18) | ((h4 & 8u) << 25);
}

// q5_0: 4 nibbles (bits 0..3 of each byte) and their 5th bits (bit 4 of each byte, from q5_spread4) to the 4 signed int8 values q - 16, the representation of a
// q8_0 block's int8 quants: q - 16 is the nibble when the 5th bit is set and nibble | 0xF0 when it is not (no carry crosses a byte: 0x10 * 15 = 0xF0)
static __device__ __forceinline__ uint32_t q5_to_s8x4(const uint32_t nib, const uint32_t hb) {
    return nib | ((~hb & 0x10101010u) * 15u);
}

// exact (H46): the dot product of Q and K in f32 on the dequantized K (Q is not quantized to q8_1): slower per key than dp4a, but without the approximation
// sparse: one row, and only the keys of rows_[0 .. *count_) are read (a selection mask such as QSA's), the mask stays indexed by cell
template <bool exact, bool sparse = false, int kvt = KVT_Q8_0>
__launch_bounds__(128, 2)
static __global__ void kernel(
        const char * Qp_, const char * Kp_, const char * Vp_, const half * mask_,
        float * dst_, float2 * dst_meta_,
        const float scale, const int N, const int nb01, const int nb02, const int nb11, const int nb12, const int nb21, const int nb22, const int mask_stride, const int n_head,
        const int * rows_, const int * count_) {
#ifdef FLASH_ATTN_AVAILABLE
    // No GGML_CUDA_RESTRICT in the signature: with it, the host pass of this TEMPLATE kernel gives nvcc's generated stub a primary template whose
    // reference parameters carry __restrict__ and explicit specializations that do not, and MSVC rejects that (C2912: "explicit specialization ... is
    // not a specialization of a function template"). The aliasing hint is kept on locals; the macro is empty on Hopper and newer, as before.
    const char * GGML_CUDA_RESTRICT Qp = Qp_;
    const char * GGML_CUDA_RESTRICT Kp = Kp_;
    const char * GGML_CUDA_RESTRICT Vp = Vp_;
    const half * GGML_CUDA_RESTRICT mask = mask_;
    float * GGML_CUDA_RESTRICT dst = dst_;
    float2 * GGML_CUDA_RESTRICT dst_meta = dst_meta_;
    const int row   = blockIdx.x;                    // G30: the token of the step
    mask += (size_t) row * mask_stride;
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp * 32 + lane;
    const int kvh   = blockIdx.z;
    const int head0 = kvh * NH;
    Kp += (size_t) kvh * nb12;
    Vp += (size_t) kvh * nb22;

    __shared__ __align__(16) int    Qq[exact ? 4 : NH * 64];
    __shared__ __align__(16) float2 Qds[exact ? 1 : NH * 8];
    __shared__ __align__(16) float  Qf[exact ? NH * D : 4];
    __shared__ __align__(16) float Pw[NW][32 * NH];
    __shared__ __align__(16) float red[NW][NH * D];
    __shared__ float mw[NW][NH];
    __shared__ float lw[NW][NH];

    if constexpr (exact) {
        // Q in f32, pre-scaled
        for (int j = warp; j < NH; j += NW) {
            const float * Q_f = (const float *) (Qp + (size_t) row * nb01 + (size_t) (head0 + j) * nb02);
#pragma unroll
            for (int i = lane; i < D; i += 32) {
                Qf[j * D + i] = Q_f[i] * scale;
            }
        }
    } else {
        // Q to q8_1, pre-scaled, the same quantization as the vector kernel
        for (int j = warp; j < NH; j += NW) {
            const float * Q_f = (const float *) (Qp + (size_t) row * nb01 + (size_t) (head0 + j) * nb02);
#pragma unroll
            for (int i0 = 0; i0 < D / (int) sizeof(int); i0 += 32) {
                quantize_q8_1_to_shared<float2, 32>(Q_f + i0 * sizeof(int), scale, Qq + j * 64 + i0, Qds + j * 8 + i0 / QI8_1);
            }
        }
    }
    __syncthreads();

    float m[NH], l[NH], acc[NH][8];
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        m[h] = -FLT_MAX / 2.0f;
        l[h] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[h][i] = 0.0f;
    }

    const int blk  = lane >> 2;                      // block of this lane's 8 dims in the PV stage
    const int voff = 34 * blk + 2 + 8 * (lane & 3);  // q8_0: byte offset of those 8 int8 values inside a row
    const int vwa  = voff & ~3;
    const int vsh  = (voff & 3) * 8;                 // 16 for even blocks, 0 for odd blocks
    // q5_0: the lane's 8 dims d0 .. d0+7 of block blk are the low (d0 < 16) or high nibbles of qs[8*(lane&1) ..], their 5th bits bits d0 .. d0+7 of qh
    const int v5b  = kv_traits<KVT_Q5_0>::BLK * blk; // block offset (2-byte aligned)
    const int v5q  = v5b + 6 + 8 * (lane & 1);       // the 8 bytes of qs this lane reads
    const int v5sh = 4 * ((lane >> 1) & 1);          // 0: low nibbles, 4: high nibbles
    const int v5d0 = 8 * (lane & 3);

    const int n_keys = sparse ? *count_ : N;
    for (int k0 = blockIdx.y * TILE; k0 < n_keys; k0 += gridDim.y * TILE) {
        const int  key  = k0 + warp * 32 + lane;
        const bool pad  = sparse && key >= n_keys;          // past the selection: no contribution
        const int  cell = !sparse ? key : pad ? 0 : rows_[key];

        // QK: one thread per key, the row (272 B q8_0, 176 B q5_0) is read once in 16 B pieces
        constexpr int NU4 = kv_traits<kvt>::ROW / 16;
        uint32_t w[4 * NU4 + 1];
        {
            const uint4 * rowp = (const uint4 *) (Kp + (size_t) cell * nb11);
#pragma unroll
            for (int g = 0; g < NU4; ++g) {
                const uint4 v = rowp[g];
                w[4 * g + 0] = v.x; w[4 * g + 1] = v.y; w[4 * g + 2] = v.z; w[4 * g + 3] = v.w;
            }
            w[4 * NU4] = 0u;
        }
        float S[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) S[h] = 0.0f;
#pragma unroll
        for (int b = 0; b < NBLK; ++b) {
            int kq[8];
            float dK;
            if constexpr (kvt == KVT_Q8_0) {
                const int mm = b >> 1;   // blocks are 34 B: even blocks start 2 B into a word, odd blocks are word aligned
                if ((b & 1) == 0) {
                    dK = __half2float(__ushort_as_half((unsigned short) (w[17 * mm] & 0xFFFFu)));
#pragma unroll
                    for (int j = 0; j < 8; ++j) kq[j] = (int) __funnelshift_r(w[17 * mm + j], w[17 * mm + j + 1], 16);
                } else {
                    dK = __half2float(__ushort_as_half((unsigned short) (w[17 * mm + 8] >> 16)));
#pragma unroll
                    for (int j = 0; j < 8; ++j) kq[j] = (int) w[17 * mm + 9 + j];
                }
            } else {
                // q5_0 block at 22*b: d, qh (4 B), qs (16 B); value i < 16 = low nibble of qs[i], value i >= 16 = high nibble of qs[i-16], 5th bit = bit i of qh
                const int o = kv_traits<KVT_Q5_0>::BLK * b;
                dK = __half2float(__ushort_as_half((unsigned short) (row_word(w, o) & 0xFFFFu)));
                const uint32_t qh = row_word(w, o + 2);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t qs = row_word(w, o + 6 + 4 * j);
                    kq[j]     = (int) q5_to_s8x4(qs & 0x0F0F0F0Fu,        q5_spread4((qh >> (4 * j))      & 0xFu));
                    kq[j + 4] = (int) q5_to_s8x4((qs >> 4) & 0x0F0F0F0Fu, q5_spread4((qh >> (16 + 4 * j)) & 0xFu));
                }
            }
            if constexpr (exact) {
                float sb[NH];
#pragma unroll
                for (int h = 0; h < NH; ++h) sb[h] = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float k0 = (float) sx8((uint32_t) kq[j], 0);
                    const float k1 = (float) sx8((uint32_t) kq[j], 1);
                    const float k2 = (float) sx8((uint32_t) kq[j], 2);
                    const float k3 = (float) sx8((uint32_t) kq[j], 3);
#pragma unroll
                    for (int h = 0; h < NH; ++h) {
                        const float4 q = *(const float4 *) &Qf[h * D + b * 32 + 4 * j];
                        sb[h] = fmaf(q.x, k0, sb[h]);
                        sb[h] = fmaf(q.y, k1, sb[h]);
                        sb[h] = fmaf(q.z, k2, sb[h]);
                        sb[h] = fmaf(q.w, k3, sb[h]);
                    }
                }
#pragma unroll
                for (int h = 0; h < NH; ++h) S[h] = fmaf(sb[h], dK, S[h]);
            } else {
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    const int4 q0 = *(const int4 *) &Qq[h * 64 + b * 8];
                    const int4 q1 = *(const int4 *) &Qq[h * 64 + b * 8 + 4];
                    int s = 0;
                    s = ggml_cuda_dp4a(kq[0], q0.x, s);
                    s = ggml_cuda_dp4a(kq[1], q0.y, s);
                    s = ggml_cuda_dp4a(kq[2], q0.z, s);
                    s = ggml_cuda_dp4a(kq[3], q0.w, s);
                    s = ggml_cuda_dp4a(kq[4], q1.x, s);
                    s = ggml_cuda_dp4a(kq[5], q1.y, s);
                    s = ggml_cuda_dp4a(kq[6], q1.z, s);
                    s = ggml_cuda_dp4a(kq[7], q1.w, s);
                    S[h] += (float) s * (dK * Qds[h * 8 + b].x);
                }
            }
        }
        const float mk = __half2float(mask[cell]);
#pragma unroll
        for (int h = 0; h < NH; ++h) S[h] = pad ? -INFINITY : S[h] + mk;

        // online softmax over the 32 keys of this warp's tile
        float p[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const float tmax  = warp_reduce_max<WARP_SIZE>(S[h]);
            const float m_new = fmaxf(m[h], tmax);
            const float sc    = expf(m[h] - m_new);
            m[h] = m_new;
            p[h] = expf(S[h] - m_new);
            l[h] = l[h] * sc + p[h];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[h][i] *= sc;
        }
        *(float4 *) &Pw[warp][lane * 8]     = make_float4(p[0], p[1], p[2], p[3]);
        *(float4 *) &Pw[warp][lane * 8 + 4] = make_float4(p[4], p[5], p[6], p[7]);
        __syncwarp();

        // PV: one key at a time per warp, lane = 8 consecutive dims
        const char * Vt = Vp + (size_t) (k0 + warp * 32) * nb21;
#pragma unroll 4
        for (int kk = 0; kk < 32; ++kk) {
            const int    vk = k0 + warp * 32 + kk;
            const char * vr = !sparse ? Vt + (size_t) kk * nb21 : Vp + (size_t) (vk < n_keys ? rows_[vk] : 0) * nb21;
            const float4 pa = *(const float4 *) &Pw[warp][kk * 8];
            const float4 pb = *(const float4 *) &Pw[warp][kk * 8 + 4];
            float dv;
            uint32_t lo, hi;
            if constexpr (kvt == KVT_Q8_0) {
                dv = __half2float(*(const half *) (vr + 34 * blk));
                const uint32_t v0 = *(const uint32_t *) (vr + vwa);
                const uint32_t v1 = *(const uint32_t *) (vr + vwa + 4);
                const uint32_t v2 = vsh ? *(const uint32_t *) (vr + vwa + 8) : 0u;
                lo = vsh ? __funnelshift_r(v0, v1, 16) : v0;
                hi = vsh ? __funnelshift_r(v1, v2, 16) : v1;
            } else {
                // 2-byte aligned fields: read them as 16-bit halves
                const unsigned short * u = (const unsigned short *) vr;
                dv = __half2float(__ushort_as_half(u[v5b / 2]));
                const uint32_t qh  = (uint32_t) u[v5b / 2 + 1] | ((uint32_t) u[v5b / 2 + 2] << 16);
                const uint32_t qs0 = (uint32_t) u[v5q / 2]     | ((uint32_t) u[v5q / 2 + 1] << 16);
                const uint32_t qs1 = (uint32_t) u[v5q / 2 + 2] | ((uint32_t) u[v5q / 2 + 3] << 16);
                lo = q5_to_s8x4((qs0 >> v5sh) & 0x0F0F0F0Fu, q5_spread4((qh >> v5d0)       & 0xFu));
                hi = q5_to_s8x4((qs1 >> v5sh) & 0x0F0F0F0Fu, q5_spread4((qh >> (v5d0 + 4)) & 0xFu));
            }
            float qf[8];
            qf[0] = (float) sx8(lo, 0); qf[1] = (float) sx8(lo, 1); qf[2] = (float) sx8(lo, 2); qf[3] = (float) sx8(lo, 3);
            qf[4] = (float) sx8(hi, 0); qf[5] = (float) sx8(hi, 1); qf[6] = (float) sx8(hi, 2); qf[7] = (float) sx8(hi, 3);
            const float pd[NH] = {pa.x * dv, pa.y * dv, pa.z * dv, pa.w * dv, pb.x * dv, pb.y * dv, pb.z * dv, pb.w * dv};
#pragma unroll
            for (int h = 0; h < NH; ++h) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[h][i] = fmaf(pd[h], qf[i], acc[h][i]);
            }
        }
        __syncwarp();
    }

    // merge the 4 warps, write the CTA's partial result (normalized when this is the only CTA of the head)
    float lsum[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) lsum[h] = warp_reduce_sum<WARP_SIZE>(l[h]);
    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < NH; ++h) { mw[warp][h] = m[h]; lw[warp][h] = lsum[h]; }
    }
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        *(float4 *) &red[warp][h * D + lane * 8]     = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
        *(float4 *) &red[warp][h * D + lane * 8 + 4] = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        float mt = mw[0][h];
#pragma unroll
        for (int ww = 1; ww < NW; ++ww) mt = fmaxf(mt, mw[ww][h]);
        float st = 0.0f, o0 = 0.0f, o1 = 0.0f;
#pragma unroll
        for (int ww = 0; ww < NW; ++ww) {
            const float f = expf(mw[ww][h] - mt);
            st += lw[ww][h] * f;
            o0 += red[ww][h * D + 2 * tid] * f;
            o1 += red[ww][h * D + 2 * tid + 1] * f;
        }
        if (gridDim.y == 1) { o0 /= st; o1 /= st; }
        *(float2 *) &dst[(((size_t) row * n_head + head0 + h) * gridDim.y + blockIdx.y) * D + 2 * tid] = make_float2(o0, o1);
        if (tid == 0) dst_meta[((size_t) row * n_head + head0 + h) * gridDim.y + blockIdx.y] = make_float2(mt, st);
    }
#else
    GGML_UNUSED_VARS(Qp_, Kp_, Vp_, mask_, dst_, dst_meta_, scale, N, nb01, nb02, nb11, nb12, nb21, nb22, mask_stride, n_head);
    NO_DEVICE_CODE;
#endif // FLASH_ATTN_AVAILABLE
}

} // namespace fattn_gqa8

static bool ggml_cuda_fattn_gqa8_enabled() {
    static const bool on = []() {
        const char * e = getenv("LLAMA_FATTN_GQA8");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// Below this KV length the vector kernel is as fast or faster (measured: equal at 768 keys, 1.5x slower at 256); LLAMA_FATTN_GQA8_MIN_KV overrides.
static int ggml_cuda_fattn_gqa8_min_kv() {
    static const int v = []() {
        const char * e = getenv("LLAMA_FATTN_GQA8_MIN_KV");
        return e != nullptr ? atoi(e) : 2048;
    }();
    return v;
}

// Blocks per SM for the kernel, queried once per device. The first query loads the kernel module, so applies() makes it on the first flash-attention op of any
// size and not in the middle of a decode (a driver call on the launching thread while the hybrid engine's GPU kernels spin is the deadlock of G5).
static int ggml_cuda_fattn_gqa8_occupancy(const int device, const bool exact = false, const int kvt = fattn_gqa8::KVT_Q8_0) {
    static std::atomic<int> occ[2][2][GGML_CUDA_MAX_DEVICES];
    int o = occ[kvt][exact][device].load(std::memory_order_relaxed);
    if (o == 0) {
        const void * k = kvt == fattn_gqa8::KVT_Q5_0 ?
            (exact ? (const void *) fattn_gqa8::kernel<true, false, fattn_gqa8::KVT_Q5_0> : (const void *) fattn_gqa8::kernel<false, false, fattn_gqa8::KVT_Q5_0>) :
            (exact ? (const void *) fattn_gqa8::kernel<true> : (const void *) fattn_gqa8::kernel<false>);
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k, 128, 0));
        o = std::max(o, 1);
        occ[kvt][exact][device].store(o, std::memory_order_relaxed);
    }
    return o;
}

// H46 (opt-in): LLAMA_FATTN_GQA8_EXACT_ROWS=N runs the batches of N or more rows with the f32 Q.K kernel (no q8_1 quantization of Q); default 99 = never.
static int ggml_cuda_fattn_gqa8_exact_rows() {
    static const int v = []() { const char * e = getenv("LLAMA_FATTN_GQA8_EXACT_ROWS"); return e != nullptr ? atoi(e) : 99; }();
    return v;
}

// Shapes this kernel serves: one to four tokens (G30), one sequence, head_dim 256, q8_0 or q5_0 K and V (the same type), 8 query heads per KV head, an f16 mask, no sinks, no alibi, no softcap.
static bool ggml_cuda_fattn_gqa8_applies(const ggml_tensor * dst) {
    if (!ggml_cuda_fattn_gqa8_enabled()) {
        return false;
    }
    (void) ggml_cuda_fattn_gqa8_occupancy(ggml_cuda_get_device());
    (void) ggml_cuda_fattn_gqa8_occupancy(ggml_cuda_get_device(), true);
    (void) ggml_cuda_fattn_gqa8_occupancy(ggml_cuda_get_device(), false, fattn_gqa8::KVT_Q5_0);
    (void) ggml_cuda_fattn_gqa8_occupancy(ggml_cuda_get_device(), true,  fattn_gqa8::KVT_Q5_0);
    if (dst->src[1]->ne[1] < ggml_cuda_fattn_gqa8_min_kv()) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    float max_bias = 0.0f, softcap = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    // the packed kernel reads K/V in place at the mask column: no row selection (kv_rows) and no per-head bias
    return sinks == nullptr && mask != nullptr && max_bias == 0.0f && softcap == 0.0f && dst->src[5] == nullptr && !ggml_flash_attn_ext_has_bias(dst) &&
        Q->type == GGML_TYPE_F32 && (K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_Q5_0) && V->type == K->type && mask->type == GGML_TYPE_F16 &&
        Q->ne[0] == fattn_gqa8::D && K->ne[0] == fattn_gqa8::D && V->ne[0] == fattn_gqa8::D &&
        Q->ne[1] >= 1 && Q->ne[1] <= 4 && mask->ne[1] >= Q->ne[1] && Q->nb[1] % sizeof(float) == 0 && mask->nb[1] % sizeof(ggml_fp16_t) == 0 &&
        Q->ne[3] == 1 && K->ne[3] == 1 && V->ne[3] == 1 && mask->ne[2] == 1 && mask->ne[3] == 1 &&
        K->ne[2] >= 1 && Q->ne[2] == fattn_gqa8::NH * K->ne[2] && V->ne[2] == K->ne[2] &&
        K->ne[1] > 0 && K->ne[1] % FATTN_KQ_STRIDE == 0 && V->ne[1] == K->ne[1] && mask->ne[0] >= K->ne[1] &&
        Q->nb[0] == sizeof(float) && Q->nb[2] % sizeof(float) == 0 && (uintptr_t) Q->data % sizeof(float) == 0 &&
        K->nb[0] == ggml_type_size(K->type) && V->nb[0] == ggml_type_size(V->type) &&
        mask->nb[0] == sizeof(ggml_fp16_t) && dst->nb[0] == sizeof(float) && dst->nb[1] == fattn_gqa8::D * sizeof(float) &&
        K->nb[1] % 16 == 0 && K->nb[2] % 16 == 0 && V->nb[1] % 16 == 0 && V->nb[2] % 16 == 0 &&
        (uintptr_t) K->data % 16 == 0 && (uintptr_t) V->data % 16 == 0;
}

// Same wave-efficiency search as launch_fattn() uses for the vector kernel, with one tile row per KV head.
static int ggml_cuda_fattn_gqa8_parallel_blocks(const int N, const int nkv, const int nrows, const int nsm, const int occ) {
    const int ntiles_KV = N / fattn_gqa8::TILE;
    const int blocks_per_wave = nsm * occ;
    int pb = std::min(occ, ntiles_KV), nwaves_best = 0, eff_best = 0;
    for (int pbt = pb; pbt <= ntiles_KV; ++pbt) {
        const int nblocks_total = nkv * nrows * pbt;
        const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
        const int eff = 100 * nblocks_total / (nwaves * blocks_per_wave);
        if (eff_best >= 95 && nwaves > nwaves_best) {
            break;
        }
        if (eff > eff_best) {
            nwaves_best = nwaves;
            eff_best = eff;
            pb = pbt;
        }
    }
    return pb;
}

// scale is the op's own softmax scale (op_params[0]), applied to Q before it is quantized, like launch_fattn() does
static void ggml_cuda_fattn_gqa8_launch(const char * Q, const int nb01, const int nb02, const char * K, const int nb11, const int nb12, const char * V, const int nb21, const int nb22,
        const half * mask, const int mask_stride, float * dst, float * dst_tmp, float2 * dst_meta, const int N, const int nkv, const int nrows, const int pb, const float scale, const bool exact, cudaStream_t stream,
        const int * rows = nullptr, const int * count = nullptr, const int kvt = fattn_gqa8::KVT_Q8_0) {
    using fattn_gqa8::KVT_Q5_0;
    const auto kernel = kvt == KVT_Q5_0 ?
        (rows ? (exact ? fattn_gqa8::kernel<true, true, KVT_Q5_0>  : fattn_gqa8::kernel<false, true, KVT_Q5_0>) :
                (exact ? fattn_gqa8::kernel<true, false, KVT_Q5_0> : fattn_gqa8::kernel<false, false, KVT_Q5_0>)) :
        (rows ? (exact ? fattn_gqa8::kernel<true, true>  : fattn_gqa8::kernel<false, true>) :
                (exact ? fattn_gqa8::kernel<true, false> : fattn_gqa8::kernel<false, false>));
    kernel<<<dim3(nrows, pb, nkv), dim3(32, fattn_gqa8::NW, 1), 0, stream>>>(
        Q, K, V, mask, pb > 1 ? dst_tmp : dst, dst_meta, scale, N, nb01, nb02, nb11, nb12, nb21, nb22, mask_stride, nkv * fattn_gqa8::NH, rows, count);
    CUDA_CHECK(cudaGetLastError());
    if (pb > 1) {
        flash_attn_combine_results<fattn_gqa8::D><<<dim3(nrows, nkv * fattn_gqa8::NH, 1), dim3(fattn_gqa8::D, 1, 1), pb * sizeof(float2), stream>>>(dst_tmp, dst_meta, dst, pb);
        CUDA_CHECK(cudaGetLastError());
    }
}

// sparse: the op has one row and a selection of at most op_params[4] keys (ggml_cuda_flash_attn_ext_decode_shall_use_sparse)
static void ggml_cuda_flash_attn_ext_gqa8(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool sparse) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    {   // H47, measurement only: LLAMA_FATTN_GQA8_EPS=e scales the softmax scale by 1+e, a relative perturbation of every attention score, to measure the noise floor of a KL test
        static const float eps = []() { const char * e = getenv("LLAMA_FATTN_GQA8_EPS"); return e != nullptr ? (float) atof(e) : 0.0f; }();
        scale *= 1.0f + eps;
    }

    const int N     = (int) K->ne[1];
    const int nkv   = (int) K->ne[2];
    const int nrows = (int) Q->ne[1];
    const bool exact = nrows >= ggml_cuda_fattn_gqa8_exact_rows();
    const int n_sel = sparse ? ggml_get_op_params_i32(dst, 4) : 0;
    const int kvt   = K->type == GGML_TYPE_Q5_0 ? fattn_gqa8::KVT_Q5_0 : fattn_gqa8::KVT_Q8_0;
    const int pb    = ggml_cuda_fattn_gqa8_parallel_blocks(sparse ? n_sel : N, nkv, nrows, ggml_cuda_info().devices[ctx.device].nsm, ggml_cuda_fattn_gqa8_occupancy(ctx.device, exact, kvt));

    // the pool is a stack: allocate in declaration order so that the destructors free in reverse
    ggml_cuda_pool_alloc<int>    selection(ctx.pool()); // n_sel keys of the row, then their number
    ggml_cuda_pool_alloc<float>  dst_tmp(ctx.pool());
    ggml_cuda_pool_alloc<float2> dst_meta(ctx.pool());
    if (sparse) {
        GGML_ASSERT(nrows == 1 && n_sel > 0);
        selection.alloc((size_t) n_sel + 1);
        ggml_cuda_flash_attn_ext_compact_mask(mask, selection.ptr, selection.ptr + n_sel, 1, 1, n_sel, ctx.stream());
    }
    if (pb > 1) {
        dst_tmp.alloc((size_t) pb * ggml_nelements(dst));
    }
    dst_meta.alloc((size_t) pb * ggml_nrows(dst));
    ggml_cuda_fattn_gqa8_launch((const char *) Q->data, (int) Q->nb[1], (int) Q->nb[2], (const char *) K->data, (int) K->nb[1], (int) K->nb[2],
        (const char *) V->data, (int) V->nb[1], (int) V->nb[2], (const half *) mask->data, (int) (mask->nb[1] / sizeof(ggml_fp16_t)), (float *) dst->data, dst_tmp.ptr, dst_meta.ptr,
        N, nkv, nrows, pb, scale, exact, ctx.stream(), sparse ? selection.ptr : nullptr, sparse ? selection.ptr + n_sel : nullptr, kvt);
}
