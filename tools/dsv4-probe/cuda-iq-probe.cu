// cuda-iq-probe: does the CUDA dequantize of the IQ types agree with the CPU reference when compiled by THIS nvcc?
// Background (docs/plans/deepseek-v41-support-plan.md, found 2026-11-21): on this machine (RTX 5090 Laptop, sm_120) every CUDA matmul of IQ1_S, IQ2_S and IQ3_S is wrong
// (test-backend-ops, ERR ~ 1) while IQ2_XXS / IQ2_XS are right; the reports of llama.cpp issue 21255 name a CUDA 13.2 compiler regression. This probe isolates the device code
// (dequantize.cuh, unchanged) from the rest of ggml-cuda so that a second nvcc can be tried in a minute instead of a 25-minute build.
//
// Build (from a VS developer prompt; see build-cuda-iq-probe.bat): nvcc -arch=sm_120 (or -arch=compute_90 -code=compute_90 for a PTX-only module the driver compiles)
// Run: cuda-iq-probe.exe   (needs ggml-base.dll next to it)
#include "common.cuh"
#include "dequantize.cuh"
#include "vecdotq.cuh"

#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <vector>
#include <random>

template <typename T> static __global__ void k_iq1_s(const void * vx, T * y)  { const int64_t i = blockIdx.x; dequantize_iq1_s(vx, i, y + i*QK_K, threadIdx.x); }
template <typename T> static __global__ void k_iq2_s(const void * vx, T * y)  { const int64_t i = blockIdx.x; dequantize_iq2_s(vx, i, y + i*QK_K, threadIdx.x); }
template <typename T> static __global__ void k_iq2_xs(const void * vx, T * y) { const int64_t i = blockIdx.x; dequantize_iq2_xs(vx, i, y + i*QK_K, threadIdx.x); }
template <typename T> static __global__ void k_iq2_xxs(const void * vx, T * y){ const int64_t i = blockIdx.x; dequantize_iq2_xxs(vx, i, y + i*QK_K, threadIdx.x); }
template <typename T> static __global__ void k_iq3_s(const void * vx, T * y)  { const int64_t i = blockIdx.x; dequantize_iq3_s(vx, i, y + i*QK_K, threadIdx.x); }
template <typename T> static __global__ void k_iq3_xxs(const void * vx, T * y){ const int64_t i = blockIdx.x; dequantize_iq3_xxs(vx, i, y + i*QK_K, threadIdx.x); }

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

static int probe(const char * name, ggml_type type, void (*launch)(const void *, float *, int)) {
    const int nb = 64;                        // super-blocks
    const int64_t k = (int64_t) nb*QK_K;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> src((size_t) k), imat((size_t) k, 1.0f);
    for (auto & v : src) v = nd(rng);
    const size_t bytes = ggml_row_size(type, k);
    std::vector<char> q(bytes);
    ggml_quantize_chunk(type, src.data(), q.data(), 0, 1, k, ggml_quantize_requires_imatrix(type) ? imat.data() : nullptr);
    std::vector<float> ref((size_t) k);
    ggml_get_type_traits(type)->to_float(q.data(), ref.data(), k);

    void * dq = nullptr; float * dy = nullptr;
    CK(cudaMalloc(&dq, bytes)); CK(cudaMalloc((void **) &dy, (size_t) k*sizeof(float)));
    CK(cudaMemcpy(dq, q.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaMemset(dy, 0, (size_t) k*sizeof(float)));
    launch(dq, dy, nb);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> got((size_t) k);
    CK(cudaMemcpy(got.data(), dy, (size_t) k*sizeof(float), cudaMemcpyDeviceToHost));
    double maxd = 0.0; int64_t bad = 0, first = -1;
    for (int64_t i = 0; i < k; ++i) {
        const double d = std::fabs((double) got[(size_t) i] - (double) ref[(size_t) i]);
        if (d > 1e-3 + 1e-3*std::fabs((double) ref[(size_t) i])) { bad++; if (first < 0) first = i; }
        maxd = std::fmax(maxd, d);
    }
    printf("%-8s %6lld of %lld values differ, max |diff| %.4g%s\n", name, (long long) bad, (long long) k, maxd, bad ? "   <-- WRONG" : "");
    if (bad) printf("         first at %lld: cuda %.5f cpu %.5f\n", (long long) first, got[(size_t) first], ref[(size_t) first]);
    cudaFree(dq); cudaFree(dy);
    return bad ? 2 : 0;
}


// the matmul-vector building block: vec_dot_iq*_q8_1 summed over the lanes of one super-block, as mul_mat_vec_q does (qi/vdr lanes, kqs = vdr * lane, the q8_1 blocks of the super-block)
#define DOTK(NAME, F) static __global__ void NAME(const void * vx, const block_q8_1 * y, float * out, int lanes, int vdr) { \
    const int kbx = blockIdx.x; const int t = threadIdx.x; if (t >= lanes) return;                                      \
    out[kbx*32 + t] = F(vx, y + kbx*(QK_K/QK8_1), kbx, vdr*t); }
DOTK(d_iq2_xxs, vec_dot_iq2_xxs_q8_1)
DOTK(d_iq2_xs,  vec_dot_iq2_xs_q8_1)
DOTK(d_iq3_xxs, vec_dot_iq3_xxs_q8_1)
DOTK(d_iq1_s,   vec_dot_iq1_s_q8_1)
DOTK(d_iq2_s,   vec_dot_iq2_s_q8_1)
DOTK(d_iq3_s,   vec_dot_iq3_s_q8_1)

static int probe_dot(const char * name, ggml_type type, int qi, int vdr, void (*launch)(const void *, const block_q8_1 *, float *, int, int, int)) {
    const int nb = 64;
    const int64_t k = (int64_t) nb*QK_K;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> w((size_t) k), a((size_t) k), imat((size_t) k, 1.0f);
    for (auto & v : w) v = nd(rng);
    for (auto & v : a) v = nd(rng);
    const size_t wbytes = ggml_row_size(type, k);
    std::vector<char> wq(wbytes);
    ggml_quantize_chunk(type, w.data(), wq.data(), 0, 1, k, ggml_quantize_requires_imatrix(type) ? imat.data() : nullptr);
    std::vector<float> wd((size_t) k), ad((size_t) k);
    ggml_get_type_traits(type)->to_float(wq.data(), wd.data(), k);
    // q8_1 by hand, like quantize_row_q8_1_ref: d = amax/127, qs = round(x/d), ds = (d, d*sum(qs))
    std::vector<char> aq(ggml_row_size(GGML_TYPE_Q8_1, k));
    {
        block_q8_1 * q = (block_q8_1 *) aq.data();
        for (int64_t b = 0; b < k/QK8_1; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < QK8_1; ++j) amax = std::fmax(amax, std::fabs(a[(size_t) (b*QK8_1 + j)]));
            const float d = amax/127.0f, id = d != 0.0f ? 1.0f/d : 0.0f;
            int sum = 0;
            for (int j = 0; j < QK8_1; ++j) {
                const int v = (int) std::roundf(a[(size_t) (b*QK8_1 + j)]*id);
                q[b].qs[j] = (int8_t) v; sum += v;
                ad[(size_t) (b*QK8_1 + j)] = d*(float) v;
            }
            q[b].ds = make_half2(__float2half(d), __float2half(d*(float) sum));
        }
    }

    void * dw = nullptr; void * da = nullptr; float * dout = nullptr;
    CK(cudaMalloc(&dw, wbytes)); CK(cudaMalloc(&da, aq.size())); CK(cudaMalloc((void **) &dout, (size_t) nb*32*sizeof(float)));
    CK(cudaMemcpy(dw, wq.data(), wbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(da, aq.data(), aq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(dout, 0, (size_t) nb*32*sizeof(float)));
    launch(dw, (const block_q8_1 *) da, dout, nb, qi/vdr, vdr);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> got((size_t) nb*32);
    CK(cudaMemcpy(got.data(), dout, got.size()*sizeof(float), cudaMemcpyDeviceToHost));
    int bad = 0; double maxrel = 0.0;
    for (int b = 0; b < nb; ++b) {
        double ref = 0.0, dev = 0.0, mag = 0.0;
        for (int i = 0; i < QK_K; ++i) { ref += (double) wd[(size_t) b*QK_K + i]*ad[(size_t) b*QK_K + i]; mag += std::fabs((double) wd[(size_t) b*QK_K + i]*ad[(size_t) b*QK_K + i]); }
        for (int t = 0; t < qi/vdr; ++t) dev += got[(size_t) b*32 + t];
        const double rel = std::fabs(dev - ref)/std::fmax(mag, 1e-9);
        maxrel = std::fmax(maxrel, rel);
        if (rel > 2e-3) bad++;
    }
    printf("dot %-7s %2d of %d blocks wrong, max error / sum|terms| %.3g%s\n", name, bad, nb, maxrel, bad ? "   <-- WRONG" : "");
    cudaFree(dw); cudaFree(da); cudaFree(dout);
    return bad ? 2 : 0;
}

#define LAUNCH(K) [](const void * w, const block_q8_1 * a, float * o, int nb, int lanes, int vdr) { K<<<nb, 32>>>(w, a, o, lanes, vdr); }

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int dev = 0; cudaDeviceProp p; cudaGetDeviceProperties(&p, dev);
    printf("device %s, compute %d.%d\n", p.name, p.major, p.minor);
    int bad = 0;
    bad += probe("iq2_xxs", GGML_TYPE_IQ2_XXS, [](const void * q, float * y, int nb) { k_iq2_xxs<float><<<nb, 32>>>(q, y); });
    bad += probe("iq2_xs",  GGML_TYPE_IQ2_XS,  [](const void * q, float * y, int nb) { k_iq2_xs<float><<<nb, 32>>>(q, y); });
    bad += probe("iq3_xxs", GGML_TYPE_IQ3_XXS, [](const void * q, float * y, int nb) { k_iq3_xxs<float><<<nb, 32>>>(q, y); });
    bad += probe("iq1_s",   GGML_TYPE_IQ1_S,   [](const void * q, float * y, int nb) { k_iq1_s<float><<<nb, 32>>>(q, y); });
    bad += probe("iq2_s",   GGML_TYPE_IQ2_S,   [](const void * q, float * y, int nb) { k_iq2_s<float><<<nb, 32>>>(q, y); });
    bad += probe("iq3_s",   GGML_TYPE_IQ3_S,   [](const void * q, float * y, int nb) { k_iq3_s<float><<<nb, 32>>>(q, y); });
    bad += probe_dot("iq2_xxs", GGML_TYPE_IQ2_XXS, QI2_XXS, VDR_IQ2_XXS_Q8_1_MMVQ, LAUNCH(d_iq2_xxs));
    bad += probe_dot("iq2_xs",  GGML_TYPE_IQ2_XS,  QI2_XS,  VDR_IQ2_XS_Q8_1_MMVQ,  LAUNCH(d_iq2_xs));
    bad += probe_dot("iq3_xxs", GGML_TYPE_IQ3_XXS, QI3_XXS, VDR_IQ3_XXS_Q8_1_MMVQ, LAUNCH(d_iq3_xxs));
    bad += probe_dot("iq1_s",   GGML_TYPE_IQ1_S,   QI1_S,   VDR_IQ1_S_Q8_1_MMVQ,   LAUNCH(d_iq1_s));
    bad += probe_dot("iq2_s",   GGML_TYPE_IQ2_S,   QI2_S,   VDR_IQ2_S_Q8_1_MMVQ,   LAUNCH(d_iq2_s));
    bad += probe_dot("iq3_s",   GGML_TYPE_IQ3_S,   QI3_S,   VDR_IQ3_S_Q8_1_MMVQ,   LAUNCH(d_iq3_s));
    printf(bad ? "RESULT: %d type(s) wrong\n" : "RESULT: all correct\n", bad);
    return bad ? 1 : 0;
}
