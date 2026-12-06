// T-POOL-00 probe: can one reserved device address range be committed and released in pieces, and how fast?
// (docs/plans/unified-expert-pool-plan.md). Standalone: CUDA runtime plus the driver's virtual memory calls; no llama.cpp code.
// For every handle size: reserve the range, commit --commit-gib from its start, time it, read free device memory, copy across handle
// borders (pinned host -> device, device -> device) and read across them with a kernel, each compared byte for byte, then release and
// recommit --release-gib at the upper end (--rounds times, one unmap call per handle and one call for the whole range), release everything.
// Nothing is cleared on commit (the pool never needs it). Exit 0 only when every compare passes.
// Build: tools\vmm-pool-probe\build.bat. Run under the GPU mutex:
//   powershell -NoProfile -File tools\with-gpu-lock.ps1 -VerdictTag pool00-probe -Command "tools\vmm-pool-probe\vmm-pool-probe.exe --reserve-gib 20 --commit-gib 4 --handles-mib 2,16,32,64"
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

static const char * cu_name(CUresult r) {
    const char * s = "?";
    cuGetErrorName(r, &s);
    return s;
}

#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { fprintf(stderr, "driver error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cu_name(r_)); exit(2); } } while (0)

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }

static const size_t MiB = 1024ull * 1024ull;
static const size_t GiB = 1024ull * MiB;

static double free_mib() {
    size_t f = 0, t = 0;
    CK(cudaMemGetInfo(&f, &t));
    return (double) f / (double) MiB;
}

// position-dependent sum over 32-bit words, so that a word read from the wrong place changes the result
__global__ void checksum_kernel(const uint32_t * data, unsigned long long n_words, unsigned long long * out) {
    unsigned long long acc = 0;
    for (unsigned long long i = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_words; i += (unsigned long long) gridDim.x * blockDim.x) {
        acc += (unsigned long long) data[i] * (2 * i + 1);
    }
    atomicAdd(out, acc);
}

static unsigned long long checksum_host(const uint32_t * data, size_t n_words) {
    unsigned long long acc = 0;
    for (size_t i = 0; i < n_words; ++i) {
        acc += (unsigned long long) data[i] * (2 * (unsigned long long) i + 1);
    }
    return acc;
}

static void fill_pattern(uint32_t * p, size_t n_words, uint32_t seed) {
    uint32_t x = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < n_words; ++i) {
        x = x * 1664525u + 1013904223u;
        p[i] = x ^ (uint32_t) i;
    }
}

struct pool {
    CUdeviceptr base = 0;
    size_t reserved = 0;
    size_t handle = 0;
    size_t n_mapped = 0;   // handles mapped from the start of the range
    int dev = 0;

    bool commit_one() {
        CUmemAllocationProp prop = {};
        prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id   = dev;
        CUmemGenericAllocationHandle h;
        const CUresult rc = cuMemCreate(&h, handle, &prop, 0);
        if (rc != CUDA_SUCCESS) {
            fprintf(stderr, "cuMemCreate(%zu MiB) failed: %s\n", handle / MiB, cu_name(rc));
            return false;
        }
        const CUdeviceptr at = base + n_mapped * handle;
        CU(cuMemMap(at, handle, 0, h, 0));
        CU(cuMemRelease(h));   // the mapping keeps the memory alive
        CUmemAccessDesc a = {};
        a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        a.location.id   = dev;
        a.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CU(cuMemSetAccess(at, handle, &a, 1));
        n_mapped++;
        return true;
    }

    bool commit(size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (!commit_one()) {
                return false;
            }
        }
        return true;
    }

    void release(size_t n, bool one_call) {
        if (n == 0) {
            return;
        }
        if (one_call) {
            CU(cuMemUnmap(base + (n_mapped - n) * handle, n * handle));
            n_mapped -= n;
        } else {
            for (size_t i = 0; i < n; ++i) {
                n_mapped--;
                CU(cuMemUnmap(base + n_mapped * handle, handle));
            }
        }
    }
};

static int g_fail = 0;

static void verdict(const char * what, bool ok) {
    printf("    %-72s %s\n", what, ok ? "PASS" : "FAIL");
    if (!ok) {
        g_fail++;
    }
}

// copies and a kernel read over [off, off + len), which crosses at least one handle border
static void border_checks(pool & p, size_t off, size_t len, size_t dst_off, char * h_src, char * h_back, unsigned long long * d_sum, uint32_t seed, const char * label) {
    const size_t n_words = len / 4;
    fill_pattern((uint32_t *) h_src, n_words, seed);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    char * d = (char *) p.base;
    char what[256];

    // pinned host -> device
    CK(cudaMemcpyAsync(d + off, h_src, len, cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));
    memset(h_back, 0, len);
    CK(cudaMemcpyAsync(h_back, d + off, len, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    snprintf(what, sizeof(what), "%s: pinned H2D across borders, read back", label);
    verdict(what, memcmp(h_src, h_back, len) == 0);

    // kernel read across the border
    CK(cudaMemset(d_sum, 0, sizeof(*d_sum)));
    checksum_kernel<<<256, 128, 0, s>>>((const uint32_t *) (d + off), (unsigned long long) n_words, d_sum);
    unsigned long long got = 0;
    CK(cudaMemcpyAsync(&got, d_sum, sizeof(got), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    snprintf(what, sizeof(what), "%s: kernel read across borders", label);
    verdict(what, got == checksum_host((const uint32_t *) h_src, n_words));

    // device -> device, both ends across borders
    CK(cudaMemcpyAsync(d + dst_off, d + off, len, cudaMemcpyDeviceToDevice, s));
    memset(h_back, 0, len);
    CK(cudaMemcpyAsync(h_back, d + dst_off, len, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    snprintf(what, sizeof(what), "%s: D2D across borders, read back", label);
    verdict(what, memcmp(h_src, h_back, len) == 0);
    CK(cudaStreamDestroy(s));
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

int main(int argc, char ** argv) {
    size_t reserve_gib = 20, commit_gib = 4, release_gib = 1;
    int rounds = 5;
    std::vector<size_t> handles_mib = { 2, 16, 32, 64 };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--reserve-gib") {
            reserve_gib = strtoull(next(), nullptr, 10);
        } else if (a == "--commit-gib") {
            commit_gib = strtoull(next(), nullptr, 10);
        } else if (a == "--release-gib") {
            release_gib = strtoull(next(), nullptr, 10);
        } else if (a == "--rounds") {
            rounds = atoi(next());
        } else if (a == "--handles-mib") {
            handles_mib.clear();
            std::string l = next();
            for (size_t s = 0; s < l.size();) {
                size_t e = l.find(',', s);
                if (e == std::string::npos) {
                    e = l.size();
                }
                handles_mib.push_back(strtoull(l.substr(s, e - s).c_str(), nullptr, 10));
                s = e + 1;
            }
        } else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (release_gib == 0 || release_gib > commit_gib || commit_gib > reserve_gib || rounds < 1) {
        fprintf(stderr, "need 0 < release <= commit <= reserve and rounds >= 1\n");
        return 2;
    }

    CK(cudaSetDevice(0));
    CU(cuInit(0));
    CUdevice cdev;
    CU(cuDeviceGet(&cdev, 0));
    int vmm = 0;
    CU(cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cdev));
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = 0;
    size_t gran = 0;
    CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    cudaDeviceProp dp;
    CK(cudaGetDeviceProperties(&dp, 0));
    printf("device: %s, virtual memory management %d, recommended granularity %.1f MiB, free %.0f MiB of %.0f MiB\n",
           dp.name, vmm, (double) gran / MiB, free_mib(), (double) dp.totalGlobalMem / MiB);
    if (!vmm || gran == 0) {
        printf("FAIL: no virtual memory management\n");
        return 1;
    }

    const size_t span = 96 * MiB;   // the largest border-crossing copy
    char * h_src = nullptr, * h_back = nullptr;
    CK(cudaMallocHost(&h_src, span));
    CK(cudaMallocHost(&h_back, span));
    unsigned long long * d_sum = nullptr;
    CK(cudaMalloc(&d_sum, sizeof(*d_sum)));

    printf("\nreserve %zu GiB, commit %zu GiB, release/recommit %zu GiB x %d rounds\n", reserve_gib, commit_gib, release_gib, rounds);
    for (size_t hm : handles_mib) {
        const size_t h = hm * MiB;
        if (h == 0 || h % gran != 0) {
            printf("\nhandle %zu MiB: not a multiple of the granularity, skipped\n", hm);
            g_fail++;
            continue;
        }
        pool p;
        p.handle   = h;
        p.reserved = reserve_gib * GiB;
        CK(cudaDeviceSynchronize());
        const double f0 = free_mib();
        auto t = clk::now();
        CU(cuMemAddressReserve(&p.base, p.reserved, 0, 0, 0));
        const double t_res = ms_since(t);
        const double f_res = free_mib();

        const size_t n_all = commit_gib * GiB / h;
        t = clk::now();
        if (!p.commit(n_all)) {
            printf("\nhandle %zu MiB: commit failed after %zu MiB (free %.0f MiB)\n", hm, p.n_mapped * h / MiB, free_mib());
            g_fail++;
            p.release(p.n_mapped, false);
            CU(cuMemAddressFree(p.base, p.reserved));
            continue;
        }
        const double t_commit = ms_since(t);
        const double f_commit = free_mib();
        printf("\nhandle %zu MiB: reserve %.2f ms (free %.0f -> %.0f MiB), commit %zu GiB in %.1f ms (%.1f us/handle), free -> %.0f MiB (taken %.0f MiB)\n",
               hm, t_res, f0, f_res, commit_gib, t_commit, t_commit * 1000.0 / (double) n_all, f_commit, f_res - f_commit);

        // copies and kernel reads across borders: a short range over one border and a long range over many
        {
            const size_t unit = 1769472;   // one expert unit of the Q4_K_S bank (3 x 576 KiB)
            border_checks(p, h - unit / 2, unit, 3 * (size_t) 512 * MiB + h - unit / 4, h_src, h_back, d_sum, (uint32_t) hm, "one unit over one border");
            border_checks(p, 5 * h - 4096 - 128, span - 256, 2 * GiB - 3 * h + 64, h_src, h_back, d_sum, (uint32_t) hm + 7u, "long range over many borders");
        }

        // release and recommit at the upper end
        const size_t n_rel = release_gib * GiB / h;
        for (int one_call = 0; one_call < 2; ++one_call) {
            std::vector<double> t_rel, t_com, back_pct;
            for (int r = 0; r < rounds; ++r) {
                CK(cudaDeviceSynchronize());
                const double fa = free_mib();
                t = clk::now();
                p.release(n_rel, one_call != 0);
                t_rel.push_back(ms_since(t));
                const double fb = free_mib();
                back_pct.push_back(100.0 * (fb - fa) / (double) (n_rel * h / MiB));
                t = clk::now();
                if (!p.commit(n_rel)) {
                    g_fail++;
                    break;
                }
                t_com.push_back(ms_since(t));
            }
            printf("    release %zu GiB (%s): median %.1f ms, recommit median %.1f ms, sum %.1f ms; free memory returned at once: median %.1f%% (min %.1f%%)\n",
                   release_gib, one_call ? "one unmap call" : "one unmap per handle", median(t_rel), median(t_com), median(t_rel) + median(t_com),
                   median(back_pct), back_pct.empty() ? 0.0 : *std::min_element(back_pct.begin(), back_pct.end()));
        }
        // the recommitted upper end must work like the first commit
        {
            const size_t top = p.n_mapped * h;
            border_checks(p, top - 3 * h - 8192, std::min(2 * h + 4096, span), top - release_gib * GiB - h - 64, h_src, h_back, d_sum, (uint32_t) hm + 99u, "recommitted range");
        }

        CK(cudaDeviceSynchronize());
        const double fc = free_mib();
        t = clk::now();
        p.release(p.n_mapped, true);
        const double t_all = ms_since(t);
        const double fd = free_mib();
        CK(cudaDeviceSynchronize());
        const double fe = free_mib();
        CU(cuMemAddressFree(p.base, p.reserved));
        printf("    release all in %.1f ms: free %.0f -> %.0f MiB at once (%.1f%% of the committed bytes), %.0f MiB after a synchronize, %.0f MiB after the range is freed (start %.0f MiB)\n",
               t_all, fc, fd, 100.0 * (fd - fc) / (double) (commit_gib * 1024), fe, free_mib(), f0);
    }

    CK(cudaFree(d_sum));
    CK(cudaFreeHost(h_src));
    CK(cudaFreeHost(h_back));
    printf("\n%s (%d failed checks)\n", g_fail == 0 ? "ALL CHECKS PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
