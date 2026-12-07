// Bench for llama_expert_source (T-DV-04) on the real expert tensors of a split GGUF. No CUDA: the destinations are ordinary 4 KiB aligned
// heap buffers; the reader's ceiling does not depend on who owns the destination.
//
//   expert-source-bench --layers 4 --chunk-mib 64 --readers 3 shard1.gguf shard2.gguf ...        whole banks, cut into chunks
//   expert-source-bench --mode experts --n 240 --readers 3 --n-expert 384 shard1.gguf ...         240 random experts, 3 reads each (one decode token's misses)
//
// Prints GB/s over the device-read bytes, the implied sweep time for 123.1 GiB, and per-request / per-expert latency percentiles.
// Only complete layers (all three banks present in the shards given) are used.
#include "../../third_party/llama.cpp/src/llama-expert-source.h"

#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)
#   include <malloc.h>
static void * aligned_buf(size_t n) { return _aligned_malloc(n, 4096); }
static void   aligned_free(void * p) { _aligned_free(p); }
#else
static void * aligned_buf(size_t n) { return aligned_alloc(4096, (n + 4095) / 4096 * 4096); }
static void   aligned_free(void * p) { free(p); }
#endif

struct bank { int file; uint64_t off; uint64_t bytes; };

int main(int argc, char ** argv) {
    std::string mode = "banks";
    int layers = 4, readers = 3, n_exp_req = 240, n_expert = 384;
    uint64_t chunk = 64ull << 20;
    bool direct = true;
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--mode") mode = next();
        else if (a == "--layers") layers = atoi(next().c_str());
        else if (a == "--chunk-mib") chunk = (uint64_t) atoi(next().c_str()) << 20;
        else if (a == "--readers") readers = atoi(next().c_str());
        else if (a == "--n") n_exp_req = atoi(next().c_str());
        else if (a == "--n-expert") n_expert = atoi(next().c_str());
        else if (a == "--buffered") direct = false;
        else shards.push_back(a);
    }
    if (shards.empty()) {
        fprintf(stderr, "usage: expert-source-bench [--mode banks|experts] [--layers N] [--chunk-mib M] [--readers R] [--n N] [--n-expert E] [--buffered] shard1.gguf ...\n");
        return 2;
    }

    // layer -> kind -> bank
    std::map<int, std::map<std::string, bank>> by_layer;
    for (size_t s = 0; s < shards.size(); ++s) {
        gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * g = gguf_init_from_file(shards[s].c_str(), gp);
        if (!g) { fprintf(stderr, "cannot read %s\n", shards[s].c_str()); return 1; }
        const size_t data0 = gguf_get_data_offset(g);
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
            const std::string name = gguf_get_tensor_name(g, i);
            int il = -1; char kind[8] = {0};
            const size_t pos = name.find("_exps.weight");
            // only the three routed banks: the name must END in _exps.weight (the shared-expert and router tensors share the prefix)
            if (pos != std::string::npos && pos + strlen("_exps.weight") == name.size() && sscanf(name.c_str(), "blk.%d.ffn_%7[a-z]", &il, kind) == 2) {
                by_layer[il][kind] = bank{ (int) s, data0 + gguf_get_tensor_offset(g, i), gguf_get_tensor_size(g, i) };
            }
        }
        gguf_free(g);
    }
    fprintf(stderr, "found banks for %zu layers\n", by_layer.size());
    std::vector<int> full;
    for (auto & kv : by_layer) {
        if (kv.second.size() == 3) full.push_back(kv.first);
    }
    if (full.empty()) { fprintf(stderr, "no layer with all three banks in the shards given\n"); return 1; }

    llama_expert_source src;
    llama_expert_source::config cfg;
    cfg.n_readers = readers;
    cfg.direct = direct;
    std::string err;
    if (!src.open(shards, cfg, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }

    std::vector<llama_expert_source::request> reqs;
    std::vector<void *> bufs;
    std::vector<int> group;                      // request -> expert index (experts mode)
    auto add = [&](int file, uint64_t off, uint64_t len, int grp) {
        llama_expert_source::request r;
        r.file = file; r.offset = off; r.length = len;
        r.dst_cap = llama_expert_source::aligned_len(off, len);
        void * p = aligned_buf((size_t) r.dst_cap);
        if (!p) { fprintf(stderr, "out of memory for %llu bytes\n", (unsigned long long) r.dst_cap); exit(1); }
        r.dst = p;
        bufs.push_back(p);
        reqs.push_back(r);
        group.push_back(grp);
    };

    std::mt19937_64 rng(7);
    uint64_t total = 0;
    if (mode == "banks") {
        const size_t step = std::max<size_t>(1, full.size() / (size_t) layers);
        for (size_t k = 0; k < full.size() && (int) (k / step) < layers; k += step) {
            for (const char * kind : { "gate", "up", "down" }) {
                const bank & b = by_layer[full[k]][kind];
                for (uint64_t o = 0; o < b.bytes; o += chunk) {
                    const uint64_t n = std::min<uint64_t>(chunk, b.bytes - o);
                    add(b.file, b.off + o, n, -1);
                    total += n;
                }
            }
        }
    } else {
        for (int e = 0; e < n_exp_req; ++e) {
            const int il = full[rng() % full.size()];
            const uint64_t ex = rng() % (uint64_t) n_expert;
            for (const char * kind : { "gate", "up", "down" }) {
                const bank & b = by_layer[il][kind];
                const uint64_t slice = b.bytes / (uint64_t) n_expert;
                add(b.file, b.off + ex * slice, slice, e);
                total += slice;
            }
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (!src.read(reqs.data(), reqs.size(), err)) { fprintf(stderr, "READ FAILED: %s\n", err.c_str()); return 1; }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    const auto st = src.get_stats();
    const double gbs = (double) total / wall / 1e9;
    printf("mode %s: %zu requests, %.2f GB wanted (%.2f GB read incl. alignment), %d readers, %s\n", mode.c_str(), reqs.size(), total / 1e9, st.bytes / 1e9, readers, direct ? "unbuffered" : "buffered");
    printf("wall %.3f s -> %.2f GB/s; 123.1 GiB sweep at this rate: %.1f s\n", wall, gbs, 123.1 * 1073741824.0 / 1e9 / gbs);

    if (mode == "banks") {
        std::vector<double> lat;
        for (auto & r : reqs) lat.push_back(r.seconds * 1000);
        std::sort(lat.begin(), lat.end());
        printf("per-chunk read ms: p50 %.2f p95 %.2f max %.2f\n", lat[lat.size() / 2], lat[(size_t) (lat.size() * 0.95)], lat.back());
    } else {
        std::vector<double> ex(n_exp_req, 0.0);
        for (size_t i = 0; i < reqs.size(); ++i) ex[(size_t) group[i]] += reqs[i].seconds * 1000;
        std::sort(ex.begin(), ex.end());
        printf("per-expert (3 reads) read ms on the reader threads, summed: p50 %.2f p95 %.2f max %.2f; wall per expert %.2f ms\n",
               ex[ex.size() / 2], ex[(size_t) (ex.size() * 0.95)], ex.back(), wall / n_exp_req * 1000);
    }
    for (void * p : bufs) aligned_free(p);
    return 0;
}
