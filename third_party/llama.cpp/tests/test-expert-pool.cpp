// T-DV-11 (first part): host-only test of llama_expert_pool (src/llama-expert-pool.{h,cpp}).
//
// A synthetic "model file" of known bytes (a pure function of the file position) holds 3 layers x 3 banks x 12 experts with slices of 100,003 bytes: not a multiple of the page, so the
// neighbouring slices share boundary pages. The test checks that acquire() makes exactly the asked slices resident and byte-exact at base + e * slice_bytes, that pins protect a
// slice from eviction, that the least recently used unpinned slice goes first, that an eviction leaves the neighbour that shares its boundary page intact, that a read of an evicted
// slice faults (no silent fallback), that a request that cannot fit fails loudly and pins nothing, that a read failure rolls back, and that the statistics add up.
#include "../src/llama-expert-pool.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#   include <windows.h>
#endif

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); failures++; } } while (0)

static inline uint8_t byte_at(uint64_t p) {
    uint64_t x = p * 0x9E3779B97F4A7C15ull;
    x ^= x >> 31;
    return (uint8_t) (x >> 9);
}

static std::string tmp_path(const char * name) {
    const char * t = getenv("TEMP");
    if (t == nullptr) t = getenv("TMPDIR");
    std::string p = t ? t : ".";
#if defined(_WIN32)
    p += "\\";
#else
    p += "/";
#endif
    return p + name;
}

static bool write_file(const std::string & path, uint64_t size) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) return false;
    std::vector<uint8_t> blk(1 << 20);
    for (uint64_t p = 0; p < size; p += blk.size()) {
        const uint64_t n = std::min<uint64_t>(blk.size(), size - p);
        for (uint64_t i = 0; i < n; ++i) blk[i] = byte_at(p + i);
        if (fwrite(blk.data(), 1, n, f) != n) { fclose(f); return false; }
    }
    return fclose(f) == 0;
}

static const int      N_LAYER = 3;
static const int      N_EXPERT = 12;
static const uint64_t SLICE = 100003;

// true when reading the byte at p raises an access violation (the slice is not resident)
static bool faults(const volatile char * p) {
#if defined(_WIN32)
    __try {
        volatile char c = *p;
        (void) c;
        return false;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return true;
    }
#else
    (void) p;
    return false;
#endif
}

static bool slice_ok(const llama_expert_pool & pool, const std::vector<std::array<llama_expert_pool::bank_desc, 3>> & banks, int layer, int e) {
    for (int k = 0; k < 3; ++k) {
        const char * s = pool.base(layer, k) + (uint64_t) e * pool.slice_bytes(layer, k);
        const uint64_t off = banks[(size_t) layer][(size_t) k].offset + (uint64_t) e * SLICE;
        for (uint64_t i = 0; i < SLICE; ++i) {
            if ((uint8_t) s[i] != byte_at(off + i)) {
                fprintf(stderr, "slice (layer %d, bank %d, expert %d) differs at byte %llu\n", layer, k, e, (unsigned long long) i);
                return false;
            }
        }
    }
    return true;
}

int main() {
    const std::string path = tmp_path("expert-pool-test.bin");
    const uint64_t bank_bytes = SLICE * N_EXPERT;
    const uint64_t file_size  = (uint64_t) N_LAYER * 3 * bank_bytes + 4097;
    // declared before the pool, so it runs after the pool has closed the file
    struct remove_on_exit_t {
        const std::string & p;
        ~remove_on_exit_t() { remove(p.c_str()); }
    } remove_on_exit { path };
    if (!write_file(path, file_size)) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        return 2;
    }
    std::vector<std::array<llama_expert_pool::bank_desc, 3>> banks((size_t) N_LAYER);
    for (int l = 0; l < N_LAYER; ++l) {
        for (int k = 0; k < 3; ++k) {
            banks[(size_t) l][(size_t) k].file        = 0;
            banks[(size_t) l][(size_t) k].offset      = (uint64_t) (l * 3 + k) * bank_bytes + 17;       // deliberately not aligned
            banks[(size_t) l][(size_t) k].slice_bytes = SLICE;
        }
    }
    const uint64_t per_expert = 3 * SLICE;

    bool direct = true;
    {
        llama_expert_source probe;
        llama_expert_source::config sc;
        sc.n_readers = 1;
        std::string err;
        std::vector<char> probe_buf(8192 + 4096);
        void * al = (void *) (((uintptr_t) probe_buf.data() + 4095) / 4096 * 4096);
        llama_expert_source::request r;
        r.file = 0; r.offset = 0; r.length = 4096; r.dst = al; r.dst_cap = 4096;
        if (!probe.open({ path }, sc, err) || !probe.read(&r, 1, err)) {
            fprintf(stderr, "note: unbuffered reads are not available here (%s); the test runs buffered\n", err.c_str());
            direct = false;
        }
    }

    llama_expert_pool pool;
    llama_expert_pool::config cfg;
    cfg.capacity_bytes = per_expert * 5;              // five experts
    cfg.n_readers = 2;
    cfg.direct = direct;
    std::string err;
    CHECK(pool.open({ path }, N_LAYER, N_EXPERT, banks, cfg, err), "open: %s", err.c_str());
    if (!pool.is_open()) {
        return 1;
    }

    // a fresh pool holds nothing: the reserved range is not backed
    CHECK(!pool.resident(0, 3), "fresh pool reports resident");
    CHECK(faults(pool.base(0, 0) + 3 * SLICE), "an unloaded slice must fault, it read fine");

    // load three experts of layer 0, byte-exact; a repeated id is pinned twice
    {
        const int32_t ids[] = { 3, 4, 3, 9 };
        CHECK(pool.acquire(0, ids, 4, err), "acquire: %s", err.c_str());
        CHECK(slice_ok(pool, banks, 0, 3) && slice_ok(pool, banks, 0, 4) && slice_ok(pool, banks, 0, 9), "loaded slices are not byte-exact");
        CHECK(pool.resident(0, 3) && pool.resident(0, 4) && pool.resident(0, 9) && !pool.resident(0, 5), "residency after the first acquire");
        auto st = pool.get_stats();
        CHECK(st.loads == 3 && st.resident_bytes == 3 * per_expert, "stats after the first acquire: loads %llu resident %llu", (unsigned long long) st.loads, (unsigned long long) st.resident_bytes);
        CHECK(st.committed_bytes >= st.resident_bytes - 6 * 4096, "committed %llu below the resident bytes", (unsigned long long) st.committed_bytes);
    }

    // expert 3 is pinned twice: one release leaves it pinned, so filling the pool must evict others first
    {
        const int32_t one[] = { 3 };
        pool.release(0, one, 1);                       // 3 still has one pin; 4 and 9 and the second 3 are pinned from the first acquire
        const int32_t fill[] = { 1, 2 };
        CHECK(pool.acquire(0, fill, 2, err), "acquire fill: %s", err.c_str());       // 5 resident = capacity, nothing evicted yet
        CHECK(pool.get_stats().evictions == 0, "premature eviction");
        // everything but 1 and 2 is still pinned: a sixth expert does not fit and must fail loudly, pinning nothing
        const int32_t six[] = { 7 };
        CHECK(!pool.acquire(0, six, 1, err) && err.find("every resident slice is pinned") != std::string::npos, "an unfittable request must fail loudly (%s)", err.c_str());
        CHECK(!pool.resident(0, 7), "a failed request left a slice resident");
        const int32_t rel12[] = { 1, 2 };
        pool.release(0, rel12, 2);                     // 1 and 2 are now evictable
    }

    // LRU: 1 was used before 2 (acquired in that order); a new expert evicts 1 first, and a neighbour of an evicted slice that shares its boundary page stays intact
    {
        const int32_t nine[] = { 5 };
        CHECK(pool.acquire(0, nine, 1, err), "acquire 5: %s", err.c_str());
        CHECK(!pool.resident(0, 1) && pool.resident(0, 2), "LRU: expert 1 must have been evicted, 2 kept");
        CHECK(faults(pool.base(0, 0) + 1 * SLICE + 10), "an evicted slice must fault");
        CHECK(slice_ok(pool, banks, 0, 2), "the neighbour of an evicted slice (shared boundary page) lost bytes");
        CHECK(pool.get_stats().evictions == 1, "evictions %llu", (unsigned long long) pool.get_stats().evictions);
        pool.release(0, nine, 1);
        // expert 1 loads again, byte-exact
        const int32_t one[] = { 1 };
        // everything evictable except pinned 3 (one pin), 4, 9: capacity 5 holds 3, 4, 9, 2, 5 -> 2 is the LRU unpinned
        CHECK(pool.acquire(0, one, 1, err) && slice_ok(pool, banks, 0, 1), "reload of expert 1: %s", err.c_str());
        CHECK(!pool.resident(0, 2), "LRU: expert 2 must have been evicted for the reload");
        pool.release(0, one, 1);
    }

    // another layer is addressed independently
    {
        const int32_t ids[] = { 0, 11 };
        // the three pinned experts (3, 4, 9) of layer 0 stay; 5 and 1 are evictable
        CHECK(pool.acquire(2, ids, 2, err), "layer 2: %s", err.c_str());
        CHECK(slice_ok(pool, banks, 2, 0) && slice_ok(pool, banks, 2, 11), "layer 2 slices differ (the last expert of the last bank touches the end of the data)");
        pool.release(2, ids, 2);
    }

    // a request for a repeated id of an absent expert counts its pins once per occurrence
    {
        const int32_t ids[] = { 6, 6 };
        const int32_t four[] = { 6 };
        // evictable: 5, 1 (and layer 2's two) - enough room
        CHECK(pool.acquire(1, ids, 2, err), "repeated id: %s", err.c_str());
        pool.release(1, four, 1);                      // one pin left: the slice must survive an eviction round
        const int32_t more[] = { 0, 1, 2, 3 };
        const bool got = pool.acquire(1, more, 4, err);     // needs 4 more slices: only unpinned ones can go
        if (got) {
            CHECK(pool.resident(1, 6), "a slice with a pin left was evicted");
            pool.release(1, more, 4);
        }
        pool.release(1, four, 1);
    }

    // a read failure rolls back: the file disappears (the readers open their handles lazily, so nothing holds it)
    {
        llama_expert_pool p2;
        llama_expert_pool::config c2 = cfg;
        const std::string path2 = tmp_path("expert-pool-test-vanish.bin");
        CHECK(write_file(path2, file_size), "write vanish file");
        std::string e2;
        CHECK(p2.open({ path2 }, N_LAYER, N_EXPERT, banks, c2, e2), "open vanish pool: %s", e2.c_str());
        remove(path2.c_str());
        const int32_t ids[] = { 2, 3 };
        CHECK(!p2.acquire(0, ids, 2, e2) && e2.find("expert-pool-test-vanish.bin") != std::string::npos, "a read failure must fail loudly and name the file (%s)", e2.c_str());
        CHECK(!p2.resident(0, 2) && !p2.resident(0, 3), "a failed read left a slice resident");
        CHECK(p2.get_stats().committed_bytes == 0 && p2.get_stats().resident_bytes == 0, "a failed read left committed pages (%llu)", (unsigned long long) p2.get_stats().committed_bytes);
        CHECK(faults(p2.base(0, 0) + 2 * SLICE), "a rolled-back slice must fault");
    }

    // exclusive tiers: put makes a slice resident from memory (evicting if needed), drop gives it back, compare checks bytes against the file
    {
        llama_expert_pool p3;
        llama_expert_pool::config c3 = cfg;
        c3.capacity_bytes = per_expert * 3;
        std::string e3;
        CHECK(p3.open({ path }, N_LAYER, N_EXPERT, banks, c3, e3), "open put pool: %s", e3.c_str());
        auto bytes_of = [&](int layer, int e, std::vector<std::vector<char>> & v, const void * (&src)[3]) {
            v.assign(3, std::vector<char>((size_t) SLICE));
            for (int k = 0; k < 3; ++k) {
                const uint64_t off = banks[(size_t) layer][(size_t) k].offset + (uint64_t) e * SLICE;
                for (uint64_t i = 0; i < SLICE; ++i) v[(size_t) k][(size_t) i] = (char) byte_at(off + i);
                src[k] = v[(size_t) k].data();
            }
        };
        std::vector<std::vector<char>> va, vb;
        const void * sa[3];
        const void * sb[3];
        bytes_of(1, 4, va, sa);
        CHECK(p3.put(1, 4, sa, e3), "put: %s", e3.c_str());
        CHECK(p3.resident(1, 4) && slice_ok(p3, banks, 1, 4), "a put slice is not resident and byte-exact");
        CHECK(p3.put(1, 4, sa, e3) && p3.get_stats().put_resident == 1 && p3.get_stats().puts == 1, "a second put must leave the slice");
        bool same = false;
        CHECK(p3.compare(1, 4, sa, same, e3) && same, "compare of the right bytes: %s", e3.c_str());
        bytes_of(1, 5, vb, sb);
        CHECK(p3.compare(1, 4, sb, same, e3) && !same, "compare of wrong bytes must differ");
        // the neighbour shares a boundary page: dropping 5 leaves 4 intact
        CHECK(p3.put(1, 5, sb, e3) && p3.drop(1, 5), "put and drop the neighbour: %s", e3.c_str());
        CHECK(!p3.resident(1, 5) && slice_ok(p3, banks, 1, 4), "drop of the neighbour damaged the slice that stays");
        CHECK(faults(p3.base(1, 0) + 5 * SLICE + 50000), "a dropped slice must fault");
        CHECK(!p3.drop(1, 5), "a second drop must report false");
        const int32_t pin[] = { 4 };
        CHECK(p3.acquire(1, pin, 1, e3), "pin: %s", e3.c_str());
        CHECK(!p3.drop(1, 4) && p3.resident(1, 4), "a pinned slice must not be dropped");
        p3.release(1, pin, 1);
        CHECK(p3.drop(1, 4), "drop after release");
        CHECK(p3.get_stats().resident_bytes == 0 && p3.get_stats().committed_bytes == 0 && p3.get_stats().drops == 2, "stats after the drops: resident %llu committed %llu",
              (unsigned long long) p3.get_stats().resident_bytes, (unsigned long long) p3.get_stats().committed_bytes);
        // a put into a full pool evicts the least recently used slice
        for (int e = 0; e < 4; ++e) {
            std::vector<std::vector<char>> v;
            const void * s[3];
            bytes_of(0, e, v, s);
            CHECK(p3.put(0, e, s, e3), "fill put %d: %s", e, e3.c_str());
        }
        CHECK(!p3.resident(0, 0) && p3.resident(0, 3) && p3.get_stats().evictions == 1, "put must evict the least recently used slice");
    }

    // invalid requests
    {
        const int32_t bad[] = { 12 };
        CHECK(!pool.acquire(0, bad, 1, err), "an out-of-range expert id must be refused");
        const int32_t ok1[] = { 0 };
        CHECK(!pool.acquire(7, ok1, 1, err), "an out-of-range layer must be refused");
    }

    pool.close();
    CHECK(!pool.is_open(), "close");

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    printf("test-expert-pool: ok (%s reads)\n", direct ? "unbuffered" : "buffered");
    return 0;
}
