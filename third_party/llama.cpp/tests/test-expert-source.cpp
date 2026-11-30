// T-DV-04: host-only test of llama_expert_source (src/llama-expert-source.{h,cpp}).
//
// A synthetic file of known bytes (a pure function of the position, so no second copy is needed to compare against) is read through the reader
// with 1, 2 and 4 readers: 1,000 random extents (1 byte .. 3 MiB, any alignment, some touching the end of the file whose widened extent runs past
// it), aligned extents, per-request callbacks, and every refusal / failure of the contract: bad file index, extent beyond the end, destination too
// small or misaligned, a file that disappeared before its first read, an unknown batch. A refused batch must queue nothing.
#include "../src/llama-expert-source.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); failures++; } } while (0)

static inline uint8_t byte_at(uint64_t p) {
    uint64_t x = p * 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    return (uint8_t) (x >> 11);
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

struct buf_set {
    std::vector<void *> p;
    ~buf_set() { for (void * x : p) aligned_free(x); }
    void * make(size_t n) { void * x = aligned_buf(n ? n : 4096); p.push_back(x); return x; }
};

static bool verify(const llama_expert_source::request & r) {
    const uint8_t * got = (const uint8_t *) r.dst + r.skew;
    for (uint64_t i = 0; i < r.length; ++i) {
        if (got[i] != byte_at(r.offset + i)) {
            fprintf(stderr, "mismatch at extent offset %llu + %llu\n", (unsigned long long) r.offset, (unsigned long long) i);
            return false;
        }
    }
    return true;
}

static llama_expert_source::request make_req(buf_set & bs, int file, uint64_t off, uint64_t len) {
    llama_expert_source::request r;
    r.file = file; r.offset = off; r.length = len;
    r.dst_cap = llama_expert_source::aligned_len(off, len);
    r.dst = bs.make((size_t) r.dst_cap);
    return r;
}

static void test_reads(const std::string & path, uint64_t fsize, bool direct) {
    for (int readers : { 1, 2, 4 }) {
        llama_expert_source src;
        llama_expert_source::config cfg;
        cfg.n_readers = readers;
        cfg.direct = direct;
        std::string err;
        CHECK(src.open({ path }, cfg, err), "open (readers %d): %s", readers, err.c_str());
        if (!src.is_open()) return;

        std::mt19937_64 rng(1234 + readers);
        buf_set bs;
        std::vector<llama_expert_source::request> reqs;
        for (int i = 0; i < 1000; ++i) {
            const uint64_t len = 1 + rng() % (3u << 20) / (1 + (rng() % 4) * 64);   // mostly small, some MiB
            const uint64_t off = rng() % (fsize - len);
            reqs.push_back(make_req(bs, 0, off, len));
        }
        // the edges: the last bytes of the file (the widened extent runs past the end), the whole file's first 4 KiB, one aligned block pair
        reqs.push_back(make_req(bs, 0, fsize - 100, 100));
        reqs.push_back(make_req(bs, 0, fsize - 1, 1));
        reqs.push_back(make_req(bs, 0, 0, 4096));
        reqs.push_back(make_req(bs, 0, 8192, 8192));
        reqs.push_back(make_req(bs, 0, 4095, 2));              // straddles a sector boundary
        reqs.push_back(make_req(bs, 0, 0, fsize));             // the whole file in one request

        std::atomic<int> cb_n{0};
        std::vector<int> cb_seen(reqs.size(), 0);
        const uint64_t id = src.submit(reqs.data(), reqs.size(), err, [&](llama_expert_source::request & r) {
            const size_t idx = (size_t) (&r - reqs.data());
            cb_seen[idx] += 1;
            cb_n.fetch_add(1);
        });
        CHECK(id != 0, "submit: %s", err.c_str());
        CHECK(src.wait(id, err), "wait: %s", err.c_str());
        CHECK(cb_n.load() == (int) reqs.size(), "callbacks %d, requests %zu", cb_n.load(), reqs.size());
        size_t mis = 0, bad_cb = 0, bad_status = 0;
        for (size_t i = 0; i < reqs.size(); ++i) {
            bad_cb += cb_seen[i] != 1;
            bad_status += reqs[i].status != 0;
            if (!verify(reqs[i])) mis++;
        }
        CHECK(mis == 0, "%zu of %zu extents differ (readers %d, direct %d)", mis, reqs.size(), readers, direct ? 1 : 0);
        CHECK(bad_cb == 0, "%zu requests did not get exactly one callback", bad_cb);
        CHECK(bad_status == 0, "%zu requests not status 0", bad_status);
        CHECK(reqs[reqs.size() - 6].skew == (fsize - 100) % 4096, "skew of the tail extent");
        CHECK(reqs[reqs.size() - 4].skew == 0, "aligned extent has skew 0");
        const auto st = src.get_stats();
        CHECK(st.n_requests == reqs.size() && st.n_failed == 0, "stats: %llu requests, %llu failed", (unsigned long long) st.n_requests, (unsigned long long) st.n_failed);
        uint64_t wanted = 0;
        for (auto & r : reqs) wanted += r.length;
        CHECK(st.bytes >= wanted, "device bytes %llu below the wanted %llu", (unsigned long long) st.bytes, (unsigned long long) wanted);

        // a second batch on the same source reuses the readers (and wait() on a collected batch is refused)
        std::vector<llama_expert_source::request> again;
        again.push_back(make_req(bs, 0, 12345, 777));
        CHECK(src.read(again.data(), again.size(), err) && verify(again[0]), "second batch: %s", err.c_str());
        CHECK(!src.wait(id, err), "wait on an already collected batch must fail");
        src.close();
        CHECK(!src.is_open(), "close");
    }
}

static void test_refusals(const std::string & path, uint64_t fsize, bool direct) {
    llama_expert_source src;
    llama_expert_source::config cfg;
    cfg.n_readers = 2;
    cfg.direct = direct;
    std::string err;
    CHECK(src.open({ path }, cfg, err), "open: %s", err.c_str());
    buf_set bs;

    const uint64_t before = src.get_stats().n_requests;
    {
        auto r = make_req(bs, 3, 0, 100);
        CHECK(src.submit(&r, 1, err) == 0 && err.find("bad file index") != std::string::npos, "bad file index must be refused (%s)", err.c_str());
    }
    {
        auto r = make_req(bs, 0, fsize - 10, 11);
        CHECK(src.submit(&r, 1, err) == 0 && err.find("beyond the end") != std::string::npos, "extent beyond the end must be refused (%s)", err.c_str());
    }
    {
        auto r = make_req(bs, 0, 0, 0);
        CHECK(src.submit(&r, 1, err) == 0, "an empty extent must be refused");
    }
    {
        auto r = make_req(bs, 0, 100, 5000);
        r.dst_cap -= 1;
        CHECK(src.submit(&r, 1, err) == 0 && err.find("destination holds") != std::string::npos, "a destination one byte too small must be refused (%s)", err.c_str());
    }
    if (direct) {
        auto r = make_req(bs, 0, 100, 5000);
        r.dst = (char *) r.dst + 8;
        r.dst_cap = llama_expert_source::aligned_len(r.offset, r.length);
        CHECK(src.submit(&r, 1, err) == 0 && err.find("aligned") != std::string::npos, "a misaligned destination must be refused (%s)", err.c_str());
    }
    {
        // one bad request refuses the whole batch and queues nothing: the good one is not read
        std::vector<llama_expert_source::request> two;
        two.push_back(make_req(bs, 0, 0, 100));
        two.push_back(make_req(bs, 0, fsize, 1));
        CHECK(src.submit(two.data(), two.size(), err) == 0, "a batch with a bad request must be refused whole");
        CHECK(two[0].status == 0, "a refused batch must not touch its requests");
    }
    CHECK(src.get_stats().n_requests == before, "refused batches must not queue work");
    CHECK(!src.wait(999, err), "unknown batch id");
    src.close();

    llama_expert_source none;
    CHECK(!none.open({ tmp_path("expert-source-test-no-such-file.bin") }, cfg, err) && err.find("cannot open") != std::string::npos, "a missing file must fail open (%s)", err.c_str());
    CHECK(!none.open({}, cfg, err), "an empty file list must fail open");
}

static void test_vanished_file(bool direct) {
    const std::string path = tmp_path("expert-source-test-vanish.bin");
    CHECK(write_file(path, 1 << 20), "write vanish file");
    llama_expert_source src;
    llama_expert_source::config cfg;
    cfg.n_readers = 1;
    cfg.direct = direct;
    std::string err;
    CHECK(src.open({ path }, cfg, err), "open: %s", err.c_str());
    remove(path.c_str());
    buf_set bs;
    auto r = make_req(bs, 0, 0, 4096);
    const bool ok = src.read(&r, 1, err);
    CHECK(!ok && r.status != 0 && err.find("expert-source-test-vanish.bin") != std::string::npos, "a vanished file must fail loudly and name the file (%s)", err.c_str());
    CHECK(src.get_stats().n_failed == 1, "failed request counted");
    src.close();
}

int main() {
    const std::string path = tmp_path("expert-source-test.bin");
    const uint64_t fsize = 96ull * 1024 * 1024 + 777;
    if (!write_file(path, fsize)) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        return 2;
    }
    // unbuffered first (the production mode); a file system that refuses it falls back to buffered reads, said out loud
    bool direct = true;
    {
        llama_expert_source probe;
        llama_expert_source::config cfg;
        cfg.n_readers = 1;
        std::string err;
        buf_set bs;
        auto r = make_req(bs, 0, 0, 4096);
        if (!probe.open({ path }, cfg, err) || !probe.read(&r, 1, err)) {
            fprintf(stderr, "note: unbuffered reads are not available here (%s); the test runs buffered\n", err.c_str());
            direct = false;
        }
    }
    printf("mode: %s\n", direct ? "unbuffered" : "buffered");
    test_reads(path, fsize, direct);
    test_refusals(path, fsize, direct);
    test_vanished_file(direct);
    remove(path.c_str());

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    printf("test-expert-source: ok\n");
    return 0;
}
