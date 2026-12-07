// Host-only proof of llama_page_locker (src/llama-expert-lock.h): the page-set arithmetic, the choice of experts, the movement of the locked set (shared boundary pages, a range that
// spans two mappings, a refusal, an early stop), and on Windows the real calls on a mapped file: locked pages stay in the working set through the whole-process trim. No model, no GPU.

#include "../src/llama-expert-lock.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#endif

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++n_fail; } } while (0)

static llama_page_runs runs(std::initializer_list<std::pair<uint64_t, uint64_t>> l) {
    return llama_page_runs(l);
}

static void test_runs() {
    llama_page_runs r = runs({ { 10, 12 }, { 0, 3 }, { 3, 5 }, { 11, 20 }, { 7, 7 } });
    llama_page_runs_normalize(r);
    CHECK(r == runs({ { 0, 5 }, { 10, 20 } }));
    CHECK(llama_page_runs_count(r) == 15);
    CHECK(llama_page_runs_minus(r, runs({})) == r);
    CHECK(llama_page_runs_minus(runs({}), r).empty());
    CHECK(llama_page_runs_minus(r, r).empty());
    CHECK(llama_page_runs_minus(r, runs({ { 2, 12 } })) == runs({ { 0, 2 }, { 12, 20 } }));
    CHECK(llama_page_runs_minus(r, runs({ { 1, 2 }, { 3, 4 }, { 15, 30 } })) == runs({ { 0, 1 }, { 2, 3 }, { 4, 5 }, { 10, 15 } }));
    CHECK(llama_page_runs_covers(r, 0, 5));
    CHECK(llama_page_runs_covers(r, 11, 19));
    CHECK(!llama_page_runs_covers(r, 4, 11));
    CHECK(!llama_page_runs_covers(r, 20, 21));
    CHECK(!llama_page_runs_covers(runs({ { 5, 6 } }), 0, 1));
}

static void test_choose() {
    const double   score[6]    = { 0.9, 0.8, 0.5, 0.3, 0.001, 0.7 };
    const uint8_t  excluded[6] = { 0, 1, 0, 0, 0, 0 };
    uint8_t        held[6]     = { 0, 0, 0, 0, 0, 0 };
    const uint64_t cost[6]     = { 10, 10, 10, 10, 10, 10 };
    llama_expert_lock_query q;
    q.n = 6; q.score = score; q.excluded = excluded; q.held = held; q.cost = cost;
    q.budget = 30; q.max_new = 1000; q.min_score = 0.005; q.keep_factor = 1.25;
    CHECK(llama_expert_lock_choose(q) == (std::vector<uint32_t>{ 0, 5, 2 }));          // best first, the excluded one skipped
    q.budget = 1000;
    CHECK(llama_expert_lock_choose(q) == (std::vector<uint32_t>{ 0, 5, 2, 3 }));       // the one below min_score is left out
    q.budget = 30; q.max_new = 10;
    CHECK(llama_expert_lock_choose(q) == (std::vector<uint32_t>{ 0 }));                // one new expert per call
    held[3] = 1; held[2] = 1;
    CHECK(llama_expert_lock_choose(q) == (std::vector<uint32_t>{ 0, 2, 3 }));          // the new best one enters, held ones fill the rest
    q.max_new = 1000;
    held[2] = 0; held[3] = 0; held[2] = 1;                                             // 0.5 * 1.25 = 0.625 < 0.7: the better newcomer wins the last place
    q.budget = 20;
    CHECK(llama_expert_lock_choose(q) == (std::vector<uint32_t>{ 0, 5 }));
    q.keep_factor = 1.5;                                                               // 0.5 * 1.5 = 0.75 > 0.7: hysteresis keeps the held one
    CHECK(llama_expert_lock_choose(q) == (std::vector<uint32_t>{ 0, 2 }));
    q.budget = 0;
    CHECK(llama_expert_lock_choose(q).empty());
}

// a fake OS: a set of locked pages without nesting, optional refusals
struct fake_os {
    std::set<uint64_t> pages;
    uint64_t boundary = 0;        // a call that spans this page number is refused (two mappings)
    uint64_t bad      = ~0ull;    // a call that contains this page is refused
    uint64_t largest  = 0;
    int      n_prefetch = 0;
    llama_page_lock_ops ops() {
        llama_page_lock_ops o;
        o.lock = [this](uint64_t a, uint64_t n) {
            const uint64_t f = a / 100, l = (a + n) / 100;
            if ((boundary != 0 && f < boundary && l > boundary) || (bad >= f && bad < l)) {
                return false;
            }
            largest = std::max<uint64_t>(largest, l - f);
            for (uint64_t p = f; p < l; ++p) { pages.insert(p); }
            return true;
        };
        o.unlock = [this](uint64_t a, uint64_t n) {
            const uint64_t f = a / 100, l = (a + n) / 100;
            if (boundary != 0 && f < boundary && l > boundary) {
                return false;
            }
            for (uint64_t p = f; p < l; ++p) {
                if (pages.erase(p) != 1) { fprintf(stderr, "FAIL: unlock of a page that is not locked\n"); ++n_fail; }
            }
            return true;
        };
        o.prefetch = [this](uint64_t, uint64_t) { ++n_prefetch; };
        return o;
    }
    llama_page_runs as_runs() const {
        llama_page_runs r;
        for (uint64_t p : pages) { r.push_back({ p, p + 1 }); }
        llama_page_runs_normalize(r);
        return r;
    }
};

static const std::function<bool()> never = [] { return false; };

static void test_locker() {
    fake_os os;
    {
        llama_page_locker lk(os.ops(), 100, 400);      // 100-byte pages, at most 4 pages per call
        CHECK(lk.apply(runs({ { 0, 10 }, { 20, 22 } }), never));
        CHECK(lk.held() == runs({ { 0, 10 }, { 20, 22 } }));
        CHECK(os.as_runs() == lk.held());
        CHECK(os.largest <= 4 && os.n_prefetch == 4);
        CHECK(lk.last_locked_pages() == 12 && lk.last_unlocked_pages() == 0);
        // two "experts" share page 9: dropping one of them must keep the shared page locked, and never unlock a page twice
        CHECK(lk.apply(runs({ { 9, 15 } }), never));
        CHECK(os.as_runs() == runs({ { 9, 15 } }) && lk.held() == os.as_runs());
        CHECK(lk.last_locked_pages() == 5 && lk.last_unlocked_pages() == 11);
        CHECK(lk.apply(runs({ { 9, 15 } }), never));
        CHECK(lk.last_locked_pages() == 0 && lk.last_unlocked_pages() == 0);
    }
    CHECK(os.pages.empty());                           // the destructor releases everything

    os = fake_os();
    os.boundary = 6;                                   // a call may not span pages 5 | 6
    {
        llama_page_locker lk(os.ops(), 100, 1600);
        CHECK(lk.apply(runs({ { 0, 16 } }), never));
        CHECK(lk.held() == runs({ { 0, 16 } }) && os.as_runs() == lk.held());
        lk.release_all();
        CHECK(os.pages.empty() && lk.held().empty());
    }

    os = fake_os();
    os.bad = 7;                                        // one page is refused: apply says so and keeps what it has
    {
        llama_page_locker lk(os.ops(), 100, 400);
        CHECK(!lk.apply(runs({ { 0, 16 } }), never));
        CHECK(lk.held() == os.as_runs() && lk.held() == runs({ { 0, 7 } }));
    }
    CHECK(os.pages.empty());

    os = fake_os();
    {
        llama_page_locker lk(os.ops(), 100, 400);
        int calls = 0;
        CHECK(lk.apply(runs({ { 0, 16 } }), [&calls] { return ++calls > 2; }));        // stopped after two calls
        CHECK(lk.held() == runs({ { 0, 8 } }) && os.as_runs() == lk.held());
        CHECK(lk.apply(runs({ { 0, 16 } }), never));
        CHECK(lk.held() == runs({ { 0, 16 } }) && lk.last_locked_pages() == 8);
    }
}

#ifdef _WIN32
static bool page_locked(const void * p, bool * in_ws) {
    PSAPI_WORKING_SET_EX_INFORMATION w = {};
    w.VirtualAddress = (PVOID) p;
    if (!QueryWorkingSetEx(GetCurrentProcess(), &w, sizeof(w))) {
        fprintf(stderr, "QueryWorkingSetEx failed\n");
        ++n_fail;
        return false;
    }
    *in_ws = w.VirtualAttributes.Valid != 0;
    return w.VirtualAttributes.Valid != 0 && w.VirtualAttributes.Locked != 0;
}

static void test_os() {
    const uint64_t MiB = 1 << 20;
    char dir[MAX_PATH] = {}, path[MAX_PATH] = {};
    CHECK(GetTempPathA(MAX_PATH, dir) != 0);
    CHECK(GetTempFileNameA(dir, "lck", 0, path) != 0);
    HANDLE f = CreateFileA(path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    CHECK(f != INVALID_HANDLE_VALUE);
    std::vector<char> buf(MiB, 7);
    for (int i = 0; i < 48; ++i) {
        DWORD n = 0;
        CHECK(WriteFile(f, buf.data(), (DWORD) buf.size(), &n, nullptr) && n == buf.size());
    }
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CHECK(m != nullptr);
    const char * base = (const char *) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    CHECK(base != nullptr);
    if (base != nullptr) {
        const uint64_t page = llama_page_lock_os_page_bytes();
        std::string err;
        CHECK(llama_page_lock_os_reserve(40 * MiB, err));
        if (!err.empty()) {
            fprintf(stderr, "reserve: %s\n", err.c_str());
        }
        const uint64_t p0 = (uint64_t) (uintptr_t) base / page;
        const uint64_t per_mib = MiB / page;
        llama_page_locker lk(llama_page_lock_os_ops(), page, 8 * MiB);
        CHECK(lk.apply(runs({ { p0, p0 + 24 * per_mib } }), never));
        volatile char sink = 0;
        for (uint64_t o = 32 * MiB; o < 40 * MiB; o += page) {
            sink = sink + base[o];                     // touched, not locked
        }
        CHECK(SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1) != 0);
        bool in_ws = false;
        CHECK(page_locked(base, &in_ws));
        CHECK(page_locked(base + 24 * MiB - page, &in_ws));
        CHECK(!page_locked(base + 32 * MiB, &in_ws));
        CHECK(!in_ws);                                 // the trim took the unlocked pages
        // move the set: the first 8 MiB leave it, 8 MiB enter
        CHECK(lk.apply(runs({ { p0 + 8 * per_mib, p0 + 32 * per_mib } }), never));
        CHECK(!page_locked(base, &in_ws));
        CHECK(page_locked(base + 8 * MiB, &in_ws));
        CHECK(page_locked(base + 32 * MiB - page, &in_ws));
        lk.release_all();
        CHECK(!page_locked(base + 8 * MiB, &in_ws));
        UnmapViewOfFile(base);
    }
    if (m != nullptr) {
        CloseHandle(m);
    }
    if (f != INVALID_HANDLE_VALUE) {
        CloseHandle(f);
    }
}
#endif

int main() {
    test_runs();
    test_choose();
    test_locker();
#ifdef _WIN32
    test_os();
#else
    fprintf(stderr, "test-expert-lock: the OS part runs on Windows only\n");
#endif
    if (n_fail != 0) {
        fprintf(stderr, "test-expert-lock: %d checks FAILED\n", n_fail);
        return EXIT_FAILURE;
    }
    printf("test-expert-lock: all checks passed\n");
    return EXIT_SUCCESS;
}
