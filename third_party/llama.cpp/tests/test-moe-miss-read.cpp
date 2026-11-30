// Host-only proof of src/llama-moe-miss-read.h: which experts are reported as not in memory, and which byte ranges are read for them. Windows only (the engine option needs Windows). No model, no GPU.

#include "../src/llama-moe-miss-read.h"

#include <cstdio>
#include <cstring>
#include <vector>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++n_fail; } } while (0)

int main() {
#ifdef _WIN32
    constexpr int    N_EXPERT   = 8;
    constexpr size_t UP_BYTES   = 64*4096 + 100;   // not a multiple of the page size, so that neighbour experts share pages as in a real file
    constexpr size_t DOWN_BYTES = 32*4096 + 300;

    // committed pages that were never touched are not in the working set
    auto alloc = [](size_t bytes) { return (char *) VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); };
    char * up   = alloc(N_EXPERT*UP_BYTES);
    char * gate = alloc(N_EXPERT*UP_BYTES);
    char * down = alloc(N_EXPERT*DOWN_BYTES);
    CHECK(up && gate && down);

    moe_lean::layer_banks lb;
    lb.up.data   = up;   lb.up.expert_bytes   = UP_BYTES;
    lb.gate.data = gate; lb.gate.expert_bytes = UP_BYTES;
    lb.down.data = down; lb.down.expert_bytes = DOWN_BYTES;

    auto touch = [&](int e) {
        memset(up   + e*UP_BYTES,   1, UP_BYTES);
        memset(gate + e*UP_BYTES,   1, UP_BYTES);
        memset(down + e*DOWN_BYTES, 1, DOWN_BYTES);
    };

    const int32_t ids[3] = { 0, 2, 5 };
    int32_t       out[3] = { -1, -1, -1 };

    CHECK(moe_miss_read::not_resident(lb, ids, 3, out) == 3);
    CHECK(out[0] == 0 && out[1] == 2 && out[2] == 5);

    touch(2);
    CHECK(moe_miss_read::not_resident(lb, ids, 3, out) == 2);
    CHECK(out[0] == 0 && out[1] == 5);

    // one bank of expert 5 only: still reported, because every bank must be in memory
    memset(up + 5*UP_BYTES, 1, UP_BYTES);
    CHECK(moe_miss_read::not_resident(lb, ids, 3, out) == 2);

    // all but the middle of the last bank of expert 5: still reported
    memset(gate + 5*UP_BYTES, 1, UP_BYTES);
    memset(down + 5*DOWN_BYTES, 1, DOWN_BYTES/4);
    memset(down + 6*DOWN_BYTES - DOWN_BYTES/4, 1, DOWN_BYTES/4);
    CHECK(moe_miss_read::not_resident(lb, ids, 3, out) == 2);

    touch(0);
    touch(5);
    CHECK(moe_miss_read::not_resident(lb, ids, 3, out) == 0);
    CHECK(moe_miss_read::not_resident(lb, ids, 0, out) == 0);
    CHECK(moe_miss_read::not_resident(lb, ids, moe_lean::MAX_U + 1, out) == -1);

    llama_memory_ranges mr;
    moe_miss_read::add_ranges(lb, 5, mr);
    CHECK(mr.size() == 3);
    CHECK(mr.size() == 3 && mr[0].addr == up + 5*UP_BYTES && mr[0].size == UP_BYTES);
    CHECK(mr.size() == 3 && mr[1].addr == gate + 5*UP_BYTES && mr[1].size == UP_BYTES);
    CHECK(mr.size() == 3 && mr[2].addr == down + 5*DOWN_BYTES && mr[2].size == DOWN_BYTES);

    VirtualFree(up, 0, MEM_RELEASE);
    VirtualFree(gate, 0, MEM_RELEASE);
    VirtualFree(down, 0, MEM_RELEASE);
#else
    CHECK(!moe_miss_read::SUPPORTED);
#endif
    if (n_fail == 0) {
        printf("test-moe-miss-read: OK\n");
    }
    return n_fail == 0 ? 0 : 1;
}
