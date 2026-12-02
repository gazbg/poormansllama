// Host-only proof of src/llama-moe-ahead.h: the choice of experts (bias, VRAM skip), the order of the read-ahead (nearest layer first), the chunks, that no chunk starts while a demand read runs,
// that a layer that asked drops its read-ahead, the counters and the bounded task queue. The residency check and the read are fakes: no memory behind the banks is touched. No model, no GPU.

#include "../src/llama-moe-ahead.h"

#include <chrono>
#include <cstdio>
#include <future>
#include <vector>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++n_fail; } } while (0)

static void test_choose() {
    const float   logit[6] = { 0.5f, 3.0f, 1.0f, 2.0f, -1.0f, 2.5f };
    const int32_t none[6]  = { -1, -1, -1, -1, -1, -1 };
    int32_t       out[moe_ahead::MAX_K];

    CHECK(moe_ahead::choose(logit, nullptr, moe_ahead::GATE_LOGIT, 6, none, 3, out) == 3);
    CHECK(out[0] == 1 && out[1] == 5 && out[2] == 3);

    const int32_t vram[6] = { -1, 7, -1, -1, -1, 0 };      // experts 1 and 5 are in the VRAM cache
    CHECK(moe_ahead::choose(logit, nullptr, moe_ahead::GATE_LOGIT, 6, vram, 2, out) == 2);
    CHECK(out[0] == 3 && out[1] == 2);

    const float bias[6] = { 0.0f, -5.0f, 0.0f, 0.0f, 4.0f, 0.0f };  // the bias moves expert 4 to the top and expert 1 to the bottom
    CHECK(moe_ahead::choose(logit, bias, moe_ahead::GATE_SQRT_SOFTPLUS, 6, none, 2, out) == 2);
    CHECK(out[0] == 4 && out[1] == 5);

    // only the top POOL scores are candidates: with all of them in the VRAM cache nothing is chosen
    std::vector<float>   many(32);
    std::vector<int32_t> in(32, -1);
    for (int e = 0; e < 32; ++e) {
        many[e] = (float) -e;
        in[e]   = e < moe_ahead::POOL ? 1 : -1;
    }
    CHECK(moe_ahead::choose(many.data(), nullptr, moe_ahead::GATE_LOGIT, 32, in.data(), 2, out) == 0);
}

namespace {
constexpr int    L = 4, E = 16, D = 32;
constexpr size_t BYTES = 1000, CHUNK = 256;     // 4 chunks per bank slice, 12 per expert

struct chunk_read {
    int    layer, bank, expert;
    size_t off, n;
};

struct fixture {
    std::vector<std::vector<char>> rw;
    moe_lean::layer_banks          lb[L];
    std::vector<float>             x;
    std::vector<int32_t>           vram;
    std::mutex                     mtx;
    std::vector<chunk_read>        reads;
    int                            block_at = -1;       // the read with this ordinal waits for `open`
    int                            block_at2 = -1;      // and the read with this one for `open2`
    bool                           all_absent = false;  // false: expert 14 is always in memory
    std::shared_future<void>       open, open2;
    std::shared_future<void>       absent_open;         // set: the residency check waits for it
    std::atomic<int>               n_started { 0 }, n_absent { 0 };

    static const char * base(int il, int b) { return (const char *) (uintptr_t) (0x10000000u + (unsigned) il*0x1000000u + (unsigned) b*0x100000u); }

    fixture() : x(D, 0.0f), vram((size_t) L*E, -1) {
        for (int il = 0; il < L; ++il) {
            std::vector<float> rows((size_t) E*D, 0.0f);
            for (int e = 0; e < E; ++e) {
                rows[(size_t) e*D + (e + il) % E] = 1.0f;       // expert e of layer il scores x[(e + il) % E]
            }
            rw.push_back(moe_lean::quantize_router_q8(rows.data(), E, D));
            moe_lean::bank * banks[3] = { &lb[il].up, &lb[il].gate, &lb[il].down };
            for (int b = 0; b < 3; ++b) {
                banks[b]->data         = base(il, b);
                banks[b]->expert_bytes = BYTES;
            }
        }
        for (int i = 0; i < E; ++i) {
            x[i] = (float) (E - i);                              // so the best experts of layer il are those with (e + il) % E = 0, 1, ...
        }
    }

    moe_ahead::config cfg(int h_read, int n_threads) {
        moe_ahead::config c;
        c.n_layer = L; c.n_expert = E; c.n_embd = D; c.h_read = h_read; c.k = 2; c.n_threads = n_threads; c.chunk = CHUNK;
        for (int il = 0; il < L; ++il) {
            c.router.push_back(rw[il].data());
            c.bias.push_back(nullptr);
        }
        c.lb     = lb;
        c.absent = [this](const moe_lean::layer_banks &, const int32_t * ids, int n, int32_t * out) {
            n_absent++;
            if (absent_open.valid()) {
                absent_open.wait();
            }
            int m = 0;
            for (int i = 0; i < n; ++i) {
                if (all_absent || ids[i] != 14) {
                    out[m++] = ids[i];
                }
            }
            return m;
        };
        c.read = [this](const char * p, size_t n) {
            const unsigned a = (unsigned) (uintptr_t) p - 0x10000000u;
            const int ordinal = n_started++;
            if (ordinal == block_at) {
                open.wait();
            } else if (ordinal == block_at2) {
                open2.wait();
            }
            std::lock_guard<std::mutex> lk(mtx);
            const size_t in_bank = a % 0x100000u;
            reads.push_back({ (int) (a/0x1000000u), (int) ((a % 0x1000000u)/0x100000u), (int) (in_bank/BYTES), in_bank % BYTES, n });
        };
        return c;
    }
};

template <class F> bool eventually(F f) {
    for (int i = 0; i < 2000; ++i) {
        if (f()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}
} // namespace

static void test_order_and_counts() {
    fixture f;
    f.vram[(size_t) 1*E + 15] = 3;                              // the best expert of layer 1 is in the VRAM cache
    moe_ahead::reader r(f.cfg(2, 1));

    r.demand_begin();
    r.score(0, 5, nullptr, 0);
    r.post(0, 5, f.x.data(), f.vram.data());
    CHECK(eventually([&]() { return r.get().h[2].predicted == 1; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(f.n_started.load() == 0);                              // nothing is read while a demand read runs
    r.demand_end();
    r.wait_idle();

    // layer 1 (experts 0 and 1) before layer 2 (expert 15; 14 is in memory), layer 3 is only predicted; every slice in 4 chunks
    const int want_layer[3] = { 1, 1, 2 }, want_expert[3] = { 0, 1, 15 };
    CHECK(f.reads.size() == 36);
    for (size_t i = 0; i < f.reads.size() && i < 36; ++i) {
        const chunk_read & c = f.reads[i];
        const size_t e = i/12, b = (i % 12)/4, k = i % 4;
        CHECK(c.layer == want_layer[e] && c.expert == want_expert[e] && c.bank == (int) b && c.off == k*CHUNK && c.n == (k < 3 ? CHUNK : BYTES - 3*CHUNK));
    }

    const int32_t need1[2] = { 1, 7 };
    const int32_t need2[1] = { 15 };
    const int32_t need3[2] = { 13, 14 };
    r.score(1, 5, need1, 2);
    r.score(2, 5, need2, 1);
    r.score(3, 5, need3, 2);
    r.score(3, 5, need3, 2);                                     // a prediction is counted once; the needed experts are counted per call
    moe_ahead::stats s = r.get();
    CHECK(s.h[0].requests == 1 && s.h[0].chosen == 2 && s.h[0].hits == 1 && s.h[0].needed == 2 && s.h[0].hits_fetched == 1);
    CHECK(s.h[1].requests == 1 && s.h[1].hits == 1 && s.h[1].hits_fetched == 1);
    CHECK(s.h[2].requests == 1 && s.h[2].hits == 2 && s.h[2].hits_fetched == 0);
    CHECK(s.needed == 7 && s.needed_fetched == 2 && s.needed_partial == 0);
    CHECK(s.queued == 3 && s.fetched == 3 && s.cancelled == 0 && s.chunks == 36 && s.bytes == 3*3*(int64_t) BYTES && s.demands == 1);

    // a task whose layers all asked already queues nothing
    r.score(3, 9, need3, 2);
    r.post(0, 6, f.x.data(), f.vram.data());
    r.wait_idle();
    CHECK(r.get().queued == 3 && f.reads.size() == 36);

    // the last layer has nothing after it
    r.post(L - 1, 10, f.x.data(), f.vram.data());
    r.wait_idle();
    CHECK(r.get().tasks == 2);
}

static void test_demand_takes_over() {
    fixture f;
    std::promise<void> open;
    f.open     = open.get_future().share();
    f.block_at = 1;                                              // the second chunk of expert 0 of layer 1 waits
    moe_ahead::reader r(f.cfg(2, 1));
    r.post(0, 2, f.x.data(), f.vram.data());
    CHECK(eventually([&]() { return f.n_started.load() == 2 && r.get().h[2].predicted == 1; }));
    // layer 1 asks for expert 15 (chosen, not read yet) while its read-ahead of expert 15 or 0 runs
    const int32_t need[1] = { 15 };
    r.score(1, 2, need, 1);
    open.set_value();
    r.wait_idle();
    const moe_ahead::stats s = r.get();
    int n1 = 0, n2 = 0;
    for (const chunk_read & c : f.reads) {
        n1 += c.layer == 1;
        n2 += c.layer == 2;
    }
    // layer 1 chose 15 and 0 (nothing in VRAM here): the first expert (15) had one chunk done and one running, the second none; layer 2 (15) is read completely
    CHECK(n1 == 2 && n2 == 12);
    CHECK(s.needed_partial == 1 && s.needed_fetched == 0 && s.held == 1);
    CHECK(s.queued == 3 && s.cancelled == 2 && s.fetched == 1);
}

// a newer prediction of a layer corrects its queue: the experts chosen again go first, those no longer chosen are removed, new ones follow
static void test_correction(bool correct) {
    fixture f;
    f.all_absent = true;
    std::vector<float> x2(D, 0.0f);
    x2[1] = 100.0f;                                              // from layer 1: layer 2 ranks 15, then 3 (14 drops out); layer 3 ranks 14, then 2
    x2[5] = 99.0f;
    moe_ahead::config c = f.cfg(2, 1);
    c.correct = correct;
    moe_ahead::reader r(c);
    r.demand_begin();
    r.score(0, 7, nullptr, 0);
    r.post(0, 7, f.x.data(), f.vram.data());                     // layer 1: 15, 0; layer 2: 14, 15
    CHECK(eventually([&]() { return r.get().h[2].predicted == 1; }));
    const int32_t need1[1] = { 0 };
    r.score(1, 7, need1, 1);                                     // layer 1 asks: its queue is dropped
    r.post(1, 7, x2.data(), f.vram.data());
    CHECK(eventually([&]() { return r.get().h[1].predicted == 2; }));
    r.demand_end();
    r.wait_idle();

    const std::vector<std::pair<int, int>> want = correct ? std::vector<std::pair<int, int>>{ { 2, 15 }, { 2, 3 }, { 3, 14 }, { 3, 2 } }
                                                          : std::vector<std::pair<int, int>>{ { 2, 14 }, { 2, 15 }, { 2, 3 }, { 3, 14 }, { 3, 2 } };
    CHECK(f.reads.size() == want.size()*12);
    for (size_t i = 0; i < f.reads.size() && i < want.size()*12; ++i) {
        CHECK(f.reads[i].layer == want[i/12].first && f.reads[i].expert == want[i/12].second);
    }
    const int32_t need2[2] = { 15, 14 };
    r.score(2, 7, need2, 2);
    const moe_ahead::stats s = r.get();
    CHECK(s.confirmed == (correct ? 1 : 0) && s.confirmed_needed == (correct ? 1 : 0));
    CHECK(s.removed == (correct ? 1 : 0) && s.removed_needed == (correct ? 1 : 0));
}

// chunks in flight of an expert the request needs hold the queue until they arrive; chunks of an expert it does not need do not
static void test_wait_for_needed(bool needed) {
    fixture f;
    std::promise<void> g0, g1;
    f.open      = g0.get_future().share();
    f.open2     = g1.get_future().share();
    f.block_at  = 0;
    f.block_at2 = 1;
    moe_ahead::reader r(f.cfg(2, 2));
    r.demand_begin();
    r.post(0, 8, f.x.data(), f.vram.data());                     // layer 1: 15, 0; layer 2: 15
    CHECK(eventually([&]() { return r.get().h[2].predicted == 1; }));
    r.demand_end();
    CHECK(eventually([&]() { return f.n_started.load() == 2; }));    // two chunks of expert 15 of layer 1 in flight
    const int32_t need[1] = { needed ? 15 : 7 };
    r.score(1, 8, need, 1);
    g1.set_value();                                              // one of them arrives
    if (needed) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK(f.n_started.load() == 2);                          // the queue waits for the other one
    } else {
        CHECK(eventually([&]() { return f.n_started.load() >= 3; }));
    }
    g0.set_value();
    r.wait_idle();
    CHECK(f.reads.size() == 14);                                 // 2 chunks of layer 1, then expert 15 of layer 2
    CHECK(r.get().held == (needed ? 1 : 0));
}

static void test_queue() {
    fixture f;
    std::promise<void> open;
    f.absent_open = open.get_future().share();
    moe_ahead::reader r(f.cfg(1, 1));
    r.post(0, 1, f.x.data(), f.vram.data());
    CHECK(eventually([&]() { return f.n_absent.load() > 0; }));
    for (int i = 0; i < moe_ahead::QUEUE + 2; ++i) {
        r.post(0, 2 + i, f.x.data(), f.vram.data());             // the predictor is busy: only QUEUE tasks wait
    }
    open.set_value();
    r.wait_idle();
    const moe_ahead::stats s = r.get();
    CHECK(s.dropped == 2 && s.tasks == 1 + moe_ahead::QUEUE);
}

int main() {
    ggml_cpu_init();    // the fp16 table that the q8_0 scales use
    test_choose();
    test_order_and_counts();
    test_demand_takes_over();
    test_correction(true);
    test_correction(false);
    test_wait_for_needed(true);
    test_wait_for_needed(false);
    test_queue();
    if (n_fail == 0) {
        printf("test-moe-ahead: OK\n");
    }
    return n_fail == 0 ? 0 : 1;
}
