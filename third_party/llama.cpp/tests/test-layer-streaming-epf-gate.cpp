// Host-only test of the layer-major pass's Engram prefetch gate (src/llama-lm-epf.h, plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 11.11, review round 8).
//
// WHAT IT PROVES. (1) The predicate's meaning: the layer gate, the window, the unbounded mode, "ahead = 1 is just in time", and no int overflow for absurd settings.
// (2) LIVENESS: a model of the compute side (it stores the layer, then the unit it waits for, then waits for `done > u`) and the thread side (it issues the next unit
// only while the predicate lets it) finishes for every combination of gate, window, chunk count and Engram layer set, under round-robin and under pseudo-random
// interleavings of the two sides. A deadlock would show as a state in which neither side can move.
// WHAT IT DOES NOT PROVE. It does not run the real pass or the real prefetch (no GPU, no model), and the two-GPU paths (which keep the unbounded thread) are not modelled.

#include "../src/llama-lm-epf.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
            ++n_fail;                                       \
        }                                                   \
    } while (0)

// the two sides of the pass: returns true when the run finished (every unit issued, the compute through its last layer)
struct sim_result {
    bool finished;
    int  units;
};

typedef bool (*parked_fn)(int layer, int il, int gate, int u, int started, int ahead);

// a deliberately broken gate for the negative control: it also parks the unit the compute is waiting on when the window is 1 (ahead - 1 = 0 units of room)
static bool broken_parked(int layer, int il, int gate, int u, int started, int ahead) {
    return (gate >= 0 && layer < il - gate) || (ahead > 0 && u - started >= ahead - 1);
}

// a second deliberately broken gate: the layer gate parks the Engram layer the compute is ON (layer < il - gate + 1 with gate 0)
static bool broken_layer_gate(int layer, int il, int gate, int u, int started, int ahead) {
    return (gate >= 0 && layer < il - gate + 1) || (ahead > 0 && u - started >= ahead);
}

static sim_result simulate(parked_fn parked, const std::vector<int> & engram_layers, int n_layer, int n_chunks, int gate, int ahead, unsigned seed, bool random_order) {
    const int n_units = (int) engram_layers.size() * n_chunks;
    // compute state
    int il = 0;                 // the layer the compute is on (stored at the layer start)
    int c  = 0;                 // the chunk inside an Engram layer
    bool layer_stored = false;
    int layer_atomic  = -1;
    int started       = 0;
    // thread state
    int done = 0;               // units issued
    unsigned rng = seed * 2654435761u + 12345u;
    auto engram_index = [&](int layer) {
        for (size_t e = 0; e < engram_layers.size(); ++e) {
            if (engram_layers[e] == layer) {
                return (int) e;
            }
        }
        return -1;
    };
    auto thread_step = [&]() -> bool {
        if (done >= n_units) {
            return false;
        }
        const int e_t  = done / n_chunks;
        const int il_t = engram_layers[(size_t) e_t];
        if (parked(layer_atomic, il_t, gate, done, started, ahead)) {
            return false;
        }
        ++done;
        return true;
    };
    auto compute_step = [&]() -> bool {
        if (il >= n_layer) {
            return false;
        }
        if (!layer_stored) {
            layer_atomic = il;
            layer_stored = true;
            return true;
        }
        const int e = engram_index(il);
        if (e < 0) {
            ++il;
            layer_stored = false;
            return true;
        }
        // an Engram layer: unit u = e * n_chunks + c; store `started`, wait for done > u, then compute the piece
        const int u = e * n_chunks + c;
        started = u;
        if (done <= u) {
            return false;       // waiting for the thread
        }
        if (++c == n_chunks) {
            c = 0;
            ++il;
            layer_stored = false;
        }
        return true;
    };
    int guard = 0;
    for (;;) {
        bool moved = false;
        const int started0 = started;       // the compute announces `started` even when it then has to wait: that is a state change the thread sees on its next test
        const int layer0   = layer_atomic;
        if (random_order) {
            rng = rng * 1664525u + 1013904223u;
            const bool compute_first = (rng >> 16) & 1;
            moved = compute_first ? (compute_step() || thread_step()) : (thread_step() || compute_step());
        } else {
            const bool a = compute_step();
            const bool b = thread_step();
            moved = a || b;
        }
        if (il >= n_layer && done >= n_units) {
            return { true, done };
        }
        if (!moved && (started != started0 || layer_atomic != layer0)) {
            continue;
        }
        if (!moved) {
            if (std::getenv("EPF_GATE_DEBUG") != nullptr) {
                std::printf("stuck: il=%d c=%d layer_stored=%d layer_atomic=%d started=%d done=%d n_units=%d\n", il, c, (int) layer_stored, layer_atomic, started, done, n_units);
            }
            return { false, done };      // neither side can move: a deadlock
        }
        if (++guard > 10000000) {
            return { false, done };
        }
    }
}

int main() {
    // (1) meaning of the predicate
    CHECK(llama_lm_epf_parked(-1, 1, 1, 0, 0, 8), "the first Engram layer (1) must park while the compute has not started layer 0 (layer -1, gate 1)");
    CHECK(!llama_lm_epf_parked(0, 1, 1, 0, 0, 8), "...and release when the compute starts layer 0");
    CHECK(!llama_lm_epf_parked(-1, 0, 1, 0, 0, 8), "an Engram layer 0 never waits on the layer gate");
    CHECK(llama_lm_epf_parked(12, 14, 1, 6, 6, 8), "layer 14 parks while the compute is on layer 12 (gate 1)");
    CHECK(!llama_lm_epf_parked(13, 14, 1, 6, 6, 8), "layer 14 releases when the compute is on layer 13 (gate 1)");
    // window
    CHECK(!llama_lm_epf_parked(40, 14, 1, 5, 5, 2) && !llama_lm_epf_parked(40, 14, 1, 6, 5, 2) && llama_lm_epf_parked(40, 14, 1, 7, 5, 2), "window 2: units started and started + 1 may be issued, started + 2 not");
    CHECK(!llama_lm_epf_parked(40, 14, 1, 5, 5, 1) && llama_lm_epf_parked(40, 14, 1, 6, 5, 1), "window 1 is just in time: only the unit the compute waits on");
    // unbounded: gate < 0 and ahead <= 0 never park
    for (int layer = -1; layer < 3; ++layer) {
        for (int u = 0; u < 50; u += 7) {
            CHECK(!llama_lm_epf_parked(layer, 14, -1, u, 0, 0) && !llama_lm_epf_parked(layer, 14, -1, u, 0, -3), "gate -1 with ahead <= 0 restores the unbounded thread (layer %d, unit %d)", layer, u);
        }
    }
    // the window alone and the layer gate alone
    CHECK(!llama_lm_epf_parked(-1, 14, -1, 1000, 0, 0), "the layer gate off and no window: never parked");
    CHECK(llama_lm_epf_parked(-1, 14, 1, 0, 0, 0), "the layer gate on, no window: parked while the compute is far away");
    CHECK(llama_lm_epf_parked(40, 14, -1, 9, 0, 8), "the window on, no layer gate: parked 9 units ahead of a window of 8");
    // overflow: absurd settings must not wrap
    CHECK(!llama_lm_epf_parked(40, 14, 1, 5, 2, INT_MAX), "ahead = INT_MAX: the difference u - started stays inside int and is smaller");
    CHECK(!llama_lm_epf_parked(40, 14, 1, INT_MAX - 1, 0, INT_MAX), "u = INT_MAX - 1, started = 0, ahead = INT_MAX: not parked, no wrap");
    CHECK(llama_lm_epf_parked(40, 14, 1, INT_MAX - 1, 0, 1), "u far past the window parks");

    // (2) liveness over a grid
    const int n_layer = 40;
    const std::vector<std::vector<int>> sets = { { 1, 14 }, { 0 }, { 1 }, { 0, 1, 2 }, { 14, 39 }, { 5, 6, 7, 8 }, { 1, 14, 27, 39 } };
    const int gates[]  = { -1, 0, 1, 2, 5 };
    const int aheads[] = { -1, 0, 1, 2, 3, 8, 64, INT_MAX };
    int n_runs = 0, n_dead = 0;
    for (const auto & eng : sets) {
        for (int n_chunks : { 1, 2, 5, 6, 16, 33 }) {
            for (int gate : gates) {
                for (int ahead : aheads) {
                    for (int mode = 0; mode < 5; ++mode) {
                        const sim_result r = simulate(llama_lm_epf_parked, eng, n_layer, n_chunks, gate, ahead, (unsigned) (mode * 7919 + n_chunks), mode > 0);
                        ++n_runs;
                        if (!r.finished) {
                            ++n_dead;
                            CHECK(false, "DEADLOCK: %zu Engram layers, %d chunks, gate %d, ahead %d, mode %d, %d units issued", eng.size(), n_chunks, gate, ahead, mode, r.units);
                        }
                    }
                }
            }
        }
    }
    CHECK(n_dead == 0, "%d of %d simulated runs deadlocked", n_dead, n_runs);

    // the property that makes the liveness proof work: whenever the compute waits on unit u, the thread may issue it, whatever the settings (ahead >= 1)
    for (int gate : gates) {
        for (int ahead : { 1, 2, 8 }) {
            for (int il : { 0, 1, 14, 39 }) {
                for (int u : { 0, 1, 5, 100 }) {
                    CHECK(!llama_lm_epf_parked(il, il, gate, u, u, ahead), "the compute on layer %d waiting on unit %d must release the thread (gate %d, ahead %d)", il, u, gate, ahead);
                }
            }
        }
    }

    // negative control: the simulator must be able to see a deadlock, otherwise the grid above proves nothing
    {
        const sim_result r = simulate(broken_parked, { 1, 14 }, n_layer, 6, 1, 1, 0, false);
        CHECK(!r.finished, "the broken gate (it parks the unit the compute waits on) must be reported as a deadlock, the simulator is blind");
        const sim_result r2 = simulate(broken_layer_gate, { 1, 14 }, n_layer, 6, 0, 8, 0, false);
        CHECK(!r2.finished, "the broken layer gate (it parks the Engram layer the compute is on) must be reported as a deadlock, the simulator is blind");
    }

    if (n_fail != 0) {
        std::printf("%d failure(s)\n", n_fail);
        return 1;
    }
    std::printf("epf gate: all checks passed (%d simulated runs, no deadlock)\n", n_runs);
    return 0;
}
