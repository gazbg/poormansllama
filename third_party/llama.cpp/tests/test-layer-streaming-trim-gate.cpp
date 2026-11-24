// Host-only test of the working-set trim watcher's decisions (src/llama-hybrid-trim.h, plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 12.23: the audit found no test covered the watcher).
//
// WHAT IT PROVES. (1) The meaning of each trigger: the idle point needs the quiet time, the dirty flag, no pending pass, a server that does not say 'busy' and the point's bit; the timed trigger fires at its time
// whatever else holds; the pressure trigger fires only when the available memory is known, strictly below the threshold and the cool-down is over, whatever the server is doing. (2) Their order. (3) The back-off:
// a bystander that keeps the memory below the threshold is trimmed against a bounded number of times in ten minutes (the broken version without the back-off: every 10 s), and a trim that works restores the 10 s gap.
// (4) A simulated session: the memory decays, the pressure trigger fires at the pace of the decay and never twice inside the cool-down; one idle burst gives one idle trim. (5) The environment parse: digits only,
// a unit is refused, more than half of the installed memory is refused. Negative controls: a watcher that ignores the busy flag, one that fires at 'equal to the threshold', one without the back-off.
// WHAT IT DOES NOT PROVE. The real SetProcessWorkingSetSize call, the 100 ms thread, the real memory counters (no OS, no model): those were measured in rounds 98-117.

#include "../src/llama-hybrid-trim.h"

#include <cstdio>
#include <cstring>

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

static const int64_t S   = 1000000;                 // one second in us
static const int64_t MIB = 1048576;

static llama_hybrid_trim_in idle_base() {            // an idle server, 2 s of quiet, point 1 on, a burst of activity pending
    llama_hybrid_trim_in s;
    s.now_us = 100 * S;
    s.last_touch_us = 98 * S;
    s.idle_us = 1 * S;
    s.pts = 1;
    s.dirty = true;
    s.srv_busy = 0;
    return s;
}

// deliberately broken versions for the negative controls
static int broken_ignores_busy(const llama_hybrid_trim_in & s) {
    llama_hybrid_trim_in t = s;
    t.srv_busy = 0;
    return llama_hybrid_trim_decide(t);
}
static int broken_equal_fires(const llama_hybrid_trim_in & s) {
    llama_hybrid_trim_in t = s;
    t.avail_bytes = t.avail_bytes - 1;                // 'below or equal' instead of 'below': at the threshold it counts as below
    return llama_hybrid_trim_decide(t);
}
static int64_t broken_next_cool(int64_t, int64_t, int64_t) {
    return 10000000;                                  // no back-off
}

typedef int64_t (*next_cool_fn)(int64_t avail_after, int64_t thr, int64_t cur);

// a bystander holds the memory: the available memory is below the threshold before and after every trim; returns the number of trims in `seconds`
static int simulate_bystander(next_cool_fn next, int seconds) {
    llama_hybrid_trim_in s;
    s.thr_bytes = 4096 * MIB;
    s.avail_bytes = 1000 * MIB;
    int64_t cool_len = 10 * S;
    int n = 0;
    for (int64_t t = 0; t < (int64_t) seconds * S; t += S / 10) {
        s.now_us = t;
        if (llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_PRESSURE) {
            ++n;
            cool_len = next(1500 * MIB, s.thr_bytes, cool_len);      // the trim leaves 1.5 GiB: still below
            s.cool_until_us = t + cool_len;
        }
    }
    return n;
}

int main() {
    // ---- idle point
    {
        llama_hybrid_trim_in s = idle_base();
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_IDLE, "an idle server after 2 s of quiet is trimmed");
        s.last_touch_us = 99500000;                                     // 0.5 s of quiet
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_NONE, "0.5 s of quiet is not enough for a 1 s threshold");
        s = idle_base(); s.srv_busy = 1;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_NONE, "a busy server is not trimmed at the idle point");
        s = idle_base(); s.srv_busy = -1;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_IDLE, "a server that never reports is trimmed on the quiet time alone (the decode-hook heartbeat)");
        s = idle_base(); s.lm_pending = true;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_NONE, "a pending pass blocks the idle point");
        s = idle_base(); s.dirty = false;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_NONE, "one trim per burst: nothing happened since the last one");
        s = idle_base(); s.pts = 6;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_NONE, "points 2+4 without bit 1: no idle trim");
        s = idle_base();
        CHECK(broken_ignores_busy(idle_base()) == LLAMA_HYBRID_TRIM_IDLE && (s.srv_busy = 1, llama_hybrid_trim_decide(s)) == LLAMA_HYBRID_TRIM_NONE &&
              broken_ignores_busy(s) == LLAMA_HYBRID_TRIM_IDLE, "negative control: a watcher that ignores the busy flag trims a busy server, the real one does not");
    }
    // ---- timed trigger
    {
        llama_hybrid_trim_in s;
        s.timed_at_us = 50 * S; s.now_us = 49 * S;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_NONE, "a timed trim does not fire early");
        s.now_us = 50 * S;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_TIMED, "a timed trim fires at its time");
        s.srv_busy = 1; s.lm_pending = true; s.pts = 0;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_TIMED, "a timed trim ignores the busy flag, the pending pass and the idle point's bit");
        s.thr_bytes = 4096 * MIB; s.avail_bytes = 100 * MIB;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_TIMED, "the timed trigger comes before the pressure trigger");
    }
    // ---- pressure trigger
    {
        llama_hybrid_trim_in s;
        s.thr_bytes = 4096 * MIB; s.avail_bytes = 4095 * MIB; s.now_us = 100 * S; s.cool_until_us = 0;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_PRESSURE, "one MiB below the threshold fires");
        s.avail_bytes = 4096 * MIB;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_NONE, "exactly at the threshold does not fire");
        CHECK(broken_equal_fires(s) == LLAMA_HYBRID_TRIM_PRESSURE, "negative control: 'below or equal' would fire at the threshold");
        s.avail_bytes = -1;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_NONE, "an unknown available memory never fires");
        s.avail_bytes = 100 * MIB; s.cool_until_us = 101 * S;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_NONE, "inside the cool-down it does not fire");
        s.cool_until_us = 100 * S;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_PRESSURE, "at the end of the cool-down it fires");
        s.thr_bytes = 0;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_NONE, "threshold 0 switches the pressure trigger off");
        s.thr_bytes = 4096 * MIB; s.srv_busy = 1; s.lm_pending = true; s.pts = 0;
        CHECK(llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_PRESSURE, "the pressure trigger acts in the middle of a request (that is its purpose)");
    }
    // ---- the back-off
    {
        int64_t len = 10 * S;
        const int64_t thr = 4096 * MIB;
        int64_t expect[] = {20 * S, 40 * S, 80 * S, 120 * S, 120 * S};
        for (int i = 0; i < 5; ++i) {
            len = llama_hybrid_trim_next_cool_len(500 * MIB, thr, len);
            CHECK(len == expect[i], "back-off step %d: %lld", i, (long long) len);
        }
        len = llama_hybrid_trim_next_cool_len(9000 * MIB, thr, len);
        CHECK(len == 10 * S, "a trim that works restores the 10 s gap");
        CHECK(llama_hybrid_trim_next_cool_len(-1, thr, 40 * S) == 10 * S, "an unknown memory after the trim resets the gap (nothing to back off from)");
        const int real = simulate_bystander(llama_hybrid_trim_next_cool_len, 600);
        const int bad  = simulate_bystander(broken_next_cool, 600);
        CHECK(real >= 4 && real <= 9, "a bystander holding the memory: %d trims in 10 minutes (expected 5-8)", real);
        CHECK(bad >= 50, "negative control: without the back-off %d trims in 10 minutes (expected ~60)", bad);
    }
    // ---- the gap is at least 3 times the trim, and a recovered memory forgives the back-off
    {
        const int64_t thr = 4096 * MIB;
        CHECK(llama_hybrid_trim_cool_gap(9000 * MIB, thr, 10 * S, 6500000) == 19500000, "a 6.5 s trim that worked: the gap is 3 x 6.5 s = 19.5 s, not 10 s");
        CHECK(llama_hybrid_trim_cool_gap(9000 * MIB, thr, 10 * S, 2 * S) == 10 * S, "a 2 s trim: the 10 s floor holds");
        CHECK(llama_hybrid_trim_cool_gap(500 * MIB, thr, 40 * S, 6500000) == 80 * S, "a trim that did not lift the memory: the back-off doubles, 3 x the trim is below it");
        CHECK(llama_hybrid_trim_cool_gap(500 * MIB, thr, 10 * S, 40 * S) == 120 * S, "a 40 s trim: 3 x 40 s = the gap, the back-off cap is not applied to it");
        CHECK(llama_hybrid_trim_cool_gap(9000 * MIB, thr, 10 * S, -5) == 10 * S, "a failed trim (negative duration) does not shorten the gap");
        int64_t len = 80 * S, until = 1000 * S;
        llama_hybrid_trim_forgive(8191 * MIB, thr, &len, &until, 900 * S);
        CHECK(len == 80 * S && until == 1000 * S, "just under twice the threshold: not forgiven");
        llama_hybrid_trim_forgive(8192 * MIB, thr, &len, &until, 900 * S);
        CHECK(len == 10 * S && until == 910 * S, "twice the threshold: the back-off is forgotten, the next trim may follow 10 s after the last (%lld, %lld)", (long long) len, (long long) until);
        len = 10 * S; until = 950 * S;
        llama_hybrid_trim_forgive(30000 * MIB, thr, &len, &until, 900 * S);
        CHECK(len == 10 * S && until == 950 * S, "an ordinary 10 s gap is left alone (the audit's worry: do not cancel the cool-down after every working trim)");
        len = 80 * S; until = 905 * S;
        llama_hybrid_trim_forgive(30000 * MIB, thr, &len, &until, 900 * S);
        CHECK(until == 905 * S, "an end of the cool-down earlier than last end + 10 s is kept");
        // a bystander that leaves after 100 s: with the forgiveness the trims resume within 10 s of recovery instead of waiting out a 120 s back-off
        llama_hybrid_trim_in s;
        s.thr_bytes = thr; s.avail_bytes = 500 * MIB;
        int64_t cool_len = 10 * S, last_end = 0, first_after = -1;
        for (int64_t t = 0; t < 400 * S; t += S / 10) {
            s.now_us = t;
            if (t >= 100 * S) s.avail_bytes = 3000 * MIB;                    // the bystander has left: the server's own regrowth keeps it below the threshold
            if (t >= 100 * S && t < 101 * S) s.avail_bytes = 9000 * MIB;     // one moment of recovery is seen (e.g. between two decodes)
            llama_hybrid_trim_forgive(s.avail_bytes, thr, &cool_len, &s.cool_until_us, last_end);
            if (llama_hybrid_trim_decide(s) == LLAMA_HYBRID_TRIM_PRESSURE) {
                if (t >= 100 * S && first_after < 0) first_after = t;
                last_end = t + 7 * S;
                cool_len = llama_hybrid_trim_cool_gap(t < 100 * S ? 500 * MIB : 9000 * MIB, thr, cool_len, 7 * S);
                s.cool_until_us = last_end + cool_len;
            }
        }
        CHECK(first_after >= 100 * S && first_after <= 125 * S, "after the recovery the next trim comes at %lld s (without the forgiveness it would wait for the 120 s back-off to run out)", (long long) (first_after / S));
    }
    // ---- a session: decay, trim, idle burst
    {
        llama_hybrid_trim_in s;
        s.thr_bytes = 4096 * MIB; s.pts = 1; s.idle_us = 1 * S;
        int64_t cool_len = 10 * S, last_trim = -1000 * S;
        int n_pressure = 0, n_idle = 0, min_gap = 1 << 30;
        int64_t avail = 20000 * MIB;
        for (int64_t t = 0; t < 600 * S; t += S / 10) {
            s.now_us = t;
            avail -= 20 * MIB;                                             // 200 MiB/s: the working set regrows
            s.avail_bytes = avail;
            s.srv_busy = (t >= 300 * S) ? 0 : 1;                            // the server idles from t = 300 s on
            s.last_touch_us = (t < 300 * S) ? t : 300 * S;
            s.dirty = (t < 300 * S) ? true : (n_idle == 0);                 // one burst: it becomes clean after the idle trim
            const int a = llama_hybrid_trim_decide(s);
            if (a == LLAMA_HYBRID_TRIM_PRESSURE) {
                ++n_pressure;
                if (last_trim >= 0) { const int g = (int) ((t - last_trim) / S); if (g < min_gap) min_gap = g; }
                last_trim = t;
                avail = 30000 * MIB;
                cool_len = llama_hybrid_trim_next_cool_len(avail, s.thr_bytes, cool_len);
                s.cool_until_us = t + cool_len;
            } else if (a == LLAMA_HYBRID_TRIM_IDLE) {
                ++n_idle;
                avail = 30000 * MIB;
            }
        }
        CHECK(n_pressure >= 3 && n_pressure <= 6, "a regrowing working set: %d pressure trims in 10 minutes (expected 3-6)", n_pressure);
        CHECK(min_gap >= 10, "no two pressure trims closer than the 10 s cool-down (min gap %d s)", min_gap);
        CHECK(n_idle == 1, "an idle burst gives exactly one idle trim (got %d)", n_idle);
    }
    // ---- the environment parse
    {
        int64_t v = -1;
        const int64_t total = 64LL << 30;                                   // 64 GiB: half is 32768 MiB
        CHECK(llama_hybrid_parse_mib("4096", total, &v) == 0 && v == 4096, "4096");
        CHECK(llama_hybrid_parse_mib("0", total, &v) == 0 && v == 0, "0 switches it off");
        CHECK(llama_hybrid_parse_mib("4096 ", total, &v) == 0 && v == 4096, "a trailing blank is fine");
        CHECK(llama_hybrid_parse_mib("4GiB", total, &v) == 2 && v == 0, "a unit is refused (atoll would have read 4 MiB)");
        CHECK(llama_hybrid_parse_mib("-5", total, &v) == 2, "a negative number is refused");
        CHECK(llama_hybrid_parse_mib("abc", total, &v) == 2, "text is refused");
        CHECK(llama_hybrid_parse_mib("", total, &v) == 1 && llama_hybrid_parse_mib(nullptr, total, &v) == 1, "empty and unset are 'not given'");
        CHECK(llama_hybrid_parse_mib("32768", total, &v) == 0 && v == 32768, "exactly half of the installed memory is allowed");
        CHECK(llama_hybrid_parse_mib("32769", total, &v) == 3 && v == 0, "more than half of the installed memory is refused");
        CHECK(llama_hybrid_parse_mib("99999999", 0, &v) == 0 && v == 99999999, "with an unknown installed memory there is no upper bound");
    }
    if (n_fail != 0) {
        std::printf("%d check(s) failed\n", n_fail);
        return 1;
    }
    std::printf("all trim-gate checks passed\n");
    return 0;
}
