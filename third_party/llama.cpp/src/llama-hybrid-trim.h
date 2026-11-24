#pragma once

// The decisions of the hybrid server's working-set trim watcher (src/llama-hybrid-api.cpp, hybrid_idle_watch; plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 12.14-12.23).
// Dependency-free so that tests/test-layer-streaming-trim-gate.cpp can prove them without a GPU, a model or a clock.
//
// Three triggers, checked in this order every 100 ms:
//   TIMED     a pass boundary armed a trim for `timed_at_us` (points 2 and 4): it fires when the time has come, whatever the server is doing;
//   PRESSURE  the machine's available memory is below the threshold and the cool-down is over: it fires whatever the server is doing (that is the point: the stalls come in the middle of a decode);
//   IDLE      point 1: the server has reported every slot idle (busy != 1), no pass is pending, something happened since the last trim (dirty) and `idle_us` of quiet have passed.
// After a PRESSURE trim the gap to the next one doubles (up to 2 minutes) while the trim did not lift the available memory above the threshold (another process holds it), and returns to 10 s once it did.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

enum llama_hybrid_trim_action {
    LLAMA_HYBRID_TRIM_NONE     = 0,
    LLAMA_HYBRID_TRIM_TIMED    = 1,
    LLAMA_HYBRID_TRIM_PRESSURE = 2,
    LLAMA_HYBRID_TRIM_IDLE     = 3,
};

struct llama_hybrid_trim_in {
    int64_t now_us        = 0;
    int64_t timed_at_us   = 0;     // 0: no timed trim armed
    int64_t avail_bytes   = -1;    // the machine's available memory, -1: unknown (the caller reads it only when thr_bytes > 0 and the cool-down is over)
    int64_t thr_bytes     = 0;     // 0: the pressure trigger is off
    int64_t cool_until_us = 0;
    int     pts           = 1;     // bit 1: the idle point is on
    bool    dirty         = false; // something happened since the last idle trim
    bool    lm_pending    = false; // a layer-major pass has taken the batch
    int     srv_busy      = -1;    // -1: the server never said, 0: every slot idle, 1: a slot is processing
    int64_t last_touch_us = 0;
    int64_t idle_us       = 0;
};

static inline int llama_hybrid_trim_decide(const llama_hybrid_trim_in & s) {
    if (s.timed_at_us != 0 && s.now_us >= s.timed_at_us) {
        return LLAMA_HYBRID_TRIM_TIMED;
    }
    if (s.thr_bytes > 0 && s.now_us >= s.cool_until_us && s.avail_bytes >= 0 && s.avail_bytes < s.thr_bytes) {
        return LLAMA_HYBRID_TRIM_PRESSURE;
    }
    if ((s.pts & 1) == 0 || !s.dirty || s.lm_pending || s.srv_busy == 1) {
        return LLAMA_HYBRID_TRIM_NONE;
    }
    if (s.now_us - s.last_touch_us < s.idle_us) {
        return LLAMA_HYBRID_TRIM_NONE;
    }
    return LLAMA_HYBRID_TRIM_IDLE;
}

// the gap before the next PRESSURE trim, given the available memory after this one and the current gap
static inline int64_t llama_hybrid_trim_next_cool_len(int64_t avail_after, int64_t thr_bytes, int64_t cur_len_us) {
    return (avail_after >= 0 && avail_after < thr_bytes) ? std::min<int64_t>(cur_len_us * 2, 120000000) : 10000000;
}

// the gap before the next PRESSURE trim: the back-off above, and never less than 3 times the duration of the trim just done (a duty cycle of at most 25%; the audit of plan 12.23 and the analysis of 12.24:
// the 10 s gap started after the trim returned, so a 7 s trim could run 40% of the time)
static inline int64_t llama_hybrid_trim_cool_gap(int64_t avail_after, int64_t thr_bytes, int64_t cur_len_us, int64_t trim_us) {
    return std::max<int64_t>(llama_hybrid_trim_next_cool_len(avail_after, thr_bytes, cur_len_us), 3 * std::max<int64_t>(trim_us, 0));
}

// while a back-off longer than 10 s is running: once the available memory has recovered to twice the threshold (the other process let go) the back-off is forgotten and the next trim may follow 10 s after the last one
static inline void llama_hybrid_trim_forgive(int64_t avail, int64_t thr_bytes, int64_t * cool_len_us, int64_t * cool_until_us, int64_t last_trim_end_us) {
    if (thr_bytes > 0 && avail >= 2 * thr_bytes && *cool_len_us > 10000000) {
        *cool_len_us   = 10000000;
        *cool_until_us = std::min<int64_t>(*cool_until_us, last_trim_end_us + 10000000);
    }
}

// a megabyte count from the environment: 0 ok (*out set; 0 = off), 1 unset or empty, 2 not a plain non-negative number (a unit such as 'GiB' is refused: atoll would have read '4GiB' as 4 MiB),
// 3 more than half of `total_bytes` (when known, > 0)
static inline int llama_hybrid_parse_mib(const char * v, int64_t total_bytes, int64_t * out) {
    *out = 0;
    if (v == nullptr || *v == '\0') {
        return 1;
    }
    char * end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (end == v || (*end != '\0' && *end != ' ') || n < 0) {
        return 2;
    }
    if (total_bytes > 0 && n > (long long) (total_bytes >> 21)) {
        return 3;
    }
    *out = (int64_t) n;
    return 0;
}
