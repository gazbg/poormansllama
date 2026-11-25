#pragma once

// The decisions of the hybrid server's working-set trim watcher (src/llama-hybrid-api.cpp, hybrid_idle_watch; plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 12.14-12.23).
// Dependency-free so that tests/test-layer-streaming-trim-gate.cpp can prove them without a GPU, a model or a clock.
//
// Three triggers, checked in this order every 100 ms:
//   TIMED     a pass boundary armed a trim for `timed_at_us` (points 2 and 4): it fires when the time has come, whatever the server is doing;
//   PRESSURE  the machine's available memory is below the threshold and the cool-down is over: it fires whatever the server is doing (that is the point: the stalls come in the middle of a decode);
//   IDLE      point 1: the server has reported every slot idle (busy != 1), no pass is pending, something happened since the last trim (dirty) and `idle_us` of quiet have passed.
// PRESSURE has a second form, the PREDICTIVE one (llama_hybrid_trim_pred below): a smoothed fall speed of the available memory, a trim when the floor is less than `tau` seconds away or the memory is under a hard level.
// After a PRESSURE trim the gap to the next one doubles (up to 2 minutes) while the trim did not lift the available memory above the threshold (another process holds it), and returns to 10 s once it did.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

// The PREDICTIVE trigger (plan 12.25; an alternative to a fixed threshold): the available memory is sampled every tick, the speed at which it FALLS is smoothed (EWMA of the signed speed, so noise
// averages out and a rising memory gives a negative slope), and a trim is started when the memory would reach the floor (the lowest level the machine runs at, ~0.3 GiB here) within `tau` seconds, the
// time a trim needs to give pages back. A fixed threshold T trims when avail < T; the predictive rule trims at avail ~ floor + slope x tau: earlier on a machine whose working set regrows fast, later on
// one that regrows slowly (the inferred law T* ~ F + r x t_relief of 12.24). It acts only below `pred_cap_bytes`. The caller resets it after its own trim (the jump would read as a huge rising slope).
struct llama_hybrid_trim_pred {
    double  slope_bps  = 0.0;      // smoothed falling speed of the available memory, bytes per second (negative: rising)
    int64_t prev_avail = -1;
    int64_t prev_us    = 0;
};

static inline void llama_hybrid_trim_pred_update(llama_hybrid_trim_pred * p, int64_t avail, int64_t now_us) {
    if (avail < 0) {
        return;
    }
    if (p->prev_avail >= 0 && now_us > p->prev_us) {
        const double dt    = (double) (now_us - p->prev_us) / 1e6;
        double rate        = (double) (p->prev_avail - avail) / dt;      // > 0 while the memory falls
        // one tick cannot move the slope by more than alpha x 3 GiB/s: a step allocation (a pass start, a pinned buffer) or the jump after a trim is not a trend (analyst of plan 12.25; the regrowth measured is ~1.3 GiB/s)
        const double cap   = 3.0 * 1073741824.0;
        rate = rate > cap ? cap : (rate < -cap ? -cap : rate);
        const double alpha = 0.2;
        p->slope_bps = alpha * rate + (1.0 - alpha) * p->slope_bps;
    }
    p->prev_avail = avail;
    p->prev_us    = now_us;
}

// seconds until the available memory reaches the floor at the current speed; -1 when it is not falling (slower than 20 MiB/s) or unknown, 0 when it is at or below the floor already
static inline double llama_hybrid_trim_pred_eta(const llama_hybrid_trim_pred & p, int64_t avail, int64_t floor_bytes) {
    if (avail < 0 || p.slope_bps < 20.0 * 1048576.0) {
        return -1.0;
    }
    const double room = (double) (avail - floor_bytes);
    return room <= 0.0 ? 0.0 : room / p.slope_bps;
}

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
    double  pred_tau_s    = 0.0;   // the predictive trigger: > 0 switches it on (seconds a trim needs)
    double  pred_eta_s    = -1.0;  // llama_hybrid_trim_pred_eta of the current sample
    int64_t pred_cap_bytes = 0;    // it acts only below this available memory
    int64_t pred_hard_bytes = 0;   // below this level it fires whatever the slope (the stall state is FLAT at the floor: the memory is not falling any more, 12.18; 0 = off)
    bool    in_prompt     = false; // a PROMPT batch (>= 64 tokens) is being processed: no pressure trim (plan 12.30: Qwen3.5-122B under a ballast, ordinary-path prefill +13.7% slower with the trim, decode -8%)
};

static inline int llama_hybrid_trim_decide(const llama_hybrid_trim_in & s) {
    if (s.timed_at_us != 0 && s.now_us >= s.timed_at_us) {
        return LLAMA_HYBRID_TRIM_TIMED;
    }
    if (s.thr_bytes > 0 && !s.in_prompt && s.now_us >= s.cool_until_us && s.avail_bytes >= 0 && s.avail_bytes < s.thr_bytes) {
        return LLAMA_HYBRID_TRIM_PRESSURE;
    }
    if (s.pred_tau_s > 0.0 && !s.in_prompt && s.now_us >= s.cool_until_us && s.avail_bytes >= 0 && s.avail_bytes < s.pred_cap_bytes
        && ((s.pred_eta_s >= 0.0 && s.pred_eta_s < s.pred_tau_s) || (s.pred_hard_bytes > 0 && s.avail_bytes < s.pred_hard_bytes))) {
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

// THE DEFAULT of the pressure threshold when LLAMA_HYBRID_TRIM_AVAIL_MIB, LLAMA_HYBRID_TRIM_PREDICT_S and LLAMA_HYBRID_IDLE_TRIM_S are all unset (plan 12.30): 0 = no trigger. The decode of a model that does not fit the RAM is
// page-in bound and stalls when the available memory sits at the floor (plans 12.14-12.28); the trim removed the stalls on the one machine measured (4096 MiB = 6.65% of 61.7 GiB was the optimum of the sweep; -17..-22% per request,
// a 109-minute soak clean; the model there was 3.8 x the RAM). The owner's rule (2026-11-24): for models that DO NOT FIT the system RAM. So: Windows only, only when the model is LARGER THAN the installed RAM, the threshold 6.65% of the RAM
// rounded down to 512 MiB and clamped to 2048..8192 MiB (6.65% is a constant fitted to land on the swept 4096 MiB: the formula gives 6.48% of 61.7 GiB after the 512 MiB step). A model that fits (Qwen 21 GB on 61.7 GiB: its private-memory trim relieved nothing, plan 12.30) never arms it.
// LLAMA_HYBRID_TRIM_AVAIL_MIB=0 switches it off. The model is the tensor bytes of the loaded model (llama_model_size).
static inline int64_t llama_hybrid_trim_default_thr_mib(int64_t total_ram_bytes, int64_t model_bytes, bool windows) {
    if (!windows || total_ram_bytes <= 0 || model_bytes <= total_ram_bytes) {
        return 0;
    }
    int64_t mib = (int64_t) ((double) (total_ram_bytes >> 20) * 0.0665);
    mib = (mib / 512) * 512;
    return std::min<int64_t>(8192, std::max<int64_t>(2048, mib));
}

// THE NO-OP SELF-CHECK of the pressure trigger (plan 12.30, audit of the default): a trim is judged a NO-OP when it took >= 2 GiB out of the working set but the available memory rose by less than a quarter of that (private or locked
// memory: round 137 took 17.4 GiB out and gained 68 MiB). Three no-ops IN A ROW switch the trigger off. A trim that releases less than 2 GiB is not judged (nothing to relieve) and leaves the streak as it is; a good trim resets it.
// Replayed over the 315 pressure trims of the V4.1 logs of rounds 120-139: 311 released >= 2 GiB, none was a no-op, no run would have been switched off.
static inline bool llama_hybrid_trim_noop_update(int * streak, int64_t ws_dropped_bytes, int64_t avail_gained_bytes) {
    if (ws_dropped_bytes >= (int64_t) 2 << 30) {
        if (avail_gained_bytes * 4 < ws_dropped_bytes) {
            ++*streak;
        } else {
            *streak = 0;
        }
    }
    return *streak >= 3;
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
