#pragma once

// Predicted read-ahead of routed experts (host leg of the hybrid MoE decode). Header only.
// When the request of layer l arrives, a predictor thread chooses experts of layers l+1 .. l+MAX_H from the request's input row with the routers of those layers. The chosen experts of the first
// `h_read` layers that are not in memory go to a queue, nearest layer first. Fetch threads read the queue in small chunks, but only while no demand read runs: demand reads (the experts the current
// request needs, issued by the engine between demand_begin and demand_end) always go first, and the queue also waits for chunks in flight that the current request needs, so the read-ahead only fills
// the gaps. With `correct`, a newer (closer, more accurate) prediction of a layer corrects its queue: experts chosen again go first, experts no longer chosen are removed, new ones are added.
// No result can change: a read only brings pages in.

#include "llama-moe-lean.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace moe_ahead {

constexpr int MAX_H = 3;    // layers ahead that are predicted
constexpr int MAX_K = 6;    // experts chosen per predicted layer
constexpr int POOL  = 12;   // the choice is made among the top POOL scores
constexpr int QUEUE = 4;    // prediction tasks that may wait; a new task drops the oldest

// router score: how the model's router ranks experts when it has a selection bias
enum gating { GATE_LOGIT = 0, GATE_SIGMOID = 1, GATE_SQRT_SOFTPLUS = 2 };

inline float score_of(float logit, const float * bias, int gate) {
    if (bias == nullptr) {
        return logit;       // the gatings are monotonic: the order of the logits is the order of the scores
    }
    if (gate == GATE_SIGMOID) {
        return 1.0f/(1.0f + std::exp(-logit)) + *bias;
    }
    if (gate == GATE_SQRT_SOFTPLUS) {
        const float sp = logit > 20.0f ? logit : std::log1p(std::exp(logit));
        return std::sqrt(sp) + *bias;
    }
    return logit;
}

// Writes to out the first k experts, in score order, that are among the top POOL scores and not in the VRAM cache (vram[e] < 0). Returns their number.
inline int choose(const float * logits, const float * bias, int gate, int n_expert, const int32_t * vram, int k, int32_t * out) {
    float     tv[POOL];
    int32_t   ti[POOL];
    int       n = 0;
    for (int e = 0; e < n_expert; ++e) {
        const float v = score_of(logits[e], bias != nullptr ? bias + e : nullptr, gate);
        if (n == POOL && !(v > tv[POOL - 1])) {
            continue;
        }
        int p = n < POOL ? n : POOL - 1;
        while (p > 0 && v > tv[p - 1]) {
            tv[p] = tv[p - 1];
            ti[p] = ti[p - 1];
            --p;
        }
        tv[p] = v;
        ti[p] = e;
        if (n < POOL) {
            ++n;
        }
    }
    int n_out = 0;
    for (int r = 0; r < n && n_out < k; ++r) {
        if (vram[ti[r]] < 0) {
            out[n_out++] = ti[r];
        }
    }
    return n_out;
}

struct config {
    int                                        n_layer   = 0;
    int                                        n_expert  = 0;
    int                                        n_embd    = 0;       // a multiple of 32
    int                                        h_read    = 1;       // layers ahead that are read, 1 .. MAX_H
    int                                        k         = 2;       // experts chosen per predicted layer, 1 .. MAX_K
    int                                        n_threads = 2;       // fetch threads
    bool                                       correct   = true;    // a newer prediction corrects the queue of its layer
    size_t                                     chunk     = 1 << 20; // bytes per fetch read: a demand read waits at most for the chunks in flight
    int                                        gate      = GATE_LOGIT;
    std::vector<const char *>                  router;              // [n_layer] q8_0 rows [n_expert][row_size(q8_0, n_embd)]
    std::vector<const float *>                 bias;                // [n_layer] selection bias [n_expert] or nullptr
    const moe_lean::layer_banks *              lb        = nullptr; // [n_layer]
    // writes the ids that are not in memory to out and returns their number (-1: unknown)
    std::function<int(const moe_lean::layer_banks &, const int32_t *, int, int32_t *)> absent;
    // brings the bytes into memory (blocking)
    std::function<void(const char *, size_t)>  read;
};

struct horizon_stats {
    int64_t predicted    = 0;   // predictions made
    int64_t requests     = 0;   // requests that had a prediction of this horizon
    int64_t chosen       = 0;   // experts chosen in those predictions
    int64_t hits         = 0;   // chosen experts that the request needed from the host
    int64_t needed       = 0;   // experts those requests needed from the host
    int64_t hits_fetched = 0;   // hits that the read-ahead had read completely when the request arrived
};

struct stats {
    horizon_stats h[MAX_H];
    int64_t tasks = 0, dropped = 0, absent_fail = 0;
    int64_t queued = 0, fetched = 0, cancelled = 0, already = 0;   // experts
    int64_t chunks = 0, bytes = 0, demands = 0;
    int64_t needed = 0, needed_fetched = 0, needed_partial = 0;    // experts the requests needed: read completely / partly by the read-ahead before they arrived
    int64_t confirmed = 0, confirmed_needed = 0;                   // queued experts that a newer prediction chose again, and those their request needed
    int64_t removed = 0, removed_needed = 0;                       // queued experts that a newer prediction removed, and those their request needed after all
    int64_t held = 0;                                              // requests that needed chunks still in flight (the queue waited for them)
    double  predict_us = 0.0, read_us = 0.0, demand_us = 0.0;
};

class reader {
public:
    explicit reader(config c) : cfg_(std::move(c)), rec_((size_t) cfg_.n_layer*MAX_H), queued_((size_t) cfg_.n_layer*cfg_.n_expert, 0), stamp_((size_t) cfg_.n_layer*cfg_.n_expert, -1),
            cls_((size_t) cfg_.n_layer*cfg_.n_expert, 0), cls_step_((size_t) cfg_.n_layer*cfg_.n_expert, -1), touched_((size_t) cfg_.n_layer) {
        th_.emplace_back([this]() { predict_loop(); });
        for (int t = 0; t < std::max(1, cfg_.n_threads); ++t) {
            th_.emplace_back([this]() { fetch_loop(); });
        }
    }
    ~reader() { stop(); }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_task_.notify_all();
        cv_job_.notify_all();
        for (std::thread & t : th_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    // engine thread: the request of `layer` in decode step `step` arrived with router input x; map is the VRAM slot table [n_layer*n_expert]
    void post(int layer, int64_t step, const float * x, const int32_t * map) {
        if (layer + 1 >= cfg_.n_layer) {
            return;
        }
        task t;
        t.layer = layer;
        t.step  = step;
        t.x.assign(x, x + cfg_.n_embd);
        const int n_h = std::min(MAX_H, cfg_.n_layer - 1 - layer);
        t.vram.assign(map + (size_t) (layer + 1)*cfg_.n_expert, map + (size_t) (layer + 1 + n_h)*cfg_.n_expert);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if ((int) q_.size() >= QUEUE) {
                q_.pop_front();
                st_.dropped++;
            }
            q_.push_back(std::move(t));
        }
        cv_task_.notify_one();
    }

    // engine thread: the request of `layer` in step `step` needs the experts ids[0 .. n) from the host. Counts what the predictions and the read-ahead did for it, then drops the read-ahead of this
    // layer: the demand read takes over. The queue waits for the chunks in flight of the needed experts.
    void score(int layer, int64_t step, const int32_t * ids, int n) {
        std::lock_guard<std::mutex> lk(mtx_);
        progress_ = position(layer, step);
        st_.needed += n;
        const size_t base = (size_t) layer*cfg_.n_expert;
        for (int i = 0; i < n; ++i) {
            const size_t idx = base + ids[i];
            if (stamp_[idx] == step) {
                st_.needed_fetched++;
            }
        }
        bool held = false;
        for (job & j : jobs_) {
            if (j.pos != progress_ || std::find(ids, ids + n, (int32_t) (j.index - base)) == ids + n) {
                continue;
            }
            if (j.done > 0 && stamp_[j.index] != step) {
                st_.needed_partial++;
            }
            if (j.inflight > 0 && !j.needed) {
                j.needed = true;
                needed_inflight_ += j.inflight;
                held = true;
            }
        }
        st_.held += held;
        // the final verdict of the queue corrections of this layer
        for (const int32_t idx : touched_[(size_t) layer]) {
            if (cls_step_[(size_t) idx] != step) {
                continue;
            }
            const bool hit = std::find(ids, ids + n, (int32_t) (idx - base)) != ids + n;
            if (cls_[(size_t) idx] == CONFIRMED) {
                st_.confirmed++;
                st_.confirmed_needed += hit;
            } else if (cls_[(size_t) idx] == REMOVED) {
                st_.removed++;
                st_.removed_needed += hit;
            }
            cls_step_[(size_t) idx] = -1;
        }
        touched_[(size_t) layer].clear();
        for (int h = 0; h < MAX_H; ++h) {
            record & r = rec_[(size_t) layer*MAX_H + h];
            if (r.step != step) {
                continue;
            }
            horizon_stats & s = st_.h[h];
            s.requests++;
            s.chosen += r.n;
            s.needed += n;
            for (int i = 0; i < r.n; ++i) {
                if (std::find(ids, ids + n, r.ids[i]) != ids + n) {
                    s.hits++;
                    s.hits_fetched += stamp_[base + r.ids[i]] == step;
                }
            }
            r.step = -1;
        }
        drop_stale_locked();
    }

    // engine thread: around a demand read. No fetch starts a new chunk while a demand read runs.
    void demand_begin() {
        std::lock_guard<std::mutex> lk(mtx_);
        demand_++;
        st_.demands++;
        demand_start_ = std::chrono::steady_clock::now();
    }
    void demand_end() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            demand_--;
            st_.demand_us += us_since(demand_start_);
        }
        cv_job_.notify_all();
    }

    // tests: returns when no task and no job waits or runs
    void wait_idle() {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_idle_.wait(lk, [this]() { return q_.empty() && !predicting_ && jobs_.empty(); });
    }

    stats get() {
        std::lock_guard<std::mutex> lk(mtx_);
        return st_;
    }

private:
    struct task {
        int                  layer = 0;
        int64_t              step  = 0;
        std::vector<float>   x;
        std::vector<int32_t> vram;      // rows of layers layer+1 ..
    };
    struct record {
        int64_t step       = -1;
        int32_t ids[MAX_K] = {};
        int     n          = 0;
    };
    // one expert being read ahead. The queue order is (pos, rank, order): nearest layer first, then the experts a newer prediction chose again, then by arrival
    struct job {
        std::vector<std::pair<const char *, size_t>> chunks;
        size_t  next      = 0;
        size_t  done      = 0;
        int     inflight  = 0;
        size_t  index     = 0;      // layer*n_expert + expert
        int64_t step      = 0;
        int64_t pos       = 0;      // position of its layer
        int     rank      = 1;      // 0: chosen again by a newer prediction
        int64_t order     = 0;
        bool    cancelled = false;
        bool    stale     = false;  // its layer asked
        bool    needed    = false;  // the request of its layer needs it: the queue waits for its chunks in flight
    };
    enum { CONFIRMED = 1, REMOVED = 2 };

    int64_t position(int layer, int64_t step) const { return step*cfg_.n_layer + layer; }

    static double us_since(std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
    }

    void erase_locked(std::list<job>::iterator it) {
        queued_[it->index] = 0;
        jobs_.erase(it);
        if (jobs_.empty() && q_.empty() && !predicting_) {
            cv_idle_.notify_all();
        }
    }

    // drops the jobs of layers that already asked (their demand read covers them)
    void drop_stale_locked() {
        for (auto it = jobs_.begin(); it != jobs_.end(); ) {
            auto cur = it++;
            if (cur->pos > progress_) {
                continue;
            }
            if (!cur->cancelled) {
                cur->cancelled = true;
                st_.cancelled++;
            }
            cur->stale = true;
            if (cur->inflight == 0) {
                erase_locked(cur);
            }
        }
    }

    // the first job in queue order with a chunk that nobody reads yet, or end()
    std::list<job>::iterator pick_locked() {
        auto best = jobs_.end();
        for (auto it = jobs_.begin(); it != jobs_.end(); ++it) {
            if (it->cancelled || it->next >= it->chunks.size()) {
                continue;
            }
            if (best == jobs_.end() || it->pos < best->pos || (it->pos == best->pos && (it->rank < best->rank || (it->rank == best->rank && it->order < best->order)))) {
                best = it;
            }
        }
        return best;
    }

    void classify_locked(int layer, size_t idx, int64_t step, int cls) {
        if (cls_step_[idx] != step) {
            touched_[(size_t) layer].push_back((int32_t) idx);
        }
        cls_step_[idx] = step;
        cls_[idx]      = (uint8_t) cls;
    }

    // a newer prediction (ids[0 .. n)) of `layer`: the queued experts of this layer and step follow it
    void correct_locked(int layer, int64_t step, const int32_t * ids, int n) {
        const size_t  base = (size_t) layer*cfg_.n_expert;
        const int64_t pos  = position(layer, step);
        for (auto it = jobs_.begin(); it != jobs_.end(); ) {
            auto cur = it++;
            if (cur->pos != pos || cur->stale) {
                continue;
            }
            if (std::find(ids, ids + n, (int32_t) (cur->index - base)) != ids + n) {
                cur->cancelled = false;     // also revives an expert removed before while a chunk of it was in flight
                cur->rank      = 0;
                classify_locked(layer, cur->index, step, CONFIRMED);
            } else if (!cur->cancelled) {
                cur->cancelled = true;
                classify_locked(layer, cur->index, step, REMOVED);
                if (cur->inflight == 0) {
                    erase_locked(cur);
                }
            }
        }
    }

    void predict_loop() {
        const ggml_type_traits_cpu * t8   = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        const size_t                 rrow = ggml_row_size(GGML_TYPE_Q8_0, cfg_.n_embd);
        std::vector<char>            xq_buf(rrow + 64);
        char *                       xq = xq_buf.data() + ((64 - ((uintptr_t) xq_buf.data() & 63)) & 63);
        std::vector<float>           logit((size_t) cfg_.n_expert);
        while (true) {
            task t;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_task_.wait(lk, [this]() { return stop_ || !q_.empty(); });
                if (stop_) {
                    return;
                }
                t = std::move(q_.front());
                q_.pop_front();
                predicting_ = true;
                st_.tasks++;
            }
            const int n_h = (int) (t.vram.size()/(size_t) cfg_.n_expert);
            const auto tp = std::chrono::steady_clock::now();
            t8->from_float(t.x.data(), xq, cfg_.n_embd);
            for (int h = 0; h < n_h; ++h) {
                const int target = t.layer + 1 + h;
                for (int e = 0; e < cfg_.n_expert; ++e) {
                    t8->vec_dot(cfg_.n_embd, &logit[(size_t) e], 0, cfg_.router[(size_t) target] + (size_t) e*rrow, 0, xq, 0, 1);
                }
                int32_t   ids[MAX_K], cold[MAX_K];
                const int n = choose(logit.data(), cfg_.bias[(size_t) target], cfg_.gate, cfg_.n_expert, t.vram.data() + (size_t) h*cfg_.n_expert, std::min(cfg_.k, MAX_K), ids);
                const moe_lean::layer_banks & lb = cfg_.lb[target];
                const bool reads = h < cfg_.h_read;
                const int  nc    = reads && n > 0 ? cfg_.absent(lb, ids, n, cold) : 0;
                std::lock_guard<std::mutex> lk(mtx_);
                if (position(target, t.step) <= progress_) {
                    continue;       // that layer already asked
                }
                record & r = rec_[(size_t) target*MAX_H + h];
                r.step = t.step;
                r.n    = n;
                std::memcpy(r.ids, ids, sizeof(int32_t)*(size_t) n);
                st_.h[h].predicted++;
                st_.absent_fail += nc < 0;
                if (reads && cfg_.correct) {
                    correct_locked(target, t.step, ids, n);
                }
                for (int i = 0; i < nc; ++i) {
                    const size_t idx = (size_t) target*cfg_.n_expert + cold[i];
                    if (queued_[idx] || stamp_[idx] == t.step) {
                        st_.already++;
                        continue;
                    }
                    job j;
                    j.index = idx;
                    j.step  = t.step;
                    j.pos   = position(target, t.step);
                    j.order = order_++;
                    for (const moe_lean::bank * b : { &lb.up, &lb.gate, &lb.down }) {
                        const char * p = b->data + (size_t) cold[i]*b->expert_bytes;
                        for (size_t off = 0; off < b->expert_bytes; off += cfg_.chunk) {
                            j.chunks.push_back({ p + off, std::min(cfg_.chunk, b->expert_bytes - off) });
                        }
                    }
                    queued_[idx]   = 1;
                    cls_step_[idx] = -1;        // an expert removed earlier and chosen again counts as new
                    st_.queued++;
                    jobs_.push_back(std::move(j));
                }
                cv_job_.notify_all();
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                st_.predict_us += us_since(tp);
                predicting_ = false;
                if (jobs_.empty() && q_.empty()) {
                    cv_idle_.notify_all();
                }
            }
        }
    }

    void fetch_loop() {
        std::unique_lock<std::mutex> lk(mtx_);
        while (true) {
            auto it = jobs_.end();
            cv_job_.wait(lk, [this, &it]() {
                if (stop_) {
                    return true;
                }
                if (demand_ > 0 || needed_inflight_ > 0) {
                    return false;
                }
                it = pick_locked();
                return it != jobs_.end();
            });
            if (stop_) {
                return;
            }
            const auto c = it->chunks[it->next++];      // std::list: the iterator stays valid, only a job with no read in flight is erased
            it->inflight++;
            lk.unlock();
            const auto tr = std::chrono::steady_clock::now();
            cfg_.read(c.first, c.second);
            const double us = us_since(tr);
            lk.lock();
            st_.chunks++;
            st_.bytes   += (int64_t) c.second;
            st_.read_us += us;
            it->inflight--;
            it->done++;
            if (it->needed && --needed_inflight_ == 0) {
                cv_job_.notify_all();
            }
            const bool complete = it->done == it->chunks.size();
            if (complete) {
                stamp_[it->index] = it->step;
                st_.fetched++;
            }
            if (it->inflight == 0 && (complete || it->cancelled)) {
                erase_locked(it);
            }
        }
    }

    config                   cfg_;
    std::mutex               mtx_;
    std::condition_variable  cv_task_, cv_job_, cv_idle_;
    std::deque<task>         q_;
    std::list<job>           jobs_;
    std::vector<record>      rec_;       // [n_layer][MAX_H]: the latest prediction of a layer per horizon
    std::vector<uint8_t>     queued_;    // [n_layer*n_expert]: a job exists
    std::vector<int64_t>     stamp_;     // [n_layer*n_expert]: the step in which the read-ahead read it completely
    std::vector<uint8_t>     cls_;       // [n_layer*n_expert]: the correction verdict in step cls_step_
    std::vector<int64_t>     cls_step_;
    std::vector<std::vector<int32_t>> touched_;   // [n_layer]: experts with a correction verdict
    int64_t                  progress_ = -1;
    int64_t                  order_    = 0;
    int                      demand_   = 0;
    int                      needed_inflight_ = 0;
    std::chrono::steady_clock::time_point demand_start_;
    std::vector<std::thread> th_;
    stats                    st_;
    bool                     predicting_ = false;
    bool                     stop_       = false;
};

} // namespace moe_ahead
