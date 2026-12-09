#include "llama-ple-readahead.h"

#include "llama-hparams.h"
#include "llama-impl.h"

#include "ggml.h"

#include <algorithm>

// The rows of a block are asked for in table order, which reads faster than token order. Longer blocks read faster still,
// but the first tokens of a block are then ready later. A slice is short, so a new current job is taken up soon.
static constexpr size_t BLOCK_TOKENS = 8192;
static constexpr size_t SLICE_ROWS   = 4096;

llama_ple_readahead::llama_ple_readahead(const ggml_tensor * table, rows_fn fn, bool log) : table(table), fn(std::move(fn)), log(log) {
    thread = std::thread([this]() { run(); });
}

llama_ple_readahead::~llama_ple_readahead() {
    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
    }
    cv.notify_one();
    thread.join();
}

void llama_ple_readahead::hint(const llama_token * tokens, size_t n, bool next) {
    std::vector<llama_token> v(tokens, tokens + n);
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!next && v == nxt.tokens) {
            // the decode that was announced starts now: keep what was already read
            cur = std::move(nxt);
            nxt = job_t();
        } else {
            job_t & job = next ? nxt : cur;
            job = job_t();
            job.tokens = std::move(v);
            job.id     = ++n_jobs;
        }
    }
    cv.notify_one();
}

void llama_ple_readahead::run() {
    std::vector<llama_token> block;
    std::vector<int32_t>     rows;

    std::unique_lock<std::mutex> lock(mutex);
    while (true) {
        cv.wait(lock, [this]() { return stop || cur.pending() || nxt.pending(); });
        if (stop) {
            return;
        }

        job_t &        job = cur.pending() ? cur : nxt;
        const uint64_t id  = job.id;

        // one step: the rows of the next block, or one slice of them
        const bool   compute = job.issued == job.rows.size();
        const size_t i0      = job.done;
        const size_t i1      = std::min(job.tokens.size(), i0 + BLOCK_TOKENS);
        size_t       before  = 0;
        if (compute) {
            // a few tokens before the block are the history of its first tokens
            before = std::min<size_t>(i0, LLAMA_MAX_PLE_NGRAM);
            block.assign(job.tokens.begin() + (i0 - before), job.tokens.begin() + i1);
        } else {
            rows.assign(job.rows.begin() + job.issued, job.rows.begin() + std::min(job.rows.size(), job.issued + SLICE_ROWS));
        }

        lock.unlock();

        const int64_t t0 = ggml_time_us();
        if (compute) {
            rows.clear();
            fn(block.data(), before, block.size(), rows);
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        } else {
            llama_prefetch_rows(table, rows.data(), rows.size());
        }
        const int64_t t_us = ggml_time_us() - t0;

        lock.lock();

        // the job may have been replaced or moved meanwhile
        job_t * j = cur.id == id ? &cur : nxt.id == id ? &nxt : nullptr;
        if (j == nullptr) {
            continue;
        }
        if (compute) {
            j->rows.swap(rows);
            j->issued = 0;
            j->done   = i1;
        } else {
            j->issued += rows.size();
        }
        j->t_us += t_us;
        if (!j->pending()) {
            if (log) {
                LLAMA_LOG_WARN("lm-prefill: ple read-ahead: %zu tokens (%s decode) asked for in %.0f ms\n",
                        j->tokens.size(), j == &cur ? "this" : "the next", j->t_us/1000.0);
            }
            j->rows.clear();
            j->issued = 0;
        }
    }
}
