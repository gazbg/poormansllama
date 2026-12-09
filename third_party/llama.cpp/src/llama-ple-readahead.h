#pragma once

#include "llama.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

struct ggml_tensor;

// Reads ahead, on its own thread, the rows that a memory-mapped embedding table will be asked for.
// It only asks the OS to cache pages (llama_prefetch_rows). The graph still computes and reads its own rows.
class llama_ple_readahead {
public:
    // appends the table rows of tokens[i0, i1) to `rows`
    using rows_fn = std::function<void(const llama_token * tokens, size_t i0, size_t i1, std::vector<int32_t> & rows)>;

    llama_ple_readahead(const ggml_tensor * table, rows_fn fn, bool log);
    ~llama_ple_readahead();

    // tokens of the decode that starts now (next = false, read first) or of the decode after it (next = true)
    // a call replaces the earlier request of the same kind
    void hint(const llama_token * tokens, size_t n, bool next);

private:
    struct job_t {
        std::vector<llama_token> tokens;
        size_t               done   = 0;   // tokens whose rows were computed
        std::vector<int32_t> rows;         // sorted rows of the block that is being asked for
        size_t               issued = 0;   // how many of them were asked for
        uint64_t             id     = 0;
        int64_t              t_us   = 0;   // time spent on this job

        bool pending() const { return done < tokens.size() || issued < rows.size(); }
    };

    void run();

    const ggml_tensor * table;
    rows_fn             fn;
    const bool          log;

    std::mutex              mutex;
    std::condition_variable cv;
    job_t    cur;
    job_t    nxt;
    uint64_t n_jobs = 0;
    bool     stop   = false;

    std::thread thread;
};
