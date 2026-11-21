#pragma once

// llama_expert_source: reads extents of model files into caller-owned buffers WITHOUT the mmap fault path.
//
// Why (docs/plans/deepseek-v41-support-plan.md, P4, measured 2026-11-20/21): the routed experts of DeepSeek V4.1 are 123 GiB, more than the
// RAM, so every expert byte of a prefill sweep or a decode miss comes from the SSD. Faulting mmap pages reads 4 KiB at a time from one
// thread's page-fault handler (17 ms per 9 MB expert at one thread against 2.6 ms with two direct readers, and ~4x slower overall); a handful of
// threads issuing large unbuffered reads reaches the device (3.5 GB/s on this machine) and keeps the page cache out of it.
//
// Contract
//  - A request is (file index, offset, length, destination). The destination receives the bytes of [offset, offset + length) at dst + skew,
//    where skew = offset - align_down(offset, 4096): unbuffered reads need a 4 KiB aligned file offset, size and memory address, so the reader
//    widens the extent and tells the caller where its bytes start. The destination must be 4 KiB aligned and hold aligned_len(offset, length) bytes.
//  - Nothing here touches CUDA, a stream or an allocator. The caller owns the buffers (typically cudaHostAlloc'd, pinned) and decides when they
//    may be reused: a buffer belongs to the reader from submit() until the request's completion is reported.
//  - A failure is loud: a short read, an I/O error, a bad file index, a destination that is too small or misaligned all fail the request, the
//    batch reports failure, and the message names the file, the offset and the length. There is no retry and no silent fallback to mmap.
//  - Completion is observable per request (callback, called on a reader thread: keep it short and thread-safe) and per batch (wait()).

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class llama_expert_source {
public:
    static constexpr uint64_t ALIGN = 4096;

    struct config {
        int  n_readers = 3;      // reader threads; 2 saturate the NVMe measured here, 3-4 leave headroom
        bool direct    = true;   // unbuffered (FILE_FLAG_NO_BUFFERING / O_DIRECT where available); false = ordinary buffered reads (tests, tmpfs)
    };

    struct request {
        int       file = 0;          // index into the list given to open()
        uint64_t  offset = 0;        // byte offset inside the file
        uint64_t  length = 0;        // bytes wanted (> 0)
        void *    dst = nullptr;     // 4 KiB aligned; receives the widened extent
        uint64_t  dst_cap = 0;       // bytes available at dst
        // results, valid once the request is reported done
        uint64_t  skew = 0;          // the wanted bytes are at (char *) dst + skew
        int       status = 0;        // 0 ok, otherwise an error code (see error_text)
        std::string error_text;      // why it failed (empty when ok)
        double    seconds = 0.0;     // time the read itself took on its reader thread
    };

    using request_cb = std::function<void(request &)>;

    llama_expert_source();
    ~llama_expert_source();
    llama_expert_source(const llama_expert_source &) = delete;
    llama_expert_source & operator=(const llama_expert_source &) = delete;

    // open the files (read-only) and start the readers; false with `err` set when a file cannot be opened
    bool open(const std::vector<std::string> & files, const config & cfg, std::string & err);
    void close();
    bool is_open() const { return opened; }

    // the bytes the destination of a request for [offset, offset + length) must hold
    static uint64_t aligned_len(uint64_t offset, uint64_t length);
    static uint64_t skew_of(uint64_t offset) { return offset % ALIGN; }

    // queue a batch; returns a nonzero batch id, or 0 with `err` set when the batch is refused (nothing is queued then).
    // The requests must stay alive and untouched until the batch is reported done. `cb` (optional) is called once per request.
    uint64_t submit(request * reqs, size_t n, std::string & err, request_cb cb = nullptr);

    // block until every request of the batch is done; false (with `err` naming the first failed extent) when any failed
    bool wait(uint64_t batch, std::string & err);

    // submit + wait
    bool read(request * reqs, size_t n, std::string & err);

    struct stats {
        uint64_t n_requests = 0;
        uint64_t n_failed   = 0;
        uint64_t bytes      = 0;      // bytes read from the device, widening included
        double   busy_s     = 0.0;    // sum of the readers' time inside the read call
    };
    stats get_stats() const;

private:
    struct batch;
    struct job {
        std::shared_ptr<batch> b;
        size_t                 index = 0;
    };

    void reader_main(int id);
    void run_job(int reader, const job & j);

    bool opened = false;
    config cfg_;
    std::vector<std::string> files_;
    std::vector<uint64_t>    file_size_;

    std::mutex              mu;
    std::condition_variable cv_work;
    std::vector<job>        queue;      // FIFO by index (head at qhead)
    size_t                  qhead = 0;
    bool                    stopping = false;
    std::vector<std::thread> threads;

    std::mutex                                      bmu;
    uint64_t                                        next_batch = 1;
    std::vector<std::pair<uint64_t, std::shared_ptr<batch>>> live;

    // per-reader, per-file OS handles (opened lazily by the reader that uses them)
    struct handles;
    std::unique_ptr<handles> h;

    std::atomic<uint64_t> st_req{0}, st_fail{0}, st_bytes{0};
    std::atomic<uint64_t> st_busy_ns{0};
};
