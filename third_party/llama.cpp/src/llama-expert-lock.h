#pragma once

// llama_page_locker: keeps a chosen set of memory pages resident (VirtualLock). The hybrid MoE engine uses it (opt-in, --hybrid-moe-ram-lock-mib) to hold in system memory the most used
// routed experts that are NOT in its video-memory cache; the host expert tensors are views of the memory-mapped model file, and without a lock Windows alone decides what stays.
// No ggml and no CUDA dependency, and the OS calls are injected, so the host test (tests/test-expert-lock.cpp) drives it with fakes and with the real calls.
//
// Windows page locks do not nest (one VirtualUnlock releases a page however often it was locked; measured 2026-11-26) and neighbouring expert slices share boundary pages, so the class
// holds ONE set of locked pages and moves it to the wanted set; it never locks or unlocks expert by expert.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

// sorted, disjoint, non-touching half-open intervals [first, last) of page numbers
using llama_page_runs = std::vector<std::pair<uint64_t, uint64_t>>;

void            llama_page_runs_normalize(llama_page_runs & r);                                       // sort, drop empty ones, merge overlapping and touching ones
llama_page_runs llama_page_runs_minus(const llama_page_runs & a, const llama_page_runs & b);          // the pages of a that are not in b (both normalized)
bool            llama_page_runs_covers(const llama_page_runs & a, uint64_t first, uint64_t last);     // every page of [first, last) is in a (normalized)
uint64_t        llama_page_runs_count(const llama_page_runs & a);                                     // pages

struct llama_expert_lock_query {
    size_t           n           = 0;         // experts
    const double *   score       = nullptr;   // [n] popularity, higher = more used
    const uint8_t *  excluded    = nullptr;   // [n] != 0: not to be locked (it sits in the video-memory cache)
    const uint8_t *  held        = nullptr;   // [n] != 0: locked now
    const uint64_t * cost        = nullptr;   // [n] bytes the expert's pages take (an upper bound: shared pages are counted for both neighbours)
    uint64_t         budget      = 0;         // bytes of all chosen experts together
    uint64_t         max_new     = 0;         // bytes of experts that are not held yet, per call (this bounds the disk read of one update)
    double           min_score   = 0.0;       // an expert below this score is not worth a lock
    double           keep_factor = 1.0;       // the score of a held expert counts this much more (against churn)
};

// the experts to hold, best first
std::vector<uint32_t> llama_expert_lock_choose(const llama_expert_lock_query & q);

struct llama_page_lock_ops {
    std::function<bool(uint64_t addr, uint64_t bytes)> lock;        // false = refused
    std::function<bool(uint64_t addr, uint64_t bytes)> unlock;
    std::function<void(uint64_t addr, uint64_t bytes)> prefetch;    // a read-ahead hint issued before a lock; may be empty
};

class llama_page_locker {
public:
    llama_page_locker(llama_page_lock_ops ops, uint64_t page_bytes, uint64_t chunk_bytes);
    ~llama_page_locker() { release_all(); }
    llama_page_locker(const llama_page_locker &) = delete;
    llama_page_locker & operator=(const llama_page_locker &) = delete;

    // move the locked set to `want` (normalized): first release the pages that left it, then lock the new ones, at most `chunk_bytes` per OS call; stop() is asked before every
    // lock call and ends the update early. false: the OS refused a single page (the pages locked so far stay locked and are in held())
    bool apply(const llama_page_runs & want, const std::function<bool()> & stop);
    void release_all();

    const llama_page_runs & held() const { return held_; }
    uint64_t page_bytes() const { return page_; }
    uint64_t last_locked_pages() const { return last_locked_; }
    uint64_t last_unlocked_pages() const { return last_unlocked_; }

private:
    bool lock_range(uint64_t first, uint64_t last);      // halves a refused range (one call cannot span two mappings)
    void unlock_range(uint64_t first, uint64_t last);
    void hold(uint64_t first, uint64_t last);

    llama_page_lock_ops ops_;
    uint64_t            page_;
    uint64_t            chunk_pages_;
    llama_page_runs     held_;
    uint64_t            last_locked_   = 0;
    uint64_t            last_unlocked_ = 0;
};

// the real calls (Windows); the functions are empty on other systems
llama_page_lock_ops llama_page_lock_os_ops();
uint64_t            llama_page_lock_os_page_bytes();
// raise the minimum working set of this process so that `bytes` can be locked (no administrator right is needed; measured 2026-11-26)
bool                llama_page_lock_os_reserve(uint64_t bytes, std::string & err);
