#pragma once

// llama_expert_pool: a RAM tier of routed-expert slices for models whose experts do not fit in memory (DeepSeek V4.1: 123 GiB of experts, ~60 GiB of RAM).
// docs/plans/deepseek-v41-support-plan.md, T-DV-11 and decision D-DV-14.
//
// What it is: for every bank (a layer's gate, up or down expert tensor) a RESERVED virtual address range of the bank's size. The slice of expert e of bank (layer, k) lives at
// base(layer, k) + e * slice_bytes(layer, k) - the same addressing as the model's own tensor, so an engine-owned ggml tensor view with that `data` pointer and the model's strides can
// be handed to code that reads `data + e * nb[2]` (the hybrid engine's host leg, its promotions). A slice has bytes behind its address only while it is RESIDENT: acquire() reads the
// missing slices of the asked experts from the model files through llama_expert_source (unbuffered, no mmap fault path), commits their pages and pins them; release() unpins; a slice that
// is not pinned may be evicted (least recently used first) when the pool is over its capacity, which decommits its pages. Touching a non-resident slice is an access violation, by design:
// there is no silent fallback to another source.
//
// Slices are not page aligned (3.0 MB at an arbitrary file offset), so neighbouring experts share a boundary page: pages are committed and decommitted by a reference count per page.
//
// Thread safety: every public member may be called from any thread. The entry table is guarded by one mutex, which is NOT held while slice bytes are written: a slice being
// written (from the disk by acquire, from memory by put) is in a 'filling' state that eviction, drop and other callers respect (a caller that needs it waits until it is resident).
// Disk reads are serialised by a second mutex (one staging arena). With expert swap the hybrid engine has two callers: its host thread (acquire) and its copy thread (put, acquire).

#include "llama-expert-source.h"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

class llama_expert_pool {
public:
    struct bank_desc {
        int      file        = 0;     // index into the file list of open()
        uint64_t offset      = 0;     // byte offset of expert 0 of this bank in that file
        uint64_t slice_bytes = 0;     // bytes of one expert's slice (the bank holds n_expert of them, back to back)
    };

    struct config {
        uint64_t capacity_bytes = 0;  // resident bytes the pool keeps (pinned slices may exceed it for the length of an acquire; acquire() fails loudly when even that does not fit)
        int      n_readers      = 3;
        bool     direct         = true;
        int      wait_ms        = 10000;   // longest wait of a call for a slice that another call is filling (a memcpy or a disk read); then it fails loudly
        int      reserve_wait_ms = 20;     // longest wait of acquire for a reserved slice's put; then acquire takes the reservation over and reads the slice itself. The put may come from a
                                           // thread that makes CUDA calls (the hybrid engine's copy thread), which the host thread must never wait on for long (a GPU that spins on the host thread)
    };

    struct stats {
        uint64_t hits = 0;            // asked slices that were resident
        uint64_t loads = 0;           // slices read from disk
        uint64_t evictions = 0;
        uint64_t puts = 0;            // slices put in from memory (put)
        uint64_t put_resident = 0;    // put calls that found the slice resident already
        uint64_t reserves = 0;        // reservations made (reserve)
        uint64_t reserve_waits = 0;   // acquire calls that waited for a slice being filled or reserved (instead of reading it)
        uint64_t reserve_takeovers = 0; // reserved slices acquire read itself because their put did not come within reserve_wait_ms
        double   reserve_wait_s = 0.0;
        uint64_t drops = 0;           // slices dropped on request (drop)
        uint64_t bytes_read = 0;
        uint64_t resident_bytes = 0;  // sum of resident slices
        uint64_t committed_bytes = 0; // pages actually committed (>= resident_bytes - shared boundary pages)
        double   read_s = 0.0;        // wall time acquire() spent waiting for the reader
    };

    llama_expert_pool();
    ~llama_expert_pool();
    llama_expert_pool(const llama_expert_pool &) = delete;
    llama_expert_pool & operator=(const llama_expert_pool &) = delete;

    // banks[layer][k], k = 0 up, 1 gate, 2 down (the order is the caller's; the pool only stores it); false with `err` set on any refusal
    bool open(const std::vector<std::string> & files, int n_layer, int n_expert, const std::vector<std::array<bank_desc, 3>> & banks, const config & cfg, std::string & err);
    void close();
    bool is_open() const { return opened; }

    // the reserved range of a bank; slice e starts at base + e * slice_bytes. Valid for the life of the pool, backed only while the slice is resident.
    char *   base(int layer, int k) const;
    uint64_t slice_bytes(int layer, int k) const;

    // make the three slices of each listed expert of `layer` resident and pin them (a repeated id in one call is pinned once per occurrence and must be released as often);
    // blocks until the bytes are in. On failure nothing stays pinned and `err` names the extent.
    bool acquire(int layer, const int32_t * ids, int n, std::string & err);
    void release(int layer, const int32_t * ids, int n);

    // resident test (no pin): true when the three slices are in memory now
    bool resident(int layer, int expert) const;

    // Exclusive tiers (LLAMA_MOE_HYBRID_SWAP): the caller moves slices in and out itself.
    // put: make a slice resident with the given bytes (src[k] = bank k's slice_bytes), evicting others if needed; it stays unpinned. A slice that is resident already is left as it is.
    // The bytes are copied without the table mutex held. A reserved slice (reserve) is filled by this call.
    bool put(int layer, int expert, const void * const * src, std::string & err);
    // reserve: announce that a put of this slice will follow (its bytes are on their way, e.g. a copy-back from the card): room is made and its pages are committed now, and an
    // acquire of it waits for that put (up to config::reserve_wait_ms, then it reads the slice itself) instead of reading the model file at once. False (nothing happens): resident,
    // being filled, reserved already, or no room. Every reservation must be followed by put or cancel
    bool reserve(int layer, int expert);
    // cancel: give a reservation up (its put will not come); waiters then read the slice from the model file
    void cancel(int layer, int expert);
    // drop: give the slice's pages back now. False (nothing happens): not resident, or pinned.
    bool drop(int layer, int expert);
    // compare: read the slice from the model files and compare it with src[k]. False with `err` set when the read fails; otherwise `same` is the outcome.
    bool compare(int layer, int expert, const void * const * src, bool & same, std::string & err);

    stats get_stats() const;

private:
    struct entry {
        uint8_t  state = 0;           // 0 absent, 1 resident, 2 filling (a call writes its bytes without the mutex), 3 reserved (a put will fill it). 2 and 3 count as resident bytes,
                                      // are never evicted or dropped, and are not readable: a caller that needs one waits on `cv`
        uint32_t pins  = 0;
        uint64_t tick  = 0;           // last use (acquire), for the LRU order
    };
    struct bank_state {
        bank_desc d;
        char *    base = nullptr;
        uint64_t  n_pages = 0;
        std::vector<uint16_t> page_refs;      // resident slices overlapping each page
    };

    bool commit_slice(int layer, int expert);     // page references up, commit the pages that become referenced (mutex held)
    void decommit_slice(int layer, int expert);   // page references down, decommit the pages that become unreferenced (mutex held)
    bool make_room(uint64_t need, std::string & err);
    uint64_t expert_bytes(int layer) const;
    // wait (mutex held through `lk`) until none of the listed experts is filling, and none is reserved or cfg_.reserve_wait_ms has passed (the reserved ones left are taken over by
    // the caller); false with `err` set when a slice stays filling for cfg_.wait_ms
    bool wait_settled(std::unique_lock<std::mutex> & lk, int layer, const int32_t * ids, int n, std::string & err);
    // read the three slices of each listed expert into staging_ and hand every finished one to done(expert, bank, bytes, n) on its reader thread (read_mu held, mu NOT held)
    template <typename F> bool read_slices(int layer, const std::vector<int> & experts, F done, std::string & err);

    bool opened = false;
    bool broken_ = false;          // a page commit failed half way: the page accounting is no longer trustworthy, every later acquire is refused
    config cfg_;
    int n_layer_ = 0;
    int n_expert_ = 0;
    uint64_t page_ = 4096;

    mutable std::mutex mu;
    std::condition_variable cv;                   // an entry left state 2 or 3
    std::mutex read_mu;                           // disk reads: src_ and staging_
    std::vector<std::array<bank_state, 3>> banks_;
    std::vector<entry> entries_;                  // [layer * n_expert + expert]
    uint64_t tick_ = 0;
    stats st_;

    llama_expert_source src_;
    // staging for the aligned reads: one arena, handed out per request inside an acquire (the slice bytes are copied out as each read completes)
    std::vector<void *> staging_;
    std::vector<uint64_t> staging_cap_;
};
