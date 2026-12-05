// llama_expert_pool: see llama-expert-pool.h

#include "llama-expert-pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <set>

#if defined(_WIN32)
#   define WIN32_LEAN_AND_MEAN
#   define NOMINMAX
#   include <windows.h>
#   include <malloc.h>
static void * pool_aligned_alloc(size_t n) { return _aligned_malloc(n, 4096); }
static void   pool_aligned_free(void * p) { _aligned_free(p); }
#else
#   include <sys/mman.h>
#   include <cstdlib>
static void * pool_aligned_alloc(size_t n) { return aligned_alloc(4096, (n + 4095) / 4096 * 4096); }
static void   pool_aligned_free(void * p) { free(p); }
#endif

namespace {

char * os_reserve(uint64_t bytes) {
#if defined(_WIN32)
    return (char *) VirtualAlloc(nullptr, (SIZE_T) bytes, MEM_RESERVE, PAGE_NOACCESS);
#else
    void * p = mmap(nullptr, (size_t) bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? nullptr : (char *) p;
#endif
}

bool os_commit(char * p, uint64_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(p, (SIZE_T) bytes, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
    return mprotect(p, (size_t) bytes, PROT_READ | PROT_WRITE) == 0;
#endif
}

void os_decommit(char * p, uint64_t bytes) {
#if defined(_WIN32)
    VirtualFree(p, (SIZE_T) bytes, MEM_DECOMMIT);
#else
    madvise(p, (size_t) bytes, MADV_DONTNEED);
    mprotect(p, (size_t) bytes, PROT_NONE);
#endif
}

void os_release(char * p, uint64_t bytes) {
#if defined(_WIN32)
    (void) bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, (size_t) bytes);
#endif
}

using clk = std::chrono::steady_clock;

} // namespace

llama_expert_pool::llama_expert_pool() = default;

llama_expert_pool::~llama_expert_pool() {
    close();
}

bool llama_expert_pool::open(const std::vector<std::string> & files, int n_layer, int n_expert, const std::vector<std::array<bank_desc, 3>> & banks, const config & cfg, std::string & err) {
    if (opened) {
        err = "expert pool is already open";
        return false;
    }
    if (n_layer < 1 || n_expert < 1 || (int) banks.size() != n_layer || cfg.capacity_bytes == 0) {
        err = "expert pool: bad geometry or a zero capacity";
        return false;
    }
    llama_expert_source::config sc;
    sc.n_readers = cfg.n_readers;
    sc.direct    = cfg.direct;
    if (!src_.open(files, sc, err)) {
        return false;
    }
    cfg_      = cfg;
    n_layer_  = n_layer;
    n_expert_ = n_expert;
    banks_.assign((size_t) n_layer, std::array<bank_state, 3>());
    for (int l = 0; l < n_layer; ++l) {
        for (int k = 0; k < 3; ++k) {
            bank_state & b = banks_[(size_t) l][(size_t) k];
            b.d = banks[(size_t) l][(size_t) k];
            if (b.d.slice_bytes == 0 || b.d.file < 0 || (size_t) b.d.file >= files.size()) {
                err = "expert pool: bank (layer " + std::to_string(l) + ", " + std::to_string(k) + ") has a zero slice or a bad file index";
                close();
                return false;
            }
            const uint64_t total = b.d.slice_bytes * (uint64_t) n_expert;
            b.n_pages = (total + page_ - 1) / page_;
            b.base    = os_reserve(b.n_pages * page_);
            if (b.base == nullptr) {
                err = "expert pool: could not reserve " + std::to_string(b.n_pages * page_) + " bytes of address space for bank (layer " + std::to_string(l) + ", " + std::to_string(k) + ")";
                close();
                return false;
            }
            b.page_refs.assign((size_t) b.n_pages, 0);
        }
    }
    entries_.assign((size_t) n_layer * (size_t) n_expert, entry());
    tick_  = 0;
    st_    = stats();
    broken_ = false;
    opened = true;
    return true;
}

void llama_expert_pool::close() {
    std::lock_guard<std::mutex> lk(mu);
    src_.close();
    for (auto & per_layer : banks_) {
        for (bank_state & b : per_layer) {
            if (b.base != nullptr) {
                os_release(b.base, b.n_pages * page_);
                b.base = nullptr;
            }
        }
    }
    banks_.clear();
    entries_.clear();
    for (void * p : staging_) {
        pool_aligned_free(p);
    }
    staging_.clear();
    staging_cap_.clear();
    opened = false;
}

char * llama_expert_pool::base(int layer, int k) const {
    return banks_[(size_t) layer][(size_t) k].base;
}

uint64_t llama_expert_pool::slice_bytes(int layer, int k) const {
    return banks_[(size_t) layer][(size_t) k].d.slice_bytes;
}

bool llama_expert_pool::resident(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(mu);
    return entries_[(size_t) layer * (size_t) n_expert_ + (size_t) expert].state == 1;
}

llama_expert_pool::stats llama_expert_pool::get_stats() const {
    std::lock_guard<std::mutex> lk(mu);
    return st_;
}

bool llama_expert_pool::commit_slice(int layer, int expert) {
    for (int k = 0; k < 3; ++k) {
        bank_state & b = banks_[(size_t) layer][(size_t) k];
        const uint64_t s0 = (uint64_t) expert * b.d.slice_bytes;
        const uint64_t p0 = s0 / page_;
        const uint64_t p1 = (s0 + b.d.slice_bytes - 1) / page_;
        uint64_t run_start = 0, run_len = 0;
        auto flush = [&]() -> bool {
            if (run_len == 0) {
                return true;
            }
            if (!os_commit(b.base + run_start * page_, run_len * page_)) {
                return false;
            }
            st_.committed_bytes += run_len * page_;
            run_len = 0;
            return true;
        };
        for (uint64_t p = p0; p <= p1; ++p) {
            if (b.page_refs[(size_t) p]++ == 0) {
                if (run_len == 0) {
                    run_start = p;
                }
                run_len++;
            } else if (!flush()) {
                return false;
            }
        }
        if (!flush()) {
            return false;
        }
    }
    return true;
}

void llama_expert_pool::decommit_slice(int layer, int expert) {
    for (int k = 0; k < 3; ++k) {
        bank_state & b = banks_[(size_t) layer][(size_t) k];
        const uint64_t s0 = (uint64_t) expert * b.d.slice_bytes;
        const uint64_t p0 = s0 / page_;
        const uint64_t p1 = (s0 + b.d.slice_bytes - 1) / page_;
        uint64_t run_start = 0, run_len = 0;
        auto flush = [&]() {
            if (run_len != 0) {
                os_decommit(b.base + run_start * page_, run_len * page_);
                st_.committed_bytes -= run_len * page_;
                run_len = 0;
            }
        };
        for (uint64_t p = p0; p <= p1; ++p) {
            if (--b.page_refs[(size_t) p] == 0) {
                if (run_len == 0) {
                    run_start = p;
                }
                run_len++;
            } else {
                flush();
            }
        }
        flush();
    }
}

bool llama_expert_pool::make_room(uint64_t need, std::string & err) {
    while (st_.resident_bytes + need > cfg_.capacity_bytes) {
        // the least recently used resident entry that nobody has pinned
        size_t best = (size_t) -1;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const entry & e = entries_[i];
            if (e.state == 1 && e.pins == 0 && (best == (size_t) -1 || e.tick < entries_[best].tick)) {
                best = i;
            }
        }
        if (best == (size_t) -1) {
            err = "expert pool: " + std::to_string(need) + " more bytes do not fit in the capacity of " + std::to_string(cfg_.capacity_bytes) + " bytes (every resident slice is pinned)";
            return false;
        }
        const int l = (int) (best / (size_t) n_expert_);
        const int e = (int) (best % (size_t) n_expert_);
        uint64_t freed = 0;
        for (int k = 0; k < 3; ++k) {
            freed += banks_[(size_t) l][(size_t) k].d.slice_bytes;
        }
        decommit_slice(l, e);
        entries_[best].state = 0;
        st_.resident_bytes -= freed;
        st_.evictions++;
    }
    return true;
}

template <typename F> bool llama_expert_pool::read_slices(int layer, const std::vector<int> & experts, F done, std::string & err) {
    std::vector<llama_expert_source::request> reqs;
    reqs.reserve(experts.size() * 3);
    for (int e : experts) {
        for (int k = 0; k < 3; ++k) {
            const bank_state & b = banks_[(size_t) layer][(size_t) k];
            llama_expert_source::request r;
            r.file    = b.d.file;
            r.offset  = b.d.offset + (uint64_t) e * b.d.slice_bytes;
            r.length  = b.d.slice_bytes;
            r.dst_cap = llama_expert_source::aligned_len(r.offset, r.length);
            const size_t idx = reqs.size();
            while (staging_.size() <= idx) {
                staging_.push_back(nullptr);
                staging_cap_.push_back(0);
            }
            if (staging_cap_[idx] < r.dst_cap) {
                if (staging_[idx] != nullptr) {
                    pool_aligned_free(staging_[idx]);
                }
                staging_[idx]     = pool_aligned_alloc((size_t) r.dst_cap);
                staging_cap_[idx] = staging_[idx] != nullptr ? r.dst_cap : 0;
                if (staging_[idx] == nullptr) {
                    err = "expert pool: could not allocate read staging";
                    return false;
                }
            }
            r.dst = staging_[idx];
            reqs.push_back(r);
        }
    }
    const uint64_t id = src_.submit(reqs.data(), reqs.size(), err, [&](llama_expert_source::request & r) {
        if (r.status == 0) {
            const size_t i = (size_t) (&r - reqs.data());
            done(experts[i / 3], (int) (i % 3), (const char *) r.dst + r.skew, (size_t) r.length);
        }
    });
    return id != 0 && src_.wait(id, err);
}

bool llama_expert_pool::put(int layer, int expert, const void * const * src, std::string & err) {
    std::lock_guard<std::mutex> lk(mu);
    if (!opened || broken_ || layer < 0 || layer >= n_layer_ || expert < 0 || expert >= n_expert_ || src == nullptr) {
        err = "expert pool: put refused (not open, unusable, or a bad layer / expert)";
        return false;
    }
    entry & en = entries_[(size_t) layer * (size_t) n_expert_ + (size_t) expert];
    if (en.state == 1) {
        en.tick = ++tick_;
        st_.put_resident++;
        return true;
    }
    uint64_t per_expert = 0;
    for (int k = 0; k < 3; ++k) {
        per_expert += banks_[(size_t) layer][(size_t) k].d.slice_bytes;
    }
    if (!make_room(per_expert, err)) {
        return false;
    }
    if (!commit_slice(layer, expert)) {
        err = "expert pool: could not commit the pages of expert " + std::to_string(expert) + " of layer " + std::to_string(layer);
        broken_ = true;
        return false;
    }
    for (int k = 0; k < 3; ++k) {
        const bank_state & b = banks_[(size_t) layer][(size_t) k];
        memcpy(b.base + (uint64_t) expert * b.d.slice_bytes, src[k], (size_t) b.d.slice_bytes);
    }
    en.state = 1;
    en.pins  = 0;
    en.tick  = ++tick_;
    st_.resident_bytes += per_expert;
    st_.puts++;
    return true;
}

bool llama_expert_pool::drop(int layer, int expert) {
    std::lock_guard<std::mutex> lk(mu);
    if (!opened || layer < 0 || layer >= n_layer_ || expert < 0 || expert >= n_expert_) {
        return false;
    }
    entry & en = entries_[(size_t) layer * (size_t) n_expert_ + (size_t) expert];
    if (en.state != 1 || en.pins > 0) {
        return false;
    }
    decommit_slice(layer, expert);
    en.state = 0;
    for (int k = 0; k < 3; ++k) {
        st_.resident_bytes -= banks_[(size_t) layer][(size_t) k].d.slice_bytes;
    }
    st_.drops++;
    return true;
}

bool llama_expert_pool::compare(int layer, int expert, const void * const * src, bool & same, std::string & err) {
    std::lock_guard<std::mutex> lk(mu);
    same = false;
    if (!opened || layer < 0 || layer >= n_layer_ || expert < 0 || expert >= n_expert_ || src == nullptr) {
        err = "expert pool: compare refused (not open, or a bad layer / expert)";
        return false;
    }
    std::atomic<int> differ{0};
    const bool ok = read_slices(layer, std::vector<int>{ expert }, [&](int, int k, const char * bytes, size_t n) {
        if (memcmp(bytes, src[k], n) != 0) {
            differ++;
        }
    }, err);
    if (!ok) {
        return false;
    }
    same = differ.load() == 0;
    return true;
}

bool llama_expert_pool::acquire(int layer, const int32_t * ids, int n, std::string & err) {
    std::lock_guard<std::mutex> lk(mu);
    if (!opened || layer < 0 || layer >= n_layer_ || ids == nullptr || n < 1) {
        err = "expert pool: not open, or a bad layer / empty request";
        return false;
    }
    if (broken_) {
        err = "expert pool: an earlier page commit failed, the pool is unusable";
        return false;
    }
    std::vector<int> missing;                 // distinct experts that must be read
    {
        std::set<int> seen;
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            if (e < 0 || e >= n_expert_) {
                err = "expert pool: expert id " + std::to_string(e) + " out of range";
                return false;
            }
            if (seen.insert(e).second && entries_[(size_t) layer * (size_t) n_expert_ + (size_t) e].state == 0) {
                missing.push_back(e);
            }
        }
    }
    uint64_t per_expert = 0;
    for (int k = 0; k < 3; ++k) {
        per_expert += banks_[(size_t) layer][(size_t) k].d.slice_bytes;
    }
    // the experts of this request are about to be pinned: mark the resident ones as used now so that making room cannot pick them
    ++tick_;
    for (int i = 0; i < n; ++i) {
        entry & en = entries_[(size_t) layer * (size_t) n_expert_ + (size_t) ids[i]];
        if (en.state == 1) {
            en.tick = tick_;
            en.pins++;                         // a pin taken here is undone below if the request fails
        }
    }
    auto undo_pins = [&]() {
        for (int i = 0; i < n; ++i) {
            entry & en = entries_[(size_t) layer * (size_t) n_expert_ + (size_t) ids[i]];
            if (en.state == 1 && en.pins > 0) {
                en.pins--;
            }
        }
    };
    // pins just taken protect the resident members of the request from eviction while room is made for the missing ones
    if (!make_room(per_expert * (uint64_t) missing.size(), err)) {
        undo_pins();
        return false;
    }

    size_t committed_upto = 0;                // missing[0 .. committed_upto) are committed (rolled back on failure)
    bool ok = true;
    for (int e : missing) {
        if (!commit_slice(layer, e)) {
            err = "expert pool: could not commit the pages of expert " + std::to_string(e) + " of layer " + std::to_string(layer);
            broken_ = true;
            ok = false;
            break;
        }
        committed_upto++;
    }
    if (ok && !missing.empty()) {
        const auto t0 = clk::now();
        // each completed read copies its slice bytes out of the aligned staging into the committed slice, on the reader thread that read them
        ok = read_slices(layer, missing, [&](int e, int k, const char * bytes, size_t n) {
            const bank_state & b = banks_[(size_t) layer][(size_t) k];
            memcpy(b.base + (uint64_t) e * b.d.slice_bytes, bytes, n);
        }, err);
        st_.read_s += std::chrono::duration<double>(clk::now() - t0).count();
    }
    if (!ok) {
        for (size_t i = 0; i < committed_upto; ++i) {
            decommit_slice(layer, missing[i]);
        }
        undo_pins();
        return false;
    }

    for (int e : missing) {
        entry & en = entries_[(size_t) layer * (size_t) n_expert_ + (size_t) e];
        en.state = 1;
        en.tick  = tick_;
        en.pins++;                              // the first pin of this request on a freshly loaded slice (a repeated id in `ids` is counted below)
        st_.resident_bytes += per_expert;
        st_.loads++;
        st_.bytes_read += per_expert;
    }
    // pins for the remaining occurrences: every id occurrence is one pin; a resident id got its pin(s) above (one per occurrence), a loaded id got one for the first occurrence
    {
        std::set<int> counted;
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            entry & en = entries_[(size_t) layer * (size_t) n_expert_ + (size_t) e];
            const bool was_loaded_now = std::find(missing.begin(), missing.end(), e) != missing.end();
            if (was_loaded_now) {
                if (!counted.insert(e).second) {
                    en.pins++;                  // a repeated occurrence of a freshly loaded id
                }
            } else {
                st_.hits++;
            }
        }
    }
    return true;
}

void llama_expert_pool::release(int layer, const int32_t * ids, int n) {
    std::lock_guard<std::mutex> lk(mu);
    if (!opened || layer < 0 || layer >= n_layer_ || ids == nullptr) {
        return;
    }
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= n_expert_) {
            continue;
        }
        entry & en = entries_[(size_t) layer * (size_t) n_expert_ + (size_t) ids[i]];
        if (en.pins > 0) {
            en.pins--;
        }
    }
}
