#include "llama-expert-lock.h"

#include <algorithm>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

void llama_page_runs_normalize(llama_page_runs & r) {
    std::sort(r.begin(), r.end());
    size_t n = 0;
    for (const auto & x : r) {
        if (x.second <= x.first) {
            continue;
        }
        if (n > 0 && x.first <= r[n - 1].second) {
            r[n - 1].second = std::max(r[n - 1].second, x.second);
        } else {
            r[n++] = x;
        }
    }
    r.resize(n);
}

llama_page_runs llama_page_runs_minus(const llama_page_runs & a, const llama_page_runs & b) {
    llama_page_runs out;
    size_t j = 0;
    for (const auto & x : a) {
        uint64_t at = x.first;
        while (j < b.size() && b[j].second <= at) {
            ++j;
        }
        for (size_t k = j; k < b.size() && b[k].first < x.second; ++k) {
            if (b[k].first > at) {
                out.push_back({ at, b[k].first });
            }
            at = std::max(at, b[k].second);
        }
        if (at < x.second) {
            out.push_back({ at, x.second });
        }
    }
    return out;
}

bool llama_page_runs_covers(const llama_page_runs & a, uint64_t first, uint64_t last) {
    if (last <= first) {
        return true;
    }
    // the last run that starts at or before `first`
    auto it = std::upper_bound(a.begin(), a.end(), first, [](uint64_t v, const std::pair<uint64_t, uint64_t> & r) { return v < r.first; });
    if (it == a.begin()) {
        return false;
    }
    --it;
    return it->second >= last;
}

uint64_t llama_page_runs_count(const llama_page_runs & a) {
    uint64_t n = 0;
    for (const auto & x : a) {
        n += x.second - x.first;
    }
    return n;
}

std::vector<uint32_t> llama_expert_lock_choose(const llama_expert_lock_query & q) {
    std::vector<std::pair<double, uint32_t>> order;
    for (size_t i = 0; i < q.n; ++i) {
        if (q.excluded != nullptr && q.excluded[i] != 0) {
            continue;
        }
        const double s = q.score[i] * (q.held != nullptr && q.held[i] != 0 ? q.keep_factor : 1.0);
        if (s >= q.min_score) {
            order.push_back({ s, (uint32_t) i });
        }
    }
    std::sort(order.begin(), order.end(), [](const std::pair<double, uint32_t> & a, const std::pair<double, uint32_t> & b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    std::vector<uint32_t> out;
    uint64_t total = 0;
    uint64_t fresh = 0;
    for (const auto & o : order) {
        const uint32_t i = o.second;
        const bool     h = q.held != nullptr && q.held[i] != 0;
        if (total + q.cost[i] > q.budget || (!h && fresh + q.cost[i] > q.max_new)) {
            continue;
        }
        total += q.cost[i];
        fresh += h ? 0 : q.cost[i];
        out.push_back(i);
    }
    return out;
}

llama_page_locker::llama_page_locker(llama_page_lock_ops ops, uint64_t page_bytes, uint64_t chunk_bytes)
    : ops_(std::move(ops)), page_(page_bytes), chunk_pages_(std::max<uint64_t>(1, chunk_bytes / page_bytes)) {}

void llama_page_locker::hold(uint64_t first, uint64_t last) {
    // insert [first, last) into the normalized set, merging the neighbours it touches
    auto it = std::lower_bound(held_.begin(), held_.end(), first, [](const std::pair<uint64_t, uint64_t> & r, uint64_t v) { return r.second < v; });
    auto to = it;
    while (to != held_.end() && to->first <= last) {
        first = std::min(first, to->first);
        last  = std::max(last, to->second);
        ++to;
    }
    if (it == to) {
        held_.insert(it, { first, last });
    } else {
        *it = { first, last };
        held_.erase(it + 1, to);
    }
}

bool llama_page_locker::lock_range(uint64_t first, uint64_t last) {
    if (ops_.lock(first * page_, (last - first) * page_)) {
        hold(first, last);
        last_locked_ += last - first;
        return true;
    }
    if (last - first <= 1) {
        return false;
    }
    const uint64_t mid = first + (last - first) / 2;
    return lock_range(first, mid) && lock_range(mid, last);
}

void llama_page_locker::unlock_range(uint64_t first, uint64_t last) {
    if (ops_.unlock(first * page_, (last - first) * page_)) {
        last_unlocked_ += last - first;
        return;
    }
    if (last - first <= 1) {
        return;      // nothing more can be done with a page the OS will not release (its mapping is gone)
    }
    const uint64_t mid = first + (last - first) / 2;
    unlock_range(first, mid);
    unlock_range(mid, last);
}

bool llama_page_locker::apply(const llama_page_runs & want, const std::function<bool()> & stop) {
    last_locked_   = 0;
    last_unlocked_ = 0;
    const llama_page_runs drop = llama_page_runs_minus(held_, want);
    for (const auto & r : drop) {
        for (uint64_t p = r.first; p < r.second; p += chunk_pages_) {
            unlock_range(p, std::min(r.second, p + chunk_pages_));
        }
    }
    held_ = llama_page_runs_minus(held_, drop);
    const llama_page_runs add = llama_page_runs_minus(want, held_);
    for (const auto & r : add) {
        for (uint64_t p = r.first; p < r.second; p += chunk_pages_) {
            if (stop && stop()) {
                return true;
            }
            const uint64_t e = std::min(r.second, p + chunk_pages_);
            if (ops_.prefetch) {
                ops_.prefetch(p * page_, (e - p) * page_);
            }
            if (!lock_range(p, e)) {
                return false;
            }
        }
    }
    return true;
}

void llama_page_locker::release_all() {
    for (const auto & r : held_) {
        for (uint64_t p = r.first; p < r.second; p += chunk_pages_) {
            unlock_range(p, std::min(r.second, p + chunk_pages_));
        }
    }
    held_.clear();
}

llama_page_lock_ops llama_page_lock_os_ops() {
    llama_page_lock_ops ops;
#ifdef _WIN32
    ops.lock   = [](uint64_t addr, uint64_t bytes) { return VirtualLock((LPVOID) (uintptr_t) addr, (SIZE_T) bytes) != 0; };
    ops.unlock = [](uint64_t addr, uint64_t bytes) { return VirtualUnlock((LPVOID) (uintptr_t) addr, (SIZE_T) bytes) != 0; };
    // PrefetchVirtualMemory (Windows 8+) reads a range with large requests; the lock that follows then finds the pages and does not fault them in one by one
    struct range { PVOID va; SIZE_T n; };
    using fn_t = BOOL (WINAPI *)(HANDLE, ULONG_PTR, range *, ULONG);
    static const fn_t fn = (fn_t) (void *) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    if (fn != nullptr) {
        ops.prefetch = [](uint64_t addr, uint64_t bytes) {
            range r = { (PVOID) (uintptr_t) addr, (SIZE_T) bytes };
            fn(GetCurrentProcess(), 1, &r, 0);
        };
    }
#endif
    return ops;
}

uint64_t llama_page_lock_os_page_bytes() {
#ifdef _WIN32
    SYSTEM_INFO si = {};
    GetSystemInfo(&si);
    return si.dwPageSize;
#else
    return 4096;
#endif
}

bool llama_page_lock_os_reserve(uint64_t bytes, std::string & err) {
#ifdef _WIN32
    SIZE_T mn = 0;
    SIZE_T mx = 0;
    if (!GetProcessWorkingSetSize(GetCurrentProcess(), &mn, &mx)) {
        err = "GetProcessWorkingSetSize failed, error " + std::to_string(GetLastError());
        return false;
    }
    const SIZE_T want_mn = mn + (SIZE_T) bytes + ((SIZE_T) 512 << 20);
    const SIZE_T want_mx = std::max<SIZE_T>(mx, want_mn + ((SIZE_T) 1024 << 20));
    if (!SetProcessWorkingSetSizeEx(GetCurrentProcess(), want_mn, want_mx, QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
        err = "SetProcessWorkingSetSizeEx failed, error " + std::to_string(GetLastError());
        return false;
    }
    return true;
#else
    (void) bytes;
    err = "page locking is only implemented on Windows";
    return false;
#endif
}
