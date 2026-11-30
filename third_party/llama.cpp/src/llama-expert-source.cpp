// llama_expert_source: see llama-expert-source.h

#include "llama-expert-source.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

#if defined(_WIN32)
#   define WIN32_LEAN_AND_MEAN
#   define NOMINMAX
#   include <windows.h>
#else
#   include <fcntl.h>
#   include <sys/stat.h>
#   include <unistd.h>
#endif

using clk = std::chrono::steady_clock;

namespace {

uint64_t align_down_u64(uint64_t x) { return x / llama_expert_source::ALIGN * llama_expert_source::ALIGN; }
uint64_t align_up_u64(uint64_t x)   { return (x + llama_expert_source::ALIGN - 1) / llama_expert_source::ALIGN * llama_expert_source::ALIGN; }

// one OS call reads at most this much: well under the 4 GiB a Windows ReadFile length can express, and it keeps a failure's extent small
constexpr uint64_t MAX_IO = 256ull << 20;

#if defined(_WIN32)
using os_handle = HANDLE;
const os_handle BAD_HANDLE = INVALID_HANDLE_VALUE;

std::wstring widen(const std::string & s) {
    if (s.empty()) {
        return std::wstring();
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), &w[0], n);
    return w;
}

os_handle os_open(const std::string & path, bool direct) {
    const DWORD flags = FILE_ATTRIBUTE_NORMAL | (direct ? FILE_FLAG_NO_BUFFERING : 0);
    return CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
}
void os_close(os_handle h) { CloseHandle(h); }
bool os_size(const std::string & path, uint64_t & size) {
    os_handle h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == BAD_HANDLE) {
        return false;
    }
    LARGE_INTEGER li;
    const bool ok = GetFileSizeEx(h, &li) != 0;
    size = ok ? (uint64_t) li.QuadPart : 0;
    CloseHandle(h);
    return ok;
}
// read up to n bytes at file offset `off` into dst; returns bytes read, or -1 on an OS error (code in `code`)
int64_t os_read(os_handle h, uint64_t off, void * dst, uint64_t n, int & code) {
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG) off;
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) {
        code = (int) GetLastError();
        return -1;
    }
    DWORD got = 0;
    if (!ReadFile(h, dst, (DWORD) n, &got, nullptr)) {
        code = (int) GetLastError();
        return -1;
    }
    return (int64_t) got;
}
#else
using os_handle = int;
const os_handle BAD_HANDLE = -1;

os_handle os_open(const std::string & path, bool /*direct*/) { return open(path.c_str(), O_RDONLY); }
void os_close(os_handle h) { close(h); }
bool os_size(const std::string & path, uint64_t & size) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) {
        return false;
    }
    size = (uint64_t) st.st_size;
    return true;
}
int64_t os_read(os_handle h, uint64_t off, void * dst, uint64_t n, int & code) {
    const ssize_t r = pread(h, dst, (size_t) n, (off_t) off);
    if (r < 0) {
        code = -1;
        return -1;
    }
    return (int64_t) r;
}
#endif

} // namespace

struct llama_expert_source::batch {
    uint64_t           id = 0;
    request *          reqs = nullptr;
    size_t             n = 0;
    request_cb         cb;
    std::atomic<size_t> remaining{0};
    std::mutex         m;
    std::condition_variable cv;
    bool               failed = false;
    std::string        first_error;
};

struct llama_expert_source::handles {
    // [reader][file]; touched only by its reader thread after open()
    std::vector<std::vector<os_handle>> h;
};

llama_expert_source::llama_expert_source() = default;

llama_expert_source::~llama_expert_source() {
    close();
}

uint64_t llama_expert_source::aligned_len(uint64_t offset, uint64_t length) {
    return align_up_u64(offset + length) - align_down_u64(offset);
}

bool llama_expert_source::open(const std::vector<std::string> & files, const config & cfg, std::string & err) {
    if (opened) {
        err = "expert source is already open";
        return false;
    }
    if (files.empty() || cfg.n_readers < 1 || cfg.n_readers > 64) {
        err = "expert source: need at least one file and 1..64 readers";
        return false;
    }
    std::vector<uint64_t> sizes(files.size(), 0);
    for (size_t i = 0; i < files.size(); ++i) {
        if (!os_size(files[i], sizes[i])) {
            err = "expert source: cannot open " + files[i];
            return false;
        }
    }
    cfg_       = cfg;
    files_     = files;
    file_size_ = sizes;
    h.reset(new handles());
    h->h.assign((size_t) cfg.n_readers, std::vector<os_handle>(files.size(), BAD_HANDLE));
    stopping = false;
    qhead    = 0;
    queue.clear();
    opened   = true;
    for (int i = 0; i < cfg.n_readers; ++i) {
        threads.emplace_back([this, i] { reader_main(i); });
    }
    return true;
}

void llama_expert_source::close() {
    if (!opened) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu);
        stopping = true;
    }
    cv_work.notify_all();
    for (auto & t : threads) {
        t.join();
    }
    threads.clear();
    // anything still queued is failed, so a waiter is released
    for (size_t i = qhead; i < queue.size(); ++i) {
        job & j = queue[i];
        request & r = j.b->reqs[j.index];
        r.status = -2;
        r.error_text = "expert source closed before the request ran";
        {
            std::lock_guard<std::mutex> lk(j.b->m);
            j.b->failed = true;
            if (j.b->first_error.empty()) {
                j.b->first_error = r.error_text;
            }
        }
        if (j.b->remaining.fetch_sub(1) == 1) {
            std::lock_guard<std::mutex> lk(j.b->m);
            j.b->cv.notify_all();
        }
    }
    queue.clear();
    qhead = 0;
    if (h) {
        for (auto & per_reader : h->h) {
            for (os_handle x : per_reader) {
                if (x != BAD_HANDLE) {
                    os_close(x);
                }
            }
        }
        h.reset();
    }
    opened = false;
}

uint64_t llama_expert_source::submit(request * reqs, size_t n, std::string & err, request_cb cb) {
    if (!opened) {
        err = "expert source is not open";
        return 0;
    }
    if (reqs == nullptr || n == 0) {
        err = "expert source: empty batch";
        return 0;
    }
    // validate everything first: a refused batch queues nothing
    for (size_t i = 0; i < n; ++i) {
        const request & r = reqs[i];
        const std::string what = "request " + std::to_string(i) + " (file " + std::to_string(r.file) + ", offset " + std::to_string(r.offset) + ", length " + std::to_string(r.length) + ")";
        if (r.file < 0 || (size_t) r.file >= files_.size()) {
            err = "expert source: " + what + ": bad file index";
            return 0;
        }
        if (r.length == 0 || r.offset + r.length < r.offset || r.offset + r.length > file_size_[(size_t) r.file]) {
            err = "expert source: " + what + ": empty or beyond the end of " + files_[(size_t) r.file];
            return 0;
        }
        if (r.dst == nullptr || (cfg_.direct && ((uintptr_t) r.dst % ALIGN) != 0)) {
            err = "expert source: " + what + ": destination missing or not 4 KiB aligned";
            return 0;
        }
        if (r.dst_cap < aligned_len(r.offset, r.length)) {
            err = "expert source: " + what + ": destination holds " + std::to_string(r.dst_cap) + " bytes, " + std::to_string(aligned_len(r.offset, r.length)) + " needed";
            return 0;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        reqs[i].skew = skew_of(reqs[i].offset);
        reqs[i].status = 1;           // 1 = queued, not yet done
        reqs[i].error_text.clear();
        reqs[i].seconds = 0.0;
    }
    auto b = std::make_shared<batch>();
    b->reqs = reqs;
    b->n = n;
    b->cb = std::move(cb);
    b->remaining.store(n);
    {
        std::lock_guard<std::mutex> lk(bmu);
        b->id = next_batch++;
        live.emplace_back(b->id, b);
    }
    {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0; i < n; ++i) {
            queue.push_back(job{ b, i });
        }
    }
    cv_work.notify_all();
    return b->id;
}

bool llama_expert_source::wait(uint64_t id, std::string & err) {
    std::shared_ptr<batch> b;
    {
        std::lock_guard<std::mutex> lk(bmu);
        for (auto & p : live) {
            if (p.first == id) {
                b = p.second;
                break;
            }
        }
    }
    if (!b) {
        err = "expert source: unknown or already collected batch " + std::to_string(id);
        return false;
    }
    {
        std::unique_lock<std::mutex> lk(b->m);
        b->cv.wait(lk, [&] { return b->remaining.load() == 0; });
    }
    {
        std::lock_guard<std::mutex> lk(bmu);
        live.erase(std::remove_if(live.begin(), live.end(), [&](const std::pair<uint64_t, std::shared_ptr<batch>> & p) { return p.first == id; }), live.end());
    }
    if (b->failed) {
        err = b->first_error;
        return false;
    }
    return true;
}

bool llama_expert_source::read(request * reqs, size_t n, std::string & err) {
    const uint64_t id = submit(reqs, n, err);
    if (id == 0) {
        return false;
    }
    return wait(id, err);
}

llama_expert_source::stats llama_expert_source::get_stats() const {
    stats s;
    s.n_requests = st_req.load();
    s.n_failed   = st_fail.load();
    s.bytes      = st_bytes.load();
    s.busy_s     = (double) st_busy_ns.load() * 1e-9;
    return s;
}

void llama_expert_source::reader_main(int id) {
    for (;;) {
        job j;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_work.wait(lk, [&] { return stopping || qhead < queue.size(); });
            if (stopping) {
                return;
            }
            j = queue[qhead++];
            if (qhead == queue.size()) {      // drained: recycle the vector
                queue.clear();
                qhead = 0;
            }
        }
        run_job(id, j);
    }
}

void llama_expert_source::run_job(int reader, const job & j) {
    request & r = j.b->reqs[j.index];
    const auto t0 = clk::now();

    auto fail = [&](const std::string & why) {
        r.status = -1;
        r.error_text = "expert source: read of " + files_[(size_t) r.file] + " offset " + std::to_string(r.offset) + " length " + std::to_string(r.length) + " failed: " + why;
    };

    os_handle & hd = h->h[(size_t) reader][(size_t) r.file];
    if (hd == BAD_HANDLE) {
        hd = os_open(files_[(size_t) r.file], cfg_.direct);
    }
    if (hd == BAD_HANDLE) {
        fail("cannot open the file in this reader");
    } else {
        const uint64_t base = align_down_u64(r.offset);
        const uint64_t need = r.skew + r.length;                          // bytes from `base` the caller wants
        const uint64_t span = aligned_len(r.offset, r.length);            // bytes the aligned read asks for
        uint64_t done = 0;
        bool ok = true;
        while (done < span && ok) {
            const uint64_t want = std::min<uint64_t>(MAX_IO, span - done);
            int code = 0;
            const int64_t got = os_read(hd, base + done, (char *) r.dst + done, want, code);
            if (got < 0) {
                fail("OS error " + std::to_string(code));
                ok = false;
            } else if (got == 0) {
                break;                                                    // end of file
            } else {
                done += (uint64_t) got;
                if ((uint64_t) got < want) {
                    break;                                                // a short read: only fine at the end of the file
                }
            }
        }
        if (ok) {
            if (done < need) {
                fail("short read: " + std::to_string(done) + " of " + std::to_string(need) + " bytes");
            } else {
                r.status = 0;
                st_bytes.fetch_add(done);
            }
        }
    }

    const auto t1 = clk::now();
    r.seconds = std::chrono::duration<double>(t1 - t0).count();
    st_busy_ns.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    st_req.fetch_add(1);
    if (r.status != 0) {
        st_fail.fetch_add(1);
        std::lock_guard<std::mutex> lk(j.b->m);
        j.b->failed = true;
        if (j.b->first_error.empty()) {
            j.b->first_error = r.error_text;
        }
    }
    if (j.b->cb) {
        j.b->cb(r);
    }
    if (j.b->remaining.fetch_sub(1) == 1) {
        std::lock_guard<std::mutex> lk(j.b->m);
        j.b->cv.notify_all();
    }
}
