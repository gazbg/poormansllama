#pragma once

// Batched read of routed experts that are not in memory (host leg of the hybrid MoE decode).
// Header only: it finds the experts that are not in the working set and gives their byte ranges. The caller passes the ranges to llama_prefetch().

#include "llama-mmap.h"
#include "llama-moe-lean.h"

#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace moe_miss_read {

#ifdef _WIN32
constexpr bool SUPPORTED = true;
#else
constexpr bool SUPPORTED = false;
#endif

constexpr int SAMPLES = 4;  // pages checked in each bank slice of an expert (spread from the first byte to the last)

// Writes to out the ids that have a checked page outside the working set and returns their number. Returns -1 if the system cannot tell.
// A page that is cached but not in the working set counts as outside.
inline int not_resident(const moe_lean::layer_banks & lb, const int32_t * ids, int n, int32_t * out) {
#ifdef _WIN32
    if (n < 0 || n > moe_lean::MAX_U) {
        return -1;
    }
    PSAPI_WORKING_SET_EX_INFORMATION info[moe_lean::MAX_U*3*SAMPLES];
    const moe_lean::bank * banks[3] = { &lb.up, &lb.gate, &lb.down };
    int k = 0;
    for (int i = 0; i < n; ++i) {
        for (const moe_lean::bank * b : banks) {
            const char * p = b->data + (size_t) ids[i]*b->expert_bytes;
            for (int s = 0; s < SAMPLES; ++s) {
                info[k++].VirtualAddress = (PVOID) (p + (b->expert_bytes - 1)*(size_t) s/(SAMPLES - 1));
            }
        }
    }
    if (n > 0 && !QueryWorkingSetEx(GetCurrentProcess(), info, (DWORD) (k*sizeof(info[0])))) {
        return -1;
    }
    int n_out = 0;
    for (int i = 0; i < n; ++i) {
        bool all = true;
        for (int s = 0; s < 3*SAMPLES; ++s) {
            all = all && info[i*3*SAMPLES + s].VirtualAttributes.Valid;
        }
        if (!all) {
            out[n_out++] = ids[i];
        }
    }
    return n_out;
#else
    (void) lb; (void) ids; (void) n; (void) out;
    return -1;
#endif
}

// appends the three bank slices of one expert
inline void add_ranges(const moe_lean::layer_banks & lb, int32_t id, llama_memory_ranges & mr) {
    for (const moe_lean::bank * b : { &lb.up, &lb.gate, &lb.down }) {
        mr.push_back({ b->data + (size_t) id*b->expert_bytes, b->expert_bytes });
    }
}

} // namespace moe_miss_read
