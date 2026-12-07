# Performance ideas: the hybrid engine's expert swap and decode-critical path

Date: 2026-12-07. Ideas only: nothing was built, run on the GPU or benchmarked for this log. Figures marked
"measured" come from the sources named next to them; everything else is an estimate or an inference and says so.

Scope: `third_party/llama.cpp/src/llama-moe-hybrid.cpp` (on_token, swap_back_issue, submit_swap, dma_loop, serve,
swap_keep*, resize, resize_settle, queue_expert, pool_pin, promotion policy), `src/llama-expert-pool.{h,cpp}`, the CUDA
copy helpers in `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_backend_cuda_copyback*`, `memcpy_1d_aux`, `aux_flush`,
`copy_batch_aux`), at commit 5ae1f491 ("swap: keep evicted experts in the pool; fix 11 review findings").

Read: AGENTS.md gotchas (G5, swap overlap needs a flush, WDDM download ordering, G17c promotion cost, engine pool vs file
cache, hot set belongs to the task, lean team affinity, prefetch instructions dropped), `docs/plans/expert-swap-plan.md`,
`docs/plans/unique-expert-tiers-sim.md`, `docs/plans/qwen4-layer-major.md` (both swap sections),
`docs/plans/dsv4-combo-ring-lock-fit.md` (RAM lock), and the engine counters of the Qwen4 sessions
`build/qwen4/swapkeep-1/S1`, `build/qwen4/swapkeep-ctl/S1` and `build/qwen4/swap-sv1/T1` (`hybrid.jsonl`, one line per
decoded token, 599 lines each; medians computed host-side for this log).

## Where the time goes today (measured, Qwen4 35B-A3B q8, 10k prompt, 200-token requests)

Per-token medians from `hybrid.jsonl` (all tokens of the session, warm-up included), ms:

| quantity | T plain engine (`swap-sv1/T1`) | S pre-fix (`swapkeep-ctl`) | S fixed (`swapkeep-1`) |
|---|---|---|---|
| decode ms/token (server, 2 measured requests) | 15.57 / 15.72 | 42.80 / 41.05 | 31.17 / 27.71 |
| on_token (`us`), on the decoding thread between tokens | **0.021** | 3.53 (2.24 on tokens with no new pairs) | **3.99** |
| gap between tokens (`gap`) | 2.10 | 6.20 | 6.74 |
| engine span (`span`) | 9.71 | 19.51 | 16.08 |
| GPU stall waiting for the host (`stall`) | 0.43 | 10.95 | 7.30 |
| host serve (`hserve`) | 1.10 | 11.64 | 7.97 |
| pool acquire wait per token (`pool_wait_ms` delta), median / mean | - | 9.7 / 19.4 | 5.4 / 14.9 |
| pool loads from disk per token, median / mean | - | 3 / 11.0 | 2 / 6.0 |
| copy-thread put time per token (`sw_put_ms` delta), median / mean | - | 11.5 / 14.3 | 7.6 / 6.3 |
| copy-backs per token (`sw_back`), drops per token (`sw_drop`) | - | 16 / 16 | 16 / 16 |
| promotions per token, median (mean) | 16 (13.6) | 16 (10.6) | 16 (12.3) |
| tokens that found the previous batch unfinished (`wait` = 1: no publication, no new pairs) | 2 of 599 | 198 of 598 | 133 of 598 |
| on_token on those waited tokens, median | 0.057 | 2.26 | 2.43 |
| on_token on publishing tokens, median | 0.021 | 3.81 | 4.05 |

Host probe for this log (CPU only, Python `ctypes`, `scratchpad/vmbench/vm.py`, taken on a possibly loaded machine:
two other agents may have been running), cost per 3.34 MB slice (one Qwen4 q8 expert, 816 pages), median of 64:

| condition | `VirtualAlloc` commit | copy into fresh commit (first touch) | copy into touched memory | `VirtualFree` decommit |
|---|---|---|---|---|
| idle process | 4 us | 298 / 393 us | 128 us | 139 / 137 us |
| 14 threads of the same process streaming memory | 22 / 31 us | 1,039 / 1,221 us | 1,047 / 968 us | 297 / 291 us |

(The busy threads stream memory without pause, which saturates DRAM, so the second row mixes bandwidth contention with
the cross-CPU flushes; the real lean team spins at barriers between requests and streams less.) Sixteen decommits per
token are 2.2-4.7 ms, the size of the measured on_token time of a publishing token; first touch costs 1.3-3 times a
plain copy when the process is idle.

Reading (inference from these numbers, not a profile):
- Of the fixed swap's ~13-15 ms per token over T, about 4 ms is on_token itself (190 times T's) and 4.6 ms of gap
  excess. On a publishing token on_token does 16 pool drops (decommits), 16 reserves and 16 copy-back submissions; the
  probe's decommit cost alone (140-290 us each) adds up to the measured 4 ms. On the 22% of tokens that found the previous
  batch unfinished there is no publication and no drop, yet on_token took 2.4 ms: the only waiting step left is the spin
  on `dma_state` while the copy thread is still putting and uploading (inference). Those tokens also promote nothing.
- About 6-7 ms is the GPU waiting for the host leg, whose excess is mostly pool acquires that read the SSD
  (slow-request lines in `server.log`: `copy-in 4.7-10.5 ms` for 1-8 misses). The pool is still filling (13.5 of 20 GiB,
  0 evictions), so every expert that was never on the card or in the pool is read from disk once, through unbuffered
  reads, although the same bytes are page-locked in RAM by the layer-major pass (31.9 GiB of banks registered).
- The put rate on Qwen4 after the fix is 16 x 3.34 MB in a 7.6 ms median = ~7 GB/s (pool not full: commits plus first
  touch, no evictions). The Laguna figure of 59-65 ms for 16 x 6.25 MB (1.6 GB/s) was taken BEFORE the fix, when one
  mutex covered put and the host leg's disk reads; it is stale and must be re-measured before it is used as a target.

## The ceiling (read first)

- A model that fits in RAM (Qwen4 here): T reads nothing from disk and its RAM tier is the page-locked mapping. The pool
  is a second copy of bytes already in RAM. The best any swap variant can reach is T (15.6 ms/token); every idea below
  only narrows a 1.8-2.0x loss. The recommendation for such a model is idea 2a (do not run the swap).
- A model larger than RAM (Laguna): T read 29.7 MB per token from disk (`expert-swap-plan.md`, arms1) = ~4.75 experts
  of 6.25 MB, about 10 ms of SSD time per token at 2.9 GB/s if it were all on the critical path (estimate; read-ahead
  and overlap make it less). A perfect exclusive tier can save at most that, about 18% of T's 54.9 ms (estimate). The
  competitor is not plain T but T plus the existing RAM lock on the mapping (`--hybrid-moe-ram-lock-mib`, +6-13% decode
  on V4.1, `dsv4-combo-ring-lock-fit.md`), which already makes the file cache a near-exclusive tier at no copy cost.
  Any swap A/B on Laguna should carry a T + RAM-lock arm.

## Ideas

### 1. Take the pool's page syscalls off the decoding thread (lazy drop, syscall-free reserve)

- Where: `llama-moe-hybrid.cpp` on_token publication loop (`pool->drop` at ~4683-4689), victim reservation
  (`pool->reserve` at ~4763-4765), `swap_back_issue` (765); `llama-expert-pool.cpp` `drop` (413), `reserve` (372),
  `decommit_slice` (194, `VirtualFree(MEM_DECOMMIT)`), `make_room` (222).
- Today (measured): on_token median 4.05 ms on publishing tokens of the fixed swap against 0.021 ms in T. A publishing
  token makes 16 `drop` calls (each decommits the ~816 resident pages of a 3.34 MB expert under the pool mutex), 16
  `reserve` calls (make_room plus `VirtualAlloc(MEM_COMMIT)`, new in 5ae1f491) and 48 download submissions. Laguna
  pre-fix: on_token 6.4-6.8 ms against 0.03 ms in P (`expert-swap-plan.md`). on_token runs between the token's
  synchronize and the next graph launch, so all of it is decode time.
- Why it is slow: the host probe above puts one decommit of a 3.34 MB resident slice at 137-139 us in an idle process and
  291-297 us with 14 busy threads in the process (possibly loaded machine), so 16 of them are 2.2-4.7 ms, the whole
  measured on_token time; a commit is 4-31 us. Decommitting resident pages frees their frames and flushes the
  translation caches of the CPUs that run threads of the process, which with the lean team spinning are 13-16 CPUs
  (mechanism inferred, not traced).
- Proposal: (a) publication only marks the candidate's pool entry "evict first" (tick 0) or pushes (l, e) on a drop
  queue that the copy thread drains after its puts; (b) `reserve` only sets state 3 (no make_room, no commit); `put`
  and the acquire takeover path make room and commit. (c) Keep `swap_back_issue` on the decoding thread (its downloads
  must be queued before the graph, WDDM rule) but see idea 11 for its API-call count.
- Expected gain: -3 to -4 ms per token on the publishing tokens of Qwen4's fixed swap (77% of tokens; about -10 to -13%
  of 27.7-31.2 ms), expected from the measured on_token time and the probe; how much the decommits then cost on the copy
  thread (and, through the cross-CPU flushes, on the lean team) is unproven: they leave the critical path, not the
  machine. Idea 3 removes most of the drops altogether, idea 4 all of them.
- Risks: the pool can be over its capacity by up to one batch (16 experts, 53-100 MB) until the drop queue is drained;
  a deferred drop must not race a host acquire that pins the same entry (keep the state transitions under the mutex,
  move only the syscall); G5 unaffected (the copy thread already makes CUDA calls, the host thread makes none).
- Cheapest test: host microbenchmark (no GPU): commit and touch 64 slices of 3.34 MB, start 14 threads spinning on
  other CPUs, time `VirtualFree(MEM_DECOMMIT)` per slice with and without the spinners, and time `VirtualAlloc
  (MEM_COMMIT)` of an untouched range. Then GPU A/B with `tools/hybrid-tier/swap_ram_arms.py` (S against S', order
  S S' S' S, the on_token `us` field and ms/token).
- Priority: 1.

### 2. Do not read the SSD for bytes that are already in RAM

- Where: pool config `pc.direct = true` (engine ~1446), `llama_expert_pool::acquire` / `read_slices` (pool 455, 250),
  the start-up fill that drops what it uploads (engine ~1823-1826), the `pin_all` decision (engine ~1697).
- Today (measured): fixed swap, decode disk reads equal the pool's loads (2.21 / 1.43 GB per request); per token a median
  of 2 (mean 6) loads and 5.4 ms (mean 14.9 ms) of acquire wait; each unbuffered read bypasses the OS file cache by
  design. On Qwen4 with `--lm-prefill` the pass keeps all 31.9 GiB of banks page-locked, so those bytes are guaranteed
  resident in RAM while the pool reads them from the SSD.
- 2a. Guard: refuse (or warn and disable) `LLAMA_MOE_HYBRID_SWAP` / the pool when the host expert ranges are page-locked
  (by the engine's `pin_all` or by the pass) or the banks fit in installed RAM with margin. Expected: avoids a measured
  1.8-2.0x decode loss and 10-15 GiB of RAM (Qwen4). Certain on this machine; it is a configuration guard, not a speedup.
- 2b. Source-aware load: when the slice's mapped source is known resident (registered range, or `QueryWorkingSetEx` via
  the existing `moe_miss_read::not_resident`), fill the slice by memcpy from the mapping (~0.35 ms per 3.34 MB at
  ~10 GB/s, estimate) instead of an unbuffered read (~1.2 ms plus `read_mu` serialization, estimate), and seed the pool at
  start from the mapping. Expected: -4 to -6 ms per token on Qwen4's swap (estimate from the measured acquire wait),
  still not better than T. On Laguna little, because the pool path does not touch the mapping.
- Risk: none for exactness (same bytes); 2b must not fault non-resident pages on the host thread (check first, fall back
  to the reader).
- Cheapest test: 2a needs no test beyond a start-up log check. 2b: GPU A/B on Qwen4, pool loads and acquire wait per
  token from `hybrid.jsonl`.
- Priority: 2 (2a trivial).

### 3. Shadow copies instead of drop-on-publish; copy back only when the RAM copy is really gone

- Where: publication drops (engine ~4683), `submit_swap` puts (778), `swap_keep*` at resizes (694-763),
  `swap_drop_resident` after a regrow (812, called ~2496).
- Today (measured, fixed swap, Qwen4): 16 drops and 16 copy-backs per token (`sw_drop` 10,350 and `sw_back` 7,348 over
  599 tokens), 3,162 experts kept at resizes at 0.57 ms each (1.8 s per session, +0.3-0.6 s of prefill per request), and
  the pool evicted nothing all session (13.5 of 20 GiB). So every copy-back and every keep of that session restored a RAM
  copy that the engine itself had thrown away at the expert's promotion; with room in the pool it would still have been
  there. The download traffic alone cost +9.4% decode at 34 MiB per token in the Apex probe (`unique-expert-tiers-sim.md`,
  mode 5).
- Proposal: when a promotion is published, keep the candidate's pool copy as a SHADOW instead of dropping it:
  (a) self-managed: mark it evict-first; on eviction from the card, a surviving shadow becomes a normal entry with no
  copy-back and no put; only victims whose shadow was evicted are copied back. (b) OS-arbitrated: `OfferVirtualMemory`
  (interior pages of the slice, low priority) on publication and `ReclaimVirtualMemory` on eviction. Microsoft's API
  pages ([Offer](https://msdn.microsoft.com/en-us/library/dn781436),
  [Reclaim](https://learn.microsoft.com/windows/win32/api/memoryapi/nf-memoryapi-reclaimvirtualmemory), checked for this
  log with generic terms): offered pages leave the working set, become inaccessible, are never written to the paging
  file, and lower-priority offers are discarded first; Reclaim returns ERROR_SUCCESS when the bytes are intact and
  ERROR_BUSY when they were discarded and must be rewritten; locked memory must not be offered. (b) lets the memory
  manager weigh shadows against the file cache and other programs, which the engine cannot see.
- Expected gain: Qwen4 (pool with slack): copy-backs, puts (6.3 ms per token mean of copy-thread time), resize keeps
  (0.3-0.6 s per request) and the on_token drops go to about zero (expected). Laguna (pool full): small, shadows are the
  first evictions, so it degrades to today's swap (expected). It turns the tier into "inclusive while RAM allows,
  exclusive under pressure", the property the swap was built for.
- Risks: boundary pages shared with neighbours (offer interior pages only; a boundary page is never offered); a shadow
  must never be read while offered (card-resident experts are not read by the host leg, but `PUBLISH_VERIFY` reads the
  host copy: verify against the file instead); the pool's capacity accounting must count shadows separately. An offer
  removes pages from the working set, so it is itself a syscall with cross-CPU flushes: issue it on the copy thread, not
  in on_token (idea 1). Offer/Reclaim excludes the page lock of idea 7 for the same pages.
- Cheapest test: (a) is a host-only change testable in `test-expert-pool`; then the Qwen4 A/B (copy-backs per token,
  `sw_kept`, ms/token). (b) needs a host probe first: offer 4 GiB, allocate a ballast until available memory is low,
  reclaim and count survivors.
- Priority: 3.

### 4. A slab pool: pre-committed (locked or pinned) fixed slots and a per-expert pointer table

- Where: `llama_expert_pool` (whole class), the engine's pool views (engine ~1455-1475), lean leg addressing
  `lb.up.data + e*expert_bytes` (`llama-moe-lean.h` ~508-510, 604-605, 642), `queue_upload` (engine ~1078).
- Today: every put commits fresh pages and first-touches them (demand-zero faults), every eviction or drop decommits;
  pool slices are pageable, so candidate uploads go through the driver's staging copy and pool pages can be written to
  the pagefile. Laguna showed 6-13 GB per request of reads beyond what the pool asked for (source unmeasured; pagefile
  suspected, `expert-swap-plan.md`).
- Proposal: allocate the pool once as N fixed slots of the largest expert size (rounded to the sector-aligned length, so
  a disk read can land directly in the slot with its skew), keep them committed and locked (`VirtualLock` after raising
  the minimum working set) or CUDA-registered; an expert-to-slot table replaces fixed addressing; the lean leg takes a
  pointer per expert (`const char * const * eptr`, nullptr = absent). Put becomes the device-to-host copy straight into
  the slot (registered slab) or one memcpy (locked slab); drop and eviction become O(1) free-list operations; uploads
  read pinned memory.
- Expected gain: copy-thread put cost to near zero (registered) or memcpy only: the host probe gives 128 us per 3.34 MB
  slice into touched memory against 298-393 us into a fresh commit, i.e. a locked slab cuts the measured 7.6 ms per token
  of puts to about 2-3 ms (estimate; possibly loaded machine); no decommits at all (137-297 us each in the probe); no
  pagefile traffic; O(1) LRU instead of the 10,240-entry scan per eviction (`make_room`, pool 226). It removes every
  mechanism that idea 1 only moves.
- Risks: the pinned ceiling (~44 GiB on this machine): a 36 GiB registered slab plus the pass's pinned ring or slab can
  exceed it, and on Qwen4 the pass already pins 31.9 GiB (so only a locked, unregistered slab is possible there, and
  idea 2a says the pool should not run at all); lean leg only (the ggml graph leg needs one tensor per bank; refuse the
  slab with `LLAMA_MOE_HYBRID_LEAN=0`); locked RAM is invisible to the working-set trim watcher.
- Cheapest test: host microbenchmark comparing put into a fresh commit (commit, memcpy, later decommit) against memcpy into
  a pre-faulted slot, 3.34 and 6.25 MB slices, with and without 14 spinning threads and with a memory ballast. Build only
  if ideas 1 and 7 leave a put or paging cost that matters.
- Priority: 6 (large; decide after 1, 3 and 7).

### 5. Admission control for copy-backs, and a smaller promotion budget with the swap

- Where: `compute_pairs` (engine 4236: gain = EMA(candidate) - EMA(victim) > 0, no margin), the on_token pair loop
  (4729-4759), `budget` (default 48, the sessions ran B = 16).
- Today: every victim is copied back and put, although victims are by construction the coldest card experts; with the
  pool full (Laguna) each put also evicts the pool's LRU entry, so a cold victim can push out a warmer pool entry.
  Replay on the V4.1 trace: B = 8 hits 81.2% against 82.1% at B = 16 (`unique-expert-tiers-sim.md`), i.e. half the swap
  traffic for -0.9 points.
- Proposal: copy back only victims whose EMA is above a threshold (or above the pool's LRU entry's last-use rank); add
  a gain margin for swap promotions proportional to their extra cost (G17c: about 24 us of GPU and PCIe per promotion
  without the swap, roughly twice the bytes with it, estimate).
- Expected gain: fewer downloads and puts per token (unproven; the replay decides), small hit-rate loss.
- Risk: none for exactness; a dropped victim that is needed again is read from disk (the bytes are in the file).
- Cheapest test: host replay, no GPU: extend `tools/hybrid-tier/swap_vs_today.py` with an admission threshold and B = 8 /
  16 and count SSD reads and copy-backs per token on the four Apex traces; a Laguna routing trace would need one capture.
- Priority: 5.

### 6. Uploads first, puts on a thread of their own, and no spin in on_token

- Where: `submit_swap` (engine 778: all 16 puts first, then per pair `pool_pin`, three pageable uploads and a flush),
  on_token settle loop (4487-4498, spins while `dma_state` != 0), `dma_loop` (4052), H104 `bulk_busy`.
- Today (measured): 133 of 598 tokens (22%) of the fixed swap found the previous batch unfinished (T: 2 of 599); they
  spent 2.4 ms median in on_token without publishing anything, and they promote nothing (promotions per token, mean:
  12.3 against T's 13.6). Since 5ae1f491 the copy thread puts all victims (7.6 ms median per token) before it queues the
  first upload, and the uploads come from pageable pool memory, which the driver copies through its staging buffer on the
  calling thread (CUDA's documented behaviour for pageable host-to-device copies), so the batch's event is recorded late.
- Proposal: (a) the copy thread queues each candidate's upload as soon as its victim's download has landed (the slot is
  then free), and hands the victim to a second, CUDA-free "put thread" that copies it from the spare batch into the pool;
  the next batch's downloads wait for that thread to release the spare batch (or the spare batch is doubled, +204 MiB
  pinned). A host acquire that waits for a reserved victim then waits on a thread that makes no CUDA call, which removes
  the soft G5 exception of the 20 ms reserve wait. (b) on_token never spins on a busy swap batch; it treats it like a
  busy regrow batch (no publication, no new pairs, no wait).
- Expected gain: the 2.4 ms spin on 22% of tokens (about 0.5 ms per token on average) and promotions on most of those
  tokens again (hit-rate effect unproven). With the pre-fix Laguna put time (59-65 ms, longer than T's whole 54.9 ms
  token) part (b) is what keeps a slow put from becoming decode time.
- Risks: the spare batch must not be overwritten by the next downloads while the put thread reads it; the put thread
  contends for memory bandwidth with the lean team exactly as the copy thread does today.
- Cheapest test: the `wait` and `us` fields of `hybrid.jsonl` in a Qwen4 A/B (waited tokens should fall toward T's 0.3%).
- Priority: 4.

### 7. Lock the pool's pages to discriminate the pagefile hypothesis on Laguna

- Where: `commit_slice` (pool 159), or the existing page locker (`llama-expert-lock.h`), which is refused with the pool today.
- Today: Laguna S read 6-13 GB per request beyond the pool's own loads and its host math time doubled (rest of host serve
  P 56 against S 128 ms per token); the paging test was stopped before it answered (`expert-swap-plan.md`).
- Proposal: an opt-in lock of every committed pool page (VirtualLock, minimum working set raised to the pool size plus
  margin). A diagnostic first, a fix if it answers yes.
- Expected gain: if the hypothesis holds, Laguna S's extra reads and most of its host-math excess disappear; unproven.
  Note that the pre-fix mutex (put and disk reads under one lock) is another candidate for that excess, so run it on the
  fixed build, with the fixed build unlocked as the control.
- Risk: 36 GiB locked of 61.7 GiB leaves ~25 GiB to everything else (the RAM-lock default keeps 32 GiB free); locked
  pages are not trimmed.
- Cheapest test: GPU A/B on Laguna (S fixed, S fixed + lock), machine read counter and pool loads per request.
- Priority: 7 (cheap, diagnostic only; only matters if the swap is pursued on a model larger than RAM).

### 8. Feed the pool from the layer-major pass instead of copying back at the shrink

- Where: resize shrink keeps (`swap_keep_old`, engine ~2435), the regrow stash (`stash_begin`, refused with the swap at
  ~2150), the pass's bank ring.
- Today (measured): 3,162 keeps at 0.57 ms each, +0.3-0.6 s of prefill per request (Qwen4); on Laguna the pass sweeps
  all 64 GB of banks from disk anyway (22 s per prompt, `currentstate`/plan 12.34), so every expert passes through host
  memory once per pass. The V4.1 stash made the regrow 0.9 s instead of 3.9 s; its only cost was the 8-9 GiB pinned
  allocation per request (plan 12.4-12.13), which a persistent pool does not need.
- Proposal: at the shrink, drop the leaving experts without copy-back; during the pass, copy the slices of the experts the
  pool wants (the shrunk ones and the next regrow's) out of the bank ring into the pool. Applies only to servers with
  `--lm-prefill`; the Laguna swap arms of `expert-swap-plan.md` ran without it.
- Expected gain: Laguna: the shrink's keep time and post-pass pool loads (estimate: seconds per request); Qwen4: the
  0.3-0.6 s, but idea 2a applies there.
- Risk: the ring's timing (a copy must finish before the ring slot is reused); the pass's own deadline.
- Priority: 8.

### 9. Read an in-flight victim from the pinned spare batch, signalled by the GPU

- Where: host acquire's 20 ms reserve wait (`wait_settled`, pool 298; `LLAMA_MOE_HYBRID_SWAP_RESERVE_MS`).
- Today (measured): 7 reserve waits (14 ms in all) and 0 takeovers in the fixed session; the bounded wait still makes a
  host reply depend on the copy thread (which makes CUDA calls) for up to 20 ms, a soft exception to G5.
- Proposal: a one-thread kernel on the copy-back stream after each pair writes a landed flag into mapped pinned memory
  (the mailbox's own mechanism; no CUDA call on the host thread); the host leg reads a landed victim from the spare batch
  through the pointer override of idea 4, else waits on the flag (GPU progress only).
- Expected gain: small (the event is rare); the value is removing the G5 exception.
- Priority: 9.

### 10. Allocation-free acquire and an O(1) LRU

- Where: `acquire` (`std::set` at pool ~480 and ~580, several `std::vector`), `make_room` scan (pool 226).
- Today: about 40 acquires per token on the host thread while the GPU spins; each allocates; each eviction scans 10,240
  entries under the mutex (Laguna pool full; Qwen4 never evicts).
- Proposal: fixed arrays (n <= 12), an intrusive LRU list or tick-ordered heap.
- Expected gain: under 0.2-0.4 ms per token (estimate). Priority 10, or free as part of idea 4.

### 11. Fewer copy API calls per expert

- Where: `swap_back_issue` (3 downloads per victim on the decoding thread), `submit_swap` (3 pageable uploads and a flush
  per pair), `ggml_backend_cuda_copyback`.
- Proposal: when a layer's up, gate and down banks have the same per-expert size (true for Qwen4 q8: 1,114,112 B each),
  move an expert with one `cudaMemcpy2DAsync` (3 rows, pitch = bank stride) instead of three copies; flush once per batch
  instead of once per pair where the ordering allows.
- Expected gain: ~0.1-0.3 ms per token of decoding-thread API time (estimate from ~48 calls). Priority 11.

## Ranked top 5

| rank | idea | expected gain | confidence |
|---|---|---|---|
| 1 | 1. Page syscalls off the decoding thread (lazy drop, syscall-free reserve) | -3..-4 ms/token on Qwen4 swap (~-10..-13%) | high that on_token shrinks (measured 4.05 ms against 0.021; probe: 16 decommits = 2.2-4.7 ms); medium on the net |
| 2 | 2a guard the swap off when banks fit / are page-locked; 2b no SSD reads for RAM-resident bytes | avoids the measured 1.8-2.0x loss (2a); -4..-6 ms/token (2b, estimate) | high (2a); medium (2b) |
| 3 | 3. Shadow copies, copy back only when the RAM copy is gone | Qwen4: copy-backs, puts (6.3 ms/token), keeps (0.3-0.6 s/request) to ~0; Laguna small | medium (self-managed); low-medium (Offer/Reclaim) |
| 4 | 6. Uploads first, CUDA-free put thread, no spin in on_token | ~0.5 ms/token plus promotions on 22% of tokens; removes the G5 exception | medium |
| 5 | 5. Copy-back admission + smaller B | fewer downloads/puts; -0.9 pt hit at B 8 (replay) | medium; testable offline |

Ideas 1, 3 and 6 attack the measured Qwen4 costs; none of them, nor all together, can take a model that fits in RAM
below T (see "The ceiling"), so on such a model idea 2a is the answer and the rest matter only for a model larger than
RAM, where the lock (idea 7) is the cheapest first discriminator and the slab (idea 4) the structural end state.

## Considered and rejected

- Copy-back by a kernel to dodge the download queue: measured 1.66 ms per swap behind a compute backlog against 0.68 ms
  for the flushed copy engine (`unique-expert-tiers-sim.md`).
- Pacing the copy-backs across the token: a download issued after the graph launch waits behind the logits copy (WDDM
  rule, measured), so all copy-backs must be queued before the graph, as they are.
- Deferring puts to the idle time between requests: needs 16 x 3.3-6.3 MB per token of pinned staging for hundreds of
  tokens (10-20 GB, beyond the pinned ceiling), and the host leg may need a victim within the same token.
- Zero-copy put by registering each slice at put time: `cudaHostRegister` costs about as much as the memcpy it saves
  (0.26 s per 2 GiB measured for page-locking) and must be undone at eviction; only useful with a slab registered once.
- Sampling `swap_verify` for speed: verify is a test switch, off by default; no production cost to save (sampling is fine
  as a cheap always-on canary).
- Batching the candidates' disk reads in `submit_swap`: candidates are almost always pool-resident (pin time 0.05 ms per
  token on Laguna, `sw_read_ms` 6.6 ms per whole Qwen4 session).
- `cudaMemcpyBatchAsync` for the promotion uploads: measured earlier to inflate attention kernels (copy mode 2 is the
  default for that reason).
- Large pages for the pool: need the lock-pages privilege, a system security setting (owner decision, not autonomous).
- Lowering the memory priority of the faulting threads: measured -12% on the next decodes (AGENTS.md).

## Appendix: the host probe used above

Run on 2026-12-07 with `python -I vm.py 14` from the session scratchpad (CPU only, ~0.2 GB; another agent may have been
running). Its numbers are a first look, not evidence for a decision: Python adds call overhead to every timing, and the
busy threads saturate memory bandwidth, which the lean team does not do between requests.

```python
import ctypes, time, threading, statistics as st, sys
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
MEM_COMMIT, MEM_RESERVE, MEM_DECOMMIT, MEM_RELEASE, RW = 0x1000, 0x2000, 0x4000, 0x8000, 0x04
SL, N = 816 * 4096, 64                     # one Qwen4 q8 expert (3 x 1,114,112 B), 64 slices
src = ctypes.create_string_buffer(SL); ctypes.memset(src, 1, SL)
base = k32.VirtualAlloc(None, SL * N, MEM_RESERVE, 0x01)
stop = False
def busy():                                # native memset releases the GIL: a thread of this process on a CPU
    b = ctypes.create_string_buffer(1 << 20)
    while not stop: ctypes.memset(b, 2, 1 << 20)
def round_(tag):
    ca, ft, mc, dc = [], [], [], []
    for i in range(N):
        p = base + i * SL
        t0 = time.perf_counter(); k32.VirtualAlloc(p, SL, MEM_COMMIT, RW); t1 = time.perf_counter()
        ctypes.memmove(p, src, SL); t2 = time.perf_counter()   # first touch: demand-zero faults + copy
        ctypes.memmove(p, src, SL); t3 = time.perf_counter()   # copy into touched memory
        ca.append(t1 - t0); ft.append(t2 - t1); mc.append(t3 - t2)
    for i in range(N):
        t0 = time.perf_counter(); k32.VirtualFree(base + i * SL, SL, MEM_DECOMMIT); dc.append(time.perf_counter() - t0)
    f = lambda v: f"{st.median(v)*1e6:.0f}"
    print(tag, "commit", f(ca), "first-touch", f(ft), "warm", f(mc), "decommit", f(dc), "us")
nb = int(sys.argv[1]) if len(sys.argv) > 1 else 14
for _ in range(2): round_("idle")
ths = [threading.Thread(target=busy, daemon=True) for _ in range(nb)]
for t in ths: t.start()
time.sleep(0.5)
for _ in range(2): round_(f"{nb} busy")
stop = True
for t in ths: t.join()
k32.VirtualFree(base, 0, MEM_RELEASE)
```

A better version for a decision would be C++ with the lean team's own spin loop (pause, no memory traffic) as the busy
threads, the slice sizes of both models (3.34 and 6.25 MB), and a memory ballast that leaves the zeroed-page list empty.
