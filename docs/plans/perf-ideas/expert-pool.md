# Performance ideas: the expert pool (`llama_expert_pool`)

Date: 2026-12-07. Scope: the engine-owned RAM tier of routed experts (`LLAMA_MOE_HYBRID_POOL_MIB`) and its use by the hybrid
decode, with and without expert swap (`LLAMA_MOE_HYBRID_SWAP=1`). **Ideas only: nothing of the repository was built and
nothing ran on the GPU in this pass.** Every figure is quoted from a recorded measurement (source named), labelled "estimate",
or labelled "microbenchmark": two small CPU-only Python/ctypes probes run in the session scratchpad on 2026-12-07 (section
"Microbenchmarks", single runs, the machine possibly loaded by other agents' work, no GPU, < 300 MB).

Read for this pass: `third_party/llama.cpp/src/llama-expert-pool.h/.cpp` and `llama-expert-source.h/.cpp` at commit
`5ae1f491` (the working tree equals it for these files), `tests/test-expert-pool.cpp`, the pool call sites in
`src/llama-moe-hybrid.cpp`, `src/llama-moe-lean.h` (how the host leg addresses an expert), `docs/plans/expert-swap-plan.md`,
`docs/plans/unique-expert-tiers-sim.md`, the swap sections at the end of `docs/plans/qwen4-layer-major.md`, and the AGENTS.md
gotchas on pinned memory, WDDM copy ordering, the G5 rule and the pool-versus-file-cache verdict. Line numbers below are of
`5ae1f491`.

## What the measurements already say (quoted, not re-measured)

| figure | value | source |
|---|---|---|
| Laguna-S-2.1 (64.3 GB of banks > 61.7 GiB RAM), decode ms/token, T (file mapping) / P (pool 36 GiB) / S (pool + swap, pre-fix) | 54.9 / 131.8 / 224.7 | expert-swap-plan.md, verdict `swap-arms1` |
| same, disk MB per token | 29.7 / 121.3 / 83.2 | same |
| same, pool loads vs machine reads per 200-token request | P 21-25 GB vs 22-29 GB; S 6-10 GB vs 14-20 GB (the excess is unexplained; "guess: paging") | same, "Why S is slower" |
| mean ms/token: waiting for the pool | P 110, S 70 | same |
| mean ms/token: rest of the host serve | P 56, S 128 | same |
| copy thread, put of 16 victims (~96 MB) per token | 59-65 ms (pre-fix: the put shared the table mutex with the host leg's disk reads; parts not separated) | same |
| `on_token` (decoding thread) with 16 drops of published candidates + copy-back issue | 6.4-6.8 ms against 0.03 ms in P | same |
| Qwen4 35B A3B q8 (fits RAM), decode ms/token, T / S pre-fix / S fixed (`5ae1f491`) | 15.6 / 42-44 / 27.7-31.2 | qwen4-layer-major.md, swap sections |
| Qwen4 S pre-fix: host serve per token mean, gap between tokens median | 11.7 ms (T 1.4); 7.1 ms (T 2.1) | same |
| Qwen4 S fixed: resize keep (copy-back + put, engine at rest) | 0.57 ms per expert (3.34 MB) | same |
| Qwen4 S fixed: copy-thread put time per session | 3.7 s (pre-fix 8.6 s) | same |
| Qwen4 S fixed: decode disk reads = pool loads; pool 13.5 of 20 GiB, 0 evictions | 1.4-2.25 GB per request | same |
| SSD, bank reader, queue depth 8 | 3.55-3.57 GB/s (2.94 GB/s sustained inside the pass) | dsv4-exclusive-expert-tiers-plan.md, G0 |

Reading: the pool loses to the file cache mainly on **capacity** (36 GiB fixed, private, pageable; the file cache takes what RAM
is free) and on **having none of the latency hiding of the mapping path**: with the pool on, the predicted read-ahead, the
lean prefetch, the batched miss read and lean batching are all switched off (`llama-moe-hybrid.cpp:1475`, `:1511-1531`).
Mechanical overheads (page commit / decommit / first touch, staging copies, wake-ups, the O(n) LRU scan) are real but are
estimated below at roughly 10-30 ms per token on Laguna: they cannot close a 54.9 -> 131.8 ms gap by themselves. Ideas are
ranked with that in mind.

Rates used below:

| operation, per MB of ~1.9 MB slices | ms/MB | source |
|---|---|---|
| `VirtualAlloc(MEM_COMMIT)` | 0.0017 | microbenchmark A |
| memcpy into freshly committed pages (first touch, demand-zero faults) | 0.109 (9.2 GB/s) | microbenchmark A |
| memcpy into pages that stay committed and touched | 0.039 (25.8 GB/s) | microbenchmark A |
| `VirtualFree(MEM_DECOMMIT)`, single-threaded process | 0.043 | microbenchmark A |
| decommit in the engine (derived: 16 drops of ~6 MB = 6.4 ms in `on_token`, copy-back issue included) | ~0.065 | expert-swap-plan.md + arithmetic |
| `OfferVirtualMemory` / `ReclaimVirtualMemory` (intact, no pressure) | 0.21 / 0.40 | microbenchmark B |

So a slice that is committed, filled and later decommitted costs ~0.15 ms/MB of page work and copying against ~0.04 ms/MB for
the copy alone into storage that stays committed: the page churn is ~75% of the host cost of moving a slice in or out. The
engine-derived decommit rate is ~1.5x the single-threaded one, plausibly the TLB-flush interrupts to the CPUs where the team
workers spin (not measured).

---

## 1. Instrument the pool before changing it

- Where: `llama-expert-pool.h:46-61` (stats), `llama-moe-hybrid.cpp:4873` (log line), `llama-expert-source.cpp:327-393`.
- Today: `stats::read_s` (wall time acquire spent in reads) exists but is not logged; the source's `busy_s` / `bytes` are not
  logged; time spent under the table mutex, in `VirtualAlloc` / `VirtualFree`, in the put memcpy, and the split of
  `on_token` into drops / reserves / copy-back issue are not measured at all. The swap plan says twice that the parts "were not
  separated".
- Proposal: per-token sums of (a) acquire wall, read wall, wait_settled wall; (b) commit and decommit calls, pages and time;
  (c) put memcpy time vs put lock time; (d) source bytes / busy time per reader (effective GB/s); (e) mutex hold time maximum
  per token; (f) `on_token` split. All host clock reads, a few hundred per token.
- Expected gain: none directly; it decides between ideas 3, 4, 5 and 10 with one session each on Laguna P / S and Qwen4 S.
- Risk: none for bytes; ~50 ns per clock read.
- Test: the next GPU session of any pool arm.
- Priority: **high** (prerequisite).

## 2. Exclusive pool without copy-back ("D": drop on publish, no swap)

- Where: `llama-moe-hybrid.cpp:4681-4690` (drops only when `swap_on`), `:1820-1828` (fill drops only when `swap_on`),
  `pool_pin` at `:342` (a promotion refreshes the candidate's LRU tick).
- Today in P: every promotion acquires the candidate (tick refreshed, then released), so an expert that has just moved to the
  card is the pool's most recently used entry and stays resident for a whole pool turnover, holding pool bytes that the CPU will
  not read while it is on the card. Estimate: with 16 promotions per token and a turnover of ~36 GiB / 115 MB per token = ~320
  tokens, up to several thousand card experts (up to the card's ~18 GB of experts) can sit in a 36 GiB pool as duplicates. S
  removes them (drop on publish) and S's pool loads are 30-50 MB per token against P's 115 (measured), but S also pays the
  copy-back, reserve and put costs, so the two effects were never separated.
- Proposal: an opt-in policy arm that drops (or ages to the LRU tail) a published candidate and drops the start-up fill, as
  swap mode already does, but issues no copy-back; a victim is read from the file at its next CPU use.
- Expected gain (unproven): pool loads between S's and P's; none of S's put / reserve / D2H costs (the D2H copy-backs alone
  cost +9.4% decode time in the engine probe, AGENTS.md). If victims are rarely needed again soon, D could beat both P and S.
- Risk: none for exact bytes (the drop path exists and is tested); victims come back from disk.
- Test: GPU A/B on Laguna, arms T P D S, the existing `swap_ram_arms.py` protocol; read pool loads and machine reads per token.
- Priority: **high** (cheapest informative experiment; decomposes S's gain).

## 3. Recycle committed slice storage (indirection instead of mirror addressing)

- Where: `llama-expert-pool.cpp:159-220` (commit / decommit with per-page refcounts), `:222-248` (eviction decommits),
  `:323-370` (put commits fresh pages and first-touches them in the memcpy), `:413-429` (drop decommits); consumers:
  `llama-moe-lean.h:508-510, 604-605, 642` (`data + id * expert_bytes`), `llama-moe-hybrid.cpp:1078-1090` (upload source).
- Today: every load or put commits fresh pages (demand-zero faults on first touch), every eviction or drop decommits them
  (page-table teardown and a TLB flush on every processor the process runs on, with 13-14 team workers spinning). Measured on
  the decoding thread: `on_token` 6.4-6.8 ms per token on Laguna S for 16 drops. Estimates from the rates above, per token:
  Laguna S (16 victims, ~96 MB): put first-touch excess 96 x 0.070 = ~6.7 ms on the copy thread; drops 96 x 0.043-0.065 =
  4-6 ms and, new in `5ae1f491`, the reservations' evictions another 4-6 ms when the pool is full, both on the decoding thread
  before the graph launch. Laguna P (~115 MB of loads): staging -> slice copy 115 x 0.109 = ~12.5 ms of reader CPU (4.5 ms if
  the pages stayed committed) and eviction decommits 115 x 0.043-0.065 = 5-7.5 ms on the host engine thread (the thread the GPU
  spins on), under the table mutex.
- Proposal: per size class (each bank's slice size; Unsloth dynamic quants vary it by layer) a slab of page-aligned
  positions, committed once and kept; an expert -> position table; acquire returns positions (or pointers) that the host leg
  uses instead of `expert id * nb[2]`; eviction and drop push the position on a free list (no syscall, no zeroing); the slab
  grows to capacity and is decommitted only on shrink or close. Boundary-page sharing and the per-page refcounts disappear.
  The ggml host graph (lean off or self-check) can still be fed: a view with `nb[2]` = position stride and ids translated to
  positions.
- Expected gain (estimate): Laguna S ~8-12 ms per token off the decoding thread and ~6.7 ms off the copy thread; Laguna P
  ~5-7.5 ms per token off the host engine thread and ~8 ms of reader CPU (part of it on the tail of each miss); Qwen4 S about
  0.4 ms per swapped 3.34 MB expert. Of the order of 5-10% of S's and P's token time on Laguna; it does not touch their disk
  bytes. Enables ideas 6 and 12.
- Risk: exact bytes unchanged (same bytes, same kernels, only addresses change) but every consumer of `h_up/h_gate/h_down`
  under the pool must translate ids; a missed site reads another expert's bytes, which is exactly the "silently run other data"
  failure the invariants forbid, so the translation needs a loud check (position table generation per acquire). Thread safety:
  the table is under the existing mutex.
- Test: host microbenchmark (below, "Microbenchmark A"), then `test-expert-pool` extended, then a GPU A/B (Laguna P and S).
- Priority: **medium-high** (largest mechanical win, largest change).

## 4. Take the page-table work off the token's critical path (no addressing change)

- Where: `llama-moe-hybrid.cpp:4681-4690` (drops) and `:4764` (reserves) run in `on_token` on the decoding thread before the
  graph launch; `llama-expert-pool.cpp:513` (acquire's `make_room`) runs on the host engine thread under the mutex.
- Today: see idea 3 (Laguna S: 8-12 ms per token of decommits on the decoding thread, estimate; 6.4-6.8 ms of it measured
  before reservations existed). Qwen4 S pre-fix had a median gap between tokens of 7.1 ms against T's 2.1 ms (measured), part
  of which is this work (estimate: up to 16 x 3.34 MB x 0.043-0.065 ms/MB = 2.3-3.5 ms of drops if 16 promotions happen in a
  token).
- Proposal (cheaper than idea 3): (a) hand the drop and reserve lists to the copy thread at the start of its batch instead of
  doing them in `on_token` (a host request for a victim that comes before its reservation reads it from the file: right
  bytes, a wasted read; already the behaviour the code accepts); (b) eviction marks entries as "evicted, pages pending" and a
  background thread that makes no CUDA call decommits them, with a per-bank in-flight range so that a neighbour cannot be
  committed into a page that is being decommitted.
- Expected gain (estimate): 8-12 ms per token off the decoding thread (Laguna S; the cost is moved, not removed) and 5-7.5 ms
  per token off P's host engine thread; the work still costs CPU elsewhere, and the first-touch excess of idea 3 stays.
- Risk: (b) is a classic race (refcount 0 -> pending decommit -> neighbour re-commits); needs the range lock and a test with
  adjacent slices. RAM briefly exceeds capacity by the pending backlog. G5: the decommit thread must never make CUDA calls.
- Test: host stress test with two threads hammering adjacent slices; GPU A/B on Laguna S (`on_token` time and gap).
- Priority: **high** if idea 3 is not done soon; otherwise folded into idea 3.

## 5. Predicted, non-blocking prefetch into the pool, demand reads first

- Where: `llama-moe-hybrid.cpp:1511-1531` (the read-ahead `ahead`, lean prefetch and batched miss read are refused with the
  pool), `:3646` (every miss is a synchronous acquire on the host engine thread while the GPU spins);
  `llama-expert-source.cpp:205-259` (one FIFO).
- Today: P waits 110 ms and S 70 ms per token for the pool (means, measured); no read is ever issued before the GPU asks.
  On the mapping path the two-priority predicted read (demand first) gave +9% decode on V4.1 and unprioritised variants gave
  nothing (owner memory note "DSV4 gap-filling read-ahead helps").
- Proposal: `prefetch(layer, ids, n)` that marks absent slices filling (state 2, owned by the reader), queues their reads at
  low priority and returns; completion flips them to resident under the mutex; a demand acquire of a slice being prefetched
  waits for it (a disk read, no CUDA involved, so G5 holds); the source gets a demand queue served before the prefetch queue.
  Drive it from the existing `moe_ahead` predictor (router of layers L+1..L+h on the current activation). Insert prefetched
  slices at the LRU midpoint so a wrong guess is evicted first.
- Expected gain (unproven): bounded by predictor recall x the pool wait; the mapping-path analogue is +9%.
- Risk: wrong guesses spend disk bandwidth and evict useful slices; a prefetch that holds a slice filling delays a demand of
  the same slice by at most the rest of its read.
- Test: replay the routing traces host-side to get recall one layer ahead (tools exist in `tools/hybrid-tier/`), then a GPU A/B
  on Laguna P.
- Priority: **medium-high** (largest addressable term, uncertain recall).

## 6. Read straight into the pool (phase-aligned reservation, no staging, no `read_mu`)

- Where: `llama-expert-pool.cpp:103` (`os_reserve` returns a 64 KiB aligned base), `:250-288` (reads into `staging_`, then
  memcpy into the slice on the reader thread), `:547` (`read_mu` serialises all reads because there is one staging arena).
- Today: every loaded byte is copied twice (device -> staging by DMA, staging -> slice by memcpy, the second into freshly
  committed pages, so with first-touch faults); P moves ~115 MB per token through that memcpy (~12.5 ms of reader CPU per
  token at the microbenchmark's 0.109 ms/MB; each miss acquire ends with one ~1.9 MB copy, ~0.2 ms); the host thread's demand
  reads and the copy thread's candidate reads cannot overlap.
- Proposal: reserve one extra page and set `base = reserved + (file offset of expert 0 mod 4096)`, so a slice and its file
  extent have the same 4 KiB phase; the aligned span of the unbuffered read then covers exactly the pages `commit_slice`
  already commits, and the read can land in the pool. The boundary pages receive the neighbour's bytes from the same file,
  identical to whatever the neighbour holds (copy-backs were compared: 0 of 8,804 differ on Qwen4, 0 of 1,584 on Laguna). Drop
  `staging_` and `read_mu`.
- Expected gain (estimate): the staging memcpy (~4.5 ms of the ~12.5 ms of reader CPU per token on Laguna P; the kernel still
  zeroes fresh pages when the read locks them, so the first-touch part stays unless idea 3 recycles the pages), ~0.2 ms less
  latency per miss acquire, concurrent reads for the two callers.
- Risk: a write of identical bytes into a page another thread reads (a benign race at the hardware level, a formal data race in
  C++); if a copy-back ever differed from the file, the read would overwrite part of it (would already be a defect caught by
  `SWAP_VERIFY`). The file tail needs the extra reserved page.
- Test: `test-expert-pool` on a file with odd offsets and adjacent slices loaded concurrently; host microbenchmark of read +
  memcpy vs direct read on a large file.
- Priority: **medium**.

## 7. Batched acquire for the start-up fill, regrow and keep paths

- Where: `llama-moe-hybrid.cpp:1806-1832` (fill: `queue_expert` -> `pool_pin` -> one `acquire` per expert, on the main thread),
  `:2946-2968` (regrow), `:1073-1076`.
- Today: one expert per call means three ~2 MB reads on four readers, then a wake-up round trip, 3,149 times in the Laguna fill;
  in swap mode the fill then drops every one of them (19 GB committed, first-touched and decommitted for nothing). The Laguna
  pool arm's prompt evaluation took 82 s against 5 s (measured, cause unexplained).
- Proposal: an `acquire_many(layer, ids)` per layer (the fill already pins one layer at a time), or for the fill in swap / D mode
  read the bytes through the source into the pinned spare batch and upload from there, never committing pool pages.
- Expected gain (estimate): fill and regrow at device bandwidth (19 GB at ~3.5 GB/s = ~5.4 s) instead of one expert per round
  trip; ~1.2 s less page churn at start-up. Whether it explains the 82 s needs idea 1.
- Risk: low; pins of a whole layer at once are already bounded by the fill's per-layer loop.
- Test: start-up / prompt-evaluation time in the next pool session.
- Priority: **medium**.

## 8. Lock the pool against paging, after measuring that it pages

- Where: pool pages are ordinary private pageable memory (`os_commit`, `llama-expert-pool.cpp:37-43`); the pool's "pins" are
  logical only.
- Today: Laguna machine reads exceed pool loads by 1-8 GB (P) and 6-13 GB (S) per request, rising with slow CPU math (measured;
  paging is a guess, the paging test was not run to an answer); the working-set trim had to be off in pool arms because it would
  page the pool out; Qwen4 S fixed left 1.2-2.9 GiB available (measured), so paging pressure is plausible.
- Proposal: first run `tools/hybrid-tier/win_paging_counters.py` in P and S (pages written to the paging file, hard faults of the
  server). If the pool pages: `SetProcessWorkingSetSizeEx` with a minimum of capacity + margin and `VirtualLock` of committed
  runs (process-local calls, no system setting changed; whether the default "increase a process working set" right suffices
  must be checked on this machine).
- Expected gain (unproven): removes S's unexplained extra reads (up to ~30-65 MB per token on Laguna) and the hard faults inside
  the host leg's math (which hold the GPU spinning).
- Risk: locked pages count against the same physical budget as `cudaHostAlloc` (~44 GiB ceiling measured): on Qwen4 with
  `--lm-prefill` the pass already locks 31.9 GiB, so a locked 20 GiB pool does not fit; locking 36 GiB on Laguna leaves the OS
  ~20 GiB. Conflicts with idea 9 (offering locked pages unlocks them).
- Test: the paging counters first (no code change); then a GPU A/B.
- Priority: **medium** (the measurement is cheap and should run with idea 1).

## 9. Capacity: measure how disk bytes move with the pool size before any capacity mechanism

- Where: `llama-moe-hybrid.cpp:1444` (`capacity_bytes` from `LLAMA_MOE_HYBRID_POOL_MIB`), `llama-expert-pool.cpp:242`.
- Today: the pool's capacity is fixed (36 GiB on Laguna) while the file cache in T takes what is free; P reads 121 MB per token
  against T's 30 (measured). This is the dominant term and no mechanical idea above touches it.
- Proposal: (a) zero-code: a `LLAMA_MOE_HYBRID_POOL_MIB` sweep (36 / 42 / 46 GiB) on Laguna P and D (idea 2) with the paging
  counters (idea 8), to get the disk-bytes-versus-capacity curve and the point where the pool starts to page; the host replay
  tools in `tools/hybrid-tier/` can predict the LRU part of that curve from routing traces first, at no GPU cost. (b) Only if
  the curve says capacity pays and private memory cannot be raised safely: a discardable tail (on eviction
  `OfferVirtualMemory` the pages a slice owns alone; an acquire of an offered slice tries `ReclaimVirtualMemory`; discarded ->
  read from disk). Microsoft: offered pages "will be marked as inaccessible, removed from the process working set, and will not
  be written to the paging file". **Microbenchmark B makes (b) unattractive:** offer 0.21 ms/MB and reclaim 0.40 ms/MB even
  with nothing discarded, i.e. ~0.8 ms to reclaim a 1.9 MB slice, about what reading it from the SSD costs (0.65 ms at
  2.94 GB/s), plus 0.4 ms of offering at every eviction (P: ~24 ms of offering per token at 115 MB of evictions). It would save
  disk bandwidth, not latency, and only off the critical path (offer on a background thread, reclaim on a reader thread).
- Expected gain (unproven): (a) is information; (b) at best disk bandwidth when the SSD queue is the bottleneck.
- Risk: (b) commit charge can grow towards the full 64 GB of banks (offered pages stay committed); offering locked pages unlocks
  them (conflicts with idea 8).
- Priority: (a) **medium**, (b) **low**.

## 10. Demand-first ordering between the two callers' reads

- Where: `llama-expert-pool.cpp:547` (`read_mu`, a plain `std::mutex`, not FIFO), `llama-moe-hybrid.cpp:798` (the copy thread's
  candidate acquire).
- Today: in S a host-engine demand read can wait behind the copy thread's candidate read (~2 ms per 6 MB expert at ~3 GB/s;
  estimate), and the copy thread can re-take the mutex between candidates.
- Proposal: with idea 6 there is no `read_mu`; give the source two queues (demand, background) and mark the copy thread's
  candidate reads as background.
- Expected gain (estimate): a few ms per token in S only; P has one reading thread in decode.
- Risk: low.
- Test: idea 1's read-wait counters split by caller.
- Priority: **medium-low** (part of ideas 5 / 6).

## 11. O(1) LRU instead of a full scan per eviction

- Where: `llama-expert-pool.cpp:222-248`.
- Today: each evicted slice scans all `n_layer x n_expert` entries under the mutex: 12,288 on Laguna (48 x 256), 10,240 on
  Qwen4, ~15-16k on V4.1. Estimate 5-15 us per scan (16-byte entries, L2 resident), ~20 evictions per token in P -> 0.1-0.3 ms
  per token on the host engine thread.
- Proposal: an intrusive doubly linked list of unpinned resident entries (pin removes, release re-inserts at the MRU end), or a
  clock hand.
- Expected gain (estimate): 0.1-0.3 ms per token. Risk: low (test-expert-pool covers eviction order).
- Priority: **low** (trivial, small).

## 12. Registered slab: copy-backs straight into the pool, uploads straight from it

- Where: `llama-moe-hybrid.cpp:765-776` (copy-backs into the pinned spare batch), `:788` (put = memcpy into the pool),
  `:1078-1090` (uploads read the pool's pageable pages).
- Today: S copies every victim twice on the host (DMA into the spare batch, memcpy into the pool) and uploads candidates from
  pageable memory (the driver stages pageable host-to-device copies through its own pinned buffer; estimate 50-70% of pinned
  bandwidth, and the call blocks the copy thread). On Qwen4 T the uploads come from banks the pass registered, so S's uploads are
  slower than T's for a reason unrelated to the pool's purpose.
- Proposal: with idea 3's slab, `cudaHostRegister` it in large chunks once; copy-backs land in a free position (no put memcpy,
  no spare batch); uploads read registered memory.
- Expected gain (estimate): the put copy (0.039 ms/MB into recycled pages, 0.109 into fresh ones, microbenchmark A: ~4-10 ms
  per token for Laguna's ~96 MB of victims), ~100 MB of spare batch, and faster, non-blocking uploads.
- Risk: pinned ceiling (~44 GiB): impossible next to the pass's 31.9 GiB on Qwen4; on Laguna a 36 GiB registered pool leaves
  ~8 GiB for every other pinned buffer; registration time ~0.26 s per 2 GiB (cudaHostAlloc figure) = ~4.7 s at start-up;
  locked memory cannot be trimmed.
- Priority: **low** (swap only, depends on idea 3, swap is currently not recommended).

## 13. Allocation-free, string-free hot path

- Where: `llama-expert-pool.cpp:480, 580` (two `std::set` per acquire), `:477-478, 518` (vectors), `:251` (request vector),
  `llama-expert-source.cpp:217` (a `std::string` with four `to_string` built for every request before validation), `:241-250`
  (a `shared_ptr` batch, a `std::function`, the `live` list).
- Estimate: ~1-5 us per acquire, ~47 acquires per token -> <= 0.25 ms per token.
- Proposal: fixed arrays (n <= 12 experts), build the error string only on failure, a per-caller reusable batch object.
- Priority: **low** (free fix, small).

## 14. Wake-up latency of a miss

- Where: `llama-expert-source.cpp:278` (the host engine thread sleeps on the batch condition variable while the GPU spins),
  `:313` (readers sleep on `cv_work`).
- Today: two scheduler wake-ups per missing acquire with 13-14 team workers spinning (G16: the OS can place a woken thread on the
  interrupt core); estimate 10-100 us each, ~20 miss acquires per token -> 0.4-4 ms per token.
- Proposal: the host engine thread spins on the batch's `remaining` for a bounded time before waiting; readers spin briefly after
  a job; soft affinity for readers away from CPUs 0/1 and the team list.
- Risk: spinning readers take cores from the team (memory-bandwidth bound). Priority: **low-medium** (needs idea 1's numbers).

## 15. Background warm fill of the pool (low priority, sequential)

- Where: pool starts empty; Qwen4 S fixed still filling after a session (13.5 of 20 GiB, 0 evictions), so experts never seen
  before are read at their first CPU use (1.4-2.25 GB per request in decode, measured).
- Proposal: after start-up, a background-priority sequential read of whole banks of experts not on the card, below demand reads
  (bank-sized reads reach 3.55 GB/s at depth 8), until the pool is full.
- Expected gain: removes first-use reads in early requests on a model whose non-card experts fit the pool (Qwen4-like); nothing
  on a model larger than RAM (LRU would churn the warm set). Priority: **low-medium**.

---

## Microbenchmarks

Run 2026-12-07 in the session scratchpad with Python 3 + ctypes (Win32 calls direct; `ctypes.memmove` is a C memcpy, the
Python overhead is ~1 us per call against ~0.1-0.8 ms per operation). Single process, single thread, no GPU, peak < 300 MB.
**The machine was possibly loaded by other agents; single sessions; no noise floor.** The scripts were not kept in the
repository; the core of A is below so it can be re-run.

A. Commit / first touch / decommit versus storage that stays committed (ideas 3, 4, 6). Reserve a range; 64 slices of
1,970,080 B (not page aligned) at every other slice position (no shared boundary pages), per round: commit each slice's pages,
copy a prefaulted source into each, copy again in reverse order (pages now committed and touched), decommit; 1 warm-up and 5
measured rounds; two runs. Medians, ms per MB (run 1 / run 2): commit 0.0018 / 0.0016; first-touch copy 0.109 / 0.108; copy
into touched pages 0.039 / 0.039; decommit 0.045 / 0.041. Not covered: other threads running in the process (the engine's
TLB-flush interrupts; the engine-derived decommit rate is ~1.5x this), memory-bandwidth contention with the lean team.

```python
for e in es: VirtualAlloc(page_span(e), MEM_COMMIT, PAGE_READWRITE)   # commit
for e in es: memmove(base + e*SLICE, src, SLICE)                    # first touch
for e in reversed(es): memmove(base + e*SLICE, src, SLICE)          # pages already committed and touched
for e in es: VirtualFree(page_span(e), MEM_DECOMMIT)                # decommit
```

B. Offer / reclaim (idea 9). 128 committed, filled slices of 1,970,176 B; per round offer each (`VMOfferPriorityLow`), reclaim
each, read one byte per page; 1 warm-up and 3 measured rounds, no memory pressure. Medians: offer 0.206 ms/MB, reclaim
0.401 ms/MB, re-touch 0.038 ms/MB (Python loop included); 384 of 384 reclaims intact. Not covered: behaviour under pressure
(discard order against standby file pages).

C. Not run (design): direct unbuffered read versus staging + copy (idea 6): 4 reader threads reading 1.9 MB extents at odd
offsets of a multi-GB file into (a) aligned staging then fresh pages, (b) phase-aligned committed pages, (c) phase-aligned
pages that stay committed. Needs a quiet machine (disk-bound) and a file not in the OS cache.

## Considered and rejected

- AWE / large pages / `SEC_LARGE_PAGES` to recycle physical memory: need the lock-pages privilege (a security setting, never
  autonomous) and 2 MB alignment that slices do not have.
- Placeholder + section remapping (`VirtualAlloc2` / `MapViewOfFile3`) to recycle pages while keeping mirror addressing: 64 KiB
  granularity against slices at arbitrary phase (refcounts per 64 KiB, several map calls per slice), a soft fault per page after
  each map, and unmapped dirty section pages go to the modified list and can be written to the paging file: brings back the
  paging problem. Idea 3 does the same job more simply.
- Prefaulting / pre-zeroing pages ahead on a helper thread: the total work is the same (it only moves); idea 3 removes it.
- An offered (discardable) tail as a latency win: microbenchmark B puts a reclaim of a 1.9 MB slice at ~0.8 ms, the same as an
  SSD read, plus ~0.4 ms of offering per eviction (kept only as a bandwidth option in idea 9b).
- Multithreaded put memcpy: would take cores and memory bandwidth from the lean team during decode; non-temporal stores in put are
  a footnote (maybe 20-40% of the memcpy part, ~1-2 ms per token on Laguna S, estimate).
- Overlapped I/O / IOCP or more readers: no evidence the device is under-driven; revisit only if idea 1 shows the readers' bytes /
  busy time well below ~2.9 GB/s.
- A lock-free entry table: mutex holds are microseconds except where they contain `VirtualAlloc` / `VirtualFree` (ideas 3 / 4).
- A longer `reserve_wait_ms`: bounded by G5, and Qwen4 S fixed waited 7 times for 14 ms in all with 0 takeovers: nothing to gain.
- Making each logical pin an OS lock (`VirtualLock` per acquire): one syscall per request for nothing; idea 8 locks at the
  capacity level instead.
- Stats and clock overhead in the hot path: tens of nanoseconds per call.

## Ranked top 5

| rank | idea | expected gain | confidence | cost |
|---|---|---|---|---|
| 1 | 2. Exclusive pool without copy-back (arm D) | between S's and P's disk bytes without S's copy costs; separates the capacity effect from the swap | medium (direction), low (size) | very low (flag + drops that exist) |
| 2 | 1. Instrumentation | decides 3 / 4 / 5 / 8; none directly | high | low |
| 3 | 4. Page-table work off the critical path | 8-12 ms/token off the decoding thread (Laguna S; 6.4-6.8 ms of it measured), 5-7.5 ms/token off P's host engine thread (estimate from microbenchmark A) | medium | medium |
| 4 | 3. Recycled committed storage | the page churn is ~75% of the host cost of moving a slice (microbenchmark A); Laguna ~5-10% of S's and P's token time; enables 6 and 12 | medium | high |
| 5 | 5. Predicted prefetch, demand first | up to recall x pool wait (P 110, S 70 ms/token); mapping analogue +9% | low-medium | medium-high |

Next after these: 8 (the paging measurement costs nothing and could explain S's extra 6-13 GB per request), 9a (pool-size
sweep, the only capacity lever, information first), 6, 7.

Bottom line: on Laguna the mechanical ideas (3, 4, 6, 11, 13, 14) together are worth roughly 15-30 ms per token against a
T-to-P gap of ~77 ms and a T-to-S gap of ~170 ms (pre-fix); the rest is disk bytes (capacity and duplicates: ideas 2, 8, 9) and
latency hiding (idea 5). On a model that fits RAM (Qwen4) the pool is a second copy of experts the mapping already holds and no
idea here makes it beat T; the swap there needs the pass-side design points of qwen4-layer-major.md first.
