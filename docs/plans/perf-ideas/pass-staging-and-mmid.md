# Performance ideas: layer-major pass bank staging and the CUDA MUL_MAT_ID expert remap

Date: 2026-12-07. Ideas only: nothing was built, run or measured for this log. Every gain below is
an estimate or a transfer of a figure measured on another model or path; each one says which.

## Scope and what was read

- `third_party/llama.cpp/src/llama-layer-streaming.cpp`: `stage_members` (2156-2527, with the
  `host_runs` helper of commit 5ae1f491 at 2350), `af_submit_copy` (2533), `load_layer` (4509),
  `wait_slot_ready` (4725), `record_consumer_done` (4821), `register_all_pkg_sources` (1740),
  `ls_register_pkg_source` (1649, the churn mode), span pacing (`register_paced_ahead`, 2006),
  `set_pp_copy_pacing` (2777), `af_push` (2826), `lm_alloc_slots` / `lm_release_slots` (8840 / 8953).
- `third_party/llama.cpp/src/llama-lm-prefill.cpp`: card reuse (523-612), `run_piece` (2132-2176),
  the segment / layer / chunk loop (2568-3160), the persistent inputs of window models (2709-2741),
  the Qwen4 k-pool capture (2758), the pass set-up (3900-4078: copy source, pacing default, page-lock).
- `third_party/llama.cpp/ggml/src/ggml-cuda/mmid.cu` (commit 5ae1f491: per-device atomic remap tables)
  and its callers `mmq.cu:201-202`, `mmvq.cu:1632-1633`, `mmq-few.cu:1656`, the remap writer
  `moe-hybrid.cu:351`; the scheduler's input copy `ggml-backend.cpp:1376, 2175-2193`.
- `third_party/llama.cpp/src/models/qwen4exp.cpp` (k-pool inputs, 805-830 and 1688).
- Evidence documents: `AGENTS.md` gotchas, `docs/plans/qwen4-layer-major.md`,
  `docs/plans/unified-expert-pool-plan.md` (T-POOL-00..04), `docs/plans/flint-support-plan.md`
  (D-FL-10/13/14), `docs/plans/llama-server-integration-results.md` (G32 D1),
  `docs/plans/generic-prefill-layer-residency-archive.md` (T-GPLR-37).

## How the Qwen4 pass stages a bank today (from the code)

- Qwen models are set up with `copy_src_registered = true` (`ls.init(..., !(dsv41 || laguna), model.no_hybrid)`,
  lm-prefill.cpp:3969) and `register_all_pkg_sources` page-locks every streamed bank once when the pass is
  enabled (lm-prefill.cpp:4060): 31.9 GiB on Qwen4 Q8. The DMA reads the model mapping directly; there is
  no CPU copy and no pinned staging buffer (`lm_alloc_slots` allocates staging only for the bank reader,
  8940). This is what made the 32 GB-RAM proxy hang (qwen4-layer-major.md, "Smaller-RAM proxy").
- Two slots, async feed worker, depth 1. Pacing is OFF for Qwen (`piece_mib = (swa_moe || dsv41) ? 64 : 0`,
  lm-prefill.cpp:4047), so each bank goes to the copy engine as three member copies (816 MiB in total)
  the moment the main thread reaches `af_push(il + 1)` at the start of layer il (lm-prefill.cpp:2880-2889).
- Every piece (one layer of one chunk) is built, allocated, given its inputs and synchronised before the next
  one is built (`run_piece`, 2132-2176). Graph inputs live in host buffers (`ggml-backend.cpp:1376`) and the
  scheduler uploads them with `set_tensor_async` on the compute stream (2178-2183, CUDA reports
  `fast_async_host_input`). Only the window models (Flint) put the per-chunk inputs in a persistent device
  buffer (2709-2741); Qwen pieces upload theirs per piece, and a Qwen4 attention piece also uploads the
  chunk's k-pool inputs, including `pool_mask` F16 [n_pool, n_tokens] (qwen4exp.cpp:820-823).
- Card reuse (`LLAMA_LM_REUSE_RESIDENT=1`, or automatically with the VRAM expert pool) copies the experts the
  hybrid cache holds card to card and only the host runs over PCIe; default off.

Reference figures used below (all measured, sources in brackets):

| figure | value | source |
|---|---|---|
| Qwen4 routed bank | 816 MiB per layer, 40 layers, 31.9 GiB | qwen4-layer-major.md |
| pinned DMA rate from the registered mapping | 14.44 GB/s (452 MiB bank in 31.5 ms) | T-GPLR-37 |
| => one Qwen4 bank / one sweep | 59 ms / 2.37 s (estimate from the two rows above) | - |
| Qwen4 `--hybrid-moe --lm-prefill --ctx-checkpoints 0` prompt rate | 1,410 t/s at 4,375 tokens, 2,852-2,907 at 15,560 | qwen4-layer-major.md |
| Qwen4 first 16,384-token pass of the 250k prompt | 2,740 t/s (6.0 s) | qwen4-layer-major.md |
| hybrid expert cache during a Qwen4 pass | 109 of 256 slots per layer (134 before the shrink) | qwen4-layer-major.md |
| per-piece host overhead (Qwen3.6, G32) | 328 launches: build 21 + alloc 47 + inputs 8 ms of 4.5 s = 1.7% | llama-server-integration-results.md |
| card reuse, qwen35moe all-Q4_K, 35 residents/layer | prompt rate +4.6% .. +11.5% (1.1k-50k) | unified-expert-pool-plan.md T-POOL-02 table |
| in-place remap reads (T-POOL-04) | 1-2% slower than card copies at 4k-50k | unified-expert-pool-plan.md |
| paced copies, Flint server pass | +17% .. +44% prompt rate | flint-support-plan.md D-FL-13 |
| persistent per-chunk inputs, Flint server pass | +2% .. +8% on top of pacing | flint-support-plan.md D-FL-14 |
| paced copies, Qwen3.6 runner (all-GPU layer-major) | +2.5% .. +32.6% from 63 to 50k tokens (+10.9% at 24k, +4.5% at 50k) | AGENTS.md G23 |
| pinned-staging hop (CPU copy, then DMA) | 45 ms per 452 MiB bank, serial with the 31.5 ms DMA; removing it: -23% warm at 4k | T-GPLR-37 |
| page-touch cost of mapped pages not in the working set | 0.374 us per 4 KiB page | AGENTS.md / T-GPLR-53 A4 |
| page-lock ceiling, pinned allocation cost | ~44 GiB of 61.7; cudaHostAlloc 0.26 s per 2 GiB | AGENTS.md |

---

## Idea 1: Measure the copy-engine head-of-line stall in the Qwen4 pass, then turn paced copies on

- Where: lm-prefill.cpp:4045-4053 (pacing default 0 for Qwen), stage_members `submit_range` (2246), the
  scheduler's async input upload (ggml-backend.cpp:2178).
- Today's cost and evidence: a bank copy of 59 ms (estimate) is queued at the start of layer il; the first
  piece of layer il then queues its input upload (positions, cell indices, recurrent copy indices, Qwen4
  k-pool inputs) on the compute stream, and one copy engine runs commands in order (AGENTS.md G23:
  a 256 KiB input waited 31.5 ms behind a 432 MiB bank). If that holds here, each layer costs
  copy + compute instead of max(copy, compute): up to 59 ms x 40 = 2.4 s per sweep. The Qwen4 figures do
  not separate the two models (the fixed costs are unknown), so this is unproven. The Flint server pass
  showed exactly this pattern in nsys ("strictly C K C K per layer", D-FL-10) and pacing gave +17..44%.
- Proposal: step 1, one run per length with `LLAMA_LM_LOG=1 LLAMA_LM_LAYER_TRACE=1` at ~4k and ~16k tokens
  (`--ctx-checkpoints 0`, so there is one pass) and read the existing lines `layer pieces: first of each
  layer ... the others ...` and `layer trace (layer:load/slot-wait/first-piece/other-pieces-mean ms)`
  (lm-prefill.cpp:3430-3442). The first piece of a layer runs while the next bank is in flight and carries
  any wait behind it. The first chunk has the smallest KV, so without a stall the first piece of an
  attention layer should be the FASTEST of its layer; a first piece 40-60 ms slower than the mean of the
  others, on DeltaNet and attention layers alike, means the stall is real. Step 2, A B B A with
  `LLAMA_LM_COPY_PIECE_MIB=16` and `=64`, `LLAMA_LM_COPY_WINDOW=2` against the default. If it wins, make
  it the Qwen default.
- Side effect that adds to the gain: with pacing on, `banks_early` (lm-prefill.cpp:2625) also becomes true,
  so the first `n_slots` banks are issued before the segment's chunks are applied and embedded instead of
  after (today the copy engine idles during chunk apply, the Qwen4 k-pool capture, the recurrent
  preparation and the embed pieces; on Flint that setup was 95 ms per segment, FL-3). If pacing loses on
  Qwen4, decoupling `banks_early` from pacing is a separate small change worth up to one bank time
  (59 ms) per segment (estimate: <=2% at 4k, <=1% at 16k).
- Expected gain: if the stall is present, up to (first-piece excess x 40) per sweep, i.e. up to ~2.4 s of a
  ~5-6 s 16k pass (expected range +10..+40% by transfer from Flint and the G23 runner, unproven on Qwen4);
  if absent, ~0 and the pacing round trips cost ~1% (Flint: 20 us gap per piece at 2 MiB, so ~0.3 ms per
  bank at 16 MiB pieces).
- Risk / invariants: none new (paced path is the tested Flint default; slot consumed after its copy event,
  reuse after `ev_consumer_done`, both unchanged). Queue rules of AGENTS.md (de-duplicated, unbounded
  in paced mode) are already in `af_push`.
- Cheapest test: the two log runs above (no code), then the A B B A (no code).
- Priority: 1.

## Idea 2: Card reuse on Qwen4 (copy only the experts the hybrid cache does not hold)

- Where: lm-prefill.cpp:523-612 (`LLAMA_LM_REUSE_RESIDENT`), stage_members res_tab branch (2421-2461).
- Today's cost and evidence: during a Qwen4 pass the cache holds 109 of 256 experts per layer (measured);
  their 347 MiB per bank (42.6%) cross PCIe again although a copy sits on the card. Reuse is built,
  equality-tested (frozen cache, corrupt-source control) and measured on qwen35moe all-Q4_K, where 35
  residents per layer (13.7% of the bank) gave +4.6..+11.5% prompt rate. Default off, never run on Qwen4.
- Proposal: A B B A on Qwen4 Q8 with `LLAMA_LM_REUSE_RESIDENT=1` at 2k / 4k / 10k / 16k tokens, then
  (if Idea 1 wins) with pacing on too: the host runs between residents are then filled into pieces
  (`submit_run`, 2273) and the gathers go after the host copies (D12 of the pool plan). Second arm:
  `--hybrid-moe-pool`, which takes the residents automatically (`lm_reuse_wanted`, 549) and binds the
  window to pool units so no slot buffer is allocated per pass (on qwen35moe all-Q4_K: request wall at
  4,096 tokens 3.42 -> 2.97 s, resize cycle 362 -> 137 ms, measured). Qwen4's banks are all q8_0 per the
  plan, i.e. one unit shape, which the pool window needs (not checked against the file).
- Note: with the register-all copy source the resident experts' host pages stay page-locked anyway; reuse
  saves PCIe time here, RAM only together with Idea 4.
- Expected gain (estimate): PCIe bytes per sweep 31.9 -> 18.3 GiB (2.37 s -> 1.36 s). Copy-bound region
  (below ~8k tokens, where 40 x 59 ms exceeds the compute): up to ~1 s per pass, +30..+45% prompt rate at
  4k (the qwen35moe result scales about with the resident share: 13.7% gave +11.5% at 4k). Compute-bound
  region: ~0, unless the C K C K stall of Idea 1 is present (then each layer saves 25 ms at every length,
  until pacing removes the stall). The D2D gather costs ~1 ms per layer (347 MiB read and written on the
  card, estimate) on the SMs.
- Risk / invariants: the cache is held (no resize) from table build to `lm_settle_staging`; a promotion
  or a resize during the pass would read freed memory (guarded today, T-POOL-01 criterion 5). Exact bytes:
  card copies are bit copies of the cache units (verified by the frozen equality and the resize verify).
- Cheapest test: the A B B A above; correctness with the existing frozen-cache equality run
  (`--hybrid-moe-frozen --hybrid-moe-slots 16`) on Qwen4 first.
- Priority: 2 (same priority as 1 for short prompts; it composes with 1).

## Idea 3: Per-chunk inputs uploaded once per segment (Qwen hybrid memory and the Qwen4 k-pool)

- Where: lm-prefill.cpp:2709-2741 (persistent inputs exist for window models only), qwen4exp.cpp:805-830
  (`build_inp_kpool`: pool_cells, pool_idxs, pool_mask F16 [n_pool, n_tokens], tail_idxs as graph inputs
  per attention piece), lm-prefill.cpp:2758 (captured per chunk on the host).
- Today's cost and evidence: every piece re-uploads its chunk's inputs. For Qwen4 the k-pool inputs of a
  chunk are identical for all 10 attention layers but uploaded 10 times. `pool_mask` alone is
  2 x n_tokens x n_pool bytes, with n_pool the pools up to the chunk's end padded to 64
  (`get_n_kpool` = `kpool_pad(n_pool_ub)`, llama-memory-hybrid-idx.cpp:378, 755), about position / kpool:
  deep in the 250k prompt with kpool 16 that is ~64 MiB per piece, ~5 GiB per 16k pass (80 attention
  pieces), ~0.35 s of PCIe time competing with the banks (estimate; the model's kpool value was not looked
  up, so scale by 16 / kpool). The measured fall of the pass rate over the 250k prompt (2,740 -> 1,591 t/s,
  attributed to attention) may contain part of this. Every upload also takes the Idea 1 stall.
  Flint's equivalent change measured +2..+8% (D-FL-14).
- Proposal: at chunk apply (the loop at 2640), upload positions, k/v cell indices, recurrent copy indices
  and the k-pool tensors of each chunk once into a persistent device region (as the window path does with
  `S.swa_mask`), and let the pieces bind views of it instead of graph inputs (the pass already hands
  captured data to the graph through `llm_graph_lm`). The piece then uploads nothing, so it never waits
  behind a bank copy, and the bank can go as one unpaced command.
- Expected gain: +2..+8% by transfer from Flint at short and medium lengths; more at deep contexts on
  Qwen4 from the 10x k-pool re-upload (unproven, depends on kpool). Removes the need for pacing (Idea 1)
  as far as input uploads are concerned.
- Risk / invariants: the chunk's inputs are read only by its own pieces of the same segment; the region must
  not be rewritten while a piece reads it (one region slot per chunk of the segment, as for the swa masks).
  Equivalence: same values, same kernels; bit-identical expected (Flint: 8/8 and 24/24 bit-identical).
- Cheapest test: the Idea 1 log line before and after (first-piece excess should vanish), plus
  `tools/server_gen.py` equality at equal chunk shape.
- Priority: 3.

## Idea 4: Bounded pinned staging ring instead of page-locking every bank (crowded RAM)

- Where: lm-prefill.cpp:3969 / 4060 (copy source and page-lock), stage_members staging branch (2407-2420),
  `lm_alloc_slots` (8940: staging only for the bank reader).
- Today's cost and evidence: 31.9 GiB page-locked for the life of the pass state on Qwen4 Q8, so nothing of
  the banks can be trimmed and a ~32 GB machine never gets to the ready state (measured, qwen4-layer-major.md).
  The pin is 72% of the ~44 GiB ceiling on its own.
- Proposal: a third copy-source mode for non-reader models: a ring of R pinned pieces (e.g. 4 x 64 MiB =
  256 MiB, allocated once, kept between passes like the reader's staging), a CPU copy of piece k+1 from
  the mapping into the ring while the DMA of piece k runs (event per ring entry; reuse an entry only after
  its DMA event), the experts the cache holds skipped by the `host_runs` helper of 5ae1f491 so their pages
  are never touched. Choose the mode at enable time: register-all when banks + the rest of the model fit
  the RAM with a margin (today's speed), the ring otherwise; the direct bank reader (unbuffered reads, as for
  Laguna / V4.1) when the banks are not in the file cache at all.
- Expected gain: RAM pinned 31.9 GiB -> ~0.25 GiB; the 32 GB case goes from "does not start" to running.
  Speed with resident pages: the CPU copy measured 20.22 ms per 452 MiB (22 GB/s), i.e. ~37 ms per 816 MiB
  bank, below the 59 ms DMA, so a pipelined ring should keep the DMA rate (estimate: 0..5% slower than
  register-all; T-GPLR-37's 45 ms hop was serial, not pipelined). If the pages are on the standby list,
  touching them costs 0.374 us per page = 78 ms per bank on one thread, above the DMA: two copy threads
  needed (estimate). DRAM traffic about 41 GB/s during a sweep (copy read + write + DMA read, estimate).
- Risk / invariants: exact bytes (plain memcpy of the same ranges); a ring entry reused only after its DMA
  event; the staging buffer of a slot is not the slot (slot invariants unchanged). The pinned ceiling and
  the 0.26 s / 2 GiB allocation cost argue for allocating the ring once. Registration churn (a sliding
  cudaHostRegister window) is the rejected alternative (measured 0.846x, T-GPLR-37 V1).
- Cheapest test: a CPU-only microbenchmark of a 2-thread memcpy from a mapped 816 MiB file range into a
  pinned-size buffer (no GPU needed to know whether 59 ms per bank is reachable), then the 30 GiB-ballast
  proxy of qwen4-layer-major.md with the ring.
- Priority: 4 for speed on this machine (no gain expected), 1 for the charter's crowded-RAM case.

## Idea 5: Piece-granular overlap of the CPU copy and the DMA in the existing staging path

- Where: stage_members 2407-2420 (memcpy of a whole member, then its DMA), 2493.
- Today's cost and evidence: the staging path copies a member (one third of a bank) and only then submits
  its DMA, so CPU copy and DMA overlap only across members; T-GPLR-37 measured 45 ms hop + 31.5 ms DMA per
  bank with that structure. Users today: the runner's pinned path and any model given `buf_staging`
  without a reader.
- Proposal: copy and submit in pieces of `pp_copy_piece_bytes` (or 16-32 MiB when pacing is off): copy
  piece i, issue its DMA, copy piece i+1 while it runs. Same bytes, same events at the end of the bank.
- Expected gain: per bank time ~max(copy, DMA) instead of ~copy + DMA/3 (estimate: 55 -> 45 ms on the
  T-GPLR-37 bank); only matters where the staging path is the copy source (needed by Idea 4).
- Risk / invariants: the staging bytes of piece i must not be overwritten before its DMA completes (each
  slot has its own staging buffer and a bank is copied once per generation, so no reuse inside a bank).
- Cheapest test: runner A/B on its pinned copy source (no server change).
- Priority: 5 (prerequisite of Idea 4).

## Idea 6: Build the next piece while the current one computes

- Where: `run_piece` (lm-prefill.cpp:2132-2176): reset, build, alloc, set inputs, compute, synchronise.
- Today's cost and evidence: 1.7% of a Qwen3.6 pass (328 launches, build 21 + alloc 47 + inputs 8 ms of
  4.5 s, G32 D1). The GPU is idle during all of it because the previous piece was synchronised first.
  Qwen4 pieces have more nodes (hyper-connections, QSA), so its share is probably larger (unmeasured).
- Proposal: split `run_piece` into build (graph only, no allocation) and launch; build piece k+1 on the main
  thread right after launching piece k, synchronise, then alloc + inputs + launch k+1. Allocation must stay
  after the sync because the scheduler reuses one compute buffer. A second scheduler with its own buffer
  would hide alloc too, at the cost of a second compute buffer (~1-3 GiB at ubatch 2048, AGENTS.md
  T-GPLR-68): not worth the VRAM.
- Expected gain: up to the build share (0.5% on the Qwen3.6 figures; alloc 1.0% stays exposed); estimate.
- Risk / invariants: the graph objects of piece k must stay valid until it completes (separate graph
  result objects per piece); G28's stale-address trap does not apply because nothing is allocated early.
- Cheapest test: `LLAMA_LM_LOG=1` line before and after (build ms and pass seconds).
- Priority: 6.

## Idea 7: Adaptive piece size per pass

- Where: `set_pp_copy_pacing` (2777, one size for the life of the state), `submit_range` / `submit_run`.
- Today's cost and evidence: a paced input upload waits behind at most `window` pieces: 2 x 64 MiB =
  9.3 ms, 2 x 16 MiB = 2.3 ms (estimate from 14.4 GB/s). Small pieces cost a round trip each (Flint: ~20 us
  per piece, 13% of a crowded pass at 2 MiB; 64 MiB was Flint's optimum, 128 lower, 256 collapses).
- Proposal: choose the piece size per pass from the number of chunks per layer: copy-bound passes (few
  chunks, the bank copy is the critical path) use 64 MiB, compute-bound passes (many chunks, pieces wait
  behind copies) use 16 MiB. Moot if Idea 3 removes the per-piece uploads.
- Expected gain: small (estimate <=2%), only after Idea 1 is adopted.
- Priority: 7.

## Idea 8: Batched submission of host runs (`cudaMemcpyBatchAsync`)

- Where: stage_members `host_runs` / `submit_run` (2350, 2425).
- Today's cost and evidence: with card reuse at 42.6% residents, a member has about 256 x 0.574 x 0.426 =
  63 host runs (random residency, estimate), ~190 `cudaMemcpyAsync` per bank of ~1.9 MiB average.
  Host submission ~190 x 5-10 us on the worker thread (hidden), copy-engine gaps between back-to-back
  commands unknown (assumed 2-5 us: ~1 ms per 59 ms bank).
- Proposal: one batched call per bank (CUDA 12.8+ API; check it is in the CUDA 13.2 headers used here and
  that it works under WDDM) or one call per piece. Related: on the unpaced path `af_submit_copy` keeps
  `af->mtx` for the whole `stage_members` call (it is released only when paced, 2634-2646), so ~190 submits
  plus the gather hold off the main thread's `wait_slot_ready` / `record_consumer_done` for ~1-2 ms per
  bank (estimate); releasing the mutex as the paced path does (the `stage_il` guard exists) removes that.
- Expected gain: <=1-2% of copy time (estimate); only with card reuse on.
- Priority: 8.

## Idea 9: MUL_MAT_ID remap: cost of the per-device atomic table, and a table-free design

- Where: mmid.cu:40-80 (5ae1f491), callers mmq.cu:201-202, mmvq.cu:1632-1633, mmq-few.cu:1656.
- Today's cost (estimate, reasoning only): a lookup is `cudaGetDevice` (a runtime thread-local read,
  tens of ns), one acquire load, and a scan of the published entries (0 outside a pass with in-place
  windows, at most 32; relaxed loads are plain loads on x86). A MUL_MAT_ID launch does 1-3 lookups
  (`should_use_mmq_few`, the kernel's own, and the `GGML_ASSERT` for the gate, which is evaluated in
  release builds). Per Qwen4 pass: ~200 pieces x ~2 expert matmuls x 3 lookups x <=100 ns = <0.1 ms of
  a ~5 s pass. Per decode token: 40 layers x 2-3 launches x 3 x ~50 ns = ~15 us worst case of 15.7 ms
  (0.1%), and less where CUDA graphs replay without host dispatch. No allocation, no lock, no cross-core
  traffic (the table is written once per window). The previous plain-global version was already free; the
  atomic version adds the `cudaGetDevice` calls only.
- Cheaper design: carry the remap pointer in the MUL_MAT_ID node itself: the pass knows the slot when it
  builds a piece (`lm->layer` is the slot's bundle), so the graph code can write the remap device pointer
  into two free `op_params` words of the node (as `GGML_MOE_HYBRID_ID_FLAG_DUP` uses `op_params[1]`).
  The kernels read it from `dst->op_params`; no global table, no device lookup, no aliasing by
  (data, ne[2]) with any other tensor (today any MUL_MAT_ID whose src0 has the same data pointer and
  expert count as a registered window bank gets the remap, e.g. while a prepared idle-time window is armed
  and an ordinary decode runs; not seen, but nothing forbids a cache layer of 256 slots at a window address).
- Expected gain: speed ~0 (unmeasurable); it is a robustness and simplicity change. Also note the measured
  fact that reading resident experts in place is 1-2% slower than card copies (T-POOL-04), so the remap
  path itself is not a speed lever for the pass on the measured models.
- Risk / invariants: op_params space and graph-reuse keys (a remap pointer in op_params changes node
  equality for CUDA graph reuse, which is correct: a different window must not replay an old graph).
- Cheapest test: none needed for speed; `test-moe-hybrid-pool` / frozen equality with `LLAMA_LM_POOL_INPLACE=1`
  for the change.
- Priority: 9 (low).

---

## Ranked top 5

| rank | idea | expected gain | confidence | cost to test |
|---|---|---|---|---|
| 1 | Idea 1: measure the first-piece stall, then paced copies on Qwen4 | 0 to +40% (transfer from Flint +17..44%, Qwen3.6 runner +4.5..32.6%) | medium that the stall exists (same input path as Flint), unproven on Qwen4 | 2 log runs + one A B B A, no code |
| 2 | Idea 2: card reuse on Qwen4 (109/256 residents) | +30..45% at <=4k (copy-bound), ~0 at >=10k unless the stall exists | medium (mechanism built and measured on qwen35moe; scaling to Qwen4 estimated) | one A B B A + frozen equality, no code |
| 3 | Idea 3: per-chunk inputs and k-pool uploaded once per segment | +2..8% (Flint transfer), more at deep Qwen4 contexts | medium-low | code in the pass + Qwen4 graph inputs |
| 4 | Idea 4: bounded pinned ring instead of pin-all | RAM pinned 31.9 -> ~0.25 GiB; runs on ~32 GB machines; speed 0..-5% here | medium for the RAM claim, low for "no speed loss" | CPU microbenchmark, then the ballast proxy |
| 5 | Idea 6: build the next piece while the current one computes | <=0.5-1.7% | high that the overhead exists, low gain | code in `run_piece` |

## Considered and rejected

- Router pre-pass that stages only the routed experts: the pass engages at >=1,024 tokens (>=~1,540 with
  checkpoints), and AGENTS.md G22 shows the stock path's used-expert fraction already ~1 at 511 tokens
  (37 x used fraction x 32 ms matched 1,248 ms against 1,184 ms for full banks). At 2,048-token chunks
  every expert is routed; nothing to skip.
- Coalescing host runs across resident gaps into fewer copies: one skipped expert slice is 1.06 MiB per
  member = 74 us at 14.4 GB/s, more than the per-command gap (~20 us measured per paced piece on Flint).
  Merging always costs more than it saves.
- A deeper slot window (3+ slots) for Qwen4: measured -0.1..-4% warm on the Qwen3.6 runner with the same
  3:1 DeltaNet/attention mix (AGENTS.md G22); costs 816 MiB of VRAM = ~6 hybrid cache slots per layer.
  Only worth a re-test if Idea 1 shows layer-to-layer copy idling.
- In-place reads of resident experts (T-POOL-04) as a speed lever: measured 1-2% slower than card copies.
- Sliding cudaHostRegister window (register ahead, unregister behind) to bound the pin: the per-bank churn
  variant measured 0.846x (T-GPLR-37 V1); WDDM registration is lazy and the cost lands inside launches.
- The direct bank reader for Qwen4 on this machine: 2.9 GB/s from the disk against 14.4 GB/s pinned DMA
  from the file cache (a 31.9 GiB sweep 11 s against 2.4 s). Only for the case where the banks are not
  cached (part of Idea 4's mode choice).
- Software prefetch instructions to warm mapped pages for the staging copy: mostly dropped under a burst
  (AGENTS.md G15); plain loads or the existing `PrefetchVirtualMemory` path (`pf_enqueue_from`) instead.
