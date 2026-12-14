# Qwen4 (qwen4exp) in the layer-major prefill (`--lm-prefill`)

Status: done within the contract below (2026-12-05); Q1-Q5 met. Commit field: 2627b7e4.
Depends on: the upstream sync to b13010 (`upstream-sync-plan.md` section 10), which added the architecture.
Owner request (2026-12-05): "make our layer major also supported"; hardware for now: RTX 5090 Laptop.

## Model

`Qwen4-35B-A3B-UD-Q8_K_XL`, two files, 58 GiB. 40 trunk layers: three Gated DeltaNet layers to one full-attention layer with QSA
(block-sparse attention, an indexer cache beside the KV cache), 256 experts with 8 used, hyper-connections (the residual is 4 streams
wide), per-layer embeddings (PLE) on layer 1 read from a 20.3 GiB table. Routed-expert banks: 816 MiB per layer, 31.9 GiB in all
(q8_0). The MTP block (bf16) is not used here.

## How the pass takes it

- Decode with `--hybrid-moe`: the hybrid expert-cache hook is called from the qwen4exp FFN, and the indexer KV cache is never lazily
  committed (the lazy commit is one process-wide region and the attention KV takes it).
- Package: one layer's routed-expert bank (the Qwen3.5/3.6 MoE rule), adapter `qwen4exp`; the layer-streaming runner does not take it.
- Slab row: the 4-stream residual, 8,192 values per token (4 x the Qwen3.6 row).
- A piece is the ordinary graph of one layer for one chunk (`llama_model_qwen4exp::graph::build_lm_graph`).
- QSA brings its own attention mask (the selected blocks and the tail), over the ordinary KV views: the pass's implicit causal mask is
  not used on these layers, and the views are not cut or shifted.
- The k-pool inputs of a chunk are captured right after its memory context is applied: the pool layout is memory-wide and already
  holds the later chunks' pools when a layer runs.
- PLE: layer 1's piece reads the table rows and keeps a second convolution history; the first chunk's preparation of the recurrent
  cell includes it.
- Declined or refused, by name: embedding (vision) batches, in-pass checkpoints (`--lm-prefill-fuse`), MTP / rollback snapshots.

## Acceptance contract (written 2026-12-05, before the first run of the pass on this model)

| id | criterion |
|---|---|
| Q1 | build of every target; host ctest (layer-streaming regex) 87/87 |
| Q2 | the pass engages on Qwen4 (the pass line in the server log) with `--cpu-moe -fit off` and with `--hybrid-moe` |
| Q3 | equal chunk shape (`--cpu-moe -fit off -ub 512` against the same plus `--lm-prefill --lm-prefill-ubatch 512`): on prompts of about 4k and 16k tokens the first token's top-1 is equal and its logprob differs by at most 0.25 nats; the needle is answered in both arms |
| Q4 | cold-prompt prefill rate of the pass beside the ordinary arms, reported as measured (no bar) |
| Q5 | a follow-up request on the cached prefix answers correctly after a pass |

Claims limited to these. Not claimed: other chunk shapes, hit-versus-fresh equality, vision, MTP, contexts above those run,
the GTX 1070.

## Results (2026-12-05, RTX 5090 Laptop, Windows, CUDA 13.2, every GPU run under `tools/with-gpu-lock.ps1`)

All sessions are provenance-WAIVED (the binary lives in the sync work tree and the command was a script file): treat them as
uncertified. Harness scripts were session scratch files and are not kept. One server, `-np 1`, temperature 0.

| id | result |
|---|---|
| Q1 | met: build of every target and host ctest 87/87 on the final tree (also `test-layer-streaming-route-topk`, `-host-mem`, `test-moe-lean-expert` 3/3) |
| Q2 | met: pass lines with `--cpu-moe -fit off` and with `--hybrid-moe`. The first `--hybrid-moe` run failed at load (`no hybrid engine in this process`): the hook was missing in the qwen4exp graph; added |
| Q3 | met: `-ub 512`, 4,375 and 15,560 tokens: first token and top-5 logprobs equal to 0.0000, text identical, needle answered. At chunk 2,048 with `--ctx-checkpoints 0` on both arms: first token within 0.0015 / 0.0021, text identical |
| Q4 | see the table below |
| Q5 | met on `--cpu-moe`: follow-up on the cached prefix (25 new tokens), a 3,661-token follow-up through the pass at position 4,462, and a rollback to the first prompt: ordinary and pass arms give the same text in all four requests |

Cold prompt prefill rate, tokens/s (two reps agree within 3%):

| arm | 4,375 tokens | 15,560 tokens |
|---|---|---|
| `--cpu-moe -fit off -ub 512` | 179-180 | 185-189 |
| the same with `--lm-prefill --lm-prefill-ubatch 512` | 836 | 1,846-1,851 |
| `--cpu-moe -fit off -ub 2048 --ctx-checkpoints 0` | 466-468 | 559-567 |
| the same with `--lm-prefill` | 1,341-1,344 | 2,756-2,789 |
| `--hybrid-moe` (default checkpoints, prefill window) | 397-410 | 545-554 |
| `--hybrid-moe --lm-prefill` (default checkpoints) | 794-796 | 1,955-1,977 |
| `--hybrid-moe --ctx-checkpoints 0` | 427-443 | 547-556 |
| `--hybrid-moe --lm-prefill --ctx-checkpoints 0` | 1,410-1,411 | 2,852-2,907 |

With default checkpoints the server cuts the last `4 + ubatch` tokens into their own batch; at chunk 2,048 that tail is a second
pass, so `--ctx-checkpoints 0` is faster (no rollback then).

Hybrid decode, teacher-forced one-token steps (`tools/dsv4-probe/tf_decode_compare.py`, 40 positions, distance of the reference's
top-1 logprob, median / max):

| comparison | 300-token context (reference stock `-ub 512`) | 6,000-token context (reference stock `-ub 2048`) |
|---|---|---|
| stock at another `-ub` (noise floor) | 0.015 / 0.421 | 0.029 / 0.231 |
| `--hybrid-moe` | 0.009 / 0.215 | 0.015 / 0.206 |
| `--hybrid-moe --hybrid-moe-slots 16` (miss path forced) | 0.008 / 0.170 | not run |
| `--hybrid-moe --lm-prefill` | not run | 0.012 / 0.289 |

Decode speed from the same sessions (not a controlled measurement): about 24-27 t/s with `--cpu-moe`, 55-83 t/s with
`--hybrid-moe` after 48 generated tokens.

## Observed, not defects of the pass

- Unequal chunk shapes give different first tokens, in the ordinary path too: stock at `-ub 512` against `-ub 2048` differs by 0.56
  nats on one prompt (top-1 flips). With default checkpoints and `--lm-prefill` the tail pass cuts at absolute chunk multiples, so it
  is not the ordinary path's shape (measured 0.11 / 0.43 nats against `-ub 2048`). QSA selects blocks relative to the chunk, which
  is the likely reason this model is shape sensitive (not tested).
- The 4k needle prompt has a near tie after the answer marker (answer the code, or continue the document). Several arms continue the
  document there (`--hybrid-moe` with and without the pass); the first-token distance between them is 0.02-0.05.
- With `--hybrid-moe --lm-prefill` the idle preparation of the pass is on by default (fork behaviour, not Qwen4 specific): a stream of
  one-token requests took 0.74 s each; with `--lm-prefill-prearm off` 0.02-0.04 s after the first two.

## Decisions

- D-Q4-1: QSA layers keep the ordinary masked attention over the ordinary KV views; the pass's implicit causal mask is not used
  there. Reversible.
- D-Q4-2: the k-pool inputs are captured per chunk after its memory context is applied. Reversible.
- D-Q4-3: the layer-streaming runner refuses qwen4exp; only the server's `--lm-prefill` takes it.
- D-Q4-4: the indexer KV cache is allocated in full (160 MiB at 32k context; it grows with `-c`). Alternative, a second lazy region,
  needs a change in ggml-cuda. Reversible.
- D-Q4-5: in-pass checkpoints (`--lm-prefill-fuse`), MTP / rollback snapshots and vision batches are declined by name.

## Not tested

Vision, the MTP block, contexts above 32k, `-np > 1`, `--lm-prefill-fuse`, bf16 slab, other quantisations of this model, Linux, the
GTX 1070. No memcheck run. Hit-versus-fresh equality with `--hybrid-moe` (the dynamic cache is not residency invariant).

## RAM and VRAM fit, decode on this machine (2026-12-05, merged tree)

Question (owner): this model's size is the target; does it fit when system memory and VRAM are used together.

Size split from the GGUF headers (58.0 GiB):

| part | GiB |
|---|---|
| routed expert banks, 40 trunk layers (q8_0, 816 MiB per layer) | 31.9 |
| per-layer embedding table (read row by row) | 20.3 |
| MTP block (bf16, not used here) | 1.5 |
| everything else | about 4.3 |

Setup: RTX 5090 Laptop 24 GB, 61.7 GiB RAM, mains power, quiet machine (reads 2 MB/s, 54 GB available before the first arm),
build of the merged tree (host tests 90/90). Server: `-c 32768 -np 1 -fa on --swa-full --ctx-checkpoints 0 --cache-ram 0
--lm-prefill --lm-prefill-prearm off`. T adds `--hybrid-moe -fitt 1024`; N is T with `LLAMA_MOE_HYBRID_PIN_MIB=33792`; C is
`--cpu-moe -ngl 99 -fit off`. Prompt of about 9.7k tokens, 200 greedy tokens, one warm-up and three measured requests per session
(`tools/hybrid-tier/swap_ram_arms.py`). With these flags the decode request reprocesses the whole prompt (the recurrent memory
cannot roll back one token), so every request is a full prefill and 200 decoded tokens.

Order T N N T C (verdict `qwen4-pin1`, PASS, GPU clean):

| arm | decode, pooled median | session medians | prefill of 9.7k tokens | disk read per request |
|---|---|---|---|---|
| T hybrid | 15.67 ms/token (63.8 tok/s) | 15.60, 15.74 | 4.7 s | 0.00 GB |
| N hybrid, experts page-locked | 15.60 ms/token (64.1 tok/s) | 15.63, 15.58 | 4.7 s | 0.00 GB |
| C stock, experts on the CPU (one session) | 36.73 ms/token (27.2 tok/s) | 36.73 | 4.4 s | up to 0.01 GB |

An earlier single T session (`qwen4-t1`, first run after the build) gave 60.6-63.8 tok/s, 0.01 GB of disk per request, no
pagefile writes and no server hard faults after the warm-up.

Engine log, T, measured requests: expert cache 134 slots per layer of 256 at start (109 after a pass, then it regrows), hit rate
90.6%, 14.4 promotions per token. Mean per token: engine span 10.3 ms (6.9 ms of it the attention front), host serve 1.8 ms,
GPU waiting for the CPU experts 0.9 ms, gap between tokens 2.2 ms.

Page-locking: without N nothing is locked (31.9 GiB is above the 24 GiB default budget). N reports 34.2 GB registered with no
error; the reported registration time of 0.6 ms is surprising for that size and was not looked into. Hit rate, promotions, stall
and generated text equal T. The rule set before the run (N counts only with a pooled median at least 5% lower and both sessions
below both T sessions) is not met: no gain seen.

Memory: system commit peaked at 79.2 GB of about 80 GB with the hybrid server (the pagefile grew), 64.5 GB with C, and returned
to 18.8 GB afterwards. Available RAM stayed at 13.6 GB or more. What the commit consists of was not looked into.

Conclusions and limits:

- The model fits this machine as the engine is: requests read nothing from disk to speak of. Exclusive RAM/VRAM tiers (the swap of
  `expert-swap-plan.md`) cannot make it faster here, since what they save is disk reads.
- The GPU waits 0.9 ms per 15.7 ms token for the CPU experts, so a cache that never misses would gain on the order of 6%
  (read off the log, not measured; promotion traffic not counted).
- Not tested: other programs competing for RAM (the table and the experts then compete for the file cache),
  decodes above 200 tokens, MTP, vision, `LLAMA_LM_POOL_INPLACE=1` on this model. All of it is one machine and short sessions.

### At 262,144 context (2026-12-05, same build and flags, `-c 262144`)

Owner request: "Use 262K".

10k prompt, order T C T (verdict `qwen4-c262-10k`, PASS): hybrid 15.89 / 15.64 ms per token (63-64 tok/s, the same as at
32k), stock `--cpu-moe` 36.42 ms per token (27.5 tok/s); prefill of 9.7k tokens 4.7 s against 4.4 s; no disk reads. The larger
context costs the expert cache 11 slots at start (123 against 134 per layer; free VRAM 15,277 against 16,677 MiB) and nothing
measurable in decode (hit rate 89.3%).

Prompt of 250,000 tokens (needle prompt `tools/semantic-qa/gen-needle-prompt.py --target-tokens 250000`, four codes at 25/50/75/95%
depth plus one knowledge item), one request per arm, prefill in the decode request, order T C (verdict `qwen4-c262-250k`, PASS):

| arm | prefill of 250,000 tokens | decode of 200 tokens at 250k | answer |
|---|---|---|---|
| T hybrid | 130.0 s (1,922 tok/s) | 20.6 ms/token (48.5 tok/s) | all four codes and Paris |
| C stock, `--cpu-moe` with `--lm-prefill` | 124.8 s (2,003 tok/s) | 40.3 ms/token (24.8 tok/s) | all four codes and Paris |

Both prefills are layer-major passes of 16,384 tokens (15 full passes and one of 4,240); the pass rate falls from 2,740 tok/s on the
first batch to 1,591 on the last (attention over the growing context). In the hybrid arm every batch's KV commit shrinks the expert
cache, 123 -> 49 slots per layer at the end of the prompt (about 9.4 GiB given to KV and pass buffers). Decode then hits 77.2% (89%
at 10k), with 2.8 ms of GPU wait for the CPU experts and 9.5 ms of attention front per token. Disk reads 0.04 GB per request, system
commit peak 79.8 GB (hybrid) and 73.3 GB (stock) of about 80 GB, available RAM at least 12.9 GB.

Limits: one session per arm at 250k, so the 4% prefill difference between the arms is not separated from session noise. One prompt
type (repetitive filler). KV at the server default (no `-ctk`/`-ctv`, f16); q8_0 KV: next section.

### q8_0 KV cache at 262,144 context (2026-12-05)

Owner request: "Yes use q8." Arm Q = T plus `-ctk q8_0 -ctv q8_0`.

Smoke (verdict `qwen4-q8-smoke`, 10k prompt, 100 tokens): the pass runs, the attention stays on the GPU (attention front 7.1 ms
per token against 7.0 with f16), decode 52.6 tok/s over 100 tokens (not comparable with the 200-token f16 figures; per-token times
match f16 within the spread of the f16 requests).

250,000-token needle prompt, order Q T Q (verdict `qwen4-q8-250k`, PASS, one request per session):

| arm | prefill | decode | expert cache at the end | hit rate | attention front | GPU wait for CPU experts |
|---|---|---|---|---|---|---|
| T f16 KV (this session / previous session) | 130.3 s / 130.0 s | 20.50 / 20.61 ms per token (48.8 / 48.5 tok/s) | 49 slots | 77.2% | 9.5 ms | 2.8 ms |
| Q q8_0 KV (two sessions) | 130.0 s / 131.1 s | 23.45 / 23.20 ms per token (42.6 / 43.1 tok/s) | 63 slots | 79.2% | 12.2 ms | 2.3 ms |

- q8 KV gives the expert cache 14 more slots per layer (about 1.75 GiB) and 2 points of hit rate, which saves 0.5 ms of waiting per
  token, but its attention costs 2.8 ms more per token: decode is 12% slower. Prefill is unchanged.
- At 10k tokens the attention front is the same for both types; the extra q8 cost appears with depth.
- Likely reason (from the kernel selection in `fattn.cu`, not profiled): one-row decode with a quantized KV always takes the vector
  kernel, f16 KV with grouped heads takes the tile / MMA kernel.
- Answers: all four codes and Paris in every run. The q8 runs first repeat the question and then answer; the f16 runs answer directly.
- Recommendation for this model: keep the f16 KV cache at 262k. q8 KV is only worth it if VRAM is needed for something else.

### Exclusive VRAM / RAM experts (the swap) on Qwen4 (2026-12-05)

Owner request: look into the VRAM / RAM exclusive-expert optimisation (`LLAMA_MOE_HYBRID_SWAP`, `docs/plans/expert-swap-plan.md`)
so that this model needs no SSD reads. Same build and flags as above (`-c 32768`, 9.7k-token prompt, 200 greedy tokens, the
decode request prefills, one warm-up and two measured requests per session). S = T plus `LLAMA_MOE_HYBRID_POOL_MIB=20480
LLAMA_MOE_HYBRID_SWAP=1 LLAMA_HYBRID_TRIM_AVAIL_MIB=0`; SV = S with every copy-back and every published slot compared with the
model file. New harness pieces: `swap_ram_arms.py split` (disk reads of a request split at the end of its prefill, from the 1 Hz
counters) and `run --ballast-gib N` (locked RAM held for the session, a smaller-RAM proxy).

Where the RAM goes (counters of `qwen4-swap-sv1`, measured): right after the server is ready, before any request, T's working set
is 36.4 GiB, of which 0.6 GiB private: the whole model file is mapped and resident. With `--lm-prefill` the pass page-locks every
streamed expert bank at start (`register_all_pkg_sources`, 31.9 GiB), so these pages cannot be trimmed. That is also why the
earlier N arm (pin the experts) changed nothing and reported 0.6 ms for 34 GB: the pass had pinned them already. The 23-24 GiB
of "private bytes" is commit charge, not RAM (resident private 0.6-0.9 GiB); it follows the VRAM in use (stock `--cpu-moe` with
less VRAM: 10.3 GiB), a WDDM effect inferred from that correlation, not looked into.

Exactness (SV, verdict `qwen4-swap-sv1`): 5,606 experts copied back and compared with the model file, 0 differ; 5,558 published
slots compared, 0 differ. The swap moves the right bytes on this model.

Speed, disk and RAM, same session (verdict `qwen4-swap-sv1`, order SV S T, no ballast):

| arm | decode ms/token (measured requests) | disk GB in prefill | disk GB in decode | lowest available RAM |
|---|---|---|---|---|
| T today | 15.57, 15.72 | 0.01 | 0.01 | 16.0-16.1 GiB |
| S swap | 43.72, 42.00 | 0.01 | 5.09, 4.76 | 5.7-7.0 GiB |
| SV swap + verify (timing not meaningful) | 70.91, 71.99 | 0.13-0.17 | 11.1, 10.8 | 5.6-6.3 GiB |

- S is worse than T on every axis here: 2.7x slower decode, about 5 GB of SSD reads per request where T reads none, and about
  10 GiB LESS RAM left over. The pool does not replace the mapped experts: the pass keeps all of them page-locked and the pool
  holds a second copy of the experts that are not on the card (11.3-11.4 GiB at the end of the session and still filling).
- The decode reads are the pool loading experts it does not hold (disk read = pool loads to within 0.04 GB): the start-up fill
  drops what it uploads, the pool starts empty, and every cache shrink before a pass (130 -> 109 slots per layer) frees the slots
  without copying them back, so those experts come from the disk again (1.7-2.2 GB at the first tokens after each pass). Host
  serve per token 11.7 ms mean (T 1.4) and the gap between tokens 49.6 ms mean (T 32.3, median 7.1 against 2.1): the host leg
  waits for those reads. Hit rate equal (92.6%); swap put 5.7 ms per token on the copy thread (Laguna 59-65 ms).

Smaller-RAM proxy (verdict `qwen4-crowd-t1`, FAIL: stopped by me): a 30 GiB locked ballast left 23.5 GiB available (a ~32 GB
machine). T did not reach the ready state: after the start-up probe decode (18.7 s) the server logged nothing more, the machine
read the SSD at 3.4-3.5 GB/s for minutes with 0.7-1.0 GB available, and the process could only be ended after the page-locking
returned (session 24 minutes in all). Cause, from the timing and the code, not traced inside the driver: the pass's start-up
page-locking of 31.9 GiB of banks cannot complete in 23.5 GiB.

Conclusions:

- On this machine (61.7 GiB RAM) the model needs no SSD reads as it is, and the swap as built makes it worse.
- On a machine where RAM + VRAM is about the model size, the first blocker is not the decode tier but the prefill pass: it
  page-locks every expert bank at start and copies every bank from the mapping per pass, so it needs RAM for all 31.9 GiB.
- What "no SSD reads with less RAM" needs (design, not built): (1) the pass must not pin the whole bank set: register or copy per
  bank while it is staged; (2) the pass takes the experts the VRAM cache holds card to card (`LLAMA_LM_REUSE_RESIDENT`, exists) and
  reads only the other experts from the host, so the cached experts' host pages are never touched and can be trimmed; (3) a cache
  shrink must move the freed experts to the RAM tier instead of dropping them; (4) the RAM tier must not cost the host leg speed
  (the pool's per-expert acquire and its disk reads are what made S slow; on Laguna the pool alone was 2.4x slower than the file
  cache). With (1) and (2) the file cache itself may already behave as the exclusive RAM tier (the OS trims cold pages of experts
  that sit in VRAM); whether victims and shrunk experts then come back from the SSD is the open measurement.
- Not tested: the pool without swap (P) on this model, longer sessions (the pool was still filling), `-c 262144` with the swap.

### The swap after the code-review fixes (2026-12-06)

A code review of the swap commit (`b9213c7a`) found 11 defects; all were fixed in the working tree that this session ran. The ones
that change the swap's behaviour:

- A cache resize (the shrink before a pass, the regrow, the fallback path, a failed card-to-card copy) now copies every expert that
  leaves the card back into the pool (`swap_keep_old` / `swap_keep`: copy-back into the pinned batch, then `put`) instead of dropping
  it; swap pairs whose copy-backs had already landed are put, not discarded; the settle wait is 30 s with the swap on (was 1 s).
- Victims are reserved in the pool when on_token queues them, and in swap mode the copy thread's batch is released at the end of
  on_token, so the victims are put before the first host request of the next token. A host acquire of a reserved slice waits up to
  20 ms for its put (`LLAMA_MOE_HYBRID_SWAP_RESERVE_MS`), then reads the slice itself (G5: the host thread never waits long on the
  copy thread, which makes CUDA calls).
- The pool's `put` copies and its `compare` reads outside the table mutex (states absent / resident / filling / reserved).

Sessions, same flags as the previous subsection (order SV S, `qwen4-swapkeep-1`, PASS, provenance 1 complete / 0 refused), and a
same-day control: the pre-fix binary side-copied to `build/llama-cuda/bin/swapkeep-ctl/` (llama.dll `a0c31cb96b4a299e`), arm S only
(`qwen4-swapkeep-ctl`, PASS; provenance refused by design: the old binary predates the sources, run with `-AllowUnprovenanced`, so it
is a control, not certified evidence).

| arm | decode ms/token (2 measured requests) | disk GB in decode | prefill of 9.7k tokens | lowest available RAM |
|---|---|---|---|---|
| S fixed (`qwen4-swapkeep-1`) | 31.17, 27.71 | 2.25, 1.42 | 5.7, 5.2 s | 2.9, 1.2 GiB |
| S pre-fix, same day (`qwen4-swapkeep-ctl`) | 42.80, 41.05 | 5.16, 4.73 | 5.0, 4.8 s | 5.7, 4.4 GiB |
| S pre-fix, 2026-12-05 (`qwen4-swap-sv1`) | 43.72, 42.00 | 5.09, 4.76 | 5.1, 4.9 s | 7.0, 5.7 GiB |
| T today's engine, 2026-12-05 (`qwen4-swap-sv1`) | 15.57, 15.72 | 0.01 | 4.7 s | 16.0 GiB |

- Exactness (SV): 8,804 copy-backs compared with the model file (4,941 swap victims + 3,863 resize keeps), 0 differ.
- Engine counters, S fixed against the control: experts kept at resizes 3,162 (0 failed; 1.8 s in all over the session, 0.57 ms per
  expert, which is the +0.3-0.6 s of prefill per request); late victims (routed again before their put) 25 -> 0; discarded pairs 0;
  a host acquire waited for a reserved slice 7 times (14 ms in all), 0 takeovers; copy-thread put time 8.6 s -> 3.7 s; pool reads
  from disk over the session 40.7 -> 30.9 GB.
- The fixes make S 27-33% faster in decode and cut its decode disk reads by 56-70% (same day, same flags, 2 measured requests per
  arm). The remaining decode reads equal the pool's loads (2.21 / 1.43 GB): the pool still fills (13.5 GiB resident of a 20 GiB cap,
  0 evictions), so experts that were never on the card or in the pool come from the disk at their first use.
- S is still 1.8-2.0x slower than T and leaves less RAM (1.2 GiB lowest against 16.0): the pass keeps all 31.9 GiB of banks
  page-locked and the pool holds a second copy of the experts that are not on the card. On this machine T stays the recommendation;
  the swap only makes sense together with design points (1) and (2) above (no whole-bank page-locking, card-to-card reuse in the
  pass), which are not built.
- Not measured: longer sessions (whether the decode reads reach zero once the pool is full), a smaller-RAM machine, more than 2
  measured requests per arm (the decode times of the two arms do not overlap, but the noise floor of this pair is not known).

### Paced bank copies and card-to-card reuse in the layer-major pass (2026-12-07)

Ideas 1 and 2 of `perf-ideas/README.md`, run on the build of `5ae1f491`. Both are existing switches: no code was changed.
"Reuse" = `LLAMA_LM_REUSE_RESIDENT=1`: experts the hybrid cache already holds are copied inside the card instead of over PCIe.
"Pacing" = `LLAMA_LM_COPY_PIECE_MIB` (or `--lm-prefill-copy-piece`), window 2: banks are copied in pieces, so a layer's small input
copy is not queued behind the whole next bank. Pacing is off by default for Qwen models.

Harness `tools/hybrid-tier/pp_flag_arms.py`. Server: `-c 32768 -np 1 -fa on --swa-full --ctx-checkpoints 0 --cache-ram 0
--hybrid-moe -fitt 1024 --lm-prefill --lm-prefill-prearm off`. Fixed token prompts, every request processes the whole prompt, 32
generated tokens, one warm-up and 3 measured requests per length and session, 2 sessions per arm in mirrored order. Rule set before
the runs: faster = pooled median at least 5% below base and both session medians below both of base's.

Cause seen in a per-layer trace (`qwen4-ppflags-smoke`, base): on the 10 attention layers (3, 7, 11, ...) the first piece takes
about 67 ms against about 8 ms elsewhere (with pacing 64: about 20 ms). Separately, the base pass waits for banks to arrive: about
1.7 s per pass at 4k to 16k tokens. That wait (load plus slot wait of the pass line, median) is 1.5 / 0.36 / 0.04 s at 4k / 10k /
16k with pacing 16, 0.04 s at all three with reuse alone, and 0.58 / 0 / 0 s with both. So short prompts are limited by the bytes
over PCIe, which reuse cuts (14.5 of 32.6 GiB per sweep move inside the card, 114 of 256 experts per layer), and long ones by the
stall, which pacing removes.

Prompt time in seconds (pooled median of 6). The first five columns are `qwen4-ppflags-ab`; the last is `qwen4-ppflags-r16`, whose
own base and reuse + 64 arms repeat `qwen4-ppflags-ab` within 1%.

| tokens | base | pacing 64 | pacing 16 | reuse | reuse + 64 | reuse + 16 | reuse + 16 vs base, tok/s |
|---|---|---|---|---|---|---|---|
| 2,000 | 3.23 | 2.93 | 2.98 | 2.28 | 1.95 | 1.96 | +65% |
| 4,000 | 3.58 | 2.94 | 2.97 | 2.57 | 2.12 | 2.03 | +76% |
| 10,000 | 4.73 | 3.33 | 3.21 | 3.70 | 3.08 | 2.88 | +65% |
| 16,000 | 6.02 | 4.49 | 4.30 | 5.03 | 4.47 | 4.21 | +43% |
| 24,000 (2 passes) | 10.28 | 7.51 | 7.30 | 8.28 | 7.04 | 6.56 | +56% |

- Every flag arm is "faster" than base at every length by the rule. Reuse + 16 MiB is the fastest or equal-fastest; against
  reuse + 64 it is 4-8% faster from 4k up with no overlap of session medians.
- Decode speed (31-34 ms/token) and the lowest free VRAM (1.7-1.8 GiB) are the same in all arms.
- Bytes: with the expert cache frozen (`--hybrid-moe-frozen --hybrid-moe-slots 96`, deterministic decode) base, pacing 16, pacing 64,
  reuse and reuse + 64 give identical tokens and identical first-token logprob at 4k and 16k (`qwen4-ppflags-exact`), and base and
  reuse + 16 at 4k, 16k and 24k (`qwen4-ppflags-exact-r16`). With the normal cache the 16k and 24k texts split into more than one
  variant inside the base arm itself (near ties), and every flag-arm request equals one of base's.
- All five verdicts PASS with the provenance gate complete.
- How to use (opt-in, no default changed): `LLAMA_LM_REUSE_RESIDENT=1` plus `--lm-prefill-copy-piece 16`.
- These runs are NOT at the owner's usual settings (q8_0 KV, `-fitt 32`): they used f16 KV and `-fitt 1024`. Not measured there.
- Why the other test flags: `--ctx-checkpoints 0` keeps one pass per prompt (with default checkpoints the `4 + ubatch` tail is a
  second pass, see the rate table above); `--lm-prefill-prearm off` stops the idle preparation from adding work between requests;
  `--cache-ram 0` and `cache_prompt false` make every request process the whole prompt; `--swa-full` does nothing here (the server
  logs that this model does not support it). These are measurement settings, not a recommended command.
- Not tested: `-c` above 32k or less free VRAM (fewer cache slots mean less reuse), `-fitt` other than 1024, default context
  checkpoints and prefill pre-arming, `-np` above 1, other models, another machine.

### Sweep wrap-around, short batches and the expert pool for agentic turns (2026-12-07)

Build: `build/llama-seam` (this tree plus the changes below). Owner settings in every run: `-c 262144 -np 1 -ctk q8_0 -ctv q8_0
--hybrid-moe -fitt 32 --lm-prefill`.

**Built**

1. Feed wrap-around. Inside a pass with several segments the bank feed queues the first layers of the next sweep while the last
   layers compute. Between decodes of one prompt the server announces the next batch (`llama_lm_prefill_expect_more`) and the pass
   keeps its slot window, slab and scheduler, with the next pass's first banks already copying. `LLAMA_LM_WRAP=0` turns both off.
2. Qwen4 with `--hybrid-moe`: a prompt batch below 700 tokens computes its experts on the CPU (new backend setter
   `ggml_backend_cuda_set_op_offload_min_batch`, called through `llama_hybrid_cpu_experts_below`; `GGML_OP_OFFLOAD_MIN_BATCH` wins),
   and the pass takes batches from 700 tokens (was 1,024).
3. Qwen4 default: card reuse on (`LLAMA_LM_REUSE_RESIDENT=0` turns it off) and 16 MiB paced copies (`--lm-prefill-copy-piece 0`
   turns them off).
4. `--lm-prefill-fuse` is refused for Qwen4 at start-up: its pass takes no checkpoints inside it, so every fused batch took the
   ordinary path with no checkpoint (a 10-turn replay took 266 s against 60 s).

**Measured**

- Wrap-around: identical output; gain small. Three 4k batches: 4.996 s against 5.099 s with paced copies (2%), 9.46 against 9.53
  without. Three 4k segments in one pass: 4.94 against 4.98 s. 40k tokens in 16k batches: 11.18 against 11.21 s. A boundary costs
  only the wait for the first bank; every sweep still copies about 20 GB of banks from the host, so small segments stay expensive
  (12k tokens: 2.9 s in one segment, 4.9 s in three).
- Short batches, request wall time in seconds (32 generated tokens, `--ctx-checkpoints 0`, `--lm-prefill-prearm auto`, median of 6):

  | tokens | card copy (old) | experts on CPU | layer-major pass |
  |---|---|---|---|
  | 48 | 1.39 | 0.83 | 2.94 |
  | 128 | 1.64 | 0.98 | 2.48 |
  | 256 | 1.92 | 1.34 | 2.55 |
  | 512 | 2.25 | 1.96 | 2.56 |
  | 900 | 3.93 | 3.14 | 2.57 |

- Exactness, frozen cache (96 slots), prompts of 400 / 4k / 20k / 40k tokens: from 4k up the new defaults, with and without
  `--hybrid-moe-pool`, give the same tokens and first-token logprobs as with card reuse, pacing and CPU experts off (distance
  0.0000). At 400 tokens the CPU
  path differs by CPU-against-GPU rounding (0.11 nats at the first token), which is the path hybrid decode already uses for misses.
- 10-turn agentic replay (`tools/server-fixtures/agentic-A.json`, tool results of 0.5k to 20k tokens, 3 s think time, two sessions
  per arm), total request wall time: old settings (card reuse and 16 MiB paced copies already on, pass from 1,024 tokens, card
  copy below) 61.0 / 60.3 s, new defaults 46.3 / 46.3 s (24% less), new defaults plus
  `--hybrid-moe-pool` 41.0 / 40.8 s (33% less). The 24% is therefore the short-batch change alone. Every turn processed the same prompt tokens in all arms. The pool resizes the
  expert cache by mapping memory instead of reallocating it (the regrow after a pass was ~0.7 s); with
  `LLAMA_MOE_HYBRID_RESIZE_VERIFY=1` 94,040 slot read-backs showed 0 differing banks.
- Not tested: other models, `-np` above 1, long generations (the regrow and the pool matter less there), another machine, the pool
  over hours of use.

### Pool visibility as a range instead of a mask (2026-12-07)

Problem: the QSA indexer took an f16 mask `[n_pool, n_tokens]` that says which 4-token key pools each token may see. `n_pool`
grows with the history (a quarter of it): 17 MB per 2,048-token chunk at the start, 185 MB at 164k tokens. The pass built it on
the CPU once per chunk and every one of the 10 attention layers uploaded it again (about 30 GB per 32k batch at depth). Each row
of it is one contiguous range of visible pools.

Change: `ggml_lightning_indexer` takes either the f16 mask or an i32 `[2, n_tokens]` tensor, per query the first visible key and
one past the last; the three CUDA kernels (`lightning_indexer_mask`) and the CPU op apply it. The Vulkan backend reports the i32
form as unsupported; Metal, SYCL, OpenCL and Hexagon already require f16. A qwen4 pass captures the ranges
(`set_input_kpool` writes them when the tensor is i32). The ordinary path builds the dense mask as before.
`LLAMA_LM_KPOOL_RANGE=0` restores the dense mask in the pass.

Checks: `test-backend-ops -b CUDA0 -o LIGHTNING_INDEXER` 288 of 288 (48 new range cases, CUDA against CPU), host tests 87 of 87.

Measured on build `build/llama-seam` (wrapper verdicts uncertified, no `-Attest`), every comparison A B B A on fresh servers,
settings `-c 262144 -np 1 -ctk q8_0 -ctv q8_0 --hybrid-moe --hybrid-moe-pool -fitt 32 --lm-prefill --lm-prefill-prearm auto
--lm-prefill-ckpt-chunk 24 -b 32768 --lm-prefill-segment 32768`:

| prompt | before | with ranges | output |
|---|---|---|---|
| 198,077 tokens, cold (same binary, dense mask against ranges) | 72.5 / 69.3 s | 55.8 / 55.8 s | 128 tokens and logprobs identical |
| 198,077 tokens, cold (old code against new code) | 69.5 / 70.2 s | 55.9 / 56.2 s | 256 tokens identical |
| 150,000 tokens, cold (old against new) | 47.4 / 48.0 s | 40.1 / 40.1 s | identical |
| then 5 follow-ups of 1,501 new tokens, mean | 2.64 / 2.64 s | 2.51 / 2.51 s | identical |

- 198k, per 32k pass: k-pool input time 145 to 1,394 ms before, 2 to 19 ms with ranges; graph allocation up to 569 ms before, up
  to 178 ms now; the compute time of the last full pass 10.9 s before, 9.7 s now.
- Short follow-up turns gain little (5%): about 1 s of each is waiting for the expert banks to load.
- Decode is unchanged: 53.9 / 53.6 t/s old code, 53.7 / 53.2 t/s new code (back to back, 256 tokens). An earlier session read
  50.6 to 50.9 t/s for the new binary in both mask forms; that was session drift, not the change. The indexer kernel alone at the
  decode shape (65,536 keys, one query) takes 22.2 us old and 22.3 us new.
- Not tested: Vulkan and Metal builds (not compiled), `-np` above 1, another machine. Other models that use the indexer pass the
  f16 mask as before.

## Two GTX 1070, Linux (2026-12-08)

Commit: `d6969522` (fixes), `ef11da39` (start script, check tool, notes).

Owner goal: "make the qwen4 run on the current machine with gtx 1070, this includes the support of the 2 GPUs for parallel
requests". Machine: 2x GTX 1070 8 GiB, i7-4770K, 30 GiB RAM, CUDA 12.8; build `build/llama-qwen4` (`llama-server`, arch 61).
Model `Qwen4-35B-A3B-UD-Q3_K_XL`, 28.75 GiB: expert banks 15.45, PLE table 10.73, the rest 2.6. Harness
`tools/pascal/qwen4_check.py` (results in `build/pascal/qwen4/<label>/`); start script `run-server-qwen4.sh`.

Fixed:

1. `--gpu-instances 2` failed at load: `moe_hybrid: host range registration failed (16139685888 bytes): out of memory`. The PLE
   table is above 4 GiB, so it is read lazily, and any lazy tensor switched the shared mapping off: instance 2 mapped the files
   again and tried to page-lock a second copy of the experts. The mapping is now shared with lazy tensors too
   (`llama-model-loader.cpp`; Linux only, no change without `--gpu-instances`).
2. Two prompts of 100k tokens at once, flags `-c 262144 -np 1 -ctk q8_0 -ctv q8_0 -fa on --hybrid-moe -fitt 32 --lm-prefill
   --gpu-instances 2`, failed with HTTP 500 `Compute error` (label `inst-deep`). A pass kept for the next batch is not checked
   for room again, and the QSA mask grows with the depth. qwen4exp no longer keeps pass resources between batches (their gain on
   this model was 0.3-2%, above). For every model: the KV rows of this and the next batch are now committed before the expert
   cache is held for card-to-card copies (the commit could not shrink the cache), and a failed commit drops the keep.

Script flags = recipe R7 without the vision file: `-fitt 16`, `--hybrid-moe-prefill-ubatch 0`, `--lm-prefill-free-sched`,
`-b 32768 --lm-prefill-segment 16384`, `--lm-prefill-prearm always`, `--lm-prefill-ckpt-chunk 24` and the rest as written there.

| check | result |
|---|---|
| one card, `--cpu-moe`, 2k prompt | answers right; prefill 177-187 tok/s, decode about 14.5 tok/s |
| the same, ordinary against `--lm-prefill`, chunk 512, `--ctx-checkpoints 0` | top-1 equal, first token within 0.038 nats, 24 tokens equal, needle right; prefill 583-604 against 177-187 tok/s |
| `test-backend-ops` on CUDA0: indexer, top-k, DeltaNet, hyper-connection and this file's matmul types | all pass (1,205 cases) |
| two cards, script flags: chat, two four-turn conversations at once (12k first prompt, last question edited) | all answers right; every later turn reused its cache (`turns-final`) |
| two cards, script flags, two 101k prompts at once | both right; 202 and 220 tok/s, 502 s (`r7-deep-final`) |
| two cards, the default flags of fix 2, the same prompts | both right; 153 tok/s (`inst-deep-fix2`) |
| `run-server-qwen4.sh` with `GPUS=0,1` and `GPUS=0` | two / one instance, chat answers right, no error lines |
| Apex-35B Q5_K_M, pass keep on against `LLAMA_LM_WRAP=0`, frozen cache | 7 keeps; 24 tokens and logprobs bit-identical, needle right |
| the four R7 environment switches (`LLAMA_FATTN_*`, `LLAMA_CUDA_INPUT_BATCH`), warm cache | no effect: bit-identical output, speeds within 1%; not set in the script |

Memory with the script flags: 7.8 GiB of each card at most, server resident set about 25 GiB (mostly the mapped model, under
2.7 GiB private), 25 GiB of RAM still counted available.

### Long prompts (2026-12-08)

Before: the 32k batches of a 101k prompt ran at 439, 225 and 151 tok/s; past about 131k the pass did not fit and the batch took
the ordinary path (243k prompt: 146 tok/s, 28 batches declined); with the 2,048-token chunk a follow-up at 177k failed with
HTTP 500 `failed to allocate compute pp buffers`.

Changes:

1. `LLAMA_FATTN_PASCAL_SPARSE=1` (the script sets it; off by default). QSA keeps 2,048 keys per token, but the CUDA code read
   them that way only from Turing on. Without tensor cores the tile kernel (prompt batches) and the packed decode kernel now
   read the selected keys instead of scanning the history (`ggml-cuda/fattn*.cu*`).
   Correction (2026-12-14): "from Turing on" holds for an f16 cache only (the sparse MMA kernel). A q8_0 cache sends one-token decode to
   the packed GQA8 kernel, which scanned the whole cache on every card until `LLAMA_FATTN_DECODE_SPARSE` (default on, Volta and newer;
   +14% / +26% decode at 100k / 200k on the RTX 5090 Laptop, `docs/plans/perf-ideas/qwen4-5090-prefill-decode-brief.md`).
2. The HTTP 500: a refused pass grew the expert cache back at once, into the memory the context's compute buffers had just
   given up for the attempt, and their reservation then failed. The cache now grows back at the first small decode
   (`llama-hybrid-api.cpp`; every model with `--hybrid-moe --lm-prefill`).
3. qwen4exp sizes a pass from the history length: the QSA mask, the indexer scores and the f16 copy of one layer's K/V grow
   with it. A pass that does not fit is retried smaller: slab segment 8192 first (the slab is 1 GiB at 16,384 tokens), then
   chunks of 1024, 512 and 256 (`llama-lm-prefill.cpp`).
4. The script passes `--fattn-head-tile` (half the f16 copy; 621 and 592 tok/s for the first two 32k batches against 616 and
   567 without). One pass slot instead of two is about 8% slower, so it keeps two.

| check (script flags) | before | after |
|---|---|---|
| 100k prompt, one card | 220 tok/s | 554 and 560 tok/s (two runs, item 1 only) |
| two 101k prompts at once, two cards | 202 and 220 tok/s | 565 and 559 tok/s (item 1 only) |
| 236k prompt, one card | 146 tok/s (243k) | 464 tok/s; 32k batches at 618, 565, 535, 507, 450, 382, 362 |
| turns of 1.9k-10.9k new tokens at 236k-254k | past 237k: 75-79 tok/s (items 1-4 without chunks of 256) | 252-284 tok/s, 7-38 s a turn, answers right (`follow228-fix2`) |
| `test-backend-ops`, sparse FLASH_ATTN_EXT cases: gather off / on, packed decode kernel off, head tile | | 66/66 each |
| gather on against off, probes of 2k-36k | | differences of the size of a 1e-6 epsilon change; 1,120 attention calls, none selects more than the capacity |
| two agent sessions at once on two cards, to 245k and 248k, 25 min (`agent2-fix`) | | 91 turns, all 14 recall turns list every code word, no error lines; GPU 7.8 GiB each, server RSS 27.3 GiB (5.4 private) |

The narrower chunks are a different batch shape, as the ordinary path they replace is (`-ub 512`); their outputs were checked
by the code-word answers only. In the agent sessions two passes took 20 and 31 MiB more than estimated (the margin is 176 MiB;
the next estimates add the excess).

| agent sessions, median by depth | 0-100k | 100k-200k | 200k-248k |
|---|---|---|---|
| prompt, turns of 2,000+ new tokens (tok/s) | 437 | 367 | 292 |
| prompt time, turns under 1,100 new tokens (s) | 6.6 | 6.9 | 4.8 |
| decode (tok/s) | 23.4 | 16.9 | 14.8 |

Still slow:

- Small turns (next section; the flags there came after this run).
- Decode falls with depth (table). Not investigated.

Observed:

- With the default flags, `hybrid-moe: prefill window: reserving -ub 2048 failed` appears as an error line at depth; the window
  switches itself off and the request goes on. The script turns the window off.
- The first requests after a cold start are slower (the model is read from disk): 550 against 745 tok/s on a 3.6k prompt.

Not tested: vision, MTP, `--hybrid-moe-pool`, hours of use, host ctest, memcheck.

### Short turns, two cards (2026-12-08)

A turn is read in up to four batches: the previous reply, the new text, and two tail batches behind the context checkpoints
(24 and 4 tokens before). The ordinary path took 1.25-1.7 s for 75-130 tokens and 5-6 s for 800-900; a pass takes about 2.5 s
whatever its size (it copies all 40 expert banks); the 24-token batch 0.75-1.3 s.

Test `small:2`: two histories, turns of 150-900 new tokens of tool output at 20k and 150k, one session and then both at once,
24 turns. Prompt time summed over the turns, against the earlier script flags in the same sweep:

| setting | prompt time | note |
|---|---|---|
| `--lm-prefill-min 700`; `256` | 0.94x; 0.90x | helps only batches above the value |
| `GGML_OP_OFFLOAD_MIN_BATCH=700` (experts on the CPU, the one-card default); with min 700 | 1.82x; 1.54x | four cores for two instances |
| `--lm-prefill-prearm off` | 0.96x | an unused preparation costs a 0.5 s reload of the expert cache |
| second sweep: min 400, prearm auto | 0.89x | |
| second sweep: min 400, prearm auto, `--lm-prefill-ckpt-chunk 4` | 0.75x | 0.2-3.7 s less per turn, median 1.2 s |

The script now passes the last row's flags with two cards (`--lm-prefill-min 400 --lm-prefill-prearm auto
--lm-prefill-ckpt-chunk 4`). One card keeps the earlier flags: not measured there.

Check with two agent sessions to 70k, thinking on, new flags and old in one run each (`final-new`, `final-current`):

| | old | new |
|---|---|---|
| turns that re-read more than the previous reply | 0 of 27 | 0 of 27 |
| prompt time, 8 turns under 1,100 new tokens | 54.2 s | 38.9 s |
| prompt time, 14 turns over 3,600 | 281 s | 283 s |
| decode (different replies) | 23.7 tok/s | 24.6 tok/s |
| recall turns with every code word | 4 of 4 | 4 of 4 |

Limit of the 4-token tail: a client that changes the 9th to 28th token from the end of the previous prompt would make the
server re-read the last message. Not seen in these flows.

Answers in `small:2`: the model often copies the test's fixed replies instead of giving the code word, also from an empty cache
with the pass and the new attention code off, so the test now asks for the word after each depth with the answer started.
Nine turns, cached against from an empty cache, idle preparation on and off: the texts split only at near-ties (the cached
token 0.01-0.66 nats behind). One first-token difference of 2.8 nats (preparation on) did not come back in a rerun (0.003).

Next lever, not built: one batch per turn (`--lm-prefill-fuse`) is refused for qwen4exp because its pass takes no context
checkpoints inside it. It would remove the reply batch and the tail batches; expected 0.5-1.5 s a turn.

### Setup wizard and a vision check (2026-12-08)

`setup.sh` / `setup.ps1` list Qwen4 with UD-Q4_K_M, UD-Q4_K_XL and UD-IQ4_XS (`docs/setup-wizard-sdd.md` D36). None of the three
was run: their tensor types, read from the file headers, are all ones this engine already runs (K-quants, IQ4_XS, IQ4_NL), and
the second file is the same in all three. The 8 GiB row is `run-server-qwen4.sh`'s command.

Vision, once, on UD-Q3_K_XL with the two-card flags plus `--mmproj mmproj-BF16.gguf --mmproj-on-demand`: a newspaper photo's
headline and year read correctly, the headline again on top of a 24k-token history, text requests before and after, no error
lines. The wizard's generated script (vision on) started, and answered one request and two at once. Not tested: several images,
long image sessions, Windows.
