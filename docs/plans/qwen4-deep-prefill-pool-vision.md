# Qwen4 on 2 x GTX 1070: deep prefill, expert pool, vision on demand

Owner goal (2026-12-08, `/goal`): "optimize the vision loading unloading on demand, add support for the pool by keeping the only needed 512 experts for the
2 layers, experiment with bf16 for the slab as well maybe we can manage a full 200k prompt prefill without shrinking segments?" Owner message: "gpu is free for
testing".

Machine: 2 x GTX 1070 8 GiB, i7-4770K, 30 GiB RAM, CUDA 12.8, Linux. Model: `Qwen4-35B-A3B-UD-Q4_K_M` (two files, mixed expert formats) and `mmproj-BF16.gguf`.
Settings: the wizard's `run-server.sh` of 2026-12-08 (`-c 262144 -ctk q8_0 -ctv q8_0`, `-b 32768`, `--lm-prefill-ubatch 2048 --lm-prefill-segment 16384`,
`--gpu-instances 2`, `--mmproj-on-demand`). Baseline binary: a copy of the owner's wizard build (`build/baseline-bin`, engine tree equal to HEAD `882cda71`).
Working build: `build/llama-qwen4`.

## Acceptance bar (written before the first GPU run)

| ID | Criterion | How it is measured |
|---|---|---|
| C1 | A 200,000-token prompt is read on one card with every batch at chunk 2,048 and slab segment 16,384: no `trying chunks` line, no declined pass, needle answered | server log of one request; the same prompt on the baseline for comparison |
| C2 | The attention memory change keeps the answers: with query groups forced (256) and without, every planted code word is returned and the negative control fails (changed by Q2) | `needles` test |
| C3 | bf16 slab: every planted code word returned, at 40k and at 200k; no numeric equivalence claim (changed by Q2) | `needles` test |
| P1 | `--hybrid-moe-pool` is accepted with `--gpu-instances 2`, both cards answer, and during a pass the card holds no expert memory beyond the two-layer window and the pool's fixed overhead (reported) | server log, memory lines |
| P2 | With the pool on, the same code words are returned (changed by Q2) | `needles` test |
| V1 | An image request works on a conversation deeper than 220,000 tokens (baseline: expected to wait forever) | server log, answer |
| V2 | An image request at shallow depth costs less time around the encode (room, load, unload, cache refill) than the baseline | `vod: window` line and cache resize lines, both binaries |
| V3 | Image answers stay correct; two images in one request are processed in one load | test prompts |
| R1 | Default behaviour unchanged when the new options are off; wizard tests and host tests that passed before still pass | test runs |

Stricter reading chosen: "without shrinking segments" is taken as segment AND chunk unchanged. Speed is reported, not a pass/fail bar.

## Analysis before changes (from the code and the owner's server log, 2026-12-08)

Memory a pass needs on this file (matches the log's figures to 1 MiB):
`1,124 MiB (two slots) + slab + 48 MiB + 0.135 MiB x chunk + depth x (3 x chunk + 1,024 B) + new tokens x 10,880 B + 64 MiB`, plus a 176 MiB margin.
At 200k with chunk 2,048: the depth term is 1,369 MiB and the f32 slab 1,024 MiB. The request is about 1.5 GiB over what is free.

Consequences:

1. bf16 slab saves 512 MiB. Not enough alone.
2. The depth term is the QSA score table (`chunk` B per history token), the selection mask (`2 x chunk` B) and an f16 copy of one K/V head (1,024 B). The first
   two are per query token, and each query token's selection and attention are independent of the others, so attention can run on groups of query tokens
   inside a 2,048-token chunk. The expert layers keep the full chunk.
3. The expert cache floor during a pass is 2 slots per layer (225 MiB). A pass does not read it.
4. For a mixed-format file the pool has no prefill window of its own (`unified-expert-pool-plan.md` T-POOL-04): the two slot buffers hold the same 512 experts a
   pool window would.

## Decisions

| ID | Decision | Reason | Reversible |
|---|---|---|---|
| Q1 | No commit or push until the owner asks | the `/goal` command does not say autonomous mode | yes |
| Q2 | Output is judged semantically (planted code words returned, plus a negative control that must fail), not by equal logprobs. C2, C3 and P2 changed before their runs | owner, 2026-12-08: "use semantic comparison, i do not need it to be bit identical" | yes |
| Q3 | When a pass does not fit, the attention takes the chunk's query tokens in groups of 1,024 / 512 / 256 before the segment or the chunk is made smaller; no group when the whole chunk fits | analysis point 2: the score table and mask are per query token | yes (code only) |
| Q4 | With `--hybrid-moe-prefill-free-all` a pass releases the expert cache completely (was: 2 slots per layer, 225 MiB); it grows back at the first small decode | a pass does not read the cache | yes (code only) |
| Q5 | A vision encode borrows the context's compute buffers first, then shrinks the cache by what is still missing, and releases it only as a last resort (was: shrunk like a pass, to nothing with free-all) | owner's log: reserving the buffers again about 50 ms, re-uploading a cache row about 11 ms | yes (code only) |
| Q6 | `--hybrid-moe-pool` is no longer refused with `--gpu-instances` | the refusal was V1 scope, and the pool state is per card; to be shown by P1/P2 | yes (code only) |
| Q7 | A pass shrink keeps experts that are on the card and uploads nothing; without free-all a pass releases the whole cache when the floor of 2 slots is not enough | a pass copies the survivors from the card; no depth is lost by keeping the cache | yes (code only) |
| Q8 | The refill after a temporary shrink keeps the survivors (default; `LLAMA_MOE_HYBRID_REGROW_KEEP=0` restores) | image refill uploaded 940 experts for 200 new slots | yes |
| Q9 | A released pool unmaps its zero blocks too | nothing can read them then; 144 MiB back | yes (code only) |
| Q10 | Start scripts and wizard keep free-all and do not set the background refill | gains are 1.6-2.5%; the owner decides | yes |

## Pool study (owner, 2026-12-08)

Owner: "continue drilling down on the pool implementation and how it works, it should be better than the layer slots in theory,
work until you prove and know why it is not better, i do not want a bad implementation or not proper usage to be the reason".

Two designs of the expert memory:

- Slots: per-layer decode cache buffers, plus two window buffers that hold one layer's 256 experts each during a pass.
- Pool (`--hybrid-moe-pool`): all expert memory as units in reserved address ranges, grown and shrunk by mapping.

Where the pool could win, from the code:

1. Fewer host copies in a pass: experts on the card are copied card to card. Both designs do this already
   (`LLAMA_LM_REUSE_RESIDENT`, on for Qwen4), and only if the cache survives the pass. `--hybrid-moe-prefill-free-all`
   (in the start script) releases it, so neither reuses anything today.
2. A smaller window: not possible in a layer-major pass. Every chunk reads all experts of layer L, and a second bank keeps
   copy and compute overlapped. Both designs hold 512 experts.
3. Cheaper cache resizes around a pass: map and unmap against allocate, copy and free.
4. One shape class only: the window is part of the pool, and the two banks it holds at the end can stay as cache. That
   saves at most those two layers' share of the refill (about 5% of it at 44 slots). Q4_K_M has three classes, so no pool
   window.

Gaps found and fixed before the runs:

- The engine aborted for `--hybrid-moe-pool` with `--gpu-instances` (only the server's refusal had been removed). The pool
  buffers and every engine call are per device and per thread.
- A cache shrink for a pass uploaded better-ranked experts from the host first (seen: 768 uploads in a 41 to 37 slot
  shrink for vision). Pass shrinks now keep what is on the card.
- Without free-all a pass could not shrink below 2 slots per layer. It now releases the whole cache as a last resort, so
  leaving free-all out costs no depth.

Bar, written before the pool runs. Arms: slots and pool, each with and without free-all, single card, owner flags, UD-Q4_K_M.

| ID | Measure | "Pool better" means |
|---|---|---|
| PO1 | cold prompts of 1k, 2k, 4k, 8k, 32k tokens, request wall, 2 reps | at least 5% faster than slots at some length in both reps, and not 5% slower at any |
| PO2 | 8-turn agent-like conversation, total request wall | at least 5% lower |
| PO3 | free memory the pool keeps from the cache or the pass (fixed overhead), and the 200k fit of C1 | no less memory than slots |
| PO4 | ceiling (nsys): time in a pass with a host copy running and no kernel | reported; no expert scheme can save more than this |

"Faster" needs both reps. A negative result is recorded with the ceiling that explains it.

## Results

Harness: `tools/pascal/qwen4_check.py` (new test `needles:N`: three code words at 5%, 50% and 90% of the prompt and a word that is never stated; logs in
`build/pascal/qwen4/<label>/`). One card, the owner's flags, UD-Q4_K_M.

### Defect found and fixed during the runs

With the cache released (Q4), a pass that gave the context's compute buffers back and then reserved them again aborted:
`moe_hybrid: engine of this backend was created for another model or slot count` (single instance only: the check compared 0 slots with the configured count).
Labels `s200-new` and `s200-bf16` died this way. Fixed in `moe_hybrid_get`; the reruns are `s193-*`.

### C1-C3: 200k prompt

| | owner's build (`s200-base`) | new, f32 slab (`s193-new`) | new, bf16 slab (`s193-bf16`) |
|---|---|---|---|
| prompt tokens | 211,448 | 200,119 | 200,119 |
| code words returned | 3 of 3 | 3 of 3 | 3 of 3 |
| batches that kept chunk 2,048 and segment 16,384 | first 2 of 7 | 5 of 7 (two used segment 8,192) | 7 of 7 |
| first six 32k batches (same positions in all three), seconds | 444.5 | 402.1 | 397.8 |
| tokens/s per 32k batch | 587, 500, 472, 429, 379, 361 | 561, 537, 510, 483, 460, 413 | 588, 542, 512, 485, 460, 416 |
| whole prompt, tokens/s | 421 | 484 | 490 |
| smallest chunk / segment used | 256 / 4,096 | 2,048 / 8,192 | 2,048 / 16,384 |

- C1 met with the bf16 slab only. The deepest full batch (163,853 to 196,621) fit with 256 query tokens per attention group and 7 MiB to spare above the 176 MiB margin.
- The whole-prompt figures of the owner's build are for a longer prompt; compare the "first six batches" row.
- bf16 is about 1% faster than f32 here: the shorter segments of the f32 run cost one more bank sweep in two batches, which mostly overlaps with compute.
- C2: groups forced to 256 at 40k returned 3 of 3 words (541 t/s against 563 without, one run each); the natural groups of 1,024, 512 and 256 at 200k returned all words.
- C3: bf16 returned all words at 40k and at 200k. No numeric equivalence was measured or is claimed.
- Not covered: a prompt deeper than 200k keeps the old ladder (segment, then chunk, get smaller).

### V1, V3: images on a deep conversation

`image:228000` (history of 235,909 tokens with a planted code word, then one image, then two images, then a text turn),
mmproj BF16, on demand, one card.

| | owner's build (`v228-base`) | new (`v228-new`) |
|---|---|---|
| history prompt | 673.6 s, 21 smaller retries | 552.9 s, 9 smaller retries |
| one image | hung: waited 954 s for 1,237 MiB that never came free, killed | 10.4 s, answer names the headline |
| two images in one request | not reached | 10.5 s, one projector load, answer correct |
| code word after the images | not reached | returned |

- V1 met, V3 met.
- Owner's build: the vision request cannot take memory from a released or shrunk expert cache there, so it waits forever.
- Around the encode on `v228-new`: room and unpark 207-222 ms, encode 403 ms (one image) / 779 ms (two), park 75 ms.
  The image embeddings themselves take about 3.7 s per 300 tokens on the ordinary path (the Qwen4 pass refuses
  embedding batches).

### V2: images on a shallow conversation

`image:20000`, one card. Time around the encode: room and unpark, park, and the expert cache refill (the encode itself,
about 400 ms per image, is the same in all builds).

| | owner's build (`v20-base`) | keep-only shrink (`v20-new2`) | and keep on refill (`v20-new3`, `v20-new4`) |
|---|---|---|---|
| one image | 728 ms | 759 ms | 571 and 563 ms |
| two images in one request | 749 ms | 604 ms | 588 and 577 ms |
| experts uploaded by the refill (one, two images) | 1,560, 1,560 | 940, 288 | 200, 160 |

- V2 met: 22-23% less than the owner's build (one run of that build).
- Reading an image into the model takes 3.5-4.7 s per 300 image tokens in every build; that spread is run to run.

### P1, P2: pool with two cards

`needles:40000` and two requests at once, one run each. Both cards answered, all code words returned in both arms, 6
passes and no smaller retry. Parallel requests: 567 and 542 t/s without the pool, 569 and 559 t/s with it (wall 73.9 and
71.9 s). The engine's refusal of `--hybrid-moe-pool` with `--gpu-instances` had to be removed too (Q6).

### bf16 slab on the other 8 GiB profile model

Apex-35B Q5_K_M: 40k with the f32 slab 3 of 3 words at 419 t/s, with bf16 3 of 3 at 410 t/s; bf16 at 200,108 tokens
3 of 3 at 131 t/s with no smaller retry. Single runs.

### A finding that biased several timings: the per-layer embedding table is read from disk

Qwen4 looks up rows of a 10.7 GiB table (`per_layer_token_embd`, the whole second file) at positions hashed from
neighbouring tokens. The model is 32.8 GiB, the machine has 30 GiB of RAM and a SATA SSD, so parts of the table drop out
of the file cache. The pass then waits in its "inputs" step: 6.8 s of a 63 s, 32k-token pass against 0.3 s when cached
(`LLAMA_LM_INPUT_PROF=1`, `in40-slots1` against `in40-pool1`, `-slots2`, `-pool2`). This is what made the 200k pool run
(`s193-pool`) look slower than slots; without the "inputs" time the pool is 0.1 to 1.7% slower over its six 32k batches. Not changed here. A background reader for such a table existed for DeepSeek V4.1 only;
for Qwen4 it was built since: `qwen4-ple-readahead.md`.

### Pool study: result

The pool is not meaningfully faster than the slot buffers here: equal at the same settings, 0.5% ahead in its best
setup. PO1 and PO2 not met. PO3 met after the fixes (the released pool maps nothing; 200k keeps full chunk and segment).

Final rounds: `tools/pascal/pool_ab.py --warm-all`, two runs per arm in mirrored order, one card, 12 measured requests per
run (1k and 4k cold prompts twice, an 8k start and 6 turns of 600 to 3,000 new tokens), 128 generated tokens each. Sums in
seconds, mean of the two runs; the runs agree within 0.5%. "bg" = `LLAMA_MOE_HYBRID_REGROW_ASYNC=1`; "keep" = without
`--hybrid-moe-prefill-free-all`, with `--lm-prefill-prearm off`.

| arm | prompt | generation | both | against today |
|---|---|---|---|---|
| A slots, free-all (today) | 54.8 | 48.8 | 103.6 | |
| B slots, free-all, bg | 52.9 | 49.1 | 102.0 | -1.6% |
| C pool, free-all, bg | 52.9 | 49.4 | 102.3 | -1.3% |
| D slots, keep, bg | 52.0 | 49.1 | 101.1 | -2.5% |
| E pool, keep, bg, 16 MiB pieces | 51.0 | 49.6 | 100.6 | -2.9% |
| F pool, keep, bg, 2 MiB pieces | 51.6 | 49.0 | 100.6 | -2.9% |

Why the pool cannot do much better on this card:

1. A pass reads all 256 experts of a layer. Both designs hold the same two-layer window (512 experts) and copy the banks
   from the host over PCIe 3.0 x8 (about 6 GB/s). In a request with 600-1,000 new tokens that copy runs with the GPU idle
   for 2.4-2.6 s of 4.8-5.1 s (nsys); at 1.5-4k tokens 0.65-0.8 s of 7 s, at 32k 1.0 s of 57 s (PO4).
2. The only bytes that can be saved are experts already on the card, and both designs copy those card to card. With the
   cache kept, a short pass reuses 800-880 experts (1.5-1.6 GiB) and still copies about 17 GiB from the host. 8 GiB of
   card memory leaves no room for more during a pass.
3. Cache resizes are cheaper with the pool (shrink 56 ms against 100 ms, background refill call 36 against 90 ms), but
   with 16 MiB pieces it holds 2 slots per layer less, so generation is about 1% slower. With 2 MiB pieces it holds 1 more.
4. A pool window could stay on as cache after a pass, but only for a one-shape-class file (Q4_K_M has three), and that
   would save at most two layers of the refill.
5. Copying only the experts a chunk uses does not depend on the design and does not pay. A chunk of 600 / 1,000 / 2,048
   tokens uses 71 / 77 / 86% of a layer's experts (`tools/pascal/pool_routes.py`), known only after that layer's router,
   so the copy could no longer overlap the compute (estimate: about 120 ms per layer at 1k tokens against 90 today). A
   guess from the last 3,000 tokens would copy 89-91% and still fetch 1-1.5% late. Not built.

Gaps closed so that the result is not due to the implementation or its use:

- engine abort for the pool with two cards; a pass shrink uploading experts; no full release without free-all;
- a released pool kept its zero blocks mapped (144 MiB), now unmapped and re-mapped on the next growth;
- the refill after a temporary shrink replaced experts already on the card by rank; it now keeps them
  (`LLAMA_MOE_HYBRID_REGROW_KEEP=0` restores);
- the background refill the pass path asks for was ignored without `LLAMA_MOE_HYBRID_REGROW_ASYNC=1`;
- usage: reuse needs the cache to survive (no free-all, no idle preparation, which shrinks the cache for 16,384 tokens
  whatever the next turn is); the pool's default 16 MiB pieces cost 2 slots.

200k with the cache kept (no free-all, no idle preparation, bg), `needles:193000`: slots and pool (2 MiB pieces) both
returned 3 of 3 words with 7 of 7 batches at full chunk and segment and no smaller retry; slots released the whole cache
once (the new last resort). Pass time without the table disk waits: 401.7 s slots, 404.6 s pool.

### R1: regression checks

- Hybrid options off, committed build against the new one: identical 64 generated tokens on three prompts (600 and 3,000
  tokens), same speed (`stock-base`, `stock-new`).
- GPU tests `test-moe-hybrid-pool` and `test-moe-hybrid-dup-ids`: pass.
- Host tests: 19 of 21 pass. `test-expert-pool` (expects a decommitted page to fault; Linux gives a zero page) and
  `test-moe-lean-expert` (ggml context too small in the test) fail; they compile no changed file.
- Wizard tests: 8 of 9 scripts pass; `test-d22.sh` fails the same 9 checks on the committed `setup.sh`.
- Not run: the PowerShell tests (no Windows here).

## Open, for the owner

- No commit yet (Q1).
- Optional settings for this box, not applied to any script: `LLAMA_MOE_HYBRID_REGROW_ASYNC=1` (-1.6% on short turns);
  also dropping `--hybrid-moe-prefill-free-all` and setting `--lm-prefill-prearm off` (-2.5% in total).
- A background reader for the per-layer embedding table would remove its disk waits (up to 6.8 s per 32k new tokens).
