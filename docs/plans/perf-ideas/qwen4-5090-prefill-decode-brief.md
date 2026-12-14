# Qwen4-35B-A3B on the RTX 5090 Laptop: where prefill and decode time goes, and what to build next

Research brief, 2026-12-14. Evidence for later implementation; no production code changed. The agent wrote, measured and accepted
this on its own under the owner's `/goal` instruction (not owner approval). Raw evidence: `build/perf-research-qwen4-2026-12-14/`
(git-ignored; copied from the session scratchpad, SQLite exports left out).

**Bottom line.** Four ideas survived a test that could have killed them; three have end-to-end measurements behind them.

| # | Phase | Idea | Measured / bounded gain | Effort | Confidence |
|---|---|---|---|---|---|
| 1 | Decode (deep context) | Let q8_0-KV decode attention read only the ~2,052 keys QSA selected (the code exists; it is enabled only on Pascal) | **+12% tok/s at 100k, +24% at 200k** (measured end to end, A B B A); **built 2026-12-14, default on (owner decision); `LLAMA_FATTN_DECODE_SPARSE=0` opts out** | tiny | high |
| 2 | Prefill (agentic turns) | Send 256-699-token prompt batches through the layer-major pass on Q4 instead of CPU experts (the 700 threshold was tuned on Q8) | **-26% to -34% wall** on two multi-turn agent replays (one run per arm, so a lead) | config / default | medium-high |
| 3 | Decode (deep context) | Remove QSA selection overhead: the indexer reads pooled keys in place (no f32 gather of every pool) and attention gets an index list directly (no one-block mask scan) | bound: **1.53 ms of 10.46 ms per token at 200k** (measured kernel time to be removed) | medium | medium-high (bound), medium (how much is realised) |
| 4 | Prefill (agentic turns) | Stop shrinking and regrowing the expert cache around every small pass | bound: **0.76 s per small turn**, 42% of what is left after #2 | medium | medium |

Not short-listed: MTP self-speculation (slower as it stands, and refused with `--lm-prefill`), GPU-side sampling (`--backend-sampling`,
halves prefill), plus five more under "Rejected ideas". One open lead, with too little evidence to rank: the ~1.0 ms host gap
between decode tokens.

---

## 1. Baseline

**Placeholders filled by assumption** (the request left `[MODEL]`, `[ENGINE]` and `[HARDWARE]` open; these are the targets this
repository works on):

- **Model.** Qwen4-35B-A3B (`qwen4exp`), **UD-Q4_K_XL** (the owner's benchmark quant; 20.44 GiB of routed experts, Q4_K / Q5_K / Q6_K;
  1.88 GiB of non-expert weights, mostly Q8_0; output head 0.39 GiB Q6_K). Its architecture as it matters here: 40 layers = 30 Gated
  DeltaNet (a recurrent kind of attention) + 10 full-attention layers with **QSA** sparse attention (an indexer scores pooled blocks of 4
  keys and attention keeps 512 blocks = 2,048 keys + the tail); 256 experts, 8 used; GQA 8 (16 query heads, 2 KV heads, head size 256);
  4-stream hyper-connections; per-layer embeddings (PLE) read from a 10.7 GiB host table; an MTP head (layer 40, 566 MiB).
- **Engine.** This repository's llama.cpp fork, commit `996eacb2` (vendored tree last changed in `e59c94ea`, 2026-12-09).
  `llama-server` with the owner's recipe R11: `-c 262144 -np 1 -ctk q8_0 -ctv q8_0 --hybrid-moe -fitt 32 --lm-prefill`.
  `--hybrid-moe` keeps the expert banks in host RAM, caches the most-used experts in VRAM (227 of 256 per layer here) and computes misses
  on the CPU. `--lm-prefill` runs big prompt batches layer by layer: each layer's experts are copied to the card once per batch.
- **Hardware.** RTX 5090 Laptop GPU (GB203, 82 SMs, 24,463 MiB, ~896 GB/s), driver 621.01, PCIe Gen4 x8 (~14 GB/s); 61.7 GiB RAM,
  AMD Ryzen 9 9955HX (16 cores / 32 threads); Windows 11 Pro 26300; CUDA 13.2, VS 18 2026. On mains power for every timing (checked).
- **Workloads.** (a) Owner benchmark: a single cold prompt of 0.36k-198k tokens + decode. (b) Owner use case (memory): a **multi-turn
  coding agent**: each turn appends 0.3k-20k tokens of tool output to a growing context and generates tens to hundreds of tokens.
  Replayed with the repository's harness `tools/server_mt.py` on fixtures `agentic-A` (turns of 0.5k-20k new tokens, context to 51k)
  and `agentic-S` (turns of 0.3k-0.9k new tokens).
- **Metrics.** Prefill: tokens/s and request wall time per turn (time to first token). Decode: ms/token (inter-token latency), from
  the server's `predicted_per_second` and from the hybrid engine's per-token timeline (`LLAMA_MOE_HYBRID_LOG`, steady state = single-token
  steps after the first 3 of a request). Quality: teacher-forced logprob comparison (`tools/dsv4-probe/tf_decode_compare.py`).

**Owner benchmark (docs/benchmarks/qwen4-benchmark-llm.txt, Q4_K_XL, this build):**

| prompt tokens | prefill | decode |
|---:|---:|---:|
| 360 (cold) | 66.7 t/s | 115.9 t/s (8.63 ms) |
| 20,746 | 2,229 t/s | 111.9 t/s |
| 51,886 | 3,731 t/s | 107.1 t/s |
| 99,861 | 3,769 t/s | 96.4 t/s (10.38 ms) |
| 197,729 | 3,479 t/s | 78.1 t/s (12.80 ms) |

**Where the time goes (measured this session).**

*Decode, short context* (nsys, 5.5k-token code prompt, greedy, 64 tokens): **8.66 ms/token**. GPU busy 7.09 ms, of which the
quantized matrix-vector kernels (`mul_mat_vec_q`) 4.69 ms; reading ~3.0 GB of weights per token in 4.69 ms is ~650 GB/s, ~72% of
peak. Activation quantization 0.68 ms (453 launches, one per matrix-vector product); element-wise, norm and hyper-connection ops
1.29 ms; hybrid publish/wait kernels 0.39 ms; attention 0.17 ms. 2,521 kernels per token in 11 CUDA-graph launches. **GPU idle
1.63 ms, of which 1.06 ms is one block between the logits copy and the next token's first kernel** (host side, see section 4).

*Decode, deep context.* Steady-state ms/token (timeline medians, two servers per arm) grows 8.2 → 10.6 → 12.9 from 5.5k to 100k
to 200k tokens. The growth is the non-expert GPU front ("attn": 4.6 → 6.8 → 8.9 ms); expert work and host misses stay flat (hit rate
98-99%). Of the growth, ~2.6 ms at 200k is the attention kernel scanning the whole cache (finalist 1); ~1.5 ms is QSA selection
(finalist 3).

*Prefill, single prompt.* The pass runs 3.2-4.3k t/s on batches of 2k to 16k tokens (pass log) and 3.6k t/s on 100k and 200k
prompts (this session; owner benchmark 3,769 → 3,479 t/s from 100k to 198k), so attention cost grows slowly with depth in prefill.

*Prefill, agentic turns.* **Prefill is 87-91% of replay wall time** (S: 32.6 of 37.3 s; A: 45.5 of 50.2 s), and per-turn
prefill fits ~**2.9 s fixed + 0.23 ms per token**. From the server log (`LLAMA_LM_LOG=1`): every turn under ~1.2k new tokens runs
entirely on the ordinary path with **experts computed on the CPU** (~3 ms/token: a 512-token batch 1.55 s, a 199-token batch 0.74 s).
The server always cuts the last 516 tokens into their own batch for a context checkpoint, which costs ~1.55 s per turn on the same
CPU path. After a pass, or after an armed pass that went unused, the **expert cache regrows (0.76-0.80 s in the request path)**,
having been shrunk by 35 slots per layer (2.78 GB) for a pass sized to 16,384 tokens.

What is measured and what is suspected is marked per item below. Every GPU run went through `tools/with-gpu-lock.ps1`. A ChatGPT
desktop process was visible on the GPU (no memory use reported), so each run used `-AllowBusy`, and the wrapper marks those timings
as suspect. Arms were interleaved, and every effect claimed is several times the 3-7% run-to-run noise this repository has measured
on this machine.

---

## 2. Shortlist

### Finalist 1: sparse decode attention for quantized KV on Ada / Blackwell (Decode)

- **Bottleneck.** With `-ctk q8_0` (the owner's setting), one-token decode takes `BEST_FATTN_KERNEL_VEC` → the packed GQA8 kernel
  (`fattn-gqa8.cuh`), which scans **every** cached key and applies the QSA selection as a mask: 10 layers × n_kv × 1,088 B = 2.2 GB per token
  at 200k, for 2,052 useful keys per layer.
- **Mechanism.** That kernel already has a sparse mode: it compacts the mask into an index list (`flash_attn_mask_to_sparse_indices`) and
  reads only the selected rows. The mode is gated to `cc < VOLTA` behind `LLAMA_FATTN_PASCAL_SPARSE=1` (`fattn.cu:225`). The comment
  and `docs/plans/qwen4-layer-major.md:484` assume that "from Turing on" sparse reads already happen, which holds only for **f16** KV
  (the MMA kernel). The old f16-vs-q8 decode gap at 250k (20.5 vs 23.4 ms, recorded there as "not profiled") is this.
  Prior art: DeepSeek V3.2's DSA and the FlashMLA sparse kernels, which attend over a top-k index list. So the idea is not new; what is
  new is finding the gating gap.
- **Code.** `ggml/src/ggml-cuda/fattn.cu` (`ggml_cuda_fattn_pascal_sparse_mask`, `ggml_cuda_flash_attn_ext_decode_shall_use_sparse`,
  dispatch at ~1140), `fattn-gqa8.cuh` (`ggml_cuda_flash_attn_ext_gqa8(ctx, dst, sparse)`).
- **Evidence (measured).**
  - Probe patch (`probe-fattn.diff`): an environment switch lets the decode path, and only it, take the sparse mode on cc 12.0.
    One binary, two arms.
  - Op benchmark (`test-backend-ops perf`, Qwen4 QSA decode shape, q8_0, 2,052 selected): **16,384 keys 23.2 → 18.6 µs; 102,400 keys
    193.3 → 44.3 µs (4.4x)**. Eval mode 21/21 OK on both arms.
  - End to end, Q4_K_XL, R11 flags, greedy, 256 tokens, A B B A with a fresh server per arm (`e2e/`):

    | depth | decode, dense (2 runs) | decode, sparse (2 runs) | gain | timeline attention front |
    |---|---|---|---|---|
    | 100,001 | 89.5 / 91.3 t/s | 100.6 / 101.7 t/s | **+11.9%** | 6.76 → 5.56 ms (−1.20) |
    | 199,999 | 74.8 / 75.2 t/s | 90.3 / 95.6 t/s | **+23.9%** | 8.95 → 6.34 ms (−2.61) |

    Prefill is unchanged (3,618-3,639 t/s at 100k in all four arms).
  - Pre-stated falsifier: reject if the saving is < 0.8 ms/token at 100k or < 1.5 ms/token at 200k. Measured: 1.27 and 2.6 ms. **Survives.**
  - Equivalence, teacher-forced, 100k context, 32 one-token decode steps, two servers per arm: **top-1 agrees 33 of 33**, |Δ logprob|
    median 0.005, p90 0.027, max 0.050 nats. The off-vs-off and on-vs-on noise floor is exactly 0 (deterministic). Not bit-identical:
    the summation order differs. For scale, this repository records 0.14-0.20 nats median for other accepted changes (a different
    `-ub`, hybrid vs stock decode). Free-running greedy text diverges after a few tokens on the degenerate needle prompt, as expected
    at near ties.
- **Expected end-to-end impact.** Agentic contexts 50-100k: +6-12% decode; 200k+: +24%; below ~8.2k keys nothing changes (the
  sparse test needs `n_kv ≥ 4 × 2,052`). Decode is ~10% of agentic turn time today, so the impact on whole agentic turns is a few
  percent. It is large for long generations at deep context.
- **Effort.** Change the gate for the decode path: on NVIDIA cc ≥ 7.5, when the gqa8 kernel is chosen and the QSA mask conditions
  hold. Leave the tile (prompt) path to the MMA kernels. Add a test-backend-ops case at 200k. Roughly 30 lines.
- **Failure modes.** Compaction scratch (n_kv ints, 0.8 MB at 200k) comes from the CUDA pool (the pool is a stack, so check the
  allocation order); a mask that is not a plain selection must keep the dense path (the existing conditions); multi-row verify
  (MTP / 2-4 rows) stays dense.
- **Confidence: high.**
- **Status (2026-12-14): built; first an opt-in, then made the default by the owner's decision the same day (`LLAMA_FATTN_DECODE_SPARSE=0`
  restores the dense scan).** Change: `fattn.cu`
  (`ggml_cuda_fattn_decode_sparse`, `ggml_cuda_fattn_sparse_mask_ok`; NVIDIA cc >= 7.0, decode only, Pascal unchanged) and two eval
  cases at 102,400 / 204,800 keys plus a 204,800-key perf case in `tests/test-backend-ops.cpp`. Validation against the bars set before
  the runs (build from this tree, same binary, the variable on or off; evidence `build/perf-research-qwen4-2026-12-14/impl/`):

  | bar | result | verdict |
  |---|---|---|
  | test-backend-ops eval | 70/70 with the switch on, off, and without GQA8 | met |
  | decode op at 204,800 keys | 355 -> 74 us | (informative) |
  | >= 0.8 ms/token saved at 100k | 10.77 / 10.49 -> 9.54 / 9.13 ms (-1.29); server 90.2 -> 102.6 t/s (+14%) | met |
  | >= 1.5 ms/token saved at 200k | 12.99 / 12.75 -> 10.25 / 10.05 ms (-2.72); server 76.2 -> 95.9 t/s (+26%) | met |
  | 5.5k decode within +-3% | 8.29 / 8.02 -> 8.02 / 7.99 ms | met |
  | prefill within +-2% | 3,593-3,613 -> 3,600-3,618 t/s at 100k / 200k | met |
  | needle answered (4 codes in order + Paris) | 100k and 200k, both settings | met |
  | teacher-forced top-1 >= 32/33, median \|d\| <= 0.02 | 100k: 33/33, 0.005; **200k: 31/33**, 0.002 (max 0.251) | **missed at 200k** |

  The noise floor, measured afterwards (dense against dense with the softmax scale x(1+e), `LLAMA_FATTN_GQA8_EPS`): e = 1e-5 gives
  33/33 (max 0.192), e = 1e-4 gives **32/33** (max 0.265). One of the two flips is a near tie (0.017 nats) that e = 1e-4 flips too; the
  other (k = 25, a 0.481-nat margin in the dense run) moves about three times further than e = 1e-4 moves it. Most likely the model's
  amplification of a rounding difference (the op matches the CPU reference at 204,800 keys in both settings), but the bar was set before
  the run and was not relaxed afterwards, so the agent shipped it opt-in; the owner then decided to make it the default with that miss
  known (owner decision, not an agent acceptance). Rebuilt and checked after the flip: 74.4 us (default) / 352.5 us (`=0`) at 204,800 keys,
  test-backend-ops 70/70 both ways. Still open: several prompts x 32 positions at 200k, judged against the e = 1e-4 floor, would settle
  whether the 200k miss is noise. VRAM: the selection
  scratch is n_kv_max + 1 ints (8.2 KB) from the CUDA pool (by construction; not measured with the poller).

### Finalist 2: route short prompt batches through the pass on Q4 (Prefill, agentic)

- **Bottleneck.** On Qwen4 with `--hybrid-moe`, prompt batches under 700 tokens compute **all** their experts on the CPU
  (`llama_hybrid_cpu_experts_below(lm_prefill_min)`), and the server's 516-token checkpoint tail is such a batch in every turn. On Q4
  the VRAM expert cache already holds 227 of 256 experts per layer, and the pass reuses card-resident experts
  (`LLAMA_LM_REUSE_RESIDENT`, Qwen4 default), so a 400-token pass costs ~0.46 s against ~1.2 s on the CPU path.
- **Mechanism.** Lower the threshold (`--lm-prefill-min`) so that 256-699-token batches take the pass. The checkpoint tail then also
  takes it. Optionally shrink the tail itself (`--lm-prefill-ckpt-chunk 24`). The 700 default was set from Q8_K_XL measurements
  (`docs/plans/qwen4-layer-major.md`, 2026-12-07: a break-even of ~610 tokens), where 33 GiB of experts do not fit the card.
- **Evidence (measured, one replay per arm, `agentic/`).**

  | arm | fixture S (11 turns, 0.3-0.9k new) | fixture A (11 turns, 0.5-20k new) |
  |---|---|---|
  | R11 (default) | 37.3 s | 50.2 s |
  | + `--lm-prefill-min 256` | **26.7 s (−28%)** | **36.9 s (−26%)** |
  | + `--lm-prefill-ckpt-chunk 24` | 35.2 s (−6%) | 36.1 s (−28%) |
  | + both | **25.3 s (−32%)** | **33.2 s (−34%)** |

  All harness expectations were met, including the reprocessing bound SRV-4. Decode tok/s did not change (90-108 t/s per turn in all arms).
- **Expected impact.** For the owner's agent workload, −25-35% of request wall time on Q4. **Unknown for Q8_K_XL**, where the default was
  tuned and the cache holds far fewer experts: a threshold that depends on the resident fraction (for example 256 when the cache holds
  ≥ 80% of each layer's experts) is the safe form.
- **Effort.** A default change in `common/arg.cpp` / the server's Qwen4 defaults, plus one decision rule. Hours.
- **Failure modes.** `--lm-prefill-ckpt-chunk 24` moves the rollback checkpoint to 28 tokens before the end. On Qwen3.6 that failed
  the 0.25-nat hit-vs-fresh rule on 2 of 3 pairs (AGENTS.md, G32), so ship only the threshold (−26..−28%) unless the replicated
  hit-vs-fresh test (`tools/server_hitfresh.py`) passes on Qwen4. Workloads of many tiny turns (< 256 tokens) are not helped.
  The single-run numbers need repeats.
- **Confidence: medium-high.** The effect is large and consistent across two fixtures, but each arm ran once.

### Finalist 3: remove QSA selection overhead in decode (Decode, deep context)

- **Bottleneck (measured, nsys, 200k, sparse on, 80 tokens).** Per token, at 10.46 ms:
  `k_get_rows<q8_0→f32>` over **all 50,048 pooled keys** (gather_pooled) **784 µs** (78 µs/layer); `flash_attn_mask_to_sparse_indices`
  with **grid (1,1,1)**, one 256-thread block scanning a 200k-entry f16 mask, **744 µs** (74 µs/layer); lightning indexer 173 µs;
  `top_k_mask` 94 µs; radix top-k ~225 µs. At 5.5k context the same steps cost < 0.3 ms in total.
- **Mechanism.** (a) Give the lightning indexer a q8_0 key path that reads the pooled rows in place (stride = 4 cells), instead of
  materialising an f32 copy of every pool each step (25.6 MB written per layer at 200k). (b) Hand attention the selected positions
  directly: expand the 512 top block ids ×4 plus the tail into an index tensor, instead of writing an n_kv-wide f16 mask and scanning
  it back with one block. (b') The minimal fallback: a multi-block compaction (a prefix-sum over 256-key tiles).
  Prior art: the DeepSeek V3.2 indexer reads FP8 keys directly, and FlashMLA sparse decode takes an index list rather than a mask.
- **Code.** `src/models/qwen4exp.cpp` (`build_qsa_sel`, `gather_pooled` in `llama-memory-hybrid-idx.cpp`), the lightning indexer
  CUDA kernel (`lightning_indexer_kernel_vec<..., ggml_type 0>`, currently F32 keys), `top_k_mask`, `fattn.cu` /
  `fattn-gqa8.cuh` (an index-taking sparse entry).
- **Expected impact.** Upper bound −1.5 ms/token at 200k (~15%; 10.46 → ~9.0 ms, about 96 → 111 t/s), about half that at 100k
  (linear in pools). It adds to finalist 1 and needs finalist 1 shipped first.
- **Effort.** Medium: one new indexer kernel variant, one graph change, an op / test-backend-ops case. Prefill (the pass) uses the same
  graph builder with grouped queries, so either keep it on the existing path or test both.
- **Failure modes.** Ties at the top-k threshold must select the same set as `top_k_mask` does today, or results move; the f32 gather may
  also serve the prefill pass; a strided q8_0 read can be slower per byte than the L2-resident f32 copy (the indexer is 17 µs/layer now).
- **Confidence.** High that the 1.5 ms is real kernel time (named kernels, clean capture); medium on how much a build recovers (estimate 1.0-1.4 ms).

### Finalist 4: stop the expert-cache shrink/regrow around small passes (Prefill, agentic)

- **Bottleneck (measured, log).** After finalist 2, a 475-token turn costs 1.80 s: **regrow 0.76 s** (alloc 0.30 s, of which 0.28 s
  is the per-layer zero-slot memsets of a freshly allocated buffer; 1,400 slot uploads ≈ 2.8 GB), pass 0.46 s (waiting for bank copies
  0.25 s), 51-token CPU head 0.29 s, 24-token CPU tail 0.21 s. The idle pre-arm sizes the pass for **16,384 tokens** and shrinks the
  cache 227 → 192 slots per layer (0.48 s in the think time), then the request regrows it.
- **Mechanism, options from cheapest.** (i) Size the pre-arm to the expected batch (the history of the last turns; most agentic turns
  are < 4k tokens), so that the shrink is small or nothing. (ii) Try the existing opt-in `LLAMA_MOE_HYBRID_REGROW_ASYNC=1` (the uploads
  continue behind the first decode tokens, and those experts count as misses until copied; text can differ, which is why it is opt-in,
  D74). (iii) Let the pass borrow the evicted slots' memory in place, so the regrow uploads only the overwritten slots, with no
  realloc and no zeroing.
- **Expected impact.** ≤ 0.76 s per small turn, ~30% of the fixture-S replay after finalist 2 (11 × 0.76 = 8.4 s of 25.3 s). Bound
  from the log, not measured.
- **Effort.** (i) small, (ii) none (a test), (iii) medium.
- **Failure modes.** A smaller reservation that a large turn then exceeds needs the existing make-room path inside the request; (ii)
  measured −6% prompt time on the GTX 1070 (H104); on DeepSeek V4.1 it cut the regrow from 3.9 s to 0.27 s but slowed the next 100
  decode tokens by 22% (request wall +2%, `dsv4-exclusive-expert-tiers-plan.md:671`), so it is model dependent.
- **Confidence: medium** (the bound is measured, the fix is not).

---

## 3. Validation plans

Common rules: all GPU commands go through `powershell -File tools/with-gpu-lock.ps1 -VerdictTag <tag> -Command <script>`; check
`power_state()` first (mains); side-copy the control's exe and all DLLs before rebuilding; run no host analysis during a timing
session. Model `C:/Models/ALL/other/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`; base flags
`-c 262144 -np 1 -ctk q8_0 -ctv q8_0 --hybrid-moe -fitt 32 --lm-prefill`. The drivers used here are in
`build/perf-research-qwen4-2026-12-14/` (`probes/nsys_windows.py`, `e2e/gen*.py`, `e2e/tl.py`, `agentic/run*.cmd`).

**Finalist 1.**
- Smallest implementation: in `ggml_cuda_flash_attn_ext_decode_shall_use_sparse`, accept `GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING`
  (the mask conditions unchanged) for the decode call only; add `LLAMA_FATTN_DECODE_SPARSE=0` as the opt-out (the control arm, same binary).
- Correctness: `test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p "hsk=256,hsv=256,nh=2,nr23=\[8,1\].*type_K=q8_0"` → all OK, plus a
  new eval case at kv = 204,800; `python -I tools/dsv4-probe/tf_decode_compare.py run ... --tokens 100000 --k 32` and `--tokens 200000`,
  two servers per arm: **pass = top-1 agreement ≥ 32/33 at each depth and median |Δ| ≤ 0.02 nats**; needle QA at 100k and 200k (the
  semantic gate, `tools/semantic-qa`) answers correctly.
- Speed: A B B A, fresh server per arm, prompts 100k and 200k from `needle-250000.txt`, greedy, 256 tokens (`e2e/gen.py`).
  **Pass = ≥ 0.8 ms/token saved at 100k and ≥ 1.5 ms at 200k** (timeline steady-state median), 5.5k decode within ±3%, prefill within
  ±2%, poller VRAM peak within +16 MiB.

**Finalist 2.**
- Smallest implementation: the Qwen4 + `--hybrid-moe` default of `lm_prefill_min` becomes 256 when the hybrid cache holds ≥ 80% of
  each layer's experts after start-up sizing, else 700.
- Treatment vs control: `--lm-prefill-min 256` against the default, same binary; fixtures `agentic-A`, `agentic-S`, `agentic-G`,
  `--scenarios agentic --think 3`, **3 replays per arm, interleaved**, on **Q4_K_XL and Q8_K_XL**.
- **Pass** = replay wall −15% or better on Q4 for A and S, no fixture worse than +3% on either quant, decode t/s per turn within ±3%,
  SRV-4 holds. If `--lm-prefill-ckpt-chunk 24` is also proposed: `tools/server_hitfresh.py` replicated pairs no worse than the default
  (above-0.25-nat count, Fisher p > 0.05).

**Finalist 3.**
- Smallest implementation: (b') first (multi-block compaction, no API change), then (a) (q8_0 indexer read in place).
- Correctness: new test-backend-ops cases for the indexer on q8_0 keys (strided) against the f32 path, and for the compaction at
  n_kv ∈ {16k, 100k, 200k}; `tf_decode_compare` at 100k / 200k against finalist 1's build (top-1 ≥ 32/33, median |Δ| ≤ 0.02).
- Speed: nsys at 200k with the prompt-cache trick (prime the prompt uncaptured, then capture `cache_prompt: true`, 96 tokens; the
  full-prefill capture drops CUPTI records). **Pass = `k_get_rows` (pool gather) + compaction < 0.3 ms/token at 200k** (from 1.53),
  end-to-end decode −1.0 ms/token or better at 200k A B B A, prefill pass rate within ±2% at 100k.

**Finalist 4.**
- First a 10-minute test of the existing switch: fixture S and A replays (3 each) with `LLAMA_MOE_HYBRID_REGROW_ASYNC=1` on top of
  finalist 2. Pass = −0.4 s or better per small turn on average, with decode t/s of the turn within −3%.
- Then (i): log `lm-prefill: armed for N tokens` sized from history. Pass = the in-request regrow line absent or < 0.1 s for turns
  < 2k tokens, and fixture S replay −20% or better over finalist 2 alone.
- Memory regression: the poller peak and the `free-watch` minimum hold `-fitt 32`.

---

## 4. Open lead (not ranked): the decode host gap

Measured: median **1.0 ms** (p10 0.7, p90 1.5) per token between the end of the logits copy and the next token's first kernel:
12% of short-context decode and ~10% at 200k after finalist 1. From the CUDA API trace of one token: ~30 µs of syncs, then
**~0.4-0.8 ms of CPU work with no CUDA call** (sampling, the server loop, llama_decode set-up), ~90 µs of small input uploads plus a
46 µs stream sync, and ~90 µs of sequential graph launches before the first kernel. The `--backend-sampling` arm suggests ~0.25 ms of
this is sampling. The rest is unattributed: CPU sampling in nsys needs administrator rights, which the agent may not change. The
remedy that could remove it (launch the next token's graph before the CPU has the token: device-side sampling, embedding and PLE
gather) is a large change. **Smallest next test:** manual timers around `common_sampler_sample`, `server_context::update_slots`
bookkeeping and `llama_decode` set-up, or an elevated WPR/ETW CPU sample of one decode window.

---

## 5. Rejected ideas

| idea | why rejected | evidence |
|---|---|---|
| MTP self-speculation for Qwen4 (`--spec-type draft-mtp`, n-max 3) | Refused with `--lm-prefill` ("the qwen4exp pass does not take a context with rollback snapshots", `llama-lm-prefill.cpp:4010`). Without the pass it **loses**: code 117.6 → 82.2 t/s (−30%) at the owner's sampling (acceptance 31%), prose −1%; greedy: code −12%, prose −19% (acceptance 48% / 44%). Pre-stated bar was +10%. Acceptance is far below Qwen3.6's (0.81-0.90 greedy), which may be a weak head or an implementation gap; check that before any MTP work. | `e2e/m*`, `e2e/g5-nmtp` |
| GPU-side sampling (`-bs`, upstream experimental) | Host gap −0.25 ms but GPU front +0.3-0.5 ms on code; decode within noise (code −1..−4%, prose +3..+4%); **prefill halves** (1,618-1,655 → 788-796 t/s at 5.5k; the pass is apparently not taken). | `e2e/s*-bs` |
| Bigger prefill chunk (`--lm-prefill-ubatch 4096`) | Prior evidence +0.4% (Qwen3.6, ubatch 2048 → 4096: 3,050 → 3,062 t/s); short agentic turns are dominated by fixed costs, not by the chunk shape. | `AGENTS.md` G21 note |
| Faster single-row indexer top-k | 35-43 µs per call, flat from 8k to 131k columns (op benchmark): ≤ 0.4 ms/token, no depth growth. Folded into finalist 3 only as far as it grows. | `opbench/idx.txt` |
| De-duplicate activation quantization | 0.68 ms/token over 453 launches; at most a third shares an input → ≤ 0.2-0.3 ms (2-3%). Below the bar for a shortlist slot. | nsys short |
| More decode bandwidth from the matvec kernels | 72% of peak; the theoretical headroom to ~85% is ≤ 0.6 ms, through kernel tuning with an uncertain payoff. | nsys short |
| Expert swap / RAM pool variants | Repository evidence: on a model that fits in RAM no swap or pool variant beats the plain engine. | `perf-ideas/README.md`, memory |
| Select fewer QSA keys | Changes the model's arithmetic (quality); out of scope by the repository's rules. | — |
| f16 KV instead of q8_0 | Already measured (12% faster decode at 250k) at twice the KV memory; finalist 1 gives q8_0 the same sparse read without the memory. | `qwen4-layer-major.md` |

---

## 6. Owner summary

**Goal.** Find credible, preferably non-obvious ways to speed up Qwen4-35B-A3B prefill and decode on this laptop in this fork, prove
or kill each cheaply, and hand over a ranked, evidence-backed list for implementation.

**How it works, simply.** (1) The model chooses ~2,000 of the past tokens to look at, but on this GPU with the owner's compressed cache
the code still reads all of them and ignores the rest; a switch already in the code reads only the chosen ones. (2) In an agent chat,
each new tool result is a few hundred tokens; today those go to the slow CPU path because a threshold was tuned on the bigger quant,
where the GPU cache is mostly empty. (3) Choosing the 2,000 tokens itself costs time at long context: it copies every candidate block
and scans a 200k-entry list with one small group of GPU threads. (4) Each turn the GPU's expert cache is shrunk to make room and
grown back, which costs most of a second.

**Glossary.** PP / prefill: processing the prompt. TG / decode: generating tokens one by one. ITL: inter-token latency (ms/token).
TTFT: time to first token. KV cache: stored keys/values of past tokens; q8_0 = 8-bit quantized. QSA: the model's sparse attention
(indexer + top-k blocks of 4 keys). GQA8: 8 query heads per KV head. Expert / MoE: mixture of experts (8 of 256 small networks per
token). Hybrid MoE (`--hybrid-moe`): experts in host RAM, the most used cached in VRAM ("slots"), misses computed on the CPU.
Layer-major pass (`--lm-prefill`): prompt processed layer by layer so each layer's experts are copied once. Pre-arm: preparing that
pass while idle. Regrow: rebuilding the VRAM expert cache after a pass. Checkpoint tail: the last 516 tokens the server processes
separately to save a rollback point. A B B A: interleaved control / treatment order that cancels drift. Teacher-forced comparison:
feed both builds the same tokens and compare their next-token probabilities. nsys: NVIDIA Nsight Systems profiler.

**Pros and cons.**
- Finalist 1: + measured +12% / +24% decode at 100k / 200k, prefill unchanged, ~30 lines (measured); − not bit-identical (median
  0.005 nats, measured), nothing below ~8k context (measured), the agentic-turn gain is small because decode is ~10% of a turn
  (derived).
- Finalist 2: + measured −26..−34% agentic replay time from a default change; − one replay per arm, Q8 not measured, the
  `ckpt-chunk 24` part has a known checkpoint-equivalence risk (repository evidence on Qwen3.6).
- Finalist 3: + 1.5 ms/token of named kernel time at 200k (measured); − realised fraction unproven, medium effort, touches the
  prefill graph builder too.
- Finalist 4: + 0.76 s per small turn bound (measured from the log); − the fix is unbuilt, and the async variant is model dependent
  (repository evidence).

**Recommendation.** Adopt finalist 1 (gate change plus the validation above) and finalist 2's threshold (after 3× replays on Q4 and Q8)
first: both are small and measured. Then test `LLAMA_MOE_HYBRID_REGROW_ASYNC=1` (finalist 4, a 10-minute test), then build finalist 3.
Do not spend effort on Qwen4 MTP until its low acceptance is explained. The owner should decide whether a Q4-only default for
`--lm-prefill-min` is acceptable, or whether it must depend on the cache's resident fraction.

**Decision log (the agent's, autonomous).**
1. Filled the placeholders with Qwen4-35B-A3B UD-Q4_K_XL / this fork at `996eacb2` / RTX 5090 Laptop (the owner's benchmark target);
   reversible; evidence: `docs/benchmarks/qwen4-benchmark-llm.txt`.
2. Built a throwaway engine copy in the scratchpad (not the repository tree) with an environment-gated probe, so that control and
   treatment are one binary; no repository code changed.
3. Ran with `-AllowBusy` because a ChatGPT desktop process stayed listed on the GPU; mitigated by interleaving arms; recorded per run.
4. Pre-stated falsifiers: finalist 1 (≥ 0.8 / 1.5 ms at 100k / 200k), MTP (≥ +10%); both applied as written.
5. Chose the owner's agentic replays over single prompts for the prefill ranking, because the owner's use case is multi-turn (memory).
6. Did not test `--lm-prefill-ckpt-chunk 24` for hit-vs-fresh equivalence; it is flagged instead of recommended.
7. Did not use administrator CPU sampling (a security setting); the host-gap lead stays open.

**Acceptance (the agent's own, under the `/goal` grant).** The brief has the four required sections; every short-listed claim is
labelled measured, bounded or expected, with its evidence path; the pre-stated falsifiers were applied; nothing was pushed or published.
This certifies the evidence above only, not fitness for production.
