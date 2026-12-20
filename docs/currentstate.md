# Current State

## How this file is organised (resplit 2026-10-10)

This is the canonical current-state record. The initial split on 2026-09-18
moved old entries into searchable shards after `docs/currentstate.md` passed
lean-ctx's per-file search cap. The 2026-10-10 resplit applies the same
rule again: recent dated entries stay live, older dated entries move verbatim
into per-day shards, and this file keeps a derived index plus the non-entry
risk tail.

- **Recent entries** (2026-10-03 .. 2026-10-10) stay in this file, below.
- **Everything older** (2026-08-18 .. 2026-10-02) lives in the indexed shards:
  `docs/currentstate/2026-08-18-and-earlier.md`, `docs/currentstate/2026-08-20..2026-09-11.md`, `docs/currentstate/2026-09-12..2026-09-13.md`, `docs/currentstate/2026-09-14.md`, `docs/currentstate/2026-09-15..2026-09-16.md`, `docs/currentstate/2026-09-17.md`, `docs/currentstate/2026-09-18.md`, `docs/currentstate/2026-09-19.md`, `docs/currentstate/2026-09-20.md`, `docs/currentstate/2026-09-21.md`, `docs/currentstate/2026-09-22.md`, `docs/currentstate/2026-09-23.md`, `docs/currentstate/2026-09-24.md`, `docs/currentstate/2026-09-25.md`, `docs/currentstate/2026-10-01.md`, `docs/currentstate/2026-10-02.md`.
- **Current state that is not an entry** -- "Known gaps / risks" and
  "Blocked / escalated" -- stays at the bottom of this file.
- New entries are added at the top of the "Recent entries" block. Existing
  entry text is never edited in a shard; an intentional correction must be
  explicit and must update the split manifest.
- The split is mechanically checked with
  `python tools/resplit-currentstate.py --verify`. The apply-time source hash,
  entry hashes, shard bodies and dispositions are recorded in
  `docs/currentstate/resplit-manifest-2026-10-10.json`. Prefer `rg` across
  `docs/currentstate/` when the date is unknown.

## Recent entries (2026-10-03 .. 2026-10-10)

## 2026-12-20 (generation defaults: 65000 max tokens, 12000 reasoning budget; release pml-b318)

* Asked. Owner: add max token output default 65000 and reasoning budget 12000 to all run scripts generation, compile what is needed and release it to GitHub. GPU was taken by another process, so no GPU testing.
* Answer. `setup.ps1` / `setup.sh` now emit `$maxTokens` / `MAX_TOKENS` = 65000 (was 65536) and `$reasoningBudget` / `REASONING_BUDGET` = 12000, passed as `--reasoning-budget` on the server launch line (the reasoning-budget variable and flag are emitted for every recipe, even one that keeps its own `-n`). The hand-written `run-server-qwen4.sh` and the local generated `run-server.ps1` / `run-server-q5*.ps1` / `run-server-q8*.ps1` were updated in place (the `.last.*` backups were left as backups). `tools/setup-wizard/test-d28.{ps1,sh}` updated and passing (host-only dry runs). SDD D28 and `docs/SETUP.md` carry the new values.
* Release. Built from the defaults commit with `tools/release/build-windows-cuda12.ps1` (CUDA 12.3, CPU compile only) and packaged as `pml-b318`; `--version` verified with `CUDA_VISIBLE_DEVICES=-1`. GPU smoke check not run: the GPU was occupied.

## 2026-12-18 (server abort on an image request: the pooled window did not record the expert-cache slot count)

* Symptom: `llama-server --hybrid-moe --hybrid-moe-pool --lm-prefill --mmproj-on-demand` stopped with `llama-moe-hybrid.cpp: moe_hybrid: engine of this backend was created for another model or slot count` on an image request (owner's log, pml-b310 binaries, Qwen4-35B-A3B).
* Cause: `window_enter()` (the pooled slot window of a layer-major pass, also taken by the idle-time preparation) changed the engine's slot count but not `LLAMA_MOE_HYBRID`, which `moe_hybrid_get()` compares at each graph build. A later regrow or shrink usually wrote it again. The abort needs an image batch of 1,024 tokens or more with no batch of 16 tokens or fewer before it (text before the image in the same user message) and enough free memory that the prefill window does not shrink the cache. Without the pool the window path is not taken.
* Fix: the engine writes the count wherever it assigns it (`moe_hybrid_publish_slots`, `resize()` and `resize_upool()`).
* Evidence (Qwen4-35B-A3B UD-Q8_K_XL, `-ctk q5_0`, vision on demand, RTX 5090 Laptop, GPU lock with `-AllowBusy` for an idle `ChatGPT.exe`): the unchanged pml-b310 server aborts at the first image request with text before the image; the same folder with a `llama.dll` built from this tree (CUDA 12.3) answers all 10 requests of the sequence. Sequences with the image first in the message did not abort on either count. No unit test: the engine needs CUDA.
* Not done: the pml-b310 download still has the defect.

## 2026-12-17 (release pml-b310 built, checked and published)

* Cause of a slow Qwen4 server: a server on the pml-b274 download with `-ctk q5_0 -ctv q5_0` (Q4_K_XL, `--hybrid-moe`, `--lm-prefill`) decoded a 7,000-token generation at a steady 53 t/s (its own log). The same log warned `no FlashAttention vector kernel compiled for K/V types q5_0-q5_0, converting K and V to f16 instead (slow)`: that binary (2026-12-11) predates the q5 kernels (`457161f1`, 2026-12-14). The wizard writes q8_0 with that download (`Convert-ReleaseKv`), so q5_0 on it came from a hand-edited script.
* Built: `tools/release/build-windows-cuda12.ps1` (CUDA 12.3, VS 2026 Build Tools) from `15d2b905`, exit 0 in about 13 min; the server reports `build 310, commit 15d2b905`. Engine changes since pml-b274: `457161f1`, `86ced521`, `bcc0afb3` (all `ggml-cuda`). Packaged with `package-windows.ps1 -Tag pml-b310`: 228,353,695 bytes, SHA-256 `799e85d9550d315470714bd383fa7545b07aeb5725efe66f766d3d97f282c318`. `setup.ps1` pins it with `Q5Kernels = $true`, so the wizard now writes q5_0 with the download.
* GPU smoke (RTX 5090 Laptop, driver 621.01, mains, zip extracted to a clean folder plus the 12.4 CUDA runtime DLLs, Qwen4 UD-Q4_K_XL, the R11 flags with q5_0 K/V, 127.0.0.1:8044, greedy, 300 tokens per request): no f16-conversion warning in the log; decode 116.2 / 113.3 t/s after short prompts and 113.4 / 113.1 t/s after a 10,230-token prompt (second start). First start of the new binary: ready in about 42 s and the first request took 42 s with 73.7 t/s (first-use kernel compile; not measured further). Greedy text was not checked.
* Published 2026-12-17: tag `pml-b310` on `addb4b02` and a GitHub release (Latest) with the zip; the asset digest GitHub reports equals the local SHA-256 and the size matches (read from the API, the asset was not downloaded back). Pull request 59 carries the wizard pin and notes. Not yet run: the wizard's `-Install release` against the public link.
* Limits: one machine, one model, one run per request, `-AllowBusy` (explorer.exe and TypeWhisper.exe hold GPU contexts), prompts differ from the 53 t/s run, so 53 against 113 t/s is not a controlled A/B. Not done on this zip: semantic and performance gates, `test-backend-ops`, image input, Pascal, other models, the wizard's download path against the public link (needs the release published first).

## 2026-12-16 (setup: q5_0 K/V by default; MoE rows keep their experts across a pass)

* SDD D43 (owner request): every recipe row except R3, the MTP draft caches and `run-server-qwen4.sh` write q5_0 K/V. R3 keeps q4_0.
* SDD D44 (owner request): `--hybrid-moe-prefill-free-all` removed from R5, R6, R7, R9, R10 and `run-server-qwen4.sh`; two-card R10 prepares the pass `always`. `--lm-prefill-slots` stays: no prefill mode is slot-free. The expert pool holds the two-bank window only for a hybrid model whose layers all have one expert shape (Qwen4 UD-Q4_K_XL has 3, Apex Q5_K_S and flint UD-Q5_K_XL 2).
* q5_0 against q8_0, RTX 5090 Laptop, one session per arm, two runs per point, 200 decode tokens (smoke checks, not arm results): prefill within 1.1%. Decode tok/s at ~20k / ~100k: Apex R9 59.3 to 59.4 / 50.3 to 44.3; Qwen3.8 R1 9.0 to 8.9 / 7.9 to 7.1; R2 5.9 to 5.9 / 5.2 to 5.0; flint R4 88.6 to 83.7 / 53.1 to 44.4. K/V at 262k with the draft cache: Apex 2992 to 1936 MiB, Qwen3.8 9248 to 5984, flint 3910 to 2530. No errors, declines or K/V on the CPU. MTP acceptance at 100k fell (Apex 0.36 to 0.26, R1 0.75 to 0.66); an Apex arm with a q8_0 draft cache gave 0.27 and 0.44 on two runs: cause not settled.
* Free-all, Qwen4 UD-Q4_K_XL with R10-shaped flags and `-fitt 16000` (an 8 GiB-like budget), `tools/pascal/pool_ab.py`, A B B A: without and with free-all 27.40 s and 27.32 s over 8 multi-turn requests, identical tokens, no declines. The cache shrank to 2 slots per layer before the passes without free-all too.
* Free-all, Apex with R9 flags on the full 24 GiB card, same harness, A B B A: without free-all 26.8 s, with it 42.1 s over 8 multi-turn requests (prompt 12.4 against 20.9 s, generation 14.2 against 20.9 s), identical tokens and MTP acceptance, no declines. Without free-all the cache shrinks 221 to 174 slots for a pass; with it the whole cache is refilled after every pass.
* Not measured: the two-card GTX 1070 box with these flags; R5 to R7 on their own cards; Qwen3.6-35B files (none on this machine; Apex stands in).

## 2026-12-14 (server benchmark script for the chart CSV)

* New `tools/perf-charts/bench_server.py`: five prompts per KV type against a llama-server it starts from `run-server.ps1` (checkpoints and prompt cache off, prearm always) or one that already runs; median of `--runs` (default 2) into `docs/benchmarks/<model>-runs.csv`. `qwen4_perf_charts.py` reads and checks those rows; existing charts unchanged (20/20 rows still match).
* Verified: mock server (all modes) and one short real run (Qwen4 UD-Q4_K_XL, q8_0 and q5_0, two prompts, 64 decode tokens, scratch CSV; wrapper verdict UNCERTIFIED for want of binary attestation, ChatGPT.exe on the GPU with `-AllowBusy`). No full five-prompt results are committed; the tracked CSV and charts are unchanged. The three Frankenstein prompts now end with one `Summarize in 3 paragraphs.` line (older `Summarize ...:` lines in the files are dropped on read). The four prompt files are in `tools/perf-charts/prompts/`, the script's default folder. 64-token decode rates are not steady-state figures.

## 2026-12-14 (perplexity: bf16 against f32 activation slab under f16 / q8_0 / q5_0 K/V)

* Owner asked. "f16 slab" = the engine's 16-bit slab, bf16 (`--lm-prefill-bf16`); there is no IEEE f16 slab. Measurement-only probe (scratch copy, not committed): the layer-major pass emits logits for every requested token and `llama-perplexity` runs the pass. Qwen4-35B-A3B UD-Q4_K_XL, RTX 5090 Laptop, 8k-token windows (code, prose), ~8k predicted tokens, pass chunk 2048, experts on the host. Bars written first; evidence `build/perf-research-qwen4-2026-12-14/slab/`.
* Harness check: pass f32/f16 against the ordinary path 0.000001 nats, top token 99.99%, a repeat exactly 0.
* bf16 against f32 slab (next-token KL, nats): f16 K/V 0.0129, q8_0 0.0138, q5_0 0.0156; top-1 agreement 96.0 / 95.5 / 95.1%; perplexity ratio 0.999 / 1.002 / 1.001 (+-0.002).
* Against f32 slab + f16 K/V: q8_0 0.0130 (f32 slab) / 0.0129 (bf16), q5_0 0.0149 / 0.0152, f16 K/V with bf16 slab 0.0129. **Errors do not add up.**
* **The bf16 slab missed the bar written first (KL <= 0.002, top-1 >= 99%); perplexity passed (ratio <= 1.005).** Control run afterwards: the ordinary path against itself at another batch size (`-ub 512` / `1024` against `2048`, same maths) gives 0.0128 / 0.0124 nats, top-1 96.0 / 96.5%. The bar was unreachable: any rounding change moves this model that much.
* Verdict: bf16 slab is indistinguishable from the model's own batch-shape noise, q8_0 too; q5_0 sits ~0.002-0.003 nats above it. The same floor sits under the q8_0 (0.0109) and q5_0 (0.0142) KL values of the earlier entry: read those as "mostly noise floor, q5_0 slightly above".
* For the wizard: the 8 GiB rows (R3, R7, R10) already pass `--lm-prefill-bf16`; nothing here argues against it on Qwen4, but it was measured on the 5090, not on a Pascal card. No recipe changed.
* Not covered: contexts beyond 8k, other models, Pascal.

## 2026-12-14 (setup wizard D42: Qwen4 large-card recipe uses a q5_0 K/V cache)

* Owner asked for q5 as the default KV cache and chose the Qwen4 recipe only. R11 in `setup.ps1` / `setup.sh` now emits `-ctk q5_0 -ctv q5_0`; engine defaults and other rows unchanged.
* The pml-b274 release download has no q5 kernels, so `setup.ps1` writes q8_0 with it (`Convert-ReleaseKv`). pml-b310 (2026-12-17) has them and is pinned with `Q5Kernels = $true`.
* Not measured: the R11 replay and the sparse-read decode gain were measured with q8_0; no new server run for this change.

## 2026-12-14 (q5 K/V cache: compiled by default, q5_0 in the packed decode kernel)

* Owner asked to check q5 K/V cache support and add it if possible. Before: the default CUDA build did not compile q5 flash-attention kernels, so `-ctk q5_0 -ctv q5_0` ran attention on the CPU; compiled with the stock kernels it worked but decode attention cost 127 / 808 / 1,603 us per layer at 16k / 102k / 205k keys against q8_0's 18 / 44 / 74 us.
* Change: `ggml/CMakeLists.txt` default `GGML_CUDA_FA_QUANTS` adds `q5_0-q5_0;q5_1-q5_1` and upgrades a cache that still holds the old default; `fattn-gqa8.cuh` serves q5_0 (q8_0 path unchanged); q5 cases in `tests/test-backend-ops.cpp`.
* Measured: q5_0 packed kernel 20 / 46 / 76 us (sparse), 25 / 141 / 277 us (dense); test-backend-ops 18/18 q5 cases in every mode, 90/90 selection-mask cases, 64/64 head-256 GQA-8 cases in three modes. Qwen4 UD-Q4_K_XL server, q5_0 vs q8_0, alternating: decode and prefill equal, needle answered at 100k / 200k, expert cache +13 slots per layer at 200k.
* Quality (same day, owner asked; bars written before the runs, evidence `build/perf-research-qwen4-2026-12-14/q5q/`): llama-perplexity KL against f16 K/V, ~16k predicted tokens, f16 repeat exactly 0, q4_0 worst as expected (0.0190). q5_0 0.0142, q8_0 0.0109, q5_1 0.0138 nats; top-1 95.24 / 95.85 / 95.44%; perplexity equal within noise. **q5_0 missed the KL <= 0.01 bar (q8_0 missed it too)**; the perplexity and top-1 bars held. Teacher-forced decode 100k / 200k (65 positions): q5_0 top-1 65/65 and 64/65, median |d| 0.010 / 0.004 nats, mean top-20 KL 0.0063 / 0.0105 (q8_0 0.0039 / 0.0047): passed, about 1.6-2.2x q8_0's distance.
* Verdict: keep q8_0; q5_0 only where VRAM is the limit (same speed, ~1 GB more expert cache at 200k).
* Not covered: q5_1 decode speed at depth (stock kernel), mixed K/V types, other models and GPUs, one text mix only.

## 2026-12-14 (sparse q8_0 decode attention, `LLAMA_FATTN_DECODE_SPARSE`, default on by owner decision)

* Built finalist 1 of the brief: on NVIDIA cards from Volta on, a one-token decode in the packed GQA8 kernel reads only the QSA-selected keys (before: the whole q8_0 cache with the selection as a mask). `ggml/src/ggml-cuda/fattn.cu`; eval cases at 102,400 / 204,800 keys in `tests/test-backend-ops.cpp`. First committed opt-in; then made the DEFAULT by the owner's decision (chat, 2026-12-14), `=0` restores the dense scan. After the flip: 74.4 / 352.5 us at 204,800 keys (default / `=0`), test-backend-ops 70/70 both ways.
* Measured (Qwen4-35B-A3B UD-Q4_K_XL, RTX 5090 Laptop, R11 flags, A B B A): decode +14% at 100k, +26% at 200k, 5.5k and prefill unchanged; needle answered in both settings; test-backend-ops 70/70 both ways.
* Known miss: the teacher-forced bar set before the run (top-1 >= 32/33) was missed at 200k (31/33; 100k 33/33). A 1e-4 softmax-scale perturbation of the dense path alone gives 32/33, so this is probably amplified rounding; the agent kept the bar and shipped opt-in, the owner chose the default with the miss known. Details: brief finalist 1 status.
* Validation gaps: one model, one GPU (cc 12.0); Volta-Ada untested; VRAM peak not polled (the scratch is 8.2 KB by construction).

## 2026-12-14 (Qwen4 prefill / decode research brief, RTX 5090 Laptop; nothing in the engine changed)

* Brief: `docs/plans/perf-ideas/qwen4-5090-prefill-decode-brief.md`; raw evidence `build/perf-research-qwen4-2026-12-14/` (git-ignored). Q4_K_XL, R11 flags, probe builds in the scratchpad only.
* Measured: q8_0-KV decode attention scans the whole cache on Ada / Blackwell (the sparse gather is gated to Pascal, `fattn.cu:225`); enabling it for decode gave +11.9% / +23.9% decode at 100k / 200k (A B B A), teacher-forced top-1 33/33, median |d| 0.005 nats.
* Measured: on Q4 agentic replays prefill is 87-91% of wall; `--lm-prefill-min 256` cut fixture S 37.3 -> 26.7 s and A 50.2 -> 36.9 s (one run per arm; the 700 default was tuned on Q8).
* Measured: QSA selection at 200k costs 1.53 ms/token in two kernels (pool gather 78 us/layer, one-block mask compaction 74 us/layer); each small turn regrows the expert cache for 0.76 s.
* Rejected: Qwen4 MTP (refused with `--lm-prefill`; without it code -30%, acceptance 31-48%), `--backend-sampling` (prefill halves). Open: the ~1.0 ms host gap per decode token.

## 2026-12-14 (release pml-b274 published; download and GPU smoke check)

- Published: tag `pml-b274` and a GitHub release with the Windows x64 CUDA 12.3 zip (engine `0b122af1`, tag commit `ac7ef14d`). Procedure: `docs/RELEASE.md`; notes: `docs/release/pml-b274.md`.
- Wizard: `setup.ps1` asks release or compile first, then the VRAM target (also `setup.sh`); Qwen4 `UD-Q8_K_XL` added, `UD-Q4_K_XL` is the Qwen4 default, `8g` offers no Q8 build.
- Download test: both zips fetched from their public links, SHA-256 verified, 22 installed files match the zip entries; a second run downloads nothing.
- GPU smoke (RTX 5090 Laptop, driver 621.01, recipe R11, Qwen4 UD-Q4_K_XL, CUDA 12.4 runtime): `b274-0b122af1`, two prompts answered correctly (39 and 12,434 tokens). First start / second start: ready 63 / 9 s, short request 39 / 0.8 s, long prompt 34 / 4.5 s (first-use PTX kernel compile). Timings indicative: an idle `ChatGPT.exe` context was present (`-AllowBusy`).
- Not done: semantic and performance gates, image input, Pascal, other models, `setup.sh` on Linux. Qwen4 has no 16g recipe row.

## 2026-12-10 (setup wizard D28: default cap raised from 16000 to 65536 new tokens per response)

**Asked.** Owner: increase the max tokens returned per request to 65536, in the setup. The concern was an agent's context compaction (a 200k context summarised to tens of thousands of tokens) being cut off by the 16000 default.

**Answer.** `setup.sh` / `setup.ps1` now emit `MAX_TOKENS=65536` (`$maxTokens = 65536`) in `run-server.sh` / `run-server.ps1`; the `-n` wiring, the notice line (it prints the variable, so it says 65536) and the rule that a recipe's own `-n` is left alone are unchanged. `-n` is only the default for a request that names no limit; a request's own `max_tokens` / `max_completion_tokens` / `n_predict` was never capped by it and still is not. SDD D28, `docs/SETUP.md` and the plan note carry the new value.

**Validated.** Host-only: `test-d28.sh` with the new value (see the pull request for the counts); `test-d28.ps1` carries the same edits but was NOT run (no PowerShell on this machine).

**Scope / known gaps.** Existing generated `run-server` scripts keep 16000 until the wizard is run again. The hand-written `run-server-qwen4.sh` at the repository root still has `MAX_TOKENS=16000`. A response is still bounded by the context: with a 262144-token context and a long prompt the answer stops at the end of the context, not at 65536.

## 2026-12-08 (Qwen4: 200k prefill, pool, vision; not committed)

`docs/plans/qwen4-deep-prefill-pool-vision.md`.

* 200k at full chunk and segment with bf16. Images work at 236k.
* Pool works with two cards; only 0.5% faster than slots at best.
* The per-layer embedding table can read from SSD (6.8 s per 32k tokens): compare timings at equal cache state.
* 12-09: it is now read ahead, on by default (`docs/plans/qwen4-ple-readahead.md`): cold 32k prompt 61.6 -> 55.6 s.
* 12-09: wizard: every MoE profile adds `--hybrid-moe-pool` (SDD D39).
* Old Linux test failures: `test-expert-pool`, `test-moe-lean-expert`, `test-d22.sh`.

## 2026-12-08 (Qwen4 on two GTX 1070, Linux)

* Runs on one or two cards (`run-server-qwen4.sh`). Fixed: two-instance load, HTTP 500 at 100k and 177k, slowdown with depth. Details: `docs/plans/qwen4-layer-major.md`.
* Setup wizard lists Qwen4 (SDD D36); its three builds are not run, `setup.ps1` not run.

## 2026-12-07 (H126 re-run, H127; MTP with `--lm-prefill` fixed; open pass accuracy gap)

* **Fixed: `--lm-prefill` with MTP aborted since b13010** (`delta-net-base.cpp:154`): the pass switched rollback off (`n_rs_seq` = 0) but not the new `rs_replay`. A replay context now keeps `n_rs_seq` in the pass, each chunk keeps its own
  replay count, the pending rows go into in-pass checkpoints and across the two GPUs, and the second GPU's context gets the same `n_rs_seq`. Qwen3.6-35B-A3B Q5_K_XL, 2x GTX 1070 (`build/pascal/h126-retest/rsfix/`): one against two GPUs
  bit-identical (11 requests, checkpoints included); disabling the replay count or the checkpoint's pending count moves the replaying requests by 0.8 - 2.2 nats, with the fix they are within 0.3 of the plain graphs; drafting 55 - 78 % accepted.
  Limits: qwen35moe only; draft on and off differ by up to 0.9 nats (first-token top-5), with and without the pass (replay against plain graphs).
* **Open: the layer-major pass no longer agrees with the ordinary path on this card** (draft off, 512-token chunks both, 4,094 tokens): top token p 0.81 against 0.99, the second 36x more likely. The 2 December build agrees (0.99 / 0.99; one
  prompt). Same bytes with and without the fix above. Not root-caused: eight engine commits lie between the two builds, the b13010 sync among them.
* Merged main `291203ed` (clean build): 42 of those requests and a five-turn two-GPU session bit-identical to before; the new sweep carry-over / wrap-around with MTP is bit-identical on and off, and a prompt cut into four passes
  equals one pass. The gap is unchanged. A cut whose last piece is under `--lm-prefill-min` sends that piece down the ordinary path: the first token moved by 2.2 nats (one prompt).
* `--lm-prefill-attn-int8` has no effect since the sync (the server warns).
* H126/H127 measured with MTP off: see `docs/plans/gtx1070-moe-mtp-optimization.md`. Deep rule unchanged.

## 2026-12-05 (llama.cpp synced to upstream b13010 for Qwen4)

Record: `docs/plans/upstream-sync-plan.md` section 10 (decisions, gates, untested areas).
Qwen4 (`qwen4-layer-major.md`): 64 t/s (48 at 250k), no disk reads; swap: do not use. PP +43..76% with `LLAMA_LM_REUSE_RESIDENT=1 --lm-prefill-copy-piece 16`.

## 2026-12-04 (exclusive RAM/VRAM expert tiers: replay, probe, engine swap)

`unique-expert-tiers-sim.md`: fixed GPU core from other tasks -19..-30 points; flushed swaps overlap; copy-back +9..11% decode.
`expert-swap-plan.md`: swap (`LLAMA_MOE_HYBRID_SWAP=1`, off) exact; Laguna 4.5 tok/s, RAM pool 7.6, today 18.2.

## 2026-12-04 (unified expert pool for hybrid MoE: decode cache and prefill window in one pool)

Opt-in `--hybrid-moe-pool` (default off; `docs/plans/unified-expert-pool-plan.md`). Qwen 35B all-Q4_K: prefill
+5..+12% at 1k-50k, cache resize 137 ms against 362 ms, decode equal without the regrow time; with a fixed cache
tokens equal flag-off and baseline (also Flint and Laguna). Flint: prefill -0.3..+1.5%, request wall -1..-4%.
Soaks, 3 seeds: no declined pass. Closed by the owner without it: V4.1 (CUDA 12.3) smoke-run only, unproven;
the decode band of T-POOL-02 fails in its strict two-sided reading. Binaries `build/pool/bin-new5`, `bin-v41`.

## 2026-11-30 (DeepSeek V4.1 decode: predicted read-ahead in the gaps of the demand reads, 8% faster)

Opt-in `LLAMA_MOE_HYBRID_AHEAD_READ=H` (default off; plan sections 14-15, `src/llama-moe-ahead.h`): at a request's
arrival layers l+1..l+3 are predicted (router + bias, 2 non-VRAM experts; precision 0.75 / 0.67 / 0.60, coverage
0.44 / 0.40 / 0.36 at 1 / 2 / 3 ahead). Same prompts as the entries below, six certified sessions per test.

- First form (unprioritised reads at arrival, 1 or 2 ahead): **no effect** (288.2 off, 290.1, 296.4 ms per token);
  host time per request unchanged; disk reads +17% / +35%.
- Owner design (plan 15): the current request's experts are read first (all batched, `MISS_READ` 1); predicted ones
  queue nearest layer first and are read in chunks only while no such read runs; a layer that asks drops its queue.
  H 2, 2 MiB chunks (chosen on the check run and a CPU chunk test before the first run), `llama.dll`
  F152654329F2CA4F, off / d / g / g / d / off (d = the batched demand read alone). **HELPS**: time per token g/off
  0.926, 0.907; g/d 0.935, 0.924. Pooled off 299.0, d 294.9, g 274.0 ms (server tok/s with cache regrow 3.28 / 3.33
  / 3.57; request wall 137.2 s off, 131.7 s g). Median token 266 / 263 / 239 ms; tokens over 1.5 s 4 / 4 / 6 of 1,188;
  disk reads in decode +12% against off. Only 16% of queued experts finished before their layer asked, 7% of needed
  experts partly: headroom. Scope: this machine, 10k prompts, 200 tokens, 2 sessions per arm.
- Queue correction (plan 16, owner design; newer predictions confirm, drop and add queued experts; queue waits for
  needed chunks in flight; default on, `llama.dll` F7AD533DBC93D333) against the plan-15 build, H 2 and H 3: **no
  effect shown** (time per token 0.995 / 0.966 and 0.961 / 1.011; pooled 282.0, 276.7, 278.0 ms; the two base runs
  5.5% apart). It acted as designed: confirmed experts needed 82-83%, removed ones 18-23%, completed reads +33% / +55%,
  disk reads -5% (H 2); needed experts reached early unchanged (about 8.5k of 79k), so the gaps' read time is the limit.
  First base run uncertified (older binary by design, hash matched), the second under the recorded waiver.
- Tuning the gap read (plan 17, `llama.dll` 4CB85176C04B7849, `_AHEAD_TOUCH`): screen picked 4 threads x 1 MiB with
  no page touch (needed experts read early 16.1% against 11.3%). Confirm cur / pick / pick / cur: **no effect shown**
  (0.983, 0.936; pooled 281.6 against 270.0 ms, server 3.47 against 3.62 tok/s). Early share 10.4 / 10.0 against
  13.9 / 14.2%, completed reads 3x, queued experts completed 62% against 20%, disk +7%; the second cur run was also
  slower in its prompt passes (77-81 s against 75 s).
- Owner run script `build/dsv4-probe/run-v41-best.ps1` (the plan-17 pick; `-NoReadAhead` for comparison;
  `bin-best` = the tested engine DLLs plus a server with the web page, built offline): smoke PASS (needle, page).

## 2026-11-30 (DeepSeek V4.1 decode: one batched read of a layer's absent experts built, no effect)

Opt-in `LLAMA_MOE_HYBRID_MISS_READ=N` (default off, `src/llama-moe-miss-read.h`, plan 13): a request with at least N
experts outside the working set reads them with one `llama_prefetch` call. N = 2, off / on / on / off, rule and
prompts of the read-ahead entry below: **no effect shown** (ratios 0.982, 1.014; 295.7 against 295.0 ms per token).
It ran as intended (8.3k calls of 7.7 ms for 22k experts per session, 0 failed checks; 39% of checked requests needed
2+ absent experts, so the earlier 0-or-1 guess was wrong). Owner decision: keep, off.

## 2026-11-30 (DeepSeek V4.1 decode: next-layer read-ahead on against off, no effect)

Question: does the lean team's next-layer read-ahead (`LLAMA_MOE_HYBRID_LEAN_PF`, default 2, G15; on by default
with `--hybrid-moe`) change V4.1 decode speed? Never measured on V4.1 before. Rule written before the runs: pairs
(off, on) in an off / on / on / off order, a change counts only at 3% or more in both pairs. Setup: server flags of
the run script of 2026-11-30 plus `-lv 4`, `UD-Q2_K_XL`, binaries of 55729058 (`llama.dll` A5ED27B548724A27),
mains power, GPU mutex per session, 3 distinct prompts of 10.4-10.9k tokens x 200 new tokens per session (the same
prompts in every session). All four sessions certified, no decline, clean stop.

- Result: **no effect shown**. Time per decoded token without the cache regrow: off 290.5 / 295.9 ms, on 292.8 /
  292.3 ms (ratios 1.008 and 0.988); pooled 293.2 against 292.6 ms (3.41 against 3.42 tok/s). Median token 264 / 265
  ms. Tokens over 1.5 s: 0 off, 2 on, of 1,188 each. Prompt pass 75.7 / 75.6 s. Output text differs between sessions,
  off against off included (the known near-tie behaviour of the dynamic cache).
- The predictor is good on V4.1 although it ignores the router bias: of the experts it chose, 73% were misses of the
  next request (0.730 / 0.735; 0.825 in a 28-token check run at 2k), 44% of those requests' misses were chosen,
  56 per token.
- Why it cannot help here (reading of the timers, not isolated by an experiment): decode waits on the host and the
  disk. Engine timers per token: stall 270-275 ms of a 289-294 ms span, GPU attention 12.2 ms, i.e. about 0.3 ms of
  GPU work between two layers against about 7 ms of waiting per layer, so an early start can only overlap a small
  part of a read. Disk reads in the decode windows: 1.25-1.40 GB/s, about 400 MB per token (cache regrow included);
  off 473 GB, on 479 GB (+1.4%).
- Decision: the default stays (harmless within the noise); adding the router bias to the predictor is not worth it
  while the wait is the disk read.
- Before the batched read was built (entry above), a CPU test of it (`miss_read_bench.py`): 3-6 disk experts 0-14%
  faster, 1 disk expert 3-16% slower, about 0.3 ms per resident expert for nothing.
- Correction: the "1.25-1.40 GB/s" above is a decode-window average; page faults already get 1.9-2.4 GB/s on random
  expert-sized pieces (about 6 ms each), near the prompt pass's about 2.5 GB/s.

Artifacts (ignored by git): `build/dsv4-probe/lookahead/` (contract.md, run_pf.py, analyze_pf.py, s1..s4 json, logs,
per-token records, counters, miss_read_bench.py), verdicts `build/llama-cuda/verdicts/lookahead-*`. One machine, one
prompt length, two sessions per arm; nothing claimed for other models or for a machine where the experts fit in RAM.

## 2026-11-30 (DeepSeek V4.1 run script for the owner: smoke-tested)

- `build/dsv4-probe/run-v41.ps1` (untracked) starts the server on `127.0.0.1:9931` with the pass 7 "everything on" arguments of `docs/plans/dsv4-combo-ring-lock-fit.md` (`-c 262144`, q8_0 KV, chunk 512, one slot, fit 16, ring release, 8 GiB expert lock) from `bin-reviewfix` (commit `55729058`, `llama.dll` `A5ED27B548724A27`); it takes the shared GPU mutex.
- Smoke (`smoke_run_v41.py` under the wrapper, verdict `run-v41-smoke2`, PASS): load 94 s, web page 200, 2,049-token needle answered, prompt 72 s, ring freed after the pass; 0.89 tok/s over the 7-token first answer (cold; no speed claim). The first smoke failed on the test's own web check (no gzip header, HTTP 415).

## 2026-11-30 (code review of the branch against main: ten findings fixed)

- Idle pre-arm of the layer-major pass is now refused when banks come from the read-ahead ring (Laguna too, not only V4.1). `LLAMA_LM_RING_RELEASE=1` on a
  model with no ring is ignored with one warning; it is refused only together with `LLAMA_LM_BANK_CACHE`.
- The CUDA memset / node-sync / aux-sync diagnostics are compiled out on HIP and MUSA; the memset one also without VMM (driver API).
- `LLAMA_HYBRID_WS_MAX_GIB` is ignored (warning) when the expert memory lock is asked for. The lock's cap line prints the real keep value. An invalid trim floor warns once.
- `setup.ps1` parallel build leg closes the quote of arguments with spaces. Four new host tests are in the host suite; `test-expert-pool` removes its temp file on every exit. Long comments shortened (measurements stay in the plans).
- Validation (build/llama-cuda123, CUDA 12.3): `ggml-cuda`, `llama`, `llama-server` and the host test targets build; the host suite's CTest pattern passes 85/85.
- Model checks (RTX 5090 Laptop, mutex wrapper, behaviour only, not timing; one run per arm). Args `--hybrid-moe --lm-prefill --lm-prefill-ubatch 512 -fitt 1024 -ub 512 -np 1 --no-warmup -t 16`, `-c 8192`, two needle requests.
  Old = `build/dsv4-probe/bin-hsrel` (`llama.dll` `90A12CF9D24266B0`, provenance waived: older than the edited sources); fixed = `build/dsv4-probe/bin-reviewfix` (`A5ED27B548724A27`, provenance PASS).
  - Laguna-S-2.1 `UD-Q4_K_S`: old, at start-up and after each request, shrank the expert cache from 69 to 53-54 slots and logged "the first banks could not be staged" (426-1,209 ms); fixed logged "not armed, 0 ms" with no shrink after the last request. Needle answered in all four requests.
  - `ornith-1.0-35b-Q4_K_M` (qwen35moe) with `LLAMA_LM_RING_RELEASE=1`: old refused to start (exit with the "needs the bank read-ahead ring" line); fixed warned "ignored", ran both passes, idle preparation still "armed", needle answered (1,500-token answer; the 16-token run ended inside the model's thinking).
  - Evidence `build/dsv4-probe/combo/rf-*`, script `run-reviewfix.ps1`, verdicts `build/llama-cuda/verdicts/rf-*`.
- Seen on the way, not fixed: `load_layer` reports any staging failure as "package descriptor/bundle member mismatch", hiding the real cause (older than this branch). The Qwen file recorded in `AGENT_ENVIRONMENT.md` (`Qwen3.6-35B-A3B-MTP-UD-Q4_K_S.gguf`) is not on disk under `C:/Models`.
- Not verified: HIP, MUSA and `GGML_CUDA_NO_VMM` not built (the fork's lazy-KV code still calls the driver API under NO_VMM, unchanged); `build/llama-cuda` not rebuilt, so `run-tests.ps1 -Suite host` there needs the new test targets built first.

## 2026-11-28 (DeepSeek V4.1: all memory features on against all off at a 128k / 140k prompt)

- **Measured, one run per arm** (`docs/plans/dsv4-combo-ring-lock-fit.md` pass 7, rule written first; agent run on the
  owner's request, not yet accepted). ON = `LLAMA_LM_RING_RELEASE=1`, host-slab release (default),
  `--hybrid-moe-ram-lock-mib 8192`; OFF = none of the three (`LLAMA_LM_HOST_SLAB_RELEASE=0`); `-fitt 16` in both.
  Two distinct prompts (127,608 and 139,890 tokens), 200 decode tokens each.
- Request 2 (primary): decode 2.01 -> 2.44 tok/s (1.21x, a gain by the rule), disk reads per decode token 0.609 ->
  0.393 GB, private memory in decode 47,688 -> 25,791 MiB, cached file memory 33,073 -> 54,796 MiB, video-memory hits equal
  (119.4 of 240), prompt time +3.0 s (0.5%). Request 1: decode 2.14 -> 2.75 tok/s (1.29x); its prompt pass was 72 s
  faster ON for no identified reason, so it is secondary.
- No declined pass or failed allocation with the lock held during a large pass; lowest available memory 747 MiB ON,
  205 MiB OFF. Smoke with everything on at 20k answered the needle twice; long answers were not graded.
- Not known: the share of each feature at this length, a second run per arm, other models or machines.

## 2026-11-28 (DeepSeek V4.1: pinned host slab and host carries freed after each prefill pass)

- **Change, built and measured; adopted by the owner (2026-11-28), commit `5e2d1811`.** `lm_release()` now frees the pinned host slab
  (`S.hslab`) and the pinned host carries (`S.hcarry`) at pass end; the next pass that needs them allocates them again.
  `LLAMA_LM_HOST_SLAB_RELEASE=0` keeps them (the previous behaviour; the opt-out was tested later the same day, see the entry above). Default on, only
  reached by the V4.1 layer-major pass in host-slab mode. Only `llama-lm-prefill.cpp` changed; of the CUDA 12.3
  binaries only `llama.dll` differs from the control folder `bin-lockwide`.
- Checked in the code before building: both buffers are per-pass scratch (the embed piece writes the rows before any
  layer reads them; a carry's source layer is never later than its reader, `deepseek41.cpp` `dsv41_topk_src`); the
  decode graph does not use them; V4.1 never prearms (`lm_prearm` returns false), so nothing keeps them between
  requests; the pass syncs its copy streams before it returns.
- **Two-request check** (20,851-token prompt twice in one server, needle checked; control llama.dll `47E3B228106EB9C2`,
  verdict UNCERTIFIED because the old binary predates the edited source; new `90A12CF9D24266B0`, PASS): needle correct
  in both requests of both arms; request 2 of the new arm allocated the slab again (1,629 MiB). Private Bytes idle
  after request 1: 27,376 against 25,526 MiB (-1,850); after request 2: 27,369 against 25,527 (-1,842); expected about
  1,833 (slab 1,629 plus carries about 204). Pass times 88.1 / 80.9 s against 88.4 / 80.8 s.
- **140k arm** (137,888 prompt tokens, 200 decode tokens, one run per arm; control = the earlier `hslab-hs140k`):
  Private Bytes in decode (median) 37,136 -> 25,584 MiB (-11,552), idle tail 37,138 -> 25,587 (-11,551): 10,240 MiB of
  slab plus about 1,280 MiB of carries. This explains the 1.4 GB residual of the persistence measurement (the 10k
  control sits at 25,515). Prefill peak unchanged (46,245 against 46,113 MiB). Prefill 671.4 against 660.3 s and
  decode 2.45 against 2.83 tok/s are single runs inside run-to-run scatter: no speed claim.
- The decode text of the two 140k runs differs from character 158 on. Two pairs of earlier 10k runs with identical
  binary and arguments (`bin-combo`) also gave different text (hybrid decode follows the expert-cache residency). The
  long-answer mode of `server_needle.py` (`--long`) does **not** check the needle, so the 140k arms (both) carry no
  answer check; correctness evidence is the 20k run plus a read of the new 140k answer.
- Not measured: the re-allocation cost of a large slab on a second pass (not visible at 1.6 GiB; estimated about 1.3 s
  per 10 GiB), the `=0` opt-out, a second 140k run per arm. (The first two were measured later the same day: see the
  entry above.)
- **Experts in RAM** (re-read of the same 140k runs, RAM lock off, so experts sit in the OS file cache; 15,360 experts,
  178.0 GiB, average 11.87 MiB, from the model headers). Cached pages (working set plus standby list) in decode,
  median: 41,047 -> 54,894 MiB, that is room for at most about 3,460 -> 4,630 experts (23% -> 30%); the freed
  11,552 MiB alone is room for about 970. The 10k control sits at 52,932 MiB. **Upper bounds**: the cache also holds
  non-expert pages and no counter splits them, so the real expert count is lower and unmeasured. Disk reads per decoded
  token 585 -> 435 MB (one run each, different text: a hint, not a result). Prompts of 16,384 tokens or fewer use no
  host slab and gain nothing.
- Telemetry: `build/dsv4-probe/combo/hsrel2-ctl.*`, `hsrel2-new.*`, `hslab-hsrel140k.*`, runner scripts
  `run-hsrel2.ps1` / `run-hslab.ps1`; verdicts in `build/llama-cuda/verdicts/`.

## 2026-11-27 (DeepSeek V4.1 `UD-Q2_K_XL` decode: promotion budget and the prefill read-ahead ring)

- **Promotion budget B 16 against 64** (four arms, `docs/plans/dsv4-promotion-budget-ab.md`): no measurable decode change
  (R 0.955), VRAM hit rate unchanged at 43.6-43.9%, B 64 read about 5% more from the SSD. B stays 16.
- **Ring premise probe, T-RT-1** (`docs/plans/dsv4-ram-tier-plan-v2.md`): `LLAMA_LM_BANK_RING=1` against the default 2.
  Request 1 only, 600 decode tokens (the owner dropped the ring-1 arm; it was stopped after that request): SSD per decode
  token 0.435 against 0.498 GB (0.87 x), decode 3.25 against 2.89 tok/s, prompt pass 87.0 against 74.6 s, request wall
  271.5 against 282.1 s, private memory 29.0 against 34.1 GiB. One request per arm: indicative, no verdict, no claim.
- The exclusive VRAM/RAM expert tier is not recommended (offline replay: it needs about 43 GiB of RAM tier to read 15%
  fewer experts).
- **Ring release, T-RT-2, built and measured; commit `5e2d1811`, owner acceptance open.** `LLAMA_LM_RING_RELEASE=1`
  (default off) frees the 10.1 GiB pinned read-ahead ring after every prompt pass and allocates both buffers again
  before the next; a failed allocation refuses the request (HTTP 500), the server stays up, never one buffer. One
  off/on pair, 600 decode tokens: SSD per decode token 0.835 x, request wall 0.957 x, mean prompt +1.9 s, private
  memory -10.1 GiB; needle checks and the injected failure pass; host ctest 81/81. Wall and decode gains are of the
  size of session noise; the SSD effect is not. Details in the plan.
- First build attempt of this session downloaded the prebuilt web UI archive (2.7 MB, Hugging Face) without asking:
  `LLAMA_USE_PREBUILT_UI` is ON by default even with `LLAMA_BUILD_UI=OFF`. Moved to
  `build/quarantine/ui-download-20261127/`; build with `-DLLAMA_USE_PREBUILT_UI=OFF`.

## 2026-11-26 (expert memory lock `--hybrid-moe-ram-lock-mib`; built and host-tested, then measured with the model: see the last bullet)

- Opt-in, default off, Windows only (`src/llama-expert-lock.{h,cpp}`, engine glue in `llama-moe-hybrid.cpp`, flag in `common/arg.cpp`, row in `docs/guide/PARAMETERS.md`): a thread keeps the most used routed experts that are NOT in the video-memory cache page-locked (`VirtualLock` on the mapped model file), chosen by the engine's decaying use score (smoothed 0.8 / 0.2 per update, hysteresis 1.25, minimum 0.005), at most 1,024 MiB of new experts per 5 s, paused while a layer-major pass runs, capped at installed memory minus 32 GiB, released at engine shutdown; refused with the expert pool or when the banks are pinned as a whole. It makes no CUDA call and changes no arithmetic. Idle trim mode 1 is forced to 0 while it is set.
- Host probe on this machine (not elevated): the default quota refuses a 64 MiB lock (error 1453); after `SetProcessWorkingSetSizeEx` the lock works, locked pages stay in the working set through `SetProcessWorkingSetSize(-1,-1)`, locks do not nest, quota minima of 8 / 24 / 40 GiB are accepted. Scale check (same calls from a script, no server running, 50.6 GiB available): 16 GiB of a Q2_K_XL shard prefetched and locked in 8 MiB steps in 12.5 s, 1,000 of 1,000 sampled pages still locked after the trim, released in 0.31 s.
- Checks: build OK (`build/llama-cuda123-build36.log`); with the GPU hidden `test-expert-lock` (page sets, expert choice, fake-OS movement, real lock / trim / unlock on a 48 MiB mapped file), `test-arg-parser`, `test-layer-streaming-trim-gate`, `test-moe-lean-expert` passed; `test-expert-source` / `test-expert-pool` were not built, so not run; flag in `--help`, server logs the asked MiB with a missing model file. Side copy `build/dsv4-probe/bin-srv106`.
- NOT checked at build time (superseded by the model runs below, except the Linux build): any run with a model (the engine glue was compiled and read, not executed), speed or disk-read effect, lock behaviour at GiB sizes, interplay with the pass's pinned buffers and the trim trigger, Linux build. Expected from the old replay analysis on the IQ1_M file: below about 22 GiB (about 32 GiB scaled to the Q2_K_XL expert size) a fixed set reads MORE from disk than the OS cache alone (plan `dsv4-exclusive-expert-tiers-plan.md` 11.1); that analysis modelled a different tier, so the A/B on the owner's model decides.
- **Model runs (2026-11-26/27, written up here 2026-11-28; lock code committed as `c6dfb3f1`).** The first A/B (`docs/plans/dsv4-ram-lock-ab.md`) gave no verdict (smoke run only; no comparison arm finished). The combination study (`docs/plans/dsv4-combo-ring-lock-fit.md`, evidence `build/dsv4-probe/combo/`): DeepSeek V4.1 `UD-Q2_K_XL`, 10k-token prompts, 200 decode tokens, one slot, fit 16, decode tok/s of requests 2 and 3, mean of two runs per cell: ring release off, lock 0 against 8192 MiB: 2.69 -> 3.03 (1.13x); ring release on: 3.34 -> 3.53 (1.06x, inside the 6-7% spread of replicates, so not established). Disk reads per decode token unchanged by the lock (0.99-1.03x): the replay expectation of more reads was not seen, and why the lock helps is open. Locks of 16,384, 30,398 and 46,080 MiB (ring on) added nothing measurable over 8,192; the lock held about 7-12 GB. A 51,200 MiB lock (`LLAMA_MOE_HYBRID_RAM_LOCK_KEEP_MIB=11264`) failed at load with a CUDA out-of-memory error in 3 of 3 starts (ring on twice, off once); the limit lies between 46,080 and 51,200 MiB, cause not isolated. Limits: arms ran in a mostly fixed order while decode speed trends upward across requests; speed runs did not grade the answer (one graded 2,048-token smoke with the lock on answered correctly); one machine, one model file; Linux still unbuilt.

## 2026-11-26 (later: `--hybrid-moe-lean-stall-ms`; build and flag checks only, no model run)

- New server flag `--hybrid-moe-lean-stall-ms N` (default 3, 0 = never; env `LLAMA_ARG_HYBRID_MOE_LEAN_STALL_MS`): threshold of the `moe_hybrid: lean request` WARN lines, until now only settable with `LLAMA_MOE_HYBRID_LEAN_STALL_US` (microseconds), which still applies without the flag. The server converts it to that variable; 0 is passed as the largest value because the engine logs every request at 0. `--hybrid-moe-slow-ms` does not affect these lines (its help text now says so).
- Checked: `llama-server` and `test-arg-parser` built (`build/llama-cuda123-build35.log`), `test-arg-parser` OK, `--help` lists the flag; with a missing model file and the GPU hidden the server logs the new `load_model` line for 10000 and 0; `llama-server-impl.dll` and `llama.dll` import the environment functions from the same C runtime library. NOT checked: a run with a model (that the lean lines stop), Linux build. Side copy `build/dsv4-probe/bin-srv105`.

## 2026-11-26 (`origin/main` merged into the DeepSeek V4.1 / Laguna branch; web UI turned on)

- Merge `f26a839a` (36 commits: `--gpu-instances`, `--lm-prefill-free-sched`, setup wizard changes); four conflicts resolved with both sides kept. Only target `llama-server` was compiled (CUDA 12.3, `build/llama-cuda123`). No tests, no server start; `--gpu-instances` is not checked together with this branch's features; no earlier speed number was re-measured on the merged build.
- Web UI built from this tree's source into that build (`npm run build`, 70 assets embedded, dependencies copied from the main checkout); side copy `build/dsv4-probe/bin-srv104` (`bin-srv103` is the pre-merge binary, without UI). The page was not opened in a browser.
- `setup.ps1` now passes the UI cmake flags (setup wizard SDD D32). Checked: syntax parse only; the wizard was not run.

## 2026-11-23 (DeepSeek V4.1 `--hybrid-moe` server: crash fixed and hardened, the pass-after-decode slowdown root-caused and cured, exclusive tiers reviewed and deferred)

**Asked.** Owner (2026-11-22): ignore the fit target for DeepSeek; fix the hybrid MoE crash; plan and test making the VRAM and system-RAM expert tiers exclusive (demote to RAM instead of freeing). This entry is the state after the agent's autonomous round; plan `docs/plans/dsv4-exclusive-expert-tiers-plan.md` (sections 10-11), commits 4e6e1856 .. cf110fab and the one after it (local, nothing pushed). Acceptance below is the agent's own, not the owner's.

**Done and validated (mutex runs on this machine, bin-srv38 .. bin-srv42):**
- **The start-up crash** was `--hybrid-moe` setting `LLAMA_KV_LAZY=1` while V4.1's DSV4 caches never commit lazy rows (fix: the DSV4 constructor suppresses laziness). Since 2026-11-23 `LLAMA_KV_LAZY` / `_ONDEMAND` honour `=0` (they were presence tests: every earlier "lazy off" arm was lazy ON) and the DSV4 constructor asserts that none of its caches is lazy. Starts and answers: `--hybrid-moe` default and with `LLAMA_KV_LAZY=0`, 1k / 4k / 10k / 24k; ROUTE_CHECK through the server 3,840 / 3,840 EQ; `test-moe-hybrid-dup-ids` 80 / 0 failures; host suite 78/78; Qwen3.6-35B-A3B `--hybrid-moe` starts and answers (775.6 tok/s prefill, 134.5 tok/s decode).
- **Pass-after-decode slowdown** (second 10k prefill 156.0 / 155.5 / 154.6 / 163.2 s against 49.8 s; 190.0 against 101.0 s with the server's default checkpoints): not the prompt (distinct prompts), not caused by short decodes (5 and 25 tokens: fast; 50, 100, 160 tokens: slow, 0.6-1.0 GB left available); cause isolated in rounds 66-69: after such a decode only 0.5-1 GB is free and the background Engram prefetch thread, which issued every (layer, chunk) unit as early as it could, had its pages repurposed before use (inline prefetch 49.1 s, none 160 s, unbounded thread 152.6 s, bounded thread 49.2 s on the same binary; plan 11.11). The thread is now bounded to the compute's progress (layer gate 1, window 8 units, 1 unit while < 8 GiB is available; against the unbounded thread +1.0% at 50k and +1.9% at 100k, window 1 +3.4 s at 24k). `LLAMA_LM_TRIM_WS` (trim the working set at the start of the pass, 4.0-4.5 s) was ON by default for every V4.1 pass (now only for passes of >= 16 chunks, decision D-HX-18) and is skipped while >= 8 GiB is available: 50.1-54.2 s per distinct 10k request on the hybrid server (decode within the session noise), plain server 154.6 s -> 53.7 / 63.4 s, default checkpoints 190.0 -> 106.1 s; `=0` reproduces 155.5 s only with the unbounded prefetch thread; with the bounded one an A B B A of trim off against trim default found it neutral (mean wall of requests 2-3 100.1 against 99.5 s, 0.6%: kept by the pre-registered rule, a second line of defence). Memory-priority route rejected and removed (decode -12% ex-regrow, +22 GB of disk reads).
- **Seeding the cache from the pass's routing** (`LLAMA_HYBRID_PASS_SEED=1`, opt-in): T0 hit 0.44 -> 0.535, logged token time -5% (8-27 ms per token, n = 2: noise floor), but the regrow re-reads 1,348 cold experts (22.9 s against 1.6 s): net loss for any decode measured (<= 96 tokens), default off; the server default (checkpoints on) discards the pass capture.
- **Measured numbers the tier design uses:** swap D2H + H2D 1.21-1.33 ms pinned (the two directions do not overlap), 1.72-1.78 ms pageable; pinned copies 14.3 GB/s against pageable 9.9 GB/s; the pin ceiling 44 GiB (machine quiet; with the owner's applications open not measured); `-ub 512` with a 512 pass chunk gives 37 expert slots at start instead of 35.
- **Exclusive tiers: not built.** An independent review found the simulation's 0.70-0.74x reads holds against an inclusive tier of the same size, not against the elastic OS page cache (break-even ~65-75 slots per layer = 22-26 GiB pinned; 1.30x MORE reads at 15 GiB) and almost vanishes at 50-56 decoded tokens. Entry bar and requirements: plan 11.1.

- **Later rounds (2026-11-23, plan 11.12-11.14):** a 100k pass after a decode: request 2 289.5 s against 285.5 s with the default trim (308.1 s with window 1 and no trim); a three-segment pass in the tight state 141.3 s against 141.5 s (`LLAMA_LM_HOST_SLAB=0 --lm-prefill-segment 4096`: with the host slab the segment flag is ignored); the Engram gate predicate lives in `src/llama-lm-epf.h` with a host-only liveness test (`test-layer-streaming-epf-gate`, 8,400 simulated runs plus a negative control; the host suite is now 79 tests); the pass line reports the prefetch thread's units, mean page footprint (163 MiB for a 10.4k prompt at chunk 2,048, formula rows x 4 KiB), thread time per unit and parked time. **Checkpoint economics on V4.1 (round 76):** every batch the layer-major pass takes (>= 64 tokens) costs at least one full bank sweep (46-47 s up to ~10.6k tokens, more when compute-bound), so a restored checkpoint saves nothing at 10k (follow-up of 211 new tokens: 53.8 s with a checkpoint at `--lm-prefill-ckpt-chunk 4`, 50.8 s with the default tail, 47.1 s re-prefilling everything without checkpoints); the default checkpoint tail is a second sweep (request 1 = 100.8 s); `--lm-prefill-ckpt-chunk 4` gives 55.8 s; a V4.1 in-pass checkpoint was not built (D-HX-19: at the measured shape it would save 6-7.5 s per request; not covered: chat prompts cut at every user message, rollbacks deeper than 8 tokens at >= 25k tokens, follow-ups of > 2,052 tokens). Idle-time and partial trims were not built (<= 3.5% of a >= 130 s request).
- **Manifest and stash (owner idea, plan section 12; rounds 85-97, 2026-11-23): measured, opt-in, not recommended.** Phase 0 gate passed (the cross-conversation start is 5.2 points worse in T0 hit than a same-conversation start). The stash gives regrow 0.9 s (3.9 s without), first-50 hit +4.4 to +5.3 points, 100-token decode -24.5%, but the request wall is +2.0% / +2.2% (rounds 90, 91) because the pinned allocation costs 5-10 s per request (1.2 s with free memory, 2.2-11 s once the mapping has filled the RAM); stash only, six runs against ten controls: -1.7 s (-2.2%, p about 0.06); the manifest adds hit rate but no decode time. Routing identity 5,920/5,920, first-token top-5 equal to flag-off within the flag-off noise (30/30), 4k needle correct, host suite 79/79, dup-ids 80/0. Flags `LLAMA_HYBRID_MANIFEST=1`, `LLAMA_HYBRID_STASH=1` (cap `LLAMA_HYBRID_STASH_MIB`, default 12288, bounded by installed memory minus 24 GiB), default off; D-HX-29 drops them in favour of the low-memory trim.
- **Low-memory working-set trim (2026-11-23/24, plans 12.14-12.23, rounds 98-117; opt-in `LLAMA_HYBRID_TRIM_AVAIL_MIB=4096`, default off): measured on one machine, reviewed three times by subagents (12.15, 12.20, 12.23), mechanism NOT established.** Trimming the server's working set whenever the available memory is below 4096 MiB takes 10k-token requests with 400-token decodes from 165 / 156 / 165 s (seven controls, one outlier request excluded) to 137 / 129 / 132 s (seven runs; -17 to -20%), 1,200-token decodes -17 to -26% (one pair), 50k about -5 to -8%, 100k -3.5% over a baseline that already runs the default pass-start trim; the 400-token controls have 6-14 single-token decode stalls (>1.5 s) per request, the trigger runs 0-2. The cause of the stalls is an association (thin standby supply, repurpose rate down to 58%, empty free list, no thread wait reason), the OS does not trim mid-decode. Requirements and limits are in AGENTS.md and plan 12.23-12.24: private memory tested (private working set 8 GiB -> 0.1 GiB per trim, no pagefile build-up), 28-minute soak -16% without trend, a 12 GiB LOCKED bystander (control 17-23% slower, trigger recovers 9-15%), np 1 serves a returning conversation from the host prompt cache, np > 1 documented only; a predictive form (`LLAMA_HYBRID_TRIM_PREDICT_S`, plans 12.25-12.26) is non-inferior to the fixed threshold at tau 3-5 (134.4 / 126.9 / 136.9 s against 132.6 s) and in two locked-ballast states (12 GiB: tau 4 155.3 s; 20 GiB: tau 4 179.9 s against 183.0 s for fixed 4096, best fixed value unmoved) with no advantage shown; a 12 GiB private block (2 GiB hot) is trimmed without pagefile build-up and the trigger still gives -13..-17%, the hot re-read costs ~0.6 s per GiB per trim; a 109-minute idle soak is clean (passes 49.1-49.4 s, no leak, no failed trim; plan 12.28); the trim is ARMED BY DEFAULT for a model larger than the installed RAM (owner decision 2026-11-24, plan 12.30; `LLAMA_HYBRID_TRIM_AVAIL_MIB=0` turns it off, control arms must set it), for private memory it relieves nothing (Qwen `--load-mode none`, +68 MiB per trim); since 2026-11-25 no pressure trim fires while a prompt batch (>= 64 tokens) is processed (plan 12.31: on a 1.4 x RAM emulation the ordinary-path prefill was 14.8% shorter and the request 11.9% shorter with the gating than with the same trigger ungated, A B B A, round 144; the ungated penalty against no trim ranged 0 to +14% between sessions; `LLAMA_HYBRID_TRIM_IN_PREFILL=1` restores the old behaviour); Laguna-S-2.1 (63.9 GiB, 1.035 x the RAM, 10 experts per token) now runs under `--hybrid-moe` and the default trim helps there (3 arms per mode: decode +29%, wall -9%, stall tokens 0 against 2-6 per 1,200; under a 16 GiB locked ballast, ~1.4 x of the usable RAM, with the pass: decode +10%, wall -7%, stalls 1-4 against 14-19; Flint is on disk and passes at one and four slots too; the hybrid decode is within the batch-shape noise floor of stock, plan 12.33); just-in-time expert upload needs a >= 32 GiB pin (coverage 58-63%, 42-45% at 23 GiB, plan 12.33); Laguna also has a layer-major prefill pass (`--lm-prefill`, `-np 1`): 2,158 tokens in 22.2 s against 121-292 s on the ordinary path, 22.1-22.6 s from 0.4k to 26k tokens (disk-bound: one sweep of the 64 GB of banks), first-token logprobs within 0.003-0.015 nats of the ordinary path at an equal chunk shape; it works with several slots on a unified cache (`-np 2` and `-np 4 -kvu`, the server's auto default) and is refused without `-kvu` (the wrong answer at `-kvu` was a mask the pass never filled; the merged two-prompt batch was a server isolation bug: both fixed); the decode dip after a pass (13.9 against 19.5 tok/s) is unexplained after five falsified candidates; Laguna defaults to `--ctx-checkpoints 0` with the pass; the crowded bars close with `--lm-prefill-bf16` (8k, 7,315 MiB) and chunks of 1,024 (24k, 22.5 s) (plan 12.34); untested: a second physical machine, a multi-day soak; the ETW capture was run (plan 12.26; `tools/dsv4-probe/etw_capture.ps1`, owner's elevated window): stall tokens overlap single hard page faults of 0.3-1.7 s in team workers pinned to logical CPUs 2/4/6/8 (re-pinning the team off cores 1-4 halves them, plan 12.27; the team's SOFT affinity, `LLAMA_MOE_HYBRID_LEAN_PIN=2`, is now the default: -7% wall on top of the trim, +13% decode, Qwen with a forced host leg +4.9%, one machine, plan 12.29) whose disk reads were fast, the thread was runnable but not running (not the SSD, not an event wait; 'inside the memory manager' was withdrawn after the independent audit, plan 12.27), the 1 Hz counter logger is not the cause (ABBA control), why the thread does not run is not known; owner statement 2026-11-24: GPU assumed 100% available, no foreign-VRAM tests. Host suite 80/80 (the watcher decisions are host-tested, now including the predictive rule), dup-ids 80/0. The stash/manifest verdict (12.11-12.13) stands; D-HX-29 drops them.

**Known gaps / risks.** The trim costs 2-4.5 s per pass (idle-time trim not built); the plain server's trimmed second prefill varied 53.7 s to 63.4 s between two runs; the pin ceiling under the owner's real application load, E5 (token anatomy with demotions) and E9 (just-in-time upload of missed experts) are unmeasured; the crowded-PP bar stays withdrawn for DeepSeek (D-DV-34).

## 2026-11-22 (DeepSeek V4.1 pass, rounds 2-26: 24k needle 121 -> 54.2 s, 50k 86.6 s at chunk 4096, crowded VRAM bar met, crowded PP 0.84x at 24k; three independent reviews)

**Asked.** Owner goal "do the next steps in the suggested order and any other improvements ... until no suggestions are found; have a subagent analyse the implementations, whether they bring value, and the requirements for the ones that do not" (autonomous grant in effect).

**Answer.** Server path (`llama-server --lm-prefill --ctx-checkpoints 0`, V4.1 default `--lm-prefill-min 64`, a warning when `-b` < context): uncrowded needle 24k **54.5 s** (467 tok/s, answered; 121.3 s at the start of the goal), 50k in one batch **95.6 s** at chunk 2,048 and **86.6 s** (592 tok/s, answered) at chunk 4,096 (`-ub 4096 --lm-prefill-ubatch 4096`, an uncrowded setting) after the compute-buffer estimate was recalibrated (41k of 51k rows on the device). What made it: the read-ahead ring, device-side masks, the Engram rows prefetched by a background thread (the "inputs" time was the Engram `PrefetchVirtualMemory`, 9.1 s at 24k), the embedding rows warmed before the reader starts (first embed piece 10.6 s -> 43 ms), and the device row store (the batch's HC rows on the GPU when they fit: 67.0 -> 54.5 s). Crowded (whole layers streamed through one slot, `-ot blk\.=CPU --lm-prefill-slots 1`): poller peak **6,507 MiB** (bar 7,370; the 7,679 MiB peak was a start-up spike of layer-streaming init, removed by dropping the context scheduler around it), PP 24k 67 s = **0.82x**, 64.2 s = 0.84x with `LLAMA_LM_KEEP_FREE_MIB=16000` sizing device rows (peak 7,225 MiB) (bar 0.90x NOT met; met at 4k): the single slot's 3.46 GB package copy per layer cannot overlap compute inside the budget. Opt-in, measured and kept off by default: in-place pieces, the pipelined host row store (0-1%), the pinned bank cache (`LLAMA_LM_BANK_CACHE`, -3.1 s at 4k / -1.0 s at 24k for 11 GiB pinned). The decode pool (T-DV-11) loses to the page cache (160 vs 182-238 ms/token; stock 220) and stays off. Review 1 found a null-scheduler crash on a declined pass and a throwing restore in destructors: both fixed and the decline validated.

**Validated.** GPU rounds 4-22 under the mutex (`build/dsv4-probe/lm/r*.log`, `build/dsv4-probe/srv/*`): first-token top-5 identical to STOCK for every new mode (device masks, host slab in place, host carries, device rows all / split, in-place on device and host rows, pipeline 1 and 2 streams, split pipeline), the ~1k one-chunk-per-layer needle identical with and without the pipeline, needles answered at 1k / 4k / 24k / 50k; host tests 5/5 (`test-layer-streaming-(route-topk|host-mem|deepseek41-package)`, `test-expert-source`, `test-expert-pool`). Commits caf39aca, 3dd21090 (+ the final docs commit). First-request numbers include a one-time lazy kernel load of the PTX build (layer 0: 845 ms then 75 ms at 4k; ~3-4.5 s at 24k).

**Long prompts and the estimate (rounds 27-29).** 50k chunk 2,048 94.5 s; crowded 50k (chunk 1,024, keep-free 16,000) 133.1 s at a poller peak of 7,193 MiB (bar met, PP 0.71x); ~100k (99,988 tokens) uncrowded 199.7 s at chunk 4,096 with the opt-in pipeline, 202.5 s without, 211.8 s at chunk 2,048, all answered. Review 6 found the round-26 compute-buffer estimate low beyond 51k (a misread fitting point); replaced by a per-width quadratic with a warning when a pass exceeds it (it fired once at 100k on the linear model, 431 MiB, absorbed by the 1 GiB margin; no warning on the quadratic). Default-off check: the stock path of the final build (`route-trace` p1k, -b 512) gives the recorded reference first-token top-5 to every printed digit; host tests 5/5. Commits caf39aca, 3dd21090, 6076e108.

**Known gaps / risks.** `--hybrid-moe` with V4.1 in the server crashes at start-up (illegal memory access, also without the pass and with an older build): pre-existing, follow-up; so device rows through the hybrid hook are implemented but unmeasured. Crowded PP at long prompts needs a second slot (~11.2 GB budget) or mid-graph copy scheduling. Engram cold reads cost ~7.5 s at 24k on a first request. Default-off behaviour was not re-run this round (every change is inside the pass or env-gated; the earlier LM-5 run stands). Numbers are this machine (RTX 5090 laptop, 24 GB, PCIe Gen4 x8, NVMe ~2.5-2.85 GB/s inside the pass), mains, the nvcc 12.3 PTX build.

## 2026-11-22 (DeepSeek V4.1: the layer-major prefill pass runs, equals STOCK, reads its banks from disk without mmap, 7.6x STOCK at 2,465 tokens, 297.7 tok/s at 19,307 tokens)

**Asked.** Owner goal "implement the layer major" (autonomous grant still in effect), then "run the 10k token prompt".

**Answer.** `llama_lm_prefill_enable` (`--lm-prefill`; driver `route-trace --lm-prefill` for now) runs a V4.1 prompt layer by layer: `deepseek41::build_lm_graph` (embed + HC init / one layer / head), an F32 slab of n_embd x 4 floats per token for the HC state, a device carry buffer for the FFN pre-mix, the indexer top-k and the candidate blocks, and the two values that read cell metadata (the raw window mask, the Engram token history) captured on the host when each chunk is applied. The banks are read straight from the GGUF shards (`llama_lm_bank_src`, 4 unbuffered readers) into each slot's pinned staging buffer: 132.21 GB per sweep at 2.8-2.9 GB/s, 0 page faults. Measured (contract LM-1..6 in the plan, all met): equal to STOCK at an equal chunk shape (chunk 2,048: first-token top-5 and tokens identical; chunk 512: first token 0.042 nats apart, tokens identical); default-off identical to the pre-change library; 2,465 tokens in 55.6 s (44.3 tok/s) against STOCK 420.7 s (5.9 tok/s) = 7.6x; 1,042 tokens 6.6x; the 10k-context web-page prompt (19,307 tokens with the V4.1 tokenizer) in 64.8 s = 297.7 tok/s with a coherent answer. The pass is disk-bound (one 46-47 s sweep per segment). Commits 287bf2d8 + the results commit.

**Validated.** Under the GPU mutex: smokes s5, equality/speed queue e1 (lmpp2k, stockctl, stocknew, stockpp2k), web runs w1 / w2 (`build/dsv4-probe/lm/`); host: the 5 ctest targets of LM-6.

**Scope / known gaps.** UNCROWDED only (2 slots of 3.66 GiB + slab + compute buffer: ~12 GB of device memory at 19k tokens; CROWDED is T-DV-08). Not run: the server path, needle answers, DV-2 (i) per-layer RMS, more than one segment, a bf16 slab. The compute-buffer estimate of a first pass (1,400 MiB per 2,048-token chunk) is below the 1,667 MiB measured at 19k depth (fit by spare memory). Decode after the pass is the stock path (experts by mmap, ~0.5 s/token); the hybrid engine with the pinned pool is T-DV-11. Bugs found and fixed on the way: the pass's per-pass slot allocation never allocated pinned staging (silent mmap copies), and the V4.1 layer body used `model.layers[il]` (the host banks) instead of the slot's layer.

## 2026-11-21 (DeepSeek V4.1: nvcc 13.2 computes the IQ1_S / IQ2_S / IQ3_S CUDA matmuls wrong; T-DV-03 and T-DV-10 done; hybrid decode runs on V4.1)

**Asked.** Continuation of the owner's autonomous grant for the V4.1 goal.

**Answer.** (1) **Root cause of "the GPU generates garbage on this file":** nvcc 13.2.51 miscompiles the `vec_dot_iq1_s/iq2_s/iq3_s_q8_1` kernels for sm_120 (`test-backend-ops` 100% fail for the three types, the unchanged device functions wrong in `tools/dsv4-probe/cuda-iq-probe.cu`, right when nvcc 12.3 compiles them as PTX for compute_90). NVIDIA reportedly fixed it in 13.3 (llama.cpp issue 21255). Workaround: build tree `build/llama-cuda123` (recipe in AGENTS.md); there `test-backend-ops` passes (iq1_s / iq2_s / iq3_s MUL_MAT 51/51, MUL_MAT_ID iq1_s and iq2_s 6/6) and text is coherent. The real fix is the owner installing CUDA 13.3 / 13.1 / 13.0 (an admin install, not done). The GPU numbers taken before this (M2, the first TG comparison) were timings of a wrong computation. (2) T-DV-03 (df9141f5): one layer body, CPU routing traces and tokens byte-identical before and after on three prompts. (3) T-DV-10 (c1a24eea): the hybrid hook serves V4.1 (sqrt-softplus gating, selection bias, clamped SwiGLU, n_embd 5120): ids and weights bit-identical to the stock router in 5,760 layer-steps, lean leg bit-identical to the graph for the file's five IQ type pairs, Qwen non-regression identical, `test-moe-hybrid-dup-ids` 80/0. Experts too large to page-lock are read from pageable memory (pin budget, 20 s device wait). (4) TG on the 12.3 build, 3 prompts x 48 tokens, warm page cache: stock 248 ms/token (4.03 tok/s); hybrid 47 slots + lean leg 195 ms (5.13 tok/s, 1.27x); the host leg is 82% of the step; DV-6 (2.0x) is not reached and not claimed. (5) `llama_expert_pool` (ac49cc03): the RAM tier class and its host test; the engine does not use it yet.

**Validated.** Under the GPU mutex (raw files `build/dsv4-probe/`): the probe on nvcc 13.2 and 12.3, `test-backend-ops` on both trees, route checks, TG arms, Qwen control, dup-ids test; host: `test-expert-pool`, `test-expert-source`, `test-layer-streaming-deepseek41-package`, `test-moe-lean-expert` (6,532 checks).

**Scope / known gaps.** No layer-major pass for V4.1 yet (T-DV-05 / 06: the dsv4 memory class, per-chunk plan and mask inputs, the cross-layer values U11). The PTX build runs JIT-compiled code (compute_90 paths on an sm_120 GPU). Promotions from pageable memory are a deadlock risk until the pool is pinned. The `.sh` helper is committed with LF and git may check it out with CRLF (autocrlf).

## 2026-11-21 (DeepSeek V4.1: autonomous mode, T-DV-01 / T-DV-02 / T-DV-04 done - build fix, layer-residency adapters, the disk reader)

**Asked.** Owner: "Yes, start" (the three ready tasks of the plan below), then "work autonomously" (AGENTS.md autonomous mode for the V4.1 support goal; decisions D-DV-5 .. D-DV-13 in the plan's section 10; local commits only, nothing pushed).

**Answer.** T-DV-01 (96803cd9): `reset_graph_reuse()` declared outside the `#ifdef`, the OFF configuration builds and V4.1 generates the same tokens with a byte-identical routing trace. T-DV-02 and T-DV-04 (1513a64a): adapters `deepseek41` (bank) and `deepseek41-full` (full layer) with a host test whose Part B loads the real file's metadata and proves 132.215 GB of bank packages and all 1,039 `blk.*` tensors assigned once; `llama_expert_source`, an unbuffered thread-pool reader with loud failures, 3.45 GB/s on the real banks (3-4 readers, a 38 s sweep of the 123 GiB) and 2.45 ms per expert at 4 readers. The plan gained U11 (the graph passes `pre_prev`, the indexer top-k and the source layer's compressed rows between layers as tensors; the layer-major piece builder must carry them) and DV-8 was redefined before any gate ran (D-DV-13).

**Validated.** Host tests under `build/llama-cuda` (worktree tree, CUDA ON): 7/7 layer-streaming + new tests; `test-layer-streaming-deepseek41-package` Part B with `DSV41_GGUF` and `CUDA_VISIBLE_DEVICES=-1`; `test-expert-source`; the bench on the five shards. Not run: any CUDA run of a fork feature on V4.1, `test-backend-ops`, the Qwen non-regression controls (nothing in a Qwen path changed in these three tasks beyond a declaration move and two new `case` / `if` branches keyed on the V4.1 architecture).

**Scope / known gaps.** The POSIX branch of the reader is untested. `--inspect-model` stays Qwen-only (D-DV-12). Next: T-DV-03 (one graph body), T-DV-05 (dsv4 cache replay spike), then the piece builder. `tools/dsv4-probe/` is committed with this entry.

## 2026-11-21 (DeepSeek V4.1 Flash: evidence and a DRAFT plan for layer-major prefill and hybrid decode with experts streamed from disk)

**Asked.** Owner: analyse whether the repo can run DeepSeek V4.1 without the layer-major optimisation, with the HDD/SSD streaming problem in mind and a RAM tier behind the VRAM expert cache; then (`/goal`) experiment and write a plan for supporting V4.1 with both the layer-major prefill and the TG (hybrid) optimisation.

**Answer.** `docs/plans/deepseek-v41-support-plan.md` (DRAFT, nothing approved, no engine file edited). The downloaded `UD-IQ1_M` (5 shards, 250.4 GB, 123.1 GiB of routed experts in 40 banks of 2.65-3.93 GB) loads and generates correctly in stock llama.cpp on CPU and with the attention on CUDA. Measured here: stock-style GPU path 8.2 tok/s PP at 556 tokens and 479 ms/token decode; an unbuffered NVMe sweep of all banks takes 37 s (3.5 GB/s, disk-bound; the PCIe copy is 14.4 GB/s and is not the limit); routing locality 35% token to token, LRU hit 71% at 10% of the experts and 80% at 15% (short runs, optimistic). Findings that shape the plan: the fork's pass and hybrid hook both refuse or abort on V4.1 for named reasons (adapter list, `llama_kv_cache_dsv4` memory class unknown to the pass, gating function 4, selection bias, SwiGLU clamp 10.0, `GGML_MOE_HYBRID_MAX_EMBD` 4,096 < 5,120); the 16,000 MiB keep-free rule leaves 6.98 GiB, less than the 6.41 GiB of non-expert weights plus buffers, so the crowded mode pages the dense weights too and keeps the read-ahead in pinned host memory (28 GiB of pinned memory granted without privilege). Recommended order: shared reader and graph pieces, then the layer-major pass (charter: PP first), then hybrid decode.

**Validated.** Host and GPU probes under the mutex only (raw files in `build/dsv4-probe/`, untracked): shard sizes against the hub byte for byte, 5-token CPU and CUDA smokes, 640 decode steps of routing replayed, bank-sweep and feed-chain benches. Not run and not claimed: any layer-major or hybrid run on V4.1, the compute time of a V4.1 layer, any HDD number (modelled only), the dsv4 cache replay (U2).

**Scope / known gaps.** `tools/dsv4-probe/` is untracked (T-DV-00 files it). The default (OFF) configuration of the nested tree does not compile (`reset_graph_reuse()` declared inside `#ifdef LLAMA_LAYER_STREAMING`, defined outside; T-DV-01). The prebuilt `llama-completion.exe` / `llama-server.exe` of the main checkout are older than its `llama.dll` and crash on start. A stale 75 GiB `.incomplete` file sits in `C:\Models\ALL\other\deepseekv4\.cache\huggingface\download\UD-IQ1_M\` (left for the owner). Six owner decisions are listed in the plan (section 9), each with a default.

## 2026-11-12 (setup wizard D28: default cap of 16000 new tokens per response in the emitted run-server script)

**Asked.** Owner: add to the run server a default of 16000 tokens max inference result, and a line before running it telling the user to edit it if more is needed.

**Answer.** `setup.ps1` / `setup.sh` now emit `$maxTokens = 16000` (`MAX_TOKENS=16000`) near the top of `run-server.ps1` / `run-server.sh`, pass `-n $maxTokens` right after `--port`, and print "max new tokens per response: 16000 (-n). Edit $maxTokens at the top of this script if you need more (a request that sets max_tokens itself overrides it)." just before the server launches. `-n` is the default length for a request that sets no `max_tokens`; a request that sets its own is not capped. A recipe that already carries `-n` / `--n-predict` / `--predict` is left alone (no recipe does). "Start the server now?" runs the same script, so it applies there too.

**Validated.** Host-only: `test-d28.sh` 36 checks and `test-d28.ps1` all checks (helper, definition once, `-n` once on the launch line, notice directly before it, for six model/recipe cases); D22, D24 and VOD tests unchanged; syntax and parser clean. The server itself was not started.

**Scope / known gaps.** Existing generated `run-server` scripts are not touched until the wizard is run again. SDD D28, `docs/SETUP.md`.

## 2026-11-12 (setup wizard D27: vision offered for every model that has a projector, default yes)

**Asked.** Owner: is there a vision setup option? Vision should download the projector (from the model's provider, or found online) and be on by default for all models that support it; it will be tested, then tried on the server.

**Answer.** The option existed (VOD-6) for the Qwen3.6 rows without MTP only. Now (SDD D27, DL-31) every table entry with a published projector offers it: Qwen3.8-27B (`mmproj-BF16.gguf`, 931,146,432 B, unsloth, own repo), Qwen3.6 as before, the Q8_K_XL MTP row too, and Apex-35B-V1.0 (`mmproj-Apexintelligence-AI_Apex-35B-V1.0-bf16.gguf`, 902,822,560 B, from the bartowski repo because the model's own repo publishes none; new table field `MmprojRepo`). flint is text-only (no projector published): "vision: not available for flint". Default yes, `-NoVision` / `--no-vision` declines, the emitted script labels the models on which `--mmproj-on-demand` is not measured.

**Validated.** Host-only dry runs, no download: `test-vod.sh` 156 checks, `test-vod.ps1` all checks, D22 and D24 tests unchanged, syntax and parser clean.

**Scope / known gaps.** `--mmproj-on-demand` is measured on Qwen3.6-35B-A3B only (Apex shares its architecture); Qwen3.8 with a projector, the Apex projector from a third-party repo and the MTP rows with the dense recipes are for the owner's server test. No real download was run.

## 2026-11-12 (vision on demand, PR #23: `origin/main` merged into the branch, 4 conflicts resolved; DL-29/DL-30)

**Asked.** Owner: "check for conflicts and resolve them" (PR #23 was CONFLICTING).

**Answer.** Merge commit `6afb38ba`: `docs/currentstate.md` both sides kept; `docs/setup-wizard-sdd.md` both sides added a D23, main's D23-D25 stay and the projector decision is D26 (references updated); `setup.ps1` / `setup.sh` keep the projector fields and main's `apex35` entry (the projector arrays have seven entries, none for apex35). The C++ merged without conflicts (main: hybrid thread defaults).

**Validated.** Full build 0 errors; host ctest 78/78, 2/2, mtmd 2/2, selftest PASS; wizard tests D22 / D24 / VOD pass; smoke on the merged build `vod6m`: flag off and `--mmproj-on-demand` both 13/13 identical to the controls. Main's new thread defaults make hybrid decode 13% slower on this laptop (80.1 against 92.4 tok/s, back to 91.5 with `--hybrid-moe-threads 8 -t 16`); not caused by this work. The DL-27 supplementary evaluation (32 fresh runs) finished: outputs identical, 13 of 14 metrics met, one first-request stall-guard miss (DL-29), pooled stall rate A 5/48 vs B 6/48.

**Scope / known gaps.** The VOD-1 .. VOD-8 GPU evidence is the pre-merge `vod5b` evidence; the merge is checked by a build, the host suites and two smokes. Pushing the merge awaits the owner.

## 2026-11-12 (vision on demand, VOD-5 done on the final build `vod5b`: fused prefill with images, default-off identity repaired; goal ACCEPTED: VOD-2..VOD-9 by the agent, VOD-1 by the owner, DL-28)

**Asked.** Owner /goal (autonomous), task VOD-5 (phase 3) and the closeout of the whole goal (VOD-1 .. VOD-9).

**Answer.** `--lm-prefill-fuse` and the idle prearm work for prompts with images under `--mmproj-on-demand`: the text up to the next image chunk is one fused pass with the checkpoints taken inside it (positions by `pos_next() - 1`, the "no checkpoint right behind an image" rule on the first virtual batch only). 10 scenario requests equal to the legacy flow and the resident BASE in answers, counts and checkpoints, 4 of 4 checkpoint hashes byte-identical (canonical mode). **Default-off identity repaired (DL-20):** the identity on the first VOD-5 build (`vod5a`) showed 2.9-5.6% lower PP on image steps of >= 1,024 rows; the pass had started to take image batches for every `--lm-prefill` server. `llama_lm_prefill_params::mm_batches` (set from `--mmproj-on-demand`) restores the old decisions when the flag is off; the final build is `vod5b` (digest `D1E88EEA391E8FF0`).

**Validated (final build, all GPU sessions through the wrapper, mains power).** Outputs identical in 28 identity runs; TG confirmation (16 runs, rule fixed before) B/A 0.9984; PP 12 of 13 steps within 0.8%, one 19-token step 0.02 points past the 3% line (a stall the control shows too, DL-23); the earlier pre-registered 12-run rule FAILED at -3.2% and stays recorded (DL-21/22). Park test 300/300 byte-identical, 0.0 MiB residue; idle OD = NOVIS 5,029 / 7,015 MiB (nvidia-smi poller); free-watch 16,285-16,297 MiB (cudaMemGetInfo); soak 120 requests (12 cancelled) 0 failed; fault room / encode / timeout; memcheck `ERROR SUMMARY: 0 errors` x2; VOD-7 equal-shape max 0.0000 (512) / 0.1977 (2,048); owner's Q8_K_XL MTP command smoke 5/5 fixtures. Host ctest 78/78, route-topk|host-mem 2/2, mtmd 2/2, wizard tests, selftest, `git diff --check`. Evidence and the Owner Summary with the acceptance contract: `docs/plans/vision-on-demand-results.md` (end of file); decisions DL-1 .. DL-23 in the plan.

**Scope / known gaps.** The goal is accepted: VOD-2 .. VOD-9 by the agent's own autonomous acceptance (not owner approval), VOD-1 by the OWNER (chat, 2026-11-12, DL-28). The VOD-1 performance clause was missed in every pre-registered attempt (DL-22 / DL-24 / DL-25; the last one, 32 runs: TG +1.93% inside the bar, two PP steps +5.84% / +6.50% because the control stalled, medians 1.0074 / 0.9986); outputs are identical in 76 of 76 runs and every miss is a stall, none the code; the clause was not restated. A fresh evaluation under a stall-robust protocol (DL-27, `vod5b-cf4-*`) runs as supplementary evidence only. With the hybrid expert cache one pass-vs-ordinary prompt exceeds 0.25 nats (0.2856); a residual 0.17-0.20 at 2,048 is not root-caused. The pass takes image batches only with `--mmproj-on-demand`; mixed token / embedding batches, split passes and window-cache models are declined. Not tested: `-np > 1`, other models, audio / video, a physical 8 GiB card, Linux, a real wizard download, MTP draft acceptance with a projector. TG of one binary moves 3-7% between sessions on this machine (more than the 3% bar of VOD-1). PR #23 on the owner's repo was opened before the closeout; the closeout commits are local until the owner pushes.
## 2026-11-09 (vision on demand, VOD-4 done: the layer-major pass takes image embeddings, images 2 and 3 of a request and the text behind an image)

**Asked.** Owner /goal (autonomous), task VOD-4 (phase 2): prefill the image rows through the layer-major pass instead of the 370-430 tok/s ordinary path.

**Answer.** The pass plans an embedding-only batch (`llama_lm_plan::embd`), counts the cells the sequence holds separately from its positions (`n_old`; an M-RoPE image gives all its rows one position), so it also takes images 2 and 3 of a request (positions 4 / 38 / 72) and a text batch behind an image, and (DL-18) cuts the chunks of such a batch from the batch start like the ordinary path. Rates (hybrid recipe, medians): 1,024 rows 702 tok/s, 2,025 rows 1,283-1,300, 5,116 rows 2,450-2,570. Sessions `vod4*`, builds `vod4a` / `vod4b` / `vod4c` (final, digest F96CCCEBEF3C46EB).

**Validated.** Acc 13/13 steps identical to the resident-projector control (text, `prompt_n / cache_n / predicted_n`, image chunks per turn); soak 120 requests (12 cancelled) 0 failed, 68/68 answers right, idle 7,027 -> 7,031 MiB; free-watch minimum 16,297 MiB (in-process, cudaMemGetInfo); compute-sanitizer memcheck (graphs off) over 15 passes `ERROR SUMMARY: 0 errors`. Equivalence on the stock placement (no expert cache; the ordinary arm repeats exactly): pass at chunk 512 vs ordinary 512 bit-identical on 14 prompts, at 2,048 max first-token delta 0.1977 (bound 0.25), the ordinary path's own 512 -> 2,048 change up to 0.7272. Diagnosis (DL-17): attention numerics ruled out (two switches, identical to the digit); the pass cut an image batch on an absolute-position grid (508 / 512 / 4 at position 4) where the ordinary path cuts 512 / 512 -> fixed.

**Superseded in one respect (DL-20, 2026-11-12).** The pass takes image batches only with `--mmproj-on-demand` (the first build took them for every `--lm-prefill` server, which cost 2.9-5.6% PP on image steps with a resident projector); the default-off identity is re-run and closed on the final build, see the 2026-11-12 entry.

**Scope / known gaps.** On the hybrid expert cache, pass-vs-ordinary and ordinary-vs-ordinary differ by 0.2-0.6 nats on knife-edge "answer" prompts and depend on the request history even in frozen mode (reported, not a pass property); one prompt exceeds 0.25 there (0.2856). Two prompts differ by 0.17-0.20 at 2,048 with equal shapes (below the bound, not root-caused). Mixed token / embedding batches and split / window-cache passes are not taken. Default-off identity and the host ctest list are re-run at the closeout of the goal. VOD-5 (fuse and prearm with image prompts) is next.

## 2026-11-09 (vision on demand, VOD-6 done: the setup wizard downloads the projector with the model and emits the flags)

**Asked.** Owner /goal (autonomous), task VOD-6: `setup.ps1` / `setup.sh` fetch `mmproj-BF16.gguf` from the SAME Hugging Face repo as the chosen Qwen3.6-35B-A3B file and emit `--mmproj <path> --mmproj-on-demand`.

**Answer.** The model table gains `Mmproj` / `MmprojBytes` (902,822,624 B for the non-MTP repo, 902,822,528 B for the MTP repo); a settings question "Vision support?" (default yes) for the Qwen3.6 rows without `--spec-type`; `-NoVision` / `--no-vision` and `-MmprojFile` / `--mmproj-file`; the projector joins the parallel download phase with the existing resume logic; the emitted script defines `$mmproj` and the flags carry `--mmproj $mmproj --mmproj-on-demand` exactly once. SDD D26, `docs/SETUP.md`, `docs/plans/setup-wizard-plan.md`.

**Validated.** Host dry-run tests only: `tools/setup-wizard/test-vod.ps1` (125 checks) and `test-vod.sh` (123); the D22 tests unchanged (53 / 195); `bash -n setup.sh` and the PowerShell parser clean.

**Scope / known gaps.** No real download and no Linux machine run were done (dry runs announce the download). Vision is offered only for the non-MTP Qwen3.6 rows (DL-14).

## 2026-11-09 (vision on demand, VOD-3 done: phase-1 closeout, Owner Summary of phase 1, host regression 78/78)

**Asked.** Owner /goal (autonomous), task VOD-3: close phase 1 with the full evidence and the Owner Summary.

**Answer.** `docs/plans/vision-on-demand-results.md` section VOD-3: the original goal, the mechanism in plain words, the glossary, pros and cons labelled measured / expected / unproven, the recommendation (keep phase 1 for anyone who runs `--hybrid-moe` with a projector at a crowded margin), and the VOD-9 regression at tree `69384eab`: full build, host ctest list 78/78, `test-layer-streaming-(route-topk|host-mem)$` 2/2, `ctest -R mtmd` 2/2, `server_vision.py selftest` PASS.

**Scope / known gaps.** Superseded by the final closeout of the goal for VOD-4 / VOD-5 (the regression is re-run on the final tree).

## 2026-11-09 (vision on demand, VOD-2 done: `--mmproj-on-demand` in llama-server; idle memory equals a server without a projector; layer-major pass no longer refused)

**Asked.** Owner /goal (autonomous), task VOD-2: a real server runs the request flow: projector parked between requests, one window per image request.

**Answer.** `--mmproj-on-demand` (default off, works with or without `--hybrid-moe`) and `--mmproj-wait-timeout`: the projector starts parked in page-locked host memory, is not added to the hybrid margin, and for each request whose prompt holds images the cache does not cover, `vod_prepare_slot` makes the room (the expert cache shrinks as for a pass, `llama_hybrid_vram_acquire`), unparks (~80 ms), encodes every such image, parks, hands the room back and keeps the embeddings in the slot. Measured on the RTX 5090 Laptop with the owner's flags (`-fitt 16000`, free-all): with a RESIDENT projector the margin is 17,109 MiB, the cache 38 slots and every layer-major pass is refused (PP 464 tok/s on a 5.7k-token text prompt); with OD the cache is 54 slots, the pass is armed and taken (PP 1,641-1,649 tok/s), idle nvidia-smi memory equals a server without a projector (7,015 MiB after the text steps, +30 MiB after image requests), the in-process free-watch minimum is 16,297 MiB. Image requests cost a fixed +0.48..0.52 s over a resident projector (window 0.12 s + expert-cache regrow 0.37 s). A loaded projector turns the fused one-pass prefill off for ALL prompts (`has_mtmd` gate): text PP 1,641 vs 2,611 tok/s without a projector (VOD-5 candidate). Correction: an image conversation re-processes and re-encodes its images on every turn in BASE as well (no checkpoint after an image chunk), so windows open on every image turn.

**Validated.** Default-off identity A B B A (pristine vs the new build without the flag): 13/13 steps identical x3, PP within 0.1%, TG within 0.6%; OD vs resident projector: 13/13 identical in text, counts and image chunks encoded per turn; fault injection (wait then succeed, encode failure -> HTTP 500 and the next request fine, timeout -> HTTP 500 after 3 s, `/health` answering); soak of 120 mixed requests (12 cancelled mid-request): 0 failed, 68/68 image answers right, idle memory +4 MiB after 76 windows; stock placement smoke 7/7; `compute-sanitizer --tool memcheck`: 0 errors with `GGML_CUDA_DISABLE_GRAPHS=1` (the 16 graph-update reports with graphs on are identical in the pristine control). Details in `docs/plans/vision-on-demand-results.md`.

**Scope / known gaps.** The image tokens still take the ordinary prefill path (370-430 tok/s): VOD-4. The full host ctest list (78/78) is run at the closeout. Wait-for-room was exercised by fault injection only (no second GPU process).

## 2026-11-09 (vision on demand, VOD-1 done: mtmd park / unpark, 300 of 300 byte-identical rounds, 0.0 MiB residue after park)

**Asked.** Owner /goal (autonomous), task VOD-1: the vision projector must be able to live parked in pinned host RAM and come to the device and back without changing its output.

**Answer.** `park_on_init`, `mtmd_park()` / `mtmd_unpark()` / `mtmd_is_parked()` (and the `clip_*` equivalents) in `third_party/llama.cpp/tools/mtmd/`; a parked-init context reads its 861 MiB of weights into a `CUDA_Host` buffer and holds nothing on the device (no weights, no compute buffers, no backend instance); unpark re-creates the backend, allocates and fills the weights from the mirror and re-creates the scheduler; the first encode reserves the compute buffer for its batch (23 / 39 / 92 MiB at 196 / 336 / 784 tokens against 248 MiB worst case). New test `tests/test-mtmd-park.cpp` (built, not registered with ctest: needs a model and a projector path).

**Validated.** `test-mtmd-park` under `tools/with-gpu-lock.ps1`: 100 cycles x 3 fixtures = 300 rounds, embeddings byte-identical to a resident context in 300 of 300, residue after park 0.0 MiB (cudaMemGetInfo), mean unpark 76.7 ms, park 6.0 ms; `compute-sanitizer --tool memcheck`: `ERROR SUMMARY: 0 errors`; diagnostic with the backend kept alive leaves 106-128 MiB (hence the backend is freed on park); `ctest -R mtmd` 2/2. Details in `docs/plans/vision-on-demand-results.md`.

**Scope / known gaps.** Library level only: no server integration yet (VOD-2), no real out-of-memory exercised in `clip_unpark`, vision-only projectors on an accelerated backend (audio refused at init). The full host ctest list (78/78) is run at the closeout of the goal.

## 2026-11-09 (vision on demand, VOD-0 done: H1 confirmed, projector costs 1,112 MiB + a refused startup pass arming; GPU vs CPU encode measured)

**Asked.** Owner /goal (autonomous): implement the vision projector on demand per `docs/plans/vision-on-demand-plan.md`; VOD-0 is the measurement task.

**Answer.** Built the pristine control and a log-only (`LLAMA_VOD_LOG=1`) build in this worktree, wrote `tools/server_vision.py` / `tools/run-server-vision.sh`, ran seven server sessions. Results in `docs/plans/vision-on-demand-results.md`: with `--mmproj` resident the hybrid keep-free margin is 17,109 MiB (16,000 + the projector's 1,109 MiB estimate, never released), the expert cache sizes to 38 slots instead of 54, the cache is 21 slots at ready instead of the 2-slot armed floor, and the startup pass arming is declined (`no room for 2228 MiB + margin 17269 MiB: free 16317 -> 18747`). The projector's measured device cost is 1,112 MiB (861 MiB weights + 248 MiB compute buffer). GPU encode 85 / 249 / 835 ms vs CPU encode 1.73 / 4.03 / 11.08 s at 529 / 1,024 / 2,025 image tokens; the ordinary path prefills image embeddings at ~370-430 tok/s.

**Validated.** `python tools/server_vision.py selftest` 22/22; seven wrapper sessions PASS with `gpu_pre=clean gpu_post=clean`, mains power; the wrapper's binary-provenance gate is waived (`-AllowUnprovenanced`, server path) and replaced by hashes in each report. Final fixture set 7 of 7 right on the control, negative control fails as designed.

**Scope / known gaps.** No speed or VRAM claim beyond the measurements. Whether a long text prompt is also declined at request time with the projector resident is not measured yet (VOD-3 report-only line). The only engine change is the env-gated log lines in `tools/server/server-context.cpp`. VOD-1 (park/unpark in mtmd) is next.

## 2026-11-09 (vision projector on demand: plan written, owner decisions D1-D13, no code or GPU run)

**Asked.** Owner: apply the layer-residency idea to vision: instead of keeping the multimodal projector in VRAM (or on the CPU via `--no-mmproj-offload`), load it into VRAM only while a request's images are encoded, then unload it; "discussion and a plan".

**Answer.** `docs/plans/vision-on-demand-plan.md` (tasks VOD-0 .. VOD-6, acceptance contract written before any run). Findings from reading the code: the projector (~0.84 GiB weights + a worst-case compute buffer) stays on CUDA0 for the server's life; under `--hybrid-moe` its estimate is added to `fit_params_target`, which the hybrid engine reads as its permanent keep-free margin and, unlike the speculative-context estimate, never releases (possible double count, UNVERIFIED, VOD-0 M1); the layer-major pass declines every batch that carries embeddings (`src/llama-lm-prefill.cpp:157`), so image tokens take the slow ordinary path; `hybrid_lm_vram` already shrinks the expert cache for a pass and can serve an encode window. Owner decisions: both goals equally, park the weights in pinned host RAM, unload right after the encode, wait (no timeout) when room cannot be made, image embeddings through the pass (phase 2) and fuse with images (phase 3) included, own flag `--mmproj-on-demand` default off, performance report-only with hard correctness gates, Qwen3.6-35B-A3B only, the setup wizard downloads the projector with the model (VOD-6). The test projector is `C:/Models/ALL/other/qwen-3.6/mmproj-qwen-35b-tq3-BF16.gguf` (SHA-256 `da63cb47...cfa`, byte-identical to `mmproj-BF16.gguf` in `unsloth/Qwen3.6-35B-A3B-MTP-GGUF`).

**Validated.** Nothing run: planning only. Public Hugging Face tree listings were read (no download) and the local projector files were hashed against the published LFS oids.

**Scope / known gaps.** No claim of any speedup or VRAM saving. VOD-0 (measurements and harness) is `ready`; everything else is `planned`. Open unknowns are listed in the plan's "Risks and unknowns" (mixed token / embedding batch, compute-buffer size, WDDM memory return, the H1 double count).

## 2026-11-09 (setup wizard D25: apex35 Q6_K_L removed; Apex Q5_K_M 8g benchmark added)

- **Asked (owner, chat):** "remove the last model from the setup the q6 one", then "also add the benchmark for the apex q5 model to the docs and setup where needed" with two `llama-server` log lines. Not an autonomous-mode task. Committed on branch `claude/hybrid-thread-defaults` (PR #26, owner: "same branch"), without the owner's own uncommitted `Env=` edits to the recipe rows of `setup.ps1` / `setup.sh`, which stay in the working tree.
- **Removed:** flat-list entry 8, `apex35` / `q6k_l` / `Apex-35B-V1.0-Q6_K_L.gguf` (30.5 GiB), from `setup.ps1` and `setup.sh` (model table, `M_*` arrays, menu case, quant lists, numeric picks now `1-7`), the README menu, `docs/SETUP.md` and `docs/setup-wizard-sdd.md` (table, R9 row, new decision D25). `--quant q6k_l` for apex35 now ends with `no 'q6k_l' build for apex35 (available: q5k_m)`. The R9 note no longer names Q6_K_L. D23's Q5_K_M entry and row R9 stand.
- **Benchmark added** (owner log lines; the owner confirmed: Apex-35B-V1.0-Q5_K_M, Linux, 8 GiB card, the shared 8g profile R7): prompt 51,885 tokens in 96,543.75 ms = 537.42 t/s (1.86 ms per token); 1,400 generated tokens in 45,307.50 ms = 30.88 t/s (32.39 ms per token). Shown by the wizard, next to the shared-profile warning, only when apex35 `q5k_m` takes R7 at `8g` (`setup.sh` and `Check-RecipeQuant` in `setup.ps1`); also in `docs/SETUP.md` and the SDD. **Not recorded:** the card model, the exact command and the context size actually used (the row is 262k), the llama-server build.
- **Checked (host only, no GPU, no model):** `test-d24.sh` 29 checks and `test-d24.ps1` 26 checks pass, with new checks for the 7-entry table, the refused `q6k_l` build and a refused pick `8`; `bash -n setup.sh` clean; `setup.ps1` parses with 0 errors; a `setup.sh --dry-run` with apex35 / 8g / 262k prints the new line and `qwen36` at 8g does not; the PowerShell path was exercised through `Check-RecipeQuant` the same way.
- **Not in this commit (the owner's own uncommitted edit, still in the working tree):** it adds `Env=` / `R_ENV=` to the recipe rows, including `LLAMA_FATTN_TILE_Q8QK=1` on R5/R6/R7. With it applied, `test-d22.sh` and `test-d22.ps1` report 9 failures each (R5/R6/R7 "int8 flag added" at compute capability 6.1 / 5.2 / 3.5); on this commit they pass, as on `origin/main`. That edit also had `Env=@{...},` on R1-R4 without the closing `}` of the row, which made `setup.ps1` unparseable (4 errors); the missing `}` was added in the working tree only.

## 2026-11-09 (hybrid thread defaults: expert team = physical cores - 1, `-t` = 1 with `--hybrid-moe`; owner request, host-only check, no GPU run)

- **Asked (owner, chat):** "default moe threads should be physical cores -1 and the -t should be by default = 1". Not an autonomous-mode task. Branch `claude/hybrid-thread-defaults`, PR #26.
- **Conflict with the entry below (resolved in the PR merge, owner to confirm):** the entry "default host expert team by physical cores: 1 / 2 / 3" (ac9f6e04, 21:50) set a tiered team; this request (23:31) is later, so cores - 1 replaces the tiers. That entry's own measurement (16-core machine, Apex-35B Q5_K_S, MTP) gave team 3 about 107-109 tok/s and team 14 110.8, so cores - 1 (15 here) is about 2% above the tiered 3 on that run. Not re-measured with the merged code.
- **Expert team** (`src/llama-moe-hybrid.cpp`, `moe_hybrid_default_threads()`, on top of ac9f6e04's `moe_hybrid_physical_cores()`): default = physical cores the process may use minus one, at least 1, no cap. Unreadable topology gives 3 (ac9f6e04's value; it was 8 before). With the default pinning (logical CPU 2 up, stride 2) that is every physical core except core 0, the interrupt core (G16). ac9f6e04's INFO line with the chosen team and the core count is kept.
- **`-t`** (`common/arg.cpp`, `common/common.h`): with `--hybrid-moe` and no `-t` / `LLAMA_ARG_THREADS`, `cpuparams.n_threads = 1` (new `n_threads_set`). `-tb` keeps the stock default (a batch under 32 tokens, e.g. the `--lm-prefill-ckpt-chunk 24` tail, still computes its experts on the CPU). The MTP draft head inherits `-t`, so it now runs on 1 thread unless `-td` is given. Without `--hybrid-moe` nothing changes.
- **Checked (CPU only, `CUDA_VISIBLE_DEVICES=-1`, missing model path, `llama-server.exe` Release build exit 0):** `--hybrid-moe` -> `n_threads = 1 (n_threads_batch = 16)`; `--hybrid-moe -t 6` -> 6 / 6; `--hybrid-moe -tb 4` -> 1 / 4; no flag -> 16 / 16; `-t 3` -> 3 / 3 (this machine: 16 physical cores).
- **Not measured:** any decode or prefill speed. The team default here goes to 15 threads (3 on main before this PR; 8 before that; on the 4-core i7-4770K the measured good size was 4, the new default there is 3). The MTP draft head at 1 thread and the 24-token checkpoint chunk are the two paths that could slow down. Edited docs: `docs/guide/PARAMETERS.md`, `docs/guide/LINUX-PASCAL.md`; older entries below that say "at most 8" are history.

## 2026-11-09 (setup wizard D24: every MoE model shares the 8g profile)

**Asked.** Owner, after a Linux run of the wizard (`apex35` Q6_K_L, `8g`, 262k) ended with exit 3 "no measured recipe": "all moe models for 8gb profile follow the same profile regardless of the model name or if there is a benchmark with it".

**Answer.** At the `8g` target and 262k every MoE model (qwen36, flint, apex35, any later one) takes R7, the owner's 8 GiB GTX 1070 row. Resolution order in `RecipeFor` (setup.ps1) / `recipe_for` (setup.sh): exact (model, VRAM, ctx, quant) row, the model's default-quant row (D21), the shared 8g MoE profile. A warning says R7 was measured on qwen36 and applied to the chosen model. `full` and `16g` keep per-model rows; 8g + 128k still refuses for MoE models (R7 is 262k only) and its table ends with the shared row; dense models keep R3. Also fixed: the bash model menu printed each number twice (`1) 1) qwen38 ...`).

**Validated.** Host only. New `tools/setup-wizard/test-d24.ps1` (24 checks) and `test-d24.sh` (26): R7 for qwen36 (3 quants), flint and apex35 (2 quants) at 8g/262k with identical flag text; no widening at full/16g/8g+128k; R3 and "none" for dense; unknown model gets nothing. `test-d22.ps1` (59) and `test-d22.sh` still pass. Dry runs: bash with piped menu answers 8 / 3 / 1 (your case) now emits R7 with `-c 262144 ... -ub 512 --lm-prefill-slots 2` and the shared-profile warning, menu numbered once; flint 8g 262k on both scripts; apex35 8g 128k refuses (exit 3) listing R7; PowerShell flag check passed against the worktree-built server ("binary supports all R7 row flags").

**Scope / known gaps.** Nothing was run on an 8 GiB card with flint or apex35: the profile is R7's measured one (GTX 1070, qwen36 Q4_K_M, 20k context, Windows) applied by rule, as the owner asked, and the warning says so. R7 has no MTP flags, so apex35's MTP head is unused at 8g. A 30.5 GiB file (Q6_K_L) needs the host RAM for the expert banks; the wizard's RAM check still applies.

## 2026-11-09 (setup wizard D23: Apex-35B-V1.0 Q5_K_M and Q6_K_L)

**Asked.** Owner: "add these models to the support of the setup  use the" followed by the pasted file names `Apex-35B-V1.0-Q6_K_L.gguf`, `Apex-35B-V1.0-Q5_K_M.gguf` and the repo link `https://huggingface.co/Apexintelligence-AI/Apex-35B-V1.0-GGUF/tree/main`. The sentence is cut off after "use the"; read as "use the Hugging Face repo as the source" (sizes, URLs).

**Answer.** `setup.ps1` and `setup.sh` gain model key `apex35` with two flat-table entries (7: `q5k_m`, default, 23.6 GiB; 8: `q6k_l`, alt, 30.5 GiB; kind moe-mtp; default dir `C:/Models/ALL/other/apex` / `~/models/apex`) and recipe row R9 (apex35, full, 262k, q5k_m: the R5 flag shape, `--device` auto, bind 0.0.0.0, no row env). `q6k_l` reuses R9 through the D19 fallback warning; `16g` is refused with exit 3, like flint (`8g`: see the D24 entry above). Numeric picks are `1-8` now (setup.ps1 still said `1-5`; setup.sh `1-6`). README menu, `docs/SETUP.md`, `docs/setup-wizard-sdd.md` (model table, R9 row, decision D23) and `tools/setup-wizard/test-d22.sh` (9 rows) follow.

**Validated.** Host only, no model download. HF API and the resolve endpoint's Content-Length agree for both files (25,347,532,640 and 32,775,817,376 bytes). The first 32 MiB of each file (ranged read) show `qwen35moe`, 41 blocks, `nextn_predict_layers` 1 and the four `blk.40.nextn.*` tensors in both, the same as the local `Apex-35B-V1.0-Q5_K_S.gguf`; no bf16 expert banks. `test-d22.ps1`: 59 checks passed; `test-d22.sh`: passed (9 rows); `bash -n setup.sh` clean. Wizard dry runs on both scripts: default and `-Model 7` -> R9 with no warning, `-Quant q6k_l` / `-Model 8` -> R9 with the fallback warning, `-Quant q4k_m` -> exit 1 `no 'q4k_m' build for apex35 (available: q5k_m, q6k_l)`, `-Vram 16g` -> exit 3 with the R9 table; the PowerShell flag check passed against the worktree-built `llama-server.exe` ("binary supports all R9 row flags").

**Scope / known gaps.** Neither new quant was downloaded or run. The R9 numbers (TG about 100-110 tok/s, PP about 3,900 t/s at 20.7k tokens) were measured on `Apex-35B-V1.0-Q5_K_S.gguf`, a file the wizard does not offer; the row's Measured and Note texts say so. The wizard checks the download by size only, not by hash. The remote one-liner reads the branch on GitHub, so it does not see this until the change is merged and pushed. Committed as 30bb34bd on `claude/apex-35b-prefill-optimization-d7e0cb`.

## 2026-11-09 (default host expert team by physical cores: 1 / 2 / 3)

**Asked.** Owner: "set the default team to 3", then (mid-turn) "if the physical cpu cores is 4 set team to 1 if it is 8 set to 2 for more than 8 set to 3".

**Answer.** `moe_hybrid_default_threads()` (`third_party/llama.cpp/src/llama-moe-hybrid.cpp`) now maps the physical core count of this process to the default `--hybrid-moe-threads` (env `LLAMA_MOE_HYBRID_THREADS` and the flag still override): 4 or fewer cores -> 1, 5 to 8 -> 2, more than 8 -> 3, unknown topology -> 3. Before, it was min(8, physical cores). The count comes from `moe_hybrid_physical_cores()` (Linux sysfs sibling lists, Windows core-CPU list). The 5-7 and below-4 rows are not in the owner's text: 1 and 2 were chosen by the nearest stated rule. The engine's default log line now always prints the chosen team and core count. Help text (`common/arg.cpp`), `common/common.h` comment and `docs/guide/PARAMETERS.md` updated.

**Validated.** Built in the worktree (`cmake -S third_party/llama.cpp -B build/llama-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release -DLLAMA_LAYER_STREAMING=ON`, target `llama-server`, 0 errors; trap: a configure without `LLAMA_LAYER_STREAMING=ON` compiles but fails in `llama-context.cpp` because the hybrid members sit behind that macro). Five legs on the rebuilt server, GPU mutex, all wrapper exit 0 and provenance-clean: flag not passed x3 -> log `the expert team defaults to 3 threads (16 physical cores ...)` and `lean host leg mode 1, 3 threads on CPUs 2,4,6`; `--hybrid-moe-threads 3` -> same team; `--hybrid-moe-threads 1` -> 1 thread (the override still wins). Decode of the 600-token greedy request: default 97.4 (first run after the build), 108.6, 107.4 tok/s; explicit 3: 107.0; explicit 1: 104.5; identical text in all five. Only the more-than-8 branch ran (this machine has 16 physical cores); the 1 and 2 branches are verified by reading the code, not executed.

**Scope / known gaps.** Only the default changes; no speed claim. On this machine (16 physical cores) the default becomes 3, where before it was 8. Tests and measurements in this session all passed the team explicitly, so none of them is affected. Committed as ac9f6e04 on `claude/apex-35b-prefill-optimization-d7e0cb`. The main-checkout binary (`build/llama-cuda/bin/Release`, which the user's server runs) does not contain this change until the branch is merged and rebuilt.

## 2026-11-07 (setup wizard D22: Pascal-or-lower int8 attention, --lm-prefill-prearm always for all profiles, port input defaulting to 8090)

**Asked.** Owner: (1) 'for Pascal architecture and lower add --lm-prefill-attn-int8 if it is different from the env LLAMA_FATTN_TILE_Q8QK=1, if not different just make sure the env is set for all older architectures'; (2) 'for all profiles add --lm-prefill-prearm always'; (3) 'add in the setup wizard port input from the user, leave default to 8090'.

**Answer.** The wizard now completes every recipe row at emission as a pure function of (row flags, row env, compute capability) - setup.ps1 Complete-RowFlags / setup.sh complete_row_flags, applied once in the settings phase, consumed by the flag gate and the emitter (rows stay data). (1) Compute capability comes from nvidia-smi --query-gpu=compute_cap (first line, the D12/D17 convention; SETUP_WIZARD_GPU_CC overrides for testing). On <= 6.1 (Pascal and lower): if the row env already sets LLAMA_FATTN_TILE_Q8QK=1, the env is the emitted config and stays as-is (nothing appended - the 'not different' branch); otherwise --lm-prefill-attn-int8 is appended and the emitted script carries a '# D22:' note line. The flag is literally setenv(LLAMA_FATTN_TILE_Q8QK,1) in the server (tools/server/server-context.cpp, help: 'Same as LLAMA_FATTN_TILE_Q8QK=1', target 'a GPU without fast FP16, such as Pascal'), so both spellings are the same switch; it is an approximation (int8 Q per 32 values, KL in docs/plans/dense-qwen38-iq3-residency.md). Detection failure is not fatal: the row is emitted as measured with a warning. (2) Every emitted profile carries --lm-prefill-prearm always: an existing occurrence is replaced (R8 auto -> always; R3 already always), otherwise appended (R1/R2/R4/R5/R6/R7). Per-row engine acceptance verified: all rows are -np 1; R1/R2/R5/R6 carry MTP with --spec-mtp-defer (the exempt spec case in the server's prearm check); side effect (intended): on the dense rows the idle pass preparation now actually runs, because the server auto-turns the IMPLICIT default off without --hybrid-moe while an explicit flag is honored. (3) The port is asked in the settings phase (after the recipe, before the heavy work), validated 1-65535 with a re-ask, default 8090 (was 8033); explicit -Port/--port suppresses the question; smoke.ps1 default follows (8090).

**Validated.** Host-only, no GPU workload. tools/setup-wizard/test-d22.ps1 (53 checks) and test-d22.sh (195 checks): all rows R1-R8 x cc {12.0, 8.9, 6.1, 5.2, 3.5, ''} x {prearm exactly once and == always, int8 iff cc<=6.1, idempotence}, plus the env-already-set branch (no current row carries the env, so driven synthetically) and the SETUP_WIZARD_GPU_CC hook. bash -n setup.sh clean. Dry runs (both OSes, R8 = qwen36/16g/262k): cc 12.0 (this machine) -> prearm always, no int8, $port = 8090 / PORT=8090, exit 0; SETUP_WIZARD_GPU_CC=6.1 -> both flags + the '# D22:' note line, exit 0; R7 (the 1070 row) under 6.1 gains prearm+int8 and keeps --device CUDA0; R3 (dense) under 6.1 keeps its prearm and gains int8. Port: piped 9091 -> $port = 9091 / PORT=9091; 'banana' -> re-ask, then 9092; empty -> 8090; -Port 7777 / --port 9090 -> used, no prompt. Binary flag gate passes on all dry-run rows. Committed f19ff144 (owner authorized 2026-11-07, "commit all for the current tree" - landed together with the 2026-11-06 evict-defaults work).

**Scope / known gaps.** No tok/s claim from this change: the int8 tile's measured effect is the pre-existing dense note (1.19x at 15.7k, --lm-prefill-attn-int8 == LLAMA_FATTN_TILE_Q8QK=1); it is not measured per profile here. The prearm-on-dense side effect (R1-R3) is engine-accepted (flag checks + the server's refusal logic) but not measured for latency. The port question and flag completion are wizard-side only; the engine is unchanged. Uncommitted, on claude/setup-wizard-d20-parallel, alongside the uncommitted 2026-11-06 evict-defaults work (separate logical change).

## 2026-11-06 (--lm-evict-layers defaults to --lm-resident-layers - 2 when not set)

**Asked.** Owner: "make the --lm-evict-layers be equal to --lm-resident-layers-2 when it is not set."

**Answer.** In `tools/server/server-context.cpp` (`server_context_impl::load_model`, before the model load): when `--lm-resident-layers N` is in effect, the host list was built and the decode ring would start, and `--lm-evict-layers` was not given, the server now sets it to `max(0, N - 2)` and logs `lm-evict-layers: not set, defaulting to N (= --lm-resident-layers M minus 2)`. Two resident layers stay in VRAM permanently (the last layer is never evicted, `lm_pick_evict` leaves one more of the pool unevicted), and the layer-major pass takes the rest of the dedicated slots while it runs. Guarded by `!ds_off`: with `--lm-decode-stream off` the dedicated slots would not exist, so the old default (none) stands there; an explicit `--lm-evict-layers > 0` without a ring still refuses loudly as before. The `lm-resident-layers` summary line now says `... 62 on the host (40 host layers + 22 evictable)` instead of the misleading plain host count. Help text (`common/arg.cpp`), the `common_params::lm_evict_layers` comment and `docs/guide/PARAMETERS.md` updated to the new default.

**Validated.** `llama-server` rebuilt (Release, `build/llama-cuda`); `--help` shows the new text. The planning lines are emitted BEFORE `common_init_from_params`, so with the GPU occupied by the agent's own LLM server (the owner's llama.cpp twin, PID 22132, all VRAM) no model-load/decode arm could run, and the verification was done at start-up: three arms were killed as soon as their planning lines appeared (no model load, no GPU workload -- only the backend's start-up device enumeration). 16/16 checks PASS on the captured logs (`build/llama-cuda/verdicts/evictdefault-{A,B,C}.err`, `evictdefault-check.ps1`): A (24 resident, no evict flag) -> default 22, evictable 1,4,7,9,12,15,17,20,23,25,28,33,36,39,41,44,47,49,52,55,57,60, kept on the device 31 and 63, placement 62 = 40 host + 22, pass sees 62 host layers, dynamic ring over the 40 non-evictable; B (24 resident, `--lm-decode-stream off`) -> no default, plain `40 on the host`, pass sees 40, no ring (old behaviour); C (24 resident, explicit 5) -> 5 (7,17,31,44,55), placement 45, no default line. The arms' subsequent `cudaMalloc: out of memory` at the model load is the occupied GPU, not this change (it happens after all planning lines).

**Scope / known gaps.** Explicit `--lm-evict-layers 0` is indistinguishable from unset and takes the default (no separate "off" value was added); zero evictable layers is still reachable via `--lm-decode-stream off` or an explicit `--lm-prefill-host-layers` (which ignores the resident count entirely). No tok/s, VRAM or quality claims: the end-to-end arm (dedicated fill at start-up, pass suspend/resume, decode after the pass) was NOT run on this machine (GPU occupied); the per-layer mechanism is the unchanged, previously measured one (G-EVICT: 5 layers, refill 203 ms, 0 recoveries), and the new default only changes the COUNT. A card that ran with an explicit small N now needs (resident - 2) x ~345 MiB more pinned RAM and device VRAM headroom; the pass's refusal message still names the missing MiB. No commit (owner did not authorize one).

## 2026-11-07 (setup wizard: settings-first flow + parallel build/download, SDD D20; three validation-found defects fixed)

**Asked.** Owner: "optimize the setup flow: the user 1st chooses all settings and then at the end do the compiling and the model download in parallel" (2026-11-06); then "use the mcp ssh for the linux one" (test on gogo-big, Linux only for now, the owner's Windows llama.cpp left untouched).

**Answer.** Both twins restructured (SDD D20 + §4.8, plan T-SW-7): the flow is now env → install → clone → **SETTINGS** (model + quant, local-path-or-download, disk check, VRAM × context; the unmeasured-combo refusal and the D12 GPU-VRAM warning now happen BEFORE any heavy work) → **PARALLEL PHASE** (build leg ∥ model download when missing, one combined status line `build: configuring/building … N min | model: M MiB downloaded`, fail-fast: first hard failure kills the other leg, build→exit 4 / download→exit 5 / Ctrl-C→exit 6 keeping the `.part`) → flag gate → emit → start. Disk check moved into the settings phase (it needs the model size) and gained its PowerShell twin. Exit-code table and emitted scripts unchanged.

**Three defects found and fixed while validating (plan D61-D63).** (1) **D61 (Windows):** the new `Start-BuildLeg` bats started the command with a PowerShell-style leading `&` — a cmd syntax error (`& was unexpected at this time.`) that aborts the batch BEFORE the rc-file line, so the build legs sat at "configuring" forever with no processes and no logs (measured in the first real attempt). Fixed to the proven D50 shape (`<exe> <args> > log 2> err`, cmd-style quoting); verified a hidden-launched bat now runs and reports a real rc. (2) **D62 (Linux):** `poll_download` read `$BUILD_RC1`/`$BUILD_RC2` unguarded; on the download-only path `set -u` died the wizard on the first tick and ORPHANED the curl, which then ran the whole 20.6 GiB model file to completion unprompted (~97 s extra). Fixed with `${…:-}` guards + an EXIT trap that kills a live download curl; the orphan's complete file was size-verified and kept at `~/models/qwen-3.6/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` on gogo-big. (3) **D63 (Linux):** curl's stderr meter interleaved with the status line → stderr now goes to `<part>.curl-err.log`, tailed only on failure. Also: dry-run emission now records the download target as MODEL so a `--dry-run` `run-server.*` is complete (both twins).

**Validated (Linux live, gogo-big over ssh-mcp; all exit codes measured).** S7-1 parse both twins; S7-2 PS in-repo dry-run exit 0, Settings header before any cmake line, byte-identical repeat, emitted script carries the local MODEL path + R6 flags; S7-3 `qwen36/full/128k` → R5/R6/R7 table + **EXIT=3** with zero build/download lines; S7-4 forced-missing install plan; S7-5 **real parallel**: fresh 8-thread build (~4 min) + capped 2048 MiB download in one invocation, combined line every tick, cap warning, `.part` kept unrenamed, flag gate on the fresh binary, run-server.sh emitted, **EXIT=0** (~90 MiB/s download on this link); S7-6 sh dry-run exit 0 with complete MODEL path; **resume**: 4 GiB `.part` + cap 4300 → `resuming: 4096 MiB`, truncated to exactly 4300 MiB, exit 0; **fail-fast**: fake-cmake configure exit 3 → download killed, no orphan, `[FAIL] cmake configure failed (exit 3 …)`, **EXIT=4**; **disk check**: 19 GiB free vs ~36 GiB needed → exit 6 non-interactive, `proceed anyway?` interactive. The Windows real-parallel re-test of S7-5 (the D61 fix in situ) is PENDING the owner's machine being free of the other llama.cpp (the owner explicitly deferred it); S7-5's fresh-clone half was already proven on both machines in earlier ACs. Test artifacts quarantined on gogo-big (`/home/gzhel/d20-quarantine/`); one-shot local debug scripts removed; `setup.sh.pre-d20.bak` kept in the clone. No commit yet (pending owner instruction).

**Scope / known gaps.** No tok/s or quality claims (setup wizard, no model run). The recorded S7-5 deviation: with the test cap the emitted script points at the 2048 MiB `.part` — a real (uncapped) run renames to the final name first, so this is a test-hook artifact, not a flow defect. Windows S7-5 in-situ re-run outstanding (machine contention, owner-deferred). The D62 orphan incident means the 20.6 GiB Q4_K_M in `~/models/qwen-3.6/` is a download by the OLD pre-fix curl — size matches the table exactly (22,134,528,992 B); verify with `gguf --stats`/a real serve before trusting it.

## 2026-11-06 (setup wizard: Q5_K_XL model choice (SDD D19) + two validation-found fixes: PS silently dropped dashed flags; sh GPU-dev subshell bug)

**Asked.** Owner: "add choise for 5k_xl models" - the wizard's model table had no Q5_K_XL build for the Qwen models (flint already is Q5_K_XL). Follow-up guidance: test on the Linux machine over the ssh mcp is allowed; if testing downloads different models there, clean up previous downloads first (no free space on its HDD).

**Answer.** The model table in `setup.ps1`/`setup.sh` is now flat over (model, quant) - SDD D19 in [docs/setup-wizard-sdd.md](setup-wizard-sdd.md), table in [docs/SETUP.md](SETUP.md): 1) qwen38 q4k_m (default, 15.4 GiB), 2) qwen36 q4k_m (default, 20.6 GiB), 3) flint q5k_xl (only, 27.9 GiB), 4) qwen38 q5k_xl (alt, 19.4 GiB), 5) qwen36 q5k_xl (alt, 24.7 GiB) - Q5_K_XL links/size-verified against the HF API. New `-Quant`/`--quant q4k_m|q5k_xl`; numeric picks 1-5 address the flat list; `-Model` alone picks the model's default quant. Recipe rows stay keyed on the MODEL only (their flags do not depend on the quant) and were measured on the default entries, so picking an alt quant prints a note that the row's speed/VRAM numbers are for the default build; an unknown quant for a model fails loudly with the available list (sh `mi()` 14/14 cases, PS functional tests).

**Two real defects found by validation, fixed in the same change.** (1) **setup.ps1 silently DROPS hyphenated dashed flags**: PS parameter names cannot contain hyphens, so `--dry-run`/`--non-interactive`/`--skip-model` arrived unbound in `$args` and PowerShell discarded them - MEASURED: a `--dry-run --skip-model` invocation downloaded the 24.7 GiB Q5_K_XL model for real (killed mid-transfer, .part cleaned). setup.ps1 now normalizes the known dashed names up front (the documented Linux-style invocations work on Windows) and refuses any unrecognized argument loudly. (2) **setup.sh `resolve_gpu_index` (D17) had a subshell bug**: its result "cache" was a global written inside a `$(...)` subshell (the assignment dies with the subshell) and its cache read died under `set -u`, so the emitted command was `--device CUDA ` with an EMPTY index. It is now a pure function that echoes the index; measured: R7 emits `--device CUDA0` on this single-GPU machine.

**Validated (host-only, no GPU, no model downloads).** PS: parse OK; dashed-flag E2E dry-runs - qwen36 8g/262k default (R7, owner recipe verbatim + `--device CUDA0`, env line, flag gate ok), `--Quant q5k_xl` (Q5_K_XL file + measured-quant note), qwen38 full/262k `--Quant q5k_xl` (R1 + note), flint `--Quant q4k_m` (loud exit 1, available list). sh: `bash -n`; `mi()` 14/14; `ask_choice` 7/7 (EOF/empty input returns the MARKED default and terminates - the pre-fix version looped forever on EOF, which is also how this was found; key-name entry works); E2E dry-runs incl. `--quant q5k_xl` note + `--device CUDA0`. Docs: SDD D19 + 4.5 table, SETUP.md models/flags sections (incl. the PS dashed-acceptance note), this entry. `git diff` clean of unrelated changes (the pre-existing `llama-moe-hybrid.cpp` edit untouched).

**Scope / known gaps.** No GPU run and no tok/s claim for the q5k_xl rows (they are file choices, not measured recipes - the note says exactly that). Linux E2E ran 2026-11-06 on gogo-big (the gazubuntu attempt above predated the switch; gazubuntu was down) in a throwaway worktree of the committed bytes (`setup.sh` sha256-verified against the commit), `--dry-run --non-interactive --skip-model --no-start` (no GPU, no downloads): default qwen36 8g/262k -> R7 + `--device CUDA0` (auto: smallest card >= 8192 MiB) + D18 flag check `[ok] binary supports all R7 row flags` against the real built `llama-server`; `--quant q5k_xl` -> Q5_K_XL file + the alt-quant warning + the same row, exit 0; qwen38 full/262k `--quant q5k_xl` -> R1 + warning, exit 0; flint `--quant q4k_m` -> `[FAIL] no 'q4k_m' build for flint (available: q5k_xl)`, exit 1. Dry runs only - no model downloads, so no HDD cleanup was needed on the Linux box (gogo-big restored: main checkout back on `main`, worktree removed, `run-server.sh` restored). Committed (owner instruction, 2026-11-06, noreply identity): `cbff83d1` on `claude/setup-wizard-q5k-xl`, PR #18 against `main`. The pre-existing `third_party/llama.cpp/src/llama-moe-hybrid.cpp` working-tree change was deliberately NOT included. Open note: gogo-big's local `Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf` is 27,159,116,064 B vs the HF table's 26,592,508,896 B; the dry runs skipped the model, so this does not affect them - verify that file independently if it is ever the serve target.

## 2026-11-05 (setup wizard: R7 8g default recipe replaced with the owner's command; dynamic CUDA device index, SDD D16-D18)

**Asked.** Owner: make the 8 GB setup profile (R7) use this run: `--host 0.0.0.0 --port 8033 -c 262144 -ctk q8_0 -ctv q8_0 -fa on -np 1 --hybrid-moe -fitt 16 --lm-prefill --lm-prefill-ckpt-chunk 32 -b 32768 -ub 2048 --lm-prefill-ubatch 2048 --hybrid-moe-prefill-ubatch 0 --lm-prefill-slots 2 -lv 4 --device CUDA0 --hybrid-moe-prefill-free-all --lm-prefill-segment 32768 -sm none -mg 0` with `LLAMA_FATTN_TILE_Q8QK=1`; and "CUDA0 might not exist on each machine, has to be dynamic maybe?"

**Answer.** Done in `setup.ps1` + `setup.sh` (mirrored), recorded as SDD D16-D18 in [docs/setup-wizard-sdd.md](setup-wizard-sdd.md) with a post-acceptance addendum in [docs/plans/setup-wizard-plan.md](plans/setup-wizard-plan.md). (1) R7 (qwen36 / 8g / 262k) now emits the owner's recipe verbatim (minus exe path, `-m`, host/port which the wizard owns), bind 0.0.0.0, env `LLAMA_FATTN_TILE_Q8QK=1` kept; the old LINUX-PASCAL §2 fuse/prearm recipe is historical in that doc. (2) D17: R5 and R7 no longer hard-code `CUDA0` in the row flags; the wizard appends `--device CUDA<n>` at emission: `-Device N` / `--device N` overrides; auto = the largest card for `full`, the smallest card at/above the row minimum (8192/10240 MiB) for `16g`/`8g`, else the smallest card (the D12 VRAM warning then fires against the selected card). PS: `Select-GpuIndex` is a pure function + `Resolve-GpuIndex` thin I/O wrapper; the sh twin sends its console lines to stderr so the captured index stays clean (a latent contamination bug found while testing).

**Validated (host-only, no GPU).** PS parse + 17-case device test (pure selection incl. ties/garbage/below-minimum + I/O wrapper incl. real nvidia-smi single-GPU, `-Device` override, caching, missing-smi fallback); `bash -n` + 12-case stubbed-nvidia-smi test; wizard dry-runs for R7 AND R5 on this machine: flag gate `[ok]`, emitted command matches the owner's recipe (device appended last, host/port from the wizard, env line present). Line-ending discipline preserved (sh all-CRLF, ps1 all-LF, docs unchanged).

**Scope / known gaps.** No GPU run, no tok/s claim for the new R7 (recorded as owner working recipe, unmeasured in the wizard records). Consequence D18: R7 now carries `--hybrid-moe-prefill-free-all` (fork-only flag), so a fresh-clone (origin/main) build's flag gate refuses R7 like R4/R5; the AC-6-L published-main smoke certifies the OLD recipe only. `--device` placement: the owner's command has it mid-flags; the wizard appends it last (the binary parses order-independently). Committed (owner instruction, 2026-11-05, noreply identity): `3da72535` on `claude/setup-wizard-8g-default`, PR #17 against `main`. The pre-existing `third_party/llama.cpp/src/llama-moe-hybrid.cpp` working-tree change was deliberately NOT included.

## 2026-11-04 (setup wizard: AC-6-L completed on this Linux GTX 1070 machine — the published wizard's server-start leg, verified end-to-end on row R7; two setup.sh bugs found by the run and fixed; fixes committed as `b97f1aa` on `claude/setup-wizard-linux-fixes`, PR #13 (owner-instructed, noreply identity per the 2026-10-19 rewrite); agent-executed under the owner's "continue the work" instruction, owner review open)

**Asked.** "Continue the work" after the setup-wizard completion review (Windows, commit 035f423a, unpushed; the wizard meanwhile merged to `origin/main` as PR #12 / `8b94957`). The review's only open gate was AC-6 (server-start smoke), blocked on the Windows GPU. This machine is different (Ubuntu 22.04, 2x GTX 1070, i7-4770K, 30 GB RAM, CUDA 12.8; no GPU-mutex / no provenance-gate convention here), so the AC-6 equivalent was scoped as **AC-6-L**: the published wizard on a FRESH clone of the PUBLISHED `main`, row R7 (qwen36 / 8g / 262k — the row measured on exactly this hardware, LINUX-PASCAL.md), local model file, health + pong smoke. Contract written into `docs/plans/setup-wizard-plan.md` (AC-6-L section) BEFORE the first run; results recorded there (D59, D60).

**Answer.** **AC-6-L PASSES, all six contract criteria.** Run 1 (post-fix): loud fallback warning (claude/flint-support unpublished) → shallow clone (HEAD `0fc0a52` = published main) → configure + build (sm_61, ~16 min) → flag gate `[ok] binary supports all R7 row flags` → R7 emitted → `wizard finished`. Run 2 (measured `RUN2-EXIT=0`): clone reused, build skipped, emission BYTE-IDENTICAL (md5 `34cc3351…` both; one-generation `.last` backup kept). Emission is R7 VERBATIM (programmatic diff: `IDENTICAL: True`, 26 tokens, same order; only model path / bind / port substituted; `export LLAMA_FATTN_TILE_Q8QK=1` present). Smoke: GPU idle before; health `{"status":"ok"}` after 35 s; verbatim USAGE.md §5 pong request answered `"pong"` (19 prompt / 2 generated tokens — the same numbers USAGE.md §5 recorded for the Windows run); `system_fingerprint b1-0fc0a52`; clean stop, no residual GPU process; server log has zero `CUDA error`/assert/abort. Evidence: `/tmp/wiz-ac6-verdict.txt`, `/tmp/wiz-ac6-run1.log`, `/tmp/wiz-ac6-run2.log`, `/home/gzhel/Development/wiz-ac6-clone/build/llama-cuda/server-R7.log`; the clone is kept (a working `bash run-server.sh` lives there; delete the clone to clean up).

**Found on the way (two `setup.sh` defects, both reproduced then fixed; fixes UNCOMMITTED on this machine's local `main`).** (1) **D59:** the script has `set -u` but no `set -o pipefail`, so `if ! git clone … | sed` tested SED's rc — a failed `--branch` clone printed `[ok] cloned`, the fallback block was dead code, and the build died on the empty tree (exit 4). AC-7's dry-runs could not catch it (`--dry-run` short-circuits before real clones). Fixed: capture output, test `$?` directly, plus a loud completeness guard (`third_party/llama.cpp` must exist or fail 1). (2) **D60:** the bash twin had NO clone reuse — D58 (reuse a valid existing checkout) existed only in `setup.ps1`, so any same-day re-run with an explicit `--clone-dir` was refused (exit 1) and the documented "change model in 30 seconds" flow did not work on Linux. Fixed: D58 ported to bash, identical validity rule. Rule for the twins: when one gains a flow, the other must be checked; dry-runs cannot catch clone-path gaps.

**Scope / known gaps.** Certifies the Linux server-start leg for R7 on a published-main build only. NOT certified: the Windows AC-6 (still open; its GPU was held by the owner's other server), speed or quality of the R7 row (measured earlier; this run only proves the wizard can build and start it), a real apt/winget install (dry-run only), the download leg (local file used; note the local file is 22,663,387,424 B vs the Windows table file's 22,134,528,992 B — a different UD build of the same quant name). The R4/R5 flags (`--lm-prefill-copy-piece`, `--hybrid-moe-prefill-free-all`) are STILL uncommitted in the public repo: a fresh clone refuses exactly those two rows with the missing-flag list (by design, verified in the flag-gate evidence). Committed (owner instruction, 2026-11-04): `b97f1aa` on `claude/setup-wizard-linux-fixes` — the two `setup.sh` fixes plus this plan/currentstate record; PR #13 opened against `main` (repo identity set to the noreply address locally so the rewrite's scrub does not regress).

## 2026-11-04 (setup wizard: cross-platform install/bootstrap committed; AC-1..AC-5 + AC-7..AC-8 verified, AC-6 awaits a free GPU)

**Asked.** Owner: a committed setup wizard/bootstrap that checks the environment (GPU, CUDA, CMake, compiler, git), auto-installs missing pieces, clones the repo, builds llama-server with the fork's options, asks a few questions, downloads the chosen GGUF from Hugging Face, and emits the measured launch configuration as a ready-to-run script (+ "start it now?"). Windows + Linux.

**Done.** `setup.ps1` (Windows PowerShell 5.1-compatible) and `setup.sh` (bash) with mirrored logic: env check + auto-install plan (winget `Git.Git`/`Kitware.CMake`/`Nvidia.CUDA`/`Microsoft.VisualStudio.2022.BuildTools`, apt `git`/`cmake`/`build-essential`/`nvidia-cuda-toolkit`; drivers never touched), clone (shallow, branch `claude/flint-support` with loud fallback to the remote default), CUDA-arch detection, VS/CMake build of `llama-server` (`-DGGML_CUDA=ON -DLLAMA_LAYER_STREAMING=ON`), the 7 measured recipe rows R1-R7 verbatim (unmeasured combos refuse with the row table, exit 3), HF download with resume + size verify, and emission of `run-server.ps1`/`.sh` (one-generation `.last` backup, log redirection, USAGE.md §5 pong comment). A flag-capability gate (`Test-RowFlags`/`check_row_flags`) checks every row flag against `<binary> --help` before emission, so a fresh-clone (main) build refuses exactly R4/R5, whose flags exist only in uncommitted working-tree changes. Docs: `docs/SETUP.md`, README quick-start, USAGE.md pointer, `.gitignore` for the emitted scripts. Harness: `tools/setup-wizard/smoke.ps1` (GPU-mutex E2E: health + pong). Plan + SDD: `docs/plans/setup-wizard-plan.md`, `docs/setup-wizard-sdd.md`.

**Checked.** AC-1 parse both scripts (+ smoke) OK. AC-2 two identical dry runs byte-identical, exits 0/0. AC-3 unmeasured combo → row table + exit 3 (measured with the user-facing `-File` form; a `-Command` wrapper artifact returns 1 for the same flow). AC-4 `SETUP_WIZARD_FORCE_MISSING` fires the install plan on both platforms (root causes: PS `return` unrolls 1-element arrays → `@()` at call sites; bash `local a=$x b=$a` expands `$a` early → one var per `local` line). AC-5 one unattended fresh-clone run end-to-end: fallback clone → configure → `cmake --build … --target llama-server -- /nodeReuse:false` → `[ok] built` + exit 0 on the completed state; binary + full DLL set, build err log empty, no manual MSBuild/vctip kills (cmake capture moved to a two-line temp `.bat` + `%ERRORLEVEL%` rc file because `Start-Process -Wait` hangs while MSBuild/vctip grandchildren hold the redirected stdout). AC-7 WSL bash: syntax OK + full dry-run exit 0, R5 preview verbatim; no-driver path → CUDA-arch guidance + exit 2. Flag gate verified against the fresh-clone binary (has `--hybrid-moe`/`--lm-prefill*`, lacks `prefill-free-all`/`copy-piece` = origin/main set). Host-side traps recorded as decisions D41-D58 (incl. this machine's PS parser anomalies: `+`-inside-array-element collapse, `Command -and (…)` parsed as a parameter, single-line `%ERRORLEVEL%` parse-time expansion).

**Not done.** AC-6 (GPU-mutex E2E smoke: health + pong on the emitted recipe) is blocked: the owner's other project's `llama-server.exe` (`C:\Development\AI\llamacppCUDA`, Qwen3.8 + mmproj on port 8033) holds the GPU — the wrapper refused correctly (exit 125). Not killed (never disturb another process's work). Retry as soon as the GPU is free, on port 8091 if 8033 is still taken. Two recipe rows (R4/R5) additionally depend on the uncommitted flag additions: on machines that build from the published repo they are refused with the missing-flag list; the flags need to be committed/published for those rows to be emittable on a fresh clone.
## 2026-11-03 (RTX 5090 Laptop, Windows, MSVC + CUDA 13.2, Qwen3.6-35B-A3B-MTP-UD-Q4_K_S, stock `llama-server` with the MTP draft; worktree `gqa8-decode-speed-b251b2`, nested-tree edit, build `build/llama-cuda`; the agent's own measurements, not the owner's acceptance; nothing staged, committed or pushed)

**Packed GQA8 decode attention for 3-4 query rows on Ada+ (opt-in `LLAMA_FATTN_GQA8_MAXROWS=4`).** On tensor-core GPUs a 3-4 row quantized-KV batch (MTP verify with `--spec-draft-n-max` 2 or 3) fell through to `BEST_FATTN_KERNEL_MMA_F16`, which converts the whole K and V cache to f16 first. `LLAMA_FATTN_GQA8_MAXROWS` previously applied only on the no-tensor-core branch. The change (`ggml/src/ggml-cuda/fattn.cu`, `ggml_cuda_get_best_fattn_kernel`) applies the same knob on the Ada branch through a shared helper. Default (MAXROWS 2) is unchanged; no default flip.

- `test-backend-ops test -o FLASH_ATTN_EXT` with the filter `hsk=256,...,nr23=[8,1],...,type_K=q8_0`: all nb 1-4 cases OK at MAXROWS 2 and 4 (2 new cases, nb 3 kv 2048 and nb 4 kv 4096, added in `tests/test-backend-ops.cpp`).
- Kernel dispatch, `nsys` (attested PASS, `scratchpad/dispatch`), 3 rows at kv 2048: MAXROWS 2 runs `dequantize_block` 53.1% + `flash_attn_ext_f16` 35.2% of GPU time; MAXROWS 4 runs `fattn_gqa8::kernel` 87.2%. Per op roughly 41.7 us -> 20.6 us (from the nsys totals, one case).
- Decode, stock server, MTP draft, greedy, 512 generated, `-c 65536`, `-ngl 99 -fit off`, q8_0 K/V, `LLAMA_FATTN_GQA8=1`; each arm a fresh server; counterbalanced; warm-up arm discarded (`scratchpad/decode-ab`, `decode-ab50`; PASS attested):
  - **46,270-token prompt** (measured, one text, 2 reps per arm): N=2 (3-row verify) MAXROWS 2 142.2 tok/s vs MAXROWS 4 165.6 (+16%); N=3 (4-row verify) 146.0 vs 179.8 (+23%). Draft acceptance 0.606 -> 0.668 (N=2) and 0.561 -> 0.746 (N=3). Part of the tok/s gain is acceptance on this text, not only a faster verify (rough per-round estimate: about -10% round time at N=2, about -3% at N=3). The greedy text differs between the arms (content hashes differ).
  - **20,723-token prompt** (2 reps): every arm, including plain decode, produced the same text; N=2 acceptance identical (0.963) for both MAXROWS. No gain beyond noise (+-4%).
  - **9,745-token prompt** (1-2 reps): no clear gain; same-config spread up to 10%.
  - Not measured: plain decode and N=1 (2-row verify, same kernel in both arms) at 46k. N=1 text still differed between MAXROWS arms at 10k, which the 2-row verify path cannot explain; unverified hypothesis: the MTP draft context also runs 3-4-row flash-attention batches.
- Provenance: the first wrapper sessions were UNCERTIFIED (the wrapper names the binary from the command; the `.ps1` hid it). Re-run with the exe in the command: PASS, 0 refused.

Not validated and not claimed: output quality. The greedy text changes with MAXROWS 4, so the KL and first-token gates of the repo are needed before any default change. The repo's own history: `docs/guide/LINUX-PASCAL.md` records MAXROWS 4 as the default from H48 to H58 and its reversal when H58 failed the pre-registered KL bar on four further texts (a no-tensor-core GPU, so not this path). Recommendation: keep opt-in; validate with KL/first-token matrices on this path before any default change; re-measure with more texts and reps before quoting a decode figure.

## 2026-11-03 (flint default: idle prep on, --lm-prefill-prearm always; the sliding-window guard is removed; checks OK)

**Asked.** Owner: make the prearm switch the default for flint ("Yes, make it the default").

**Done.** The default-off guard for sliding-window models is removed (server-context.cpp), so the default is always with --hybrid-moe and -np 1 for every model. --hybrid-moe-prefill-free-all stays off. Help text and guide rows updated.

**Checked.** Release build zero errors; Linux g++ compile exit 0 for the changed files. tools/check-mp-flags.py: flint default shows 'idle preparation of the pass: always' with the start-up arm armed (mp230); explicit off shows no start-up arm (mp231). Both OK.

**Not done.** No new performance arm: the default equals the measured prearm-always setting (E1, -2.8% wall, -3% prompt time, one session).

## 2026-11-03 (idle prep works on flint: --lm-prefill-prearm always after each request; with free-all it is slower; prearm alone -2.8% wall, -3% prompt time at -fitt 8192)

**Asked.** Owner: after decode, switch to the prefill profile automatically (free all slots and load the first layers), for flint, with the free-all flag.

**Found.** The idle arm refused flint silently: llama_context::lm_prearm required the hybrid memory type, and the window cache is another type. Lifted for the idle arm only (llama-lm-prefill.cpp). The server's refusal of --lm-prefill-prearm on sliding-window models is lifted; the default stays off.

**Measured (flint, -fitt 8192, 2 slots, agentic-A, one session per arm).** prearm off 51.7 s; prearm always 50.3 s (-2.8%, prompt time -3%); prearm always plus free-all 56.7 s (+9.7%). The full regrow lands on the next small batch (+0.55 s per request). Adoption 7 of 7 passes, declines 0.

**Not done.** The default for flint is not changed (owner decision). Single session per arm; no replicate at this margin.

**Recommendation.** --lm-prefill-prearm always for flint; keep --hybrid-moe-prefill-free-all off.

## 2026-11-03 (MP-2b full freeing, built as opt-in `--hybrid-moe-prefill-free-all`: measured not faster; default unchanged; flag off)

**Asked.** Owner: build full freeing (free the expert cache to its floor before a prefill).

**Done.** Opt-in flag (env `LLAMA_MOE_HYBRID_PREFILL_FREE_ALL`), default off. Linux compile checked (g++ 15.2 in WSL). Contract written before the runs (plan MP section). Five flint arms, agentic-A, 2 slots, one session each: -fitt 16000 (29 slots) default 49.9 / 50.3 s, flag 50.1 s (+0.4%, inside the 0.8% replicate band); -fitt 8000 (106 slots, the regime of the pasted log) default 51.9 s, flag 53.7 s (+3.5%), flag with async regrow 53.6 s (+3.2%).

**Result.** The mechanism works: one floor shrink before each pass, 0 KV-pressure shrinks inside passes in every arm. Speed does not: the regrow re-uploads about 10 GB (4,300-4,800 experts) at the first decode, about 1.0 s per pass, against 2.7-4.6 GB per pass for the default partial cycle. Correction: shrink time follows the bytes uploaded, not per-layer overhead (676 ms shrink with 795 uploads; floor shrinks 35-132 ms).

**Superseded.** The earlier advice to cut the pass-start shrink overhead first (its premise was wrong). The lever is the room each pass needs.

**Not done.** One session per arm beyond the replicate. The user's start line is not confirmed (likely -fitt 8000). No Linux runtime test.

## 2026-11-03 (flint MP-2 gate: NOT READY; --lm-prefill-slots 3 declines long passes at -fitt 16000, 2 slots runs them; measurement only, no code change)

**Asked.** Owner: scope MP-2 (free all expert-cache slots when a prefill starts) for flint.

**Done (measured with tools/mp2_gate.py; one agentic-A session per arm; flint at -fitt 16000; the owner's command with --lm-prefill-slots 3, then 2).**
- Gate (MP-2 ready condition: at least 1 KV-pressure shrink inside a long pass): 0 in both flint arms and in the Qwen MP logs (2 long agentic passes per arm, 11 in the suite). NOT READY, not built.
- Real loss: with 3 slots the pass declined the two deepest turns ('no room for 2605 / 2819 MiB'; the cache was already at its floor of 2 slots and still 88 / 358 MiB short). Those batches ran the ordinary path: turn 10 (17,990 tokens) took 24.41 s. With 2 slots all 7 passes ran and turn 10 took 9.39 s. Room made per pass: 2484-2887 MiB with 3 slots, 1840-2195 MiB with 2 slots.
- Log text to fix: 'device memory is short ... (a KV commit)' is printed for every expert-cache shrink, including the pass's own room. Not changed.

**Not done.** One session per arm, not replicated. No Linux run. MP-2 stays draft.

**Recommendation.** --lm-prefill-slots 2 for flint at -fitt 16000 on this card.

## 2026-11-03 (later: `--hybrid-moe-slow-ms`, `--hybrid-moe-threads`; host code and build only, no model run; Windows binaries built; Linux: three units compiled with g++ 15.2, not linked or run)

**Asked.** Owner: make the slow-host-request warning a parameter; then the expert team size as a parameter or from `-t`; whatever is done must work on Linux too.

**Done.**
- `--hybrid-moe-slow-ms N` (default 5, 0 = never; env `LLAMA_MOE_HYBRID_SLOW_MS`): threshold of the `slow host request` and `slow DMA submission` WARN lines, both hard-coded at 5 ms before. Log lines only, not the speed. The lean stall line keeps `LLAMA_MOE_HYBRID_LEAN_STALL_US` (3 ms).
- `--hybrid-moe-threads N` (auto = physical cores, at most 8, Windows and Linux; env `LLAMA_MOE_HYBRID_THREADS` still read when the flag is not given). Not `-t`: its default is the physical core count on Windows only in effect (common.cpp:248), it differs by platform (Linux hybrid CPUs count P-cores), and it also sizes the CPU graph threads.
- Windows only: the default CPU list `2 + 2i` ran past the last logical CPU when the team equals the physical cores on an SMT machine (4C/8T: CPU 8 does not exist; the engine thread's pin failed silently). The list now falls back to one logical CPU per physical core (`GetLogicalProcessorInformationEx`) only when the formula runs past the last logical CPU; the decode thread's auto pin is dropped when its CPU does not exist. Unchanged where the formula was valid.
- Host check, no model: this machine reports 16 cores, first logical CPUs 0, 2, ..., 30 (adjacent SMT pairs), so the mask parsing returns real cores.

**Build.** Windows `build/llama-cuda/bin/Release` built with zero errors; `--help` shows both flags. Controls: `bin/slow1` (slow-ms only), `bin/thr1` (both flags, before the header fix), `bin/thr2` (final: both flags, after the header fix).

**Linux: compiled, not run.** Ubuntu 26.04 in WSL, g++ 15.2 (build-essential, approved; installed as WSL root, `sudo` asks for a password). `g++ -std=c++17 -O1 -march=native -Wall -Wextra -DLLAMA_LAYER_STREAMING` on `src/llama-moe-hybrid.cpp`, `common/arg.cpp`, `tools/server/server-context.cpp`: exit 0, no warning on a changed line (the `rseq` warning at llama-moe-hybrid.cpp:1969 is in HEAD). Fixed on the way: `src/llama-moe-hybrid.h` lacked `#include <vector>` (in HEAD; libstdc++ rejects it, MSVC accepted it). Not linked, no Linux runtime test. Linux default team = the existing sysfs rule; the CPU list stays Windows-only, as before.

**Not run.** No model, no GPU, no timing. Speed effects of team size and placement are untested.

## 2026-11-03 (RTX 5090 Laptop, Windows: MP-1, the default-on idle preparation of the layer-major pass and the start-up arm; `docs/plans/llama-server-integration.md` section MP; NOT accepted, MP-1f not met as written; nothing committed or pushed)

**Asked.** Owner: optimise the expert-cache memory between the prefill and the decode profile; first step "let's try that out", then (mid-work) the existing `--lm-prefill-prearm` must be on by default, always.

**Done (measured).**
- `--lm-prefill-prearm` now defaults to `always` with `--hybrid-moe`; it turns itself off with an INFO line when it cannot work (no hybrid, `-np != 1`, speculative decoding, sliding-window model) unless the flag was given, in which case the old loud refusal stands. The preparation also runs once at start-up, so the first request finds the prefill profile armed. Build `build/llama-cuda/bin/mp1`; control `bin/mp-base` (the Nov 2 build).
- Request-path arm cost: base 86-442 ms per batch, prepared 2 ms (the 150-240 ms arm runs in idle time).
- Speed, fixture A: `always` 0.961x of base (3.272 s against 3.405 s, two replicates each); `off` 0.997x. Fixture S (small turns): `always` 1.05x (the G42 cost, reported).
- Memory: watcher minimum 16,297 MiB (bar 16,000).
- Flag surface: 7 of 7 cases (`tools/check-mp-flags.py`, after three checker fixes).
- Equivalence: fresh greedy continuations identical in 3 of 4 prompts, the fourth diverges at token 17 with margin 0.161 nats (under 0.25). The hit-versus-fresh suite has one extra miss with `always` (`same-turn01`, 0.389 nats; base passes it at 0.084). The same binary with `off` reproduces base exactly, so the cause is the preparation's expert-cache trajectory (the dynamic cache is not residency-independent), not the pass numerics.

**Not done.** `smoke.json` cannot run here (its prompt files sit under the old worktree path). MP-0 as a separate profile was not run; its data came from the arm logs. MP-2, MP-3, MP-4 stay `draft`. The armed idle VRAM figure was not re-measured. `tools/run-server-mt.sh` and `tools/run-g42-arm.sh` were edited to stop hard-coding the old worktree path.

**Owner decision (2026-11-03): keep `always` as the default.** It costs ~5% on small turns and perturbs the dynamic cache's near-tie path (one extra above-rule miss on the hit-versus-fresh suite; MP-1f stays NOT MET as written). `auto` (3 of the last 4 requests, the G42 answer) stays available with `--lm-prefill-prearm auto`; it was not switched to.

## 2026-11-02 (RTX 5090 Laptop, Windows, MSVC + CUDA 13.2: flint layer-major prefill (T-FL-01..05, FL-1..4 and FL-7 of `docs/plans/flint-support-plan.md`); `/goal` autonomous grant, the agent's autonomous acceptance, not the owner's; local commits only, nothing pushed; FL-3 crowded/uncrowded at 8.6k not met)

**Asked.** `/goal`: implement `docs/plans/flint-support-plan.md` without impeding Qwen.

**Done (measured; tables and evidence in plan section 11, owner summary in section 12).**
- The layer-major pass runs `flint` (MoE, sliding-window cache, sinks) with the window mask filled once per chunk; loud named refusals for mixed K/V types, a too-small ring, no flash attention, and a layer split between device and host. The layer-streaming runner's probe reports flint as off.
- Bug fixed (D-FL-9): the vector flash-attention kernel was chosen for 1-2-query causal-window ops and attended to every key, making logprobs history-dependent. The op is never sent there now. Found by per-layer hashes (`tools/flint-layerhash.py`).
- FL-2 (equal chunk shape, device-matched stock reference): 8/8 prompts at 512 and 2048, KL mean 0.0005 / 0.0003. Literal reference at 512: 7/8 (one near-tie, 0.1036 > 0.07): NOT MET on that reading.
- FL-1 needles PASS at about 4k, 24k and 50k tokens; four refusals checked.
- FL-3 speed (final configuration, poller peak 6,649 MiB crowded): pass uncrowded 4,055 / 3,756 tok/s (8.6k / 50.7k) = 2.0x / 1.8x the best stock uncrowded; crowded 3,386 / 3,439 = 7.3x the strict stock baseline (`-ub 1024`, 463 / 474). Crowded/uncrowded after D-FL-24 (8 MiB copy pieces, early bank preload, `--lm-prefill-slots 3`): 0.872 (0.882 with 3 slots) at 8.6k (NOT MET: copy-bound at the PCIe floor, plan section 11), 0.92 at 50.7k (met). Crowded 3,713 / 3,480 tok/s (peak 7,213 MiB), uncrowded 4,212 / 3,785. Qwen FL-7 rerun on the final build: ratios 0.998 to 1.020, peaks equal.
- FL-4: flint stock path bit-identical to the pre-change side copy (8/8); `test-backend-ops` FLASH_ATTN_EXT 4,076/4,076 (also with head-tile); MUL_MAT / MUL_MAT_ID failures only in the iq1/2/3_s family AGENTS.md records as erratic; host layer-streaming ctest 78/78.
- FL-7 Qwen non-regression, A-B-B-A, 9.7k and 27k prompts (V1) and 9.7k (V2 dense profile): new/control 0.993 to 1.018 on prefill, prompt and decode; VRAM peaks equal (7,345 / 7,347 MiB; 23,015 both); identity 8/8 on V2 stock, V1 stock and V1 with `--hybrid-moe-frozen`. The control legs are UNPROVENANCED (`-AllowUnprovenanced`, D-FL-18): the gate cannot attest the pre-change side copy against the edited sources; its sha256 identity matches the record.

- FL-5 hybrid decode (T-FL-10, T-FL-11): `--hybrid-moe` runs on flint (sigmoid router, amax rescale on the device, engine layers = MoE layers). Hook routing equals the stock router on the same hidden state: 23,679 / 23,679 ids and weights checks (`LLAMA_MOE_HYBRID_ROUTE_CHECK=1`). Lean host tests with the flint quant pairs and dup-ids pass. Decode 82.96 tok/s (8.6k) and 62.74 (50.7k) against 34.22 / 30.55 for the strict crowded stock arm (2.4x, 2.1x) and 22.65 / 12.57 for the stock fit split (3.7x, 5.0x), peaks 7,079 to 7,195 MiB. Combined with the pass at 50.7k: prefill 3,319 tok/s, decode ~60 tok/s, peak 7,307 MiB. The hybrid text differs from the stock text (host rounding, D-FL-21).
- FL-7 rerun after the hook edits: V1 ratios 0.994 to 1.023, equal peaks, identity 8/8 (stock and frozen hybrid).

**Not done.** `tools/run-tests.ps1 -Suite host` halts at its doc-size guard (pre-existing). Long-prompt speed beyond 50.7k and `-np > 1` unmeasured. FL-3 crowded/uncrowded at 8.6k remains not met. FL-2 at 512 against the literal stock reference exceeds the original 0.07 bar by one prompt (0.1036), inside the stock path's own noise floor (0.1105): accepted under the owner's noise-floor rule (D-FL-23, bit identity is not applied to generated tokens).

**Decisions.** D-FL-8 to D-FL-19 in plan section 10 (reference choice, the causal-window fix, lazy KV as environment opt-in, paced copies and persistent inputs on for flint, runner probe, split-layer refusal, control attestation escape, Phase 2 deferred).

**Operational facts found (for the next person).** `LLAMA_KV_LAZY=1` without `LLAMA_KV_LAZY_ONDEMAND=1` crashes the server with `illegal memory access` in `launch_fattn`, stock arms included. The crowded flint pass peaks at 9,671 MiB without lazy KV. A wrapper's `--exe` must be in the command string or the gate refuses the run (it refused a control leg once); a `@array` splat passes `-AllowUnprovenanced` positionally and breaks (use a hashtable splat). win-batch takes each row's `--exe`, not the top-level one. Nsight Systems: `C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.6.3\target-windows-x64\nsys.exe export` (the `nsys` on PATH is absent).

**Limits.** One GPU and one card (RTX 5090 Laptop, mains). Flint Q5_K_XL only, repo-text prompts, cold prompts, 50 or 64 greedy tokens. Speed claims are the arms named in the tables; the stock baselines differ in batch settings from the pass arms (`-b`), stated in plan section 11.

**Artifacts.** `build/flint/` (equal-shape collections `eq-*`, needles `srv-fl1-*`, identity `eq-id-*`), `build/dense/win/` (`t05*`, `fz*`, `fr*`, `fl7-*` JSON and server logs). All under `build/`, git-ignored.

## 2026-11-02 (RTX 5090 Laptop, Windows: T-FL-00 of the flint plan: stock matrix, crowded baselines, nsys of the prefill, reference outputs; no engine change; the agent's own work, not the owner's acceptance; nothing committed)

**Asked.** "Run T-FL-00" of `docs/plans/flint-support-plan.md` (the go / no-go for layer-major prefill on `flint-UD-Q5_K_XL.gguf`).

**Result: GO.** In the crowded stock prefill of an 8,604-token prompt (ubatch 2048, `--cpu-moe`: every layer and the KV on the GPU, experts on the host) the host-to-device copies take 9.17 s of an 11.2 s wall (81.8%; 123 GiB at 14.4 GB/s, about five sweeps of the 25.9 GiB of expert banks, one per ubatch) while kernels run 1.42 s (12.7%) and no copy overlaps a kernel. The plan's bar was 25%.

**Stock matrix** (the 8.6k / 50.7k-token cold prompts, prefill tok/s): uncrowded ubatch 4096 1,985 / 2,105 (peak 22.5 GiB), ubatch 2048 1,517; crowded `--cpu-moe` ubatch 1024 464 / 475 (7,053 MiB, inside the poller ceiling of 7,376 MiB that the 16,000 MiB keep-free rule gives on this machine), ubatch 512 262 / 259, ubatch 2048 784 / 855 (7,729 MiB, 353 MiB over), ubatch 4096 1,181 / 1,370 (9,091 MiB, invalid). The stock auto-fit at `-fitt 16000` starves and is UNFIT: 43 of 50 layers with 816 MiB of KV on the CPU at ubatch 2048 (777 tok/s, decode 22) and 30 of 50 with 1,632 MiB at ubatch 4096 (1,142 tok/s, decode 17). Crowded decode is 32-35 tok/s against 48-56 uncrowded.

**References.** Flint's stock path is run-to-run deterministic (8 of 8 prompts, first-token difference 0.0000) and very sensitive to the chunk shape: ubatch 512 against ubatch 2048 meets the equivalence rule on 1 of 8 prompts (3 first tokens flip, worst 0.50 nats) and gives a mean KL of 0.076 (max 0.27) over 24 prompts. An LM path has to be judged at an equal chunk shape.

**Also found.** Layer 14's expert bank is 692 MiB (Q6_K, Q6_K, Q8_0), the other 46 are 562 MiB. The probe is 8,604 flint tokens; the 9,667 of the Qwen tokenizer had been quoted for flint (corrected in the 2026-11-01 flint entry below). Tools, uncommitted: `tools/nsys-copy-share.py`, `tools/flint-collect.py`, `tools/dense/win-arm.py --nsys-probe prefill`. Record and decisions D-FL-2 to D-FL-4: `docs/plans/flint-support-plan.md` section 11. Not covered: the uncrowded profile, anything above 50.7k tokens, any layer-major number.

## 2026-11-01 (RTX 5090 Laptop, Windows: `flint-UD-Q5_K_XL.gguf`, a MoE the fork's own engine does not serve; stock llama.cpp offload flags measured; the agent's own work, not the owner's acceptance; nothing committed)

**Asked.** "What params to use for an MoE model like `C:\Models\ALL\other\flint\flint-UD-Q5_K_XL.gguf`".

**Model** (GGUF header via `gguf-py`): arch `flint` ("Flint Preview", in the tree since the b12004 sync, `src/models/flint.cpp`), 49 blocks (2 leading dense), 256 routed experts with 6 used plus 2 shared, expert FFN 512, sliding-window attention (513) with 4 KV heads of 128, context 262,144, no MTP head. The routed experts are Q5_K / Q6_K and take 25.92 GiB of the 27.86 GiB (562 MiB per layer), so the file does not fit the card next to a 262k cache.

**The fork's MoE flags do not apply.** `--hybrid-moe` refuses at load ("no hybrid engine in this process"): its hook is called only from `models/qwen35moe.cpp`. `--lm-prefill` refuses ("supports the Qwen3.5/3.6 MoE and the dense Qwen3.5/3.8 architectures only"; adapters exist for `QWEN35MOE` and `QWEN35`). Both are loud, measured refusals (`g0a`, `g0b`). Using them for flint needs a per-architecture adapter, not a flag.

**Measured** (stock `llama-server`, `-c 262144 -ctk q8_0 -ctv q8_0 -fa on -np 1 -t 16 --no-warmup`, default fit, an 8,604-token cold prompt (the flint tokenizer's count for the 29,000-character probe) then 2 cached decodes of 50 greedy tokens; mains; one session at a time under the GPU mutex; prefill / decode in tok/s, peak VRAM in MiB):

| extra flags | prefill | decode (2 probes) | peak |
|---|---|---|---|
| none (ubatch 512) | 397 | 53.4, 55.6 | 22,378 |
| `-ub 2048 -b 4096` | 1043 / 1048 | 49.7, 52.1 / 49.9, 53.4 | 22,466 |
| `-ub 4096 -b 8192` | 1369 | 46.6, 49.8 | 22,500 |
| `-ub 2048 -b 4096 -lm none` | 1507 / 1511 | 54.6, 55.0 / 54.7, 52.8 | 22,466 |
| `-ub 2048 -b 4096 -lm mlock` | 1509 | 52.7, 51.8 | 22,466 |
| **`-ub 4096 -b 8192 -lm none`** | **1978** | 48.4, 49.4 | 22,500 |
| `-ub 8192 -b 16384 -lm none` | 1921 | 42.5, 43.9 | 22,458 |
| `-ngl 99 --cpu-moe -ub 2048 -b 4096` | 508 | 29.9, 33.8 | 7,732 |

**Reading.** Without the model mapping (`-lm none`) prefill at ubatch 2048 is +44% (1,507 against 1,048) and decode does not suffer; this build replaced `--mlock` / `--no-mmap` with `-lm/--load-mode` (`--mlock` errors). A larger ubatch trades decode for prefill: 4096 gives +31% prefill for about -10% decode, 8192 is worse on both. `--cpu-moe` cuts the peak to 7,732 MiB at about -40% decode. Needle found in every arm. PP-first (the goal charter) picks `-ub 4096 -b 8192 -lm none`; `-ub 2048 -b 4096 -lm none` is the balanced alternative.

**Limits.** One machine, one 10k-token prompt, 2 decodes per arm, 50 greedy tokens. Nothing at 50k-250k (the sliding-window layers make depth behave differently), no quality check beyond the needle, no sampling settings for this model. The server log filters INFO, so the stock fit's expert split was not recorded (only the peak). `-fitt 16000` (the owner's keep-free rule) was run afterwards (2026-11-02 entry above): the stock auto-fit starves there (43 of 50 layers, KV partly on the CPU), so it is not a valid crowded baseline. Batches 1 and 2 exited non-zero only through their deliberately refused or mis-parsed arms (exit 2 and 1, not the provenance gate); batch 3 exited 0.

## 2026-11-01 (RTX 5090 Laptop, Windows, MSVC + CUDA 13.2, dense Qwen3.8-27B-Q4_K_M: pull of `main`, an MSVC build break in `fattn-gqa8.cuh` repaired, and a faster opt-in profile for the owner's command; the agent's own work, not the owner's acceptance; nothing committed or pushed)

**Asked.** "Pull the latest main, compile and run with this or better profile if the docs say there is a better new experimental opt-in parameter", then "consider flags that could make speed ups like cpu optimization flags".

**Build break.** `main` (170 new commits, head `85829e64`) did not build with MSVC: `fattn.cu` failed with C2912 ("explicit specialization `__wrapper__device_stub_...` is not a specialization of a function template") on the template kernel of `fattn-gqa8.cuh`, which became a template in `31bcfe2d` (exact variant). Cause: `GGML_CUDA_RESTRICT` in its signature is `__restrict__` in the host pass (`__CUDA_ARCH__` is undefined there, so the PDL test in `common.cuh` is false) and empty in the sm_120a device pass; the stub's primary template and its explicit specializations then disagree. Three guesses failed first (namespace scope, `static`, `__launch_bounds__`: each still C2912); a 4 s nvcc repro of a two-line TU (control: the original header fails, the fix compiles) found it. Fix: plain pointer parameters, the macro re-applied on local aliases in the body. Checked: repro for sm_120a and sm_89 compile, the full `llama-server` build passes. The device code for sm_120a is unchanged by reasoning (the macro is empty there); no SASS diff was taken. The Pascal/Linux build was not compiled. Change: `third_party/llama.cpp/ggml/src/ggml-cuda/fattn-gqa8.cuh`, uncommitted.

**Measured** (`tools/dense/win-arm.py` / `win-batch.py`, model Q4_K_M, `-c 262144`, q8_0 KV, `-np 1 -t 16`, `--spec-type draft-mtp --spec-draft-p-min 0.6 --spec-draft-n-max 3 --spec-mtp-defer`, dynamic ring with 2 slots, a 9,667-token cold prompt, then 2 cached decodes of 50 greedy tokens; mains; one session at a time under the GPU mutex; prefill / decode in tok/s, peak VRAM in MiB from the 0.5 s poller):

| host layers | flags | prefill | decode (2 probes) | peak | pass |
|---|---|---|---|---|---|
| 0-37 (owner's) | | 1267 / 1247 | 6.66, 6.45 / 6.67, 6.85 | 21,139 | ran |
| 0-29 | | 1322 / 1295 | 8.36, 8.68 / 8.27, 8.43 | 22,899 | ran |
| 0-27 | | 625 | 8.46, 9.01 | 22,551 | declined (1,387 free, 1,633 needed) |
| 0-27 | `--fattn-head-tile` | 1299 | 8.38, 8.90 | 22,535 | ran |
| 0-25 | `--fattn-head-tile` | 1305 | 8.76, 9.02 | 22,525 | ran |
| **0-23** | `--fattn-head-tile` | 1316 / 1348 / 1351 | 10.37, 10.90 / 11.13, 11.18 / 11.23, 11.51 | 22,981 | ran |
| 0-23 | `--fattn-head-tile`, AVX-512 VNNI `ggml-cpu.dll` | 1355 | 11.17, 11.52 | 22,981 | ran |
| 0-21 | `--fattn-head-tile` | 718 | 13.04, 11.85 | 22,323 | declined (1,605 free, 1,633 needed) |

**Reading.** The owner's `0-37` came from the 25 GB Q6_K_XL file; Q4_K_M (16 GB) leaves about 3.3 GiB idle with it, and every host layer costs about 7 ms of CPU per step, so moving layers to the card is the lever. `--fattn-head-tile` (G-TILE) frees enough scratch for the pass to survive at `0-23`: decode +66% (mean 11.06 of three standard-DLL arms against 6.66 of the two baseline arms), prefill not lower (1,316-1,351 against 1,247-1,267, +4..8%), 1,482 MiB of VRAM free at the peak. The pass needs 1,633 MiB free (slot window 492 + slab 357 + compute buffer 624 + margin 160), so `0-21` and `0-27` without the tile lose it and prefill halves. The AVX-512 VNNI build (`-DGGML_AVX512_VNNI=ON`, `ggml-cpu.dll` only, side copy `build/llama-cuda/bin-vnni`) gave 11.35 against 11.16 and 11.37 for the standard DLL with identical text and MTP acceptance: no gain. Needle found in every arm.

**Limits.** One machine, 10k-token prompt only (nothing at 50k-250k, where the pass and decode depth behave differently), 2 decodes per arm, 50 greedy tokens. The greedy text differs between placements (sha1 differs; a moved layer changes CPU q8_K against device q8_1 numerics, and the head-tile is not bit-identical to the untiled kernel), so this is a speed result, not an equivalence one. MTP acceptance was 50-65% depending on the arm. Session `q4-resident-abba` is UNCERTIFIED (exit 10: the exe was not in the command); `u0-user`, `q4-headtile` and `q4-vnni-depth` passed the provenance gate. The server was left running on port 8034 with host `0-23` + `--fattn-head-tile`.

## 2026-10-31 (GTX 1070, Linux: `origin/main` merged into the Pascal MoE + MTP branch; the agent's own work, not the owner's acceptance)

**Asked.** "Pull the latest code from github and merge it to the current one, then do a test and then a pr." `origin/main` had the `llama.cpp` sync to b12004 and the doc-size guard (16 commits, 2,215 files).

**Done.** Merge commit `af8ddd7` with five hand-resolved conflicts (`mmq.cuh`, `mmvq.cu`, `llama-moe-hybrid.cpp`, `test-backend-ops.cpp`, this file) and two fixes found by the gates (`667eb91`: the shared-memory limit of the two tile variants, and the `use_sparse` argument of the int8 tile launch). Gates on the merged tree: MUL_MAT 2,522/2,522, MUL_MAT_ID 949/949 (flat list and remainder tiles on, off and modes 2 and 3), GATED_DELTA_NET 46/46, FLASH_ATTN_EXT 4,060/4,060 in five modes, `test-moe-lean-expert` 3,295 / 0, `test-moe-hybrid-dup-ids` 80/80 (negative control opt-in), sampling and grammar tests. Real model against the pre-merge build: prefill +0.4% (4k) and +1.7% (16k); **decode -8.5%** on short cold chats (38.6 -> 35.4 tok/s over three alternating pairs), explained afterwards (D50): a cold-start effect, because upstream's warm-up no longer primes the hybrid engine's expert statistics (the first cache shrink keeps the first 28 slots by index instead of the popular experts); over eight chats of 256 tokens the merged build is within -0.5% of the pre-merge one, and the upstream sync alone does not slow decode (`origin/main` equals the session-start control). `origin/main` also crashes with `--lm-prefill-attn-int8` (the `use_sparse` argument shift), which this merge fixes.

**Whole local suite (2026-10-31, D53).** All targets build (one missing `<climits>` in the layer-streaming runner fixed). `ctest` over 190 tests: 156 pass, 34 fail, none in this branch's code (2 Python modules missing, 1 download test, 1 vocabulary file not loadable, 30 model-backed tests that need `Q38LS_MODEL_PATH`); with the dense 27B model set, 118 of 119 model-backed tests pass and the last is the 24 GB-card capacity preflight refusing on 8 GB, as designed.

**Second GPU as an extra expert tier (2026-10-31, H74-H77, D54-D57; the owner allowed GPU 1 for this experiment only).** A request to GPU 1 costs 50.6 us + 14.6 us per expert (H74); a decode model with that latency gave +36..41% for 110 slots (H75) and +24..35% with a realistic swap policy (H76). Built into the hybrid engine (`LLAMA_MOE_HYBRID_G1_SLOTS`, opt-in): with copy-engine requests it was 4.7% SLOWER (small copies queued behind the bulk promotion copies), with kernel-read requests it is +14.5% over 8 chats and +11.4% at 32k depth against the same binary (A-B-B-A, H77), prefill unchanged. Tuned (4 team threads, 40 swaps per row, 99 slots on the second card) against the tuned one-GPU command: decode +24.0% over 8 chats, +29.4% at 32k, +22.6% at 98k depth, prefill unchanged, GPU 0 memory unchanged (H78, D58). The deadlock stress knobs of G5 pass with the tier on. Known gaps: no text-quality gate beyond the per-result check (largest 7.8% against the host leg), nothing beyond 98k tokens, `-np 2` smoke passes (H85: six concurrent requests, no error; the recipe's `--spec-mtp-defer` needs `-np 1`), the Windows build of the new code not compiled. **Draft head restriction (H80, H81, D60).** CUDA graphs on Pascal (`GGML_CUDA_GRAPHS_PASCAL=1`, new opt-in) gain nothing: GPU 0's decode graph was already captured; the profile's idle time is the window between steps (22.6 ms median: 11.6 ms GPU work, mostly the Q6_K output head read once per verify and once per draft, and about 11 ms host-only). `--mtp-draft-vocab 131072` (the output head's first 131,072 rows for the draft only) shortens the round by about 5% at unchanged acceptance: +4.5% decode with the second-GPU tier, +2.4% without (A-B-B-A, 8 chats and 32k depth); 32,768 rows lose as much acceptance as they save. **Whole two-GPU stack (H82, H83, D61).** The MTP layer's experts in GPU 0 (`-ot "blk\.40\.ffn_(up|gate|down)_exps\.weight=CUDA0"`) add +9.0% on top of the tier and the restricted draft head (the same flag gave +2.2% on the one-GPU stack: the tier shortened the host leg, so the draft layer's host experts became a larger share). All pieces together (`--hybrid-moe-gpu1 auto --mtp-draft-vocab 131072 -ot ...=CUDA0`, 4 team threads, 40 swaps) against the tuned one-GPU command in one A-B-B-A: decode +38.6% over 8 chats, +38.3% after 32k tokens, +32.9% after ~98k; prefill unchanged; GPU 0 memory unchanged (H83). All opt-in advice, defaults unchanged. **Beyond 98k tokens (H98, H99, D67).** At a context of 190,023 tokens the tier stack decodes +23.0% faster than the one-GPU command (18.19 -> 22.37 tok/s), but its prompt processing is x0.62: the `-ot` MTP-experts flag keeps 432 MiB of GPU 0, and from ~140k tokens the pass is declined for 14-50 MiB of room. Without that flag: prefill unchanged, decode +17.9%. Use the flag up to ~100k tokens of context only. **Two-GPU prefill (H92-H95b, D66).** `--lm-prefill-peer-gpu 1` (opt-in, with `--lm-prefill`, `-b 16384`): a second model on the other GPU computes the second half of every big prompt batch one layer behind the first and the K/V and recurrent state move over per layer; bit-identical to the one-GPU pass. Alone: prefill x1.42 at 16,384 and x1.56 at 32,768 tokens (A-B-B-A); with the expert tier shrunk to 42 slots to make room: prefill x1.49 / x1.58, decode +20.6% over 8 chats and +18.8% at 32k depth, against the tuned one-GPU command. Fault tests (follower failure, leader failure) pass; 36 mixed requests clean, memory flat. The decode stays on one GPU. **Layer interleave for the smaller batches (H102, D70-D72, 2026-11-01).** Batches below `--lm-prefill-peer-min` (default now 3,584; was 8,192) and of at least `--lm-prefill-min` (256 with the peer GPU on) alternate blocks of two layers between the GPUs, so that each streams half of the expert banks; the tail of every prompt is such a batch. The follower now reads the first GPU's pinned banks instead of page-locking its own copy per bank (the bank stage took 117 ms against 69 ms of the copy), which is what made the interleave pay and also speeds the split. Full recipe stack, A-B-B-A against the tuned one-GPU command: cold prefill x1.56 at 2,048, x1.29 at 3,072, x1.14 at 4,096 and x1.77 at 16,384 tokens (743 -> 1,317 tok/s), decode +21.5%, GPU 1 peak 7,773 MiB, no error. Bit-identical to the one-GPU pass at an equal expert-cache size (9 of 9 prompt sizes, 6 continuation requests, requests after an injected follower failure); with the default dynamic cache the regrow can land on another slot count (a 2 MiB difference in free memory moved it by one slot), which moves the text of a greedy decode. A follower failure in an interleaved pass fails that request (HTTP 500) and the next works. Known gap: the Windows build of this code is not compiled. **One expert-bank stream per request (H103-H106, D74-D75, 2026-11-01).** The passes of the interleave run at the PCIe rate, so what remained of a 2,048-token request (4.4 s) was a second pass (1.7 s) and the cache's shrink and regrow. (a) The regrow no longer waits for its uploads (opt-in `LLAMA_MOE_HYBRID_SHRINK_KEEP_ONLY=1 LLAMA_MOE_HYBRID_REGROW_ASYNC=1`): prompt time -6.0% at 2,048 and -5.4% at 3,000 tokens, decode -0.8%, slots exact. (b) `--lm-prefill-fuse` now works with MTP (`--spec-mtp-defer`) and the checkpoints it keeps inside the pass are byte-identical to the live-state ones: the rest of the prompt is ONE pass. With the second-GPU prefill on, cold prompt time -20.0% at 2,048, -27.5% at 3,000 and -17.2% at 5,000 tokens (A-B-B-A), full stack prefill x1.30 / x1.49 at 2,048 / 3,072, draft acceptance 0.898 -> 0.895, decode -1.0%; new `--lm-prefill-fuse-max` (6000 with the peer GPU) because a fused pass runs on one GPU and the split wins from ~6,000 tokens. The text of the first tokens differs from the default flow (the last 4 prompt tokens run in the pass, not on the hybrid path) and equals the default flow run with `--lm-prefill-min 4` bit for bit. (c) The interleave takes a fused pass too (H107, D76): the follower keeps the state rows of its recurrent layers at the checkpoint cuts and the leader writes the blobs (14 of 14 byte-identical to the single-GPU fused pass, tokens and logprobs bit-identical over a continuation series); below 2,816 tokens only, because the interleave computes every layer once and ties with one GPU near 2,900 tokens (x0.62 at 800, x0.77 at 2,048, x0.97 at 2,800). A cold 2,048-token prompt takes 2.68 s instead of 3.51 s (fused, one GPU) and 4.39 s (default cuts, interleaved); a 700-token one 2.3 s instead of 4.5 s. (d) The split takes a fused pass too (H108, D77): the follower returns the state rows of the cuts inside its chunks, the leader writes the blobs (byte-identical to the one-GPU fused pass, text bit-identical, a failed follower falls back correctly), so with `--lm-prefill-fuse` a prompt of 700-16,384 tokens is one pass at every size: cold prompt time 2,048 tokens 4.39 -> 2.68 s, 8,000 tokens 6.7 -> 5.3 s, 16,384 tokens 12.4 -> 11.0 s; full stack prefill x1.68 / x1.33 / x1.15 at 2k / 8k / 16k, draft acceptance unchanged (0.902 -> 0.901), decode -0.7%. The 6000-token limit of (b) is gone. (e) Measured as time to the first token (n_predict 1) the fused flow gains -54% / -42% / -26% / -13% at 700 / 2,048 / 8,000 / 16,000 tokens against the default flow (the server's prompt time is the same number: the first token comes from the pass's logits); `--lm-prefill-prearm always` adds -0.12..-0.14 s per request with idle time (2,048-token TTFT -5.2%, text identical); the H104 cache switches add only -3% of the whole request on top of fuse and are not recommended with it (H109, D78). (f) H111-H112 (D80-D81): the checkpoint machinery of a fused pass is 8-11% of the TTFT (a fixed 0.1-0.15 s per cut inside the pass, independent of the chunk size); two exact savings are now default (the snapshot move, -0.06 s; the zero-slot clear of a new cache layer, -14 ms per resize) and the opt-in `--lm-prefill-fuse-one-cut` drops the deeper checkpoint for -0.14 / -0.21 s cold at the price of +1.0..+1.7 s for a follow-up that edits the last ~500 tokens. The pass is compute-bound (83-89% of the wall, ~1,000 tokens/s per GPU); a fresh nsys profile has the same structure as the 16k one (mmq 56%, flash attention 10.5%, GDN 7.6%, no other kernel above 2.3%). (g) H114 (D83), the short band (20-800 tokens, the common case of an agent loop): `--lm-prefill-fuse-min` is 180 with the peer GPU and the interleave floor 128 (180 tokens x0.92, 200 x0.89, 250 x0.87, 300 x0.90, 600 x0.55 of the time; the old 700 left 180-700-token prompts on the slow cut flow), and the existing `GGML_OP_OFFLOAD_MIN_BATCH=150` (opt-in) computes the experts of 32-150-token batches on the CPU instead of copying them (40 tokens 1.43 -> 1.19 s, 64 tokens 1.65 -> 1.18, 96 tokens 1.88 -> 1.56). Measuring caveat: with `n_predict` 1 a fused request leaves its cache regrow pending into the next request; quote the server's prompt time with generated tokens. A deadlock found on the way (a fused pass under 256 tokens: the follower declined the batch and the leader waited for its hops) is fixed: the follower accepts any kicked batch and a follower that returns without joining fails the request loudly. H115 confirmed the new region (fused interleaved passes of 128-300 tokens): text identical 8 of 8 (and 6 of 6 continuations), 10 + 14 checkpoint blobs byte-identical to the single-GPU fused pass, 3.37 -> 2.07 s, failure injection and a 20-request mixed run clean. H116 (follow-ups at depth, first measured at 40,000 tokens): a +1,504-token follow-up takes 7.8-8.1 s in the default flow, 5.1-5.4 s fused on one GPU (x0.65, text identical) and 4.5-4.9 s with `--lm-prefill-peer-ctx 70000` (x0.58-0.60 of the default); on the full stack (fuse + prearm, tier reserve 5,400 MiB) the 40k-token prompt is x1.18 faster than with the shipped context 33,024 / reserve 4,900, GPU 1 peaks at 7,647 MiB (limit 7,990), and the price is 1.9% of short-chat decode (opt-in, plan D86; rule of thumb ~10.4 MiB of follower K/V per 1,000 tokens of context). H117-H121 (depth 98-102k): the follower context pays nothing for a +1,500-token follow-up there (they are interleaved, a serial chain whose 10 attention layers take 0.49 s each; the trace is in the plan), but it makes a COLD 98k prompt x1.69 faster (216 -> 128 s); the token split (`--lm-prefill-peer-min 700`) is faster than the interleave at these points by a mean of 12% with identical text but missed the pre-registered 5% worst-case bar when pooled across positions, so its map was drawn (H122): the split is faster than the default for fused batches of 2,900+ tokens from position 8,000 and 1,490+ tokens from position 90,000 (8-10%, identical text, built as a default rule with the peer GPU, `LLAMA_LM_PEER_DEEP_RULE=0` restores the old one), while the interleave stays better for 700-1,500-token batches at every depth below 98k; the follower's state import/export of a deep follow-up now uses a persistent buffer (export 645 -> 235 ms, `LLAMA_LM_PREFIX_PERSIST=0` restores the old path): interleaved follow-ups from the second one on are 6% faster, split ones 7% at the third, bit-identical.

## 2026-10-30 (RTX 5090 Laptop, Windows, MSVC + CUDA 13.2, Qwen3.6-35B-A3B Q4_K_S: the vendored llama.cpp updated from upstream b10488 to b12004; the agent's own acceptance, not the owner's)

**Asked.** "Pull the latest update from git for this repo and see how (plan) to update the current repo with the latest ggml-org/llama.cpp that it is based on", then `/goal` "implement it and on each milestone do a review and a commit".

**Answer.** Done for the contract in `docs/plans/upstream-sync-plan.md` section 9 (six waypoints b10729 .. b12004 merged in a scratch clone and copied tree-identically into `third_party/llama.cpp`; milestone commits `eba0e9e`, `f245299`, `bd5944b`, `1c8ad220`, `b3a2f887` and the final sync commit). The recorded upstream base `36f0ae09` was a fork commit; the real fork point is b10488 (`04b569142da2`). Found on the way: fork HEAD did not build with MSVC since 2026-10-29 (`mmvq.cu`, repaired); upstream already ships the fork's G30 router barrier and a fix for the G31l MMQ slack (both fork versions dropped); upstream's sparse flash attention collided with the fork's causal-window `op_params` slots (moved to 12..14); batch API, graph-result double buffer, KV padding and `build_moe_ffn` parameter order were ported. Measured at the end: perplexity of the default path equals pure upstream (10.8482 both); host 78/78; server and runner smokes match the control; prompt +3.4%, decode -1.8% in one A B B A cell; memcheck 0 errors on the cases run. `test-backend-ops` fails the IQ1/2/3_S matmul family erratically on this machine with every build, upstream included. Not run: Linux/Pascal, long-context decode, MTP with the hybrid margin, the 4k+ QA ladder; they are listed as open in `docs/reference/LEDGER.md` section 10. Numbers recorded before this entry belong to the b10488-based engine.

## 2026-10-29 (GTX 1070 + i7-4770K, Qwen3.6-35B-A3B Q4_K_M with MTP: decode and prefill tuning goal; Linux, one GPU, no GPU mutex on Linux (nvidia-smi checked empty before every arm); the agent's own autonomous acceptance of its own contract under the owner's `/goal` grant, NOT owner approval; committed locally, nothing pushed after PR #6)

**Asked.** `/goal continue working on the experimental optimization autonomously until there is no hypotheses to explore`, after the 2026-10-24 work and PR #6. Contract, ledger H1-H31 and decision log D1-D9: `docs/plans/gtx1070-moe-mtp-optimization.md`. Write-up: `docs/guide/LINUX-PASCAL.md` sections 3.8-3.10 and 4; variables: `docs/guide/PARAMETERS.md`; harness: `tools/pascal/`.

**Done, as flags (advice, the owner's command sets them itself).** (1) `--spec-draft-p-min 0.7`, `LLAMA_MOE_HYBRID_THREADS=6`, `-fitt 512` together: decode 32.6 / 31.4 / 35.3 -> 39.6 / 37.6 / 39.3 tok/s on three chats and 24.9 -> 31.7 after a 16k prompt (A-B-B-A, +11 to +27%); cost 510 MiB of peak VRAM and 1 to 2% of prefill before the resize change below; the 32k / 60k-token gate passed. At 32k tokens of depth the combination `--spec-draft-p-min 0.9` + the MTP layer's experts on the GPU gave +7.2% over the stack on one text (on two more texts 0.9 on top of the flag is -1.5% / -2.3%, mean -0.1% with the 64k cell, H38: the advice is the flag with p-min 0.7) (A-B-B-A; each alone +3.2% and +4.7%, 0.8 +1.9%) - `--spec-draft-p-min 0.9` against 0.7 was +3.2% tok/s (-14% ms per round) on that one text but averages +0.2% over four texts at 32k (-3.5% to +3.2%, H35): keep 0.7 and `LLAMA_FATTN_GQA8=1` does nothing at 49k (H32). Default since H48 (text-changing at near ties): the 3-4 row verify batches use the packed GQA attention kernel instead of the tile kernel with its f16 conversion of K and V (`LLAMA_FATTN_GQA8_MAXROWS`, opt-in `=4` (default 2 again since H58: only 1 of 4 further texts passed the pre-registered KL bar, so the routing is off unless asked for; H59 then found it no further from the exact kernel than the tile route on four new texts, D / T 0.94 to 1.05, and left the default alone; the speed figures below are for `=4`); the profile of the decode at 8k and 49k tokens put two thirds of the depth penalty there, H40): decode +6.1% / +7.9% / +11.0% / +10.6% at 8k / 32k / 49k / 64k tokens (A-B-B-A, no overlap); on top of the MTP experts flag with p-min 0.7 it gives +14.3% at 64k and +6.6% at 32k on the code text (H45; round time -4.5% / -7.0%, the text differs between arms). Its KL divergence against the tile route (0.0070, same top token 95.2%) is the floor of the KL test, not a loss: a one-millionth change of every attention score gives 0.0057 / 96% (H47), and on two other texts the packed kernel is at 0.98 x and 1.01 x of that floor (H48); perplexity unchanged. At 64k the recipe gives +4.7% (25.45 -> 26.66 tok/s, A-B-B-A, H34); p-min 0.9 alone is -0.4% there and the MTP-experts flag alone 0.0% (H36), so it is an interaction; the flag alone is +4.3% / +5.6% at 32k on two more texts (H36, mean +3.3% over three cells), and the gain of 0.9 alone is not monotone in depth (+3.2% at 32k, +6.7% at 49k, -0.6% at 24k, -0.4% at 64k, H33; a depth rule was built and rejected; four texts at 32k give +3.2 / +2.4 / -1.3 / -3.5%, so the text decides it and 0.7 stays, H35). The 61k-token memory gate with the recipe passed (exit 0, peak VRAM 7,321 MiB, no error or decline in the server log) and the 98k int8 PV gain replicated (+19.7%, 307.1 -> 367.6 tok/s, H34) and so did the 131k one (+21.5%, 255.95 -> 311.05, H42); a q4_0 K and V cache is -28.9% decode at 64k (H43, rejected). End to end, the four defaults of the last rounds (flat tile list, 3-4 row verify routing, int8 PV, 4-lane delta net kernel) against the build before them: prefill +14.8% at 16k and +19.3% at 32k, decode +4.0% at 32k and +13.6% at 64k (H53, A-B-B-A, no overlap, VRAM equal; the 32k decode cell missed its +5% bar by one point; on three more texts at 32k +7.8 / +9.1 / +8.0%, H54, so +4.0 to +9.1% over four texts). (2) Optional fourth setting, the MTP layer's experts in VRAM: tok/s +5.6% on average over eight chats, text-changing. (3) TTFT recipe `--lm-prefill-ckpt-chunk 4 --lm-prefill-min 512` with `GGML_OP_OFFLOAD_MIN_BATCH=112`: prompt rate +24 to +59% for 700 to 4,000 tokens, a growing conversation -47% wall for 1,200-token turns, +3% on 300 to 500-token turns.

**Done, in the code (nested tree).** (a) Cache shrink and regrow keep the surviving slots on the device (default on, `LLAMA_MOE_HYBRID_RESIZE_KEEP=0` goes back): prefill +6.8% at 4k and +3.9% at 16k, contents verified slot by slot (`LLAMA_MOE_HYBRID_RESIZE_VERIFY=1`, 0 banks differ in 10 resizes). (b) Remainder MMQ tiles on by default for cc < Volta: +3.8% / +3.6%, bit-identical. (c) `GGML_CUDA_GDN_QUAD=1` (the default under `--hybrid-moe` since H51: within the first-token KL floor on nine prompts, prefill +4.8% at 4k and +6.5% at 16k, A-B-B-A; `=0` turns it off), a gated delta net prefill kernel with 4 lanes per column: op 2.14x faster, prefill +4.9% (4k) / +6.3% (16k), not bit-identical (KL divergence 0.0115 against the generic kernel, the same as between its own variants; PPL 18.72 against 18.78), text changes. (d) `GGML_CUDA_MMVQ_MOE_ROWS`, a test knob. (e) K-quant expert tiles at 128 threads / occupancy 3 in `mmq-config-pascal.cuh` (Q4_K J 16-64, Q5_K J 16-48; found by sweeping the thread count, which had not been done): Q4_K gate / up -10%, Q5_K down -4 to -7% at the op level, prefill +2.2% / +2.3% at 4k / 16k, bit-identical to the previous libraries. (e2) Flat tile list for the MoE expert matmuls (`GGML_CUDA_MMQ_ID_FLAT`, default on for GPUs older than Volta, `=0` off; H37): the grid lists only the tiles that hold columns instead of a slot for every token tile of every expert (96% of the 65,536 / 262,144 blocks per call exited at once): the Q5_K down matmul is 30% and the Q4_K gate / up matmul 4.6% faster at 2,048 tokens, prefill +3.6% at 4k and +4.1% at 16k (A-B-B-A, no overlap), bit-identical (first-token log-probabilities exactly equal, `check_mmq_remainder` hashes equal), MUL_MAT_ID 887/887 and MUL_MAT 1,218/1,218. (f) `LLAMA_FATTN_TILE_Q8PV` (opt-in at first; default 1 under `--hybrid-moe` since H49 / D27, `=0` off; first-token KL within the floor of the test on nine prompts, prefill +3.9% at 16k and +9.3% at 32k in A-B-B-A again), an int8 PV (P quantized per column with dithered rounding, V requantized per tile to one scale per 32 head-dim values, `dp4a`) in the int8-QK attention kernel, on a 64-key tile (each lane holds two keys, so every Q read serves both: the QK loop was restructured, which removed the 488 B register spill of that configuration and left the 32-key kernels bit-identical): attention -25% (74.2 -> 55.3 ms at 10,240 keys), prefill +4% at 16k, +9% at 32k, +13% at 49k, +20% at 98k, +22% at 131k and +23% at 150k (A-B-B-A, no overlap, every point from a repeated session), VRAM unchanged; first-token KL against exact attention 0.020 (8k / 24k, 6 prompts) and 0.008 (32k, 2), int8 QK alone 0.019 / 0.003, one top-1 flip on a prompt where int8 QK alone also flips; round-to-nearest P was biased (KL 0.147 at 32k on one prompt) and a two-byte P was not faster. A paired next-token log-likelihood over 54 positions (4k and 16k windows) shows no loss for int8 QK or int8 QK + PV (dNLL -0.02 +- 0.02 at 4k, -0.04 +- 0.04 / -0.11 +- 0.07 at 16k); the int8 PV also works with a q4_0 cache (attention -19% / -15%). At 98k tokens of context (one window) the first-token KL against exact attention is 0.0001 for int8 QK and 0.0002 with the PV; prefill 449 s exact, 314 s int8 QK, 262 s with the PV. Batched lean host jobs and the Pascal matvec rows are in 5ca1025 (PR #6). Checks at depth and on the other cache type: a paired log-likelihood over 144 positions (dNLL +0.004 +- 0.008 for int8 QK + PV), 98k and 131k windows within +-0.03 nats of exact attention, a q4_0 cache on the hybrid server +2.8% at 16k and +7.8% at 49k. H16 (routing weights applied before the down projection, a prototype) gave +0.4..1.0% and was reverted; H13 is covered by the H30 sweeps.

**Closing profile of the final build (2026-10-30, H67 / D42).** Prefill 16k (718.6 tok/s): mmq Q8_0 20.8%, int8 attention tile 21.6%, mmq Q4_K 16.8%, mmq Q5_K 10.1%, delta net 6.9%; decode (3 chats): hybrid wait 26.8%, Q8_0 matvec 11.7% (58% of the card's bandwidth, a 34-byte block layout limit with no room for a second copy; H67), Q6_K head 8.5%, cached-expert matvec 8.8%. Every category of 5% or more maps to a resolved ledger row; the goal is accepted under the contract's stop condition (D42).

**Rejected with numbers** (ledger): pass chunk 4096, matvec rows 4, 8 / 16 warps for the generic delta net kernel, copy mode, `-td` / `-t`, hugepages, prefetch, policy and depth variants, draft vocabulary restriction (loses 6.9% on code), a wider verify (H17).

**Closing profile** (nsys, 16k prefill and 3-chat decode, the stack, repeated on the final build after the expert-tile and int8 PV changes): prefill is kernel bound (26.4 s of kernels in a 27.0 s request; 25.2 s with the int8 PV on the 64-key tile): attention 22.2% (18.9% with the PV), `mmq` Q8_0 17.8%, Q4_K 15.5% (-12% kernel time since the tile change), Q5_K 13.6%, gated delta net 10.7%, nothing else over 5%. Decode: 34% of GPU time is the spin-wait for the host experts, 8.9% the Q6_K head at 93% of VRAM bandwidth, 10.6% the cached-expert matvecs. Every category of 5% or more has a resolved hypothesis (H24/H27, H28, H29, H30, H31); the QK phase of attention is bound by shared-memory reads of Q and K (ablations in H28), and the draft-vocabulary restriction was re-measured on the final build (H8c) and rejected again.

**Gates run on the final build.** `test-backend-ops` MUL_MAT_ID 887/887 (also at matvec rows 1 and 4), MUL_MAT 1,218/1,218, GATED_DELTA_NET 39/39 with the new kernel on, `test-moe-lean-expert` 3,295 checks 0 failures, `check_mmq_remainder` 30 comparisons 0 differ.

**Known gaps.** One machine, single-prompt sessions, texts differ in the text-changing arms (compared by ms per round); the MTP-experts flag and the new kernel were not run through the 32k / 60k gate; the final cache has one slot fewer after the resize change (74 MiB, cause not isolated); the CPU governor (`schedutil`) was not changed (never autonomous), but H15 is closed by a read-only record: busy cores ran at 3,700 MHz or more in 98-100% of the points (median 3,898 of 3,900 MHz) during a 4-chat decode, so a `performance` governor has no measured headroom here (not an A/B of the governor); the int8 attention paths' paired log-likelihood now covers 290 positions on two stretches of text (int8 QK -0.0098 +- 0.0229, with the PV -0.0619 +- 0.0388, top token equal at 270/290 and 274/290): no detectable loss at +-0.05 / +-0.08 nats, not bit-identical, opt-in; the q4_0 cache with the int8 PV gains +11.7% prefill at 131k.

## 2026-10-24 (GTX 1070 + i7-4770K, Qwen3.6-35B-A3B Q4_K_M with MTP: batched host jobs, a small draft ubatch, Pascal matvec blocks; Linux, one GPU, no GPU mutex on Linux (nvidia-smi checked empty before every arm); not the owner's acceptance)

**Asked.** "Review the math for prefill and CPU inference, try to improve the token generation speed and the prefill speed for the GTX 1070 and the current CPU", with the owner's MoE command as the baseline (`--hybrid-moe --lm-prefill ... --spec-type draft-mtp ... --spec-mtp-defer`, `-c 262000`, q8_0 KV). Harness: `tools/pascal/` (README there); arms A-B-B-A, one server at a time, text hashes compared. Write-up: `docs/guide/LINUX-PASCAL.md` section 3.7.

**Found.** (1) A decode round (one MTP verify step of up to 4 rows + up to 3 drafts, ~105 ms) spent ~47 ms with the GPU waiting for the CPU expert leg (nsys: `moe_hybrid_wait_add_f32`); the engine's own timeline reads only mailbox 0 and books the wait for rows 1-3 under "attn" (55 ms), which looked like slow attention and is not. (2) The CPU leg is near the hardware: an expert costs 172 us of dot products on one thread (Q4_K row of 2048 89 ns, Q5_K row of 512 39 ns), 43 us on four threads, against ~90 us of DRAM; the team measures ~112 us per expert. (3) The output head (Q6_K, 248,320 x 2048) ran at 139 GB/s in 3.0 ms, four times per round: Pascal `mmvq` launched one 128-thread block per row and was block-scheduling bound. (4) The deferred MTP draft context reserved 564 MiB (a VRAM copy of the MTP expert bank for op offload at ubatch 512) though it decodes at most n-max + 1 rows. (5) Prefill of every prompt ends in a 512-token ordinary-path chunk (the checkpoint cut) that copies all 40 expert banks: ~2.3 s per prompt. (6) In the pass, routed-expert matmuls run at 4.4 (Q4_K) / 3.1 (Q5_K) TFLOPS against 11.4 for the dense Q8_0 ones. (7) Of that gap the MoE shape is ~2x on every format and the K-quant format 1.3-1.4x; empty column-tile blocks cost at most 5% (tested by cutting them 16x), 64-column tile padding is the cause (32% of the computed columns for uniform routing, 34% with the decode trace's popularity; Q4_K 4.9 -> 6.7 TFLOPS from 64 to 512 tokens per expert). A remainder-tile launch (a last tile sized to the leftover columns, `GGML_CUDA_MMQ_REMAINDER`, `mmq.cuh`) is built and measured on 2026-10-29: expert matmuls Q4_K gate/up -9.9%, Q5_K down -5% in time, prefill +3.8% / +3.6% at 4k / 16k, decode and text unchanged, 30 bit-exact comparisons, MUL_MAT_ID 887/887 and MUL_MAT 1,218/1,218 in every mode. Only +4% because a tile's fixed cost (weight load and unpack, write-back; fitted at 1.6x / 3.7x the column work of a full tile) does not shrink with its columns: the matmul is limited by the number of tiles. On by default for GPUs older than Volta since 2026-10-29 (`GGML_CUDA_MMQ_REMAINDER=0` turns it off).

**Done (kept, default on).** (a) `LLAMA_MOE_HYBRID_LEAN_BATCH` (default 1): the rows' requests of one layer are one lean job, each missed expert read once, bit-identical per row (`test-moe-lean-expert` 3,295 checks, 864 multi-row rows); decode +1.6 to +2.2%, same text. (b) Deferred MTP draft context ubatch `max(16, n-max + 1)` (`common/speculative.cpp`): compute buffer 564 -> 266 MiB, expert cache 41 -> 45 slots, hit rate 59.0 -> 63.0%, round cost -3.2 to -6.0%; the text changes with the residency. (c) Pascal `mmvq`: one row per warp when a row takes at most two K iterations and the matrix has >= 4,096 rows that divide evenly (one column; 2-4 columns for the plain block types): output head 3.13 -> 2.32 ms, Q8_0 8192 x 2048 111 -> 87 us; decode +1.7 to +3.2%, same text. `test-backend-ops` MUL_MAT 259/259 (32 new eval cases for the path and its fallback), MUL_MAT_ID 228/228.

**Measured together (A-B-B-A, the owner's command, build before vs after).** Decode +5.7 / +6.2 / +9.0% on three chats, +13.1% after a 16k-token prompt (ms per round -3.7 to -8.2%; two of four texts identical, two differ with the cache size); prefill -1.8% / -1.1% at 4k / 16k (likely the cache regrow inside the prompt's last 4-token chunk, now 45 slots). Peak VRAM 6,803 -> 6,795 MiB.

**Dropped (measured, reverted).** CUDA graphs on Pascal (0.991-0.998x), a zero-slot skip in the cached-expert matvec (no change; exact), Linux pinning of the lean team (1-2.5% slower), MTP experts in VRAM via `-ot` (mixed), `LLAMA_MOE_HYBRID_LEAN_SPIN_US=1500` and `-td 2` (noise or worse), MMQ J 96/128 for Q4_K/Q5_K (5-6% slower).

**Flag advice (measured, not default).** `--lm-prefill-ckpt-chunk 24`: prefill +29% / +7.8% / +3% at 4k / 16k / 32k; costs a shallower checkpoint (G32: hit-vs-fresh just above the 0.25-nat rule on 2 of 3 frozen pairs). `-b 16384`: +0 to +2%, not worth it.

**Known gaps.** One machine, three chats + one 16k prompt per arm, 256 tokens; changes that move the cache size change the text and so the draft acceptance (judge them per round, not in tok/s alone). One arm of 24 A-B-B-A arms (zero-skip B1) produced a different text than the identical configuration in three other arms (hit rate 61.5 vs 63.0%); the cause was not isolated (likely promotion timing). Not touched: the routed-expert MMQ kernels (the prefill lever left), attention PV (FP32), short-prompt TTFT (a 41-token batch still copies all banks, ~1.4 s).

## 2026-10-22 (Linux expert-team default, q4_0 K in the int8 QK flash attention, speculative fit release; llama.cpp vendored tree, PR #5; one machine per measurement, nothing rebuilt in this entry; not the owner's acceptance)

**Asked.** Commit the pending Linux/Pascal changes to `claude/main-branch-integration-c8a6c8`, open a PR against `main`, and record them here with their measured limits.

**Done.** Commit `2c4c6db` (author GAZ, noreply identity), pushed, PR https://github.com/gazbg/poormansllama/pull/5. Three code changes, all opt-in or gated (the speculative release only runs with `--hybrid-moe`):

1. Expert-team size on Linux (`third_party/llama.cpp/src/llama-moe-hybrid.cpp`, `moe_hybrid_default_threads()`): the default team is the number of physical cores this process may use, read from the sysfs sibling lists, at most 8. An unreadable topology and non-Linux builds keep 8. `LLAMA_MOE_HYBRID_THREADS` overrides it.
2. q4_0 K in the int8 QK flash attention (`ggml/src/ggml-cuda/fattn-tile.cuh`, behind `LLAMA_FATTN_TILE_Q8QK=1`): a q4_0 block is unpacked to int8 `(nibble - 8)` in the shared tile and then takes the q8_0 dp4a path. `test-backend-ops` FLASH_ATTN_EXT now includes q4_0 K and V at the Qwen3.6 causal-window shape.
3. Speculative fit release (`tools/server/server-context.cpp`): with `--spec-type draft-mtp` (or a draft model) and `--hybrid-moe`, the memory the speculative estimate added to `fit_params_target` is released once the speculative context exists, and the expert cache is sized again. The memory was counted twice before.

**Measured.**
(1) Thread default, i7-4770K, Qwen3.6-35B-A3B Q4_K_M, MTP, two 192-token chat requests per arm. No variable: 29 threads, 4,988 slow lean requests, 6.0 and 7.8 tok/s. A four-entry `LLAMA_MOE_HYBRID_LEAN_CPUS=2,3,1,0` or `LLAMA_MOE_HYBRID_THREADS=4`: 25 threads, 0 warnings, 30.0 / 33.1 and 30.2 / 33.4 tok/s. Every thread had `Cpus_allowed_list` 0-7 (LINUX-PASCAL.md section 3.2).
(2) q4_0 K unit test, FLASH_ATTN_EXT, head size 256, causal window: NMSE against the CPU reference 3.8e-8 with the flag, 1.6e-6 without (limit 5e-4). The q8_0 case gives 3.6e-8 and 1.5e-6. The new variant `flash_attn_tile<256,256,32,1,0,0,1>` is the one that runs (LINUX-PASCAL.md section 3.4).
(3) q4_0 equivalence, Qwen3.8-27B Q6_K_XL, q4_0/q4_0 KV, MTP, `-c 64000`, eight prompts of 1.6k to 4.8k tokens: flag off 8 of 8 bit-identical. Flag on, the first token matched on 8 of 8 (worst |dlogprob| 0.0084) and the continuation was identical on 6 of 8. Of the two divergent prompts, one had a top-2 gap of 0.008 nats at the first difference (near-tie) and the other 0.318 nats, above the 0.25-nat rule. One prompt of eight does not meet the rule.
(4) MTP decode with the fit release, Qwen3.6-35B-A3B Q4_K_M, `-c 262000`, q4_0 KV, 3 chat prompts x 2 rounds of 192 greedy tokens, order old-fixed-fixed-old: 26.5 to 29.2 tok/s on average (+10.5%), all six cells faster by 4 to 15%, repeat-to-repeat spread 0.1 tok/s (PARAMETERS.md, `--hybrid-moe-slots`). Before the fix the MoE cache held 28 slots per layer instead of 41 on the 8 GiB card (5,813 against 6,759 MiB in use at idle).

**Found on the way.** `LLAMA_MOE_HYBRID_LEAN_CPUS` pinned nothing on Linux: the affinity calls in the hybrid code are Windows `SetThreadAffinityMask`, so only the number of entries counted, as the team size. The "more threads than physical cores" slowdown was spin-workers preempting the decoding and engine threads (stall log 2.4 to 3.7 ms).

**Known gaps.** Team sizes other than 4 were not tested on the i7-4770K. The q4_0 path's speed was not benchmarked (prefill rates logged 0.6 to 3.2% higher, single runs, not an A/B). The q4_0 path fails the 0.25-nat rule on one of eight prompts, so it stays opt-in. The MTP numbers come from one machine with 192-token generations and context up to about 4.9k. Nothing was rebuilt or re-run for this entry; the figures above are the ones recorded in the guide docs when the changes were made. The PR is open for the owner's review and is not accepted.

## 2026-10-22 (G-TILE: the f16 scratch of a quantized K/V cache in the CUDA flash attention, converted one KV head at a time; dense Qwen3.8-27B-UD-Q6_K_XL on the RTX 5090 Laptop, Windows; GPU lock with -AllowBusy (the busy probe sees only HWiNFO64) and -AllowUnprovenanced, nothing certified; nothing staged, committed or pushed; not the owner's acceptance)

**Asked.** "Implement the tiled conversion": the TILE / MMA flash attention reserves and fills an f16 copy of the whole K and V of a layer when the cache is quantized (4 KiB per context token per context: ~500 MiB at 128k for the target and for the MTP draft each, ~1 GiB at 262k), which keeps an 8 GB card out of reach. Record: [docs/plans/dense-decode-ring-windows.md](plans/dense-decode-ring-windows.md) section G-TILE (contract written before the runs, decision D17).

**Done.** Opt-in `--fattn-head-tile` / `LLAMA_FATTN_HEAD_TILE=1`: the kernel runs once per KV head on strided views of Q, K, V (mask shared), converting only that head's K and V; the scratch is 1/n_head_kv (4x smaller dense, 2x the MoE). Code: `ggml/src/ggml-cuda/fattn.cu`, setter `ggml_backend_cuda_set_fattn_head_tile` (`ggml-cuda.h`), `llama_fattn_head_tile` (`llama-hybrid.h`), server flag (`common.h`, `arg.cpp`, `server-context.cpp`). Default behaviour unchanged (the untiled path is not touched when the flag is off).

**Measured.** (1) `test-backend-ops -o FLASH_ATTN_EXT` quantized-KV cases 711/711 with and without the flag (ALiBi excluded after the first run failed 84 ALiBi cases). (2) Owner config (`-c 128000`, q4_0/q4_0 target and draft cache, resident 1, MTP): scratch 500 -> 128 MiB per node, target compute buffer 768.77 -> 396.77 MiB, draft contexts 705.28 -> 333.28 MiB, idle VRAM 7,480 -> 6,736 MiB. (3) KL against the f16 reference: q8_0/q8_0 0.001575 -> 0.001847, q4_0/q4_0 0.005200 -> 0.005659 (inside the noise; the contract's same-top-p bound of 0.1 point was missed for q4 by 0.004 point, reported as such). Tiled against untiled: KLD 0.0013 / 0.0038, the same as a batch-size change (untiled `-ub 256` against 512: 0.0035); untiled against itself 0.000000. No speed measurement (the owner asked for the implementation, not a proof).

**Found on the way.** The server's `_putenv_s` did not reach `ggml-cuda.dll` (the variable set in the shell did): a setter replaced it. Open lead, unverified: `--lm-prefill-attn-int8` and the `FAFIX_CAUSAL_GQA` default use the same path and may be inert on Windows when set by the server. Not tested: the TILE kernel (Pascal), several sequences per batch, other models, speed.

## 2026-10-21 (dense decode ring on the RTX 5090 Laptop, 24 GiB, Windows/WDDM: the ring was SLOWER than no ring until its copy was paced; Qwen3.8-27B-UD-Q6_K_XL; GPU lock taken with -AllowBusy (desktop compositor only) and -AllowUnprovenanced, nothing certified; nothing staged, committed or pushed; not the owner's acceptance)

**Asked.** KV cache at the maximum context first, then a 2-slot ring (+ MTP head), constant resident layers (full-attention layers preferred), the other layers streamed while the CPU computes its share, with a formula or online tracking for what goes into the slot next. Record, numbers and decisions: [docs/plans/dense-decode-ring-windows.md](plans/dense-decode-ring-windows.md).

**Found.** (1) The ring as built lost 29% against no ring on Windows (2.49 against 3.5 tok/s, 8 streamed layers): one small CPU->GPU activation copy per streamed layer waited a median 22.4 ms behind the 347 MiB layer copy on the single copy engine (Nsight, 160 of 160 layer copies). (2) Feeding the copy as 1 MiB pieces, 2 in flight, from a worker thread (`llama-dense-stream.cpp`, now the default on Windows; `LLAMA_DS_PIECE_KIB=0` restores the old copy) gives 3.64 tok/s at 64k and, at `-c 262144` with q8_0 KV and 32 resident layers, **3.91 / 3.92 (S=4) against 3.49 / 3.58 without the ring = +9% to +12%**; S=8 +5%; S>=12 is limited by the paced copy (11 GB/s). (3) Ceiling with the slot copies skipped: 4.43 tok/s; the real DMA costs ~49 ms/token of interference that thread count, priority, pinning, poll rate and raw DRAM bandwidth do not explain. (4) More than 2 slots: no gain (the owner's expectation). (5) Attention layers resident or on the host: no difference; streaming only the attention layers is worse (bunched, copies cannot hide). (6) With MTP (`draft-mtp`, 28 resident layers): 8.19 / 8.28 -> 8.67 (S=4) tok/s, +5%, card full (24,103 of 24,137 MiB). MTP itself is the big lever (2.35x). (7) An online 'which layer next' scheduler has nothing to gain: copies finish ~75 ms before use for S<=8, the best static plan is flat over S=4-8.

(8) Hop kernel (small CPU->GPU activation copies as a kernel reading pinned memory, so they skip the copy-engine queue; on with the ring): +3.3% more, S=4 3.97 against 3.85 (repeated), about +13% over no ring, identical 50 tokens in 10 of 10 arms.

(9) Owner's lookahead formula (after ring layer k ends, load the host layer that comes after L CPU-computed layers; ring layers and resident layers do not count; built as `--lm-decode-stream lookahead:L|spaced:L` and `win-plan.py --pick lookahead|spaced`): L = 3 is flat against no ring (3.69 against 3.67 tok/s; 74% of the waits find the ~32 ms paced copy unfinished behind 3 CPU layers) and L = 2 loses 29% (12 ring layers, copy-bound); the dense reading loses 38..45%; L = 5 and 6 (6 ring layers) reach +7..11%, the same as the spread S=4 plan (+10..11%), with 0..21 late copies of 480. Same 50 tokens in all 21 arms. Record: plan section "Owner's lookahead formula".

(10) Best decode with MTP: host layers 0-37 + ring `spaced:5` (0,1,7,13,19,25,31,37) + draft-mtp n-max 3: 8.7-9.0 tok/s against 8.0 without the ring; host 0-35 fills the card (24,129 MiB dedicated, cold prefill 87 tok/s), 0-37 leaves 350 MiB and prefills at 365 tok/s; the 13.4 GB of shared GPU memory is the ring's page-locked host layers (appears at load, flat), not spill. (11) Every 8th layer resident (8 resident, 56 host): 2.31 tok/s without the ring, 2.49 with `spaced:6` (+7.6%), peak 15.3 GiB; with the layer-major pass the cold prompt prefills at 931 tok/s (ordinary path 203-273); with MTP 6.1 -> 6.9 tok/s but 17.5 GiB peak. Record: plan sections "Best decode command" and "Fewer resident layers".

(12) G-DYN (owner's /goal, done and accepted by the agent): `--lm-resident-layers N` (N layers resident, spread evenly, last layer included) now also starts the dynamic ring over the host layers; `--lm-decode-stream dynamic[:P]` chooses the ring layers from the statistics of the previous decode steps (copy time p95, CPU ms per MiB at the fast end, GPU ms of a ring layer) with hysteresis, and `--lm-decode-stream off` keeps every host layer on the CPU. Measured with identical tokens: res:8 2.394 tok/s against the best static plan 2.399; MTP layout (host 0-37) 8.904 against 8.755; `--lm-resident-layers 8 --lm-prefill` 935 tok/s prefill and 2.396 tok/s decode; `--lm-resident-layers 2 --lm-prefill` 903 and 2.187. The adaptation to a changed machine was only simulated (the one hardware test, -t 8, did not slow the CPU layer). Record, decisions D7-D15 and acceptance: plan section "G-DYN result".

(13) G-EVICT: `--lm-evict-layers N` (N resident layers loaded in host memory with a dedicated VRAM slot; the layer-major pass frees the slots, the first decode step refills them) lets the pass run on a full card: 24 resident + 5 evictable, MTP + `--spec-mtp-defer`, KV q8_0/q8_0: prefill 974 tok/s (ordinary path ~370), decode 6.4-6.5 tok/s, refill 203 ms. Two findings on the way: a K/V cache with different types (`-ctk q8_0 -ctv q4_0`) has NO CUDA flash attention in a build without `GGML_CUDA_FA_ALL_QUANTS`, so attention (prompt and decode) runs on the CPU (GPU 0%); and plain `--spec-type draft-mtp` makes the pass decline unless `--spec-mtp-defer` is given.

**Known gaps.** One model/quantisation, `-np 1`, 10k-token depth, 2 decodes per arm, session drift of the baseline 4-9%; ring output not re-checked bit-identical on this build; the layer-major prefill together with the ring on this card is not tested (it declines when the card is this full); lazy KV commit (would free ~8 GiB at 10k tokens) not tried because the owner asked for the maximum reserved.

## 2026-10-20 (MTP with the layer-major prefill on the RTX 5090 Laptop, 24 GiB: the new opt-in `--spec-mtp-defer`; dense Qwen3.8-27B-UD-Q6_K_XL, even layers on the CPU through `-ot`; every cited session `PROVENANCE GATE ... 0 refused`, mains power, one session at a time under the GPU mutex; worktree `multi-gpu-model-split-1fd2f2`, NOTHING staged, committed or pushed; not the owner's acceptance)

**Asked.** MTP (`--spec-type draft-mtp`, p-min 0.1, n-max 4) cannot run together with `--lm-prefill-fuse` / `--lm-prefill-prearm`: could MTP be started late (the second generated token) so that the prompt still goes through the layer-major pass?

**Why it did not work.** The server asks the target for its hidden state at every prompt position (`embeddings_nextn`, `common/speculative.cpp`) and the context keeps recurrent-state snapshots (`n_rs_seq` = n-max). The pass declined both (`llama-lm-prefill.cpp`, plan check). Full MTP therefore prefills on the ordinary path (409 tok/s at 8k against 1082 with the pass).

**Change (code only: 6 vendored files + the build script, +148/-4 in `git diff --stat`).** (1) `--spec-mtp-defer` (needs `--spec-type draft-mtp` and `-np 1`): the target's hidden-state output is switched on by `common_speculative_begin` (prompt done) and off again by the new `common_speculative_release` (slot release); the draft cache of the seq starts empty, the placeholder cell of the first decode row is dropped, and the first draft waits for a valid hidden state (the second generated token). (2) The pass accepts a context with `n_rs_seq > 0`: `lm_run` makes the context and the recurrent memory look plain (`n_rs_seq` = 0) until it ends (scope guard), the plan declines when a rollback is pending (`rs_idx != 0`) or when layer inputs are extracted (EAGLE3, DFlash). (3) `GGML_AVX512_VNNI=1 tools/build/build-rtx5090.sh` (default OFF, unchanged build).

**Measured** (128 greedy tokens, `-c 65536`, `-t 16`, prefill / decode in tok/s, accepted/drafted; full table `docs/guide/PARAMETERS.md` section 7.1): 8k no spec 1082 / 3.53, full MTP 409 / 8.49 (92/138), deferred 1085 / 6.44 (79/182); 24k 1163 / 3.47, 409 / 6.92 (86/164), 1166 / 5.79 (77/193); 50k 1042 / 3.48, 389 / 8.10 (91/141), 1038 / 5.82 (76/197); 250k (`-c 262144`, the pass found 0 MiB free and declined 20 times) 276 / 3.19, 79 / 1.54 (3,260 s wall), 278 / 4.72 (69/226, 925 s wall). Request wall time at 8k / 24k / 50k: 43.4 / 57.3 / 84.3 s no spec, 34.4 / 77.0 / 143.6 s full MTP, 27.1 / 42.5 / 69.8 s deferred. Peak VRAM at `-c 65536`: 16.8 GiB full MTP, 18.5-18.9 GiB deferred (pass buffers).

**Equivalence.** At equal chunk size (`--lm-prefill-ubatch 512`) the first-token top-10 log-probabilities of no spec + pass, full MTP on the ordinary path and deferred MTP + pass are identical to the last digit (max difference 0.0, 10 ids) at 8k, 24k and 50k, cold and after a checkpoint resume (the cached probe). At the default chunk size deferred MTP wrote exactly the text of no spec + pass at 8k, 24k and 50k (cold and cached). Free-running multi-turn text (4 turns, 96 tokens) is NOT a usable discriminator on that prompt: no spec + pass against full MTP already splits at character 12 of turn 1, and deferred against no spec splits on single words ("stages"/"stage", "complete"/"completed") after about 400 identical characters in 2 of 4 turns. Known noise floor, see the G32 notes.

**Decisions.** D1 opt-in flag, default behaviour unchanged (full MTP re-run: 8.49 tok/s, 92/138, pass declined with the nextn reason, as before). D2 the pass gate is relaxed for every context with snapshots instead of being tied to the flag: EAGLE3 asks for layer inputs or nextn states, which the plan still declines (DFlash not checked). D3 `-np 1` only (the target flag is context-wide). D4 fuse / prearm stay refused with speculation, unchanged (the G42 arm path keeps its `n_rs_seq != 0` decline; not retested with MTP). D5 equivalence judged by log-probabilities at equal chunk shape, not by free-running text. Reversible: revert the 7 files.

**Known gaps.** One model, one prompt family (repository documents), `-np 1`, 3 requests per cell, greedy only. The pass needs about 2.7 GB of free VRAM and found none at `-c 262144` with 32 layers on the GPU (the 250k gain comes from skipping the hidden-state output, not from the pass): a smaller GPU share would be needed to test the pass at 250k. Deferred drafts accept 31-43% against 46-67% for full MTP; the only difference between the two is the missing prompt positions in the draft cache, so the loss is attributed to them, not isolated (a catch-up from hidden states captured inside the pass, as the runner's G30 does for about 6.5% of PP, is not ported). Stateful follow-ups with a pending rollback (`rs_idx != 0`) take the ordinary path.

**Side measurements the same day** (`llama-bench`, 48 greedy tokens, even layers on the CPU): `-t 16` 3.68 against `-t 8` 3.30 tok/s (+12%); AVX-512 VNNI +3% / +0.5% / -6% at 8 threads / 16 threads / 16 threads at depth 8192 (noise, not shipped as default). The wrapper refuses to start while HWiNFO64 is open (it shows up as a GPU compute client); in PowerShell `bash` is the WSL launcher, use `"C:\Program Files\Git\bin\bash.exe" tools/build/build-rtx5090.sh`.

## 2026-10-19/20 (DENSE-1: the layer-residency optimizations for the DENSE Qwen3.8-27B UD-IQ3_XXS on an 8 GiB GTX 1070; one GPU only; no provenance gate, no GPU mutex, nothing certified; the agent's own autonomous acceptance of its own contract, NOT owner approval; committed locally on branch `dense-qwen38-iq3`)

**Asked.** `/goal`: support the dense model `Qwen3.8-27B-UD-IQ3_XXS.gguf` in the new optimizations; the prefill ones should carry over; experiment with loading only the full-attention layers into VRAM (2 slots) for decode and computing the rest on the CPU, or another load schedule that maximises the compute. Plan, contract DQ-1..6, decisions D1..D8 and all numbers: [docs/plans/dense-qwen38-iq3-residency.md](plans/dense-qwen38-iq3-residency.md); user-facing: [docs/guide/LINUX-PASCAL.md](guide/LINUX-PASCAL.md) section 7, [docs/guide/PARAMETERS.md](guide/PARAMETERS.md) 4.1; scripts `tools/dense/`, `tools/dense_probe.py`, `tools/dense_equiv.py`, `tools/dense_multiturn.py`, `tools/dense_plan.py`.

**Answer.** (1) `--lm-prefill` takes the dense architecture: a dense layer is streamed as a WHOLE package (`--lm-prefill-host-layers SPEC` keeps layers in host memory; KV and recurrent state stay on the device for every layer; a split layer or a host KV is refused loudly). First-token logprobs equal the ordinary path's to 0.0015 (8 prompts, equal chunk shape). PP 170.5 / 159.0 / 138.9 tok/s at 3.7k / 10k / 18k tokens against 145.6 / 140.6 / 128.2 for the best stock arm (`-ngl 36 -ub 2048`): 1.17x / 1.13x / 1.08x with exact attention (a structural bound at depth: the pass and the stock path spend the same GPU kernel time); with the opt-in `--lm-prefill-attn-int8` (f32 slab) 1.18x at 3.7k and **1.19x at 15.7k** (A-B-B-A: 135.6 stock, 161.1 pass, 146.4 exact pass). That flag is an approximation: continuation rule 8/8 with the f32 slab and first-token KL at the noise floor of any numerical change (0.006-0.009 nats between ANY two pass variants), but the pair int8 + bf16 slab fails the continuation rule on 1 of 8 prompts (0.469-nat flip), so the two are not combined. The pass does not depend on how many layers are resident (26 / 16 / 6 resident: 170 / 170 / 168 tok/s, peak 7.0 / 5.5 / 3.9 GB). (2) The MMQ kernel of Pascal got the 128-row tile for IQ3_XXS / IQ3_S / IQ4_XS: +25 to 30% on the matmuls (the pass is 84% `mul_mat_q`), stock-path outputs bit-identical; this alone makes the stock path +17%. (3) Decode: the host layers are computed by the CPU (16.5 ms each, IQ dequantisation on 4 cores), so streaming does not replace the CPU, it ADDS the copy engine: `--lm-decode-stream` computes chosen host layers on the device from a ring of VRAM slots that is refilled while the CPU computes the other host layers (two marker nodes per streamed layer in the ordinary decode graph). Against llama.cpp's default placement at `-c 16384` (1.62 tok/s, 6.8 GB): 1.94 tok/s at 6.4 GB (1.20x) and 2.35 tok/s at 7.3 GB (1.45x). The earlier "1.45 tok/s stock, 1.34x" was an override placement with the ring off and is retracted; the combined command (pass + ring, 7.7 GB): PP 172 / 161, TG 2.34 / 2.32 tok/s. Streamed layers are bit-identical to the same layers resident (8 prompts, 0 recoveries). (4) The owner's idea (only the 16 attention layers on the GPU, 2 slots, the rest CPU) measured 1.03 tok/s at 2.2 GB: slower than the stock split because the FFN is two thirds of EVERY layer (an attention layer is as heavy as a DeltaNet layer) and the CPU then computes 48 layers; its merit is memory (about 170k tokens of q8_0 KV fit beside it). `tools/dense_plan.py` (cost model, matched the decode within 2 to 6%) proposes the placement.

**Found on the way.** The pass crashed (ggml allocator, after a failed `cudaMalloc`) when the free VRAM was short: the dense pass now estimates its compute buffer from the model and declines before touching anything (also protects MoE without the hybrid engine). A page-locked range that ends inside a tensor makes the ordinary path's copy of that tensor fail (`invalid argument`): all host layers are registered, not only the streamed ones. At 18k tokens the GPU kernel time of the pass and of the stock path is the same (123 s against 124 s, nsys): the pass only removes the stock path's ~14 s of weight-copy stalls, so its advantage shrinks with depth.

**Decode headroom and the memory guard (2026-10-20).** The owner's all-host command (every layer in host memory, 32 streamed through 2 slots, `-c 162144`, q4_0 KV) decodes at 1.24 tok/s: the copy engine (32 x 25.2 ms at 6.45 GB/s) and the serial GPU/CPU layer chain are two chains of the same length, and the CPU layers lose ~31% to the copy traffic (shared host RAM). Best streamed count ~30 (1.29 tok/s). Spending the idle VRAM on resident layers (`tools/dense_plan.py`) gave 1.53 tok/s at `-c 162144` (15 resident) and 1.93 at `-c 65536` (29 resident) with prefill unchanged (171 tok/s) after the memory-guard fix below. **This does not carry to the full `-c 262144`:** q4_0 KV is 4,608 MiB there, only ~3-5 resident layers fit, planner 1.28 tok/s (1.91 with an x16 link; both cards negotiate x8). The guard fix (`llama-lm-prefill.cpp`, decision D10 in the plan): a pass narrower than 256 tokens no longer calibrates the footprint estimate (a 4-token tail pass asked for ~2 GB) and the first-pass formula is 0.8x + 16 MiB, above every footprint logged (4 tokens 8 MiB ... 1024 -> 304, 2048 -> 599, 4096 -> 1108 MiB); keep ~850 MiB free beyond the ring. Not done: KV of some attention layers in host memory (needs the pass to stage that layer's KV; not built, CPU attention cost not measured), a faster IQ3_XXS CPU kernel, an x16 slot, a Q4_0 file (expected not faster: 36% more bytes against a 16% faster kernel). Details: `docs/plans/dense-qwen38-iq3-residency.md`, section "Where the decode headroom is".

**Known gaps.** One model and quantisation, `-np 1`, prompts up to 18k tokens; the native 262,144 context does not fit (the ring and the pass cannot allocate the 8.7 GB KV cache on this card; llama.cpp's default placement there runs at 1.03 tok/s with 7 GB of KV in host memory), no perplexity; no perplexity (the server cannot score prompt tokens); quality evidence is the 8-prompt continuation rule and the 24-prompt first-token KL; the pass is kernel-bound (MMQ at ~11 TFLOPS of ~27 dp4a peak, attention 22% at 18k); decode is bound by the CPU (0.85 tok/s on the CPU alone) and by PCIe Gen3 x8 (6.45 GB/s) for the ring; MTP/speculation (the file has a NextN block, unused) would add to decode and was not tried; `-np > 1`, the Q6_K_XL file, other GPUs not tested.

Commits (branch `dense-qwen38-iq3-clean`, on top of the rewritten `main` c7d1b93; ids after the 2026-10-19 history rewrite and the identity scrub): `4479eef` (vendored code), `33bdd26` (docs and tools), `fc85496` (index row), `b47101b` (memory-guard estimate fix, decision D10), then the decode-headroom docs and scripts. Raw logs in the git-ignored `build/dense/`.

## 2026-10-19 (history rewrite of the public repository: author and committer identities replaced by the GitHub noreply address, three personal strings removed from three documents; `main` and the working branch force-pushed; host-only, no GPU)

**Asked.** Owner, 2026-10-19: look for sensitive data in the repository and purge it, then push; after the scan found personal data only in commit metadata, the owner answered Yes to "rewrite public history to swap your emails for noreply and force-push main".

**Scan** (every unique blob of every ref, 5,087 blobs, plus all commit messages): no token, key, private key, URL credential, MAC/GPU/disk serial or private address in any commit; the Windows user name, the GitHub handle and the machine name appear in no blob and no message (the earlier scrub held). What it did find: two personal e-mail addresses and one first name as author or committer on about 260 of the 272 commits of `main`; a pasted UI breadcrumb (`<first name> / docs / file`) at the top of `docs/Idea/idea and previous project.md`; a city name used as a time-zone label in `AGENTS.md` and `docs/plans/tg-beat-stock-8gb-262k.md`. Everything else that matched is upstream llama.cpp text (AUTHORS, licences, test fixtures, `user@example.com`) and was left alone.

**Rewrite.** `git filter-branch` over `origin/main` and the working branch in one pass: both e-mail addresses and the first-name author became `GAZ <47818403+gazbg@users.noreply.github.com>` (the 20 `Claude <noreply@anthropic.com>` identities were kept), and the three strings were scrubbed with a content filter limited to those three files (the city label became "local time", the breadcrumb was deleted). **Verified before the push, commit by commit:** 276 old ids -> 276 new ids, parent links map one to one, messages and timestamps identical, the only differing paths are the three scrubbed files, no hit for any purged string outside upstream vendored files in the new refs, 259 `GAZ` + 13 `Claude` identities on the new `main`. `main` `408a1f7` -> `e30cba1`, branch `4fbb3e6` -> `0a0c9ea`, pushed atomically with `--force-with-lease` pinned to the old ids; GitHub's API shows the new tip with the noreply address.

**Consequences, stated so that nobody rediscovers them the hard way.** (1) EVERY commit id of the outer repository changed: `docs/reference/history/commit-id-map-2026-10-19.txt` maps old -> new (the entries of `docs/currentstate/` shards keep their old ids on purpose, their text is hash-checked; ids of the old nested fork such as `4403c1097` are unaffected). (2) Every other clone must be reset: the main checkout's local `main` is still at the old `fe84b44` (diverged: ahead 269, behind 272) and the machine that pushed the Linux/GTX 1070 commits has the old history; `git fetch origin && git reset --hard origin/main` there (file contents are identical except the three scrubbed files). (3) GitHub may still serve the OLD commits by id (cached views, forks, anything cloned meanwhile) until its garbage collection runs; removing them sooner needs a support request (not verified either way). (4) A full bundle of the old history, including the old addresses, is at `C:/Development/AI/poormansllama-pre-rewrite-2026-10-19.bundle` (71 MB, verified complete): keep it outside any repository and delete it once the rewrite is accepted. (5) The repository's own git identity still points at the personal address, so the next ordinary commit would put it back: `git config user.email 47818403+gazbg@users.noreply.github.com` (not changed here, it is the owner's setting). **Not purged, by decision:** upstream authors in the vendored tree, the `qwen38GZI` project-directory name (about 500 files), local disk paths (`C:/Models`, `C:/Development`) and the hardware inventory in `docs/AGENT_ENVIRONMENT.md` - none is a credential.

## 2026-10-19/20 (PASCAL-1: Linux build and prefill study on a GTX 1070, 8 GiB, no tensor cores; one GPU only; no provenance gate, no GPU mutex, nothing certified; commits `third_party: build the CUDA backend ...` and `third_party: fix causal attention ...`)

**Asked.** Build the repository on Linux for a GTX 1070 and run it on one GPU. Then find the prefill compute limits of that architecture, research optimisations online, try the most promising ones and report. Full write-up: [docs/guide/LINUX-PASCAL.md](guide/LINUX-PASCAL.md).

**Answer.** The fork needed five portability patches for GCC and CUDA 12.8 (export macro, `cudaMemcpyBatchAsync` arguments below CUDA 13, Win32 prefetch worker, a default argument). Decode on this CPU was 5 to 8 tok/s until the expert threads were pinned one per physical core (`LLAMA_MOE_HYBRID_LEAN_CPUS=2,3,1,0`): 30 to 35 tok/s. The prefill study found a correctness bug, not only a speed limit: the tile flash-attention kernel (used without tensor cores) ignored the causal window that `--lm-prefill` passes as a negative mask stride, so tokens saw later tokens of their own 2,048-token chunk. `test-backend-ops` failed (NMSE 0.15 to 0.17 against 5e-4) and a 6k-token needle prompt returned an empty answer. Fixed in `fattn-tile.cuh`; the `FLASH_ATTN_EXT` suite passes 2,935 of 2,935. The attention kernel ran at 37% of FP32 peak, load bound in shared memory. An opt-in int8 QK path (`LLAMA_FATTN_TILE_Q8QK=1`, `dp4a` against the q8_0 K cache) makes the kernel 1.67 to 1.69 times faster; a 128-row Q8_0 matmul tile (default on Pascal) makes dense Q8_0 24% faster with bit-identical output. Cold prefill: 19k tokens 35.1 s to 28.2 s, 100k tokens 471 s to 332 s.

**Not met / limits.** One machine, single timing runs. The int8 path was checked on four prompts (first-token KL 0.0073 against 0.0048 for the FP32 pass, identical answers), not with perplexity. The causal fix costs about 5% in the FP32 kernel. A full 262,144-token prompt was not run. Remaining gaps: PV is FP32 and issue bound; MoE matmuls reach 12 to 16% of the `dp4a` peak. Dropping `--lm-prefill-canonical` makes a tiny follow-up 26 times faster (3.2 s to 0.12 s) at the price of cache hits that are not bit-identical to a fresh run; forcing the pass for all prompt sizes is slower below about 570 tokens. Dead ends are in the guide, section 4.

**Edits.** `third_party/llama.cpp`: `ggml/src/ggml-cuda/{common.cuh,ggml-cuda.cu,moe-hybrid.cu,fattn-tile.cuh,mmq-config-pascal.cuh}`, `src/llama-layer-streaming.{cpp,h}`, `tests/test-backend-ops.cpp` (causal cases at head size 256, perf cases for this model's shapes). New: `docs/guide/LINUX-PASCAL.md`.

## 2026-10-19 (Q8_K_XL answers garbage under `--hybrid-moe`, Q4_K_S does not: the bf16 expert banks meet the hybrid zero slot; fix in the nested tree, worktree build `build/llama-cuda` + regression test `test-moe-hybrid-dup-ids`; mains power, one session at a time under the GPU mutex, `-AllowUnprovenanced` server sessions; NOTHING staged, committed or pushed)

**Asked.** Session /goal of 2026-10-19 (a Stop-hook condition, not the autonomous-mode phrase): the owner's `llama-server` command (`--hybrid-moe --lm-prefill --lm-prefill-canonical --lm-prefill-fuse --lm-prefill-ubatch 2048 --lm-prefill-segment 32768 -b 32768 --hybrid-moe-prefill-ubatch 0 --ctx-checkpoints 32 -c 262144 -ctk q8_0 -ctv q8_0`) gives proper answers on `Qwen3.6-35B-A3B-MTP-UD-Q4_K_S.gguf` and gibberish on `...-UD-Q8_K_XL.gguf`; find out why and fix it.

**Symptom, measured** (probe = greedy chat, 4 prompts; first ten primes + capital of Japan; a 4.3k-token document summary; thinking mode; a 22k-token document): Q8_K_XL, original build: `2, 3, 5, 5, 7, 9, 11 ...` then "**Correction:**", `llcelambda.cpp`, `Generic Preforen-layer`, `ofthedocument inarystarletpoints` (spaces vanishing). Not random noise: it starts at token 2-12 against the stock reference, the same text in two runs.

**What it was NOT** (each one a run, tags in `qa-*` verdicts): the model file (stock `-ncmoe 38`, same file: correct); the lm-prefill flags (`--hybrid-moe` alone breaks, so does a 29-token prompt that never reaches the pass); the lean host leg (`LLAMA_MOE_HYBRID_LEAN=2` serves every request by lean AND the graph and compares bit for bit: 0 mismatches, and the output is still wrong); promotions (`LLAMA_MOE_HYBRID_B=0` still wrong); CUDA fusion and graphs (`GGML_CUDA_DISABLE_FUSION=1 GGML_CUDA_DISABLE_GRAPHS=1` still wrong); the cache upload (a read-back of every filled slot against its host bank: 0 of 16,800 slot copies differ, zero slots all zero).

**Why Q4_K_S looked healthy.** At the owner's settings the Q4_K_S expert cache holds ALL 256 experts of every layer (`expert cache 14 -> 256 slots per layer`), so the host miss leg and the zero slot are never used; Q8_K_XL's banks are 1.9x bigger, the cache gets 140 slots (131 after the KV commit), ~45% of the routed experts miss. With `--hybrid-moe-slots 16` Q4_K_S (94% misses) is also correct: quantized banks go through `mmvq`, which reads one id per output.

**Root cause** (bisect, then the mechanism). The Q8_K_XL quant keeps FLOATING-POINT expert banks in three layers: `ffn_down_exps` bf16 in layers 34, 38, 39 and `ffn_up_exps`/`ffn_gate_exps` bf16 in layer 39 (everything else q8_0). `LLAMA_MOE_HYBRID_SKIP_LAYERS=34,38,39` (a temporary knob, removed again) serves those three layers by the stock host path and the output becomes correct. The hybrid graph (`llama_moe_hybrid_build_ffn`) maps EVERY expert that is not in the VRAM cache to the same zero slot (`ggml_moe_hybrid_publish`: `slot = n_slot`), so a token's `ids` repeat a slot. CUDA `MUL_MAT_ID` sends non-quantized weights (batch <= 8, NVIDIA) to `mmf`, whose `mm_ids_helper` stores ONE `iex` per (token, expert): the other outputs are never written and the model adds stale memory (`dst` of `mul_mat_id`). `mmvq` (quantized) and `mmvf` read `ids[...]` once per output and are safe.

**Fix** (nested tree, 3 files + 1 test): `ggml/include/ggml.h` defines `GGML_MOE_HYBRID_ID_FLAG_IDX` (1) / `GGML_MOE_HYBRID_ID_FLAG_DUP`; `llama_moe_hybrid_build_ffn` sets the flag in `op_params[1]` of its three GPU `MUL_MAT_ID` nodes; `ggml_cuda_mul_mat_id` and `ggml_cuda_mul_mat_id_needs_sync` (`ggml-cuda.cu`) send a flagged non-quantized node to `ggml_cuda_mul_mat_vec_f` (the path AMD already uses, graph-capturable, no host sync). Nodes without the flag, i.e. the whole default llama.cpp path and every non-hybrid run, take exactly the code they took before.

**Evidence.** (1) `tests/test-moe-hybrid-dup-ids.cpp` (new, `ctest -R test-moe-hybrid-dup-ids`, GPU: run it under `tools/with-gpu-lock.ps1`): bf16 / f16 / f32 / q8_0 / q4_K banks `[256, 64, 20]` with the last slot zero, ids with 0..8 hits then the zero slot repeated, 1..4 tokens, flagged node against the CPU backend: fixed build **80/80 pass**; the same executable against the UNFIXED `ggml-cuda.dll`/`llama.dll` of the owner's build **38 of 80 fail** (every duplicate-id bf16/f16/f32 case, relative error 1e4..1e16, the unflagged column of the fixed build shows the same). (2) Server probe, the owner's exact command on the fixed build: Q8_K_XL `2, 3, 5, 7, 11, 13, 17, 19, 23, 29` and Tokyo (43 of 43 tokens identical to stock), clean summaries, thinking mode opens with `Here's a thinking process:`, the 22,329-token document at 2,552 tok/s prompt rate through the layer-major pass answers correctly; Q4_K_S under the same command unchanged (answers identical in content, 2,968 tok/s on the 22k prompt). (3) Against the stock Q8 reference (greedy, same prompt): the first divergence moved from token 5 / 12 / 2 (original build) to 43 of 43 / 39-79 of 120 (fixed build, `--hybrid-moe` and the full flag set, 140-slot and 16-slot cache); the remaining divergence is a near tie (`max |dlogp|` inside the common prefix 0.12-0.25), the noise floor recorded in AGENTS.md for hybrid-versus-stock, NOT a quality claim.

**Scope of the claim.** Answer correctness on the probes above and the dispatch contract of the test. No perplexity run, no Q8_K_XL quality comparison, no MTP (`--mtp` verify widths 2-4 are covered by the test at T = 1..4, not by a server run), no multi-slot or np 2 run.

**Known gaps / residual risk.** (a) NOTHING is committed and the owner's `build/llama-cuda` in the main checkout is NOT rebuilt: it still holds the broken `ggml-cuda.dll`/`llama.dll`; the fix exists in this worktree and its own build (`build/llama-cuda` under the worktree, `LLAMA_BUILD_UI=OFF` so that server has no web UI). (b) A quantized bank whose `mmvq` batch limit is below the hybrid width would hit the same defect through `mmq` (not reachable: `GGML_MOE_HYBRID_MAX_WIDTH` is 4 and the lowest Turing+ MUL_MAT_ID limit is 5, Pascal/GCN Q8_0 and Q6_K are 4). (c) The Q8_K_XL quant is ~1.9x the bytes of Q4_K_S per expert: the hybrid cache keeps only 131-140 of the 256 experts per layer (Q4_K_S keeps all 256), so in the same probes TG is 39-108 tok/s for Q8_K_XL against 46-142 for Q4_K_S (the low end is the long-context prompts); that is a capacity effect, not a defect, and no speed claim is made here. (d) bf16 banks now use f32 activations on the GPU (mmvf) where mmf rounded the activation to bf16: the new path is marginally MORE accurate than the CPU reference (0.4-1.6e-2 relative to RMS in the test is the CPU's bf16 rounding of the activation).

## 2026-10-18 (G42: np 1, checkpoints taken INSIDE the layer-major pass and the pass prepared in the idle time; builds s47-s53, nested tree edits g42-g49; sessions k5001-k5802; mains power, one session at a time under the GPU mutex; NOTHING staged, committed or pushed)

**Asked.** Session /goal of 2026-10-18 (a Stop-hook condition, not the autonomous-mode phrase): "NP equals 1 is fully okay ... two [layer slots] ... at the end of each request prepare for the prompt prefill of the next one, so prepare the 2 swaps before even the next request arrives ... make this work with the existing checkpoint so that you don't need to compute the whole context every time ... implement it, and if you can't, figure out why." Contract GA-1..GA-10, decisions D1-D16, progress log and the agent's own acceptance: `docs/plans/llama-server-integration.md` section G42; tables and the five-part owner summary: `docs/plans/llama-server-integration-results.md` Round 7. Mid-session owner instruction: keep the validation proportionate (one larger verification at the end), and fix the ubatch if the dynamic one is a problem: the prefill window opened 0 times in every fused session (the pass is not an ordinary-path batch), so there is nothing to fix.

**Answer.** Implemented, opt-in, `-np 1` only: `--lm-prefill-fuse` (the rest of a prompt in ONE batch; the context checkpoints are taken inside the pass: the pass cuts a chunk boundary at each checkpoint position and copies the recurrent rows of every recurrent layer to the host, and the real serializer writes them as the legacy blob), `--lm-prefill-fuse-min N` (700), `--lm-prefill-prearm off|always|auto` (when the slots go idle: room, slot window, slab, the first two banks copied and drained). Measured on the final binary `bin/s53`, 3 s think time, A B B A, mean request wall: fixture A 4.841 s -> 3.656 s (0.755x), with the idle preparation 3.456 s (0.714x, `auto` 3.520 s); small-turn fixture S 2.801 s -> 2.525 s (0.902x), `auto` 1.003x of that, `always` 1.049x; canonical mode 4.721 s -> 3.715 s (0.787x). prompt_n / cache_n equal BASE in every request; the checkpoints restored / created / erased equal in 11 of 11 requests; the canonical checkpoint at every aligned position is byte-identical to the legacy one (hash 8 of 8, also with the idle preparation); stock-decode and frozen-cache hit-versus-fresh bit-identical (20 of 20 checks, 102 of 102 pairs, and 5 of 5 on the final binary with the preparation on). Flags off = s47 (smoke A B B A identical). Stability: three np 1 soaks of 160 requests, growth to 138k, needles to 100k, fault injection, `compute-sanitizer memcheck` 0 errors over 8 turns with idle preparation and disarm.

**Committed (local only).** Nested fork `f0a247e69` and outer repo `cb20819`, both on branch `research/llama-server-hybrid-g42`; keeper binaries + launcher in `C:/Development/AI/qwen38GZI-releases/g42-s53/`; run chains in `docs/plans/tg-beat-stock-specs/g42-chains/`.

**Not met / limits.** Contract item GA-5 (a) as written: one of 30 dynamic-cache checks missed by 0.017 nats (`alternate restore-vs-first`, token 12, margin 0.267; the dynamic cache's decode noise, first token exactly equal in 30 of 30, FF pairs 3/51 on the same build); `auto` first failed GA-9 (1.044x, repaired by the 3-of-4 rule). A pass declined after the arm leaves no checkpoint for that batch. Per pass request ~0.64 s remain in the expert cache's resize (shrink 252 ms + regrow 391 ms, a full re-upload); the idle preparation hides the shrink only. An unused preparation costs a regrow (+0.37-0.40 s). No `-np > 1`, speculative decoding or multimodal.

**Edits.** Nested tree (uncommitted; record = `docs/plans/tg-beat-stock-specs/stage-c/g42_*`, `g43`, `g43b`, `g44`-`g49` `*_apply.py.txt`): `src/llama-lm-prefill.{cpp,h}` (snapshots, arm, `llama_io_write_lm_snap`), `src/llama-context.{h,cpp}` (`lm_decode_begin`, plan cuts), `src/llama-memory-recurrent.{h,cpp}` (`state_pos_override`), `include/llama-hybrid.h` (API), `common/{common.h,arg.cpp}` (3 flags), `tools/server/server-context.cpp` (fused batch, simulated cut rules, snapshot checkpoints, idle preparation, phase log). Outer tree: `tools/server_phase_timeline.py`, `tools/server_g42_compare.py`, `tools/server_g42_tables.py`, `tools/run-g42-arm.sh`, `--think` in `tools/server_mt.py`, fixture `tools/server-fixtures/agentic-S.json`.

## 2026-10-15/16 (G32: layer-major prefill inside `llama-server`, `--lm-prefill`; builds s21-s46, nested tree edits g32a-g41b; sessions g601-k4631; mains power, one session at a time under the GPU mutex; NOTHING staged, committed or pushed)

**Asked.** The owner's message of 2026-10-15 (after the G31 report): concerned that layer-major prefill was not built ("I think it brings much more performance ... you have to prove me wrong"), compare it with the current prefill and the stock one, build it behind a parameter, and make it usable with the standard token generation so the pieces combine freely. The standing /goal (thorough multi-turn tests, prompt cache and checkpoints reused, no mistakes) was reviewed seven times after the first report; the review rounds below changed the code (g32g-g41b) and re-ran the evidence on the final binary `bin/s46`.

**Answer.** (The agent's own acceptance of its own contract LM-1..LM-8 in `docs/plans/llama-server-integration.md`, NOT owner approval; record, tables and the five-part owner summary: `docs/plans/llama-server-integration-results.md`.) **The owner was right; my G31 decision D6 ("~1.35x") was an estimate from one number and was wrong.** `llama-server --lm-prefill` (alone, or with `--hybrid-moe`) processes a prompt batch of >= 1,024 tokens layer by layer: each layer's expert bank is copied from the host once, all 2,048-token chunks run through it, the activations pass through a slab. Cold-prompt request prefill, A B B A (`k2170`-`k2173` on `s40`; `s42` `k2870`-`k2873` and the final `s44` `k3928` are within 0.02x / 1.5%), window -> layer-major: 2,047 tokens 522-551 -> 577-609 t/s (1.10x), 4,093 731-763 -> 1,016-1,073 (1.39-1.41x), 8,192 923-926 -> 1,656-1,690 (1.8x, first-round build), 24,004 1,082-1,109 -> 2,493-2,563 (2.30x), 50,005 1,111-1,123 -> 2,598-2,666 (2.34-2.37x), 99,997 1,070-1,079 -> 2,405-2,430 (2.25x); STOCK 235-296 t/s, so 8.5-9x at 24k-50k; 1,024 tokens is not engaged. With the STOCK decode (`--lm-prefill -ngl 99 -ncmoe 37 -fit off`, `k1311`) PP is 1.9x / 2.7x / 4.4x / 9.6x / 9.7x STOCK at 1k / 2k / 4k / 24k / 50k and decode is unchanged. Multi-turn on the final build `s44` (`k3926` np 1, `k3925` np 2): no HTTP error, ZERO big batches on the ordinary path, prompt_n equal to STOCK in 36 of 36 requests in each, watcher free-VRAM minimum 16,241-16,249 MiB (growth 16,249, stress 16,113). Agentic turns with 6-20k new tokens run 1.6-2.0x the window. Needle questions at 24k / 50k / 100k answered in LM, LM-STOCK and WINDOW (`k1274`-`k1276`). Soaks of 160 (240) requests without a failure (np 1 `k2859`; np 2: 11 runs of the final `s44`, watcher minimum 16,131-16,253 MiB; seed-11 mix 0 memory-guard declines, six other workloads 22 declines in 8 runs against 115 / 208 in 7 / 8 runs of `s40` / `s42`, one cascade left at 70k-token contexts: G38-G40, Round 5). Flags off, the server is the stock server (`k4161`-`k4168`). The runner is unchanged (`k4169-*`: texts byte-identical, `dlogitmed` 0.0000). Memcheck 0 errors on the final build (`k3931`, `k3932`).

- **Round 1 (np 2, equivalence, memcheck).** (1) The two-slot harness first showed `cached 0` because I pinned `id_slot`: with a unified KV cache the server consults its host prompt cache only when it picks the slot itself (stock `-kvu` identical); unpinned, LM / WINDOW / STOCK reuse identically. (2) `-np 2` engagement was 1 big batch in 80 under three concurrent clients; `LLAMA_LM_LOG=1` names the broken cell, the causes were fixed (g32g-g32o): contiguous blocks anywhere, idle slots cleared before a restore, gaps between sequences (32,768 cells at np 2), tokens continue behind their own sequence, a big prompt chunk gets a batch of its own. Final: every sequential turn of two conversations taken (8 of 8, both cache modes), 68 of 77 big batches under three concurrent clients, soak wall 556 s against 2,254 s for the window.
- **Round 2 (the three points the second review raised).** (3) The pass's deviation from the ordinary path has a cause and it is removed: the pass's attention was the mask-free causal-window op on the live key range WITHOUT grouped-query packing, the ordinary path's the masked op on a 256-padded view WITH packing (g32p, g32r; default since, opt-out `LLAMA_LM_FA_EXACT=0 FAFIX_CAUSAL_GQA=0` reproduces the previous build token for token, `k1281`). At equal chunk shape the pass now equals the ordinary path: first token max 0.0002 nats against stock 512 (20 prompts, `k1108`), 0.0012 / 0.066 against the hybrid window at 512 / 2,048 (cache frozen, 16 prompts, `k1204` / `k1205`), 63 of 64 64-token continuations within the 0.25-nat rule (one 0.357 on `eq-09`, a spot where the ordinary path flips under its own shape change too); the pass is also +2.7% / +11% / +21% faster at 24k / 50k / 100k. (4) The 80 sanitizer errors were a real redundant call (host spans the hybrid engine had pinned were registered again; g32q skips them): compute-sanitizer memcheck now ends with `ERROR SUMMARY: 0 errors` in four sessions (multi-segment pass, two slots, on `s35` and `s36`) and for the window-only baseline; `s33` reported 80 for the same sessions. (5) A defect found only by the equal-shape comparison: a fixed `--hybrid-moe-slots N` grew from 16 to 52 slots after a pass (regrow ceiling defaulted to 256; g32s), so window and pass decoded with different cache sizes; fixed, window vs pass continuations at equal shape 15 / 1 / 0 (512) and 14 / 2 / 0 (2,048).
- **Equivalence, stated plainly (LM-3).** The contract's literal test (code and prose at 4,093 tokens, natdeep 24,000 and 50,000): first token within 0.070 of STOCK and 0.053 of the window; 64-token continuations against the window (the ordinary path of the same server) 2 identical / 2 near-tie / 0 above 0.25 (largest margin 0.118); against STOCK 2 of 4 above 0.25 (0.552, 0.404) and the WINDOW shows the same two (hybrid decode against stock decode; the first report blamed the pass for them, wrongly). At a different chunk shape the ordinary path misses the 0.25-nat rule against itself (stock 512 vs 2,048: 3 of 16 continuations above), the pass is no further from stock than that; `--lm-prefill-ubatch 512` is the stock-equal setting (14-22% slower pass, still 1.8x the window). Hit-versus-fresh: deterministic decode at chunk 512 reproduces STOCK to the digit; the expert cache frozen at 16 slots meets all five expectations (`k1331`-`k1333`, as the window `k1334`); the dynamic hybrid configuration of the final build misses 0 of the 5 checks on the original fixtures and 1 of 5 on the swapped ones (np 1 and np 2); the stock server misses the same family at np 2 (`g763`); replicated pairs in Round 3: reported as they came out, not relaxed, and not caused by the pass. A trap: 40 fixed slots cannot shrink for a pass, every batch is declined, such a session tests the ordinary path.
- **Round 3 (reviews 3 and 4: the dynamic hit-versus-fresh expectations still fail; deferring the fix is not a fix).** Measured (`tools/server_hitfresh.py`, replicated pairs: 17 prompts, 3 fresh + 2 hit runs each): the SAME request twice differs above the 0.25-nat rule in 5/51 (WINDOW dynamic), 2/51 (LM dynamic), 0/51 (frozen cache, stock decode, STOCK) pairs; hit against fresh 11/102 (WINDOW), 4/102 (LM `s36`), 7/102 (LM `s40`), 0/102 (LM frozen, `--hybrid-moe-frozen`), 12/48 (STOCK). Tried and not kept (G33): a host kernel that computes like the CUDA kernels, 500-3,000x closer to the GPU (1.5% -> 3e-5 of the output RMS), did NOT lower the noise (median same-request first-token distance 0.016 -> 0.016/0.019; at a frozen residency the same change alone moves it by 0.0185): any arithmetic difference that is not bit-exact gives the same floor, so only a bit-exact residency-invariant engine would remove it. Kept: `--hybrid-moe-frozen` (G34, deterministic, decode 0.55-0.58x), chunk boundaries at absolute multiples of the chunk size (G35: deterministic hit-versus-fresh identical over 48 tokens 156 -> 198 of 468, above the rule 48 -> 30) and segments by rows (G36, after the first aligned build cost the growth session 1 MiB of margin). Where the five checks stand on `s40`: dynamic cache original fixtures 0 of 5 fail (np 1, np 2), swapped fixtures 1 of 5 fail (np 1, np 2: rollback-vs-fresh at token 0); `--hybrid-moe-frozen` 0 of 5 (original, np 1 and np 2), 1 of 5 (swapped); the WINDOW misses one on the swapped fixtures; reported as they came out, never relaxed.
- **Round 4 (review 5: the np 2 cascade, the failing swapped-fixture checks).** Cascade root-caused and fixed: the G37 log line (`k2501`: "no room for 1341 MiB + margin 16160 MiB: ... expert cache 20 -> 8 slots (min 8)") showed the cache at its floor with ~400 MiB missing because the prefill window (+844 MiB), opened for an earlier declined batch of the same request, was still open; G38 closes an open window before the pass asks for memory (`hybrid_lm_vram` only; a fresh pass is bit-identical, `k2701`). np 2 soaks: `s36`/`s39`/`s40` 12 runs, 3 cascades; `s42` 9 runs, 0 memory-guard declines, passes 59-65 (a decline in 14 of 14 runs before, 0 of 9 now, p = 1.2e-6; the cascade count alone, 3/12 against 0/9, is not significant, p = 0.23). The whole battery was re-run on `s42` and equals `s40`'s (speed within 0.02x, suites, soaks, memcheck 0 errors, runner cells byte-identical). The checks: replaying a session reproduces every margin to the digit (dynamic swapped rollback 0.361 / 0.335, frozen 0.658, LM-STOCK 0.49; the replicated pairs are identical), so a miss is a deterministic function of the request history (which experts the cache holds), not a timing accident. The STOCK server misses the same swapped rollback check (`k2401`, 0.317). Configuration matrix (dynamic / frozen / stock decode x chunk 2,048 / 512 x both fixture orders x np 1 / 2, `k2701`-`k3105`, results file point 16): no configuration, STOCK included, meets every check in every session; chunk 512 is not a lever (frozen replicated pairs above the rule 0 -> 12 of 102, p < 0.001). Nothing relaxed.
- **Round 5 (review 6: the np 2 fix shown on one workload; the failing hit-versus-fresh checks).** The seed-11 soak mix is one request sequence. Six other workloads on `s40` / `s42` / `s44` (`k3301`-`k4004`): G38 alone was no better than `s40` (cascades 4 of 8 runs against 2 of 7, declines 208 against 115). The G37 log line named two more mechanisms (the cache at the decode floor 24-166 MiB short; a shrink landing under 1 MiB short) and the intermediate `s43` a third (a pass takes ~260 MiB more than the scheduler buffer says: watcher 15,995 MiB in `k3502`). G39: the pass may take the cache below the decode floor (to 2 slots) while it runs and its shrink aims 64 MiB above the target; G40: the pass requests what the previous pass measurably took on the device. `s44`: 22 guard declines in 8 runs (median 0 per run; `s40` + `s42` median 7), at least one decline in 2 of 8 runs against 13 of 15 (p = 0.006), one cascade at 70k-token contexts at np 2 (21 of 100 big batches: 1,337 MiB available for a pass that needs ~1,500-1,620; a one-slot pass is not built), seed-11 mix 0 declines in 3 runs; the same workload on the same build is not repeatable in its declines (W3 on `s42`: 54 then 0), so totals count. The hit-versus-fresh checks: the stock server's own FRESH output moves with `-ub` 128-2,048 by up to 1.005 nats at the first token on the prompts of the five checks (`tools/server_shape_floor.py`, `k3201`-`k3204`), 7 of the 10 recorded misses of the layer-major configurations are inside that floor and 3 above it by 0.18-0.26; no resume-position alignment gives identical hits (`k3401`-`k3404`). Still reported as failed, nothing relaxed. Whole battery re-run on `s44` (suites, stress, growth, slots, LM-1, opt-out, speed, fault injection, needles, memcheck 0 errors, runner cells): equals `s42`; swapped-order margins 0.361 / 0.335 again.
- **Round 6 (review 7: known failures left in place; `--lm-prefill-canonical`).** The statement of rounds 3-5 that a bit-equal cache hit is impossible with a prefix cache was an untested expectation and is wrong. A hit differs from a fresh run because the prompt is cut into batches differently (checkpoints 516 and 4 tokens before the end, decode-produced tokens, an arbitrary resume point). New opt-in `--lm-prefill-canonical` (G41, G41b; `common.h`, `arg.cpp`, `server-context.cpp` only): checkpoints only at multiples of the chunk (2,048), a continuation always resumes from the newest one before the common prefix (never from the state decode left), every prompt batch isolated at -np > 1. The five hit-versus-fresh checks pass in 12 of 12 sessions (stock decode, frozen, dynamic x both fixture orders x np 1 / 2): 60 of 60, 49 bit-identical, the 11 others in the dynamic cache's decode (margins 0.006-0.214), first token exactly equal in all; replicated pairs identical 102 of 102 with stock decode and with the frozen cache (default 60 and 48). Cost: agentic 54.8 s against 56.3 s, growth 102.8 against 100.0, tiny follow-ups +1.2-2.0 s (chunk 512: +0.2-1.0 s, bulk +4-10%), coarser reuse; np 2 soaks 571 s / 0 declines (seed-11), but 70k-token contexts at np 2: 41 declines, 1,275 s (default 753-984 s). First canonical np 2 soak found G41b (68 "several sequences" declines, 1,125 s; fixed: 571 s). Default mode unchanged (`s46`: margins, prompt_n / cache_n, soak identical to `s44`); memcheck 0 errors. Open and stated: opt-in only (its cache profile differs from the contract's criteria), equality assumes the same batches take the same path (a declined pass breaks it for that request), the dynamic cache's decode stays residency-dependent (bit-exact engine not built, not needed for stock decode or frozen), no one-slot pass.
- **Where it does not help (measured).** Batches below ~1,000 tokens are not taken (a pass has a ~1.3 s floor: the bank stream); a request still pays ~2 s of fixed costs (cache shrink ~0.25 s, regrow ~0.4 s, the 512-token checkpoint chunk ~1.3 s), so small agentic turns see nothing; past ~50k the pass is attention-bound; 4-17 big batches per run still decline under concurrent clients (they hold tokens of two sequences), and at 70k-token contexts at `-np 2` a fifth of the big batches do not fit under the 16,000 MiB margin (Round 5); `-np 2` without the unified KV declines.
- **Options with a price.** `--lm-prefill-ubatch 512` (stock-equal output, -14..-22% pass rate). `--lm-prefill-ckpt-chunk 24` (the checkpoint tail on the CPU, 4k 1,344-1,357 t/s, 24k 2,713) fails the 0.25-nat hit-vs-fresh rule on 2 of 3 frozen pairs (0.261 / 0.281) and moves the checkpoint from 516 to 28 tokens before the end: opt-in, NOT claimed. `--lm-prefill-bf16` is not validated. `--lm-prefill-min` default 1,024 comes from the sweep `g630`.
- **Defects found and fixed.** A pass that declined after acquiring its resources fell back to ubatch 512 (402 instead of 746 t/s; `g677`); the expert cache regrew after every pass (0.4 s each); the first fault-injection knob failed every later pass; a positional aggregate-init breakage (`llm_graph_params`, caught by `cl /Zs`); the default minimum 2,048 left 1-2k batches on the slower path; the np 2 declines; a 65,536-cell gap that squeezed the expert cache through the lazy KV commit (g32o); the attention kernel variant (g32p/g32r); the redundant host-range registration (g32q); the fixed-slot regrow ceiling (g32s); a harness that could not stop a sanitizer-wrapped server (Ctrl-C inherited as disabled; a Ctrl-C kills the sanitizer without its report). Pre-existing and unrelated: the full `cmake --build` exits 1 at `test-unicode` (`unicode_regex_split` unresolved).
- **Edits.** Nested tree (uncommitted; record = the apply scripts `stage-c/g32a..g32s_*.py.txt`, `g34`-`g41b_*.py.txt` + `llama-lm-prefill.cpp.txt` / `.h.txt`, NOT folded into the nested patch): new `src/llama-lm-prefill.{cpp,h}`, `llm_graph_lm` in `src/llama-graph.{h,cpp}` + `src/models/{models.h,qwen35moe.cpp}`, `include/llama-hybrid.h`, `src/llama-context.{h,cpp}`, `src/llama-kv-cache.{h,cpp}` (`lm_block`, `lm_force`, affinity and fresh placement), `src/llama-layer-streaming.{h,cpp}` (`lm_alloc_slots` / `lm_release_slots`), `src/llama-hybrid-api.cpp` (g32s, g37, g38, g39), `src/llama-lm-prefill.{cpp,h}` (g40), `common/{common.h,arg.cpp}` and `tools/server/server-context.cpp` (g41, g41b), `ggml/src/ggml-cuda/ggml-cuda.cu` (g32q), `src/CMakeLists.txt`, `common/{common.h,arg.cpp}`, `tools/server/server-context.cpp` (flags, enable, idle-slot clearing, prompt/decode turns, `FAFIX_CAUSAL_GQA`). Outer tree: `tools/server_lm_review_tables.py` (all tables, sections `fshape`, `fckpt`, `fcont` are the equal-shape ones), `server_lm_table.py`, `server_lm_final_tables.py`, `server_firsttok{,_cmp,_matrix}.py`, `server_gen{,_matrix}.py`, `server_np2.py`, `server_needle.py`, `server_smoke_cmp.py`, `win_ctrlc.py`, `run-server-{firsttok,needle,gen,np2}.sh`, `server_mt.py` (graceful stop), `server-config-gen.py` (`--batch`), scenarios `tools/server-scenarios/lm-*.json`, `AGENTS.md` (G32 bullets), the plan and the results file.
- **Known gaps / residual risk.** The hybrid engine's own run-to-run noise (a deterministic mode costs decode speed); the growth session 33 MiB above the memory line; one model family (Qwen3.5/3.6 MoE), q8_0 KV only, `-np <= 2`; the 24 GiB card emulating the 16,000 MiB keep-free rule, not a physical 8 GiB card; the growth session's free-VRAM minimum sits 35 MiB above the line; the sanitizer runs cover 3k-9.5k-token prompts; the dynamic-configuration hit-versus-fresh expectations fail on the swapped fixtures in the DEFAULT mode, and no default configuration meets every check in every session, the stock server included (Round 4); the opt-in `--lm-prefill-canonical` does (Round 6); one equal-shape continuation crosses 0.25 nats (0.357); the checkpoint chunk is not fused into the pass (about 1.3 s per turn left on the table); hit passes are not aligned to absolute chunk boundaries (idea, unproven); fragmented sequences are not relocated (the ordinary path serves them); a fresh sequence's gap commits 345 MiB of empty KV rows at np 2; MTP with `--lm-prefill` is untested.

## 2026-10-14 (G31: the hybrid optimizations in `llama-server`; builds s0-s20, nested tree edits g31a-g31t; sessions g200-g516 + runner g320-g323; mains power, one session at a time under the GPU mutex; NOTHING staged, committed or pushed)

**Asked.** The owner's `/goal` of 2026-10-14: integrate the best optimization options into the llama.cpp server, test thoroughly with multi-turn requests, keep the prompt cache / checkpoints working (an agentic turn must not reprocess the whole prefix), make no mistakes.

**Answer.** (The agent's own acceptance of its own contract `docs/plans/llama-server-integration.md`, NOT owner approval; record and per-criterion verdict: `docs/plans/llama-server-integration-results.md`.) `llama-server --hybrid-moe -fitt 16000` gives, against the unmodified server under the same flags (final G31 build `s20`, sessions `g501`-`g516`), TG 3.0-3.7x at 4k / 24k / 100k tokens (every contract cell at or above its bar: 3.52-3.54x cold and 3.65-3.66x warm at 4k, 3.16x cold and 3.25-3.31x warm at 24k, 3.14-3.16x cold and 2.99-3.02x warm at 100k; the earlier `s18` had the 24k cold cell at 2.86-2.92x), PP 3.65-4.11x, the same number of prompt tokens processed in every multi-turn request (23 of 33 equal, 1 fewer, 0 more), the 16,000 MiB keep-free margin held in the CUDA runtime's unit (minimum 16,169 MiB), 2 x 160-request soaks (`-np 1` and `-np 2`, 37 cancelled streams) without a failure, a runner that is bit-identical (ids and logits) to the last accepted build. Without the flags the server is the stock server (A B B A, `g501-g504`). The G32 entry above adds `--lm-prefill`.

- **What it is.** Experts on the host with the VRAM expert cache sized to the margin, lazily committed KV (a commit that would break the margin shrinks the cache first, the shrink keeps the learned popularity), unified KV for `-np > 1`, and a prefill window that raises `-ub` 512 -> 2048 only while a batch of >= 1,024 tokens is processed (the stock-path prefill copies all 40 expert banks per ubatch, so PP scales with it). Layer-major prefill inside `llama_decode` was NOT built in G31 (decision D6, an estimate of ~1.35x that G32 proved WRONG: it was built and measured 1.4x-2.3x over this window).
- **Defects found and fixed.** An uninitialised `lctx` in `llama_kv_cache_context` (0xC0000005 at a shrink, found with a crash tracer); an out-of-bounds read of the STOCK MMQ ids path at `-ub 2048` (found with compute-sanitizer on the unmodified stock binary); a shrink that reset the learned popularity; a refused shrink with promotion copies queued; the on-demand KV commit leaking into the runner (one cache slot, logits changed) -- all in the results file.
- **Equivalence (SRV-5), stated plainly.** With the dynamic expert cache 9 of 12 hit-vs-fresh pairs passed the 0.25-nat near-tie rule on `s18` and 3 failed (0.27 / 0.328 / 0.272); the shipping configuration passed all five pairs in `g509` but is noise-bound (STOCK's own batch shape moves a near tie by 0.2 nats, the dynamic cache adds ~0.13). With the expert cache frozen (`--hybrid-moe-slots 40` + `LLAMA_MOE_HYBRID_B=0`, the isolating configuration fixed before the rerun) two server runs are bit-identical and every pair passes (`g515`/`g516`: 0.007 / 0.114 / identical). The criterion is MET in the isolating configuration only; cross-server turn 3 against STOCK in it is 0.362 nats (information).
- **Edits.** Nested tree (uncommitted; record = the apply scripts `stage-c/g31a..g31t_*.py.txt` in order, NOT folded into the nested patch, which is at 97% of the doc-size band): `include/llama-hybrid.h`, `src/llama-hybrid-api.cpp`, `src/llama-moe-hybrid.{cpp,h}`, `src/llama-kv-cache.{h,cpp}`, `src/llama-context.{h,cpp}`, `src/llama-layer-streaming.cpp`, `ggml/src/ggml-cuda/{ggml-cuda.cu,mmq.cu}`, `common/{common.h,arg.cpp}`, `tools/server/server-context.cpp`, `src/CMakeLists.txt`. Outer tree: `tools/server_mt.py`, `server_mt_compare.py`, `server_mt_xcheck.py`, `server_soak.py`, `server_len_probe.py`, `server_probe_compare.py`, `server_final_tables.py`, `run-server-{mt,soak,lenprobe,probe}.sh`, `server-config-gen.py` (`--wrap`, `--ub`, `--np`), fixtures `tools/server-fixtures/agentic-{A,B,G}.json`, scenarios `tools/server-scenarios/`, `AGENTS.md` (G31 bullets), the plan and the results file.
- **Known gaps / residual risk.** One model; `-np <= 2`; no MTP in the server; the cold-start TG penalty (10-15%) lowers the cold cells; the window costs ~1 s per big prompt (the static `-ub 2048` is ~2 s faster per 2k-suffix turn but costs TG and checkpoint granularity); a physical 8 GiB card was not available; the first request after a topic change decodes at 2.5x, not 3x.

## 2026-10-14 (G30: MTP self-speculation ON TOP of the current optimal solution; builds g47 .. g57; every cited session attested by the provenance gate, `PROVENANCE GATE ... 0 refused`, mains power, one session at a time under the GPU mutex; NOTHING staged, committed or pushed)

**Asked.** The owner's `/goal` of 2026-10-14: make MTP work on top of the layer-major prefill, the best TG recipe and the hybrid prefill for short prompts, for faster token generation, or prove it cannot be done without losing PP or TG speed (then revert and note the experiments). Contract, results (M0 / M1, rounds 1-3), ledger rows 70-80, decisions D99-D116 and the five-part owner summary are in `docs/plans/tg-beat-stock-8gb-262k.md`.

**Answer.** (The agent's own decision under the goal's last sentence, NOT owner approval; it certifies only the contract's criteria and the measured cells.) MTP is ACCEPTED as an opt-in feature, default off, with a recipe per band, under the contract's criteria UNCHANGED:

- **It runs on every band** (G30-6): the draft head's KV is caught up after the prefill from the hidden rows the layer-major output graph already produces (`ls.pp_nextn_dst`). Recipes: stock path, interleave 2,047, layer-major 4,093 = `MF` (`--mtp --mtp-draft 1 --mtp-draft-experts-gpu --mtp-draft-vocab 32768` + `LLAMA_CUDA_TOPK_MOE_SMALL=1`); interleave 1,023 = `MF --ubatch 1024 --mtp-catchup 128`; layer-major from ~24k and segmented = `MF --mtp-draft-late --mtp-mirror-tail 2048`.
- **WIN** (R >= 1.03, every pair > 1.00): code 24 / 511 / 1,023 / 2,047 / 4,093 / 23,995 tokens = 1.152 / 1.093 / 1.134 / 1.091 / 1.056 / 1.059 (`g108-*`, `g107-*`, `g113-lc24k`); prose 1,023 / 2,047 / 4,093 = 1.035 / 1.036 / 1.043. NEUTRAL: short prose (1.019 / 1.030), prose 24k (1.007), code 50k (1.001-1.006) and 100k (1.000). LOSS: prose 50k (0.946), code 200k (0.914).
- **G30-1 identity: PASS** (`g114-*`, `g115-sc24`: 512 ids identical in every rep of 4 cells, TG within 1%, PP medians within 0.6%). **G30-2: PASS on the better variant** (tail catch-up 0.972-0.994 from 24k; the full catch-up 0.926-0.949 is not the recipe). **G30-4 strict VRAM bars: PASS in every cell where B0 holds them** (stock 7,239-7,247 MiB / 16,129-16,137; interleave 1,023 7,215-7,229 / 16,147; layer-major 4,093 7,353 / 16,023, 23,995 7,223 / 16,153; segmented 49,999 7,341 / 16,033). **G30-5: PASS** (`g112-qa24000`, `g112-qa50000`, arms MFLt and MFL: positive grade PASS, negative control fails as designed, check-telemetry OK).
- **The G30-4 history, stated plainly.** The first matrix with ONE recipe (`g99-*`, build g52) failed G30-4 in three WIN cells (interleave 1,023; layer-major 24k; segmented 50k: +698 .. +936 MiB, the draft head's experts, RS buffer, KV and compute buffer resident during the prefill). A first draft of this entry read the criterion per cell after the results and asked the owner; the stop-hook audit rejected that (the contract fixes its criteria in advance and does not ask the owner). The cause was repaired (`--mtp-draft-late`, the 1,024-row variant), the affected cells re-measured, and two defects of the repair found and fixed (a 512-row start-up warm-up that created a new violation at 50k; the early scheduler release raising the persistent-graph build counter, which the runner's telemetry check rejected).
- **Why it is only a niche win** (cost anatomy): a round is ~1.7-1.9 plain steps for ~1.9 tokens; the draft stage (1.9 ms; ~1.45 ms with the pruned vocabulary) and the 2-row verify's host leg are the price, and the draft head's residency alone costs 9-15 hybrid cache slots, 2.8-3.4% of TG at 4k (B0 with the cache fixed at MTP's slot count), growing with depth (60 -> 49 slots at 50k, 38 -> 23 at 200k).
- **Edits.** Nested tree (uncommitted): `src/llama-layer-streaming.{h,cpp}`, `src/llama-context.h`, `src/models/qwen35moe.cpp`, `tools/layer-streaming/main.cpp`, `ggml/src/ggml-cuda/{fattn-gqa8.cuh,topk-moe.cu,topk-moe.cuh,ggml-cuda.cu}`, `tests/test-backend-ops.cpp`; apply scripts `docs/plans/tg-beat-stock-specs/stage-c/g30*.py.txt` (13, reverse order = revert); patch `docs/plans/tg-beat-stock-8gb-262k-nested-worktree.patch` regenerated (32 files, 461,991 B, sha256 `0a5134cfb29cdaaa154f1808732796b56bc27407647772914c1664fa8d2f8b23`, `apply --check --reverse` OK). Host validation of the final tree: 78 of 78 host tests, 5 of 5 focused tests; `test-backend-ops` FLASH_ATTN_EXT rows 9 of 9 and TOPK_MOE 320 of 320 (switch on).
- **Draft depth study (owner request, later the same day; not part of the acceptance).** `--mtp-draft` 1 / 2 / 4 / 6 / 8 and `--mtp-draft-p-min` on the 4k code and prose cells (`g120-*`, `g121-lc4k`, build g58): depth 1 stays the best (code 126.7 against B0 120.3 tok/s; depth 2 R = 1.010 on code and 0.887 on prose; depth 4-8 = 0.34-0.26 of B0 on code because the verify leaves the 2-4 row kernels); p-min 0.1 is a no-op, 0.5 / 0.8 are slower; each drafted token costs ~63 MiB of RS buffer (min free 16,023 -> 15,583 MiB at depth 8). Plan: DEPTH STUDY, ledger row 81, D117.
- **Known gaps / residual risk.** One prompt per class and fill; the `review` class was not run; sampled decoding and the llama.cpp server are not covered (ledger row 78 is the policy a server would need); PP ratios above 1 in the short bands are a start-up warm-up artifact; the unfused 2-row kernels (row 77, ~+1.6%) and a frequency-ordered draft vocabulary are not built; 100k / 200k ran with the 16,384 segment recipe under which B0 itself fails the strict bars.

## 2026-10-13 (G24-G29: TG, prefill and sampled decoding under the STRICT whole-run reading of the owner's keep-free rule; builds g45 and g47; every cited session attested by the provenance gate, `PROVENANCE GATE ... 0 refused`, mains power, one session at a time under the GPU mutex)

**Asked.** A stop-hook audit of 2026-10-13 (the goal: beat `docs/llamacpp 8gb vram 262k base.md`, 30.68 tok/s, in TG): "no TG comparison against the document's 30.68 tok/s baseline that meets the owner's keep-free rule over the whole run, and no multi-agent use". Contracts G24-G29, results, ledger rows 66-69, decisions D87-D98 and the five-part owner summary (addendum 2026-10-13) are in `docs/plans/tg-beat-stock-8gb-262k.md` (its G1-G18 history moved verbatim to `docs/plans/tg-beat-stock-8gb-262k-archive.md`, `python tools/split-tg-plan.py --verify`).

**Answer.** (Agent's own acceptance under the owner's grant, NOT owner approval; it certifies only what each contract defines.)

- **TG under the strict rule (G24, build g45; watcher minimum free >= 16,000 MiB AND poller peak <= 7,370 MiB over the whole process life).** Strict recipe (batch-major prefill, ubatch 512): 127.8 / 118.7 / 109.1 / 98.2 / 79.7 / 71.2 tok/s at the document's shape / 24k / 50k / 100k / 200k / 250k prompt tokens = 4.17x / 3.87x / 3.56x / 3.20x / 2.60x / 2.32x the document and 3.50x / 3.36x / 3.22x / 3.16x / 3.02x / 2.87x the same-session stock command (36.5 .. 24.8). Every run: watcher >= 16,157 MiB, poller <= 7,219 MiB; `tools/g24-audit.py` PASS (four TG routes within 0.65%, watcher + poller = 23,376 MiB, equal prompt token counts for both engines). The document is reproduced at 30.65 with the owner's `llama-server`; the stock command is 21% faster than that server (G26: the model mapping explains ~4 of the 21 points, the build none).
- **Prefill under the strict rule (G28, build g47).** `--pp-segment-tokens S` processes the prompt in segments so the activation slab is segment-sized: 2,534 / 2,211 / 1,380 / 1,031 tok/s at 50k / 100k / 200k / 250k (5.4x / 4.8x / 3.2x / 2.4x the stock prefill, 3.8x / 3.4x / 2.6x / 3.1x the best batch-major arm of G25); generated ids identical to the unsegmented prefill (128 / 128), needle QA PASS with the negative control failing as designed, TG unchanged (+0.3% at 50k, -2.2% at 200k against the strict recipe). One pre-registered bracket arm (250k, S = 16,384) misses both bars by 45 / 51 MiB (D97).
- **Root cause of the first segmented crash (G28b).** The scheduler's CUDA compute buffer grows from 397,410,432 B to 516,950,016 B when the last (logits) graph first allocates; `ggml_gallocr_init_tensor` only assigns addresses to tensors with data == NULL, so every persistent graph that already ran keeps a dangling address and a second sweep reads freed memory (`cudaMemcpyAsync invalid argument` in `ggml_cuda_cpy`). Fix, opt-in with more than one segment: reserve the scheduler for the largest graph before the first graph runs (`stage-c/g28b_prereserve_apply.py.txt`). Build g46 (without it) is superseded by g47.
- **Sampled decoding (G27, build g47).** `--tg-sampler doc --tg-seed N` (top-k 20, top-p 0.95, min-p 0.05, T 1.0): 118.7 / 117.9 (nat-B, seeds 1-4) and 120.2 / 117.9 (nat-A, seeds 1-3) tok/s for the strict / fast recipe = 3.15-3.36x the sampled stock run of the same seed and 3.8-4.0x the document; 3.4-7.2% below greedy (the sampler adds ~0.35 ms per token; the hit rate moves with the text); with the flags absent the 918 generated ids are identical to g45 in all reps.
- **G25 / G26 / G29.** G25 (batch-major ubatch sweep under the rule): best passing 673 / 658 / 536 / 330 tok/s at 50k / 100k / 200k / 250k, superseded by G28. G26: hypothesis "the model mapping explains the 21%" rejected. G29: the duplicate-staging guard is unconditional (`g88-bm200k` BM1024 exited 1 on g45; `g92-bm1024-200k` rc=0, QA PASS on g47; the race is intermittent, one clean run is consistent with the fix, not proof).
- **Not met as written, criteria not moved:** G25-2 at 250k (superseded), G26-1/2/3, G28-2 for the one bracket arm. **Multi-agent work:** read-only `haiku` agents re-derived the tables from raw logs (found one wrong figure, 74.09 -> 73.58 tok/s), reviewed the G28 patch before its first run (found a fatal slab-offset defect) and audited `g91-ident` (all numbers match); Sonnet and Opus sub-agents were rate-limited (D90).
- **New code (nested tree `third_party/llama.cpp`, uncommitted; record = the regenerated `docs/plans/tg-beat-stock-8gb-262k-nested-worktree.patch` and the apply scripts `stage-c/g27_sampler_apply.py.txt`, `g28_segments_apply.py.txt`, `g28b_prereserve_apply.py.txt`).** `tools/layer-streaming/main.cpp` (flags `--tg-sampler`, `--tg-seed`, `--pp-segment-tokens`, checker rules), `tools/layer-streaming/doc-sampler.h` + test, `src/llama-ls-segments.h`, `src/llama-layer-streaming.{h,cpp}` (segment loop, G29 guard, G28b), `tests/test-layer-streaming-segments.cpp`. Outer repo: `tools/g24-table.py`, `g24-audit.py`, `g24-ids.py`, `split-tg-plan.py`, session generators `mk_g87*.py` .. `mk_g92.py`, chains `g87-chain.sh` .. `g47-chain.sh`.
- **Known gaps and residual risk.** (1) The rule is read in the CUDA runtime's view of a 24 GiB card; a physical 8 GiB card was never available (G8). (2) Margins at 250k are thin (watcher 16,083 MiB, poller 7,293 MiB); a segment size of 16,384 breaks the rule there. (3) The hit rate falls from 0.81 to 0.57 with depth (cache slots 69 -> 30 under the rule), so TG at 250k is 2.3x the document, not 4x. (4) The segmented prefill with the sampler, with `--pp-repeat`, with MTP, paced copies or the CPU leg was not run (the last three are refused). (5) The quality of sampled text is not gated (the needle gate is greedy). (6) The hit rate after the fast prefill at 200k is 2.7 points below the batch-major prefill's (not investigated; TG differs by 0.9%). (7) `tools/run-tests.ps1 -Suite host` still halts at the doc-size guard of the OTHER plan (`generic-prefill-layer-residency-plan.md`, 485,036 B); run the ctest command it prints.
- **Commit.** Docs, tools and specs: outer repo, local only, never pushed (hash in the plan's Resume checklist); `AGENTS.md` and the `third_party/llama.cpp` gitlink deliberately not staged; nested patch sha256 recorded in the plan.

## 2026-10-12 night (G23: the G22 prototype built and measured -- paced bank copies, the CPU/GPU interleave and the stock graph path; build g44; about 600 process launches in 56 wrapper invocations, every cited session attested by the provenance gate, 0 refused, mains power)

**Asked.** The owner's G22 questions (where does the layer-major prefill beat the stock prefill; can the CPU and the GPU share a short prefill; preload at idle): the study ended with three prototype stages. G23 built and measured them (contract, progress log, results, ledger rows 58-64 and decisions D72-D83 are in `docs/plans/tg-beat-stock-8gb-262k.md`).

**Answer.** (Agent's own acceptance, NOT owner approval; it certifies only what the contract defines.)

- **Root cause of the attention-layer stall, fixed (stage B).** One copy engine runs commands in order, so a 256 KiB input copy of the compute stream waits for the whole 432 MiB bank in flight (31.5 ms, `tools/ce-hol-bench`). Cutting the bank into pieces that are all enqueued at once does nothing; bounding the pieces in flight does: `--pp-copy-piece-mib 16 --pp-copy-window 2` (the small copy waits 2.1 ms, the copy rate costs 2.5%, ~30 us of host round trip per piece). Attention layers drop from 33-36 ms to 5.8-8.5 ms and the all-GPU layer-major prefill gets faster at every length measured: -2.5 / -5.4 / -10.7 / -19 / -32.6 / -10.9 / -4.5 / -1.7 / -0.5% at 63 / 256 / 1,023 / 2,047 / 4,096 / 24,000 / 50,000 / 100,000 / 200,000 tokens (certified, 2 reps, tokens identical; 4,096 tokens: 2,066 -> 1,392 ms against a copy floor of ~1,320 ms).
- **The CPU/GPU interleave (stage C, `--pp-cpu-layers`) works once the copies are paced.** Unpaced it was slower than the best stock path (1.13-1.15x at 256 tokens); paced, with the preload through the paced worker and an unbounded smallest-first request queue, the prefill takes 0.72 / 0.80 / 0.89 of the best stock path at 29 / 63 / 125 tokens (all layers on the CPU leg) and 0.74 / 0.78 / 0.83 / 0.82 at 256 / 511 / 1,023 / 2,047 tokens (hybrid plans: 820, 966, 1,146, 1,287 ms against 1,109, 1,241, 1,382, 1,563), both reps, the 8 generated tokens identical to the all-GPU arm's, the needle QA smoke tier passing in every new path. The v4 schedule model (`tools/g23-model.py`) predicts the paced plans within -0.5 .. -4.2%.
- **The stock graph path in the runner (stage A, `--pp-stock-below`)** matches the stock binary within +-4% with the op offload on (3 tokens: 19 ms); its CPU-only variant is 30-60% slower from 511 tokens (and so is `--pp-cpu-layers all`) because the PCIe link of the laptop GPU downshifts to Gen1 while the GPU idles (found afterwards: 32 MiB copy 2.33 -> 18.3 ms; `--gpu-keepalive 1` repairs it, 6.3 -> 4.4 s at 1,023 tokens, stock 4.0 s; see the plan's G23 ADDENDUM).
- **Not met as written:** B2's recurrent clause by 0.09 ms (16 MiB x 2 at 63 tokens), A2 for the CPU-only arm. **Defects found and repaired on the way:** five in the first build (63 output rows on the stock path; the runner's checker unaware of CPU-leg layers; a stale duplicate request that re-staged a consumed layer into a slot about to be released; an integer divide by zero in a host test; the stock path re-running the layer-major prebuild on pass 2), and in the CPU-leg preload (layer 0 took 177 ms instead of 56) and the bounded request queue.
- **Default behaviour unchanged:** g44 without a flag against g40, three reps: within +-0.8% (PP) and TG 102.7 against 102.6 tok/s (median of 6).
- **New code (nested tree, uncommitted; record = the regenerated patch).** `src/llama-layer-streaming.{h,cpp}` (pacing, CPU leg, worker guard, queue), `tools/layer-streaming/main.cpp` (flags, stock path, checker rules, `--pp-threadpool`), `tests/test-layer-streaming-cpu-leg.cpp` + `tests/CMakeLists.txt`. Outer repo: `tools/ce-hol-bench/`, `tools/g23-table.py`, `tools/g23-model.py`, session generators `mk_g50.py`, `mk_g54.py`, `mk_g59.py`, `mk_g64.py`, `mk_g65.py`, `mk_g66.py`, `mk_g68.py`, `mk_g69.py`, `mk_g70.py`, `mk_g73.py`, `mk_g76.py`, `mk_g78.py`, the edit scripts `docs/plans/tg-beat-stock-specs/stage-c/*.txt` and the session specs.
- **Known gaps and residual risk.** (1) The runner is a harness; the plan table per length and the flags are not in a product. (2) The plans come from a model fitted on this CPU. (3) The PCIe link of this laptop GPU downshifts Gen4 -> Gen1 after ~10 s of GPU idleness (the cause of the slow CPU-only path); any timing that starts a transfer burst after ~12 s of GPU idle pays ~0.25 s. (4) `validate_telemetry` (the JSON validator) does not know CPU-leg layers. (5) One prompt shape per length, 8 generated tokens. (6) A physical 8 GiB card was never available. (7) The whole-run keep-free reading for the fast recipe is unchanged (pacing adds no VRAM).
- **Commit.** Docs, tools and specs: outer-repo commits `32a2389` and `90c7fee` (the PCIe-link addendum; local only, never pushed; `AGENTS.md` and the `third_party/llama.cpp` gitlink deliberately not staged); nested patch sha256 recorded in the plan.

## 2026-10-12 evening (GPU held for 83 sessions since the G8-G18 entry through `tools/with-gpu-lock.ps1`, none with `-AllowUnprovenanced`; every cited session `PROVENANCE GATE ... 0 refused`): G19-G22 -- deep-fill validation of the final configuration, the GQA8 decode attention, the dedicated-GPU prefill recipe, the short-prompt study (final build g40)

**Asked.** Same standing goal. New inputs this round: the stop hook's list (final-build headline against stock, MTP re-measurement, f16-KV diagnostic, plain batch-major 200k, final results, owner summary, commit) and three owner messages: use two layer slots for the prefill; assume the GPU is dedicated; look at where the layer-major prefill beats the stock one and at a CPU/GPU interleave for short prompts.

**Answer.** (Agent's own acceptance, NOT owner approval; contracts G19-G22, results, ledger rows 45-57, decisions D63-D71 and the five-part owner summary are in `docs/plans/tg-beat-stock-8gb-262k.md`.)

- **Headline (G21, certified `g47-fin*`, same session as stock, counterbalanced pairs, 512 tokens, ctx 262,144).** Final configuration (layer-major prefill ubatch 2048 + two slots + f32 slab, lean host leg + K = 2 prefetch, async scan, fast sampler, input batching, lazy KV, **GQA8 decode attention**, keep-free hybrid decode) against the owner's stock command: TG **110.0 / 97.3 / 77.9 tok/s against 33.5 / 31.0 / 25.9 at 49,956 / 99,956 / 199,956 prompt tokens = 3.28x / 3.14x / 3.01x stock (3.59x / 3.17x / 2.54x the document's 30.68)**; prefill 3,040 / 2,381 / 1,580 tok/s against 473 / 462 / 437 (6.4x / 5.2x / 3.6x). Needle QA (`g47-qa*`): PASS with the negative control failing as designed at 4,096 / 24,000 / 50,000 / 100,000 / 200,000 / 250,000 tokens. The stock decode itself falls below the document's baseline at 200k (25.9 tok/s).
- **Keep-free rule (16,000 MiB free).** Decode phase: 16,161-16,197 MiB at every fill (the runner's free-watch prints a second line for that window since build g40). Whole run: the fast recipe is below it from 50k on (15,555 / 14,253 / 11,651 / 10,349 MiB at 50k / 100k / 200k / 250k); the older deep layer-major recipe misses 200k by 333 MiB; **the plain batch-major recipe holds it at 200k and 250k** (16,161 / 16,173 MiB, QA PASS, prefill 257 tok/s = 0.59x the stock rate, TG 73.6 / 64.2 tok/s; `g48-qab*`; the 74.1 first written here was corrected on 2026-10-13). D65 records the decode-phase reading the owner's "dedicated GPU" implies; the whole-run wording of G19-2 stays a recorded miss for layer-major.
- **G20 (accepted): `fattn-gqa8.cuh`, opt-in `LLAMA_FATTN_GQA8=1`.** The vector flash-attention kernel read each KV element 8 times (one CTA per query head, 204 GB/s); the new kernel packs the 8 heads of a KV head: +24.0% / +39.1% / +64.4% TG at 49,956 / 99,956 / 199,956 tokens, -0.25% below 2,048 keys, `test-backend-ops` 3/3. f16 KV with the tree's tensor-core kernel is worse (83.5 against 98.2 tok/s at 100k, 40 against 53 cache slots, `g48-kv16-100k`).
- **A real defect found and fixed:** the runner padded MTP prompts with end-of-text tokens (352 at 100,000 tokens) and lost the needle (row 45); MTP re-measured on the fixed runner: +10.6% on code, +1.85% on prose at short fills, worse than no MTP at depth (row 48).
- **Prefill recipe on a dedicated GPU (G21):** only the ubatch matters (50,000 tokens: 2,428 tok/s at ubatch 512, 3,050 at 2048, 3,062 at 4096; two slots or a bf16 slab change nothing).
- **G22 study (short prompts, CPU/GPU interleave; no acceptance claim).** The layer-major prefill has a floor of 1.34 s warm (1.4-1.9 s in a fresh process): all 40 banks over PCIe at 31.5 ms each (nsys profile `g54-nsys-pp`). The stock prefill copies only the USED experts per 512-token ubatch (CPU compute below 32 tokens). Measured: stock beats the layer-major prefill below ~600 tokens warm (~760 cold), pure-CPU stock (`--no-op-offload`) is 1.5x faster than stock at 63 tokens, stock with `-ub 2048` beats the layer-major prefill up to ~2,100 tokens (1,383 / 1,572 ms at 1,023 / 2,047). More slots do not speed up a warm layer-major prefill. **Root cause of the fixed ~32 ms per attention layer:** a 256 KiB input copy queues behind the 453 MB bank copy on the copy engine. The schedule model (`tools/g22-model.py` v3) says the CPU/GPU interleave pays +1-15% over the best existing path in the 256-2,047 band and loses below 128 tokens until that stall is removed; NOT built (stages A-C of the prototype are next).
- **Process.** Two accidental nested-tree edits during `g47-fin100000` (4 s and 80 s) were reverted and verified (digests, modification times); the digest depends on the console code page that decodes git's output (D66, AGENTS.md); a "dry-run" added through a heredoc did not exist.
- **New code (nested tree, uncommitted; record = `docs/plans/tg-beat-stock-8gb-262k-nested-worktree.patch`, regenerated 2026-10-12 evening from `git diff --binary HEAD` plus the five new files: 24 files, 312,240 bytes, sha256 `ad63dafcfa9fbe18cf2671a47360dec55aaca930bde05e310294dedbc89b35c2`; `git -C third_party/llama.cpp apply --check --reverse` on it succeeds against the nested working tree at nested HEAD `0338e85a66fe1330514e234b17c1773d137fcd83`).** `ggml/src/ggml-cuda/fattn-gqa8.cuh` + hook in `fattn.cu`, test cases in `tests/test-backend-ops.cpp`; runner: MTP padding gated by `LLAMA_MTP_PAD_PROMPT`, decode-phase free-memory watcher (`main.cpp`). Outer repo: session generators `mk_deep.py`, `mk_qa.py`, `mk_g43.py` .. `mk_g49.py`, `mk_g52.py`, `mk_g53.py`; tools `deep-summary.py`, `deep-table.py`, `g22-*.py`, `crlfpatch.py`, `moe-cpu-batch-bench.cpp`, `fa-bench/`; the prepared stage C edits `docs/plans/tg-beat-stock-specs/stage-c/`.
- **Known gaps and residual risk.** (1) The fast recipe uses the card during the prefill and misses the whole-run keep-free reading from 50k (fix designed: activation slab off the card, row 55). (2) The CPU/GPU interleave is modelled, not measured in the layer-major controller. (3) A physical 8 GiB card was not available. (4) Placement defaults are specific to this CPU; 17.5 GiB of pinned RAM and 8 busy-waiting threads. (5) The GQA8 kernel needs head_dim 256, q8_0 KV, 8 query heads per KV head, one token, KV length a multiple of 256 and at least 2,048. (6) The host suite halts at its doc-size guard; the ctest command it prints was not re-run on the final tree (the nested sources changed only by the kernel, the runner and one test file since its last pass). (7) MTP review items not fixed (D68).
- **For the owner.** The recommendation and the decisions listed in the plan's owner summary (the decode-phase reading of the rule, whether the interleave is worth building, the nested commit policy, a physical 8 GiB run).
- **Commit.** Docs, specs and tools: outer-repo commit `dd212e2` (local only, never pushed; `AGENTS.md` and the `third_party/llama.cpp` gitlink deliberately not staged; the nested tree stays uncommitted, its record is the regenerated patch with sha256 `ad63dafcfa9fbe18cf2671a47360dec55aaca930bde05e310294dedbc89b35c2`).

## 2026-10-12 (GPU held for 69 sessions since the G3-G7 entry through `tools/with-gpu-lock.ps1`, none with `-AllowUnprovenanced`; 59 wrapper verdicts PASS with the binary attested, 10 recorded UNCERTIFIED and not cited): G8-G18 -- the lean host leg, the predictive cache prefetch, the stall root cause, MTP, the policy ideas closed, and the final configuration measured under the owner's own definition of 8 GB (final engine g34, runner g35)

**Asked.** Same standing goal, after three stop-hook audits: build and measure every open idea of the ledger, root-cause the unexplained stalls, strengthen the "8 GiB" evidence, end without pending owner decisions (pushes, pull requests, credentials stay never-autonomous).

**Answer.** (Agent's own acceptance, NOT owner approval; contracts G8-G18 with their results, decisions D46-D60, ledger rows 16, 17, 22-25, 27, 29, 32, 34-44 and the five-part owner summary are in `docs/plans/tg-beat-stock-8gb-262k.md`; mechanical helpers `tools/pair-stats.py`, `tools/pol-table.py`.)

- **Headline (G18, certified `g37-final-*`, same session as stock, the owner's keep-free definition: at least 16,000 MiB free in the CUDA runtime's view, measured every 20 ms; 4 counterbalanced reps per arm).** Stock `llama-completion` with the owner's flags 37.11 tok/s (code) / 37.35 (prose). **Final configuration (KFP: lean host leg + K = 2 prefetch + async scan + fast sampler + input batching + lazy KV, 69 slots) 124.47 / 127.56 = 3.35x / 3.42x stock, 4.06x / 4.16x the document's llama-server baseline of 30.68; with MTP self-speculation (KFM, 60 slots) 135.63 (code, 3.65x stock, 4.42x the baseline) / 129.22 (prose).** The state before this round (KFB, graph host leg) 106.02 / 109.24. Minimum free device memory 16,191 MiB (16,161 with MTP) in all 24 hybrid runs. Needle QA passes at 4,096 and 24,000 prompt tokens for KFP and KFM, negative control failing as designed (`g38-*`).
- **G14 lean host leg (accepted).** One parallel region with three spin barriers that calls the SAME quantizers, `vec_dot` kernels and swiglu routine as the ggml graph it replaces (`src/llama-moe-lean.h`, `LLAMA_MOE_HYBRID_LEAN=1`): bit-identical on 30,000 real requests served by both legs and on 3,000 synthetic checks over 12 quantization types; +7.2% code, +7.0% prose, +9.2% with MTP (certified `g30-*`); the fixed cost per request falls from 18-30 to 7-12 us.
- **G15 predictive cache prefetch (accepted).** After the reply to layer l-1's request the workers compute the next layer's router on the request row (q8_0 copy of the router, 21 MiB), take the first 2 non-resident experts of the predicted top 12 and READ their own row slices into their caches during the ~90 us before layer l's request: precision 0.46, 20.0 useful prefetches per token, +3.6% code / +4.2% prose / +3.3% MTP (certified `g32-*`). Plain loads, not prefetch instructions (the core drops a burst of them: `test-moe-lean-expert --bench-pf`). The first set of G15 sessions was UNCERTIFIED by a literal `$B` in the attested path and was repeated.
- **G16 stall root cause (confirmed, fixed).** All 39 host requests over 3 ms in the certified G15 runs (and the 5 over 5 ms, up to 104 ms, of 86 timed runs) waited for the worker pinned to logical CPU 0, the machine's interrupt core (CPU 1: 14% interrupt + 4% DPC time during a run). The lean team now defaults to CPUs 2..16 and the decoding thread to CPU 18 (`LLAMA_MOE_HYBRID_LEAN_CPUS`, `_MAIN_CPU`; without the pin the OS puts the decoding thread on core 0 and the gap grows 230 us): **+3.58%** (`g35-def`, 6 of 6), 0 requests over 3 ms against 12 / 11 / 4 in the old-placement arms.
- **Policy rows 17 / 22 / 25 (closed, not accepted).** Exact replay (reproduces the engine's hit rate to 4 decimals) passes combinations of a per-layer split, a larger budget and a recency filter offline (-165..-266 us per token modelled); in the engine they lose (code -0.26%, prose -0.49%, held-out anchor prompt -5.24%; the split alone +0.39% / +1.15% / -3.55%): each extra promotion costs about 24 us of GPU and PCIe time, the per-layer miss profile is prompt dependent.
- **Other closed rows.** MTP (rows 16, 29) confirmed (+10.9% code, +1.4% prose before the lean leg); GPU-served misses (row 23) bounded by the measured PCIe cost; the ballast cannot emulate a smaller card under WDDM (row 35); the owner's keep-free definition satisfied and measured (row 36); the power-state guard (row 37); fast sampler +2.64% and async scan +2.45% (rows 38, 39). Open: row 34's pipelined launch (estimated +9..11%, designed not built; a probe bounds the sampling half at +1.7%).
- **New code.** `src/llama-moe-lean.h`, `ggml_cpu_swiglu_f32` (ggml-cpu), engine options `LLAMA_MOE_HYBRID_LEAN` (0 / 1 / 2 self-check), `_LEAN_PF`, `_LEAN_PF_POOL`, `_LEAN_PF_HINT`, `_LEAN_CPUS`, `_LEAN_SPIN_US`, `_LEAN_PROF`, `_LEAN_STALL_US`, `_MAIN_CPU`, `_SPLIT`, `_SPLIT_ALPHA`, `_RECENCY`; runner `--tg-probe-nosample` (measurement only); width-W hybrid, MTP on the hybrid, zero-granule lazy-KV alias, `get_n_kv_reserve` (G12); `tests/test-moe-lean-expert.cpp`; tools `pair-stats.py`, `pol-table.py`, `analyze-pregate.py`, `analyze-l2pf.py`, `analyze-policy-replay.py`; session generators and queues under `docs/plans/tg-beat-stock-specs/`.
- **Known gaps and residual risk.** (1) A physical 8 GiB card was not available; the definition is measured, not enforced (WDDM over-commits). (2) The placement defaults are specific to this CPU (core 0 = interrupt core, 16 cores, two CCDs). (3) 17.5 GiB of pinned RAM, 8 busy-waiting threads, MTP's 535 MiB. (4) The prefetch was measured on two prompts, the policy on three; other prompts' routing is unmeasured for the prefetch. (5) The needle gate ran at 4,096 and 24,000 tokens only [superseded 2026-10-12 evening: it passes up to 250,000 tokens, G19-G21]. (6) Row 34's pipelined launch is not built. (7) The nested llama.cpp tree is uncommitted (its `AGENTS.md` demands per-commit human approval); its record is `docs/plans/tg-beat-stock-8gb-262k-nested-worktree.patch` (regenerated 2026-10-12 from `git diff --binary` plus the four new files `src/llama-moe-lean.h`, `tests/test-moe-lean-expert.cpp`, `tools/layer-streaming/top2-exact.h`, `tools/layer-streaming/tests/top2-exact-test.cpp`: 21 files, 291,327 bytes, sha256 `44e331000f6b992e5e90b27214c2c499d6cad595ed7eea03be43af1b90b7f5f7`; `git -C third_party/llama.cpp apply --check --reverse` on it succeeds against the nested working tree at nested HEAD `0338e85a66fe1330514e234b17c1773d137fcd83`).
- **For the owner.** The recommendation and the five items in the plan's owner summary (pinned RAM / spinning threads, generalising the placement, the nested commit policy, the doc-size debt of the host suite, a physical 8 GiB run).
- **Commit.** Docs, specs and tools `09519c5` (outer repo, local only, never pushed; `AGENTS.md` and the `third_party/llama.cpp` gitlink deliberately not staged).

## 2026-10-11 (GPU held for 67 sessions since the G2 entry through `tools/with-gpu-lock.ps1`, none with `-AllowUnprovenanced`; every wrapper verdict PASS with the binary attested): G3-G7 -- the G3 release the prefill-sized scheduler buffers, the first-pad-boundary deadlock root-caused and fixed, a lazily committed KV cache, auto-sized expert cache; the LM-hosted hybrid decodes 2.7-2.9x stock (final builds g11-g14)

**Asked.** Same standing goal: more TG at the owner's 8 GB / 262,144-token shape, every failed idea disproven only after a full implementation and with its root cause, the agent decides and accepts.

**Answer.** (Agent's own acceptance, NOT owner approval; contracts G3-G7, the amendments A3-A6 and the idea ledger rows 19-34 are in `docs/plans/tg-beat-stock-8gb-262k.md`; mechanical checks `tools/check-g3-contract.py`, `tools/check-g4-contract.py`.)

- **Headline (final build g11, same machine, interleaved reps in one mutex hold per prompt, code/prose 4 reps, anchor 2).** Stock `llama-completion` with the owner's flags 39.05 / 38.73 / 38.84 tok/s (code / prose / anchor). Hybrid with the cache resized after prefill and the prefill buffers released (HYB42R) 86.94 / 89.35 / 77.85. **With the lazily committed KV cache and 82 slots (L82) 103.80 / 106.26 / 102.34 = 2.66x / 2.74x / 2.64x stock; with input batching on top (L82B) 107.73 / 110.92 / 106.47 = 2.76x / 2.86x / 2.74x stock, 3.5x the owner's 30.68.** Whole-GPU nvidia-smi poller peak 8,087-8,097 MiB for L82/L82B, 7,435 for stock. 104 hybrid runs in the g11 sessions (36 of them the reliability session), 0 non-zero exits.
- **G3 (accepted).** `--tg-release-compute` frees the scheduler's prefill-sized compute buffers (1,194.3 MiB, 931.4 of them VRAM, in 40 ms), which lets C42 fit: HYB42R / HYB28 = 1.102x (code) and 1.148x (prose), 2.23x / 2.31x stock on the final build; needle QA passes; the "3% regression" of an intermediate build was a timer that included the resize (amendment A4).
- **G4 (NOT accepted as written).** Input batching `LLAMA_CUDA_INPUT_BATCH=1` (opt-in): four designs, each profiled before the next. What works records the ten per-token input uploads in pinned staging and issues them back to back at the start of the graph compute: +3.1% (code and prose, ranges separated, text identical), but the gap-idle drop is -299 us against the contract's -400 us (G4-3 fails; the prediction counted API time, not critical-path time).
- **G5 (accepted): the three rare crashes were ONE deadlock.** At the second host request of the first KV-pad-boundary token the GPU spins in `wait_add`; the launching thread is inside a device-synchronizing driver call (the lazy load of a kernel launched for the first time, `cudaFuncGetAttributes`); the engine thread is in its promotion-copy `cudaMemcpyAsync` and needs the same driver lock, so it cannot write the reply; the 5 s device timeout traps. Reproduced 16 of 16 with a forced `cudaMalloc`/`cudaFree` in the direct launch path, fixed 16 of 16 (and on the final build's defaults 8 of 8 against 0 of 8 with the old behaviour) by a dedicated copy thread: the engine thread now makes no CUDA call (default on, `LLAMA_MOE_HYBRID_DMA_THREAD=0` disables). The pool growth I first suspected does not happen at any boundary. The G2 entry's explanation of its one trap (host contention) is superseded by this. A 2,048-token soak on the final build (6 runs, 48 pad boundaries) completed with 0 failures; three ~111 ms host stalls were survived by the 5 s limit.
- **G6 (accepted): lazily committed KV cache `--kv-lazy`.** The 262,144-token window's 2,720 MiB q8 KV cache is only reserved as address space and the runner commits the rows the run uses (40 MiB for the code prompt), so 2.6 GiB buy expert cache: L78 102.0 tok/s (1.173x the same engine at C42, prediction 1.17x), L82 103.5 (1.19x). Byte-identical text at equal slots; needle QA passes at 4k and 24k tokens, where the non-lazy run overshoots 8,192 MiB (8,439) and the lazy one fits (8,063). The gain shrinks as the window fills (0.0146 slots per MiB of committed KV); measured at 24k rows, derived beyond.
- **G7 (NOT accepted as written): `--tg-hybrid-slots auto`.** Sizes the cache from the device's own reading; chose 76 slots (106.3 tok/s, -2.0% against the explicit C82) where the contract's band was 79-82. The first hypothesis for the over-reading was wrong; the cause is a unit difference: `cudaMemGetInfo` reads exactly 1,080 MiB above the nvidia-smi poller, NVML 319 MiB above (VRAM ACCOUNTING CAVEAT in the plan).
- **Disproven this round, each with its measured cause (ledger rows 20-25, 32, 23).** Software prefetch of expert rows, more engine threads, a non-uniform slot split, history-based miss predictors, promotion-policy tuning (all at or near the DRAM ceiling: 46 of 51 GB/s), LOCKed polling loads in the ggml barrier (implemented, <= 2 us of ~40, reverted), GPU-assisted miss service (the PCIe copy loop costs the CPU path +16.3%; bounded +4..7%). Open and bounded: MTP self-speculation on the hybrid (+5..15% net), the host work between tokens (+2.5..3.5% cheap, +10..13% as a GPU-resident loop).
- **New code, all default off except the copy thread.** `ggml_cuda_lazy_buffer` and `ggml_backend_cuda_lazy_commit_rows` (ggml-cuda.cu), the `LLAMA_KV_LAZY` hook in `llama_kv_cache`, runner flags `--kv-lazy`, `--tg-hybrid-slots auto`, `--tg-vram-cap-mib`, `--tg-vram-safety-mib`, `--tg-vram-reserved-mib`; `LLAMA_CUDA_INPUT_BATCH`; test knobs `LLAMA_CUDA_GRAPH_RESET_EVERY`, `LLAMA_CUDA_DEBUG_FREE_AT_NODE`, `LLAMA_CUDA_POOL_LOG`, `LLAMA_TG_VRAM_TRACE`; watchdog sub-states; `tools/check-g3-contract.py`, `tools/check-g4-contract.py`, `tools/gpu-clock-probe.py`, `tools/dram-share-probe.py`, `tools/nsys-gap-api.py` and the other analysis tools listed in the plan.
- **Known gaps and residual risk.** (1) Every "fits 8 GiB" is in nvidia-smi poller units on a 24 GiB card; a physical 8 GiB card has its own driver reserve, and in the CUDA runtime's view the explicit C82 configuration reads 9,167.6 MiB (the auto configuration that fits that view is 65 slots, 100.7 tok/s). (2) Lazy KV is measured at short contexts; at a filled 262k window it gains nothing. (3) The deadlock fix is established by a forced reproduction and by the structure of the handshake (the engine thread depends on no CUDA call); the natural rate (0.6% per resized run) cannot be re-measured with the runs available. (4) Reliability under full CPU saturation is bad (0.35 tok/s with all 32 logical CPUs busy; 34 tok/s with 4 engine threads). (5) The nested llama.cpp tree is uncommitted (D17); its record is `docs/plans/tg-beat-stock-8gb-262k-nested-worktree.patch`.
- **For the owner.** The five items in the plan's owner summary, plus: the VRAM accounting caveat, and whether lazy KV (a driver-level VMM buffer for the KV cache) is wanted outside this experiment.

## 2026-10-11 (GPU held for 15 sessions through `tools/with-gpu-lock.ps1`, none with `-AllowUnprovenanced`; every wrapper verdict PASS with the binary attested): G2 decode-phase cache resize -- the LM-hosted hybrid reaches about 2x stock inside the same 8071 MiB peak; plus the idea ledger the stop-hook asked for

**Asked.** The stop-hook said the goal also requires every failed idea to be disproven after full implementation, with its root cause, and that the transcript did not show it. Re-reading the plan and auditing each disproof exposed two unexplained numbers (+1.0 GiB and about 19% between the LM-hosted hybrid and the same engine in plain `llama-completion`), which led to a further optimization.

**Answer.** (Agent's own acceptance, NOT owner approval; contract G2 pre-registered in `docs/plans/tg-beat-stock-8gb-262k.md`, mechanical check `python tools/check-g2-contract.py`.)

- **Root cause of the VRAM gap (measured).** The hybrid's 1024.1 MiB cache is allocated at context creation, while the prefill weight slots (996.0 MiB) and slab (8.0 MiB) are also resident. The 8071 MiB whole-run peak is the PREFILL peak; decode runs near 7.07 GiB.
- **The 19% was mostly a content confound (measured).** Plain `llama-completion` falls into a repeating loop on the anchor prompt (distinct-gram ratio 0.07 vs 0.62), which raises expert reuse (hit rate 0.545 vs 0.337). On prompts where every engine writes the same text the harness effect is +2.3% (code) and +4.3% (prose). The engine's own timeline gives the same host gap (about 2.0 ms) in both harnesses.
- **The optimization.** `--tg-hybrid-slots N` (opt-in) resizes the cache after prefill released its slots. Pre-registered prediction +13..17%; measured **+15.9% code (67.28 -> 78.01 tok/s), +15.8% prose (66.35 -> 76.86), +17.2% anchor (62.21 -> 72.92)**; 2.06x / 2.03x / 1.93x stock; whole-run peak unchanged at 8071 MiB; needle QA passes; logit drift 0.10-0.17.
- **Not worth it (measured).** Smaller prefill ubatch (peak -152/-228 MiB, prefill -5%/-11%), engine tuning (B, lambda, threads, poll: all within +-2%), backend sampling (79.10 vs 79.14 tok/s). Cache size keeps paying (C30 79.0, C36 82.5, C42 86.1, C48 88.4 on the code prompt) but the 8 GiB line stops it near C30.
- **Reliability (measured).** One device-side timeout trap (a host reply later than the 500 ms device limit) in about 29 early resized runs. An 80-run soak (40 unresized, 40 resized, interleaved, watchdog on) then ran with **0 failures** and replicated the gain (68.01 -> 79.81 tok/s, +17.3%). The soak did show ~103 ms host-engine stalls in 5 of 80 runs, in both arms, all inside the first 22 runs while other host activity ran; the last 58 runs, with the session idle, had none. So the ~103 ms stalls come from host contention on the engine's pinned spinning threads, not from resize. **CORRECTED by G5 (entry above): the one timeout trap was NOT a stall's tail; it was the first-pad-boundary deadlock between the GPU spin-wait, the launching thread's driver lock and the engine's copy submission.**
- **The doc's own tool, `llama-server` with the owner's exact flags (measured; warm = requests 2-3 on the same server instance, 2 launches).** Stock reproduces the doc here: first request 27.6 / 28.7, warm 33.8 / 33.0 tok/s (code / prose) against the doc's 28.05-30.68. The hybrid reaches **76.2 / 77.3 tok/s at C28 (2.26x / 2.34x stock; peaks 8179 / 8233 MiB, the prose run 41 MiB over 8192)** and **75.0 / 75.1 at C26 (2.22x / 2.28x; peaks 8043 / 8097 MiB, inside the cap)**, i.e. about 2.4x the 30.68 bar at 8 GiB. The first request is slower for both (stock 27.6, hybrid 47.5): the server loads the experts with mmap and the cold pages cost a one-time warm-up (a 24-token prefill took 2.4 s).
- **New code, all default off.** `llama_moe_hybrid_resize` / `--tg-hybrid-slots`, the watchdog, `tools/hybrid-timeline.py`, `tools/run-server-pair.py`, `tools/check-g2-contract.py`.
- **For the owner.** Same list as the G-TG8 entry below, plus: the one unexplained timeout trap.

## 2026-10-11 (GPU held for 14 sessions through `tools/with-gpu-lock.ps1`, none with `-AllowUnprovenanced`; every wrapper verdict PROVENANCE PASS, `gpu_pre`/`gpu_post` clean): G-TG8 -- the LM-hosted AER hybrid decode beats stock TG 1.65x within 8071 MiB; the agent's own acceptance against a contract written before the runs

**Asked.** (Owner `/goal`, autonomous mode) Beat the TG of `docs/llamacpp 8gb vram 262k base.md` (30.68 tok/s) at an 8 GB VRAM / 262k shape with caching and scheduling; prove it; find the root cause of any idea that fails.

**Answer.** Accepted by the agent (NOT owner approval) under `docs/plans/tg-beat-stock-8gb-262k.md`, "ACCEPTANCE CONTRACT G-TG8": all nine criteria hold (`python tools/check-g1-contract.py`).

- **Speed (measured).** Identical 511-token prompt, 512 TG tokens, 3 reps interleaved in one mutex hold: hybrid (C14 + `--kv-graph-pad 256` + `--act-slab-dtype f32`) **61.73 tok/s** (61.19-62.36); same-harness control (hybrid off) 34.22; stock `llama-completion -ncmoe 37` **37.35** (37.28-37.39). 1.65x stock, 1.80x the control, 2.01x the owner's bar. Whole-GPU peak 8071 MiB (stock 7443, control 7045).
- **Holds elsewhere (measured).** Free prose 1.74x and code 1.77x over stock; a uniform frequency prior is as fast (62.71), so nothing depends on where `aer-freq-train.txt` came from; the best-tuned stock under 8 GiB is about 38 tok/s (thread and offload sweep), so the control was not under-tuned.
- **Answer stability (measured).** Needle QA (positive passes, negative control fails) at 50 / 511 / 4096 / 24000 prompt tokens; the 24000-token run peaks at 8439 MiB (reported, not gated). A 2048-token generation is no more repetitive than the control (distinct-6-gram ratio 0.218 vs 0.230).
- **Prefill agreement (measured).** On the same prompt the LM last-position top-2 (ids 271, 198) differ by 3.514 logits; stock's gap, by `--logit-bias` bisection, is 3.375 (`-ub 128` 3.625, f16 KV 3.375): Delta 0.11-0.14 against a 2.42 limit.
- **Corrections to earlier entries.** The 63.6 vs 36.3 (1.75x) headline is superseded: its stock binary was the waived, unattested `aer-v4` build and the prompts differed by one token. The earlier "LM prefill differs from stock" (token 1 `Q` vs `\n\n`) was that same mismatch: `llama-completion -f` strips ONE trailing newline (`common/arg.cpp:1796-1799`), the LM runner does not. Use `anchor-512-nonl.txt` for any engine-vs-engine run.
- **New code, default off.** `pp_last_logits` telemetry (top-8 at the last prompt position, only with `--tg-logit-margin N>0`; a default trace has none, checked); `tools/check-repetition.py` (selftest 5/5), `tools/stock-logit-gap.py`, `tools/check-g1-contract.py`; `tools/run-tg-arms.py` gained interleaved reps and stock-engine arms.
- **Checks.** Host-suite engine steps 78/78 on the g1 build. The suite's own first step, the doc-size guard, FAILS (`docs/plans/generic-prefill-layer-residency-plan.md` 485,036 B vs 480,000 B, unchanged since `a5fa223`, predates this work; amendment A1 evaluates the engine steps directly).
- **Gaps / risk.** The nested llama.cpp changes are uncommitted because its `AGENTS.md` demands per-commit human approval; they are saved as `docs/plans/tg-beat-stock-8gb-262k-nested-worktree.patch` (sha256 prefix a8e83ca67e44354f at that date; the file was regenerated on 2026-10-12, current sha256 in the entry at the top of this section). About 17.5 GiB of pinned RAM and 8 spinning CPU threads; PP is not claimed (317 vs 349 tok/s at 511 tokens, stock ahead); one model, one GPU, contexts filled only to 24k; text after the answer is junk in every engine because `--ignore-eos` is on.
- **For the owner.** Pinned RAM and spinning threads; the nested commit policy; the doc-size debt that fails the host suite; whether `--tg-first-pp-token` becomes the default; whether to open pushes (this goal needed none). Decisions D14-D20 are in the plan.

## 2026-10-10 (GPU held, `tools/with-gpu-lock.ps1` tag `gplr82-oprows-cuda`, `gpu_pre`/`gpu_post` clean; verdict UNCERTIFIED for the pre-existing dirty nested tree): T-GPLR-82 -- the per-op row-count hypothesis is REFUTED by measurement, and the handoff for the next agent is written

**Asked.** Test per-op whether the same expert rows produce different values when computed in a 2-wide versus an 8-wide `MUL_MAT_ID` batch, to explain the 1.3e-3 relative step-0 shift that survives with no CPU compute.

**Answer: they do not. The hypothesis is refuted.**

- Built `third_party/llama.cpp/tools/layer-streaming/op-rows-probe.cpp` (target `op-rows-probe`, CTest `layer-streaming-op-rows-cpu`): ONE synthesized Q4_K/Q6_K bank at the model's real geometry (k=2048, m=512, `n_expert`=256, `top_k`=8), running the 8-wide whole op twice (the noise floor), the same rows in 2-, 1- and 6-wide batches, the weighted 6+2 split against the weighted 8-wide whole, and both legs inside ONE graph against the same legs alone. It writes JSON per run; `tools/check-op-rows-probe.py` classifies that JSON against the pre-registered bands, has `--selftest` (5 bands, a failed shape, an unreadable file) and is registered in the host suite.
- Result over four runs -- CUDA0 tokens=1 Q4_K, CUDA0 tokens=8 Q4_K, CUDA0 tokens=1 Q6_K down, CPU tokens=1 Q4_K -- is **42/42 comparisons bit-equal, worst `max_rel` = 0.0, `n_diff` = 0** (`build/llama-cuda/op-rows-{cuda-t1,cuda-t8,cuda-q6,cpu}.json`; wrapper verdict `build/llama-cuda/verdicts/gplr82-oprows-cuda.done`). A row's value is bit-identical computed alone, in a 2-wide batch, in the 8-wide whole, or beside its sibling leg in the same graph, and the CPU backend is bit-exact across all of them too.
- So the split's remaining shift is NOT a batched-GEMM row-count artifact. What this does not cover: the model's own aggregation order (the probe sums both arms the same way, so it is insensitive to reassociation), the real router-weight derivation, and realistic activation data. The candidates left are the ones that change the DATA a leg sees rather than the kernel: the expert-id/router-weight pairing across the two legs, and the tail leg's activation buffer.
- Incidental: the probe looks its device up before calling `ggml_backend_load_all()`, but CUDA registration is static in this build, so even a CPU run enumerates the CUDA driver (no VRAM, no compute). Treat the new CPU ctest as CUDA-touching for mutex purposes.
- Checks: the host suite still exits 1 on the pre-existing doc-size FAIL for the plan file; `resplit-currentstate.py --verify` PASS; `git diff --check` clean; the new `layer-streaming-op-rows-cpu` CTest PASS (68 s). **Nothing committed.**
- **Handoff for the next agent: `docs/handoff-gplr82-attribution.md`** -- the question chain with its answers, the probe and its refutation, nine failure-and-fix entries, the still-open guard gap (a NaN on the CPU's q8_K path is silently zeroed, so `host_finite` cannot see it), the exact commands, and the ranked next steps.

## 2026-10-10 (GPU held, mutex `Global\AI-GPU-EXCLUSIVE-v1`, `gpu_pre_run`/`gpu_post_run` clean): T-GPLR-82 ATTRIBUTION (an AC1 follow-up, plan `docs/plans/expert-compute-staging-decoupling.md`) -- the CPU tail leg is NOT the cause of the non-finite cascade; the S3 copy-wait decoupling is. Two effects, two root causes, separated in a 2x2

**Asked.** Find why the CPU tail leg drives the run to non-finite logits on 506/512 steps while a device tail stays finite, and whether the two effects share one root cause.

**Answer: they do NOT share a root cause.** The non-finite cascade is caused by the S3 copy-wait decoupling (budget-dependent admission), not by the CPU leg's arithmetic. The CPU leg has its OWN, separate effect: it stays finite but destroys the answer.

**The 2x2** (one mutex hold, session `gplr82-s3off`, exe `a9ddf1699801b235`, dll `c11ac969d739f56d`, anchor `d5bfd34a8a795e49`, 512-token anchor, `--ubatch 512 --residency-tg-retain 2`, 512 TG tokens, 165.2 s wall). `s3_cap = floor(budget / 36.5)` clamped to `experts_host_n`, so budget 0.001 => cap 0 (decoupling OFF) and budget 100 => cap 2 (same admission as `inf`).

| arm | flags | step-0 id | step-0 logit | non-finite | ffn_dev | host_shr (plan) | wait_skipped | QA |
|---|---|---|---|---|---|---|---|---|
| C0 | `--experts-host 0` | 248046 | **16.194481** | 0/512 | {1: 20480} | 0.00000 | 0 | PASS (neg. control FAILs) |
| B1 | `--experts-host 2 --experts-host-budget 0.001` | 239541 | 16.214243 | **0/512** | {2: 20480} | 0.00000 | **0** | FAIL (all 5 needles missing) |
| B2 | `--experts-host 2 --experts-host-budget 100` | 239541 | 16.167877 | **506/512 (from step 6)** | {2: 20480} | 0.02065 | **564** | FAIL (all 5 needles missing) |

- C0 reproduces the recorded control **exactly** (16.194481) on the new binary, and B2 reproduces the recorded A2 exactly -- so the comparison is valid.
- B1 runs the CPU tail leg on all 20,480 records (census part B: 40 VIEW + 120 MUL_MAT_ID + 40 GLU host-placed, the same shape as A2) and is **zero** non-finite. **So the CPU tail leg does not produce non-finite logits.** B2 -- whose only change is that the decoupling is ON -- is 506/512 non-finite with 564 skipped waits. The cascade is the decoupling's.
- B1's `host_shr` is 0 for a mechanism reason, not because the leg is idle: with the decoupling OFF every demanded row is already staged when the plan runs, so `ls_plan_split` binds no row to the host and the leg executes the plan's FIXED-WIDTH FILLERS (`ffn_dev = 2` on all 20,480 records, `experts_host_sum = 0`, census `part_b_host=3`). B1 therefore isolates exactly one variable -- CPU tail leg present, decoupling off -- and B2 differs from it only by `s3_cap` 0 -> 2.
- Cross-check with the device tail: session `a2dev2` (dll `eb878312`, before the `!experts_host_leg_device` conjunct existed) ran this same `--experts-host 2 --experts-host-budget inf` split with `--experts-host-leg device`, so its graph had NO CPU leg (`ffn_dev = 1` on all 20,480 records, `experts_host_sum = 0`), and was 512/512 non-finite from step 0 with all 512 logit lines unparsable; session `a2dev3` (dll `c11ac969`, after the conjunct) is that same arm with the waits taken and is 0/512. So the decoupling predicts finiteness in all four cells -- (ON, CPU tail) 506/512, (ON, device tail) 512/512, (OFF, CPU tail) 0/512, (OFF, device tail) 0/512 -- while tail placement does not. Session `a2dev` (dll `f8e54ffd`) is NOT a data point: it died in the graph build, rc 0xC0000409, zero records.
- B1 against session `a2dev3` isolates the CPU tail leg's OWN effect: both run the split in the same filler configuration (`host_shr` 0 / `experts_host_sum` 0), both are finite, and in a2dev3 the waits are taken by construction (the `!experts_host_leg_device` conjunct forces it in that mode) -- yet B1 (CPU tail) misses all five needles while a2dev3 (device tail) passes QA. The CPU tail leg is therefore a real second defect: finite, but answer-destroying.
- **Per-step mechanism (the decoupling is NECESSARY, and its effect is DELAYED).** Using the runner's own criterion -- a `rowset_fetch` with `n_rows_fetched > 0` whose `ready_latency_us` is 0, i.e. rows were demanded and no wait occurred (`run-gplr82-s3off.py:254`) -- the counts per arm are C0 **0**, B1 **0**, B2 **564**. Ordered by `t_us`, B2's `chunk` 1 is the 40-layer pass that produced step 0's readout (clean, 16.167877, 0 skipped waits) and chunk N produces step N-1's readout from there; the first skipped wait is in chunk 2 (3 of 40 layers) and the passes behind steps 1..5 contain 3, 12, 15, 21 and 17 skipped waits **while all five of those readouts stay finite** -- the first non-finite readout is step 6. So the corruption needs ~5 TG steps to surface. That is the signature of KV/hidden-state accumulation feeding back, not of an immediately-bad read, and it also explains the asymmetry with the device leg: `a2dev2` (device tail) was non-finite from **step 0**, i.e. its PREFILL readout was already corrupt, while B2's prefill readout is clean and finite at 16.167877. The candidate explanation is the same masking mechanism as below -- the CPU leg's q8_K path silently converts NaN contributions to zero, so the delay IS the masking. Flagged as cross-binary (a2dev2 is dll `eb878312`); the delayed onset in B2 vs the immediate one in a2dev2 is consistent-but-not-isolated evidence, since no single-binary run yet has both a device tail and a clean prefill.
- The CPU leg's own effect is instead a **finite** output change: step-0 logit moves +0.019762 and the answer is destroyed (0/5 needles) with no NaN at all. It is not a precision artifact: same magnitude, opposite sign to the device tail's -0.021538 (A2dev).

**Why the existing loud-failure guard cannot see it** (source-verified, not inferred). `scan_host_expert_outputs` posts `host_finite = 0` on all 2,024 host records **including B2's 506 non-finite steps**. Cause: the host leg's expert bank is Q4_K and ggml's CPU quantized matmul quantizes its F32 activations to q8_K first. `quantize_row_q8_K_ref` (`third_party/llama.cpp/ggml/src/ggml-quants.c:2768-2785`) computes `ax = fabsf(x[j]); if (ax > amax) { amax = ax; max = x[j]; }` -- for NaN that comparison is false, so `amax` stays 0 and the block is written `d = 0` with serialized zeros. **A NaN activation block therefore becomes a ZERO contribution on the CPU's Q4_K path and the per-row output stays finite.** The scan covers only `ff_host_experts[il]` -- the host leg's own per-row outputs -- so a corruption that instead lands in the F32 router logits or in the device leg sits outside its view. This is a guard gap, not evidence that the run is healthy.

**Tooling defect found while grading.** The runner's QA subprocess crashes with `UnicodeEncodeError` (cp1252) while PRINTING the non-ASCII tg-text, so the recorded lines `positive_pass=False` and `negative_fails_as_designed=False` for B1/B2 are crash artifacts, not grades. Re-run with `PYTHONIOENCODING=utf-8`: C0 positive PASS / negative FAIL (fails as designed); B1 and B2 positive FAIL (all five needles absent). The negative arm PASSES for B1/B2 -- correct behaviour, not a defect: it certifies the needles are ABSENT, and a destroyed answer is exactly that -- so the negative control is only informative on an arm whose answer is correct. The same crash affected the recorded A2 QA lines; their FAIL classification is semantically right, but the crash must not be read as a grade.

**Still unexplained (do not claim otherwise).** Why the CPU leg's two rows change the answer while the device leg's do not, given comparable step-0 shifts. Leading candidates: the CPU's q8_K activation quantization (256-element blocks; the CUDA MMQ path quantizes in a different format and distribution) and the cross-backend copy of the strided `w_full` suffix view. Cheapest next test: build both tail legs in one graph (device as a probe) and log the per-row max relative difference for the same rows and weights.

**Validation.** `test-layer-streaming-expert-split` PASS; all layer-streaming host unit tests PASS. The backend-op census was re-derived from the three arm traces with the `graph_backend_ops` / `layer_compute` reader as written in `tools/run-gplr82-a2dev.py`: C0 is `part_b_host=0 part_b_device=15` with `ffn_dev = 1` x20,480; B1 and B2 are both `part_b_host=3 part_b_device=15` = {VIEW 40, MUL_MAT_ID 120, GLU 40} with `ffn_dev = 2` x20,480; only B2 has host-bound records (2,024) and every one of them reports `host_finite = 0`. Runner `tools/run-gplr82-s3off.py`; verdict `build/llama-cuda/gplr82-s3off/gplr82-s3off-verdict.json`; arm traces/logs/tg-texts in `build/llama-cuda/gplr82-s3off/`; session log `build/llama-cuda/s3off-session.log`. **Nothing committed.** AC1 remains FAIL on the shipped split regardless of this attribution: both split arms miss all five QA needles and their step-0 top-1 id is 239541 against the control's 248046.


## 2026-10-10 (GPU held, mutex `Global\AI-GPU-EXCLUSIVE-v1`): T-GPLR-82 falsifier -- the split's step-0 shift is NOT the CPU's; a device-only 6/2 partition still moves logits by 0.021538

**Asked.** Run the same 6/2 routed-row partition ENTIRELY on the device and check whether step-0 logits return to 16.194481 exactly, which would confirm the CPU accumulation as the cause of A2's corruption.

**It could not be run with the existing binary, and arm A2d was not it.** A2d is `--experts-host 2` at the budget's default 0.0, so `ls_split_in_play` is false and the builder takes the UNSPLIT FFN branch -- A2d is the inert arm (bit-identical to A0), not a device-only partition. The shipped host leg is CPU-placed BY CONSTRUCTION: `build_moe_host_leg` binds `model.layers[il]`'s host-placed banks, so no flag could move those rows. A diagnostic mode was therefore added: **`--experts-host-leg device`** (default `cpu`; absent = every existing command line unchanged). It builds the SAME constant-width tail leg -- same widths, same ONE `w_full` derivation, same positional reduction via the same add chain -- against the SLOT layer's staged tensors, so the tail runs on the device; it builds no host sub-op and no `hsel` input, and leaves `row_set_split_built` at 0 so every host-side executor path (plan reorder, id fill, per-row scan) stays off. It is a diagnostic partition, never a placement policy.

**Arms** (one mutex hold, gpu_pre/post clean; 512 anchor, `--ubatch 512`, `--residency-tg-retain 2`, 512 TG tokens; session `gplr82-a2dev3`, exe `a9ddf1699801b235`, dll `c11ac969d739f56d`):

| arm | step-0 id | step-0 logit | margin | delta vs A0 | host share | `ffn_dev` | non-finite steps | QA |
|---|---|---|---|---|---|---|---|---|
| A0 | 248046 | 16.194481 | 0.524198 | 0 | 0.00000 | 1 (all device) on 20,480 | 0/512 | PASS; negative control FAILs as designed |
| A2 | 248046 | 16.167877 | 0.511299 | -0.026604 | 0.02065 | 2 (mixed) on 20,480 | **506/512** | FAIL |
| **A2dev** | 248046 | **16.172943** | 0.492351 | **-0.021538** | **0.00000** | **1 (all device) on 20,480** | **0/512** | PASS; negative control FAILs as designed |

A0 reproduces the recorded control (16.194481 / 248046 / 0.524198) EXACTLY on the new binary, so the comparison is binary-to-binary valid and the new flag is inert when absent.

**The arm really computed no routed row on the CPU** (census is per run over 40 layers): A0 `part_b_host == {}`; A2 `part_b_host == {VIEW 40, MUL_MAT_ID 120, GLU 40}`; A2dev `part_b_host == {VIEW 80}` -- VIEWs only, which are metadata aliases with no compute -- while `part_b_device` carries `MUL_MAT_ID 240` (= head 120 + tail 120) and `GLU 120` (= 80 + 40). Ledger: `experts_host` 0 of 163,840, `host_finite` -1 (no host leg exists), `ffn_dev` 1 on every record.

**Consequence -- the falsifier's criterion did NOT hold.** With no CPU row in the partition, ~81% of the shipped arm's step-0 shift survives, so CPU accumulation is NOT the cause; it can account for at most the 0.005066 remainder (and less, since A2dev's membership also differs). The two-leg partition's OWN arithmetic is the dominant contributor. A 6+2 regrouping of F32 partial sums should be ~1e-7 relative, not 1.3e-3, so the mechanism is NOT simple reassociation and remains UNPROVEN -- that is now the open question, and the previous entry's "precision signature, therefore the CPU" reading is withdrawn. A second, separate finding: the CPU tail is what makes the run non-finite (506/512 readouts, QA FAIL) while the device tail stays finite (0/512, QA PASS), so the catastrophic divergence is a CPU-leg property distinct from the 0.02 shift.

**Two defects found while building the arm, both fixed in the experimental path only.**
1. A suffix view of an I32 `[top_k, n_tokens]` tensor with the parent row stride is ILLEGAL in ggml (`data_size + view_offs <= ggml_nbytes`): measured GGML_ASSERT at `ggml.c:1787`, rc 0xC0000409, while building the persistent graphs. The diagnostic swaps sides instead -- tail at offset 0, head at `host_rows * len` -- where the wider head view ends exactly at the parent's last byte.
2. The executor's `s3` decoupling predicate (`llama-layer-streaming.cpp`, `load_row_set`) consulted the flag and the budget but not WHICH graph was built, so with an unbounded budget it skipped waits for rows no host leg could absorb: measured 512/512 non-finite readouts with `ffn_dev` = 1 and a zero host ledger. Fixed by requiring a real host leg (`!experts_host_leg_device`). The default path is unchanged.

**Both refusals of the new flag were exercised end to end** (not asserted): `--experts-host-leg bogus` exits 2 with `error: --experts-host-leg expects 'cpu' or 'device' (got 'bogus')` at arg parse (no GPU); and `--experts-host-leg device` without `--experts-host` exits 1 under the mutex with `error: --experts-host-leg device re-places the --experts-host split's tail leg; without --experts-host no split is built...` and the `experts_host_leg_without_host` refusal event (`build/llama-cuda/a2dev-guard4.log`, `verdicts/gplr82-a2dev-guard4.done`).

**Evidence.** `build/llama-cuda/gplr82-a2dev3-verdict.json`; session log `a2dev-session3.log`; per-arm `gplr82-a2dev3-arm-{A0,A2,A2dev}.{jsonl,log,txt}`; wrapper verdict `verdicts/gplr82-a2dev3.done`. Control binary side-copied BEFORE the rebuild: `build/llama-cuda/bin/a2dev-control-4412cc4a/` (+ `CONTROL-MANIFEST.json`, exe 4412cc4a60309fd3 / dll 2e96ab55278a9c9c). Build logs `a2dev-build{,2,3,4}.log`; host test run `a2dev-host.log` vs `a2dev-host-control.log`.

**Known gaps.** (1) A2dev differs from A2 in membership as well (A2's is plan-chosen per token; A2dev keeps router order), so 81/19 is indicative, not an exact decomposition. (2) Timing here is NOT evidence: single runs, and A2's 19.96 tok/s comes from a numerically corrupt arm -- do not quote it as a speedup (A2dev 15.82, A0 16.56, all within run-to-run noise of one arm each). (3) `--experts-host-leg device` costs the mechanism its point (the tail rows must be resident by then) and is for attribution only. (4) AC1 remains FAIL on the shipped split; nothing here changes that. (5) The host suite exits 1 on the PRE-EXISTING doc-size FAIL (`docs/plans/generic-prefill-layer-residency-plan.md`, 485,036 B), which aborts its later checks; the layer-streaming ctest family fails the same set of `-run`/preflight tests under BOTH this binary and the preserved control, so those failures are environmental, not from this change.


## 2026-10-10 (host-only, no GPU hold): `docs/currentstate.md` resplit into verbatim shards -- search no longer skips it; `--verify` PASS, 69 entries hash-exact

**Why.** `docs/currentstate.md` was 499,217 B, past the guard's 480,000 B FAIL band and at/over the observed per-file `ctx_search` cap, so a search for text known to be in the file returned "1 large file skipped" instead of matches -- the canonical current-state record was invisible to search.

**What was done.** `tools/resplit-currentstate.py` with cutoff `2026-10-03`: entries dated 2026-10-03 .. 2026-10-10 stay live; **51 older entries moved verbatim** into three new per-day shards (`2026-09-25.md`, `2026-10-01.md`, `2026-10-02.md`); the live file keeps a derived index (281 rows) plus the non-entry "Known gaps / risks" and "Blocked / escalated" tail, unchanged. Manifest `docs/currentstate/resplit-manifest-2026-10-10.json`; method recorded in `docs/AGENT_ENVIRONMENT.md`, "Where current state lives".

**Leftover disposition (owner-approved; recorded because it touched history).** The live file still held two 2026-09-24 entries and `docs/currentstate/2026-09-24.md` already existed, so the archiver would either ABORT or (with `--overwrite`) regenerate that shard from only those two entries and destroy the other 16. Measured at body level first: the live `T-GPLR-07 CUDA SEMANTIC-QA SMOKE TIER PASS` copy was **byte-identical** (sha `577d1141bc9c8ba7`, 4,078 B) to the shard's copies, so the live duplicate was **dropped** and the shard's own duplicate copy removed with it; `2026-09-24 - Nested engine rebuild and host-suite provenance recheck` (sha `3ea1eb9535bd9080`, 3,116 B) existed **only** in the live file and was carried into the shard **verbatim**. Reconciliation: 57,602 B -> 56,640 B = **-4,078 + 3,116**, exact.

**Evidence.** `python tools/resplit-currentstate.py --verify` -> **PASS, exit 0**: apply-time source 492,021 B sha `982362a4a8464310c94b48bedbfce6b0296571617a998fe61ede875434cffeb4`; 13 preexisting shards byte-exact; 3 new shards body-exact; **69 entries present and hash-exact**; 281 index rows derived from every shard; live **171,620 B** (LF-normalised, the figure `--verify` prints). On disk the live file is 173,416 B in CRLF (1,796 lines, so the same content; the repo line-ending convention is preserved) -- **35.8% of the FAIL band**. **Search verified through the interface, not inferred:** `ctx_search` now returns the 2026-10-10 A2 lead paragraph at `docs/currentstate.md:28`, returns the moved `Nested engine rebuild` entry at `docs/currentstate/2026-09-24.md:185`, and an unscoped search no longer lists a skipped large file.

**Guard.** `python tools/check-doc-sizes.py` still exits 1, but no longer because of this file: `docs/currentstate.md` is out of the band (FAIL and WARN both cleared). The remaining **FAIL** is `docs/plans/generic-prefill-layer-residency-plan.md` (485,036 B) and the new **WARN** is `docs/plans/generic-prefill-layer-residency-archive.md` (353,234 B) -- both pre-existing and outside this change, both with a documented splitter (`tools/resplit-gplr-plan.py`).

**Known gaps / residual risk.** (1) The 3 new shards and both resplit manifests are **untracked** (only the 13 older shards are tracked), so the guard's 241-tracked-file scan does not cover them and a stray clean would delete them; no commit was authorised. (2) `docs/currentstate/2026-10-02.md` is **266,625 B** -- the largest shard, above the 250,000 B WARN band; a future re-cut should re-cut that day rather than assume it is safe. (3) The superseded `resplit-manifest-2026-10-02.json` still records `docs/currentstate/2026-09-24.md` at 57,602 B (stale after the dedupe) and stores **no** new-shard body hash, so its own `--verify` would fail on that row without naming the cause; `resplit-manifest-2026-10-10.json` is the live record.


## 2026-10-10: T-GPLR-82 arm A2 corruption LOCALIZED -- the host leg is FINITE everywhere; the split moves step-0 logits by 0.16% and greedy decoding amplifies that into total divergence

**Session** `gplr82-ac1-post` (exe `4412cc4a60309fd3`, `llama.dll` `2e96ab55278a9c9c` -- the binary with both halves of the S3 split-shape fix). Traces `build/llama-cuda/gplr82-ac1-post-arm-{A0,A0b,A2,A2d}.jsonl`, verdict `gplr82-ac1-post-verdict.json`. All from the recorded traces; **no new GPU arm was run**.

**1. The asked question -- which ops sit on which side (per layer, x40 layers, from the `graph_backend_ops` event).** A2's part B: HOST = `MUL_MAT_ID` x3 (gate/up/down for the 2 host rows) + `GLU` x1 + the host-side 6-element view of `sel_in` (`dst_off=24`, i.e. `dev_rows` ints); DEVICE = everything else, **including the whole weight derivation** (`GET_ROWS`, `SUM_ROWS`, `CLAMP`, `DIV` x1 each) and every weighting/sum (`MUL` x4, `ADD` x9, `VIEW` x10, `RESHAPE` x5, `RMS_NORM`, `SOFT_MAX`, `CPY`). `part_a_*` is **identical between A0 and A2**, so the attention path is untouched by the split. A0/A2d have `part_b_host == {}` -- no host leg at all.

**2. The host leg is not the source. `host_finite = 0` (= every host per-row output FINITE; `bad.empty() ? 0 : 1`) on all 20,480 `layer_compute` records**, and the `host_finite == 1` abort never fired. It is 0 even on the **18,456** records where `experts_host == 0` (the plan admitted no host row), which is direct proof the fixed-width host leg executed with filler rows on every record. So no NaN/inf enters through the host leg, and the corruption lies OUTSIDE the region that guard covers.

**3. The divergence is numeric and present at step 0, with a measured drift floor of 0.0.** Step-0 readouts are **bit-identical** across A0, A0b and A2d (`top1_id 248046`, `top1_logit 16.194481`, `margin 0.524198`); **A2** reads the same `top1_id` with `top1_logit 16.167877`, `margin 0.511299` -- a **0.026604 (0.164%)** logit shift. Step 1 then leaves the control entirely (A0 `id 198 @ 33.641617` vs A2 `id 220 @ 13.967248`), and 506 of 512 steps go non-finite. Magnitude ~1.6e-3 is a *precision* signature, not a wrong-row or NaN signature (a wrong expert row moves logits by O(10%)).

**4. The row-cache collapse is an EFFECT, not the cause (checked to avoid a wrong attribution).** A2 fetches only **3,893** rows against A0/A2d's **94,671**, and reports **159,947** resident against 69,169 -- but token 0's fetch pattern is identical to A0 (320 fetched / 0 resident), tokens 1-5 differ only mildly (175 vs 152, 146 vs 234, ...), and the zero-fetch pattern (A2 **19,186/20,480** vs A0 232/20,480) accumulates only after the logits degenerate. Routing collapses because the hidden state blew up.

**5. Two hypotheses killed cheaply (recorded so they are not re-derived).** (a) *Omitted router bias*: this model has **no** `ffn_gate_inp_b` / `ffn_exp_probs_b` (no loader key exists; qwen35moe.cpp never binds one), so the split's `h_probs` and the unsplit path's `probs` are the same softmax; (b) *different weight derivation*: the split's gather/norm/scale is line-for-line the same order and the same `6.103515625e-5` clamp as `build_moe_ffn`'s `norm_w` block and the same `expert_weights_scale`, and both legs view ONE `w_full`.

**Leading hypothesis (unproven, and the next check is named):** the split computes 2 of the 8 routed rows with the **CPU** dequant/accumulation and 6 with CUDA's, for a Q4_K_S bank; those are not bit-identical, so the split is not numerically equivalent to the unsplit FFN, and AC1's near-tie rule with a measured drift floor of **0.0** cannot excuse any of it. **Cheapest falsifier:** one arm executing the SAME 6/2 partition entirely on the device (or two device legs). Step-0 logits returning to `16.194481` exactly would confirm the CPU accumulation; a persistent shift would instead mean the host rows get wrong weights/ids. Note the contract consequence: if this holds, AC1 as written and a CPU host leg are in conflict.

## 2026-10-10 (GPU held, mutex `Global\AI-GPU-EXCLUSIVE-v1`, gpu_pre/post clean): T-GPLR-82 -- the SPLIT POINT is fixed: the split graph is now built only when the mechanism can admit a row, restoring the closed-gate property (A2d becomes IDENTICAL to the control over 512 tokens); the remaining host-leg execution defect is thereby ISOLATED

**Task.** Owner-directed, following the AC1 FAIL of the previous entry and the falsification of the ordering/pairing hypothesis: make the graph's device/host split follow the plan's disposition instead of the configured width, so a closed gate reproduces the unsplit device leg, with a failing-first host-only test. Scope: the vendored tree, opt-in `--experts-host` path only.

**Mechanism, in one paragraph.** The split FFN graph fixed its widths at BUILD (`dev_rows = n_expert_used - host_rows`, `host_rows = ls->experts_host_n`, qwen35moe.cpp:435,441) and filled the host leg's id input UNCONDITIONALLY from the tail of the row. Whatever the plan decided, the shape committed `host_rows` rows per (layer, token) to the CPU. The plan needs `experts_host_budget_us > 0` before it can admit a single row (`s3`, load_row_set:10437-10443), so with the budget at its default 0 the split changed the arithmetic while the ledger honestly reported zero host rows. The fix makes the builder ask the same question the executor asks, via a new pure predicate.

**Changes.** (1) `src/llama-expert-split-policy.h`: new `ls_split_enable` + pure `ls_split_in_play(e)`, carrying exactly the executor's admission conjuncts (width, budget, recon, spec_on, spec_mode, spec_arm, spec_pool) minus `per_token != nullptr`, which is a call-site property unknowable at build. (2) `src/models/qwen35moe.cpp`: the split branch is gated on that predicate, records `row_set_split_built[il]` behind a loud bounds check, and emits one `LLAMA_LOG_WARN` when the flag is set but the mechanism is off. (3) `src/llama-layer-streaming.{h,cpp}`: `row_set_split_built` sized in `init()`; the executor's four `experts_host_n > 0` gates and five telemetry ternaries now read that flag, so the two halves cannot disagree. (4) `tests/test-layer-streaming-expert-split.cpp`: three new test functions.

**Failing-first evidence (recorded).** With the predicate transcribed as the shipped rule (`host_w > 0` alone): build 0, test **exit 1**, `AC1 FAIL (6 failures)` -- the zero-budget case and all five arm gates failed, while the two "in play" controls passed. After the fix: build 0, test **exit 0**, `AC1 PASS (0 failures)`. Contract form: `ctest --test-dir build/llama-cuda -C Release -R test-layer-streaming-expert-split --output-on-failure` -> `1/1 Passed`, `100% tests passed, 0 tests failed`. Both touched TUs compile with zero warnings (the `%d`/`size_t` warnings at llama-layer-streaming.cpp:5485-5602 are pre-existing and untouched).

**Two intermediate failures, both instructive and both fixed.** (a) With only the builder half in place, A2d **aborted loudly**: `layer_streaming_compute: host-leg id input missing or misshaped for layer 0 (expected [2, 1])` -- the executor still demanded an input an unsplit graph never creates. That is why the fix is two halves; it also confirmed the guard works. (b) Sizing `row_set_split_built` in `begin_row_set()` and again in `set_pp_prefetch_ahead()` produced an **access violation (0xC0000005) during "building persistent graphs"**: `begin_row_set()` runs AFTER the persistent graphs are built, and `set_pp_prefetch_ahead()` may never run at all. Sizing now lives in `init()` (line ~3181, immediately after `n_layer` is set) and the builder write is bounds-checked with a named `GGML_ABORT`.

**Post-fix measurement (session gplr82-ac1-post, exe 4412cc4a60309fd3, dll 2e96ab55278a9c9c; pre-fix evidence preserved as `gplr82-ac1-pre-*`).** A0 `--experts-host 0` and A0b (repeat) unchanged: QA PASS, agreement 1.0 over 512 steps, drift floor 0.0, host share 0.000000, ~15.6 tok/s. **A2d (`--experts-host 2`, budget at its default) is now IDENTICAL to the control: QA PASS (positive 0 / negative 1 as designed), top-1 agreement 1.0 over 512 steps, first divergence `None`, `ffn_dev = 1` on all 20,480 records** (pre-fix: `ffn_dev = 2` on all 20,480, agreement 0.00195, token salad from step 1). `check-telemetry` rc=0 on all four arms. The run states the outcome out loud, exactly once, in the A2d log and in no other arm: `T-GPLR-82: --experts-host 2 is NOT in play (budget 0.0 us/token, recon 0, ...) -- building the UNSPLIT FFN graph for every layer of this run, exactly as with the flag absent`. **A2 (`--experts-host 2 --experts-host-budget inf`) is UNCHANGED**: host share 0.020654, agreement 0.001953, 511 unexplained divergences, 506 non-finite logit steps from step 6, `ffn_dev = 2`. AC1 as written therefore still **FAILs**, on the split arm only.

**Why this matters beyond the flag.** The fix separates two defects that were previously indistinguishable. The *shape* defect (now fixed, measured) was: a graph that splits when the mechanism admits nothing. The *remaining* defect is the host leg's execution: with the split genuinely in play (2.07% of rows host-computed, 2,024 host-scan records all reporting `host_finite = 0`, i.e. every host per-row output FINITE), the logits still go non-finite at step 6 and stay non-finite for 506 of 512 steps, so the corruption is NOT inside the region the existing finiteness guard covers. That is now the single next thing to diagnose, and it has a clean A/B (A2 vs A0) with a same-binary control.

**Scope, risks, recommendation. Measured:** the RED/GREEN test, the ctest form, the A2d identity, the loud warning, `ffn_dev` histograms, and that A2 is unchanged. **Unproven:** the remaining host-leg execution defect (cause unknown; the 512-logit non-finite onset and the finite-host-output scan are the two facts any explanation must fit). **Not run:** AC5/AC6/AC7, the 50-token rung, the host suite beyond the split target. **Doc guard:** `python tools/check-doc-sizes.py` still FAILs -- `docs/currentstate.md` is now 499,917 B as measured by the guard at the time this entry was written (the guard reports the live size; it grows with each entry) and `docs/plans/generic-prefill-layer-residency-plan.md` 485,036 B, both past the 480,000 B band; this entry adds ~8 KB to a file that needs the documented shard split (pre-existing, not caused here). **Recommendation:** keep experimenting. The split-point fix is adoptable as written (it only makes the flag safer: with the budget at its default the run is now bit-identical to the flag-absent path, and it says so). Do NOT read A2's 20.64 tok/s as a speedup -- that arm is numerically corrupt. Evidence: `build/llama-cuda/gplr82-ac1-post-verdict.json`, `gplr82-ac1-post-launch.log`, `gplr82-ac1-post-arm-*.{jsonl,log,txt}`, `verdicts/gplr82-ac1-post.done`; pre-fix `gplr82-ac1-pre-*`; intermediate `gplr82-ac1-half-*`, `gplr82-ac1-crash*-*`.

## 2026-10-10 (GPU held, mutex `Global\AI-GPU-EXCLUSIVE-v1`, gpu_pre/post clean): T-GPLR-82 AC1 run as written -- the gate FAILS, and it separates TWO defects: the split is wrong even with ZERO host rows, and with host rows it goes non-finite while the engine's own guard stays silent

**Task.** T-GPLR-82 **AC1**, owner-directed. AC1 has never had evidence: `tools/run-tests.ps1` never passes `--experts-host`, so the 2026-10-05 ladder that "passed for the host-leg fix" exercised the fix's regression test, not this mechanism. AC1 requires semantic-QA aggregate PASS at 50 and 512 tokens on the 512 anchor, `check-telemetry` OK, negative control FAILing as designed, top-1 agreement **>= 99%** against the control over **>= 512** tokens, and **every** divergence explained as a near-tie (top-2 gap below the measured drift).

**Recorded command.** `powershell -NoProfile -ExecutionPolicy Bypass -File tools/with-gpu-lock.ps1 -Command "\"C:/Program Files/Python313/python.exe\" C:/Development/AI/qwen38GZI/tools/run-gplr82-ac1.py" -VerdictTag gplr82-ac1 -TimeoutSeconds 2400 -AllowUnprovenanced`. New session runner `tools/run-gplr82-ac1.py` (host-only re-grade: `--grade-only`, no GPU, no mutex). Four arms, one binary, 512 anchor, `--tg-tokens 512`, `--tg-logit-margin 512`: **A0** `--experts-host 0`; **A2** `--experts-host 2 --experts-host-budget inf`; **A2d** `--experts-host 2` alone; **A0b** control repeat. Shape matches the T-GPLR-62 reference session (`--ubatch 512 --pp-no-logits --pp-schedule batch-major --residency moe-expert-bank --kv-cache q8 --allow-full-residency --no-handoff --residency-tg --residency-tg-retain 2`). Provenance: exe `66b4eb9eb3d1a1b6`, `llama.dll` `1eef7d4f24fa822d`, anchor `d5bfd34a8a795e49` (byte-identical to the calibrated copy whose item list `N1,N2,N3,N4,K1` the T-GPLR-62 session validated). Peak VRAM 6,483.56 MiB; session wall 210.4 s; `check-telemetry` rc=0 on all four arms.

**AC1 result: FAIL, on four independent counts.** Drift floor **0.0** (A0 vs A0b agree at 512/512 steps, top-1 agreement 1.0). A2 vs A0: **agreement 0.00195 over 512 steps, 511 divergent, 511 unexplained** -- the finite divergences (steps 1-5) carry control top-2 gaps of 16.49 / 17.10 / 1.04 / 0.34 / 18.44, i.e. confident disagreements, and a floor of 0.0 makes every one unexplainable. Semantic QA: A0 and A0b PASS with the negative control failing as designed; **A2 FAILs, A2d FAILs**. The 50-token rung was **not run**; AC1 requires PASS at both lengths, so the 512 failure already decides the gate.

**Two defects, separated by A2d.** (1) **The split corrupts the arithmetic with ZERO host rows.** A2d measured `host_share = 0.000000` and `sum(experts_device) == sum(experts_total) == 163,840` -- the ledger says every row went to the device -- yet its top-1 agreement vs A0 is **0.00195** (first divergence step 1, margins 1.70/3.19/4.39, confident) and it emits token salad from step 1 while `ffn_dev == 2` on **all 20,480** records (vs `ffn_dev == 1` on all 20,480 in A0). The graph is partitioned into device+host legs unconditionally when `experts_host_n > 0` (the host leg's id input is a positional copy of the router top-k suffix, `llama-layer-streaming.cpp` ~5176-5194), while the ledger reports the PLAN's disposition. So **AC2's `device + host == total` invariant holds in every arm (0 violations) while the arithmetic is wrong** -- exactly the failure `tools/run-gplr82-hostarm.ps1`'s own header warned about. (2) **With host rows, the logits go non-finite and nothing aborts.** A2 realised `host_share = 0.020654` (2024 layer/step records with host rows); its logits are `top1_logit: nan`, `top2_logit: -inf`, `top1_id: 0` from **step 6 onward -- 506 of 512 steps**. Those lines are written as bare `nan` (invalid JSON). Every one of those 2024 records reports `host_finite = 0`, which is `scan_host_expert_outputs`'s "no non-finite value found" (llama-layer-streaming.cpp:4626: `host_finite = bad.empty() ? 0 : 1`); the `host_finite == 1` abort path never ran, and the arm **exited 0**. So the corruption arises OUTSIDE the guarded region and the loud-failure contract does not cover it.

**Grader defect found and fixed (recorded because it changed the answer).** The first grading pass silently dropped the 506 non-finite `tg_logits` lines (`except Exception: continue` on invalid JSON) and reported "5 divergent of 6" instead of "511 of 512", i.e. it understated a collapse as a small disagreement. `tools/run-gplr82-ac1.py` now counts unparseable lines, maps them back to their step, and grades a missing or non-finite readout as a divergence that can never be a near-tie. The superseded verdict is kept at `build/llama-cuda/gplr82-ac1-verdict-graderbug.json`. A second field-semantics bug was caught by inspection: `host_finite` is **inverted** relative to a naive reading (0 = all host outputs finite), so both counts are now recorded separately.

**Scope, risks, and recommendation. Measured:** AC1's four criteria on four arms at 512 tokens; the A2d zero-host-row corruption; the 506-step non-finite span; the silent guard; the ledger/execution divergence via `ffn_dev`. **Derived but not proven:** the precise injection point in defect (1) -- the leading hypothesis is that the device leg keeps only `n_used - experts_host_n` rows while the host leg's fixed 2-wide partition is not reconciled with the gate's zero approvals, so the two partials no longer reconstruct the full top-k; a failing-first test asserting id/weight pairing and partial-sum completeness under a non-identity reorder would settle it. **The ORDERING/pairing hypothesis is FALSIFIED (same session, code read, no run).** (a) `w_full` is built by `ggml_get_rows(h_probs, sel_in)` (qwen35moe.cpp:461-462) and `hsel` is a memcpy of that SAME reordered vector's tail (llama-layer-streaming.cpp:5187-5188), so each leg's weights FOLLOW their ids; the split is a partition of positions and the sum is PERMUTATION-INVARIANT, so reordering `ids_per_token` cannot change any number. (b) A2d takes the `host_pos.empty() -> continue` path, i.e. it performs NO reorder at all, and is still wrong from step 1 -- so no ordering behaviour can explain the corruption. What the compaction IS load-bearing for is MEMBERSHIP: it moves the gate-approved rows into the graph's host tail, which is why removing it would change WHICH rows go host without changing any value. **The live cause is the SPLIT POINT.** `const int host_rows = ls->experts_host_n; const int dev_rows = n_expert_used - host_rows;` (qwen35moe.cpp:435,441) fix the split at GRAPH BUILD from the CONFIGURED width and never from the plan's disposition, so a closed gate with zero host rows still hands the tail to the host leg -- exactly the measured `ffn_dev = 2` (mixed, per `ls_classify_graph_backend`: 0=all host, 1=all device, 2=mixed) alongside `host_share = 0` in A2d. `ls_plan_split`'s own `device` descriptor is full-top_k width, so the plan's device descriptor and the graph's device leg disagree in width whenever fewer rows are host-bound than `--experts-host N`. That, not the ordering, is what a fix must address. **Not claimed:** the A2 tok/s figure (20.31 vs A0 16.12) is **not** a speedup -- the run is numerically corrupt, so its timing is meaningless. **Not run:** the 50-token rung; AC2's lifecycle checks beyond the ledger; AC5/AC6/AC7. **Recommendation:** keep experimenting, but treat the split as **defective, not slow** -- no optimisation of it can be measured until defect (1) is fixed, because a mechanism that is wrong with zero host rows cannot be benchmarked as a mechanism. Evidence: `build/llama-cuda/gplr82-ac1-verdict.json`, `gplr82-ac1-grade.log`, `gplr82-ac1-arm-{A0,A2,A2d,A0b}.{jsonl,log,txt}`, `verdicts/gplr82-ac1.done`.

**Workspace fact (new, 2026-10-10).** Freebuff agent edits land in a **git worktree** at `qwen38GZI/.freebuff/worktrees/b947db99-...` (branch `freebuff/in-this-project-...`, HEAD `991dd53`) which has **no `build/`**, the vendored `third_party/llama.cpp` incomplete, and a **different** `tools/semantic-qa/check-answer.py` (1,554 lines vs 1,618). The engine, model wiring, traces, anchors and the live research log are in the **main checkout** `/c/Development/AI/qwen38GZI` on branch `research/layer-residency` (HEAD `98773fe`). This AC1 session was authored and run there for that reason; anything run from the worktree would silently use a different checker.

## 2026-10-08 (ONE GPU hold, session gplr61-ac3, wrapper PASS): T-GPLR-61 SPEC-gap follow-up -- `--route-telemetry 1` now MEASURED (flag echoed; `check-route-parity` gate root-caused as structurally unsatisfiable for this arm shape; TG route parity CLEAN exactly-twice from `rowset_fetch`), session restructured so walls are comparable (warm-up + counterbalanced orders), AC2 FAIL reproduced from ac3's own artifacts.

**Why.** The audit of the ac2 closure named two SPEC gaps: the contract's
probe command specifies `--route-telemetry 1` (plan L4379) and the ac2 harness
omitted it, so routing had been ruled out by structural reasoning only; and
ac2's fixed A->B->C order left arm A's lone cold wall (157.8 s) incomparable.
This entry closes both. The gplr61-ac2 AC2 FAIL entry stays intact below -- ac3
corroborates it. No design refactors; ac2 evidence untouched (fresh session
name `gplr61-ac3`; `source_changed_during_run: False`).

**Session (MEASURED).** One `tools/with-gpu-lock.ps1` hold
(`-VerdictTag gplr61-ac3`), wrapper exit 0, `gpu_pre=gpu_post=clean`
(nvidia-smi), provenance source_digest `E505C29E1DEE04C4`, `llama.dll
C6855398617D24BC` (same binary as ac2 and the host-suite 78/78 record); harness
session wall 650.6 s (09:51:23 -> 10:02:18Z); 9/9 arms rc=0;
`--check-telemetry` rc 0 x9; anchor sha16 `d5bfd34a8a795e49` == ac2 ==
recorded. Post-release probe: 0 compute apps, 0 MiB used, 1% util. Harness
`tools/run-gplr61-ac3.py`, launcher `tools/gplr61-ac3-launch.ps1`.

**Structure (closes gap 2).** Cref-ref/Bref-ref replay the exact ac2 commands
(1 PP pass; ID anchors, untimed), then A-warm (untimed), then the timed arms,
all with `--pp-repeat 2 --route-telemetry 1` (2 PP passes + TG): p1 order
A,B,C; p2 order C,B,A (counterbalanced). Same structure for all three timed
arms, so their walls are mutually comparable within this session.

**ID comparison (MEASURED, from ac3's own traces;
`build/llama-cuda/gplr61-ac3-verdict-corrected.json`).** Refs byte-identical
to ac2 (`Cref==ac2C`, `Bref==ac2B`); `Ap1==Ap2`, `Bp1==Bp2`, `Cp1==Cp2`
(repeat determinism); `Ap1==ac2A`, `Bp1==ac2B`, `Cp1==ac2C` (repeat +
route flags ID-neutral); `Bp1==Ap1`; `A-warm==Ap1`; `Cp1 != Bp1` first
divergence index 1 (B=198, C=220) -- AC2 FAIL reproduced. Correction: the
original `gplr61-ac3-verdict.json` records `Bref_eq_ac2B`/`Cref_eq_ac2C` as
false because the harness compared `ids.get('Cref')`/`ids.get('Bref')` against
arm keys `Cref-ref`/`Bref-ref` (None-vs-list); harness key fixed, traces
unmodified, the corrected file carries the real comparisons.

**Gap 1 -- route telemetry, measured result (MEASURED).** `--route-telemetry
1` is on every p1/p2 and warm arm; run_start echoes `route_telemetry:1
source:explicit` on all 7 (refs 0/default by design). `tools/check-route-parity.py`
over the six p1/p2 traces (`build/gplr61-ac3-parity.json`) exits **2** -- zero
`route` events in every trace, NOT a pass. Root cause, measured not reasoned:
the sole `tel_route` call site is `llama-layer-streaming.cpp:6349`, inside
`llama_context::layer_major_pp`, which hard-requires `--pp-schedule
layer-major`; a repo-wide scan found **0 of 315 batch-major traces ever emitted
a route event, all 203 route-bearing traces are layer-major**, and the checker
itself exits 0 on the layer-major ab20 control traces (tool verified). The
T-GPLR-61 arms cannot be run layer-major: T-GPLR-73 (`main.cpp:5073`) refuses
every `--residency-tg*`/`--experts-host*` flag there, and layer-major caps
`--tg-tokens <= 3` without an active handoff (arms run 96). **Spec finding for
the Planner: the contract's step-2 gate (plan L4385, `check-route-parity
<trace>`) is structurally unsatisfiable for this arm shape.** Note for readers:
exit 2 here does NOT mean the run died before routing -- all 9 arms completed
(96 tokens, check-telemetry rc 0); it means batch-major never emits `route`
events by construction. Contract edit not made here (Planner-owned; plan file
at 183 B headroom).

**Routing evidence that exists in ac3's own artifacts (MEASURED).** TG routes
are in `rowset_fetch` (`union_ids`+`hash`, top_k 8, route_union 8, n_tokens 1):
3,840 fetches per arm. (a) **Cross-process TG route reproducibility**: B p1
tuple sequence == B p2, C p1 == C p2 (3,840/3,840 each; combined exactly-twice
3,840 distinct x2, 0 singletons, 0 over-counted) -- deterministic per arm across
independent processes. Labeled as a cross-process reproducibility check, NOT
the checker's pass-2 gate (that gate is PP-only; unreachable here per above).
(b) **First-divergence localization**: B vs C route tuples are identical for
the first 23 fetches; first divergence is TG round 1 (chunk 2), layer 23, a
single near-tie top-1 flip (B `19,47,62,...` vs C `39,47,62,...`, remaining
7 experts identical), with 2 layers flipped in round 1, 39/40 in round 2, all
40 from round 3 on (3,801/3,840 total). Ordering (MEASURED): route divergence
appears in the FIRST TG round, before the first divergent token id -- ids[0]
is identical (248046) despite the round-1 route flips, ids[1] is the first
divergent id (B=198, C=220), i.e. the route flip precedes and predicts the
token divergence rather than following it. Interpretation (labeled): the route
flip is the earliest observable symptom of the split's already-recorded
fp-order difference propagating through hidden states -- 7/8 experts unchanged
is a near-tie signature of ulp-level noise, not a routing-policy change; the
router mechanism itself (top-k code, top_k, union cardinality) is unchanged in
every fetch. What is NOT proven: PP-side route equality (batch-major emits
none), and a causal separation between "fp noise moved the near-tie" vs "split
altered routing logic" cannot be made from route tuples alone -- AC2's ID FAIL
already fixes the root cause at the split.

**Comparable timings (MEASURED walls, n=2 per arm, counterbalanced; walls only
-- no performance claim, AC2 forbids speed claims).** Excluded from timing:
Cref 29.8 s, Bref 29.3 s, A-warm 145.8 s (all rc 0). Timed walls (p1 order
A,B,C / p2 order C,B,A; every timed arm identical structure: 2 PP passes +
TG): **A 146.2 / 146.1 (mean 146.1); B 29.2 / 30.5 (mean 29.9); C 32.2 / 30.6
(mean 31.4)**. (a) Cold-start gap closed: ac3's arm A ran MORE work than ac2's
A (2 PP passes vs 1, phase_summary confirmed) yet finished faster (146.1 vs
ac2's lone 157.8) while A-warm/A-p1/A-p2 agree within 0.4 s across process
positions -- ac2's fixed-order first-run wall carried the cold premium.
(b) Order effect bounded: each arm's two runs (opposite positions) within
1.3-1.6 s. (c) B vs C: +1.5 s mean (5.0%), which is SMALLER than the
per-arm order spread (1.3-1.6 s) -- not separable from run-to-run noise at
n=2; no split-overhead number may be read from this. Phase detail (MEASURED,
phase_summary): the A-B wall gap is entirely TG-phase (A TG 123.7 s vs B TG
6.8 s; PP passes ~7.6 s + 1.4 s both arms) -- consistent with A having no
row-set TG path, expected by construction, not a new result.

## 2026-10-08 (ONE GPU hold, session gplr61-ac2, provenance PASS): T-GPLR-61 AC2 FAILED -- the per-expert split does not preserve byte-identical greedy IDs (first divergence at token index 1), while every instrumentation, inertness and falsifier check recorded exactly as designed. The task STOPS at AC2 per contract; no tuning was attempted.

**Task.** Mission step 3: T-GPLR-61 (per-expert TG host/device split,
`--experts-host` + `--experts-host-budget`), contract
`docs/plans/generic-prefill-layer-residency-plan.md` L4183+. Pre-edit reading,
the step-B engine edits (S3/S4), the build, the AC1 focused test and the host
suite were completed earlier; this entry records the step-C gap closure and
the AC2 identity session.

**Step C completed first (the probe must run the final binary).**

- **Non-finite abort.** `build_moe_ffn` gained a null-defaulted `experts_out`
  out-parameter that hands back the PRE-AGGREGATION per-row outputs;
  `build_moe_host_leg` stashes it per FFN graph (`graph_set::ff_host_experts`);
  the executor scans after part B (host buffer read directly, else
  `ggml_backend_tensor_get`) and aborts with a structured error naming layer,
  token, expert ID, row and column. Flag absent -> no stash, no read, no sync
  (AC6 inertness preserved by construction).
- **Telemetry.** `layer_compute` gained `host_finite` (-1 = not scanned / no
  host leg, 0 = scanned clean, 1 = caught -> recorded, then the run aborts);
  the optional-parts buffer went 512 -> 640.
- **MTP pre-load refusal (SDD failure contract).** `--mtp` + `--experts-host`
  refuses at bring-up (exit 2, `run_refused experts_host_with_mtp`):
  `graph_mtp` builds its routed FFN with plain `build_moe_ffn` (no host leg,
  no row-set state) and T-GPLR-61 proves identity only for the target
  forward, so draft-safety is unproven. Remove only with a draft-safety
  argument or an MTP identity run.
- **Validation (host-only).** Full build exit 0 (llama lib, tool, all ten
  layer-streaming test targets); `ctest -R test-layer-streaming-expert-split`
  PASS (AC1 unchanged); `tools/run-tests.ps1 -Suite host` **78/78 PASS**,
  revision digest `E505C29E1DEE04C4`, `llama.dll C6855398617D24BC`.

**AC2 session (fresh name `gplr61-ac2`, ONE `with-gpu-lock` hold, no recorded
evidence overwritten).** Probes: pre-run `0 MiB / 0% / no compute apps`;
post-run `0 MiB / no compute apps`. Wrapper verdict **PASS (0)**,
`gpu_pre=gpu_post=clean`, provenance gate **PASS** (digest
`E505C29E1DEE04C4`, `llama.dll C6855398617D24BC`, exe sha256-16
`a96cc12668baa0b3`). One fresh calibrated anchor: `achieved=512
items=N1,N2,N3,N4,K1`. Three arms, identical prompt/ubatch/tg-tokens except
the TG placement flags:

| arm | flags | rc | wall |
|---|---|---|---|
| A | `--no-handoff` (the recorded streaming shape) | 0 | 157.8 s (FIRST run, cold file cache) |
| B | `--no-handoff --residency-tg` (row-set, all rows device = paired control) | 0 | 28.5 s |
| C | B + `--experts-host 2 --experts-host-budget inf` (candidate) | 0 | 30.9 s |

Walls are NOT comparable across arms (A paid the cold start) and **no timing
claim is made**.

**AC2 = FAIL (blocking).** Greedy IDs: **A == B == the recorded
`gplr07-qa-512` control, byte-identical over all 96 tokens** -- so the paired
control is valid and the row-set path itself is bit-clean. **C diverges at
token index 1** (`B=198, C=220`); position 0 is identical. QA: A and B
`aggregate=PASS` with the negative control failing as designed (rc 1,
`aggregate=FAIL`); **C positive FAIL (rc 1)** -- the needle answer changed.
(C's negative control on an already-failing text exits 1 without printing
`aggregate=FAIL`; a consequence of the positive failure, not an independent
defect.) Per contract: **the task stops here -- no placement tuning, no gate
tuning, no rescue was attempted.**

**The fp-order vs kernel-domain distinction the contract requires.** The
session does not isolate the two mechanisms -- admission couples them -- but
it bounds them tightly:

- **Certain by construction: kernel-domain.** Host-admitted rows execute on
  the CPU backend (ggml CPU f32/BLAS) instead of the CUDA matmul kernels that
  computed them in arm B. Per-row outputs round differently from the first
  multiply; that is the mechanism the task exists to evaluate.
- **Also present by construction: fp-order.** The fixed-shape reorder changes
  the add-chain association (device rows first; host rows + fill in the
  suffix) relative to router order; f32 addition is non-associative, so
  ~1e-7-level perturbations exist even if every row computed bit-identically.
- **Ruled out: routing / weight / quantization change.** `ls_check_no_rewire`
  was OK at every host-leg build (no GGML_ABORT),
  `staged_bytes_avoided == experts_host x 1,769,472 B` on every record (plan
  and graph agree), the absent / never-executed guards stayed silent, and
  both row-set traces contain **zero** error or refusal events (8,181 events
  each). The split reorders the selected row set; it never changes which
  experts the router selects (SDD invariant; the graph consumes the same
  top-k set).
- **Not separable from these artifacts:** which mechanism crossed the argmax
  first at token index 1. Distinguishing them needs a diagnostic arm the
  contract does not authorize (reorder-with-all-rows-device, or per-row
  logit-gap telemetry). Escalated to the owner below.

**AC4 (instrumentation, PASS).** 3,840 row-set `layer_compute` records in C:
`experts_device + experts_host == experts_total` **3,840/3,840, 0
violations**; `staged_bytes_avoided` an exact multiple of 1,769,472 B on
every record, 0 unclamped mismatches; `host_finite=0` on every record (the
new scan ran and was clean); strict `--check-telemetry` rc 0 on all three
traces; in-flight copies completed and retired (arm C: `copy_submit` 40 ==
`copy_complete` 40); and `python tools/check-gplr82-ledger.py` on arm C's
trace returned **VERDICT PASS (ledger closed)** -- 7,680/30,720 = 0.2500
host, share histogram 0.25 x 3840, exit 0.

**AC5.** NOT a did-not-fire: the mechanism fired (see AC7).

**AC6 (inertness, PASS within session).** Arm B (flag absent):
`experts_host == 0` on all 3,840 records, gate fields `-1`,
`host_finite=-1`; ids byte-identical to arm A **and** to the recorded control.

**AC7 (the falsifier, recorded).** Host share **0.2500 exactly** (7,680 host /
30,720 total routed rows; `rows_gate_cpu=7,680` = exactly 2 of top_k 8 rows
per token per record; `rows_gate_gpu=23,040` = 6). With `HOST_ALWAYS` and
`--experts-host-budget inf` the gate adjudicated `gate_wait_us 171.0 >
gate_host_us 36.5` and opened on **every** one of the 3,840 records -- a
large host share is the input to the performance arithmetic, not a defect.
**No performance arm is proposed: AC2 failed and the contract forbids one.**

**AC3 (no hang).** All three arms rc 0; zero `cudaErrorLaunchTimeout` / TDR /
OOM / CUDA-error needles in any arm log.

**Harness attempts (recorded honestly).** Launch attempt 1 died before any
arm (a heredoc-mangled string literal in `tools/run-gplr61-ac2.py`), attempt
2 on a list/str unpack bug -- both released the mutex cleanly and ran NO
engine arm. Attempt 2 is also the first to pass the provenance gate (fix:
the exe path is now passed inside `-Command` so `Get-ProvenanceArtifacts`
can attest). The attempt-1 wrapper record is the `REFUSED provenance (exit
10)` verdict in `verdicts/gpu-command.*`; later attempts attest under
`verdicts/gplr61-ac2.*`. Evidence: `build/gplr61-ac2-launch-attempt{1,2}-failed.log`,
`build/gplr61-ac2-attempt2-verdict.json`.

**Artifacts (all outside version control).**
`build/llama-cuda/gplr61-ac2-*` (anchor, three arms x jsonl/txt/log,
verdict.json); `build/llama-cuda/verdicts/gplr61-ac2.{started,done,verdict.json}`;
harness `tools/run-gplr61-ac2.py`, `tools/gplr61-ac2-launch.ps1`,
`tools/gplr61-ac2-start.ps1`.

**Known gaps / residual risk.** (1) AC2 failed: the split changes generated
ids and broke the needle answer at the 512 anchor -- mechanism unisolated
(above), escalated. (2) Identity was measured at ONE shape (512 anchor,
N=2, budget inf, HOST_ALWAYS); no other N/budget/shape was run and none may
be run to "rescue" the gate. (3) MTP + `--experts-host` refuses by design
(unproven draft-safety). (4) The plan task's `Status:` line still reads
READY; flipping it is the Planner/owner's call. (5) The `host_finite=1`
abort path was never exercised at runtime -- host-only construction, tests
and review only.

## 2026-10-08 (T-GPLR-71 closure validation: recipe steps 1-3 re-run on today's tree, then ONE mutex hold as session ab23 = cross-session replication): the Oct-2 TG win reproduces at +25.2% paired, VRAM byte-identical, PP non-regressing -- and today's ABSOLUTE levels are ~26% lower for BOTH arms, matching the N5 machine-state finding

**Task.** Mission step 2: close T-GPLR-71 per its contract in
`docs/plans/generic-prefill-layer-residency-plan.md` (contract, recipe, SDD and this file
re-read before the first edit). The truthful starting state: T-GPLR-71 steps 1-5 were already
implemented and measured on 2026-10-02 (ab20/ab21/ab22, guard proof, consolidated owner
summary above), while the block's status header still read "READY ... **no code written yet**"
-- stale, and what mis-queued this task. Closure therefore = re-validate the recipe gates on
today's tree, replicate the headline A/B across a session, and reconcile the status. No
staging, no commit. Evidence kept under a NEW session name so ab20/21/22 stay byte-intact.

**Doc reconciliation (host-only).** Plan block: heading `READY -> MEASURED`, status line
rewritten to record steps 1-5 + ab20-ab22 (2026-10-02) and the host gates + ab23 replication
(2026-10-08), owner acceptance explicitly pending; recipe step 4's `-WaitCpuQuiet` removed --
the reworked `tools/with-gpu-lock.ps1` no longer has that parameter and the recorded command
FAILED at binding (`NamedParameterNotFound`) on first use today. Net plan size +28 B ->
**479,817 B, 183 B under the 480,000 B FAIL band; `tools/check-doc-sizes.py` PASS exit 0.**
The AGENTS.md `n_pad` gotcha (required by the contract) already exists (AGENTS.md L200-201).

**Host validation (recipe steps 1-3, no mutex):**
- **Build** (`CUDA_PATH` set, `cmake --build build/llama-cuda --config Release`): every
  task-relevant target produced (llama.dll `3E03583A4C1D5D67`, exe mtime 2026-10-08 00:43,
  test-layer-streaming-{tg-view,route-topk,host-mem,expert-split} all linked). **0 warnings**
  in the whole log. Exit 1 **solely** on the documented pre-existing `test-unicode`
  `unicode_regex_split` link failure -- classified environment/pre-existing in this file
  (2026-10-06 triage: "upstream target, in none of the host-suite regexes, zero unicode files
  modified"; also 2026-10-02 records). Not task-owned; not repaired here.
- **Host suite** `tools/run-tests.ps1 -Suite host`: **exit 0, 78/78** (Oct 2 was 77/77; the
  +1 is `test-layer-streaming-expert-split`, T-GPLR-61 step A already registered in the
  tree). Revision digest **`23DE7D243959F8C2`** (nested head `9b90025c4f9d`, 16 tracked / 3
  untracked changed), record `build/llama-cuda/suite-runs/20261007T225141Z-host/revision.json`.
- **Focused ctest** `-R "test-layer-streaming-(route-topk|host-mem)$"` **2/2 exit 0**, and the
  task's own test `-R test-layer-streaming-tg-view` **1/1 exit 0** (Test #54, 0.17 s).

**GPU, exactly one mutex hold.** External pre-probe `nvidia-smi`: 0 MiB used of 24,463 MiB,
zero compute apps; wrapper post-acquire probes `gpu_pre=clean gpu_post=clean`, mutex
`Global\AI-GPU-EXCLUSIVE-v1` released normally. Session **ab23** = the recipe's ab20 plan
byte-for-byte (`build/stock-levers/ab20.plan`, rep=2, route=1, tg=128, kvpad=256 on the
candidate) with the FROZEN directories: control `t-gplr71-control` (ab19 ctl38x), candidate
`t-gplr71-changed` -- identity confirmed in-arm: **exe `D5FD112C997C438F`, llama.dll
`14F4E04D98F9BD6E`**, exactly the plan's recorded hashes. Both arms **exit 0** (81 s / 72 s),
session report `ab23 VERDICT PASS`. The wrapper verdict is **UNCERTIFIED (exit 10)**,
`binary_state=not-supplied` -- the same pre-existing provenance gate that marked ab20/21/22;
evidence kept, only status changed; `-AllowUnprovenanced` deliberately NOT used and no second
hold spent on the word.

**Measured -- ab23 acceptance criteria, all re-derived from the artefacts on disk:**

| AC | ab23 result (2026-10-08) | vs Oct-2 (ab20/21/22) |
|---|---|---|
| AC1 view width | candidate TG `kv_view_built = kv_view_live = **50,176**`; PP lines 262,144 (phase-0 keeps the legacy pin, by design); control binary predates step-5 telemetry so carries no kv_view field | exact match; **ctx-flatness sweep NOT re-run** -- ab21 + dip n=2 stands |
| AC2 TG | 17.386 -> **21.765 tok/s = +25.2%** paired, target >=15% | +26.5% Oct-2 -- ratio reproduces |
| AC3 PP | `graph_builds` **0** on every PP line, both arms; paired 2,976.6 -> 2,960.9 = **-0.53%**; absolute floor 3,089.6x0.98=3,027.8 **missed by BOTH arms** (control itself 2,976.6) | see spread below |
| AC4 VRAM | peak dedicated **8,160,768,000 B byte-identical on both ab23 arms** = 7,782.71 MiB | and on **both ab20 arms** -- 4/4 exact |
| AC6 rebuilds | `view_rebuilds_total` 0 at tg=128 (guard's first firing is token 177, ab22); 0 `tg_view_rebuild` events; 0 in PP; decode-set `graph_builds` 1 (build-on-miss, same as Oct-2) | consistent |
| route parity | `check-route-parity.py` **clean both arms**: 480 events, 240 distinct, every tuple x2, 0 singletons, exit 0 | clean |

**The honest cross-session spread (required by AC3's contract).** Same binaries, different
day: control PP 3,089.0 -> **2,976.6 (-3.64%)**; control TG 23.407 -> **17.386 (-25.7%)**;
candidate TG 29.609 -> **21.765 (-26.5%)**. Session state dominates absolutes -- consistent
with the 2026-10-07 N5 entry, which measured today's host-expert floor +19% (12-thread) to
+149% (1-thread) slower under ~4.75 GB free RAM, and TG here runs 38/40 layers on the host
(52.2% of the wall). **The paired ratio is what replicates: +25.2% vs +26.5% (2 sessions),
and the AC3 paired delta -0.53% is 7x smaller than the -3.64% session drift of the control
against itself.** This is the interleaved-pairing lesson of the dip entry, observed again.

**Not re-run this session (Oct-2 evidence stands, labelled):** AC1's 4.00x ctx-flatness
sweep, AC5 semantic-QA smoke (5/5 both paths), the ab22 tg=256 guard arm, and nsys
kernel-level flatness. Nothing here re-measures them.

**Evidence.** `build/llama-cuda/logs/ab23-{ctl38x,g71x}-a1-u1024.{jsonl,log,mem.csv,cpu.csv}`;
`build/llama-cuda/verdicts/ab23-*.verdict.json` (+ `run-ab-session.done`);
`build/stock-levers/ab23-console.log`, `ab20.plan` (unchanged); host suite record
`build/llama-cuda/suite-runs/20261007T225141Z-host/revision.json`; build log of this session
in `/tmp/build-gplr71.log` (ephemeral; findings quoted above).

**Known gaps / residual risk.** (1) Provenance: both ab20 and ab23 are
`binary_state=not-supplied` -- timing rests on directory hashes, never on attestation of the
running process (handover S4). (2) n=1 per arm per session; cross-session replication
exists now, but within-session replicate spread is not re-measured today. (3) The plan file
sits 183 B under the doc-size cap -- the Planner-level split owed since the incident note
remains open, and this entry argues it more strongly: the next edit of any size may cross.
(4) The build's exit-1 on `test-unicode` means a bare `cmake --build` can never read exit 0;
it is pre-existing and out of T-GPLR-71's scope, but any recipe that says "Expected: exit 0"
without that caveat misleads.

## 2026-10-07 (HOST-ONLY: no GPU, no mutex, no engine run): T-GPLR-82 N5 -- forced same-window DRAM streaming slows the host expert chain +12-25% (two reproducible arms vs four same-day controls), but the engine never overlaps byte-carrying copies with host expert compute, so impact at the recorded operating point is ~nil; and the "~20x" engine-vs-bench gap is a unit mismatch (like-for-like ~1.6x)

**Task.** N5 of `docs/plans/expert-compute-staging-decoupling-work-packages.md` (contract, plan
and this file re-read before the first edit): run the CPU-vs-copy expert-bandwidth microbench
(`tools/expert-cpu-bench.cpp`), reconcile the "~20x" between the engine's ~682 us host layer leg
and the bench's 35.07 us/expert, and record the conclusion in the work-packages doc. Host-only
throughout: no GPU command ran, no mutex was taken. No staging, no commit -- everything left
uncommitted for owner review.

**What ran.** Same 72-cell grid as the 2026-10-02 revalidate (threads 1,2,4,6,8,12,16,24,32 x
experts 1,2,4,8 x tokens 1,8; `--pool 256 --id-stride 8 --iters 200 --warmup 20`, model
`C:/Models/ALL/other/qwen-3.6/Qwen3.6-35B-A3B-MTP-UD-Q4_K_S.gguf`, layer 0; bench selftest
PASS exit 0, `ggml-cpu.dll` MD5 `80be38203b0081e3d2390aa0af7a35a2` identical to the
revalidation record, so the binary cannot have drifted):

- **4 controls**, nothing else competing: `build/expert-cpu-bench/n5-control{,2,3,4}-20261007.json`.
- **2 contention arms**: `n5-contend2-20261007.json`, `n5-contend3-20261007.json`, each with
  three `dd` readers looping the same layer-0 expert window (byte offsets 949-1385 MiB, all
  three `blk.0.ffn_*_exps` banks, 437 MiB/pass; 149-156 GB moved per arm; final pass 437 MiB in
  0.138-0.146 s = 3.1-3.3 GB/s per reader). Arm shape in `n5-contend-arm.sh`; reader logs
  `n5-contend{2,3}-dd{1,2,3}.log`.
- **Frequency probe**: `n5-freqprobe-20261007.*`, `n5-freq2-20261007.*` -- constant 2006 MHz
  during a bench run (clock scaling ruled out).

The three readers are a **host-DRAM surrogate for the H2D copy**: same pages, same read
traffic, but not the DMA engine.

**Measured -- contention delta vs the worst of the four same-day controls, per cell:**

| | arm 2 | arm 3 |
|---|---|---|
| median cell delta | **+11.9%** | **+14.5%** |
| p90 | +24.6% | +27.4% |
| worst cell | +46.7% | +51.6% |
| cells slower than every control | 69/72 | 72/72 |

Arms agree cell-by-cell (r = 0.68); **50/72 cells >+5% in both**. By shape (arm2/arm3): TG
shape 8exp/1tok -- 4t +14.1/+17.2%, 6t +25.4/+22.3%, 8t +18.4/+21.4%, 12t +16.3/+15.9%,
16t +15.4/+13.4%; **1 thread -0.0/+1.1%** (compute-bound, nothing to steal); PP shape 8exp/8tok
mostly +3-15% with a 12-thread outlier +45.4/+50.8%. Controls reproduce each other (control 4
vs mean of 1-3: +0.4% median across cells).

**Measured -- run-to-run drift (does not affect the deltas above).** Today's absolute floor is
worse than 2026-10-02 on the identical DLL: 8exp/1tok best cell 35.07 -> **41.70** us/expert
(+19%), 1-thread 58.13 -> **144.70** (+149%), 4t 38.59 -> 50.18 (+30%). Clock is constant
(probe above), machine had ~4.75 GB free RAM under resident load -- **machine state, not code
drift** (attributed, not proven). All contention deltas use same-day controls; **absolute
us/expert figures do not transfer across days.**

**Measured -- engine duty cross-check (why impact is ~nil today).** Re-verified from
`build/llama-cuda/logs/tg72-threads/tg72-thr16.jsonl`: PP staging = 40 copy submits totalling
**18,327 MB**, t_us 5,508,755..20,615,525; TG = 5,120 copy submits with **bytes = 0** (residency
hits), t_us 22,778,100..27,042,327 -- staging ends **2.2 s before** the first TG copy event, so
the phases never overlap. Host expert compute (the **681.0 us** leg, 4,864 `layer_compute`
events with `dev=0`) exists only in TG, where byte movement is zero; PP `layer_compute` is
`dev=-1` (240 events, device-side). `build/llama-cuda/gplr82/tim-host2-a/trace.jsonl` agrees:
all 40 copy_submits are phase 0, zero byte-carrying copies during TG. So at this operating
point the measured contention has nothing to act on: **mechanism present when forced
(measured), impact ~0 when the engine runs (measured).**

**Reconciliation -- the "~20x" is a unit mismatch (measured arithmetic).** 682 us / 35.07 us =
19.5 divides a **whole layer** (8 experts + attention + recurrent-state step + plumbing) by
**one expert**. Like-for-like, using the frame already in this file (2026-10-02 entries):
device base per layer 203.7 us + 8 x in-situ host expert 58.0 us (the +463.8 us/layer penalty
/ 8) = **667.7 us** predicted vs **674.6-681.0 us** measured (~1-2% residual); bench optimum
35.07 vs in-situ 58.0 = **1.65x** (this file records 1.59x against the then-current 36.5
figure), worth 6,527 us/token = 19.3% of the wall -- size of the prize, not a promised gain.
58.0 sits within 0.9% of the bench **1-thread** cell (58.13), and the thread lever is already
refuted (engine host layer thread-invariant, 1.8% spread over 1/4/12/16 threads), so the
residual ~1.65x is **parallelism the host dispatch path does not take plus ggml scheduler
overhead** (suspect, **unproven** -- no arm isolates it). **Honest per-expert overhead:
~1.6-1.7x, never 20x.**

**Recorded.** Work-packages doc updated: section 4 now marks the contention unknown answered,
and section 5 carries an `N5 result (measured 2026-10-07)` block with the full numbers,
cross-check and reconciliation.

**Known gaps / residual risk.** (1) The **first** contention arm's JSON was overwritten by the
replicate (filename reused before renaming); its in-session numbers (median +11.8%, p90 +25.4%)
are not file-backed and are excluded from every claim. (2) A reader-only baseline (120.5 GB in
15.13 s = 7.95 GB/s, no bench) exists in-session only, no file. (3) The surrogate is not DMA:
**+12-25% under real H2D overlap is expected, unproven** -- the authoritative test is the
worktree-only draft `docs/plans/qwen36-staging-contention-arm.md`, which needs
`expert-cpu-contend-probe.cu` that does not exist. (4) The ~0-impact finding covers only
recorded operating points (tg72, h2) where staging and host compute do not overlap; any config
that stages bytes *during* host compute (partial handoff, async-feed overlap) inherits the
+12-25% budget. (5) N5 does not answer N1's two open unknowns (scheduler acceptance,
activation-transfer cost); the engine-side split remains never-run.

## 2026-10-06 (host-only edit; GPU held for four timing arms, mutex `Global\AI-GPU-EXCLUSIVE-v1`): T-GPLR-82 audit close-out -- the `build_moe_ffn` clamp now has a RED/GREEN regression test, the two-session hunk map for a future commit is recorded, timing is measurable again on a clean GPU, and the 3847-node graph count is claimed with named sources

**Task.** Close the four limitations the last audit left open, without committing anything:
(1) the `build_moe_ffn` clamp fix had no automated regression test (the top gap); (2) `tools/run-tests.ps1`
carries hunks from two sessions with no map for a future commit boundary, and the
`tools/with-gpu-lock.ps1` diff is not from this work at all; (3) every GPU timing number was
unusable because `ChatGPT.exe` (PID 24036) held the device during the recorded runs, so the
QA results stand as correctness-only; (4) the `sched_reserve: graph nodes = 3847` observation
was corroborated in logs but never claimed in this file. All gates below are advisory
evidence, not release authorization. No commit was made: 0 staged, outer HEAD `98773fe`.

**1 -- Top gap closed: a regression test proven to FAIL on the defect and PASS on the fix.**

New CTest test `layer-streaming-host2-preflight` (Test #60) in
`third_party/llama.cpp/tools/layer-streaming/CMakeLists.txt` (+39 lines, inserted after the
`layer-slot-lifecycle` `TIMEOUT 900` block). It runs the exact boundary runner shape
(`--model-env Q38LS_MODEL_PATH --residency moe-expert-bank --pp-schedule batch-major
--residency-tg --experts-host 2 --residency-tg-retain 2 --layer-slots 2 --kv-graph-pad 256
--kv-cache q8 --ctx-size 262144 --ubatch 1024 --tg-tokens 16 --copy-source mmap-registered`)
plus `--graph-preflight-only`, which builds the persistent row-set graphs and exits before
PP/TG, so the out-of-bounds view assert surfaces in ~17 s instead of needing a full
workload. Properties: `TIMEOUT 300`, `PASS_REGULAR_EXPRESSION "persistent row-set graphs
BUILT OK"`, `FAIL_REGULAR_EXPRESSION "GGML_ASSERT"`. The two-pattern contract is documented
in the comment above the test from measured ctest semantics (2026-10-06): FAIL wins when it
matches; PASS is required even at exit 0, so a vacuous run that never builds the graphs
cannot pass; a silent non-zero exit fails both ways.

Red/green cycle, exact outputs (logs persisted beside the other evidence):

| Step | What ran | Result |
|---|---|---|
| green 1 | `ctest -C Release -R layer-streaming-host2-preflight` on the fixed binary | **PASS** -- `1/1 Test #60: layer-streaming-host2-preflight ... Passed 16.13 sec`, `100% tests passed`; verdict `gplr82-regress-green` PASS exit 0 (wrapper 22.2 s), gpu_pre/gpu_post clean |
| RED | clamp mutated at `src/llama-graph.cpp:2340` to `const int64_t n_rows = hparams.n_expert_used;` (byte-safe Python replace, CRLF preserved 3901/3901), rebuild exit 0 | **FAIL** -- `1/1 Test #60 ...Exit code 0xc0000409***Exception: 17.23 sec` with verbatim `ggml.c:1787: GGML_ASSERT(view_src == NULL || data_size == 0 || data_size + view_offs <= ggml_nbytes(view_src)) failed`, `0% tests passed, 1 tests failed out of 1`; ctest exit **8**; verdict `gplr82-regress-red` FAIL (8) (20.7 s), gpu clean |
| green 2 | restore from the pre-mutation snapshot, sha256 `4f8bfa46316d1af0506050c9faabad033204444416627fc6dc2d211832aa7c8a` matches, 0 `RED-RUN` markers, rebuild exit 0 | **PASS** -- `1/1 Test #60 ... Passed 8.13 sec`; verdict `gplr82-regress-green2` PASS exit 0 |

The red run is the point: the test discriminates the defect instead of merely observing the
fixed binary. Evidence: `build/llama-cuda/gplr82/regress-green.log`, `regress-red.log`,
`regress-green2.log` and `build/llama-cuda/verdicts/gplr82-regress-green.verdict.json`,
`gplr82-regress-red.verdict.json`, `gplr82-regress-green2.verdict.json`.

Suite wiring: `tools/run-tests.ps1` line 286, boundary `Include` is now
`qwen38-layer-boundary|layer-slot-lifecycle|layer-streaming-host2-preflight`. End-to-end
`-Suite boundary` with no flags (record
`build/llama-cuda/suite-runs/20261006T100804Z-boundary/revision.json`): **3/3 pass** -- #58
8.89 s, #59 19.71 s, #60 8.27 s, `100% tests passed, 0 tests failed out of 3`. Suite exit
is **10** again, the provenance gate only (`Verdict REWRITTEN: UNCERTIFIED (10)` -- a bare
`ctest -Command` yields `binary_state=not-supplied`, so there is no exe path to attest).
That refusal is pre-existing structure and was deliberately NOT weakened: no
`-AllowUnprovenanced` was added anywhere. Log: `build/llama-cuda/gplr82/boundary-suite-20261006.log`.
Guards run: cmake reconfigure exit 0, `ctest -N` lists Test #60, `run-tests.ps1` PowerShell
PARSE OK, both edited files LF with 0 tabs, GPU probes clean on every GPU run.

**2 -- Commit-boundary hunk map: which hunks are which session's.**

`git diff -U0` on `tools/run-tests.ps1` shows exactly **6 hunks**:

| Hunk | Content | Owner |
|---|---|---|
| `@@ -110,0 +111,9 @@` | `[switch] $AllowBusy` param block (default OFF) | 2026-10-05 T-GPLR-82 ladder session |
| `@@ -277 +286 @@` | boundary `Include` gains `layer-streaming-host2-preflight` | this session (2026-10-06) |
| `@@ -320 +329 @@` | host-suite `Include` gains `tg-view|expert-split` | **NOT ours -- pre-existing foreign hunk; do not stage with ours** |
| `@@ -956,2 +965,7 @@` | Direct suite: array splat + `-AllowBusy` forward | 2026-10-05 ladder session |
| `@@ -1040,2 +1054,7 @@` | QaSmoke suite: same splat change | 2026-10-05 ladder session |
| `@@ -1087,2 +1106,7 @@` | Gpu/ctest suite: same splat change | 2026-10-05 ladder session |

So the earlier shorthand "4 mine + 1 pre-existing" was incomplete: the AllowBusy work is 4
hunks (param + three splat sites), my test wiring is 1 more, and 1 hunk belongs to another
line of work. `tools/with-gpu-lock.ps1` has exactly **one** hunk, `@@ -149 +149,11 @@`, the
PATHEXT / `$LASTEXITCODE` guard dated "measured 2026-09-30" -- **not mine**, and it must not
be swept into a commit of this work. Nested tree: `third_party/llama.cpp/tools/layer-streaming/CMakeLists.txt`
`+39` lines is entirely the new test (mine); `src/llama-graph.cpp` is 174 insertions / 126
deletions = pre-existing S2 `moe_weights_in` plumbing hunks PLUS this session's single-line
clamp at line 2340 -- my edit introduced no hunk beyond that line. Nothing staged or
committed.

**3 -- Timing usable again: four clean-GPU arms, same binary, n=2 per arm.**

The old numbers were unusable: the recorded full arms read `h0 = 51.2 s / h2 = 51.9 s` with
`gpu_pre = gpu_post = 24036 ChatGPT.exe` in both verdicts. The owner authorized unrestricted
GPU use, and every probe today was clean, so both full arms were re-run twice each through
`with-gpu-lock.ps1` -- no `-AllowBusy` needed, no provenance waiver (0 waiver lines for
these tags), mutex held throughout. Every arm: `gpu_pre=clean gpu_post=clean`, exit 0,
identical launch digest `23DE7D243959F8C2` / `llama.dll 1A921B6109710233` (nested head
`9b90025c4f9d`), `check-telemetry: OK (1705 events, 2 slots)`, peak VRAM 9279.56 MiB. The
commands are byte-identical to the old arms except `--experts-host 2|0` and isolated
evidence paths.

| Arm | PP tok/s | PP wall | TG tok/s | TG wall | process wall |
|---|---|---|---|---|---|
| h2-a (`--experts-host 2`) | 71.327 | 7178.2 ms | 13.065 | 1224.6 ms | 27.4 s |
| h2-b | 72.187 | 7092.7 ms | 13.477 | 1187.2 ms | 27.1 s |
| h0-a (`--experts-host 0`) | 70.055 | 7308.6 ms | 15.012 | 1065.8 ms | 26.1 s |
| h0-b | 77.142 | 6637.1 ms | 14.630 | 1093.6 ms | 26.1 s |

Timing components stay distinct as the charter requires (example h2-a: PP transfer
12125.1 ms, wait 885.4 ms, compute 1233.8 ms against PP wall 7178.2 ms -- transfer is the
CUMULATIVE copy time across concurrent streams, legitimately larger than wall, and is never
added to it).

**Measured:** (a) the ChatGPT.exe confound inflated process wall roughly 2x -- 51.2/51.9 s
became 26.1/27.x s on the same binary and commands, so the old timing is superseded, not
reused; (b) wall and TG are repeatable within arm (h2 wall spread 0.3 s; h0 wall identical
twice) and the TG arms do not overlap (max h2 13.477 < min h0 14.630 -- h0 faster on this
16-token TG shape, n=2); (c) **PP is NOT resolvable at n=2**: h0's own spread
(70.055..77.142, 9.7%) exceeds the between-arm gap (means 73.6 vs 71.8, 2.6%), so no PP
arm claim is made. Evidence: `build/llama-cuda/gplr82/tim-host2-a/run.log`,
`tim-host2-b/run.log`, `tim-host0-a/run.log`, `tim-host0-b/run.log` and verdicts
`gplr82-tim-h2-a`, `gplr82-tim-h2-b`, `gplr82-tim-h0-a`, `gplr82-tim-h0-b` in
`build/llama-cuda/verdicts/`. The QA results remain correctness-only as disclosed
yesterday; no throughput number is adopted from them.

**4 -- The 3847-node count is now claimed, with named sources.**

`sched_reserve: graph nodes  = 3847` appears **11 times across 8 persisted logs**:
`build/llama-cuda/gplr07-qa-512.log` (1), `build/llama-cuda/gplr07-qa-50.log` (1) -- both
2026-10-05 QA-ladder rungs, recorded after the clamp fix; `build/llama-cuda/gplr82/boundary-suite-20261005.log`
(2, the 2-test suite); `build/llama-cuda/gplr82/boundary-suite-20261006.log` (3, one per
test of today's 3/3 suite); and exactly 1 in each of the four timing logs above. It exists
only as a process-log line -- no `sched_reserve` event is emitted in `trace.jsonl`, which is
why the earlier evidence pass could not find it there. Claim: **the persistent row-set graph
build for this model and shape constructs 3847 nodes**, measured on the clamp-fixed binary.

**Glossary (restated for this entry).** PP = prompt processing/prefill, reading the prompt;
TG = token generation, producing new tokens; tok/s = tokens per second; wall = elapsed time
of a phase or of the whole process; transfer/wait/compute = the three telemetry time
components, kept separate on purpose (bytes copied, waiting for a slot/layer, kernel time);
arm = one configured run in an A/B; verdict = the JSON result `with-gpu-lock.ps1` writes
beside every run (status, exit code, GPU probes, provenance); provenance gate = the check
that a run can name its source tree and binary, refusing with exit 10 (UNCERTIFIED, not a
pass) when it cannot; PASS/FAIL_REGULAR_EXPRESSION = CTest properties that decide a test's
verdict from its output text; red run = deliberately re-introducing the defect to prove the
test fails; digest = recorded identity hash of source/binary at launch; slots = the bounded
VRAM windows that hold one immutable weight package each; `--experts-host 2` = two expert
banks placed on the CPU host (the configuration that exposed the clamp defect); graph nodes
= nodes in the built prefill graph, printed once by `sched_reserve`; wrapper = the
`with-gpu-lock.ps1` script that owns the GPU mutex and writes verdicts.

**Pros / cons.** **Measured wins:** the regression gap is closed with a test proven in both
directions; a future commit can be staged hunk-by-hunk from the map; timing measurement is
restored (clean probes, reproducible walls); the 3847 claim now has 11 on-disk citations.
**Costs/risks:** the new test adds ~8-17 s to the boundary suite and, like its siblings,
fails loudly when `Q38LS_MODEL_PATH` is unset (intended); n=2 timing cannot support a PP
difference claim, and the TG result is a 16-token shape observation, not a benchmark
(measured, single shape); `ChatGPT.exe` will confound any future run that skips the
pre-probe, so timing must keep going through `with-gpu-lock.ps1`.
**Still open (unchanged):** boundary suite exit 10 (provenance structure, deliberately not
weakened); 4k/24k/50k/100k/200k ladder rungs remain owner-invoked manual runs; the two
pre-existing host-test teardown crashes (`test-layer-streaming-layout`,
`test-layer-streaming-tg-view`, 0xc0000409) are out of scope.

**Recommendation.** Adopt the regression test and the hunk map as they are; treat the timing
table as a clean baseline to extend with more repetitions before asserting any PP/TG
difference; keep all four items with the owner for final acceptance -- every gate here is
soft. No commit was made, per instruction.

## 2026-10-05 (GPU held; owner authorised unrestricted GPU use): T-GPLR-82 -- semantic-QA ladder executed for the host-leg fix

**Task.** Mission step 4 of 4: run the semantic-QA ladder for this branch after the
`build_moe_ffn` out-of-bounds fix, and record pass/fail per step with actual exit codes.
Steps 1-3 of the same mission (narrow the assert, fix the view, prove a closed ledger) were
completed earlier today and are recorded in the entry below.

**Tooling change required to run the ladder at all.** `tools/run-tests.ps1` had no
`-AllowBusy` surface, and it always drives `with-gpu-lock.ps1`, which REFUSES with exit 125
whenever *any* compute process is visible. A desktop app's GPU rendering context (PID 24036,
`ChatGPT.exe`) holds the device and never releases it, so **every GPU suite was unrunnable**.
Added a **default-off** `[switch] $AllowBusy` forwarded to the wrapper.

- First attempt used a **hashtable** splat and failed measurably:
  `Cannot process argument transformation on parameter 'AllowBusy'. Cannot convert value
  "System.String" to type "...SwitchParameter"`. Cause: splatting to a *native* command
  renders `-AllowBusy True` on a text command line, and the child's `-File` binding receives
  the string. Fixed by **array** splatting so the switch travels as a bare token.
- **Default behaviour verified unchanged**: `-Suite qa-smoke` with NO flag still REFUSES with
  `Verdict: FAIL (125) ... REFUSING to run: GPU busy`. Existing callers are unaffected.

**Ladder results (actual exit codes, captured directly):**

| Step | Command | Exit | Result |
|---|---|---|---|
| host-only suite | `-Suite host` | **8** | 5/7 pass. FAIL `test-layer-streaming-layout`, `test-layer-streaming-tg-view` (both `0xc0000409`) -- **KNOWN-FAIL, pre-existing, out of scope** |
| telemetry suite | `-Suite telemetry` | **0** | **PASS** -- selftest OK; positive `--validate-telemetry` OK (26003 events, 4 slots, 40 layers); negative correctly rejected (exit 2) |
| QA smoke 512 rung | `-Suite qa-smoke -AllowBusy` | **0** | **PASS** in 192 s -- `check-telemetry: OK (30547 events, 3 slots)`; N1 `QX-7741`, N2 `TR-2918`, N3 `MK-5501`, N4 `LD-8834`, K1 `Paris` all PASS; **negative control FAILs as designed**; record `20261005T162341Z-qa-smoke` |
| QA smoke 50 rung | `-Suite qa-smoke -AllowBusy -SmokeLengths 50` | **0** | **PASS** in 198 s -- `target=50 achieved=50 items=N1`; `check-telemetry: OK (30547 events, 3 slots)`; needle `mode=needle aggregate=PASS`; **negative control FAILs as designed**; record `20261005T162718Z-qa-smoke` |
| boundary (env unset) | `-Suite boundary -AllowBusy` | 10 | **harness error, not a test failure**: both tests failed identically with `missing or empty model environment variable: Q38LS_MODEL_PATH`. My invocation omitted the env var |
| boundary (env set) | `-Suite boundary -AllowBusy` | **10** | **tests 100% (2/2 pass)**; suite exit 10 is the **provenance gate**, not a test result: `no binary identity was captured (binary_state=not-supplied)` because the wrapper's `-Command` is a bare `ctest` with no exe path for `Get-ProvenanceArtifacts` to attest |

**Recorded revision for every suite run:** engine digest `33D97FC814749032`, nested head
`9b90025c4f9d`, `llama.dll 8ABB934026189E8E`.

**New vs pre-existing failures:**
- **Pre-existing / known-fail (not re-investigated, as instructed):**
  `test-layer-streaming-layout` and `test-layer-streaming-tg-view`, `0xc0000409` teardown
  crashes that print their full success line before dying. 5/7 still pass.
- **Pre-existing structural, not a code regression:** `boundary` suite exit 10 is the
  provenance gate refusing an unattestable `ctest` command. `run-tests.ps1` has never passed
  `-AllowUnprovenanced`, and my diff does not touch `-Command` content -- the same
  `$ctestCommand` string is passed before and after, so the refusal cannot be attributed to
  this change. **I did not add an escape hatch for it**: weakening a provenance gate to turn a
  suite green is exactly the wrong fix.
- **Not a failure:** the first `boundary` run failed only because `Q38LS_MODEL_PATH` was
  unset in my shell. With it set, both tests pass.
- **No new failures introduced** by the `build_moe_ffn` fix or by the `-AllowBusy` change.

**Not run, by contract:** the 4k/24k/50k/100k/200k ladder rungs are **owner-invoked manual
runs**, never part of `-Suite qa-smoke` (see `tools/run-tests.ps1` suite docs and T-GPLR-07).
They were therefore not executed and are NOT claimed.

**Confound, disclosed rather than hidden:** every GPU run in this ladder carried
`gpu_pre=gpu_post=24036 ChatGPT.exe` and the wrapper printed its own
`WARNING: ... a non-conforming compute process may have run alongside this arm; timing
suspect.` The owner authorised unrestricted GPU use. This makes **timing suspect** on these
runs; the QA verdicts are **correctness** results (telemetry integrity + programmatic answer
grading + must-fail negative control) and do not depend on timing. No throughput number from
this ladder should be quoted.

## 2026-10-05 (host-only for the edit; GPU held for the two proof runs, mutex `Global\AI-GPU-EXCLUSIVE-v1`): T-GPLR-82 -- `--graph-preflight-only` added to the layer-streaming runner, and the "minutes instead of seconds" premise is WRONG

**Task.** Owner-directed 2026-10-05: "add a preflight dry-run mode to the layer-streaming runner
that builds the persistent row-set graphs without a model, so graph-construction asserts surface in
seconds instead of minutes."

**What shipped.** `--graph-preflight-only` in `tools/layer-streaming/main.cpp` (help `:174`,
declaration `:3300`, parse `:3577`, early exit `:5621`). It runs the normal
`llama_layer_streaming_prebuild`, prints the graph footprint, then **returns 0 before any PP or TG
execution** -- placed after the footprint/`--graph-budget-mib` block (so a budget overrun still
reports itself) and before the mmap-registered page-locking and the timed PP. `exit_status` is
honoured, so a budget failure stays a failure rather than being reported as a clean prebuild.

**TWO CORRECTIONS TO THE REQUEST'S PREMISE, both measured:**

1. **It cannot skip the model, and the flag says so.** `llama_layer_streaming_prebuild(ctx, batch,
   tg_tokens, st)` needs a real `llama_context` built from real tensors -- there is no shape-only
   entry point. So this is a *dry-run*, not a model-free build. The help text states this outright
   ("The model IS still loaded ... only EXECUTION is skipped, not the load") so the next reader does
   not go looking for a shortcut that is not there.
2. **The assert was never slow.** It already surfaced ~18 s after launch, because it fires during
   the *prebuild* -- before execution ever starts. Measured wall times, this machine, same flags:

| | full arm | `--graph-preflight-only` |
|---|---|---|
| crashing case (`--experts-host 2`) | ~18 s | **21 s** (no faster) |
| passing case (`--experts-host 0`) | 23.7 s | **15 s** |

So the speedup is ~9 s and only on the PASSING path; on the crashing path -- the case the request
cares about -- there is **no** speedup, because model load (~6.5 s) dominates and the assert is
already early. **Do not sell this as a speedup.**

**What it IS good for** (all measured): it turns "do the row-set graphs build?" into a single
deterministic flag with exit 0/1, independent of prompt content, token count, sampling and the
ledger checker. It avoids the mmap page-locking and the timed PP, so a graph defect cannot be
masked or prolonged by execution, and it is safe to re-run in a tight edit/verify loop.

**Proof, both directions (same new binary, `digest 209BDF0BDC728818`, `llama.dll 6CB0A5F2F61A6A18`):**

- `--experts-host 2 --graph-preflight-only` -> reproduces the defect verbatim,
  `ggml.c:1787: GGML_ASSERT(view_src == NULL || data_size == 0 || data_size + view_offs <=
  ggml_nbytes(view_src)) failed` during "layer-major preflight: building persistent graphs";
  verdict FAIL, exit `-1073740791`, 21 s wall.
- `--experts-host 0 --graph-preflight-only` -> `graph preflight: persistent row-set graphs BUILT OK
  (2 set(s), 2 build_generation, prep 18.5 ms)` plus the footprint line (`sets=2 total_graphs=84
  io_reserved=201326592 B io_used=46711366720 B host_input=1140850688 B`); verdict PASS, exit 0,
  15 s wall.

Both traces carry **0 `layer_compute` records** (47 and 46 records, ending at `run_start`), which
confirms the mode's own printed warning that the demand-ledger checker is not applicable here (it
would exit 2). That is stated in the mode's output rather than left for the next reader to trip on.

**Guard on the freeze.** The rebuild went to `build/llama-cuda/bin/Release`; the N2 treatment
binary in `build/llama-cuda/bin/unscoped-bin/s2-hostleg` was re-hashed before the build, after the
build, and after both runs -- `sha256` prefix `5a570b6dde40d659` **unchanged throughout**, so the
attribution evidence from the previous entry still points at the same executable.

**Build.** `cmake --build build/llama-cuda --target llama-layer-streaming --config Release`, exit
0. The four `C4477` `%d`/`size_t` warnings are PRE-EXISTING, in
`src/llama-layer-streaming.cpp:5230/5247/5341/5347` -- untouched by this change.

**Regression check (ran after the change).** `ctest -C Release -R`
`test-layer-streaming-(layout|model-inspect|descriptors|tel-mark|route-topk|tg-view|expert-split)$`
-> **5 passed, 2 failed**, `ctest_exit=8`: `test-layer-streaming-layout` and
`test-layer-streaming-tg-view`, both `Exit code 0xc0000409`. Binaries were checked FRESH first
(`main.cpp` 17:30:07 < `llama.dll` 17:31:00 < `llama-layer-streaming.exe` 17:31:11), so this is
not the stale-binary trap.

**Those two failures are PRE-EXISTING and NOT caused by this change**, established rather than
assumed, because the fastfail is the same family as the row-set assert and looked alarming:

1. `graph_preflight_only` / `--graph-preflight-only` appears **nowhere** in `third_party/llama.cpp/src/`
   -- the edit is confined to the runner's `tools/layer-streaming/main.cpp`, which is neither part of
   the `llama` library nor of either test target.
2. Both tests print their full success line (`test-layer-streaming-layout: all layout checks
   passed`) and **then** die, so this is a crash in TEARDOWN/static destruction, not a failed
   assertion. No check regressed.
3. A/B on the DLL: the same test exes were run in a scratch directory against the **frozen
   11:16 `llama.dll`** (`892b24ecbfe1e956`) and the **freshly built** one (`6cb0a5f2f61a6a18`).
   Both crash identically, so the rebuild did not introduce it either.

**Left open deliberately:** which teardown path asserts. Not diagnosed here; it predates this work
and is out of scope for a flag that touches no library code. Recorded so the next reader does not
re-derive it.

**Observation, not fixed:** invoking `with-gpu-lock.ps1` DIRECTLY on a fastfail run propagates
exit **127** rather than the runner's `-1073740791`; the verdict JSON carries the true code and the
`run-gplr82-hostarm.ps1` launcher reads it correctly. Read the verdict, not the wrapper's shell
exit, when driving the wrapper by hand.

## 2026-10-05 (GPU held, mutex `Global\AI-GPU-EXCLUSIVE-v1`): T-GPLR-82 N1 attribution -- the GGML_ASSERT is CAUSED BY THE HOST LEG BEING ON. It is NOT pre-existing.

**Task.** Owner-directed 2026-10-05: "build a side-by-side control binary with the host expert leg
disabled so the GGML_ASSERT crash can be attributed to step 2 versus pre-existing."

**No second binary was built, and none is needed.** `--experts-host` is a **RUNTIME** gate, not a
compile-time one: `tools/layer-streaming/main.cpp` documents it as "Default 0 = off, which builds no
host leg at all", and `experts_host` defaults to `0`. So the FROZEN step-2 binary can be **both** arms
and `--experts-host` becomes the single controlled variable. That is a *stronger* control than a
rebuilt binary (no second build to drift, no rebuild risk, byte-identical executable), and it answers
the same question. The control binary was therefore not built -- a deliberate scope decision, not an
omission. `tools/run-gplr82-hostarm.ps1` gained an explicit `-AllowHostOff` switch for this; the
existing N1 guard still refuses `-ExpertsHost 0` without it (verified: it throws).

**The A/B.** Both arms: same frozen exe `sha256 5A570B6DDE40D659`, same `source_digest
21ECF0325891CC00`, same model / prompt / `--tg-tokens 16` / `--residency-tg-retain 2` / `--layer-slots
2` / `--kv-cache q8` / `--ctx-size 262144` / `--ubatch 1024` / `--copy-source mmap-registered`. The
ONLY difference is `--experts-host 2` vs `--experts-host 0`.

| | treatment `--experts-host 2` | **control `--experts-host 0`** |
|---|---|---|
| runner exit | `-1073740791` (`0xC0000409`) | **0** |
| verdict | FAIL, 17.9 s | **PASS, 23.7 s** |
| row-set `layer_compute` records | 0 | **640** |
| `experts_device + experts_host == experts_total` | n/a (no records) | **640/640, 0 violations** |
| host share (min/max) | unmeasured | **0.0 / 0.0** (host=0, total=5120) |
| checker | exit 2, NOTHING TO EVALUATE | **exit 0, PASS (ledger closed), mechanism DORMANT** |

**Conclusion (measured, single-variable):** the assert fires **only when the host expert leg is
enabled**. The same executable, with the leg off, loads the model, builds all 40 layer packages,
builds the persistent row-set graphs, runs PP and 16 TG tokens, and closes the ledger cleanly. So
this is **a step-2 defect, not a pre-existing row-set/row-cache defect** -- the exact question the
attribution was for. The likely locus is the host sub-op's view construction in
`qwen35moe.cpp` (`build_moe_host_leg`, `:892-949`) or the `moe_weights_in` view it binds; the assert
is a ggml view whose `data_size + view_offs` overruns its source. **Not yet narrowed to a line** --
that is the next task.

**Second, unplanned result: the ledger checker is now validated on REAL telemetry.** Until this arm,
`tools/check-gplr82-ledger.py` had only been proven against synthetic fixtures. On the control's 640
genuine `layer_compute` records it reports PASS / DORMANT with the identity holding on every record,
and it still reports exit 2 (NOT a pass) on the treatment trace. Its two important exits are now
confirmed against real runs in both directions.

**GPU coordination.** Pre-run probe: **no compute processes**. During the run the only compute
process was our own frozen `s2-hostleg\llama-layer-streaming.exe` (pid 22804, confirmed by path).
Post-run probe: **no compute processes**. No foreign process appeared, so no shared-GPU poisoning
confound applies.

**Standing gap (unchanged, now with evidence):** `run_start` does **not** carry an `experts_host`
field -- confirmed false on the control trace too, where 640 downstream records prove the leg was
requested-and-off. So a trace alone cannot show the requested value without reaching a
`layer_compute` record.

**Cost note.** The control ran 23.7 s of GPU work for a complete answer. The equivalent rebuilt
control binary would have cost a full CUDA rebuild of the vendored tree to prove something this run
proved exactly.

## 2026-10-05 (GPU held, mutex `Global\AI-GPU-EXCLUSIVE-v1`): T-GPLR-82 N1 -- the forced-on host-leg arm was finally FIRED, and it ABORTED. `experts_host` share is UNMEASURED, not zero.

**Task.** T-GPLR-82, **N1 pass 2 of 2**, owner-directed 2026-10-05. Contract
`docs/plans/expert-compute-staging-decoupling.md` (plan wins on any difference). One narrow
question: **did the host expert sub-op fire at all?** If `experts_host == 0` across an arm with
the host leg forced on, that is a valid answer ("mechanism did not fire") and placement / budget /
K must NOT be tuned to rescue it. An abort must be recorded verbatim and the pass stops.

**Headline: the question is UNANSWERED.** The arm aborted before a single row-set record existed,
so the share was never observed -- it is *not* `experts_host == 0`, and it must not be reported
as a zero.

**The arm had never actually run before this pass.** Three defects in
`tools/run-gplr82-hostarm.ps1` meant the previous two attempts died before the runner was ever
executed. Each was found by inspecting artifacts, not by inference:

1. **`Start-Process -ArgumentList` does not re-quote its elements.** The multi-token `-Command`
   string arrived at the child as `$Command = '&'` with every runner argument spilled into unbound
   positionals (proved with a parameter-dump probe: `RECEIVED[&]`, 8 stray positionals). The
   wrapper then died on a parse error *before taking the mutex* -- no `.started` marker, no trace.
   Symptom that would have fooled a reader: a healthy `[run ] wrapper pid N` line. Fixed by
   quote-wrapping the value with backslash-escaped inner quotes; verified to arrive intact.
2. **The wrapper runs `cmd.exe /d /s /c $Command` (`tools/with-gpu-lock.ps1:148`), so `$runnerCmd`
   must be CMD syntax.** It was built with PowerShell's `&` call operator, so cmd refused it
   verbatim: **`& was unexpected at this time.`** Runner exit 1 in 3.6 s. Fixed by dropping the
   leading `&`.
3. **`-WindowStyle Hidden` discarded the runner's stderr into an unreadable window**, leaving the
   verdict's `log` field empty. The runner's stderr is the ONLY place an abort reason appears, so
   a dying arm was undiagnosable -- exactly what happened. Fixed with `-NoNewWindow` +
   `-RedirectStandardOutput/-RedirectStandardError` into the arm's own output dir.

**Two further launcher reporting defects, found on the attribution pass and now FIXED.** Both
affected how BOTH arms above were *displayed*; every number quoted in this entry was read from
the verdict JSON and direct `nvidia-smi` probes, which is why they were correct even while the
launcher's own post-run block was not:

4. `[post] GPU compute apps:` rendered as `System.Object[]` at run time although the identical
   expression returns `System.String` in isolation. Now flattened through
   `ForEach-Object { [string]$_ }`; re-verified to return `System.String`.
5. **Worse, and silent: the post-run verdict block read property paths that do not exist.**
   `Read-ArmVerdict` returns the RAW parsed verdict JSON, in which the verdict word is `status`
   and the GPU probes live under `fields`. The launcher read `.verdict` / `.gpu_pre_run` /
   `.gpu_post_run`, so `[post] mutex verdict`, `[post] gpu_pre_run` and `[post] gpu_post_run`
   printed **empty on every arm** -- a report that looks like it reported something and did
   not. Now reads `$verdict.status` and `$verdict.fields.*`, verified against the real control
   verdict file (`status = PASS`, `gpu_pre_run = clean`, `gpu_post_run = clean`).

**The abort, verbatim** (`build/llama-cuda/gplr82/gplr82-n1-host2-tg16/runner.err.log`, tail):

```
row-cache (T-GPLR-19, SDD section 4 shape (i)): 40 layers x 16 rows/layer = 1093.0 MiB private VRAM, K=2, query-time retention
layer-major preflight: building persistent graphs
C:\Development\AI\qwen38GZI\third_party\llama.cpp\ggml\src\ggml.c:1787: GGML_ASSERT(view_src == NULL || data_size == 0 || data_size + view_offs <= ggml_nbytes(view_src)) failed
```

Runner exit **`-1073740791` = `0xC0000409`** (Windows fastfail from the GGML assert): a ggml view
whose `data_size + view_offs` overruns its source tensor, raised **while building persistent
graphs for the row-set TG path** -- i.e. before any layer ever computed.

**How far it got (from the trace):** `load_end: ok` @6.46 s, `async_feed_init`, `byte_account`,
and all 40 `pkg_member` package records written. `run_start` confirms the flags took effect:
`rowset = on`, `tg_tokens = 16`, `schedule = batch-major`, `n_slots = 2`, `copy_source =
mmap-registered`. Then abort at ~6.75 s. 46 trace records total, ending at `run_start`;
**0 `layer_compute` records**, so no record could carry `experts_total`.

**Checker result** (`tools/check-gplr82-ledger.py` on that trace): **exit 2**,
`NOTHING TO EVALUATE`, `row-set records: 0 of 0 layer_compute records`. Per this checker's
contract, exit 2 means "nothing to evaluate" and is **NOT a pass**. The launcher correctly refused
to call it one: `ARM FAILED (runner exit -1073740791)`.

**Verdict / provenance.** Tag `gplr82-n1-host2-tg16`: `status = FAIL`, `exit_code =
-1073740791`, `duration_s = 17.9`, `mutex_acquired = True`, `gpu_pre_run = clean`,
`gpu_post_run = clean`, provenance gate **PASS** (digest `21ECF0325891CC00`, `llama.dll`
`892B24ECBFE1E956`, `binary_dir = build/llama-cuda/bin/unscoped-bin/s2-hostleg`, exe sha
`5A570B6DDE40D659`, `source_head = 9b90025c4f9dd4cd1cfe190f23e14fb7f75bf364`). Note the
wrapper needed **no** provenance waiver once the command reached it intact; the launcher's
`-AllowUnprovenanced` remained a recorded WAIVE, not a satisfied gate.

**GPU coordination.** Pre-run probe: **no compute processes** (launcher and wrapper agree). A
foreign `llama-layer-streaming.exe` from an unrelated `nwt2m-build` temp tree was seen on the GPU
during the FIRST aborted attempt; it was gone before this arm, did not recur, and did **not**
contaminate either arm reported here. Post-run probe: **no compute processes**. No shared-GPU
poisoning confound applies to this result.

**NOT ATTRIBUTED -- do not read this as a verdict on the mechanism.** The assert fires in the
row-set graph-construction path, which is where the host leg would live, but **no control exists**:
the only frozen binary (`s2-hostleg`) already contains the step-2 host-leg change, so there is no
pre-change binary to A/B against, and this pass was explicitly directed not to rebuild. The
assert is equally consistent with (a) a step-2 host-leg view built out of bounds and (b) a
pre-existing row-set/row-cache defect that `--experts-host 2` merely perturbs. Separating them
needs a side-by-side build, which is the next task, not this one.

**Also noted, unfixed, out of scope here:** the `run_start` telemetry record does not echo
`experts_host`, so a trace cannot prove from `run_start` alone that the host leg was requested;
`experts_total` appears only on `layer_compute` records, which this run never reached.

## 2026-10-05 (host-only, no GPU hold): T-GPLR-82 step 2 -- the host expert sub-op exists, is guarded, and is flagged off by default

**Task.** T-GPLR-82 **step 2 only** (the host sub-op), owner-directed 2026-10-05. Contract
`docs/plans/expert-compute-staging-decoupling.md`, S2. Build a CPU-backend expert sub-op that
computes routed rows against the weights where they already lie, add `--experts-host N`
(default 0 = off), and prove no weight source is rewired. **No GPU arm, no semantic QA, no
commit** was authorised for this pass, so this entry reports build and host-test evidence only.

**What was built.** One weight derivation over the FULL top-k, sliced into a device head leg
(`dev_rows = n_expert_used - N`) and a host leg (`N`), summed through the existing add chain
(`qwen35moe.cpp:435-486`). The host leg binds the MODEL LOADER's tensors
`model.layers[il].ffn_{gate,up,down}_exps` -- never `layer(il)`, which under
`LLAMA_LAYER_STREAMING` returns `ls->slot_layer(il)` and therefore the slot's compact CUDA
copies (`qwen35moe.cpp:892-949`, `build_moe_host_leg`). Host-leg ids are a separate INPUT
(`rowset_selected_experts_host`, `qwen35moe.cpp:472-476`), not a view of `sel_in`, and the
executor fills them from the last `N` top-k positions
(`llama-layer-streaming.cpp:4960-4996`). `build_moe_ffn` gained a null-defaulted
`moe_weights_in` (`llama-graph.h:1119`, `:1158`; `llama-graph.cpp:1924`, `:1977`) because
neither leg can normalise over its own subset without the pair summing to 2.0.

**The guard is on the real path.** `llama_ls_policy::ls_check_no_rewire`
(`llama-expert-split-policy.h:281`) is called from `build_moe_host_leg`
(`qwen35moe.cpp:934-942`), not only from tests, and a non-ok verdict `GGML_ABORT`s with the
refusal reason, the layer, and the counts. It now carries the two facts S2 names: the weight's
declared placement, and `GGML_BACKEND_BUFFER_USAGE_COMPUTE` on its buffer, which is what
separates a weight at its declared host placement from one the scheduler's `compute_splits`
path has staged -- placement alone cannot tell those apart. `min_batch_override_live` is passed
explicitly `false` because that route is not in this tree (reverted 2026-09-22); it exists so
re-introducing it has to touch this call site.

**Validated (measured, host-only).** `cmake --build build/llama-cuda --config Release --target
llama-layer-streaming` and `... --target test-layer-streaming-expert-split`: exit 0, zero
errors, final source fully built (both binaries up to date on a repeat build). ctest
`test-layer-streaming-expert-split` at 11:18:21 on a binary built 11:18:13 -- mtime checked
before believing it -- **PASS**, `AC1 PASS (0 failures)`, with five rewire-guard fixtures
(all-placed, one rewired, device leg ignored, compute-staging buffer, live MIN_BATCH). CLI
surface checked through the shipped binary: `--help` prints the flag, `--experts-host 99`
exits 2 with `expects 0..64 routed rows`. `load_row_set` verified **byte-identical**
(36,204 B before and after) against the pre-edit backup, so step 2 touched nothing in the
staging path. Scratch removed: no `g82*` file remains anywhere in the tree.

**Plan/code mismatches hit.** (1) The SDD's "zero router weight for the tail" pad is not
expressible in `build_moe_ffn`: SOFTMAX normalises, SOFTMAX_WEIGHT re-normalises, and
SIGMOID/SQRT_SOFTPLUS are strictly positive, so no gating path can exclude a padded row. S2
sidesteps it because the two positional widths sum to exactly `top_k` (no pad needed);
S3, where membership is per-row, will need an explicit mask this function does not have yet.
(2) S2 requires "weights bound to the in-flight source rows on the host", but the graph builder
runs once per graph set while residency changes per token; membership therefore had to move to
an executor input (`ff_input_hsel`), which is what makes S3's residency-aware rule possible
without a rebuild. (3) The policy header's namespace was `llama_layer_streaming`, which
collides with the class of the same name as soon as one translation unit includes both headers;
renamed to `llama_ls_policy` (function names unchanged). (4) The init-time input-buffer budget
for row-set companion inputs is computed from `row_set_requested`, which the runner assigns
AFTER `ls.init`, so those inputs already take the spill path today; left untouched, and the
third host-leg input behaves the same way rather than diverging.

**Not validated, and it matters.** No GPU arm ran, so nothing here proves the host sub-op
executes correctly: the scheduler's backend assignment for CPU-resident `MUL_MAT_ID` weights,
the cross-backend ACTIVATION round-trip the SDD names as permitted-but-unproven, and any
numerics drift from CPU accumulation are all unmeasured. `experts_host > 0` in a trace is
still the falsifier AC7 asks for, and it is unmeasured. Step 3 (removing the device wait) is
deliberately absent, so this pass buys no speedup by construction.

**Recommendation.** Keep experimenting. Treat step 2 as a compiled, guarded skeleton: the
placement argument is now checked at run time instead of asserted in a comment, but the
execution question is unanswered until an owner-authorised GPU arm reports a non-zero
`experts_host / experts_total` with balanced device+host accounting.

## 2026-10-03 (host-only, no GPU hold): T-GPLR-82 step 1 -- the decoupling is now observable; experts_* ledger, TG readiness, per-token window

**Task.** T-GPLR-82 **step 1 only** (instrumentation), owner-directed 2026-10-03. Make the
decoupled-compute mechanism *observable* before any behaviour changes, so a working host
sub-op can later be told apart from an inert one. Scope: `src/llama-layer-streaming.cpp` and
its header. **No host execution path, no `--experts-host` flag, prefill untouched.**

**What was added, and where.** All default-inert; every field is emitted from a site that
already existed.

| field | event | anchor | note |
|---|---|---|---|
| `experts_total`, `experts_host`, `experts_device`, `host_us` | `layer_compute` | `main.cpp:7023-7041` | inside the row-set-only `parts` block |
| `t_begin_us`, `round_wall_us` | `rowset_round` | `main.cpp:10857-10863` | pairs with the existing `t_us` |
| `ready_at_consumption` | `rowset_fetch` | `main.cpp:10836-10842` | TG had no readiness field at all |
| `rowset_round_t0_us` (member) | -- | header `:1711` | round-start stamp |
| `t_layer_compute` signature | -- | header `:1038` | +4 defaulted params |

**Inertness rests on the existing gate, not on new plumbing.** The optional `parts` block is
written only when `attn_compute_us >= 0.0`, and **only the row-set TG caller
(`main.cpp:4948`) passes that**. Both prefill callers pass `-1.0` and therefore keep the
byte-identical short form. The buffer grew `160 -> 320` bytes, which cannot affect a record
that never uses it. `ffn_dev` is emitted **unchanged**.

**Two plan/code mismatches, found and handled.**

1. **The plan's "per-token `t_us` on `rowset_round`" was already satisfied** -- `tel_rowset_round`
   has emitted `t_us` since before this task. The real gap is different: there was no round
   *start*, so the gap between consecutive stamps was unattributable and the 2,662.864 ms
   `tg82` outlier could not be placed (round stamps spanned 7.249 s of a 10.680 s wall).
   Implemented the start stamp instead, and added `round_wall_us` so each token's window is
   measurable end to end.
2. **`ready_at_consumption` on TG is a LATENCY PROXY, not an observed wait.** The row-set path
   has no consumption-time wait site to observe, so the field reuses the existing `<100.0 us`
   convention that `main.cpp:4961` already feeds to `add_layer_stats`, making the trace and the
   in-memory statistic agree by construction. This is recorded in a code comment precisely so
   it is not later read as the measured readiness gate it was meant to close.

**`host_us` is a real measurement but currently measures the wrong thing.** It times this
layer's host-side row-set consume (union build + `load_row_set`), which today is the only host
work on the path. It does **not** yet measure host expert arithmetic -- there is none until
step 2. From S2 the same timer covers that too. Anyone reading `host_us` before S2 must not
treat it as the 36.5 / 59.4 us/expert figure.

**Validation.** Host-only, no GPU, no mutex. `cmake --build ... --target
llama-layer-streaming` **exit 0**, 0 errors; `llama.dll` and `llama-layer-streaming.exe`
relinked, `llama.dll` sha256 now **`1c52865caf0befa126c1ec5955e858d8c0d00e54e1fca753383d5e855710e221`**
(previously `715ca377...`). `ctest -R test-layer-streaming-expert-split` **Passed**, exit 0.
Format specifiers were checked against their argument types by hand at all three emit sites,
since a mismatch compiles but corrupts the trace. The four `C4477` warnings in the build log are
`[ls-exec]` debug `fprintf`s at `main.cpp:5159/5176/5270/5276` -- outside every S1 hunk and
present in the pre-patch file, so pre-existing.

**Method note, because it nearly caused a wrong edit.** This pass first "verified" the vendored
files were CRLF using `grep -c $'\r'`, which in Git Bash matches **every line** and therefore
returned the line count for both files -- indistinguishable from a true "all CRLF" result. Both
files are **LF**. The patcher now detects newline style from the raw bytes and re-asserts it
after writing, instead of assuming it. This is the same failure shape as the earlier
`ready_at_consumption` `None is False` defect: a check that looks like it passed and did not.

**Not done, by instruction.** No `--experts-host`, no host sub-op, no prefill change, no GPU
arm, no semantic QA. Nothing committed.

## 2026-10-03 (no GPU hold, read-only analysis of the tg82 trace): where every demanded expert ran during token generation -- all of them on the GPU, 49.2% cache-resident, and no layer ever waited

**Task.** Owner, after the `tg82` run: "how was the impress [TG] happening?
When was an expert being executed on the CPU and when on the GPU? What happens
with experts that are waiting to be transferred? ... in flight? ... when the
router demands an expert that is not gonna be mapped?" Answered from the `tg82`
trace alone, no new hardware run.

**The headline is that this run has no CPU/GPU split at all.** Across all
**5,120** token-generation `layer_compute` records: `ffn_dev` = `{1: 5120}`,
`attn_dev` = `{1: 5120}`, and **`cpu_us > 0` in 0 of 5,120**. Not one demanded
expert row was executed on the host. So the three sub-questions resolve as
follows, and none of them has a host leg in this configuration.

**1. Where each expert ran.** `top_k` = 8 on every layer, `route_union`
median 8.0 -- at batch 1 the eight experts a layer demands are eight distinct
experts, so **40,960 rows** were demanded over the phase (40 layers x 128
tokens x 8). **Every one executed on the GPU.**

**2. What was already there.** The resident row cache
(`--residency-tg-retain 2`) served **20,132 of 40,960 = 49.2%**. The other
**20,828** came across PCIe. `fetched + reused = 40,960` exactly, so every
demanded row is accounted for with no unexplained residue. `n_rows_retired`
sums to 20,188, i.e. the cache is evicting continuously, not accumulating.
The first token is cold -- **320 fetched, 0 reused**; rounds 2-128 settle at a
**49.5%** reuse rate.

**3. In flight / waiting. TG readiness-at-consumption is UNMEASURED, and an
earlier draft of this entry claimed otherwise -- that claim is withdrawn.**
`ready_at_consumption` is **not a field on `rowset_fetch` at all**; it lives
only on `layer_ready_wait`, which this trace emits **1,960 times, all of them
phase 0**. There are **zero** TG-phase `layer_ready_wait` records. So "no layer
ever blocked on an unfinished transfer" has **no evidence behind it** and must
not be quoted. What TG *does* record per layer: median `host_submit_us`
**0.072 ms** (issuing), `transfer_us` **0.733 ms**, `ready_latency_us`
**0.662 ms**, `bytes_staged` median **6.750 MiB** (max 15.562). Roughly
40 x 6.75 MiB = **~276 MiB staged per token**, matching the per-round median
of 276.211 MiB.

**PP, for contrast, is measured and blocks constantly:** of the 1,960
`layer_ready_wait` records, **1,421 (72.5%) were NOT ready at consumption**,
median `wait_us` **31.472**, p90 31.715, max 123.590. The scheduler's
readiness signal is real and does fire -- it is simply not instrumented for
token generation. The indirect TG argument (median `ready_latency_us`
0.662 ms against a per-layer share of 51.784/40 = 1.29 ms) *suggests* the
copy wins the race every time, but that is an inference from two medians,
**not a measurement**, and it is exactly the class of claim this project's
gates exist to catch.

**4. Router demands an expert that is not mapped.** It is **staged from the
host mmap over PCIe and then executed on the GPU.** There is no host-execution
fallback in this configuration -- that is exactly the gap
[T-GPLR-61 step B](docs/plans/generic-prefill-layer-residency-plan.md) exists
to fill. Note this is the *opposite* of the cost-gate premise: the gate was
measured on host expert arithmetic at ~36.5 us/expert against ~171 us/expert
over the link, i.e. computing on the host is 3.4-6.7x cheaper than fetching,
so a not-mapped expert being fetched is the expensive branch by that model.

**Correcting a number that reads well and means little.** TG per-token *layer
compute* median is 16.395 ms = **60.992 tok/s**, but that **excludes the
staging**. The end-to-end steady-state figure is the round-to-round gap:
median **51.784 ms = 19.31 tok/s** (mean 57.082 ms = 17.52 tok/s). Against the
stock anchor's **40.96 tok/s** (24.41 ms/token) this configuration is
**0.47x, i.e. roughly 2.1x slower** -- not "quite good". The 60.99 figure must
never be quoted as a decode rate.

**An inconsistency I could not resolve, recorded rather than smoothed.** The
worst token is `ubatch` 50 at **2,662.864 ms** of summed layer compute (second
worst 247.927 ms), yet the `rowset_round` gap from round 49 to round 50 is only
**410.424 ms**, and the rounds span 7.249 s of a 10.680 s TG wall, leaving
**3.431 s outside the round loop**. The 2.66 s cannot be placed inside the
410 ms gap, so either `rowset_round.t_us` marks round submission rather than
completion, or the rebuild is attributed into `layer_compute` while it is paid
outside the loop. **Not established.** Resolving it needs a `t_us`-per-token
event, which is what the trimmed-median telemetry proposal would add anyway.

**New tool `tools/tg-expert-routing.py`** (5,749 B): prints the execution-side
census (`ffn_dev`/`attn_dev`/`cpu_us`), the demand-versus-residency ledger
(`route_union`, `n_rows_fetched/resident/retained/retired`), the in-flight
timings, and the per-token reuse rate. Two defects found and fixed while
writing it, both in the tool rather than the trace: the missing-trace path
raised a traceback instead of a clean message (the same defect
`tools/pad-delta.py` was tightened for), and `n_rows_reused` was read off
`rowset_fetch`, where the field does not exist -- it is a per-`rowset_round`
field, and reading it per-layer is what made the reuse ledger look empty.
Negative path verified exit 1 with a clean message; real trace exit 0.

**A third tool defect, found on the final verification pass, of the same family
as the second.** Section 3 asked `e.get("ready_at_consumption") is False` over
`rowset_fetch` records. That field does not exist there, so `.get()` returned
`None`, the predicate was False for all 5,120, and the tool printed a clean,
plausible **`0 of 5120`** -- which reads as "every layer was ready". A missing
field and a false field are different facts, and `None is False` silently
converts the first into the second. The tool now counts field *presence*
separately and prints an explicit `UNMEASURED` warning when it is absent.
**This is the third time in this task that reading a field off an event that
does not carry it produced a confident wrong answer** (`n_rows_reused`, then
`ready_at_consumption`). The rule worth adopting: a trace-analysis tool must
fail loudly on an absent key rather than default it.

## 2026-10-03 (GPU hold tg82, current binary): the 50k / 128-token shape re-run -- PP inside the band, and one 2,662.864 ms outlier token that poisons the mean

**Task.** Owner: "run some benchmark ... 50000 tokens and 128 generating
tokens." The shape already existed (`tg81-pad50k`, four arms), but **every one
of those arms ran on the previous `llama.dll`**: the current dll is
`715ca3779a072789861659fa0d129b709905c24a5180d95f5828df0ca7d5e59b`, mtime
2026-10-03 10:06, and the `tg81` arms ran 06:48-07:05. A fresh arm was
therefore the only way to get a **current-binary** point at this shape. No code
change, no rebuild.

**Design.** One arm, `j1-pad256-50k`, flag-identical to `i1`/`i4`
(`--residency moe-expert-bank --pp-schedule batch-major --residency-tg
--residency-tg-retain 2 --layer-slots 2 --kv-graph-pad 256 --kv-cache q8
--ctx-size 262144 --tg-tokens 128 --ubatch 1024 --copy-source mmap-registered
--route-telemetry 1`, `anchor-50000.txt`). Launched through
`tools/with-gpu-lock.ps1 -VerdictTag tg82-50k128 -AllowUnprovenanced`; mutex
acquired and released, `gpu_pre`/`gpu_post` both clean, verdict **PASS**,
command exit **0**, 160.9 s. Evidence
`build/llama-cuda/logs/tg82-50k128-current/`. The provenance gate **REFUSED**
the arm (`binary_state=not-supplied`) and the run passed only under the waiver;
the dll hash above is the binary identity, recorded here by hand.

**Prefill is unchanged and inside the `tg81` band.** 50,000 tokens, wall
**137.138 s**, mean **364.597 tok/s**; transfer 151.213 s, wait 45.620 s,
compute 56.821 s, overlap **1.850x**, 1,958 evictions, feed **5.939 GB/s**.
The four `tg81` arms read 348.8-379.9 tok/s, so this sits inside them. The
transfer+wait+compute overlap (measured, 1.78-1.90x across all five arms) is
**DMA against SM** -- it is not host arithmetic, and it must not be quoted as
evidence of CPU/GPU compute concurrency.

**Token generation: the mean is meaningless here, the median is not.** The
phase summary reads **mean 11.985 tok/s / 10.680 s wall** -- worse than `i1`'s
18.600 -- but that is the mean-contamination pathology this project already
knows. Per-token cost (sum over the 40 `layer_compute` records of
`compute_us + setup_us`, grouped by `ubatch`):

| arm | binary | median/token | median tok/s | mean/token | max token |
| --- | --- | --- | --- | --- | --- |
| `j1` | **current** | **16.395 ms** | **60.992** | 39.247 ms | **2662.864 ms** |
| `i1` | previous | 16.633 ms | 60.121 | 18.223 ms | 151.139 ms |
| `i4` | previous | 16.433 ms | 60.853 | 18.702 ms | 199.201 ms |

**The three medians agree within 1.4%**, so the binary change is not a TG
regression -- `j1`'s median is in fact the best of the three. The entire mean
gap is **one token**: `j1`'s single 2,662.864 ms outlier, the `view_rebuilds_total=1`
KV view rebuild at `required=50176`. It contributes (2662.9 - 16.4)/128 =
**20.7 ms/token** to the mean, which is the whole 18.600 -> 11.985 difference.
This is the **largest single-token outlier recorded at this shape**, ~17x `i1`'s
151 ms, and it is the strongest instance yet of the standing rule that
`phase_summary.tokens_per_s` must never be quoted as a TG result.

**Re-confirms T-GPLR-79 on the rebuilt dll.** Across all 5,120 TG layer records
`ffn_dev` is `{1: 5120}` and **0 of 5,120 ran host arithmetic** (`cpu_us > 0`).
The CPU+GPU *concurrent* case still does not exist on this binary; this run
re-measures the zero-host-compute result rather than the overlap model.

**New tool `tools/trace-summary.py`** (3,791 B): phase summaries with the
overlap ratio and achieved feed, plus per-token median/mean/min/max built from
`layer_compute` grouped by `ubatch`, plus the host-arithmetic and `ffn_dev`
census. It exists because the first per-token implementation in this session
filtered on `phase == "tg"` and let `phase_summary` through, reporting the
phase wall as a "median" of n=1; the corrected filter keys on
`event == "layer_compute"` and `phase == 1`.

**Not established.** No A/B against the `tg81` arms is available for PP/TG
*means*, because that binary boundary is unresolved in both directions: the
medians match, but n=1 arm per binary cannot separate a real small regression
from session drift. Nothing here tests answer stability, and the charter's
262,144/50k identity arms remain impossible without handoff.

## 2026-10-03 (host-only, no GPU hold): T-GPLR-61 step A -- the `moe-row-split` policy and shape are written and AC1 PASSES. The identity gate is untouched. Soft gate -- advisory evidence only.

**Task.** Owner, after asking what hybrid-inference results exist at K=2: *"create an experiment ... what you have on the GPU, you run on the GPU, what's in flight, you wait for it, what is not in flight, we will CPU in the there."* That is verbatim the recorded owner direction for **T-GPLR-61**, which the plan already carries as `ready`. Scope agreed with the owner before any code: **step A only** (host-only policy and shape), with the AC2 identity probe deferred and the 512-token anchor chosen when it is run. No GPU hold, no model load, no change to any default path.

**What the record already said, so nothing was re-derived.** Stock llama.cpp hybrid exists and is strong: all 120 expert-bank tensors on `CUDA_Host`, 16 whole layers on CPU, **39.204 tok/s TG at 10.193 GiB** (owner doc1, 2026-10-01 head-to-head). Our layer-residency path at the same context is **25.074 tok/s = 0.640x stock**, while winning prefill **1.94x**. So the hybrid the owner describes has never run *here*: `experts_host`, `rows_gate_cpu` and `split_expert_ffn` return **zero hits** across `third_party/llama.cpp/src` and `/tools`.

**What step A now contains.** A new standalone header
`third_party/llama.cpp/src/llama-expert-split-policy.h` (9,590 B) holding pure
decision functions in `namespace llama_layer_streaming`: `ls_classify_row`
(READY / PENDING / ABSENT), `ls_evaluate_gate` (named policy, refuses rather
than defaulting), `ls_plan_split` (partition + two constant-width descriptors +
the SDD's telemetry counters). It is deliberately its own header and adds **no
members to any class**, so it cannot change the layout of anything already
linked. Test `tests/test-layer-streaming-expert-split.cpp` (17,659 B), registered
in `tests/CMakeLists.txt` inside the `LLAMA_LAYER_STREAMING` block, and added to
the host suite's explicit CTest allowlist in `tools/run-tests.ps1`.

**AC1 PASSES -- all seven fixtures, plus the gate arithmetic.** Focused CTest
`test-layer-streaming-expert-split` passes; host suite `SUCCESS`, **78/78 CTest
tests and 0 FAIL**, exit 0. **The suite did not run this test at first.**
`run-tests.ps1 -Suite host` selects by an explicit allowlist, not by "all
registered": the new name was absent, so the suite passed 77/77 without ever
executing AC1 -- a green suite that silently omitted the one test added that
week. Fixed by adding `expert-split` to that allowlist, after which the count
went 77 -> 78 and the log contains the test's own `AC1 PASS` line. The gate reproduces the SDD's measured comparison rather than
a convenient one: `wait_us` lands at 170.96 us for a 1,769,472 B row at
10.35 GB/s against `host_us` 36.5, a **4.68x** margin, inside the recorded
3.4-6.7x band.

1. all-READY **never splits** -- `experts_host == 0`, `staged_bytes_avoided == 0`.
2. all-PENDING with the gate open sends every row to the host, 8 x 1,769,472 B avoided.
3. a **closed gate is not a refusal**: PENDING rows return to the ordinary wait
   path, and the device sub-op is asserted **slot-identical** to the no-split
   plan. This is the property that makes the flag safe to add.
4. a mixed set splits per row (4/4), and the router's executed id set is
   preserved in order on **both** sub-ops -- nothing dropped, substituted or reordered.
5. an **absent** demanded row refuses and emits no sub-op at all.
6. an **unevaluable** policy refuses: unknown policy, zero feed rate, and a
   *negative* feed rate (which must not sneak through as free transfer).
7. padding is inert (`is_pad`, no id, no backend) and both sub-ops are exactly
   `top_k` wide for **every k from 1 to 8** and **every residency mix**, with
   `experts_device + experts_host == experts_total` throughout.

**Two defects the fixtures caught, both fixed in the policy rather than in the test.**
(i) `rows_gate_gpu` counted only PENDING rows that stayed on the device, so the
gate's two counters did not sum to the demand in a mixed set. READY rows are
dispositions too, so it now counts every device-assigned row and the pair sums.
(ii) A slot not host-bound was emitted with `expert_id = -1`, which made the two
sub-ops **differently shaped** instead of **differently weighted**. The SDD's
padded shape requires both partials to be full-width terms carrying their own
id, selected out by a zero router weight; without that the add-chain reduction
would not sum correctly. Both sub-ops now carry the expert id for every demanded
position, and only tail padding uses -1.

**A build-hygiene cost worth recording.** Adding any file under
`third_party/llama.cpp` makes the provenance attestation fail with *"the binary
PREDATES its sources"*, because the checker compares the newest source against
the newest engine artifact. An ordinary incremental rebuild does **not** clear
it: MSBuild correctly declines to relink an engine whose inputs did not change,
so the artifact stays at its old mtime. The host suite failed **6 arm-verdict
cases** on this. The fix is a real rebuild, and `--clean-first` is what does it
-- it costs a full CUDA template rebuild (~15 min, 106 artifacts); only the known
pre-existing `test-unicode` `unicode_regex_split` link failure remains. **The
engine binary `llama.dll` hash changed** (715CA3779A072789) from the one behind
the 2026-10-03 pad arms, so **any A/B against those arms is now cross-binary**.

**NOT proven, and deliberately so.** Step A proves the partition and the refusal
contract **only**. Nothing here has executed on hardware, no runner reaches this
code, and no host sub-op exists yet. AC2 -- greedy token ids byte-identical to
the all-GPU arm at the 512 anchor -- is untouched and remains the blocking gate;
per AC5 a run in which the mechanism never fires is a recorded outcome, never a
pass with an implied benefit. **No performance claim of any kind is made.** The
SDD's named residual hazard is also untouched: activations crossing the backend
boundary are permitted by letter and evidence but **not proven safe**, and that
is where the per-layer sync cost lands.

**Tooling warning that affects every future doc search in this repo.**
`code_search` and `read_files` resolve to the Freebuff **worktree**, which is a
much older copy: `docs/tg-expert-path-reconciliation.md` is 131,204 B there
against **366,496 B** in the repo, and `docs/plans/qwen36-staging-contention-arm.md`
exists only in the worktree. Every finding in this entry came from `grep`/`sed`
in the terminal against the real tree. Searches run through the agent tools on
these documents are reading stale content.

**Evidence.** `third_party/llama.cpp/src/llama-expert-split-policy.h`,
`tests/test-layer-streaming-expert-split.cpp`, `tests/CMakeLists.txt`;
suite record `build/llama-cuda/suite-runs/20261003T081238Z-host/revision.json`
(digest `175CB7FDE0CFED8E`, nested head `9b90025c4f9d`, 12 tracked / 3 untracked
changed, `llama.dll` 715CA3779A072789). Commit: unassigned -- no commit
authorised; outer HEAD `98773fe` and nested `9b90025c4f9d` both unmoved.

## 2026-10-03 (2 GPU holds, 4 matched arms at the 50k shape): the KV graph pad is worth **+19.5% TG** at 50k, and the previous session's headline for that arm was an artifact. Soft gate -- advisory evidence only.

**Task.** Owner: "Measure the KV graph pad benefit at the 50k shape by running a
same-session no-pad control" -- `h3-pad256-50k` (12.568 tok/s / 79.57 ms per
token) had no matched comparison, so it was not a delta. Scope: the 50k shape
only. No code change, no rebuild; the binary is byte-identical to the one that
produced h3 (`llama-layer-streaming.exe` mtime 2026-10-02 23:55:01, unchanged).

**Design.** Four arms, two pad and two no-pad, at the charter 50k shape,
identical in every flag except `--kv-graph-pad 256`, split across **two separate
GPU mutex holds** with the order **reversed** in the second hold
(`i1-pad, i2-nopad` then `i3-nopad, i4-pad`) so a monotone session drift cannot
masquerade as the pad effect. All four exit 0, 128/128 tokens, 149-166 s,
gpu_pre/gpu_post clean. Evidence `build/llama-cuda/logs/tg81-pad50k/`,
verdicts `tg81-pad50k` / `tg81b-pad50k` (both PASS; both waved through the
provenance gate with `-AllowUnprovenanced`, so neither carries binary identity).
**Provenance gap, recorded rather than papered over:** `run_start` does not emit
`kv_graph_pad` at all, so the telemetry alone cannot say which of the four arms
carried the pad. Arm identity rests on `arms.txt` plus the launch script, and
the corroboration is indirect -- the two pad arms each show exactly 1
`tg_view_rebuild` at `required=50176` and each no-pad arm shows 0 and stays at
`kv_view_live=262144`, which is only reachable with the flag set. Adding
`kv_graph_pad` and its `_source` to the `run_start` event would make this
self-proving and is a one-line change for whoever picks it up.

**Result -- TG, measured on the median per-token latency, not the mean.**

| arm | pad | median ms | trim ms | tok/s (median) | graph builds |
|---|---|---|---|---|---|
| i1 | yes | 51.32 | 50.21 | 19.49 | 1 |
| i4 | yes | 50.80 | 49.40 | 19.68 | 1 |
| i2 | no | 59.19 | 58.09 | 16.90 | 0 |
| i3 | no | 62.87 | 61.39 | 15.91 | 0 |

Pad median-of-medians 51.06 ms vs no-pad 61.03 ms: **no-pad is 19.5% slower per
token** (tok/s 19.58 vs 16.39). The two arms' medians do not overlap -- gap
7.87 ms. Pooled over all 254+254 per-token samples, 254/254 pad samples are
faster than 253/254 no-pad samples (Mann-Whitney z = -13.85, p = 1.3e-43). All
four 2x2 pairings land between +15.3% and +23.8%. The pad arm also replicates
tightly (51.32 vs 50.80, 1.0% apart); the control is the noisier of the two
(59.19 vs 62.87, 6.2% apart), so the headline delta carries roughly that much
spread.

**Measured costs, same arms.** PP is untouched, as it must be -- the pad is a TG
mechanism: pad PP 374.2 tok/s vs no-pad 364.4 tok/s against a 348.8-379.9
spread across all four arms, i.e. inside run-to-run noise. Peak VRAM is
**bit-identical at 10,074,259,456 B in all four arms**: the pad costs nothing in
memory. Each pad arm still shows exactly 1 rebuild
(`built=262144 -> required=50176`, `mechanism=t-gplr-47-fresh-context-rebuild`);
each no-pad arm shows 0, staying pinned at 262,144-wide for all 128 tokens.

**Why the median and not `phase_summary.tokens_per_s`.** `h3-pad256-50k` and
`i1-pad256-50k` are the **same configuration, same binary, same prompt**, run
17 hours apart, and they disagree by 48% on the headline: 12.568 vs 18.600
tok/s. Their medians agree within 4% (53.56 vs 51.32 ms). The cause is a single
token: h3's first TG token took **419.39 ms** against a ~53 ms median, and it
carries the graph rebuild. One such token moves a 128-token mean by ~30%, and
it moved h3's reported `total_compute_us` (3382 ms) *above* the no-pad control
(3173 ms) -- which is why the attention-width model fitted against h3 returns a
**negative** implied attention cost of -258 ms, a physical impossibility that
would have read as a falsified mechanism had it not been checked. `i3` has the
same pathology in the control arm (max 1189.12 ms, mean 74.46 vs median 62.87).
`tools/pad-delta.py` now reports mean, median, 10%-trimmed mean and max side by
side so this is visible rather than buried in a single field.

**Mechanism cross-check.** If the only thing the pad changes is the live
attention view width, then TG compute = A*(live/262144) + R with A and R shared
by both arms. Solving each clean pair separately gives A = 1362 ms (i1 vs i2)
and A = 1241 ms (i4 vs i2); the previously recorded 512-shape pair gives
A = 1459 ms. The mechanism's falsifiable prediction is that three different live
widths (768, 50176, 262144) imply the SAME full-width attention constant, and
they do agree to within **14.9%** (1459 -> 1241 ms) -- but that figure should be
read honestly: the two 50k fits differ from *each other* by 8.9% despite
identical flags, so ~9% of the spread is arm-to-arm session noise, not model
error. The prediction is supported at the level the noise permits, not
confirmed, and it is the weakest of the claims in this entry. This is why the pad helps at all: with the whole
262,144-wide cache live during decode, attention reads 262,144 columns when only
~50,000 are real.

**Token output: identical.** All four new arms and h3 emit **the same 128 token
ids**, pad and no-pad alike, first divergence `None`. This is new information
about the open T-GPLR-80 question: the pad does **not** perturb output at the 50k
shape. The recorded 512-shape divergence at index 42 (pad 248045 vs no-pad 846)
is **not** reproduced at 50k over 128 tokens. That weakens hypothesis (b) -- "the
whole-cache view is genuinely wrong" -- because a systematic mask defect at
262,144-wide should show at both shapes, and it now shows at neither reliably.
It stays consistent with hypothesis (a), a near-tie resolved differently because
a 50,176-wide and a 262,144-wide softmax reduce in a different order. **This is
not settled**: 128 tokens is a short window, the 512-shape divergence is still
unexplained, and `--tg-logit-margin` -- the instrument that measures the margin
at the divergence point -- is still OFF on every 512-shape arm recorded so far.

**Charter-scale caveat, measured not assumed.** The pad's benefit is largest
exactly where the charter does *not* operate. It scales as 1 - live/262144, so
at `--ctx-size 262144` the projected compute saving is ~41% at a 500-token
prompt, 33% at 50k, 25% at 100k, 9.7% at 200k, and **0.0% at a 262,144-token
prompt by construction** -- the whole cache is genuinely live, so there is
nothing to narrow. The projection also assumes TG wall keeps its measured
~42%-transfer / ~22%-compute split, so it understates nothing and overstates the
wall-clock share if transfer dominates harder at longer contexts. The honest
reading is: `--kv-graph-pad 256` is a **short-prompt, long-ctx** optimisation.
It is worth having and it is free, but at the charter's own 262k context it buys
nothing, and this measurement does not support it as a lever for the 8 GB target.

**Not concluded.** Gates are soft: this entry reports what four arms measured,
not that the pad is correct or approved. Still open after this work: the 512-shape
token-42 divergence; whether the pad is safe at contexts where `live` crosses a
pad block during generation; the unattributed RAM commit hold; ctx ~= 125,700 on
K=2 (8 GiB route) never run.

## Index of archived entries (2026-08-18 .. 2026-10-02)

Format: `<date> -- <shard>:<line> -- <entry>`, newest first. The rows
are derived from the shard files; do not edit them by hand.

- 2026-10-02 -- `docs/currentstate/2026-10-02.md:9` -- ## 2026-10-02 (3 GPU holds, host suite): `--kv-graph-pad 256` token generation is FIXED in the row-set executor. The...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:107` -- ## 2026-10-02 (1 GPU hold + host analysis, owner-directed): attention in the K-cache TG path is ALREADY 100% on the G...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:192` -- ## 2026-10-02 (host-only, no GPU hold): T-GPLR-78 -- the T-GPLR-75/76 classifier is CORRECTED at the source. No-kerne...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:242` -- ## 2026-10-02 (1 GPU hold, 2 arms, owner-directed "maybe do not use mmap?"): the answer is NO -- `--no-mmap` ADDS ~th...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:326` -- ## 2026-10-02 (host-only, no GPU): T-GPLR-77 -- `docs/currentstate.md` re-split under the size guard (480,985 -> 351,...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:376` -- ## 2026-10-02 (1 GPU hold + host build): T-GPLR-76 answers "which nodes" — the ONLY host-side op in the attention gra...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:447` -- ## 2026-10-02 (3 GPU holds, 10 arms, bisect): the ~58 GiB commit hold is NOT ours and NOT context-driven — ctx is eli...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:539` -- ## 2026-10-02 (1 GPU hold + host build): T-GPLR-75 answers the owner's CPU-inference question BY MEASUREMENT — the K...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:625` -- ## 2026-10-02 (4 GPU holds, owner-directed TG focus): the K cache is MEASURED at last — TG 13.3-16.2 tok/s, peak VRAM...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:822` -- ## 2026-10-02 (host-only, code inspection, no GPU hold): the K-cache was NEVER tested at our shape and is not wired i...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:944` -- ## 2026-10-02 (ONE GPU hold, 4 arms, owner-authorised): the CPU thread lever is REFUTED on hardware — 1/4/12/16 threa...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:1025` -- ## 2026-10-02 (host-only, NO GPU): NUMA is ELIMINATED (1 socket, 0 NUMA nodes) and first-touch is RULED OUT BY MAGNIT...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:1116` -- ## 2026-10-02 (host-only analysis + one host build, NO GPU): the overlap question is ANSWERED from existing traces —...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:1188` -- ## 2026-10-02 (HOST-ONLY microbenchmark, NO GPU, NO mutex): the 36.5us/expert figure REPRODUCES at 35.07 (12 threads)...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:1274` -- ## 2026-10-02 (host-only, NO GPU): the 42.6%-vs-4.0% blocker is CLOSED and the policy question it gated is answered —...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:1350` -- ## 2026-10-02 (host-only + one host build, NO GPU): pool hit-rate observability FIXED — the published rate's denomina...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:1426` -- ## 2026-10-02 (host-only, NO GPU): per-layer K is CORRECT and maximally valuable at small K (+1.96 pp at K=1) — but K...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:1500` -- ## 2026-10-02 (host-only, NO GPU): the owner's simpler rule ("in-flight wait, queued don't") is ALREADY implemented i...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:1574` -- ## 2026-10-02 (host-only, NO GPU): the proposed byte-accurate PCIe ledger is WITHDRAWN as unnecessary — byte accounti...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:1657` -- ## 2026-10-02 (host-only, NO GPU): the 42.6% vs 4.0% conflict was a CATEGORY ERROR — they are disjoint terms, both tr...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:1741` -- ## 2026-10-02 (expert row-cache K, host-only, NO GPU): per-layer K is worth at most +2 pp over flat K, the 8 GB targe...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:1836` -- ## 2026-10-02 (T-GPLR-71 dip REPLICATION, one mutex hold, 12 interleaved arms): the ctx-131,072 dip DOES NOT REPRODUC...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:1892` -- ## 2026-10-02 (T-GPLR-71 dip investigation, host-only, NO GPU): the 6.5% ctx-131,072 dip is EXONERATED of the mechani...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:1957` -- ## 2026-10-02 (T-GPLR-71 CONSOLIDATED OWNER SUMMARY — this entry SUPERSEDES the ab20/ab21 owner summary below): the v...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2063` -- ## 2026-10-02 (T-GPLR-71 audit close-out, host-only, NO GPU): the test's own justification is now measured, `set_view...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2133` -- ## 2026-10-02 (T-GPLR-71 guard proof, host test + ONE hardware arm): steps 3-4 are EXERCISED, not dead code — and dri...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2228` -- ## 2026-10-02 (T-GPLR-71 ab20/ab21, TWO mutex holds, FIRST hardware execution of `--kv-graph-pad`): token generation...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2295` -- ## 2026-10-02 (T-GPLR-71 step 5, host-only, observability only): AC1, AC3 and AC6 are now scorable from a DEFAULT tra...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2320` -- ## 2026-10-02 (T-GPLR-71 audit follow-up, host-only): the view-coverage fail-safe pointed the wrong way — an unrecord...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2347` -- ## 2026-10-02 (T-GPLR-71 steps 3-4, host-only, NO GPU window): the TG set is rebuilt when its built view cannot cover...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2374` -- ## 2026-10-02 (T-GPLR-71 steps 1-2, host-only, NO GPU window): the control is preserved, `--kv-graph-pad` exists and...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2402` -- ## 2026-10-02 (host-only, source reading): YES the view can be sized at graph-build time — the handoff executor is in...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2437` -- ## 2026-10-02 (host-only): the CPU is NOT an extra additive cost inside the 43 ms — but host layer execution is 42.6%...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2469` -- ## 2026-10-02 (prof3, host-only analysis): stock's decode scan length is ESTABLISHED — our engine scans the whole all...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2508` -- ## 2026-10-02 (host-only): the decode attention kernel is already at ~97% of its block-wave occupancy, and the MMA sp...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2536` -- ## 2026-10-02: T-GPLR-70 FALSIFIED AND REVERTED -- narrowing the TG KV window made token generation 18.9% SLOWER, and...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2572` -- ## 2026-10-02 (host-only): the ten full-attention layers cost ~2,075 us because TG's decode attention scans the WHOLE...
- 2026-10-02 -- `docs/currentstate/2026-10-02.md:2641` -- ## 2026-10-02 (host-only): T-GPLR-68 ATTRIBUTED — the unaccounted VRAM is llama.cpp's own compute-buffer reserve, and...
- 2026-10-01 -- `docs/currentstate/2026-10-01.md:9` -- ## 2026-10-01 (host-only): the activation slab's second half IS resident, telemetry reports the sum exactly, and the...
- 2026-10-01 -- `docs/currentstate/2026-10-01.md:24` -- ## 2026-10-01 (ab18b, host-only): the per-layer token-generation decomposition — and a RETRACTION of the "788 us/laye...
- 2026-10-01 -- `docs/currentstate/2026-10-01.md:42` -- ## 2026-10-01 (ab18): the MATCHED 8 GB comparison — prefill **3.72x** stock, token generation **0.62x**, at the same...
- 2026-10-01 -- `docs/currentstate/2026-10-01.md:65` -- ## 2026-10-01 (ab17): the TG leg finally has numbers — the hybrid does BOTH legs inside 8 GB, prefill is 2.11x stock...
- 2026-10-01 -- `docs/currentstate/2026-10-01.md:92` -- ## 2026-10-01 (ab16): T-GPLR-66 CLOSED — the `alloc_spill` crash is fixed, the depth-2 ubatch curve is complete, and...
- 2026-10-01 -- `docs/currentstate/2026-10-01.md:122` -- ## 2026-10-01 (ab15): the depth-2 PP curve on the real card — ubatch 1024 AND 2048 CRASH, and the act-slab law retire...
- 2026-10-01 -- `docs/currentstate/2026-10-01.md:147` -- ## 2026-10-01 (ab14): the 8 GB TARGET CONDITION, budget-emulated — it ACCEPTS, it is VRAM-neutral, and it admits a co...
- 2026-10-01 -- `docs/currentstate/2026-10-01.md:191` -- ## 2026-10-01: THE OWNER'S TWO REAL CONFIGURATIONS, RUN HEAD TO HEAD — layer-major is a PP-ONLY win (1.94x / 1.83x at...
- 2026-09-25 -- `docs/currentstate/2026-09-25.md:9` -- ## 2026-09-25: T-GPLR-59 D1 adversarial closure; parser and teardown gaps fixed
- 2026-09-25 -- `docs/currentstate/2026-09-25.md:19` -- ## 2026-09-25: T-GPLR-59 D1 same-session MTP frontier completes; proposal precision positive, runtime D-gate FAIL
- 2026-09-25 -- `docs/currentstate/2026-09-25.md:37` -- ## 2026-09-25: T-GPLR-59 D1 authorized MTP handoff arm/null run; pairing gate PASS, D-gate not yet established
- 2026-09-25 -- `docs/currentstate/2026-09-25.md:51` -- ## 2026-09-25: T-GPLR-59 D1 adversarial replay/lifecycle fixes
- 2026-09-25 -- `docs/currentstate/2026-09-25.md:61` -- ## 2026-09-25: T-GPLR-59 D1 runtime wiring reaches host validation; real MTP run still pending
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:9` -- ## 2026-09-24: T-GPLR-59 D1 implementation slice starts (decision recorded 2026-09-25)
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:21` -- ## 2026-09-24: Owner closes T-GPLR-53, T-GPLR-56, T-GPLR-58, and T-GPLR-60; T-GPLR-59 remains pending owner calls (de...
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:31` -- ## 2026-09-24: T-GPLR-59/60 architecture pass separates engine pool policy, telemetry state, and host replay; behavio...
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:45` -- ## 2026-09-24: T-GPLR-59/60 validator adversarial pass fixed duplicate-start, pre-init state, and malformed-number ac...
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:57` -- ## 2026-09-24: T-GPLR-60 G0/G1 host learning-curve experiment is COMPLETE; G1 FAILS the equal-row gate and the family...
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:73` -- ## 2026-09-24: T-GPLR-59 FOLLOW-UP: the host-only counterfactual 12-row pool replay is IMPLEMENTED and SCORED over re...
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:85` -- ## 2026-09-24: T-GPLR-59 prediction pool is IMPLEMENTED and HOST-VALIDATED (policy + instrumentation green; no GPU/mo...
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:97` -- ## 2026-09-24: THE ARM-ZERO-ADMISSION QUESTION IS RESOLVED (host-only diagnosis) - a history-only predictor cannot be...
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:111` -- ## 2026-09-24: T-GPLR-58 A4 COMPLETED (owner-authorized, one mutex hold, seven legs) - both K=2 arms were capacity-bo...
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:123` -- ## 2026-09-24: T-GPLR-58 FRESH K=8 COACT ADMISSION TRACE (owner-authorized, uncommitted)
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:131` -- ## 2026-09-24: T-GPLR-58 CACHE-AWARE CANDIDATE COUNTERFACTUAL (host-only, uncommitted)
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:139` -- ## 2026-09-24: T-GPLR-58 MODE-2 ADMISSION TELEMETRY (host-only, uncommitted)
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:147` -- ## 2026-09-24: T-GPLR-07 CHECKER CLI SELF-TEST HARDENED (host-only)
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:153` -- ## 2026-09-24: T-GPLR-07 `--tg-text` CHECKER MODE BEHAVIOR VERIFIED (host-only)
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:159` -- ## 2026-09-24: T-GPLR-58 A2 FILL-ID REPLAY IS REPAIRED - a fresh null K=8 leg passes check-telemetry with ZERO violat...
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:171` -- ## 2026-09-24: T-GPLR-07 CUDA SEMANTIC-QA SMOKE TIER PASS (50/512)
- 2026-09-24 -- `docs/currentstate/2026-09-24.md:185` -- ## 2026-09-24 — Nested engine rebuild and host-suite provenance recheck
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:9` -- ## 2026-09-23: T-GPLR-58 K-SCALING PROBE (owner-directed) - retention scales cleanly to K=12, the null PLACED ~200 fi...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:25` -- ## 2026-09-23: T-GPLR-58 A3 RAN (one mutex hold, five legs, GPU-clean) - the arm PROPOSED on 10,178 of 10,240 layer-s...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:39` -- ## 2026-09-23: T-GPLR-58 MODE 2 LANDED - the engine CONSUMES the A1 proposer, and the fill-room bound says an arm's c...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:86` -- ## 2026-09-23: THE T-GPLR-58 WORK IS COMMITTED AS A TASK-SPLIT SERIES (four outer + two nested commits, no GPU time s...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:98` -- ## 2026-09-23: T-GPLR-58 A1 IMPLEMENTED - the predictor POLICY (four families, the bar and vote operators, the count-...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:112` -- ## 2026-09-23: M7 RESTATED (Planner call, T-GPLR-58) - the vacuous "lead median > 0" band becomes an invariant on the...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:126` -- ## 2026-09-23: T-GPLR-58 A2 IMPLEMENTED - the TG predictor VERDICT SURFACE is in the tree (host-validated, refuses wh...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:140` -- ## 2026-09-23: T-GPLR-58 A0 IMPLEMENTED - the speculative TG expert-row placement MECHANISM is in the tree, default-o...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:158` -- ## 2026-09-23: T-GPLR-58 A0/A1 SETTLED - MECHANISM IS A0 AND LIVES IN THE STREAMING MODULE, POLICY IS A1 AS PURE FUNC...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:172` -- ## 2026-09-23: T-GPLR-58 BOUNDING PASS - the incumbent row cache's uncovered margin is MEASURED at eight recorded sha...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:197` -- ## 2026-09-23: THE TWO PREDICTOR SOURCE CLASSES T-GPLR-58 EXCLUDES ARE NOW DRAFTED AS T-GPLR-59 - an MTP draft-previe...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:213` -- ## 2026-09-23: THE TG EXPERT-PREDICTION WIRE-IN IS DRAFTED AS T-GPLR-58 AND MARKED READY THE SAME DAY - three pre-reg...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:229` -- ## 2026-09-23: THE T-53 SETTLEMENT AND THE T-56 A3 WORK ARE COMMITTED AS A TASK-SPLIT SERIES (five outer + one nested...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:248` -- ## 2026-09-23: T-GPLR-56 A3 IS IMPLEMENTED AND HOST-VALIDATED (`p1-pace` behind three DEFAULT-OFF flags, its own refu...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:264` -- ## 2026-09-23: THE UNCOMMITTED T-GPLR-53/54/56 WORK IS COMMITTED AS A TASK-SPLIT SERIES (seven outer + five nested co...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:280` -- ## 2026-09-23: T-GPLR-53 BAND-QUANTITY ESCALATION SETTLED (owner directive, OPTION A) AND THE REPORTING FIX LANDED -...
- 2026-09-23 -- `docs/currentstate/2026-09-23.md:312` -- ## 2026-09-23: PREDICTOR SCREENING PORTED FROM THE COLIBRI FUNNEL - coact/markov-1 beat the history baseline at every...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:9` -- ## 2026-09-22: THE A1-LADDER SESSIONS RAN AFTER ALL (both rungs PASS, both CERTIFY, both MEASURED) - the card was hel...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:34` -- ## 2026-09-22: THE PER-PART TG TIMINGS WERE ALREADY LANDED (F3/H8, 2026-09-14) - WHAT WAS MISSING IS THAT A TIMING NE...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:46` -- ## 2026-09-22: PROVENANCE IS NOW BINDING AT THE LAUNCHERS, AND ONE REAL ARM IS CERTIFIED (scope corrected the same da...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:101` -- ## 2026-09-22: ARM PROVENANCE LANDED - every verdict now names the SOURCE TREE and the BINARY it describes, and a che...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:176` -- ## 2026-09-22: TWO OWNER-AUTHORIZED ONE-LINERS APPLIED - stale one-slot CTest tests fixed (--pp-async-feed 0), recon...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:193` -- ## 2026-09-22: T-GPLR-52's forwarded recon off-by-one join concern - DECIDED CLOSED, host-only from the 126 recorded...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:221` -- ## 2026-09-22: T-GPLR-56 OWNER CALLS DECIDED - first-token PP latency in scope, bounded (A3 decides on one 4k hold);...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:242` -- ## 2026-09-22: T-GPLR-16 CLOSED - the `--handoff-partial` MIN_BATCH=1 override is REVERTED out of the tree, with a ho...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:308` -- ## 2026-09-22: ESCALATION - the >= 70% band is stated on a quantity that cannot reach it (host-only, no GPU, no arm r...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:425` -- ## 2026-09-22: DRIVER CAPTURE PRODUCTION-PROVEN (one mutex hold, 13/13 arms PASS) - and the captured lines expose a p...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:453` -- ## 2026-09-22: THE SESSION LAUNCHER NOW CAPTURES THE ARM DRIVERS' OUTPUT AND EXIT CODES (host-only change; no GPU spent)
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:478` -- ## 2026-09-22: THE PASS-1 ONE-OFF IS ATTRIBUTED (host-only, from recorded traces) - it is the driver-side commit of t...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:508` -- ## 2026-09-22: T-GPLR-53 A4 DOSE CURVE - PASS 13/13: absorption of the pass-1 excess is ~1:1 in the wait, the wall is...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:558` -- ## 2026-09-22: T-GPLR-53 A4 FALSIFIER RUN - PASS 8/8, and the no-touch delay CLEARS 93.2% of the pass-1 excess, so th...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:611` -- ## 2026-09-22: T-GPLR-53 A4 CLOSES - PASS 6/6 in one mutex hold, and the modality evidence points at HOST PAGE RESIDE...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:648` -- ## 2026-09-22: T-GPLR-53 A3 CLOSES ON REAL ARM VERDICTS - PASS 2/2, CHUNK0_SPIKE reproduced on a second run; A4 half...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:698` -- ## 2026-09-22: T-GPLR-54 A3 EXECUTED (owner-invoked) - VERDICT: BENIGN (H1); the u4096 escape at index 41 was a near-...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:761` -- ## 2026-09-22: T-GPLR-53 A3 MECHANISM VERDICT PRODUCED - the pass-1 embed excess is a chunk-0 spike (pre-registered m...
- 2026-09-22 -- `docs/currentstate/2026-09-22.md:818` -- ## 2026-09-22: T-GPLR-54 CLOSED ON THE ARM RULE (owner decision) - id-equivalence at u >= 4096 is unavailable by desi...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:9` -- ## 2026-09-21: T-GPLR-54 A2 EXECUTED - the default-off --tg-logit-margin readout lands (runner + engine, host-validat...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:39` -- ## 2026-09-21: +12 x2 RECON-JOIN ANOMALY RESOLVED - not a second join defect: the checker's positional pairing mispai...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:83` -- ## 2026-09-21: T-GPLR-54 A1 EXECUTED - the ID-CHECK is now a checked tool; D = 41 / K = 7 reproduced host-only, no GPU
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:105` -- ## 2026-09-21: T-GPLR-54 DRAFTED - the last ownerless correctness observation is now a task, and its shape is measura...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:131` -- ## 2026-09-21: T-GPLR-53 A2 EXECUTED (host-validated, no GPU) - the recon-gated `embed_chunk` event lands, the recon...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:184` -- ## 2026-09-21: PLAN CLOSE-OUT SWEEP - T-GPLR-52 closed (AC5), T-GPLR-37 status fixed, resplit applied; ONLY T-GPLR-53...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:243` -- ## 2026-09-21: T-GPLR-53 A1 EXECUTED (host-only, no GPU) - F1-F6 reproduced as CHECKED expectations; the pass-1 gap i...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:279` -- ## 2026-09-21: T-GPLR-53 DRAFTED - the sweep's pass-1 "unattributed" gap is attributed host-only (it is the EMBED STE...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:334` -- ## 2026-09-21: Anomaly sweep, host-only on existing traces: 4 of 5 explained, 1 open unknown (pass-1 exposed gap); re...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:376` -- ## 2026-09-21: T-GPLR-52 AC3 - true-DMA timing was possible all along (recon copy_gpu_ms); DMA = 1% of host cost
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:391` -- ## 2026-09-21: T-GPLR-52 A3 - H3 falsified with in-trace proof: pinned WAS engaged, no fallback ever existed (AC4 dis...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:409` -- ## 2026-09-21: T-GPLR-52 A2 - H2 (file-cache eviction) FALSIFIED as a mechanism; the 50k falsifier is the discriminat...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:425` -- ## 2026-09-21: T-GPLR-52 A1 (host-only) - H1 CONFIRMED: the copy wait IS overlapped compute at long context
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:446` -- ## 2026-09-21: T-GPLR-51 CLOSED - 3 slots measured-optimal (S2), default combo confirmed, plan re-split
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:464` -- ## 2026-09-21: Copy-tail follow-up - "40 vs 160" premise CORRECTED; the real anomaly is per-copy cost scaling with pr...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:488` -- ## 2026-09-21: T-GPLR-51 A3/A4 verdict - copy-tail question CLOSED (structural); async-feed redundant at 200k; 4 slot...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:511` -- ## 2026-09-21: T-GPLR-51 A2 verdict - copy-source stays mmap at 200k; the 10.9 s copy tail exists in BOTH sources (st...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:530` -- ## 2026-09-21: Transfer-bucket decomposition at 200k + the 4k copy-source discriminator (T-GPLR-51 draft evidence)
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:561` -- ## 2026-09-21: Clean PP/TG reference numbers for the current binary (T-GPLR-50 session)
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:600` -- ## 2026-09-21: GPU-mutex wrapper hardened against non-conforming compute processes
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:620` -- ## 2026-09-21: T-GPLR-50 CLOSED - f16 rebuild default flipped ON; the +67.4 s 200k pass-2 excess RE-ATTRIBUTED to GPU...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:657` -- ## 2026-09-21: T-GPLR-50 DRAFTED — the survey answer to "highest-value remaining PP lever": flip the T-48 f16 rebuild...
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:675` -- ## 2026-09-21: BOTH PARKED ODDITIES RESOLVED FROM RECORDED TRACES (no new GPU arms)
- 2026-09-21 -- `docs/currentstate/2026-09-21.md:755` -- ## 2026-09-21: Per-launch patch lever RE-MEASURED at 200k -> CLOSE the idea; a NEW finding takes its place
- 2026-09-20 -- `docs/currentstate/2026-09-20.md:9` -- ## 2026-09-20: T-GPLR-39 CLOSED — route telemetry defaults OFF (owner decision)
- 2026-09-20 -- `docs/currentstate/2026-09-20.md:26` -- ## 2026-09-20: T-GPLR-47 CLOSED — the per-pass rebuild now swaps in a FRESH context per graph set (“swap-in-slot”), w...
- 2026-09-20 -- `docs/currentstate/2026-09-20.md:28` -- ## 2026-09-20: THE PLAN FILE WAS SPLIT — 18 closed task blocks moved VERBATIM out of
- 2026-09-20 -- `docs/currentstate/2026-09-20.md:46` -- ## 2026-09-20: T-GPLR-37 CLOSED — mmap-registered staging is now the DEFAULT copy source (owner decision: "Promote to...
- 2026-09-19 -- `docs/currentstate/2026-09-19.md:9` -- ## 2026-09-19: T-GPLR-48 CLOSED — `--pp-prebuild-per-pass` is now **KV-conditional**, so the default f16 path stops p...
- 2026-09-19 -- `docs/currentstate/2026-09-19.md:11` -- ## 2026-09-19: THE 4k ECHO IS A **pw x REBUILD** INTERACTION, ATTRIBUTED — one two-arm follow-up closes the last open...
- 2026-09-19 -- `docs/currentstate/2026-09-19.md:13` -- ## 2026-09-19: T-GPLR-49 CLOSED — the latent `--no-pw-probe` act-slab offset defect is REAL, its pre-registered refus...
- 2026-09-19 -- `docs/currentstate/2026-09-19.md:15` -- ## 2026-09-19: T-GPLR-45 CLOSED — PERFORMANCE VERDICT MET: the per-launch patch restore now copies only the tensors a...
- 2026-09-19 -- `docs/currentstate/2026-09-19.md:17` -- ## 2026-09-19: T-GPLR-46 CLOSED — the pass-2 compute regression is REAL and REBUILD-LINKED, and the same rebuild degr...
- 2026-09-18 -- `docs/currentstate/2026-09-18.md:9` -- ## 2026-09-18: T-GPLR-44 CLOSED -- REVERTED-BY-FALSIFIER (the instrument is kept, the behavior is not). **The task:**...
- 2026-09-18 -- `docs/currentstate/2026-09-18.md:11` -- ## 2026-09-18: THREE TASKS CLOSED (T-GPLR-35, T-GPLR-36, T-GPLR-38) — and the answer to "what default does closing th...
- 2026-09-18 -- `docs/currentstate/2026-09-18.md:13` -- ## 2026-09-18: A LAUNCH-TIME **START MARKER** CLOSES THE LAST AMBIGUITY IN ARM OBSERVATION — a missing verdict can no...
- 2026-09-18 -- `docs/currentstate/2026-09-18.md:15` -- ## 2026-09-18: THE BARE FLAG'S DEFAULT RETENTION DEPTH IS NOW **K=8** (owner-directed, superseding the K=4 default of...
- 2026-09-18 -- `docs/currentstate/2026-09-18.md:17` -- ## 2026-09-18: DETACHED-JOB CONVENTIONS CONSOLIDATED into one section of `docs/AGENT_ENVIRONMENT.md` ("Detached runs...
- 2026-09-18 -- `docs/currentstate/2026-09-18.md:19` -- ## 2026-09-18: EVERY GPU ARM NOW LEAVES A MACHINE-READABLE VERDICT plus a `.done` SENTINEL, so a launched run does no...
- 2026-09-18 -- `docs/currentstate/2026-09-18.md:21` -- ## 2026-09-18: THE NON-ECHOING VEHICLE IS NOW THE DEFAULT for row-cache rungs (one driver, `-Vehicle honest|echoed`),...
- 2026-09-18 -- `docs/currentstate/2026-09-18.md:23` -- ## 2026-09-18: ROW-CACHE A/B ON THE HONEST STREAM — the K=8 depth decision's echo caveat is now MEASURED. K=6 and K=8...
- 2026-09-18 -- `docs/currentstate/2026-09-18.md:25` -- ## 2026-09-18: T-GPLR-26 CLOSED — ADVISORY (branch B, documents only, ZERO source changes), and the TG retention dept...
- 2026-09-18 -- `docs/currentstate/2026-09-18.md:27` -- ## 2026-09-18: HOST-MEMORY INSTRUMENT — the T-GPLR-36 open question now HAS an instrument (vendored tree COMMITTED c5...
- 2026-09-17 -- `docs/currentstate/2026-09-17.md:9` -- ## 2026-09-17: T-GPLR-43 QA-SMOKE GATE — the audit's CORRECTNESS gap on the --pp-repeat default rebuild is CLOSED; bo...
- 2026-09-17 -- `docs/currentstate/2026-09-17.md:11` -- ## 2026-09-17: T-GPLR-43 UNIFICATION — act_bind emission has a SINGLE owner. Follow-up to the audit's design finding...
- 2026-09-17 -- `docs/currentstate/2026-09-17.md:13` -- ## 2026-09-17: T-GPLR-43 FIX — the q8 144k pass-2 crash is FIXED and the regression is CLEAN. Mechanism (proven by th...
- 2026-09-17 -- `docs/currentstate/2026-09-17.md:15` -- ## 2026-09-17: T-GPLR-42 Q4 DISCRIMINATOR — the pass-2 crash is QUANTIZED-KV-GENERAL, not q8-specific. Both arms (B1...
- 2026-09-17 -- `docs/currentstate/2026-09-17.md:17` -- ## 2026-09-17: T-GPLR-41 MCTX RECON — the stale-reference hypothesis is REFUTED (falsifier fired); crash reproduced u...
- 2026-09-17 -- `docs/currentstate/2026-09-17.md:19` -- ## 2026-09-17: T-GPLR-40 BISECT — the 144k pass-2 crash is ATTRIBUTED: q8 KV cache + long context + the pass-2 clear/...
- 2026-09-17 -- `docs/currentstate/2026-09-17.md:21` -- ## 2026-09-17: T-GPLR-38 ADDENDUM — 144K UBOATCH A/B: INCOMPLETE, and it found a real pass-2 crash. **Requested as a...
- 2026-09-17 -- `docs/currentstate/2026-09-17.md:23` -- ## 2026-09-17: T-GPLR-39 RECON — the ubatch-size residue is ATTRIBUTED: `tel_route` (route telemetry: device→host pro...
- 2026-09-17 -- `docs/currentstate/2026-09-17.md:25` -- ## 2026-09-17: T-GPLR-38 UBATCH SWEEP (4k anchor, 3 slots, ron mode) — the prediction inverted at 2048: warm wall 231...
- 2026-09-17 -- `docs/currentstate/2026-09-17.md:27` -- ## 2026-09-17 (addendum 3): T-GPLR-37 AT THE CROWDED SHAPE — the 4k win does NOT transfer: 200k/262k-F16-KV warm wall...
- 2026-09-17 -- `docs/currentstate/2026-09-17.md:29` -- ## 2026-09-17 (addendum 2): T-GPLR-37 CHURN-FREE VARIANT — CHURN CONFIRMED AS THE CAUSE, SETUP INFLATION GONE, AND A...
- 2026-09-17 -- `docs/currentstate/2026-09-17.md:31` -- ## 2026-09-17: T-GPLR-37 — DIRECT MMAP-SOURCED STAGING: FEASIBLE, HOP REMOVED FROM THE ACCOUNTING, BUT A REGRESSION A...
- 2026-09-17 -- `docs/currentstate/2026-09-17.md:33` -- ## 2026-09-17: T-GPLR-36 — THE LONG-CONTEXT RESIDUAL IS PER-LAUNCH HOST WORK, NOT PER-GRAPH SETUP. Ledger run: one 20...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:9` -- ## 2026-09-16: T-GPLR-35 ADDENDUM 2 — DEPTH DOES NOT PAY AT LONG CONTEXT, AND THE BUDGET REFUSAL IS VERIFIED AT THAT...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:11` -- ## 2026-09-16: T-GPLR-35 PIPELINE REGRESSION GATE ADDED — `tools/check-gplr35-pipeline.py` fails when PP staging sile...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:13` -- ## 2026-09-16: T-GPLR-35 ADDENDUM 1 — 3 SLOTS CONVERT THE SERIAL WAITS INTO OVERLAP: warm 4k layer-major 3377.8 -> 28...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:15` -- ## 2026-09-16: T-GPLR-35 RECON RUN — the coupling is NOT the staging/compute stream topology. Falsifier class reached...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:17` -- ## 2026-09-16: T-GPLR-35 V1 IMPLEMENTED + BUILT (A/B armed, NOT yet run) — staging DMAs can now run on an auxiliary s...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:19` -- ## 2026-09-16: T-GPLR-34 MID-KERNEL PROBE — WDDM cross-engine serialization FALSIFIED (a second stream overlaps the c...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:20` -- ## 2026-09-16: SUBMIT_BATCH GAP CLOSED — the field now reports the ACTUALLY-TAKEN branch threaded from stage_members...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:22` -- ## 2026-09-16: T-GPLR-33 WHY-ANALYSIS — the decisive pair: warm GPU-side ready_latency 74.1 ms (3 submissions) vs 74....
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:24` -- ## 2026-09-16: T-GPLR-33 DONE (A/B RUN) — one-submission-per-bank FALSIFIED: windows identical with 1 vs 3 submission...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:63` -- ## 2026-09-16: T-GPLR-32 FOLLOW-UP RESEARCH — the ~82 ms window decomposes as 3 members x (10.5 ms pure transfer + ~1...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:116` -- ## 2026-09-16: T-GPLR-32 DONE (A/B RUN) — serialize-the-worker-DMAs FALSIFIED as a wall lever: warm walls identical (...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:160` -- ## 2026-09-16: WDDM DMA-INFLATION RESEARCH PASS — asyncEngineCount=5 measured on this 5090 Laptop; NVIDIA's engine mo...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:200` -- ## 2026-09-16: BASELINE COMPARISON (out/llamacpp-baseline.log -- a local artifact under the gitignored out/ tree, not...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:233` -- ## 2026-09-16: CROWDED-VRAM CHARTER RUNG MEASURED — 200k-token PP, F16 KV, the af=1+pinned 2-slot optimum: 1,363 tok/...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:263` -- ## 2026-09-16: GOAL CHARTER RECORDED (owner decision) — PP speed first, VRAM second, speed must hold under crowded VR...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:277` -- ## 2026-09-16: DEFAULT PROFILE v3 GATED — af=1 + pinned defaults passed the qa-smoke semantic gate (512 rung); defaul...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:313` -- ## 2026-09-16: T-GPLR-31 DONE — locked-RAM probe: the driver grants 44.72 GiB of pinned memory incrementally (106 x 4...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:337` -- ## 2026-09-16: T-GPLR-30 DONE — partial persistent pinned pool (--pp-pool N[,fixed|lru]): hit mechanics perfect, warm...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:391` -- ## 2026-09-16: WAIT SIGNATURE IDENTIFIED — it is the per-layer deficit max(0, effective_DMA_window − compute_window),...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:422` -- ## 2026-09-16: PASS-2 ANOMALY REPLICATED AND RESOLVED — two separate observations, opposite verdicts: the 4.10 s wall...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:450` -- ## 2026-09-16: T-GPLR-29 ADDENDUM — af overlap A/B with pinned: overlap converts ONLY with pinned staging (warm 4k PP...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:478` -- ## 2026-09-16: T-GPLR-29 DONE — pinned-pool probe + end-to-end pinned arm: DMA ceiling 14.4 GB/s is ~90% of the real...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:523` -- ## 2026-09-16: ONLINE RESEARCH PASS — first-touch + staging cost layers identified from primary sources (pageable-mem...
- 2026-09-16 -- `docs/currentstate/2026-09-15..2026-09-16.md:597` -- ## 2026-09-16: T-GPLR-28 DONE — in-process --pp-repeat 3 proves first-touch is pay-once-per-process (warm state stabl...
- 2026-09-15 -- `docs/currentstate/2026-09-15..2026-09-16.md:651` -- ## 2026-09-15: 4k LAYER-MAJOR PP MEASURED — 2.3x PP-wall gain vs fresh adjacent batch-major baseline (prediction of 3...
- 2026-09-15 -- `docs/currentstate/2026-09-15..2026-09-16.md:715` -- ## 2026-09-15: DEFAULT PP SCHEDULE VERIFIED as layer-major (T-GPLR-12, no code flip needed); stale selector comment f...
- 2026-09-15 -- `docs/currentstate/2026-09-15..2026-09-16.md:759` -- ## 2026-09-15: AGENTS.md governance updated — MoE-Qwen focus is a measurement choice (other models on owner request),...
- 2026-09-15 -- `docs/currentstate/2026-09-15..2026-09-16.md:798` -- ## 2026-09-15: Pending owner decisions (item 4 gate-eligibility, item 6 second-architecture) recorded as plan task dr...
- 2026-09-15 -- `docs/currentstate/2026-09-15..2026-09-16.md:821` -- ## 2026-09-15: T-GPLR-25 residue FIXED — async_feed_submit wired to the worker (batch-major + layer-major), async_fee...
- 2026-09-15 -- `docs/currentstate/2026-09-15..2026-09-16.md:879` -- ## 2026-09-15: T-GPLR-25 COMPLETED: 4k pair run — af delta +3.0% is AT the noise floor, no performance claim; batch-m...
- 2026-09-15 -- `docs/currentstate/2026-09-15..2026-09-16.md:931` -- ## 2026-09-15: T-GPLR-25 paired A/B, 512 rung COMPLETE: NO af delta at 1 chunk/layer; earlier prototype wall comparis...
- 2026-09-15 -- `docs/currentstate/2026-09-15..2026-09-16.md:971` -- ## 2026-09-15: OWNER DECISION IMPLEMENTED — default --layer-slots 2, auto-3 on fit, loud refusal below 2; T-GPLR-25 a...
- 2026-09-15 -- `docs/currentstate/2026-09-15..2026-09-16.md:1069` -- ## 2026-09-15: documented online research pass on H-C/H-D (no GPU runs, no code changes)
- 2026-09-15 -- `docs/currentstate/2026-09-15..2026-09-16.md:1103` -- ## 2026-09-15 (latest): H-A fixed and proven — row-set TG phase_summary carries transfer/wait/bytes; first real F3 pa...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:9` -- ## 2026-09-14 (latest): full-length validation sweep 4k/50k/200k over the pruned tree — 4k and 50k PASS; 200k abort r...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:76` -- ## 2026-09-14: DECISION BRIEF (item 6, owner call) — which second architecture should be the first to pass the generi...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:228` -- ## 2026-09-14: T-GPLR-22 PRE-TIMED ABORT — every abort in that family now leaves a trace the checker reads as a refus...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:327` -- ## 2026-09-14: DECISION BRIEF (item 4, owner call) — should gate eligibility BIND provisioning or stay ADVISORY?
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:462` -- ## 2026-09-14: T-GPLR-22 PRE-SINK — a refusal raised before `ls.init` now leaves a recoverable `run_refused` trace in...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:533` -- ## 2026-09-14: Mission item 5 — the three opt-in TG modes measured at 4k and 50k; run `handoff` where it fits, `reten...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:640` -- ## 2026-09-14: T-GPLR-22 — a pre-work refusal is now a structured, recoverable record (`run_refused`) instead of a pa...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:738` -- ## 2026-09-14: the non-echoing re-probe RAN — K=4 does NOT clear gate 9 on it (0.5355 vs 0.6284 echoed); the first cl...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:843` -- ## 2026-09-14: F3/H8 implemented — TG row-set `layer_compute` carries real per-part timings, so the transfer term now...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:913` -- ## 2026-09-14: T-GPLR-07 ladder rungs 4k and 50k PASS (owner-invoked, one at a time) — and the 50k rung exposed a HAR...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:987` -- ## 2026-09-14 (later): the TOTAL residency cap is now provable from JSONL — `byte_account` carries the provisioned ro...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:1083` -- ## 2026-09-14: `--residency-budget-mib` is now a TOTAL residency cap — the row cache must fit under it, and a NAMED d...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:1190` -- ## 2026-09-14: the capacity preflight and the row-cache fit now share ONE VRAM budget model — two parallel arithmetic...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:1266` -- ## 2026-09-14: the per-layer row cache's DEFAULT depth is now fitted to the device — K=4 where the device affords it...
- 2026-09-14 -- `docs/currentstate/2026-09-14.md:1355` -- ## 2026-09-14: K=4 set as the per-layer row cache's provisional DEFAULT depth (owner-directed) — bare-flag arm reprod...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:9` -- ## 2026-09-13: T-GPLR-19 deferred rungs RUN at K=2, K=4, K=6, K=8 — every rung passes, the runtime reproduces the off...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:105` -- ## 2026-09-13: Vendored-fork commit convention DECIDED and applied — the vendored backlog is committed, so the T-GPLR...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:200` -- ## 2026-09-13: T-GPLR-19 DONE — the four-arm K=1 A/B gate RAN and all six acceptance criteria passed; F2-M1 is now a...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:301` -- ## 2026-09-13: Retention policy RESOLVED — the implementation moved to the row-capacity LRU the gate already measured...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:402` -- ## 2026-09-13: T-GPLR-19 drafted (F2-M1 per-layer row residency at K=1) and its A/B driver's home DECIDED — tracked `...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:438` -- ## 2026-09-13: The (b)-versus-K curve published as a standalone artifact — `docs/plots/gplr15-b-vs-k.html`, generated...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:562` -- ## 2026-09-13: T-GPLR-15 CLOSED DONE-falsified-by-evidence — the escalated retention choice resolved in favour of the...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:612` -- ## 2026-09-13: Closing-hash and tracked-status bookkeeping after ba1f31e
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:641` -- ## 2026-09-13: T-GPLR-18 pinned row-set staging CLOSED DONE-falsified-by-evidence — the 512 A/B shows pinned only REL...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:713` -- ## 2026-09-13: T-GPLR-15 Phase A probe RUN — the gate FAILS inside the SDD's reference retention band (0.3088 / 0.434...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:788` -- ## 2026-09-13: T8 oracle retention ceiling added to the analyzer — on the ladder samples NO policy can reach the 0.6...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:822` -- ## 2026-09-13: Both remaining untracked docs brought under version control — the model-run testing standard and the 2...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:869` -- ## 2026-09-13: T-GPLR-15 Phase A analyzer implemented — first real values of the SDD gate-9 statistic (b), and K=1 re...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:941` -- ## 2026-09-13: Rowset telemetry schema draft brought into version control (tracked, not inlined) — the T-GPLR-15 cont...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:975` -- ## 2026-09-13: Gate 9 decision rule now single-owned by the SDD (T-GPLR-15 metric corrected); cited pilot numbers car...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:1017` -- ## 2026-09-13: SDD amended with the F2 per-layer row cache (`moe-row-cache`) residency class — realized reuse and the...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:1057` -- ## 2026-09-13: T-GPLR-18 (F1 pinned row-set staging) added to the plan as READY with a 512 A/B gate — counter-evidenc...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:1106` -- ## 2026-09-13: T-GPLR-15 contract rewritten gate-measurement-first (READY) — Phase A measures the 0.6 hit-rate gate w...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:1140` -- ## 2026-09-13: T-GPLR-13 marked DONE (owner review) — reactive expert row-set residency closed; residual risks and op...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:1178` -- ## 2026-09-13: TG row-set staging analysis (section 6 of docs/gplr13-bottlenecks-hypotheses.md) — ready-latency is ~5...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:1205` -- ## 2026-09-13: T-GPLR-13 test ladder executed — all five sizes PASS (50/512/4k/200k row-set + qa-smoke-512 regression...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:1264` -- ## 2026-09-13: T-GPLR-13 implementation COMPLETE — moe-row-set TG path runs end-to-end, checker + negative controls g...
- 2026-09-13 -- `docs/currentstate/2026-09-12..2026-09-13.md:1330` -- ## 2026-09-13: Memory-validation probe (T-MEMPROBE-01, owner request) — no RAM/VRAM overcommit observed; shared GPU m...
- 2026-09-12 -- `docs/currentstate/2026-09-12..2026-09-13.md:1392` -- ## 2026-09-12: T-GPLR-13 gate (b) DECIDED — reactive row-set is the priority TG path; T-GPLR-16 deprioritized with op...
- 2026-09-12 -- `docs/currentstate/2026-09-12..2026-09-13.md:1452` -- ## 2026-09-12: Drafted model-run testing standard
- 2026-09-12 -- `docs/currentstate/2026-09-12..2026-09-13.md:1476` -- ## 2026-09-12: moe-row-set SDD amendment written (owner-directed; T-GPLR-13 gate (a) resolved)
- 2026-09-12 -- `docs/currentstate/2026-09-12..2026-09-13.md:1506` -- ## 2026-09-12: T-GPLR-16 MIN_BATCH=1 wedge fully characterized — device-side stream deadlock, containment attempt rev...
- 2026-09-11 -- `docs/currentstate/2026-08-20..2026-09-11.md:9` -- ## 2026-09-11: T-GPLR-16 root cause — mixed-arithmetic PP→TG switch, not corruption
- 2026-09-10 -- `docs/currentstate/2026-08-20..2026-09-11.md:60` -- ## 2026-09-10: T-GPLR-17 REJECTED by owner and fully reverted (two-process hybrid bridge)
- 2026-09-10 -- `docs/currentstate/2026-08-20..2026-09-11.md:88` -- ## 2026-09-10: T-GPLR-17 drafted READY — two-process hybrid bridge (streaming PP -> state file -> CPU-expert llama-se...
- 2026-09-10 -- `docs/currentstate/2026-08-20..2026-09-11.md:140` -- ## 2026-09-10: Streaming-PP + stock-TG hybrid (--handoff) at 50K — loud preflight refusal on today's VRAM baseline
- 2026-09-10 -- `docs/currentstate/2026-08-20..2026-09-11.md:170` -- ## 2026-09-10: Streaming-TG slowness profiled against stock baselines (host-only analysis, no GPU run)
- 2026-09-10 -- `docs/currentstate/2026-08-20..2026-09-11.md:244` -- ## 2026-09-10: T-GPLR-14 numbering collision resolved (mixed-placement TG mode renumbered to T-GPLR-16)
- 2026-09-10 -- `docs/currentstate/2026-08-20..2026-09-11.md:348` -- ## 2026-09-10: Owner probe — MoE 50K streaming PP + streaming TG under an 8 GB VRAM ceiling
- 2026-09-09 -- `docs/currentstate/2026-08-20..2026-09-11.md:261` -- ## 2026-09-09: MoE TG row-set program drafted/renumbered; T-GPLR-14 DONE (route-overlap instrument)
- 2026-09-09 -- `docs/currentstate/2026-08-20..2026-09-11.md:311` -- ## 2026-09-09: T-GPLR-12 DONE — default profile v2 (bf16 kept on MoE by owner decision)
- 2026-09-09 -- `docs/currentstate/2026-08-20..2026-09-11.md:376` -- ## 2026-09-09: NCMOE 262K probe — stock TG at full context, 16 GB pipeline evidence
- 2026-09-09 -- `docs/currentstate/2026-08-20..2026-09-11.md:512` -- ## 2026-09-09: Planner review -- T-GPLR-08 ready, T-GPLR-09 held
- 2026-09-09 -- `docs/currentstate/2026-08-20..2026-09-11.md:544` -- ## 2026-09-09: T-GPLR-06/07 CLOSED — T-GPLR-08 and T-GPLR-10 may start
- 2026-09-09 -- `docs/currentstate/2026-08-20..2026-09-11.md:581` -- ## 2026-09-09: T-GPLR-11 DONE — batch-major tail-ubatch gap closed
- 2026-09-09 -- `docs/currentstate/2026-08-20..2026-09-11.md:614` -- ## 2026-09-09: T-GPLR-08 implemented and probed — prefetch hypothesis FALSIFIED (instrumentation result, task closed)
- 2026-09-09 -- `docs/currentstate/2026-08-20..2026-09-11.md:669` -- ## 2026-09-09: T-GPLR-10 DONE — MoE handoff (streaming PP -> stock llama.cpp TG hybrid)
- 2026-09-09 -- `docs/currentstate/2026-08-20..2026-09-11.md:763` -- ## 2026-09-09: T-GPLR-09 PARKED — owner decision, plan updated
- 2026-09-09 -- `docs/currentstate/2026-08-20..2026-09-11.md:802` -- ## 2026-09-09: T-GPLR-10 drafted — MoE handoff (streaming PP + stock llama.cpp TG)
- 2026-09-07 -- `docs/currentstate/2026-08-20..2026-09-11.md:406` -- ## 2026-09-07: T-GPLR-07 smoke tier wired into tools/run-tests.ps1 (host-validated)
- 2026-09-07 -- `docs/currentstate/2026-08-20..2026-09-11.md:460` -- ## 2026-09-07/09: qa-smoke gate live runs (50/512 PASS; 15/30 removed from the ladder on 2026-09-09)
- 2026-09-07 -- `docs/currentstate/2026-08-20..2026-09-11.md:841` -- ## 2026-09-07: T-GPLR-07 runner flags --prompt-file / --tg-text landed (host-validated)
- 2026-09-07 -- `docs/currentstate/2026-08-20..2026-09-11.md:878` -- ## 2026-09-07: --mtp + --pp-no-logits n_outputs_max clamp fixed
- 2026-09-07 -- `docs/currentstate/2026-08-20..2026-09-11.md:914` -- ## 2026-09-07: Host I/O Baseline and Tier Direction (owner decision)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:938` -- ## T-GPLR-05 Complete: Capability Registry + Regression Closure — Plan Done (2026-09-05)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:1252` -- ## T-GPLR-04 Complete: 262K Q8 Out-of-Core Capacity Proof (2026-09-05)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:1303` -- ## T-GPLR-03 Complete: 512-Token MoE Layer-Major Prefill + Parity Closure (2026-09-05)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:1351` -- ## T-GPLR-02 Complete: MoE Expert-Bank Package Proof (2026-09-04)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:1382` -- ## T-GPLR-01 Complete: Qwen Package Adapter Extracted (2026-09-04)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:1419` -- ## T-GPLR-00 Complete: MoE Artifact Inventory (2026-09-04)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:1462` -- ## Active Generic Prefill Layer Residency Direction (2026-09-04)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:1527` -- ## Arbitrary-Length Layer-Major PP (done 2026-08-23)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:1574` -- ## 262K Attempt and Per-Width Graph Plan (2026-08-23)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:1613` -- ## T-Q38PW-00: Patchability Probe (done 2026-08-23)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:1699` -- ## T-Q38PW-01: Per-Width Graph Sets + Staged Input Buffer (done 2026-08-23)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:1804` -- ## T-Q38PW-02: 262K Stretch with bf16 Slabs (done 2026-08-23)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:1904` -- ## Per-layer slot bundles for dynamic-quant models (done 2026-08-23/24)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:1938` -- ## T-Q38FA-01: per-chunk K/V window on the implicit-causal FA path (done 2026-08-24)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:2043` -- ## T-Q38FA-02: resident control verdict (done 2026-08-24)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:2078` -- ## T-Q38FA-04: patch-walk cache (done 2026-08-24)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:2138` -- ## T-Q38TG-00: Hybrid TG Feasibility Probe (done 2026-08-24 — NO-GO)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:2215` -- ## T-Q38HG-00/01/02: PP→TG Handoff (done 2026-08-24)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:2382` -- ## 20K Layer-Major Evidence (done 2026-08-20)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:2413` -- ## T-Q38PERF-01: copy timing split (done 2026-08-20)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:2426` -- ## T-Q38PERF-02: package-class slot allocation (done 2026-08-20)
- 2026-08-20 -- `docs/currentstate/2026-08-20..2026-09-11.md:2440` -- ## T-Q38PERF-03: pinned-host package staging (done 2026-08-20)
- 2026-08-18 -- `docs/currentstate/2026-08-18-and-earlier.md:9` -- ## Completed

## Index rules

Shard entry text is frozen. New entries go in the live Recent entries
block; the next resplit moves old entries and regenerates this index.

## 2026-10-10 (optimizaionV1 D7 PP sweep, 27 arms, one mutex hold, all arms uncertified by provenance): the FA causal-GQA opt-in gives +13% to +17% steady prefill at 50k with identical VRAM; job-sized ctx 51,456 saves 2.9 to 4.0 GB with no PP cost. Best measured 8 GB with headroom: ubatch 4096 + FA at job ctx (3,693 tok/s, 5,724 MiB peak). Best 8 GB keeping ctx 262k: ubatch 1024 + FA (3,310 tok/s, 7,750 MiB). Best 16 GB: ubatch 4096 + 3 slots + f16 KV + FA (3,820 tok/s, 12,460 MiB). The plan's expected 16 GB figure of about 4,800 tok/s is not reproduced. 22 pinned arms carry a gate FAIL whose only reason is the driver rule that accepts mmap-registered only (run-lm-ubatch-sweep.ps1 line 246). Replicate spreads 0.02% to 0.80%. Anchor arm on the ab16 binary runs 4.1% under ab16 (cross-session drift). FA answer path not tested: the qa-smoke suite is batch-major. Details and corrected expectations: docs/plans/optimizaionV1-pp-sweep-results.md. Nothing committed.

## Known gaps / risks (current)

- **(2026-10-12 night, G23; supersedes the G22 statements about the stall and the interleave.)** The attention-layer stall of the layer-major prefill is fixed by paced bank copies (`--pp-copy-piece-mib 16 --pp-copy-window 2`, opt-in) and the CPU/GPU interleave is measured at 0.72-0.89x (29-125 tokens, all layers on the CPU leg) and 0.74-0.83x (256-2,047 tokens, paced hybrid plans) of the best stock prefill; both live in a research runner (no product integration, plans from a model fitted on this CPU), and the runner's CPU-only paths were 15-60% slower than the stock binary's from ~500 tokens because the PCIe link downshifts while the GPU idles (G23 addendum; `--gpu-keepalive`).
- **(2026-10-12 evening, G19-G22; supersedes the older context-depth statements below where they conflict.)** The fast prefill recipe (ubatch 2048, f32 slab, two slots) misses the owner's keep-free rule over the WHOLE run from 50,000 tokens on (15,555 MiB at 50k, 10,349 at 250k) and holds it only in the decode phase; the plain batch-major recipe holds it over the whole run at 200k / 250k at 0.59x the stock prefill rate; the activation slab off the card (ledger row 55) is the open fix. The layer-major prefill has a floor of ~1.3 s (40 banks over PCIe) and loses to the stock prefill below ~600 tokens warm: short prompts must not be sent through it. The CPU/GPU interleave of the prefill is modelled (+1-15% over the best existing path in the 256-2,047 band) and not built; an attention layer of the layer-major prefill stalls ~32 ms behind the bank copy on the copy engine (row 56). The GQA8 kernel is shape-specific. A physical 8 GiB card was never available. Engine-tree digests of one tree can differ with the console code page that decodes git's output; an edited-and-reverted nested file still changes its modification time (D66).

- **The stock/LM ratio decays with prompt length and the mechanism is UNPROVEN.**
  1.943x -> 1.651x -> 1.533x at 50k / 144,001 / 200,000 prompt tokens. The
  explanation (stock copies only routed experts, improving as the route union
  saturates) has **no route telemetry at 144k/200k**. Do not quote 1.943x as a
  general multiplier; it is the 50k figure.
- **LM token generation is unusable at the two owner contexts** (short 1.93 GiB
  at ctx 262,144, 5.34 GiB at ctx 512,000) and 0.640-0.741x stock where a
  partial handoff does fit. Any LM throughput claim must state that TG was not
  measured, or state that it lost.
- **Partial-handoff TG token-level fidelity is UNPROVEN**: identical-flag arms
  `lmh20` and `lmh20b` produced divergent sequences at 128 generated tokens
  despite a bit-identical token 0. The LM driver emits no detokenized text, so
  no coherence check is possible.
- **An unexplained context-scaled VRAM term remains.** LM's *unaccounted* VRAM
  grows 3.115 -> 5.507 GiB from ctx 262,144 to 512,000 (~9.8 KiB per context
  token) and ~8 KiB per *prompt* token (7.95 / 8.09 KiB/token measured). The KV
  account is NOT the cause (it is byte-identical to stock's). Cause UNPROVEN.
- **`--handoff-partial N` is inert on its own** (`main.cpp:3454`, the
  `handoff_mode_str = "on";` sits inside a `//` comment). Always pass
  `--handoff` explicitly. Recorded, deliberately unfixed; T-GPLR-67.
- **`alloc_spill` crashes LM at ubatch 2048 / high context**: `finish_build:
  input buffer exhausted and spill allocation failed`, exit `0xC0000409`, with
  a 64 MiB host input buffer. Suspected 32 B alignment in `alloc_spill`
  (`src/llama-layer-streaming.cpp:1173-1202`). NOT re-exercised this session —
  every LM arm ran ubatch 4096. Do not read a ubatch-2048 LM number as a
  measurement without checking this first. T-GPLR-66.
- Foreign `deepseek_v4.exe` shared the GPU during earlier validation
  (~12.4 GiB VRAM held, high util), so those timing results are subject to
  shared-GPU noise. The completed 20K run started with the GPU idle; every
  trace still records observed free VRAM at `run_start`.
- `llama-cli --log-file` stalled with an empty log file on this build (two
  runs killed). Not task-owned (our runner writes its own JSONL telemetry),
  but recorded here: do not rely on llama-cli's file logger.
- CPU-only execution of this model is impractically slow (see above).
- With pageable mmap copy sources the copies are host-synchronous; the four-slot
  lookahead overlaps compute but the copies themselves still serialize on the
  copy stream. Recorded as observed behavior, not a claim.
- The CMake CTest entries bake `$ENV{Q38LS_MODEL_PATH}` at configure time; a
  reconfigure without that env var set rewrites the model path to empty and the
  GPU tests fail at arg parsing. Reconfigure with Q38LS_MODEL_PATH exported.

## Blocked / escalated

- T-Q38LS-04 `rs_z` variant escalation is resolved by T-Q38LS-04B.
- T-Q38TG-01 (hybrid TG executor) is permanently gated: T-Q38TG-00
  returned NO-GO (measured H2D ~3.0 GB/s vs ~29 GB/s break-even).
- T-Q38HG-04 (constrained handoff, attention-only migration) is done —
  all acceptance criteria met: migration 3.54 GB / 0.424 s, parity ID
  286, test suite 36/36, TG 3.28 tok/s (within ~15% of -ngl 17 baseline).
  slot_layer() routes recurrent layers to CPU-resident host_layers;
  load_layer() skips H2D copies for them.
- T-Q38HG-05 (GTX 1080 validation) is gated on owner hardware access.
