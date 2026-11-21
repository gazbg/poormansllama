# Plan: support DeepSeek V4.1 Flash (`deepseek41`) in the fork's layer-major prefill and hybrid decode, with experts streamed from disk

**Status.** AUTONOMOUS MODE since 2026-11-21: the owner said "Yes, start" (T-DV-01, T-DV-02, T-DV-04) and then "work autonomously" in chat. The grant covers this goal (V4.1 support with layer-major prefill and hybrid decode, tasks T-DV-00..T-DV-14 and the DV contract) until the agent's own acceptance, a never-autonomous action blocks it, or the owner says stop. Every acceptance below is labelled the agent's autonomous acceptance, never owner approval, and certifies only the contract DV on this machine and this file. The plan was written 2026-11-21 at the owner's request ("create a plan after experimenting what is the best way to support the deepseek with the layer major optimization as well as the TG one"). The six owner decisions of section 9 are decided by the agent in section 10 (D-DV-5 .. D-DV-10) on the recommended defaults. No engine source was edited to produce this plan; the evidence below comes from host-only tools under `tools/dsv4-probe/` (new, untracked) and from runs of the existing prebuilt binaries.

**Progress ledger (kept current; a resumed session starts here).** Done and committed locally (branch `claude/deepseek-v4-1-compatibility-e87a92`, nothing pushed): T-DV-01 build fix, T-DV-02 adapters, T-DV-03 one layer body, T-DV-04 reader, T-DV-10 hybrid hook for V4.1 (DV-5 met), first part of T-DV-11 (`llama_expert_pool`). Open: T-DV-11 engine integration (pinned pool as the host source; see D-DV-14 and the crash note below), T-DV-05 / 06 / 07 / 08 / 09 (the layer-major pass: nothing started beyond the reading of `llama-lm-prefill.cpp`, `llama-kv-cache-dsv4.*` and the graph inputs; the per-chunk inputs it needs are listed in the results of T-DV-05 when written, U11 is the cross-layer values), T-DV-12 .. 14. **Build trees** (all untracked under `build/`): `build/llama-cpu` (CPU, option OFF, T-DV-01), `build/llama-cuda` (nvcc 13.2, option ON: host tests, NOT valid for IQ1_S / IQ2_S / IQ3_S GPU results), `build/llama-cuda123` (nvcc 12.3 PTX compute_90, the one every GPU gate uses; recipe in AGENTS.md; env `PATH=...v12.3/bin` first, `CUDA_CACHE_MAXSIZE=4294967296`, `NVCC_APPEND_FLAGS`); `tools/dsv4-probe/build-route-trace.bat <tree> <dir>` copies the DLLs of a tree next to `route-trace.exe` (REBUILD AND RE-COPY after every library change: a stale copy ran the old 500 ms wait limit). **Known open defect:** the hybrid engine with disk-backed (unpinned) experts died twice with `moe_hybrid_wait_add ... timed out` (the host engine did not answer within the device-side limit while serving a cold request; first on the 40-slot lean arm, then on the 256-token 47-slot lean arm at token ~60, both before the 20 s limit reached the test binary); the pinned pool of T-DV-11 is the planned fix and the 20 s limit the interim. **Baselines** (12.3 build, warm page cache): stock 4.03 tok/s over the first 48 tokens and 4.79 tok/s over 256 tokens (243 ms/token in the first 100 tokens, 198 ms after: the OS page cache warming); hybrid 47 slots + lean leg 5.13 tok/s over 48 tokens.

**Stock prefill diagnosis (2026-11-21, the agent's runs; `build/dsv4-probe/stock-ub/{pf1,diag1,diag2pf,nsys1}`).** The stock GPU prefill (2,465 tokens, `-b 2048`) is bound by HARD PAGE FAULTS on the mmap'd expert banks: 0.45-0.5 GB/s disk, ~6,200 page reads/s of ~77 KB, CPU 10-20%, per-layer time proportional to bank bytes (5-7 s per layer in a 2,048-token sweep, ~4 s in the 417-token sweep; Engram layers 1/14 not special; 419.5 s total). Buffered reads of the same banks run 3.4 GB/s and warm mmap touches 5 GB/s, so the disk is not the limit. A bank prefetcher into the OS file cache (`route-trace --prefetch-lead 3`) gave NO gain (415.3 s against 410.0 s): the process's mapped working set fills RAM (available 53 GB -> 0.2 GB, standby 0.2 GB) and Windows repurposes the prefetched standby pages before the graph reaches them (counters: 2.5 GB/s prefetch bursts with the graph still hard-faulting at 0.45 GB/s). Decision D-DV-16: the OS page cache cannot be the read-ahead for a 123 GiB sweep in 62 GiB RAM; the pass must read banks with its own reader into pinned buffers (P4 confirmed). U2 answered by code reading (D-DV-17, to be confirmed by DV-2 (i)): every compressed-cache plan is a function of the ubatch positions and `rs_idx` only; compressed rows are indexed by pos/ratio; a layer's compressor ring is written only by its own layer; the raw window cache is flint's iswa case. Per chunk the pass must capture at apply time the raw window mask (`kv_swa->set_input_kq_mask` reads cell metadata) and Engram's token history (`get_prev_tokens`), and carry between layer pieces the HC state (slab row 20,480 f32), `pre_prev`, the indexer top-k (`dsv41_topk_src`) and the candidate blocks (`dsv41_cand_src`); `comp_row_of` is unused on one device. NEXT: nsys1 gives U1 (GPU compute per layer, `tools/dsv4-probe/nsys_pp_split.py pp.sqlite`), then T-DV-06 implementation (lm_mem_t dsv4 branch, `llm_graph_lm` dsv4 capture/carry fields, `deepseek41::build_lm_graph`).

**Paths.** `src/`, `tests/`, `ggml/`, `common/` and `tools/server/` below are in the nested tree `third_party/llama.cpp/`; `tools/dsv4-probe/`, `tools/dense/`, `tools/*.py|ps1`, `docs/` and `build/` are in the outer repository.

**Binding rules.** AGENTS.md: Goal Charter (PP speed first, VRAM second, PP must hold when VRAM is crowded), the layer-residency invariants, default llama.cpp behaviour unchanged when the options are off, soft gates, the GPU mutex (`tools/with-gpu-lock.ps1`), no commit / push without the owner's word. Precedent for the shape of this work: `docs/plans/flint-support-plan.md` (a second MoE architecture added to the same machinery).

## 1. Goal and observable outcome

**Today.** `C:\Models\ALL\other\deepseekv4\UD-IQ1_M\DeepSeek-V4.1-Flash-1017-UD-IQ1_M-0000{1..5}-of-00005.gguf` (250.4 GB, arch `deepseek41`) loads and generates correctly in stock llama.cpp, CPU-only and with the attention on the GPU (section 2). Both fork features refuse or bail: `llama-layer-streaming --inspect-model` says "unsupported architecture for layer residency: deepseek41", `--lm-prefill` accepts only Qwen3.5 / Qwen3.6 MoE / flint (`llama-lm-prefill.cpp:2064`), and the hybrid hook silently returns to the stock graph (gating function 4) or aborts (section 2, hybrid blockers). The model does not fit in RAM (123.1 GiB of routed experts, 61.7 GiB of RAM, 24 GiB of VRAM), so every stock token and every stock prefill ubatch reads experts from the SSD through the mmap fault path.

**Goal.** `--lm-prefill` and `--hybrid-moe` run on `deepseek41`, opt-in, CUDA-only, with routing and arithmetic identical to the stock graph, where the routed experts come from disk through a reader of the fork's own (not the mmap fault path), staged through pinned host memory and a RAM tier that is shared between the prefill sweep and token generation. Phase order follows the charter: prefill first, decode second.

**Observable outcome.** (1) The server starts with the flags and logs that the pass / the engine is enabled for `deepseek41`; (2) `LLAMA_LM_LOG=1` shows the pass ran for a cold prompt of 1,540+ tokens and the trace shows no mmap-fault reads during the sweep; (3) needle prompts of about 4k and 24k tokens are answered; (4) cold-prompt PP and TG rates beat the best stock configuration of the same session by the bars in section 6.

**Charter mapping.** PP first: the stock prefill reads about 80% of all expert bytes per 512-token ubatch (coverage measured on V4 Flash, M9; not yet on V4.1), so a prompt of N tokens costs ceil(N / ubatch) sweeps of the 123 GiB; the pass costs one per segment. VRAM second: the pageable unit is one layer's three expert banks (2.65 to 3.93 GB), the read-ahead depth lives in pinned host memory, not in VRAM. Crowded: with the owner's 16,000 MiB keep-free rule only 6.98 GiB of the 23.1 GiB free are usable, and the non-expert weights alone are 6.41 GiB; the crowded mode therefore pages the dense weights too (a full-layer package, one slot).

## 2. Facts (read from the GGUF and the tree, or measured; 2026-11-20 / 21)

**Model** (header of shard 1, read by `tools/dsv4-probe/gguf_extents.py`).

| item | value |
|---|---|
| arch / name | `deepseek41` / `DeepSeek-V4.1-Flash-1017`, 748B-A16B, quantised by Unsloth (`UD-IQ1_M`, `general.file_type` 7) |
| layers | 40 (all MoE; `hash_layer_count` 0); `n_embd` 5,120; hyper-connections x4, so the residual stream between layers is 20,480 wide per token |
| routed experts | 384, 6 used, FFN 2,304, gating function 4 (sqrt-softplus), selection bias `exp_probs_b` (+ `exp_probs_b_vl`), weights normalised, scale 1.5, SwiGLU clamp 10.0 in every layer; 1 shared expert |
| attention | 64 query heads, 1 KV head, head 512, q LoRA 1,280, output LoRA 1,024 in 8 groups, sliding window 128, compressed KV (ratio 2 "CSA" layers 2-19, ratio 1 "HCA" layers 20-39, layers 0-1 window only), lightning indexer on layers 2, 8, 14, 20, 24, 28, 32, 36, YaRN, 1,048,576 context |
| Engram | layers 1 and 14; `per_layer_token_embd.weight` is one 103.0 GiB tensor (16M-row tables), read lazily (`TENSOR_READ_LAZY`); the rows are a function of token ids only |
| draft head | DSpark keys in the same GGUF (128 experts, 3 used, taps layers 37-39): out of scope |
| quantisation of the experts | IQ1_S (layers 0-4, all three banks), IQ1_S / IQ1_S / IQ2_XXS (5-19), IQ2_XXS / IQ2_XXS / IQ2_S (20-29), IQ2_XXS / IQ2_XXS / IQ2_XS (30-37), IQ2_XS x3 (38-39); 6.9 to 10.2 MB per expert, average 8.6 MB |
| bank bytes per layer | 2,654 MB x5, 2,937 MB x15, 3,645 MB x8, 3,787 MB x10, 3,928 MB x2 (largest 3.66 GiB; all banks 132.21 GB = 123.1 GiB) |
| other bytes | dense per layer 140-175 MB (6.08 GB), Engram blocks 2 x 129 MB, `token_embd` 703 MB, `output` 543 MB, the Engram table 110.6 GB |
| file layout | gate, up and down banks of a layer are NOT adjacent (0 of 40), so an expert is 3 reads of about 3.0 / 3.0 / 3.4 MB; one expert slice is contiguous inside its bank |
| shards | 1: 5.8 MB (metadata), 2: 49.7 GB, 3: 49.3 GB, 4: 40.8 GB, 5: 110.6 GB (the Engram table alone); all five match the hub's byte sizes |

**Measured on this machine** (RTX 5090 Laptop 24 GiB, Ryzen 9 9955HX, 61.7 GiB RAM, MSI M461 NVMe, mains power checked, GPU mutex held for every CUDA run; raw files under `build/dsv4-probe/`).

| id | measurement | result |
|---|---|---|
| M1 | stock CPU-only decode, 5 prompts x 128 tokens | median 385 ms/token (p95 623), 2.6 tok/s; text coherent; `v41-trace1/` |
| M2 | stock-style GPU run, `route-trace --cmoe -ngl 99` (attention, dense, shared experts, router on CUDA; routed banks in host memory read by mmap), 556-token prompt, `-b 512` | prefill 67.9 s = **8.2 tok/s**; 16 decode steps at **479 ms/token** (2.1 tok/s); `gpu-base/pp500/` |
| M3 | GPU smoke of the same config | 41/41 layers on CUDA0; CUDA0 model buffer **6,566 MiB** (token_embd stays on the host); the V4-only ops have CUDA kernels (`dsv4-hc.cu`, `lightning-indexer.cu`); 5-token answer " Paris. The capital" (the CPU run's 4th token differs, a near-tie; numerics differ between devices) |
| M4 | unbuffered NVMe read of whole banks (`bank_sweep_bench.py`), 64 MiB chunks | 3.23 GB/s at 1 reader, **3.53-3.58 GB/s at 2-8**; a sweep of the 123.1 GiB = **37 s** |
| M5 | NVMe to pinned host to VRAM chain (`feed_chain_bench.py`, 4 banks, 64 / 16 MiB chunks, 2-4 readers) | **3.52-3.55 GB/s end to end** (disk-bound); pinned-to-VRAM alone 14.4 GB/s; sweep 37.2-37.6 s. The first pass over a cold region ran at 1.1-2.1 GB/s in 2 of 6 runs (see U8) |
| M6 | unbuffered NVMe reads shaped like expert reads (3 reads, 9.64 MB) | 4.21 ms/expert at 1 reader, 2.62-2.75 ms at 2-8 (3.5-3.7 GB/s) |
| M7 | pinned host memory | 28 GiB of `cudaHostAlloc` granted without any privilege, 0.2 s per GiB; free RAM at the time was 28.7 GiB (other applications hold the rest) |
| M8 | routing replay on V4.1 (640 decode steps) | 35.0% of a token's experts repeat from the previous token; LRU hit rate at 5 / 10 / 15 / 25 / 40% of the experts per layer: 56 / 71 / 80 / 87.5 / 90%; decayed-frequency +0.3 to +3 points; Belady 74 / 85 / 88.5 / 90 / 90%; a hot set pinned from OTHER prompts is weak (25% pinned covers 36% of uses). The ~90% ceiling is the 128-token run's cold-start cap, so these are optimistic: the longer V4 Flash capture gave LRU 68% at 15%. Like-for-like V4 Flash cut to 128 tokens: 46 / 62 / 71 / 83% at 5 / 10 / 15 / 25% |
| M9 | batch coverage on V4 Flash (V4.1 not measured) | 64 tokens touch 36-41% of a layer's experts, 256 touch 65-67%, 512 touch 79% |

**Fork code facts** (read, with the places the plan must change).

- `llama-layer-streaming.cpp:136-141` selects an adapter per architecture (`qwen35`, `qwen35moe`; `flint` has its own file). An adapter is one function that lists the package members of a layer as pointers into `llama_layer` (`models/llama-layer-streaming-qwen35.cpp`). A V4.1 expert-bank adapter is the Qwen MoE one with the same three members; `merge_resident` keeps everything else on the device.
- `llama-lm-prefill.cpp:2062-2064` enable gate: Qwen3.5, Qwen3.5 MoE, flint. `:83-86` the pass understands two memory classes only, `llama_memory_hybrid` and `llama_kv_cache_iswa`. V4.1's memory is `llama_kv_cache_dsv4` (`llama-kv-cache-dsv4.{h,cpp}`, 424 + 2,409 lines): a raw window cache that IS a `llama_kv_cache_iswa`, three compressed K-only caches (`kv_csa`, `kv_hca`, `kv_lid`, each a `llama_kv_cache`) and per-layer compressor ring states (`llama_dsv4_comp_state`). Everything is owned per logical layer (the state tensors are named `..._l20`), which is what layer-major needs. What is unknown is whether the per-ubatch plans (`get_csa_plan(ubatch)`, `get_hca_plan(ubatch)`, read / write indices of the ring) can be replayed layer by layer: U2.
- `models/deepseek41.cpp:768+` the whole forward pass is one constructor (`graph::graph`): hyper-connection init, a loop with Engram, the HC mixes, attention (`build_attn_*` at 413-760, inside it the compressed-cache and indexer paths), the MoE (`build_moe_ffn` at 890), the HC post. Flint's `build_layer_attn` / `build_layer_ffn` / `build_lm_graph` (`models/flint.cpp:78-315`) show the pattern the pass needs: one body shared by the stock constructor and the per-launch piece builder.
- Hybrid hook blockers for V4.1 (`llama-moe-hybrid.cpp`): (a) `:3500` returns to the stock graph unless the gating is softmax or sigmoid (V4.1 is 4); (b) `:813` aborts on `ffn_exp_probs_b`; (c) `:816` aborts on a clamped SwiGLU (V4.1 clamps at 10.0 in all 40 layers); (d) `:784` aborts when `n_embd > GGML_MOE_HYBRID_MAX_EMBD` (`ggml-cuda.h:96`, 4,096; V4.1 has 5,120); (e) the hook is called only from `qwen35moe.cpp` and `flint.cpp`. The lean host kernels take any `ggml_type_traits_cpu` pair with equal `vec_dot_type` for gate and up (`llama-moe-lean.h:138-158`), so the IQ types are not excluded by construction; `test-moe-lean-expert` covers q4_K / q5_K / q6_K / q8_0 only, so IQ1_S, IQ2_XXS, IQ2_XS and IQ2_S are untested there.
- The mixed bf16-bank trap of the hybrid engine (`GGML_MOE_HYBRID_ID_FLAG_DUP`, AGENTS.md) applies to any file with non-quantised banks; this file has none (all IQ), which T-DV-10 re-checks.
- **The CUDA path computes the IQ1_S / IQ2_S / IQ3_S matmuls WRONG when built with nvcc 13.2 (found 2026-11-21; this blocks every GPU use of the UD-IQ1_M file).** V4.1's banks are IQ1_S (layers 0-19 gate/up) and IQ2_S (layers 20-29 down). On this machine every `test-backend-ops` `MUL_MAT` and `MUL_MAT_ID` case with `type_a` iq1_s / iq2_s / iq3_s fails (ERR 0.6-2.5 against the CPU reference, 51 of 51 and 6 of 6 cases, the main checkout's DLLs of Nov 4 and the worktree's of Nov 21 alike) while iq2_xxs / iq2_xs pass (86 / 51 cases); the stock GPU path then generates garbage for any prompt of more than a few tokens (`Kasipak ...`; a 5-token smoke still looked right) and the hybrid decode inherits it. The cause is isolated by `tools/dsv4-probe/cuda-iq-probe.cu`, which runs the unchanged `dequantize.cuh` / `vecdotq.cuh` device functions: compiled by nvcc 13.2.51 for sm_120 the `vec_dot_iq1_s/iq2_s/iq3_s_q8_1` kernels are wrong in 64/64, 63/64 and 63/64 blocks (error 0.17-0.31 of the term sum) and the dequantize kernels are right; compiled by nvcc 12.3 as PTX for compute_90 (JIT-compiled by the driver) every kernel is right (error 1e-4 or less). It is NVIDIA's compiler, not the source: llama.cpp issue 21255 ("CUDA 13.2 breaks IQ3_S", Blackwell) records an NVIDIA statement that the bug was "found and fixed in CUDA 13.3" and reports 12.8, 13.0 and 13.1 as good. Installed here: 13.2 (used by the build) and 12.3 (complete, with the Visual Studio integration); the 13.1 folder is an empty shell. Workaround used by this plan: a second build tree `build/llama-cuda123` with `-T cuda=12.3`, `CMAKE_CUDA_ARCHITECTURES=90-virtual` and `NVCC_APPEND_FLAGS="-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"` (MSVC 19.50 is newer than nvcc 12.3 knows); the proper fix is the owner installing CUDA 13.3 (or 13.0 / 13.1), which this plan cannot do (a system install).
- `src/llama-context.h` hides `reset_graph_reuse()` behind `#ifdef LLAMA_LAYER_STREAMING` while `llama-context.cpp:3201` defines it unguarded, so a build with the option OFF does not compile (reported 2026-11-20, not fixed). `option(LLAMA_LAYER_STREAMING ... OFF)` is the nested CMakeLists' default (`CMakeLists.txt:149`), so a plain configure of the nested tree hits it; the main checkout's CUDA build sets it ON and works. The prebuilt `llama-completion.exe` / `llama-server.exe` in the main checkout are older than its `llama.dll` and crash on start with no output (access violation); `route-trace.exe` (built against the current headers) and the DLLs work.

## 3. Ceiling arithmetic (derived from section 2; NOT a measurement of anything that does not exist yet)

**Prefill.** A layer-major sweep is disk-bound: 123.1 GiB at 3.53 GB/s is **37 s per sweep** (M4, M5); the PCIe copy (14.4 GB/s) and, at the assumed 1,000-3,000 tok/s of GPU work (28 GFLOP per token over 40 layers; UNMEASURED), the compute of a 16,384-token segment (5-16 s) both hide behind it. One sweep serves one slab segment. With an f32 slab of 20,480-wide rows a 16,384-token segment is 2.5 GiB; every further segment is another sweep unless the RAM tier holds banks.

| prompt | stock (ub 512; expected from M2: ~34 s per ubatch) | layer-major, 16k segments (expected) | expected ratio |
|---|---|---|---|
| 556 tokens | 67.9 s, 8.2 tok/s (measured, M2) | 37 s, 15 tok/s | 1.8x |
| 4,096 | ~272 s, 15 tok/s | 37 s, 110 tok/s | 7x |
| 24,000 | ~1,600 s, 15 tok/s | 74 s, 324 tok/s | 21x |
| 100,000 | ~6,600 s, 15 tok/s | 259 s, 386 tok/s | 25x |

The stock column assumes ~34 s per 512-token ubatch, which is M2's 67.9 s divided by its two ubatches; the second ubatch held only 44 tokens and read far fewer experts, so a full ubatch is probably slower and the table understates the ratio. It rests on one measured prompt length and on the mechanism M9 points to (a sweep per ubatch); T-DV-00 adds a 2,048-token and a 4,096-token stock point before any ratio is quoted. A larger stock ubatch divides it (ub 2,048 would read 123 GiB per 2,048 tokens: ~58 tok/s at best, 4x less than the pass at 24k). Below ~600 tokens the stock path is cheaper (a 5-token prompt took 7 s; the pass has a 37 s floor), so the server must keep small prompts off the pass; the Qwen threshold logic (`--lm-prefill-min`) is the model.

**Crowded prefill.** The read-ahead lives in a pinned host ring, so a single VRAM slot costs only the serialised H2D copy (3.3 GB / 14.4 GB/s = 0.23 s per layer) plus the layer's compute (about 0.3 s for 16k tokens, assumed): ~0.5 s per layer against 0.94 s of disk per layer. The disk stays the bottleneck even with one slot. Expected crowded/uncrowded PP ratio near 1.0 (to be measured; the Qwen DQ precedent needed >= 0.90).

**VRAM budgets** (23,151 MiB free at the start of a run; CUDA0 model buffer 6,566 MiB measured; compute buffers UNMEASURED, taken as 2 GiB for the pass and 0.5 GiB for decode).

| mode | usable | contents | fits |
|---|---|---|---|
| R1 uncrowded prefill | 22.6 GiB | 6.41 GiB non-expert + 2 slots x 3.66 GiB + 2.5 GiB slab (16k, f32) + 2 GiB compute | ~18.2 GiB: yes, ~4 GiB spare |
| R2 crowded prefill (keep-free 16,000 MiB) | 6.98 GiB | 1.4 GiB static (output, HC, norms) + 1 slot of a full-layer package (dense 0.17 + bank 3.66 = 3.8 GiB) + 0.6 GiB slab (4,096 f32) + 1 GiB compute | ~6.8 GiB: yes, ~0.2 GiB spare; 2 slots do not fit |
| R1 decode | 22.6 GiB | 6.41 GiB + 0.5 GiB + KV (small) leaves ~15.5 GiB = 1,900 experts = 12.6% (48 per layer) | LRU hit ~64-76% at 12.6% (M8, conservative to optimistic) |
| R2 decode | 6.98 GiB | 6.41 GiB + 0.5 GiB leaves ~0: no VRAM expert cache | all 240 expert uses per token go to the host / RAM / disk |

**Decode** (expected, UNPROVEN; stock is 479 ms/token, M2). With a RAM tier of ~25 GiB (20% of the experts, within M7's free RAM) behind the R1 VRAM cache, M8's two-tier replay (V4 Flash shape) puts ~10% of expert uses on the disk path: 24 per token x 2.6 ms = 62 ms if serial, less when the reads are overlapped with the host compute, plus the host compute of the RAM hits and the GPU part. The arithmetic supports a target in the range 150-250 ms/token (4-7 tok/s); the plan's bar (DV-6) is 2x the stock figure, and nothing here claims more.

## 4. Unknowns and their cheapest probes

| id | unknown | probe | task |
|---|---|---|---|
| U1 | GPU compute time of one V4.1 layer for a 2,048..16,384-token chunk (the ceilings above assume 1,000-3,000 tok/s) | first piece-builder prototype timed with `GGML_SCHED_DEBUG` / nsys; or an in-process micro-run of one layer from the stock graph | T-DV-06 |
| U2 | can the dsv4 cache replay per layer? The pass applies all chunks of a segment first, then runs layer 0 for every chunk, then layer 1; the compressed-cache plans and the ring state of a layer must come out exactly as in sequential decoding | host fixture replaying `llama_kv_cache_dsv4` in layer-major order against sequential order, comparing plans, indices and state rows (the pattern of flint's T-FL-01 window-cache fixture) | T-DV-05 |
| U3 | HC width: the slab row must be 20,480 floats (80 KiB per token per half in f32) | read `hparams` / the HC init; unit-check the slab size against the graph's `hc_init` shape | T-DV-06 |
| U4 | do the IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S host kernels give the same numbers as the CUDA `mmvq` kernels to within the lean tests' tolerance | extend `test-moe-lean-expert` to these four type pairs (host only) | T-DV-10 |
| U5 | does the CUDA hybrid mailbox (`GGML_MOE_HYBRID_MAX_EMBD` 4,096) tolerate 5,120 without a layout change | read the mailbox and kernel code that uses it; a unit test with n_embd 5,120 | T-DV-10 |
| U6 | KV and compressed-cache memory at long contexts (the 5-token smokes used 11 MiB) | `llama_kv_cache_dsv4` byte counts at `-c 32768 / 262144 / 1048576`, host only (`no_alloc`) | T-DV-00 |
| U7 | Engram table read cost during prefill and decode (103 GiB, lazy mmap): rows are a function of token ids, so a prefetch is exact | count the rows touched per ubatch from `engram_hash`, then time them through the new reader | T-DV-14 |
| U8 | the cold-region first-read penalty (1.1-2.1 GB/s in 2 of 6 chain runs; the first read after the SSD / PCIe link idles) | repeat M5 after 60 s idle with and without a 100 ms keep-alive read; compare with AGENTS.md's PCIe downshift note | T-DV-04 |
| U9 | how much RAM the tier may use: free RAM was 28.7 GiB with the owner's other applications open | measure the working set of the server run; make the tier a flag with a refusal below a floor | T-DV-11 |
| U11 | the stock graph hands values from one layer to later layers as graph tensors, not through the cache: `pre_prev` (the FFN pre-mix of layer il collapses the stream at the attention of il+1, the "single-pass mHC" lag, 4 floats per token), `topk_of[topk_src]` (the indexer's top-k indices, 512 x i32 per token, reused by the layers after an indexer layer) and `comp_row_of[kv_src]` (the source layer's fresh compressed rows, copied into each dependent layer's own compressed cache). A per-layer piece must receive them from the pass (found 2026-11-21 reading `deepseek41.cpp:775-776, 831, 866, 514-531`) | the slab row carries `pre_prev` next to the 20,480-wide HC state; `topk` (2 KiB per token) and the compressed rows (~1 KiB per token at ratio 2) live in a per-chunk side buffer of the pass, written by the source layer's piece and read by the dependents; sizes in T-DV-06; exactness checked by the per-layer hidden-state comparison of DV-2 | T-DV-05 / T-DV-06 |
| U10 | a real HDD: every HDD number in this plan is modelled (200 MB/s, 10 ms per seek, 3 seeks per expert), the machine has none | owner-provided drive or numbers; until then the reader is device-agnostic and no HDD claim is made | none |

## 5. Design (PROPOSED; each is a decision the owner can overrule)

- **P1 Packages.** Two policies, one adapter file `models/llama-layer-streaming-deepseek41.cpp` (the fork's own): `moe-expert-bank` (`merge_resident = true`; the package is the layer's gate, up and down banks; dense weights stay on the device; mode R1) and `full-layer` (`merge_resident = false`; the package is every non-state, non-static member of the layer: attention and indexer weights, router and bias, shared expert, HC tensors, Engram tensors on layers 1 and 14, and the three banks; mode R2). A completeness test lists every `blk.N.*` tensor of the GGUF and fails unless each belongs to exactly one package or to the static set.
- **P2 One graph body.** Extract the per-layer attention (with its HC pre / post and the compressed-cache and indexer paths) and the per-layer FFN from `graph::graph` into members, used by the stock constructor and by the pass's piece builder (flint's pattern). The extraction must leave the stock path bit-identical (DV-4).
- **P3 Memory.** Add a third memory class to the pass: `llama_kv_cache_dsv4`, whose raw part is the iswa case the pass already handles (flint) and whose compressed caches and ring states are replayed per layer. Contingent on U2; if the replay cannot be exact, the fallback is a pass-private copy of the ring state per layer (memory cost to be computed from the state sizes, which are tiny: 0.02 MiB for CSA at ctx 2,048).
- **P4 Disk reader.** A new class `llama_expert_source` (own file, no dependency): unbuffered overlapped reads of an extent list into pinned buffers, 16-64 MiB chunks, 2-4 readers (M4 saturates at 2), sorted by file offset, with a per-extent completion callback. Two users: the prefill feed (whole banks, read ahead into a pinned ring of 2-3 banks) and the decode miss path (single expert slices, 3 extents each, 2.6-4.2 ms). It replaces the mmap fault path for expert tensors only; everything else keeps mmap. Pinned memory needs no privilege (M7).
- **P5 RAM tier.** One pool of expert slices in pinned host memory, per layer, sized by a flag (`--expert-ram-mib`, refused below a floor, default a fraction of free RAM at start). Policy: decayed frequency over LRU (M8: +0.3 to +3 points), no static pinning from other prompts (M8: weak), and scan resistance for the sweep (a bank read for the pass does not evict decode-hot slices; instead the sweep consults the pool first and reads only the missing experts of a layer when the hit share is high, otherwise whole banks). Prefill routing counts seed the decode popularity (the router ids of the last prefill are free information).
- **P6 Crowded read-ahead.** The host ring, not VRAM, provides the lead over the disk (section 3): one VRAM slot suffices in R2.
- **P7 Hybrid decode.** Generalise `llama_moe_hybrid_build_ffn` to V4.1: the sqrt-softplus gate, the selection bias (top-k on biased scores, weights from unbiased scores, as `build_moe_ffn` does), the clamped SwiGLU in both the GPU path and the lean host kernel, `MAX_EMBD` 8,192 after U5, and the IQ types in the host kernels (U4). Routing stays identical by construction: the router is the stock graph's, computed on the GPU.
- **P8 Small prompts and decode batches.** Prompts under the break-even (about 600 new tokens, to be measured) take the stock path; decode and 2-row MTP-style verifies keep the hybrid engine. No change to any default.
- **P9 Server scope.** `-np 1`, no `--lm-prefill-fuse`, `-prearm`, `-canonical`, no second GPU, no DSpark draft head, no vision (the same scope cut as flint P6; those are separate plans).

**Options considered, and what decided each** (the experiments of section 2 chose between them; "expected" means arithmetic from measured inputs, not a run).

| option | prefill | decode | verdict |
|---|---|---|---|
| O1 stock, experts by mmap | measured 8.2 tok/s at 556 tokens, one sweep per ubatch | measured 479 ms/token | the baseline; the fault path costs 4x the device rate for expert-sized reads (M6 against the mmap bench of 2026-11-20) |
| O2 stock with a bigger ubatch only | expected ~4x better at ub 2,048, still one 123 GiB sweep per ubatch (~58 tok/s at best, disk-bound) | unchanged | rejected as the end state; it is the STOCK arm's best setting in the bars |
| O3 keep relying on the OS page cache as the RAM tier | a cyclic sweep over 123 GiB gets ~0 LRU hits in 28-45 GiB | already a recency tier (M1/M2); the tier only wins by async reads, pinned copies and a policy that sees expert slices | rejected as the design, kept as the fallback source |
| O4 layer-major pass, banks read by the fork's reader into a pinned ring (P1-P6) | expected 7x / 21x / 25x at 4k / 24k / 100k, disk-bound at 37 s per sweep | not applicable | **chosen**; the only option whose read volume does not grow with the number of ubatches |
| O5 hybrid decode with a VRAM cache plus the RAM pool (P5, P7) | not applicable | expected 150-250 ms/token UNCROWDED; no VRAM cache CROWDED | **chosen**; the only option that serves the 35% token-to-token reuse from memory instead of the SSD |
| O6 cache-aware routing (prefer resident experts) | cheaper reads | cheaper reads | rejected: it changes the router's output, which the invariants forbid |
| O7 an HDD as the bank store | expected 10-20 min per sweep at 100-200 MB/s | modelled 2-5 s per token | not planned (U10); the sweep pattern (1.1-1.5 GB sequential extents) is the best an HDD can get |

## 6. Contract DV (written before the first gate run; a change is a dated decision with its reason, made before the rerun)

**Definitions.** FILE = `UD-IQ1_M` shards 1-5 above. STOCK = the same build, no fork flags, experts in host memory read by mmap, attention and dense weights on the GPU (`route-trace --cmoe -ngl 99` or `llama-server -cmoe`), `-ub` the better of 512 / 2048, q8_0 KV where the model allows, `-np 1 -t 16`. LM = the same build with `--lm-prefill`. HYB = with `--hybrid-moe`. A cold prompt = `cache_prompt:false`, repo text with a needle (`tools/dense_probe.py`), the server's own `prompt_per_second`, the page cache not warmed by a previous run of the same prompt (the reader is unbuffered; STOCK is run first and last). UNCROWDED = no keep-free rule. CROWDED = `--fit-target 16000` semantics (16,000 MiB must stay free in the CUDA runtime's view; the 50 ms poller is the unit for peaks, AGENTS.md "VRAM in use has three values").

- **DV-0 go / no-go (T-DV-00 and T-DV-05).** Proceed to the engine phases only if (a) the sweep ceiling of section 3 holds (M5: >= 3.0 GB/s chain), which it does, and (b) the dsv4 cache replays per layer exactly (U2) or the recorded fallback fits the memory bar. (b) failing stops Phase 2 and reports; Phase 3 (decode) does not depend on it.
- **DV-1 support.** `llama-server --lm-prefill` (and then `--hybrid-moe`) starts on FILE, logs the enabled pass / engine, `LLAMA_LM_LOG=1` shows the pass ran, needle prompts of about 4k and 24k tokens are answered (substring match); 50k and 100k are owner-invoked runs. Unsupported setups are refused loudly with the cause: no CUDA, a file with a type outside the tested list, RAM floor not met, flash attention off.
- **DV-2 equivalence.** At an EQUAL chunk shape (`--lm-prefill-ubatch 512` against STOCK `-ub 512`): (i) per-layer hidden state after layers 0, 1, 14, 20 and 39 for a 700-token prompt, pass against stock, relative RMS difference <= 1e-3 (the HC residual, the compressed caches and Engram are what can drift); (ii) over the 8 prompts of `tools/dense_equiv.py` the first generated token is the same token with logprob difference <= 0.07 nats, and the 24-token greedy continuation is identical or first differs where the reference's top-2 gap is <= 0.25 nats. The STOCK shape effect (`-ub 512` against `-ub 2048`) is recorded beside it and is the yardstick; no claim at an unequal shape.
- **DV-3 prefill speed.** Cold-prompt rate of LM at about 4k and 24k tokens >= 3x and >= 10x the best STOCK arm of the same session, UNCROWDED and CROWDED separately; CROWDED LM >= 0.90x UNCROWDED LM at the same prompt; the sweep's chain throughput >= 3.0 GB/s (85% of the M5 ceiling) with ZERO mmap-fault reads of expert tensors in the trace. (The expected ratios are 7x and 21x, section 3; the bars are set well under them so a miss means a real defect, and each miss is root-caused, not argued.) 100k is an owner-invoked run; one length per run, never batched (AGENTS.md ladder rule).
- **DV-4 default-off identity.** Without the new flags: first-token logprobs and 64-token greedy text of two FILE prompts through the stock path are bit-identical to the pre-change build (side copy of the old `llama.dll` and `ggml-cuda.dll` taken before the first engine edit); the Qwen3.6 MoE and dense Qwen3.8 `--lm-prefill` and `--hybrid-moe` smokes still start and answer with the same rates inside the noise (the FL-7 pattern: a CONTROL side copy and two Qwen vehicles); `test-backend-ops` suites `FLASH_ATTN_EXT`, `MUL_MAT`, `MUL_MAT_ID` pass (the IQ1/2/3_S family fails erratically on this GPU with every build, upstream included: gate on the family, `tools/sync-tbo-compare.py`); the host ctest set `-R "test-layer-streaming-(route-topk|host-mem)$"` plus `tools/run-tests.ps1 -Suite host` pass.
- **DV-5 routing identity (hybrid).** With the tokens teacher-forced and the router on the GPU in both runs, the expert ids and gate weights of all 40 layers are bit-identical between HYB and STOCK for a 64-token series per prompt on 3 prompts; the lean-kernel self-check (`LLAMA_MOE_HYBRID_LEAN=2`) reports 0 mismatches over a 128-token run on each IQ type pair present in FILE (T-DV-10 lists them).
- **DV-6 decode speed.** HYB decode >= 2.0x the STOCK split at 4k context in 3 repeated runs (STOCK = 479 ms/token measured here, so <= 240 ms), UNCROWDED; CROWDED reported as measured with its keep-free minimum; otherwise the result is reported as measured with the root cause.
- **DV-7 memory.** The whole-run minimum free VRAM and the decode-phase minimum are both reported for every timing row (AGENTS.md G21 rule); CROWDED rows meet 16,000 MiB or the configuration is refused at start-up with the byte account; peaks come from the 50 ms poller, never from `peak_vram_bytes`.
- **DV-8 disk path.** The reader's per-extent log shows no read below 2 MB of an expert bank in the sweep, 3-4 readers, and the decode miss path is measured as the wall time per expert (3 reads) over a batch of 240 misses: <= 3.0 ms at 4 readers (amended by D-DV-13; the first wording, a p50 per-expert latency of 6 ms at queue depth 2, mixed a latency with a throughput and was written from a Python run); the p95 of a single read is recorded beside it.
- **DV-9 honesty.** All claims state prompt size, flags, the arms measured against and whether the machine was on mains; nothing extends to other quantisations (a Q4 file doubles every disk number: ~80 s per sweep), GPUs, `-np > 1`, HDDs (modelled only), contexts not run, or V4 Flash. Gates are soft evidence; acceptance is the owner's.

**Claims allowed.** Exactly what is measured, on this machine, for FILE, with the flags used. NOT claimed: other V4.x files, tensor-parallel, vision, the draft head, quality beyond the needle answers and DV-2.

**Escalation (all tasks).** A crash or mismatch is root-caused before a criterion is discussed. Unresolved facts are resolved by a reversible probe, the vendored sources, or a cited primary source. The owner is asked only for product intent, hardware target, dependency policy, data policy, public compatibility, or an irreversible tradeoff.

## 7. Tasks

Sizes are the agent's judgement (S = under a day, M = a few days, L = a week or more), not measurements. Dependencies are real: nothing in Phase 2 starts before T-DV-03 and T-DV-05.

### Phase 0 - evidence and the build prerequisite

#### T-DV-00 Evidence record and the long-context memory table (size S)

- **Status:** `ready` (the measurements of section 2 exist; this task files them and answers U6). **Depends on:** none. **Commit:** unfilled.
- **Goal.** Make the evidence reproducible and answer U6 before any design depends on it.
- **Scope.** `tools/dsv4-probe/` (new files `gguf_extents.py`, `disk_read_bench.py`, `bank_sweep_bench.py`, `feed_chain_bench.py`, `route-trace.cpp`, `route_replay.py`, `build-route-trace.bat`, the standalone `CMakeLists.txt`) committed as a unit with a README of the exact commands; a host-only byte table of the `llama_kv_cache_dsv4` caches at `-c 32768 / 262144 / 1048576` (`no_alloc`); a results section in this file; `docs/currentstate.md` entry.
- **Non-goals.** Any engine change.
- **Design / failure contract.** Every CUDA command through `tools/with-gpu-lock.ps1` with the executable in the command string; mains power checked (`tools/run-tg-arms.py` `power_state()`); no run longer than ~5 minutes without a recorded budget (saved owner feedback: small tests first).
- **Steps.** (1) README with the commands used in section 2 (M1-M9). (2) Re-run M5 after 60 s of idle to answer U8. (3) Byte table for U6. (3b) Two more STOCK points with `route-trace --cmoe -ngl 99`: a 2,048-token prompt at `-b 512` and `-b 2048` (expected 2-4 minutes each, budget recorded before launch); the 4,096-token point only if those two stay under 5 minutes. (4) Delete nothing; the stale 75 GiB `.incomplete` file in the Hugging Face cache stays until the owner says.
- **Acceptance.** The README commands reproduce M4, M5 and M8 within 5%; the U6 table is in this file.
- **Validation.** `python tools/dsv4-probe/bank_sweep_bench.py --extents build/dsv4-probe/extents-v41.json --layers 3 --chunk-mib 64 --qd 4` prints `GB_s` >= 3.4; `python tools/dsv4-probe/route_replay.py --dir build/dsv4-probe/v41-trace1 --skip-layers 0` prints the LRU row 56 / 71 / 80 / 87.5 / 90 / 90 within 0.5 points.
- **Docs.** `docs/currentstate.md`, `docs/AGENT_ENVIRONMENT.md` (the model path and shard facts).
- **Escalation.** M5 below 3.0 GB/s on a quiet machine: the ceiling in section 3 moves; report and re-derive DV-3.

#### T-DV-01 Fix the default build (size S)

- **Status:** `done` 2026-11-21 (the agent's autonomous acceptance under the owner's grant; results in section 11). **Depends on:** none. **Commit:** 96803cd9.
- **Goal.** A build with `LLAMA_LAYER_STREAMING` OFF compiles, so the "default behaviour unchanged" claim can be tested against a build that has none of the fork's code.
- **Scope.** `src/llama-context.h` (declaration of `reset_graph_reuse()` outside the `#ifdef`); nothing else.
- **Design / failure contract.** Declaration only; no behaviour change in either configuration; the vendored tree's own `AGENTS.md` is read first.
- **Steps.** Move the declaration; configure and build a CPU-only tree (`cmake -S third_party/llama.cpp -B build/llama-cpu -DGGML_CUDA=OFF -DLLAMA_LAYER_STREAMING=OFF`, forward slashes in tool paths) and the CUDA tree.
- **Acceptance.** Both configurations build; `llama-cli` of the CPU tree generates the 5-token smoke (" Paris...") on FILE.
- **Validation.** `cmake --build build/llama-cpu --config Release --target llama-cli` exits 0; the CUDA tree's `ctest -C Release -R "test-layer-streaming-(route-topk|host-mem)$"` still passes 2/2.
- **Docs.** `docs/currentstate.md`.
- **Escalation.** The mismatch is wider than one declaration: stop and report the list.

### Phase 1 - shared building blocks

#### T-DV-02 V4.1 adapter and capability probe (size S)

- **Status:** `done` 2026-11-21 (the agent's autonomous acceptance; acceptance amended by D-DV-12; results in section 11). **Depends on:** none. **Commit:** 1513a64a (with T-DV-04).
- **Goal.** `--inspect-model` and `llama_ls_probe_capability` accept `deepseek41` with a named policy instead of refusing.
- **Scope.** New `src/models/llama-layer-streaming-deepseek41.cpp` (both policies of P1), registration in `llama_ls_select_adapter`, `llama-layer-streaming.h`, the CMake source list, a host test `tests/test-layer-streaming-deepseek41-package.cpp`.
- **Non-goals.** Any graph change; any CUDA code.
- **Design / failure contract.** A layer missing any expected member is a hard error before any copy submission, never a partial package (the qwen35moe rule). The completeness test of P1 reads the GGUF header (host only) and fails on any tensor that is in no package and not static.
- **Steps.** (1) List the `llama_layer` members `deepseek41.cpp` creates (lines 139-210). (2) Write both package functions. (3) Test: package bytes per layer equal the extents table (2,654..3,928 MB for `moe-expert-bank`, +140..175 MB dense for `full-layer`). (4) Register.
- **Acceptance.** `llama-layer-streaming --inspect-model FILE` prints the adapter and both policies, the per-layer bytes and the largest package (3.66 GiB / 3.8 GiB), and exits 0 on the host with no CUDA.
- **Validation.** `ctest --test-dir build/llama-cuda -C Release -R "test-layer-streaming-deepseek41-package$" --output-on-failure` passes; the same command on the Qwen vehicles' `--inspect-model` output is unchanged.
- **Docs.** `docs/currentstate.md`, `docs/AGENT_ENVIRONMENT.md` (the V4.1 package table).
- **Escalation.** A member that cannot be expressed as a `llama_layer` pointer (an array-valued tensor): the adapter interface needs a second member kind; report before widening it.

#### T-DV-03 One graph body for `deepseek41` (size M)

- **Status:** `ready`. **Depends on:** T-DV-01 (to build the OFF configuration for the identity check). **Commit:** unfilled.
- **Goal.** `build_layer_attn_hc` / `build_layer_ffn_hc` members used by the stock constructor, with the stock output unchanged.
- **Scope.** `src/models/deepseek41.cpp`, `models.h`; nothing in the pass.
- **Design / failure contract.** Flint's pattern (`flint.cpp:78-170`): the pieces take the input HC state and layer index and return the new HC state; the stock constructor loops over them. Engram (layers 1, 14) is part of the layer piece. No change to any op, order or name (the callbacks `ffn_moe_topk-<il>` that `route-trace` reads stay).
- **Steps.** (1) Extract. (2) Teacher-forced run of 64 tokens on three prompts before and after through `route-trace` (CPU, no GPU needed): the traces and the logits must be bit-identical. (3) The same on CUDA under the mutex.
- **Acceptance.** DV-4's stock identity for FILE: first-token logprobs and 64-token greedy text bit-identical to the pre-change build on CPU and on CUDA; `trace-*.bin` files byte-identical.
- **Validation.** `build/dsv4-probe/bin/route-trace.exe ... --greedy` before and after, then `cmp` of the `.bin` files and of the `.json` `text` fields; expected: identical.
- **Docs.** `docs/currentstate.md`.
- **Escalation.** Any difference: revert the extraction step that introduced it (one op moved), do not proceed.

#### T-DV-04 `llama_expert_source`: the disk reader (size M)

- **Status:** `done` 2026-11-21 (the agent's autonomous acceptance; the DV-8 latency metric was redefined before any DV-8 gate ran, D-DV-13; results in section 11). **Depends on:** none. **Commit:** 1513a64a (with T-DV-02).
- **Goal.** A reader that fills pinned buffers from extent lists at the device rate (>= 3.0 GB/s for banks, <= 6 ms p50 per expert at qd 2), with no mmap fault path.
- **Scope.** New `src/llama-expert-source.{h,cpp}` (Windows overlapped `ReadFile`, `FILE_FLAG_NO_BUFFERING`, sector-aligned extents; a POSIX `pread` twin behind the same interface so the host tests run anywhere), a host test with synthetic files, and `tools/dsv4-probe/` bench hooks.
- **Non-goals.** The RAM tier policy (T-DV-11); any use inside the pass.
- **Design / failure contract.** Alignment: extents are widened to the sector size and the caller gets the exact range; a short read, an I/O error or a completion for a buffer already recycled is a hard error with the extent named. Pinned buffers are allocated once per reader (`cudaHostAlloc`, no privilege, M7); a failed allocation is refused loudly. The reader never touches CUDA streams; completion is a callback or a future.
- **Steps.** (1) Interface and the synthetic-file test (random extents, byte-exact comparison against `fread`). (2) Overlapped implementation with 2-4 readers. (3) `--probe` mode for U8 (idle then read). (4) Port `bank_sweep_bench.py` and `feed_chain_bench.py` numbers into a C++ bench `tools/dsv4-probe/expert-source-bench.cpp`.
- **Acceptance.** Byte-exact against `fread` on 1,000 random extents; the bench reproduces M4 and M5 within 5% on FILE; no allocation or copy beyond the pinned destination.
- **Validation.** `ctest -C Release -R "test-expert-source$"` passes; `expert-source-bench.exe --extents ... --layers 4 --chunk-mib 64 --qd 4` prints chain >= 3.4 GB/s on a quiet machine.
- **Docs.** `docs/currentstate.md`.
- **Escalation.** Overlapped reads slower than the thread-pool reads of M4 on this OS: keep the thread pool behind the same interface and record why.

### Phase 2 - layer-major prefill

#### T-DV-05 dsv4 memory replay spike (size M)

- **Status:** `ready`. **Depends on:** T-DV-03. **Commit:** unfilled.
- **Goal.** Answer U2 on the host with no GPU: does `llama_kv_cache_dsv4` replay per layer exactly?
- **Scope.** One host test `tests/test-lm-prefill-dsv4-replay.cpp`; nothing else.
- **Design / failure contract.** Build the cache with FILE's geometry (window 128, CSA ratio 2, HCA ratio 1, lid ratio 4, the compressor state shapes in the smoke log: CSA 2 x 512, HCA 1 x 512, lid 8 x 256). Replay a prompt in the order the pass uses (all chunks applied, then layer by layer, chunk by chunk) and in the stock order; for every (layer, chunk) compare the compressed-cache plan, the K / V cell indices, the ring read / write indices and the state rows after the chunk. Prompts of 700, 5,000 and 20,000 tokens at chunk 512 and 2,048. A mismatch is a hard failure with the first differing (layer, chunk, field).
- **Steps.** (1) Table of the `llama_kv_cache_dsv4` sites: per-ubatch, per-layer, shared (the iswa raw cache, `kv_csa`, `kv_hca`, `kv_lid`, three ring states). (2) The fixture. (3) If the ring metadata cannot be replayed, record the alternative (plans captured once per chunk and kept; a pass-private ring state per layer) with its memory cost. (4) Write decision D-DV-2 (P3 confirmed or amended).
- **Acceptance.** The table is in this file; the fixture passes for all six combinations, or the failing combination and its root cause are recorded with the amended P3.
- **Validation.** `ctest -C Release -R "test-lm-prefill-dsv4-replay$" --output-on-failure` passes 1/1, host only.
- **Docs.** This file (decision), `docs/currentstate.md`.
- **Escalation.** Neither replay nor the alternative fits: report the structural blocker with the numbers; Phase 3 continues alone.

#### T-DV-06 Piece builder and the slab at HC width (size L)

- **Status:** `blocked` on T-DV-02, T-DV-03, T-DV-05. **Commit:** unfilled.
- **Goal.** `--lm-prefill` runs the prefill of FILE layer by layer in UNCROWDED mode (R1), banks fed from the existing mmap source first (isolating the graph work from the reader work).
- **Scope.** `models/deepseek41.cpp` (`build_lm_graph` with the three kinds of flint: embed / HC init, one layer, head), `llama-lm-prefill.cpp` (the enable gate, the dsv4 memory class of P3, a slab row of 20,480 floats), `llama-graph.h` only if `llm_graph_lm` needs a field.
- **Non-goals.** The new reader (T-DV-07); crowded mode (T-DV-08).
- **Design / failure contract.** The pass hands the 4-wide HC state between pieces through the slab (f32 default; a bf16 slab is a separate decision after DV-2 shows it safe for the HC residual). The slab segment is sized from the free VRAM (Qwen's rule), 16,384 tokens in R1. Engram rows for a ubatch are computed by `engram_hash` per chunk exactly as the stock input does. A mismatch between the pass's piece and the stock layer output is a hard error in a debug mode that runs both on a short prompt (U1 timing comes from this task).
- **Steps.** (1) Embed + HC init piece. (2) Layer piece with attention only, compare with stock layer 0 and 2 (window, CSA). (3) Add the FFN with the stock `build_moe_ffn`. (4) Engram layers 1 and 14. (5) HCA layers and the indexer layers. (6) Head piece. (7) Time one layer for 2,048 / 8,192 / 16,384 tokens: answers U1.
- **Acceptance.** DV-2 (i) and (ii) at chunk 512 on FILE; the pass runs a 4,096-token needle prompt and answers; U1 recorded; the unit of equality is the per-layer hidden state.
- **Validation.** `LLAMA_LM_LOG=1 llama-server --lm-prefill ...` under `tools/with-gpu-lock.ps1`; `python -I tools/dense_equiv.py collect/compare` as in flint T-FL-04.
- **Docs.** `docs/currentstate.md`, the SDD addendum (section 8 of this plan).
- **Escalation.** The HC residual drifts above 1e-3 with the bf16 slab: keep f32 and record the cost; above it with f32: root-cause the op, do not widen the bar.

#### T-DV-07 Feed the pass from the disk reader (size M)

- **Status:** `blocked` on T-DV-04, T-DV-06. **Commit:** unfilled.
- **Goal.** The sweep reads banks through `llama_expert_source` into a pinned ring and copies them to the slots; UNCROWDED PP at the DV-3 bar.
- **Scope.** The feed worker of `llama-layer-streaming.cpp` (a second source kind next to the mmap source), the pass's slot feed; telemetry events for reads and copies.
- **Design / failure contract.** The existing slot invariants hold unchanged: a slot is readable only after its copy event, reusable only after every consumer finished, a stale generation is a loud failure. The reader's chunks are 64 MiB, the ring holds 3 banks (11 GiB pinned, M7), the lead over the copy is bounded by the ring, never by VRAM. Request order is ascending layer; a layer is requested once per segment. A read error aborts the pass loudly (no silent fallback to mmap).
- **Steps.** (1) Source kind and ring. (2) Trace events (`bank_read`, `bank_copy`, `slot_ready`). (3) PP matrix: 4k, 24k tokens, STOCK first and last. (4) U8 probe inside the sweep.
- **Acceptance.** DV-3 UNCROWDED at 4k and 24k (>= 3x and >= 10x), DV-8, the telemetry checker passes (`--check-telemetry`), and the trace has zero mmap-fault reads of expert tensors.
- **Validation.** `powershell -NoProfile -File tools\with-gpu-lock.ps1 -Command "python tools/dense/win-batch.py build/dense/win/batch-dsv41-t07.txt --exe build\llama-cuda\bin\Release\llama-server.exe" -VerdictTag dsv41-t07` exits 0 (exit 10 = unattested, rerun); every arm prints `prefill` rows with `needle: true`.
- **Docs.** `docs/currentstate.md`.
- **Escalation.** The chain is below 85% of M5 inside the pass: profile the stage (nsys runtime-API plus memcpy tables joined on `correlationId`, the G23 tooling) before touching a knob.

#### T-DV-08 Crowded mode: the full-layer package (size M)

- **Status:** `blocked` on T-DV-07. **Commit:** unfilled.
- **Goal.** PP at >= 0.90x of UNCROWDED with 16,000 MiB kept free.
- **Scope.** `full-layer` policy end to end: static set on the device (output, HC, norms), one slot of dense + bank, slab 4,096 f32 (0.6 GiB), the preflight byte account (checked against the allocator's own `sched_reserve` lines, AGENTS.md G19 lesson), the decision on bf16 slab.
- **Design / failure contract.** The preflight refuses at start-up with the byte account when `static + slot + slab + compute + 16,000 MiB > free`; a pass that cannot make room declines to the ordinary path with the G37-style log line (never a silent run of another layer's data).
- **Acceptance.** DV-3 CROWDED rows at 4k and 24k and DV-7: both minima reported, the strict whole-run bar met or the byte account says why not.
- **Validation.** As T-DV-07 with `--fit-target 16000` rows in the matrix.
- **Docs.** `docs/currentstate.md`, `docs/AGENT_ENVIRONMENT.md`.
- **Escalation.** Crowded PP < 0.90x: the host ring depth, the H2D serialisation and the segment length are the three knobs; measure each before changing any.

#### T-DV-09 Server flags, small-prompt routing and the gates (size M)

- **Status:** `blocked` on T-DV-08. **Commit:** unfilled.
- **Goal.** The user-facing behaviour: `--lm-prefill` on FILE with the break-even threshold, refusals, `/props` fields; DV-1, DV-2, DV-4.
- **Scope.** `tools/server/` flag plumbing for the new options (`--expert-ram-mib`, the reader's queue depth), the threshold, the equivalence collection of `tools/dense_equiv.py` for FILE.
- **Acceptance.** DV-1, DV-2 (all of it), DV-4 (Qwen control included).
- **Validation.** The commands of flint T-FL-04/05 with FILE; the `ctest` host set; `test-backend-ops` suites with `sync-tbo-compare`.
- **Docs.** `docs/currentstate.md`, `docs/layer-residency-sdd.md` addendum, `README` option table.
- **Escalation.** Any DV-4 difference on Qwen: the change is not isolated enough; return it to the Planner.

### Phase 3 - hybrid decode (starts after T-DV-04; independent of Phase 2)

#### T-DV-10 Generalise the hybrid hook to V4.1 (size M)

- **Status:** `done` 2026-11-21 (the agent's autonomous acceptance; the engine's source of expert bytes is still the pageable mmap, T-DV-11 replaces it; results in section 11). **Depends on:** T-DV-03. **Commit:** c1a24eea (engine, hook, tests); the nvcc finding that blocked the GPU checks: a5a441ca.
- **Goal.** `llama_moe_hybrid_build_ffn` returns a graph for V4.1 instead of the stock fall-back / abort, with identical routing (DV-5).
- **Scope.** `llama-moe-hybrid.cpp` (gating 4, the selection bias, the clamped SwiGLU, the guards), `ggml-cuda.h` (`MAX_EMBD`), the CUDA mailbox code if U5 says so, `llama-moe-lean.h` tests for the four IQ types, the call site in `deepseek41.cpp`.
- **Design / failure contract.** The router stays the stock graph's (GPU `build_moe_ffn` pieces: logits, bias, top-k, weights), so ids and weights are bit-identical by construction; only the expert matmuls move. The clamp (10.0) is applied in the GPU expert path and in the host kernel at the same point of the SwiGLU as `build_moe_ffn`. Anything the hook does not support aborts loudly at start-up (no silent stock fallback while the flag is on). The DUP-ids flag is re-checked for FILE (all quantised banks: not needed, asserted).
- **Steps.** (1) Host test: the four IQ type pairs on the lean kernels against the ggml reference (U4). (2) Gate, bias, clamp in the hook. (3) `MAX_EMBD` (U5). (4) Teacher-forced id / weight capture, HYB against STOCK (DV-5). (5) Lean self-check run.
- **Acceptance.** DV-5; `test-moe-lean-expert` covers the four IQ pairs; no change for Qwen / flint (`test-moe-hybrid-dup-ids` and the Qwen hybrid smoke pass).
- **Validation.** `ctest -C Release -R "test-moe-lean-expert$|test-moe-hybrid-dup-ids$"`; `LLAMA_MOE_HYBRID=1 LLAMA_MOE_HYBRID_LEAN=2 route-trace ... --greedy` under the mutex, 128 tokens.
- **Docs.** `docs/currentstate.md`.
- **Escalation.** The host IQ kernels differ from the GPU ones beyond the lean tolerance: record the sizes, and treat it as the DV-5 failure it is; do not loosen the tolerance.

#### T-DV-11 Host miss path through the reader, with the RAM tier (size L)

- **Status:** `in-progress` (first part done: `llama_expert_pool` and its host test, commit ac49cc03; the engine does not use it yet). **Depends on:** T-DV-04, T-DV-10. **Commit:** unfilled.
- **Goal.** The engine's host leg reads expert slices from the RAM pool or, on a miss, through `llama_expert_source`, instead of faulting mmap pages; policy of P5.
- **Scope.** The engine's source view of `h_up / h_gate / h_down`, a pool class (per layer, slot = expert slice, pinned memory, decayed-frequency over LRU, admission by the engine's existing popularity), telemetry (`ram_hit`, `ram_miss`, `disk_read` with latency), the flag and its floor (U9).
- **Design / failure contract.** A miss is read asynchronously and the host leg waits only for the experts its request needs; the VRAM cache logic (promotions, resize, the keep-stats-across-resize rule) is untouched. The pool never changes which experts the router chooses; it changes where bytes come from. Pool growth refuses below the floor and is reported at start-up.
- **Steps.** (1) Replace the mmap pointer of a miss with a pool lookup + reader fallback. (2) The policy, replayed offline against `route_replay.py` first (it must reproduce M8 within 1 point). (3) Seed the decode popularity from the last prefill's router ids. (4) U9.
- **Acceptance.** The replayed hit rates match the offline tool; decode latency percentiles per miss are recorded (DV-8); DV-6 partial (RAM tier on, UNCROWDED).
- **Validation.** `python tools/dsv4-probe/route_replay.py --dir build/dsv4-probe/v41-trace1 --skip-layers 0` for the offline numbers; the HYB run under the mutex with `LLAMA_MOE_HYBRID_LOG=<path>.jsonl` (one record per decoded token); the hit counters must agree with the replay for the same trace to within 1 point.
- **Docs.** `docs/currentstate.md`.
- **Escalation.** The tier does not beat the OS page cache at equal RAM (the baseline in M1/M2 already benefits from it): report the numbers; the tier is then justified only by the async reads and the pinned-copy path, which the plan states plainly.

#### T-DV-12 Decode acceptance (size M)

- **Status:** `blocked` on T-DV-11. **Commit:** unfilled.
- **Goal.** DV-6 and DV-7 with the repeated, counterbalanced arms of the Qwen TG sessions (`tools/run-tg-arms.py`, `"counterbalance": true`, 3 repeats, mains check).
- **Acceptance.** DV-6 and DV-7, honest write-up of the CROWDED case (no VRAM cache: the decode there is the RAM-tier + host path alone).
- **Validation.** `python tools/run-tg-arms.py <spec>`; the spec lists STOCK, HYB UNCROWDED, HYB CROWDED, 4k context.
- **Docs.** `docs/currentstate.md`.
- **Escalation.** < 2x: the token anatomy (the engine's timeline line) names the stage; report with it.

### Phase 4 - sharing the tier and the Engram path

#### T-DV-13 One RAM tier for the sweep and for decode (size M)

- **Status:** `blocked` on T-DV-07, T-DV-11. **Commit:** unfilled.
- **Goal.** The pass consults the pool before reading a bank (per-expert extents for the experts present, whole bank otherwise), and a repeated prompt in a multi-turn session sees fewer than 37 s of reads.
- **Acceptance.** The second cold prompt of a session reads fewer bank bytes than the first by the pool's hit share; the first prompt is unchanged; no decode-hot slice is evicted by a sweep (counter).
- **Escalation.** The mixed policy costs more than it saves at a 25 GiB pool: keep two pools and report.

#### T-DV-14 Engram table path (size S-M)

- **Status:** `blocked` on T-DV-04. **Commit:** unfilled.
- **Goal.** Answer U7 and, if the lazy mmap read is a visible cost, route it through the reader with an exact token-id prefetch.
- **Acceptance.** The rows per ubatch and the time they cost are in this file; a change only if they exceed 2% of the PP wall or 5% of a TG step.

## 8. Not planned here (recorded so they are not mistaken for scope)

The DSpark draft head and any speculative decoding; vision; V4 Flash (`deepseek4`) and other quantisations of V4.1 (a Q4 file doubles every disk number, so the sweep would be ~80 s: the plan's bars are for FILE); multi-GPU; HDD tiers (U10); `-np > 1` and the server's prefill-fuse / prearm / canonical modes (separate plan, as for flint); cache-aware routing (it would change router output and breaks the exactness invariant); upstream-facing work. An SDD addendum for the `dsv4` memory class and the `full-layer` policy is part of T-DV-06 / T-DV-08 and is additive, not a redesign.

## 9. Decisions for the owner (each has a recommended default; the plan runs on the defaults)

1. **Regimes.** R1 (the whole card, no keep-free rule) first, R2 (16,000 MiB kept free) second. Recommended: both are acceptance rows, R1 gates Phase 2's first merge. Alternative: R2 only (the charter's crowded case), which makes T-DV-08 the first task and removes the two-slot window from the design.
2. **File.** Acceptance on the downloaded `UD-IQ1_M` only. A better quantisation (Q4 class, 501 GB) cannot be held by any tier here; it multiplies disk time by about 2 (sweep ~80 s) and is therefore a separate measurement, not a gate.
3. **RAM budget.** The tier is a flag with a floor; the default is a fraction of free RAM at start (the machine had 28.7 GiB free with other applications open). Recommended default: 40% of free RAM, never more than 28 GiB (the range M7 verified).
4. **HDD.** Not a gate (no drive to measure). If the model's real home is an HDD, tell me the drive and I will add a measured row; the reader and the sweep are device-agnostic, and the sweep is the HDD-friendly access pattern (1.1-1.5 GB sequential extents, 3 per layer).
5. **Build fix (T-DV-01).** Moving one declaration out of an `#ifdef` in the vendored tree. Recommended: yes (it makes the default configuration buildable again and it cannot change behaviour).
6. **Commit of `tools/dsv4-probe/`** as one unit (T-DV-00). Recommended: yes, after you read the README; nothing is committed now.

## 10. Decision log

- **D-DV-1 (2026-11-21).** Read-ahead lives in host pinned memory, not VRAM. Reason: M4/M5 show the disk (3.5 GB/s) is 4x slower than PCIe (14.4 GB/s) and 7x slower than a layer's expected compute, so extra VRAM slots buy nothing; crowded mode then costs one slot. Reversible: yes. Evidence: `build/dsv4-probe/bank-sweep-v41.json`, `feed/a1.json`..`c1.json`.
- **D-DV-2 (2026-11-21).** Prefill before decode (charter), but T-DV-10 / T-DV-11 do not wait for Phase 2 (different files, no shared state except the reader). Reversible: yes.
- **D-DV-3 (2026-11-21).** Do not rely on the stock mmap path as the expert source for either feature. Reason: M2 (68 s for 556 tokens, 479 ms/token) and the earlier mmap-versus-unbuffered result (4x). Reversible: the mmap source stays as the fallback of T-DV-06.
- **D-DV-4 (2026-11-21).** No static hot-set pinning from other prompts. Reason: M8 (25% pinned covers 36% of uses; recency does the work). Reversible: yes.
- **D-DV-5 (2026-11-21, autonomous; owner decision 1 of section 9).** Both regimes are acceptance rows; R1 (the whole card) gates the first merge of Phase 2, R2 (16,000 MiB kept free) follows in T-DV-08. Options: R1 only, R2 only, both. Reason: the charter's third rule (PP must hold when VRAM is crowded) makes R2 mandatory, and R1 is the smaller engineering step. Reversible: yes.
- **D-DV-6 (2026-11-21, autonomous; decision 2).** Acceptance is on the downloaded `UD-IQ1_M` file only; other quantisations get arithmetic, not a gate. Reason: it is the only file on the machine and disk time scales with bytes. Reversible: yes.
- **D-DV-7 (2026-11-21, autonomous; decision 3).** The RAM tier is a flag (`--expert-ram-mib`), default 40% of the free RAM at start, never above 28 GiB (the range M7 verified), refused below 2 GiB. Reason: free RAM was 28.7 GiB with the owner's other applications open. Reversible: yes.
- **D-DV-8 (2026-11-21, autonomous; decision 4).** No HDD gate (no drive to measure); the reader is device-agnostic and every HDD figure stays labelled "modelled". Reversible: yes (a measured row can be added when a drive is available).
- **D-DV-9 (2026-11-21, autonomous; decision 5).** T-DV-01 goes ahead: one declaration moves out of an `#ifdef`. Reason: the definition is unconditional, so the move cannot change behaviour in either configuration. Reversible: yes (one hunk).
- **D-DV-10 (2026-11-21, autonomous; decision 6).** Local commits per task are the agent's decisions; `tools/dsv4-probe/` is committed with T-DV-00. Pushes, pull requests and anything outward-facing are never taken (AGENTS.md never-autonomous list). Reversible: yes (local history).
- **D-DV-12 (2026-11-21, autonomous; T-DV-02).** `llama-layer-streaming --inspect-model` stays Qwen-only (it is the layer-streaming RUNNER's inventory, requires the Qwen SSM keys, and the runner has no V4.1 graph). T-DV-02's acceptance changes from "`--inspect-model` prints the adapter" to a host test that loads the real file's metadata (`no_alloc`, no CUDA) and proves the packages by byte count and by tensor name (Part B of `test-layer-streaming-deepseek41-package`). Reason: extending the Qwen inventory to V4.1 would be a second, unused code path; the model-load check tests the adapter itself. Reversible: yes. The capability probe reports `deepseek41` as unsupported for the runner with a stated reason (as flint does) until T-DV-06.
- **D-DV-13 (2026-11-21, autonomous; T-DV-04).** The DV-8 decode-miss metric is the wall time per expert over a batch of 240 misses (<= 3.0 ms at 4 readers), not a per-expert p50 latency at queue depth 2. Reason: the C++ reader measured 2.45 ms per expert at 4 readers (3.51 GB/s, the device ceiling) but only 4.07 ms at 2 readers (2.11 GB/s), against the earlier Python figure of 2.91 ms at queue depth 2; the metric must name the reader count it is measured at, and the default reader count is 3-4. Made before any DV-8 gate ran. Reversible: yes. Open item for T-DV-11: why 2 readers reach 2.1 GB/s here and 3.0 GB/s in the Python bench (cold versus repeated regions are the suspect, untested).
- **D-DV-14 (2026-11-21, autonomous; found by the first hybrid run on V4.1, T-DV-10).** The engine page-locks ALL host expert ranges at start ("so promotions DMA straight from the model's memory") and aborted on V4.1 with `host range registration failed (884740096 bytes): out of memory`. Interim: a pin budget (`LLAMA_MOE_HYBRID_PIN_MIB`, default 24 GiB); above it nothing is registered and the engine reads the model's mapped, pageable memory (promotions copy from pageable memory, the host leg faults pages). That is the OS-page-cache baseline of the RAM tier and what T-DV-10 / T-DV-12 first measure. Final design for T-DV-11 (replaces the interim): the engine gets ENGINE-OWNED tensor views `h_up / h_gate / h_down` (the roughly ten sites that read `h_*[l]` at `llama-moe-hybrid.cpp:555, 588, 598, 826-840, 935, 1354, 1389-1392, 1500, 1532, 2935` then need no other change) whose `data` points into a reserved virtual range per bank; an `ensure(layer, expert ids)` before every host request, promotion and refill reads the missing slices through `llama_expert_source` (into aligned staging, then a copy to the slice because a 3.0 MB slice starts at an arbitrary 4 KiB skew) and commits their pages; eviction decommits them. The model's own tensors stay untouched, so the stock path (prompts of 5+ tokens run the stock graph) keeps working from the mapped file. Reversible: yes (flag-gated, the interim stays as the fallback).
- **D-DV-15 (2026-11-21, autonomous; found while validating T-DV-10).** Every V4.1 GPU gate is run on a build made by nvcc 12.3 (PTX for compute_90, JIT on the driver) until a fixed toolkit is installed, because the nvcc 13.2 build computes the IQ1_S / IQ2_S banks wrong (section 2, fork code facts). Options: (a) ask the owner to install CUDA 13.3 / 13.1 / 13.0 (admin install, outside this repository's authority, so not done); (b) the 12.3 PTX build (chosen; reversible, the probe `tools/dsv4-probe/cuda-iq-probe.cu` re-checks any toolkit in a minute); (c) stay on CPU kernels for these banks (not a layer-major prefill). Consequences: (1) the stock GPU numbers M2 (8.2 tok/s at 556 tokens, 479 ms/token) and the TG comparison of 2026-11-21 were measured while the GPU path produced garbage, so they are TIMINGS of the same work but not of a correct generation, and every DV ratio is re-measured on the 12.3 build before it is quoted; (2) the PTX build runs kernels JIT-compiled by the driver at first use (a one-time cost per kernel, cached in the driver's compute cache; `CUDA_CACHE_MAXSIZE` is raised for the runs), and speed on the compute_90 code paths is not the speed of native sm_120 code, which is stated beside every number. A native sm_120 SASS build of the 12.3 PTX is not possible (12.3 cannot target sm_120).
- **D-DV-11 (2026-11-21, autonomous).** The contract DV of section 6 is the acceptance contract. It was written before the first run of any DV gate; no DV criterion has been run yet. Ambiguities take the stricter reading: DV-3's "best STOCK arm" is chosen by the stock arm's own best result, never the arm that makes the ratio look good, and DV-5 identity means bit-identical, not "close".

## 11. Results

### Evidence phase (2026-11-20 / 21; the agent's own runs, NOT the owner's acceptance)

Commands (all under the mutex when CUDA was involved; raw files in `build/dsv4-probe/`, untracked):

- Extents: `python tools/dsv4-probe/gguf_extents.py <shard1> --out build/dsv4-probe/extents-v41.json`.
- M1 / M8: `build/dsv4-probe/bin/route-trace.exe -m <shard1> -p build/dsv4-probe/v41-trace1/prompts.txt -o build/dsv4-probe/v41-trace1 -t 16 -ngl 0 -b 512 --temp 0.8 --seed 1234` with `CUDA_VISIBLE_DEVICES=-1`, then `python tools/dsv4-probe/route_replay.py --dir build/dsv4-probe/v41-trace1 --skip-layers 0`.
- M2 / M3: the same exe with `-ngl 99 --cmoe -b 512 --greedy`, prompts `build/dsv4-probe/gpu-base/pp500/prompts.txt`, wrapped by `tools/with-gpu-lock.ps1 -AllowUnprovenanced` (the wrapper's provenance gate reports the attestation as waived; these rows are exploratory, not certified).
- M4: `python tools/dsv4-probe/bank_sweep_bench.py --extents build/dsv4-probe/extents-v41.json --layers 3 --chunk-mib 16 64 --qd 1 2 4 8`.
- M5: `python tools/dsv4-probe/feed_chain_bench.py --extents ... --layers 4 --chunk-mib 64 --qd 4`, runs `a1`, `a2`, `b1`, `c1`, `t2` under the mutex.
- M7: a 28 GiB `cudaHostAlloc` loop (scratchpad script), freed.

Not run and not claimed: any layer-major prefill, any hybrid decode, any HDD, any V4.1 PP/TG number from the fork's features, the compute time of a V4.1 layer (U1), the Engram read cost (U7), the dsv4 replay (U2).

Known defects found on the way and left alone: the OFF-configuration build break (T-DV-01); the stale prebuilt `llama-completion.exe` / `llama-server.exe` in the main checkout (they crash on start against the newer `llama.dll`, which is why STOCK in this plan is `route-trace` and why T-DV-07 and later must build their own server). The first of the two (T-DV-01) is fixed below.

### Results T-DV-01, T-DV-02, T-DV-04 (2026-11-21; the agent's autonomous acceptance under the owner's grant, NOT owner approval; each certifies only its own acceptance line, on this machine, mains power, GPU idle)

Environment note: the worktree has its own build trees, `build/llama-cpu` (CPU only, `LLAMA_LAYER_STREAMING=OFF`) and `build/llama-cuda` (the main checkout's flags: CUDA, sm_120, `LLAMA_LAYER_STREAMING=ON`, no OpenSSL), both untracked; the CUDA tree compiled its 147 CUDA sources in about 25 minutes.

**T-DV-01 (96803cd9).** The declaration of `reset_graph_reuse()` moved out of the `#ifdef`; nothing else. Hypothesis (a build with the option OFF fails only on that member) and its check: `cmake --build build/llama-cpu --config Release --target llama` exit 0 (`llama.dll` built) after the move. Acceptance: (1) both configurations build; (2) DeepSeek V4.1 through the OFF-configuration library, `route-trace.exe` built against `build/llama-cpu`, `-ngl 0 --greedy`, 5-token prompt: tokens `[11111, 16, 455, 446]`, text " Paris. The E", routing trace `trace-smoke.bin` BYTE-IDENTICAL (`cmp`) to the earlier run of the ON build; (3) the CUDA tree with the option ON rebuilt with the change and its host tests pass (`test-layer-streaming-` layout, model-inspect, descriptors, route-topk, host-mem: 5/5, then 7/7 with the two new tests). Not run: `llama-cli` of the OFF tree (the OFF tree was configured without tools, the library plus `route-trace` is the equivalent end-to-end check).

**T-DV-02 (1513a64a).** `models/llama-layer-streaming-deepseek41.cpp`: adapters `deepseek41` (bank, `merge_resident`) and `deepseek41-full` (full layer), `select_adapter(LLM_ARCH_DEEPSEEK41)` returns the bank adapter, `select_adapter(LLM_ARCH_DEEPSEEK4)` stays null (V4 Flash is not supported). Part A fixtures pass (member order and counts: 3 bank members; 24 full members for a plain layer, 31 for a compressor / indexer owner, 33 with Engram, 34 with the vision bias; refusals for a missing or zero-byte bank and for a missing required weight, each leaving an empty package). Part B on the real file (`DSV41_GGUF=<shard 1> CUDA_VISIBLE_DEVICES=-1`, metadata-only load, 3.5 s): 40 layers; bank packages hold **132.215 GB** (the extent table says 132.21 GB), the largest bank package is **3.658 GiB**; the full packages hold 138.557 GB (= the banks + 6.34 GB of dense, indexer, compressor, HC and Engram weights), the largest full package **3.789 GiB**; **all 1,039 `blk.*` tensors of the file are assigned to exactly one full-layer package** (the other 4 tensors of the 1,043 are `token_embd`, `output_norm`, `output` and the Engram table, the statics). Acceptance amended by D-DV-12. Cross-layer note found while reading the graph (U11): layers read `topk_of`, `comp_row_of` and `pre_prev` values of other layers as graph tensors, never other layers' weights, so a package never needs a tensor of another layer.

**T-DV-04 (1513a64a).** `llama_expert_source` plus `test-expert-source` (unbuffered mode on this machine: 1,000 random extents of 1 byte to 3 MiB at any alignment, edge extents at the end of the file whose widened extent runs past it, the whole 96 MiB file in one request, 1 / 2 / 4 readers, exactly one callback per request, byte-exact against the position function; every refusal; a file deleted after `open()` fails loudly and names the file; a refused batch queues nothing). The POSIX branch (`pread`) compiles in the same file but was NOT exercised (Windows only here). Bench `tools/dsv4-probe/expert-source-bench.exe` on the five real shards, 4 layers = 13.02 GB of banks in 64 MiB chunks: 2 readers **2.97 GB/s**, 3 readers **3.45 GB/s**, 4 readers **3.46 GB/s** (sweep of the 123.1 GiB in 38.2 s; the Python bench M4 gave 3.53-3.58 GB/s, so the C++ reader is 2.5-3.5% under it, inside the 5% bar); experts mode, 240 random experts (720 reads of ~3 MB): 2 readers 4.07 ms per expert wall (2.11 GB/s), **4 readers 2.45 ms per expert wall (3.51 GB/s)**; per-read time p50 about 9.5 ms at 4 readers (queueing at the device ceiling). Open item: 2 readers reach 2.1 GB/s on random expert extents here against 3.0 GB/s in the Python bench (D-DV-13).

### Results T-DV-10 and the CUDA toolchain finding (2026-11-21; the agent's autonomous acceptance under the owner's grant, NOT owner approval)

**Routing identity (DV-5), measured.** With `LLAMA_MOE_HYBRID=8` and `LLAMA_MOE_HYBRID_ROUTE_CHECK=1` (the library's own callback compares the hook's `ffn_moe_topk` ids and `ffn_moe_weights_norm` against a stock router built from the same input), 3 prompts x 48 decode steps x 40 layers = **5,760 layer-steps: ids EQ 5,760, weights EQ 5,760, NE 0** (`build/dsv4-probe/t10/long-chk/`). The same check passes on the 4-step smoke (160 / 160). Lean host leg: `test-moe-lean-expert` 6,532 checks, 0 failures, with the five IQ type pairs of the file (iq1_s/iq1_s, iq1_s/iq2_xxs, iq2_xxs/iq2_s, iq2_xxs/iq2_xs, iq2_xs/iq2_xs) and the clamped SwiGLU at limits 10 and 0.5, lean bit-identical to the graph; the 128-token lean-leg self-check (`LLAMA_MOE_HYBRID_LEAN=2`) printed no mismatch. Non-regression: Qwen3.6-35B-A3B Q4_K_S, hybrid 16 slots, 3 prompts x 48 tokens, old main-checkout DLLs against the new build: expert ids and generated tokens byte-identical; `test-moe-hybrid-dup-ids` 80 checks, 0 failures. Trap found: with the library's debug callback installed (route check without a caller callback) the hybrid text of V4.1 turned to garbage after the first token while ids and weights stayed EQ; the check proves the routing, the text is judged without it.

**The GPU path of the nvcc 13.2 build is wrong for IQ1_S / IQ2_S / IQ3_S (D-DV-15).** Every stock-style GPU run before the 12.3 build generated garbage text for prompts of 45+ tokens (`Kasipak ...`) although the CPU path was coherent; the 5-token smokes had hidden it. `tools/dsv4-probe/cuda-iq-probe.cu` and `test-backend-ops` (all numbers in section 2) isolate it to the compiler. After the build with nvcc 12.3 (PTX compute_90, `build/llama-cuda123`): `test-backend-ops` MUL_MAT iq1_s 51 OK, iq2_s 51, iq3_s 51; MUL_MAT_ID iq1_s 6, iq2_s 6, iq2_xxs 77, all 0 FAIL; the probe says `RESULT: all correct`; stock and hybrid text are coherent and agree ("The mixture-of-experts (MoE) model reads far fewer weights ...", "Let t be the time in hours after 9:00 ...").

**TG on the 12.3 build** (route-trace `--cmoe -ngl 99`, 3 prompts x 48 greedy tokens, steps 9-48, mains power, page cache warm from the earlier runs, so these are not cold numbers; short runs, the VRAM cache has not converged): STOCK median **248 ms/token (4.03 tok/s)**, p95 386; hybrid 8 slots/layer 227 ms (4.40 tok/s), hit rate 32-38%; hybrid 40 slots 227 ms (4.40 tok/s), hit rate 43-48%; hybrid 47 slots with the lean host leg **195 ms (5.13 tok/s)**, hit rate 44%. The token anatomy of the 47-slot run: 211 ms = attention 31 ms + overlap 6 ms + stall 174 ms, of which the host leg serves 180 ms per token (40 layers, 4.6 ms average per request, 3-4 misses per layer). So the host leg, not the GPU, bounds the step; DV-6 (2.0x) is NOT reached by this configuration and no speed-up above 1.27x is claimed. What moves it: the miss count (a longer run and a seeded cache, the 47-slot arm hit 44% after only 47 tokens, M8's replay says 64-76% at this capacity once the cache has learned), the cost of a miss (pool + reader instead of the page cache, T-DV-11) and prefetch. A 40-slot arm with the lean leg died with a device-side wait timeout (`moe_hybrid_wait_add ... timed out`, exit 0xC0000409) while a cold request waited for the SSD; the default limit is now 20 s for disk-backed experts; the pageable-memory promotions are a deadlock risk of their own (a pageable `cudaMemcpyAsync` can take the driver lock while the GPU spins, AGENTS.md G5), which T-DV-11's pinned pool removes.
