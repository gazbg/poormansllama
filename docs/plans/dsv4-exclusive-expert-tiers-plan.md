# DeepSeek V4.1 decode: hybrid MoE fix and exclusive expert tiers (VRAM + RAM + disk)

Status: DRAFT (written 2026-11-22 from the owner's instructions; nothing implemented yet except the crash triage under T-HX-1).
Related: `docs/plans/deepseek-v41-support-plan.md` (the prefill pass, T-DV-10 hybrid hook, T-DV-11 pool, decisions D-DV-1..33), `docs/layer-residency-sdd.md`.
Autonomous mode is in effect (owner grant, AGENTS.md): decisions below are the agent's, recorded, reversible; acceptance will be the agent's own.

## 1. Owner instructions this plan answers (2026-11-22)

1. For DeepSeek the fit target is ignored: the full GPU is used. No lower GPUs are targeted. (The crowded-mode bar of the V4.1 plan is withdrawn for DeepSeek: D-DV-34.)
2. Fix the hybrid MoE mode: `llama-server --hybrid-moe` must not crash with V4.1.
3. The V4.1 experts (132 GB) are far bigger than VRAM and RAM. Today the VRAM expert cache and the host copy of the same experts overlap (the host side is the OS page cache or the pool). Make the tiers **exclusive**: when an expert leaves VRAM it is copied DOWN into system RAM instead of being freed; what RAM holds and what VRAM holds are different experts, so the capacities add up (about 16 GB of VRAM weights + 50-55 GB of RAM = ~70 GB of the 132 GB of experts). Eviction from RAM goes to disk (the data is immutable, so dropping a RAM copy needs no write). Work out the fastest way to swap (spare slot on one side so a copy down and a copy up run at the same time). Plan first, with the experiments that have to be done.

## 2. Goal and observable outcome

Decode (TG) of DeepSeek V4.1 with `llama-server --hybrid-moe` (and after a layer-major prefill by `--lm-prefill`), on this 24 GB GPU + 61.7 GiB RAM + NVMe machine: starts reliably, produces the same routing and (within hybrid numerics) the same text as stock, and generates faster than the arms that exist today, because a larger share of every token's 240 expert activations (40 layers x 6) is served from VRAM or RAM instead of the disk.

Observable: `moe_hybrid` statistics (per-tier hit counts, swaps per token, disk reads and bytes per token), token anatomy (the engine's timeline line), tokens per second on the fixed decode shape (section 8).

## 3. Facts this plan stands on (all measured or read from the tree; sources named)

| Fact | Value | Source |
|---|---|---|
| Routed experts of the file | 132.2 GB = 15,360 experts (40 layers x 384), 8.6 MB average (6.9-10.2 MB by layer: IQ1_S layers 0-19, IQ2_XXS / IQ2_S / IQ2_XS after) | plan section 2, `gguf_extents.py` |
| An expert = three slices (up, gate, down), contiguous in the engine's cache layout (`nb[2]` stride per expert), NOT adjacent in the file (three reads of ~3 MB) | | `llama-moe-hybrid.cpp:583-631` (`alloc_cache_layer`, `queue_expert`), plan T-DV-04 |
| VRAM cache today: per layer `slots_l[il] + 1` slots (the last is a zero slot a miss points at), same slice layout as the model's banks | | `llama-moe-hybrid.cpp:583-598` |
| Promotion = a batched DMA on an auxiliary stream (`submit_dma0`), published only after the copy completed; the victim leaves the published map at once and its slot is overwritten (nothing is kept) | | `llama-moe-hybrid.cpp:100-125, 622-667` |
| Policy: per expert an EMA score; per token the up to 8 best uncached experts of a layer are paired with the 8 worst cached ones; the B largest gains over all layers are promoted (B = 16 measured) | | header comment `:100-125` |
| The engine already has a second, disjoint tier (G1: a second GPU): "swaps for tier 1; candidates are the best experts held by neither tier, victims the worst tier-1 experts; an expert the main cache also holds goes first" | precedent for N disjoint tiers | `llama-moe-hybrid.cpp:528, 2735` |
| Host leg (CPU computes the experts that missed VRAM): the lean leg reads a bank as `data + expert * expert_bytes` (base + stride), so a bank may be any contiguous array of expert slots if the ids it gets are slot indices | | `llama-moe-lean.h:73-96` |
| `llama_expert_pool` (T-DV-11) is a RAM tier of slices read from the files (unbuffered, 3 readers), addressed like the model tensor through reserved virtual ranges, commit / decommit per page, LRU, NOT page-locked, blocking `acquire` | | `llama-expert-pool.h` |
| Measured decode (route-trace, 3 short prompts x 96 tokens, steps 9-96, synchronised timer): STOCK 220 ms/token (4.53 tok/s); hybrid 47 slots + lean leg on the OS page cache 160 ms (6.27 tok/s); the same with a 24 GiB pool 182-238 ms (the pool loaded 41-53 GB per prompt, host requests waited 17-59 s in total) | the pool loses to the page cache | plan, rounds 3 / 7 |
| Hit rate of the VRAM cache: 0.54-0.64 at 47 slots per layer (12% of the experts), short runs | | plan round 7 |
| Routing replay on V4.1 (5 prompts x 128 tokens, cold-start capped at ~90%): LRU hit 56 / 71 / 80 / 87.5 / 89.8 / 90% at 5 / 10 / 15 / 25 / 40 / 60% of the experts per layer; locality 35% (an expert reused from the previous token); a static hot set from other prompts is weak | | `v41-replay1.txt`, memory `project-dsv4-disk-tier-probe` |
| Disk: unbuffered NVMe 4.2 ms per expert at queue depth 1, 2.6-2.75 ms at depth 2-8 (3.5-3.7 GB/s); inside a pass only ~2.5-2.85 GB/s | | plan T-DV-04, round 2 |
| PCIe H2D: 14.4 GB/s pinned (one 3.4 GB bank in ~240 ms); an extra promotion costs ~24 us of GPU / PCIe time through contention with the GPU's small mailbox transactions; a pageable `cudaMemcpyAsync` can take the driver lock while the GPU spins (the G5 deadlock) | the RAM tier must be page-locked | AGENTS.md (G17c, G5, G23) |
| Pinned memory verified: 28 GiB (M7). RAM: 61.7 GiB total, 32.1 GiB free right now with the owner's applications open (28.7 GiB at plan time). The prefill pass keeps 7.3 GiB of pinned ring while enabled plus a host slab (2-8 GiB) during a pass | 50-55 GiB pinned is NOT proven possible | PowerShell memory query 2026-11-22, plan M7 |
| The Engram table (105 GB) is read through the mapping with random row reads (24 rows per token in each of 2 layers) and lives in the page cache | competes with a big pinned tier | plan round 8 |
| A resize of the VRAM cache re-uploads the experts it lost: 13-15 s for 35 slots x 40 layers from pageable host memory; the pass shrinks the cache and regrows it every request | the RAM tier can make this ~1 s (D2H / H2D at 14 GB/s) | server logs `resize:` lines |
| The `--hybrid-moe` V4.1 server dies ~4 s after the expert cache is sized: `CUDA error: illegal memory access`, reported in `ggml_cuda_flash_attn_ext_mma_f16_case` (an asynchronous error from an earlier kernel). Reproduced with a fixed 8-slot cache (no resize), with `LLAMA_LM_FREE_CTX_SCHED=0`, without `--lm-prefill`, with the round-8 build | pre-existing; route-trace with the same engine works | plan D-DV-33, rounds 21-22, 30 |

## 4. Design (PROPOSED; each point is a decision the agent takes and records, reversible)

### 4.1 Tiers

- **T0 VRAM** (exists): per layer `V_l` expert slots; compute on the GPU.
- **T1 RAM** (new): per layer `R_l` expert slots in ONE page-locked slab, laid out like the VRAM cache tensors (`r_up[l]`, `r_gate[l]`, `r_down[l]` : `[ne0, ne1, R_l + 1]`, same strides). The host leg computes a RAM-resident expert **in place**, using the slot index as the id (the lean leg needs no change: it is base + stride, the engine remaps ids to slot indices before the request, as it already does for the GPU cache). No transfer is needed to compute an expert that sits in RAM.
- **T2 disk** (the GGUF shards): read by `llama_expert_source` (unbuffered) into a free T1 slot.

### 4.2 Exclusive (victim-cache) rules

For every (layer, expert) exactly one of: in T0, in T1, on disk only. Immutable weights make a "drop" free; only a T0 -> T1 demotion moves bytes.

- **Miss that sits in T1** (CPU computes it in place now). If the policy promotes it: a SWAP with the T0 victim: victim -> T1 (D2H into a spare T1 slot), newcomer -> T0 (H2D from its T1 slot), the newcomer's old T1 slot becomes the new spare. T1 occupancy is unchanged; no disk, no drop.
- **Miss that is on disk only.** Read into a free T1 slot (if none is free, the T1 victim, the worst by the T1 score, is dropped: its slot is reused, no write), the CPU computes it from there; promotion to T0 is a separate decision (below) and then a swap as above.
- **T0 eviction without a promotion partner** (cache shrink for a pass, resize): the evicted experts are demoted into free T1 slots (or dropped if T1 is full and they are the worst).
- **Drop vs demote.** A T0 victim whose T1 score is worse than the worst T1 resident is dropped instead of demoted (the demotion would only displace a better expert): that is the only case where the D2H copy is skipped.

### 4.3 Swap mechanics (what to measure, E1 / E5)

Per swap one spare slot on one side is enough: take a free T1 slot X; `D2H(victim: T0 slot v -> X)`; `H2D(newcomer: T1 slot s -> T0 slot v)`, ordered so that the H2D into v starts after the D2H out of v finished (one event), the two copies on two streams otherwise overlapping (they use opposite directions of the link and, if the GPU has two copy engines, run together); then publish the newcomer in the VRAM map, free s, publish the victim as a T1 resident in X. A spare slot per in-flight swap, a handful of spare slots per layer (or global) is enough. Alternative orders to compare: spare VRAM slot instead (H2D first into a free T0 slot, then D2H of the victim, the victim's slot becomes the spare); batch several swaps of one layer into one pair of batched DMAs (`cudaMemcpyBatchAsync`-style like `copy_batch_aux`); lazy demotion (D2H when the slot is needed) vs eager.

### 4.4 Sizing and the budget (no fit target for DeepSeek)

- T0: all VRAM left after the model's resident weights (6.5 GB), KV, the decode and pass compute buffers, and a fixed small reserve (flag `--hybrid-moe-reserve-mib`, default 1,024) - about 16 GB of experts = ~1,900 experts = 12% of 15,360. The server's `-fitt` is not consulted for V4.1 (the flag still exists for other models).
- T1: a flag `--expert-ram-mib`, default `min(55 GiB, available RAM - 6 GiB)`, never below 2 GiB; the prefill ring's 7.3 GiB are either part of this budget (the ring buffers are freed or reused as T1 slots between prompts) or subtracted from it - decided by E4. About 50-55 GB = 5,800-6,400 experts = 38-42%.
- Together ~51-55% of the experts (~70 GB). Per-layer split uniform to start; a split proportional to each layer's miss pressure is a later experiment (layers differ in skew and in expert size: IQ1_S layers hold 30% more experts per byte).

### 4.5 Promotion into VRAM (what changes, what stays)

The EMA policy and the B-per-token budget stay. New: candidates are the best experts NOT in T0 whether in T1 or on disk; a disk-only candidate is promoted only after it was read into T1 (it is then a T1 resident that wins the next ordinary swap); admission control against one-hit wonders (a minimum score gain, already present as "positive gain"); the swap budget B is shared between promotions and demotions (E5).

### 4.6 Interplay with the prefill pass

- The pass needs ~7-14 GB of device memory (2 slots, rows, scheduler): today the VRAM cache is shrunk before and regrown after every request (13-15 s). With T1 the shrink demotes into T1 and the regrow promotes back (~1-2 s each at PCIe speed): a large per-request saving (T-HX-6).
- The pass reads every bank once per prompt; it knows which experts the prompt routed to. Seeding T1 / T0 from the prompt's routing histogram (the experts most used by the prompt are the likeliest in decode) costs no extra disk read (E7 offline first).

### 4.7 Non-goals

Lower GPUs and the crowded budget for DeepSeek; HDD (D-DV-8); expert prediction / prefetch of the next token's experts (a separate experiment, noted in AGENTS.md; it is what would hide a disk miss, listed in section 9 as the requirement for the pool to have won); other quantisations; multi-GPU tier 1 changes; changing Qwen / Flint behaviour (the RAM tier is opt-in per flag, default off).

## 5. Capacity and expectation arithmetic (derived, NOT measured; to be replaced by E2)

Per token: 240 expert activations. With T0 at ~12% of the experts and T1 at ~40%: hit in T0 about 55-65% (measured at 47 slots), the T0 + T1 union covers ~52% of experts; with the replay's LRU curve (80% at 15%, 87.5% at 25%, ~90% at 40-60% on 128-token runs, the conservative 256-token V4 Flash figure is 68% at 15%) the union hit fraction is roughly 85-90%, so **10-15% of activations (24-36 experts per token) still go to the disk**, each 2.7-4.2 ms if nothing hides them (65-150 ms per token), against today's 40-46% (96-110 experts, 260-460 ms) when T1 is only the page cache's share. The honest summary: the RAM tier removes most disk reads; what remains is bounded by the disk and by how well the reads overlap with compute. The effect on the host leg: every T1 hit is a CPU compute with no waiting.

## 6. Experiments (each answers one question before the code that depends on it is written)

| # | Question | Method | Decision it makes |
|---|---|---|---|
| E1 | Does a D2H copy run concurrently with an H2D copy, and what does it cost the GPU's small transactions? | New bench `tools/hybrid-tier/swap-bench` (GPU mutex): expert-sized (6.9 / 8.6 / 10.2 MB, three slices) copies, pinned slab <-> VRAM slots; sequential vs two streams vs batched; with and without a GPU spin-wait kernel doing mailbox round trips (the G17c effect) | Whether a swap costs max(D2H, H2D) or their sum; the swap budget B; one stream or two |
| E2 | What hit fractions, swaps and disk reads per token do the policies give? | Host-only simulation (extend `route_replay.py`): 3 tiers, exclusive vs inclusive vs RAM-as-page-cache, capacities (V = 1,900, R = 6,000 experts and sweeps), LRU / EMA (the engine's) / decayed LFU, on LONGER traces (capture 6 prompts x 512 tokens with `route-trace`; the existing 640 steps are cold-start capped) | Whether exclusive beats inclusive at equal RAM and by how much; the per-layer split; the B budget; whether it is worth building |
| E3 | What does the host leg cost per expert for a RAM-resident expert, by quant type and m? | `test-moe-lean-expert --bench` style on the five type pairs of the file | The latency model for E2 |
| E4 | How much RAM can be page-locked, and what does it do to the rest? | Pin in 2 GiB steps with the owner's applications as they are, to the first failure or to 55 GiB; time per GiB; available memory and standby cache before / after; whether Windows stays usable; whether the ring can be shared | The default of `--expert-ram-mib`; pinned slab vs pageable + register |
| E5 | Does the demotion traffic hurt the token (token anatomy)? | In the engine prototype (T-HX-4), the timeline line with demotions on / off at the same promotion rate | Eager vs lazy demotion; B |
| E6 | What does a squeezed page cache do to Engram decode? | Pin 20 / 35 / 50 GiB (E4 tool) with no experts, run the stock decode path of `route-trace`, count Engram read time | The cap of T1 |
| E7 | Does seeding from the prompt's routing histogram help the first 64-256 decode tokens? | Offline from traces that include the prompt positions | Whether T-HX-6 includes seeding |
| E8 | Which swap order is fastest (spare RAM slot first vs spare VRAM slot first; batching 1 / 4 / 16 swaps per layer)? | E1 bench + E5 | The swap implementation |

## 7. Tasks

Each task: dependencies, goal, scope, non-goals, failure contract, steps, acceptance (falsifiable), validation, state updates, escalation. Commit fields are filled when the task lands.

### T-HX-1 Fix the `--hybrid-moe` V4.1 server crash (starts now; no dependency)
- **Goal.** `llama-server --hybrid-moe` loads V4.1 and answers requests. **Scope.** The cause of the asynchronous illegal memory access seen ~4 s after the expert cache is sized, before any request; the fix in the engine or the server. **Non-goals.** Tiers. **Failure contract.** A refusal stays loud (no silent fallback to non-hybrid).
- **Known.** Reproduces with a fixed 8-slot cache, `LLAMA_LM_FREE_CTX_SCHED=0`, no `--lm-prefill`, the round-8 build; `route-trace` + the same engine decodes fine (T-DV-10, 5,760 layer-steps with identical routing). The error is reported at the first flash-attention launch after something else corrupted or freed memory.
- **Steps.** (1) `compute-sanitizer --tool memcheck` of the 8-slot server (queued: `build/dsv4-probe/lm/queue-r31.sh`, log `build/dsv4-probe/srv/hyb8-san.txt`); (2) in parallel read what the server runs between `hybrid_size_cache("start")` and the first health check (a decode? the decision-model init? sampler setup?) and compare with `route-trace`'s sequence (env set by `--hybrid-moe` vs by hand, `-ub`, `-b`, context shape, `llama_set_n_threads`, `--cpu-moe` vs `--cmoe`); (3) bisect by flags (the engine environment that `--hybrid-moe` sets: `LLAMA_MOE_HYBRID*`; `-ub 512` vs 2048; `-np`; kv unified); (4) fix and add a regression check (a start-and-answer smoke).
- **Acceptance.** (a) 3 consecutive starts answer a 1k-token needle; (b) the same with `--lm-prefill` at 4k and 24k; (c) a ROUTE_CHECK run over >= 5,760 layer-steps: ids and weights EQ, 0 NE (the T-DV-10 standard) through the server path; (d) `test-moe-hybrid-dup-ids` and the host tests 5/5; (e) Qwen hybrid (`--hybrid-moe` on the Qwen MoE) still starts and answers (non-regression).
- **Escalation.** A cause outside this repository (a driver / CUDA 12.3 PTX JIT issue): record it with the repro and try the sanitizer's `--tool racecheck` / `synccheck`, then a CUDA 13.x build is the owner's install.

### T-HX-2 Experiments E2, E3, E4, E6, E7 (host-only or pinned-memory only), then E1 / E8 (GPU)
- **Goal.** Measure before building. **Acceptance.** Each experiment's table row is answered with a recorded number and the decision it makes; E2 states the exclusive-vs-inclusive gain at equal RAM in the units of section 8 and the plan is revised (or the exclusive design is declared not valuable with its requirements) BEFORE T-HX-4 starts.
- **Validation.** Tools and raw outputs under `tools/hybrid-tier/` and `build/dsv4-probe/tier/` (untracked); results in section 10.

### T-HX-3 RAM tier slab and the host leg on slot ids (inclusive baseline)
- **Depends.** T-HX-1, E4. **Goal.** A page-locked per-layer slab of expert slots, a free list, a map `expert -> slot`, the host leg computing from it with remapped ids, disk reads filling free slots through `llama_expert_source` into slots, promotions to VRAM copying FROM the slab; T1 keeps what it has loaded (inclusive: T0 victims are dropped as today). **Why first.** It isolates "an explicit pinned RAM tier replacing the page cache" (the pool lost to the page cache; this is the version that must win) from the exclusivity change.
- **Failure contract.** A host request for an expert that is neither in T1 nor loadable fails loudly with the extent; a stale slot is never read (generation or pin counts per slot).
- **Acceptance.** Same routing identity as T-HX-1(c); the arm HYB-TIER-INCL measured against HYB-PC (page cache) at the same RAM budget; report TG, hit fractions, disk bytes per token. No bar on the speed (it is the baseline of T-HX-4), but a result below HYB-PC is itself the finding that decides whether the slab is worth keeping.

### T-HX-4 Exclusive tiers (demotion and swap)
- **Depends.** T-HX-3, E1, E2, E8. **Goal.** The rules of 4.2 / 4.3: D2H demotion into a spare slot, the paired swap, drops only per the score rule, shrink / resize through demotion.
- **Invariants (checked by counters, fail loudly).** No expert is resident in T0 and T1 at the same time once its swap completed (`dup_events == 0` after quiescence; in-flight duplicates are bounded by the number of spare slots); every slot is on exactly one list (resident / free / in flight): the accounting is exact at shutdown; routing identity unchanged.
- **Acceptance.** HYB-TIER-EXCL against HYB-TIER-INCL and HYB-PC under section 8. The design is kept only if it passes the bars; otherwise the requirements for it to bring value are recorded.

### T-HX-5 Disk path: non-blocking fills and admission
- **Depends.** T-HX-3. **Goal.** A disk-only miss no longer stalls the token while one blocking `acquire` reads: reads are issued as soon as the router's ids are known (the router runs before the experts), several in flight, the CPU computes the experts that are already resident while the rest arrive; a read destined for a free T1 slot only. **Acceptance.** Host-request wait time per token falls by a recorded fraction against T-HX-3 on the same prompts; no change in routing identity.

### T-HX-6 Prefill / decode interplay
- **Depends.** T-HX-4. **Goal.** The pass's shrink and regrow of the VRAM cache go through T1 (the per-request cost is a shrink of 0.17-0.33 s plus a regrow of 1.2-1.7 s after a short decode and 4.2-6.0 s after a 160-token one, measured; the 13-15 s figure is the one-time start-up sizing from a cold page cache, section 11.1); the pass's pinned ring is shared with T1 (the freed ring buffers become T1 slots between prompts) per E4; optional seeding from the prompt histogram per E7. **Acceptance.** Per-request overhead around a pass measured before / after; the prefill numbers of the V4.1 plan do not regress (24k needle <= 55 s, 50k one batch <= 95 s); TG on the first 64 tokens after a pass.

## 8. Acceptance contract (written before the first run of any criterion; a change is a dated decision made before the rerun)

- **X1 Starts and answers** (T-HX-1 acceptance a-e).
- **X2 Equality.** Routing ids and weights identical to the stock router (ROUTE_CHECK, >= 5,760 layer-steps, 0 NE); first-token top-5 within the hybrid noise (0.25 nats on p1k / pp2k against STOCK); coherent text on 3 prompts. No equality of text is claimed beyond that (the hybrid decode is residency-dependent, AGENTS.md G33-G36).
- **X3 Exclusivity and accounting** (T-HX-4 invariants) - zero violations in a 3 x 256-token soak.
- **X4 Speed.** Decode shape: the V4.1 chat-templated 19,3k-token web prompt (`tests/WebPageTest 10kcontext.txt`) prefilled by the pass, then 64 greedy tokens (steps 9-64 reported; the owner's decode test shape: max context in the command, ~10k prompt, ~50 tokens), mains power (checked), GPU free (checked before and after), arms in A B B A order, counterbalanced, >= 3 prompts, median ms/token and the p95, plus disk bytes per token, per-tier hits, swaps per token. Arms: STOCK (`--cpu-moe`, mapping); HYB-PC (the engine on the page cache, T1 off, today's best: 160 ms/token on short prompts); HYB-TIER-INCL; HYB-TIER-EXCL. **Bars:** HYB-TIER-EXCL >= 1.10x HYB-TIER-INCL AND >= 1.10x HYB-PC in tokens per second (same RAM budget, same VRAM budget); disk bytes per token of EXCL <= 0.80x of INCL. If the bars are missed the exclusive design is recorded as not (yet) valuable with the measured requirements, which is a legitimate acceptance outcome.
- **X5 Defaults.** Without the new flags every other model's behaviour (Qwen, Flint) and V4.1's current server paths are unchanged: the Qwen hybrid smoke and the host tests are rerun.
- **Claims allowed.** Only measured ratios on this machine for the listed arms; no quality claim; no claim for other quantisations or GPUs.

## 9. Risks and unknowns

1. **Pinned 50-55 GiB may not be possible** with the owner's applications open (32 GiB free now; M7 proved 28 GiB). Mitigations: E4 first; the budget is a flag with a computed default; a smaller tier still works (the design degrades to the VRAM + smaller RAM).
2. **The Engram table's page cache** and the prefill ring compete with the tier for RAM (E6, E4).
3. **Contention.** Extra D2H traffic may hurt the GPU's small mailbox transactions and the host-leg handshake (E1, E5); the G5 rule stays: the copy thread makes the CUDA calls, the engine thread makes none.
4. **A disk miss cannot be hidden without prediction.** The pool lost because misses blocked the host request; T-HX-5 reduces the blocking, prediction would remove it. If E2 shows the remaining disk misses dominate, an expert-prediction experiment becomes the next plan (owner approval is not needed in autonomous mode, but it is out of this plan's scope).
5. **Per-layer slot arithmetic.** Expert sizes differ by layer (6.9-10.2 MB): slots are per layer, the byte budget is global; the split is a tunable.
6. **CUDA 12.3 PTX build.** Every GPU number carries the lazy kernel-load and non-native-code caveats; a native build could change the host / GPU balance.

## 10. Decision log and results

- **D-HX-1 (2026-11-22, owner instruction).** DeepSeek ignores `--fit-target`: the VRAM expert cache takes all free VRAM minus a fixed reserve. No lower GPUs. Reversible: yes.
- **D-HX-2 (2026-11-22, autonomous).** The RAM tier is a page-locked slab of per-layer expert slots addressed by slot index (not reserved virtual ranges with page commit as the pool): the host leg and the DMA need stable pinned memory; the pool's commit / decommit scheme cannot be page-locked per slice. Reversible: yes.
- **D-HX-3 (2026-11-22, autonomous).** Build in two steps: T-HX-3 (explicit pinned inclusive tier) before T-HX-4 (exclusivity), so that the value of the slab and the value of exclusivity are measured separately. Reversible: yes.
- **D-HX-4 (2026-11-22, autonomous).** The hybrid server crash (T-HX-1) is fixed first and independent of the tier design; experiments that need no server use `route-trace`.

Results: T-HX-1 is accepted (acceptance a-e met, section 11.7); T-HX-2 experiments are below; sections 11.1-11.8 hold the independent review, the pass-after-decode root cause and cure, the seeding result and the decisions of 2026-11-23.

### T-HX-1 triage log
- 2026-11-22 `compute-sanitizer --tool memcheck` (v12.3) cannot run on this GPU: "Failed to initialize WDDM debugger interface. Please run EnableDebuggerInterface.bat as an administrator" / "Device not supported". Enabling it changes system settings (outside the autonomous grant, AGENTS.md never-autonomous list), so it is NOT used; the only information it printed is the same API error (`cudaErrorIllegalAddress` surfacing at `cudaFuncSetAttribute`). Next tool: `CUDA_LAUNCH_BLOCKING=1` (the error is then raised at the faulting launch), `GGML_CUDA_DISABLE_GRAPHS=1`, and bisecting the engine environment `--hybrid-moe` sets.
- **ROOT CAUSE FOUND AND FIXED (2026-11-22, round 50).** `--hybrid-moe` sets `LLAMA_KV_LAZY=1` (and `_ONDEMAND`), which makes `llama_kv_cache` reserve its CUDA KV buffer and commit rows on demand (`llama-kv-cache.cpp:301`). The V4.1 memory (`llama_kv_cache_dsv4`) builds its raw, CSA, HCA and indexer caches as `llama_kv_cache` objects but writes them through DSV4 plans, so nothing ever commits their rows: the driver showed a 2 MiB allocation under a 5.9 MiB `cache_k_l2` buffer, a one-byte `cudaMemset` at its start returned `invalid value`, and a kernel write became the `illegal memory access` that surfaced at the first flash-attention launch (the server's start-up `common_context_can_seq_rm` probe is a 2-token decode of `[0, 0]`, the first decode of the process). Why every earlier check missed it: `route-trace` never sets `LLAMA_KV_LAZY`; the check is `getenv(...) != nullptr`, so `LLAMA_KV_LAZY=0` does NOT turn it off (my "lazy off" arms were not off); the sanitizer cannot run here (WDDM debugger interface needs an administrator step); `CUDA_LAUNCH_BLOCKING`, a per-node sync and an aux-copy sync all stayed silent because the faulting memory was never in a node. Fix: `llama_kv_cache_dsv4`'s constructor holds `llama_kv_lazy_suppress` for its whole body, so the V4.1 caches are never lazily reserved (`llama-kv-cache-dsv4.cpp`). Result: `llama-server --hybrid-moe --hybrid-moe-slots 8` starts, passes the probe, runs the layer-major pass and answers the 1k needle twice in one process (prefill 46.8 / 46.2 s, decode 5 tokens). Diagnostics kept (all opt-in or failure-path only): `LLAMA_DECODE_TRACE=1`, `LLAMA_CUDA_NODE_SYNC=1` (with `GGML_CUDA_DISABLE_GRAPHS=1`), `LLAMA_CUDA_AUX_SYNC=1`, `LLAMA_SKIP_SEQ_RM_PROBE=1`, the tensor / range report on a failed `ggml_backend_cuda_buffer_memset_tensor`, and `route-trace --ctx / --outputs-max`.

### T-HX-1 validation and the first baselines (2026-11-22, `bin-srv38`; the agent's runs, NOT owner approval)
- **Starts and answers (acceptance a, b).** `llama-server --hybrid-moe` (+ `--lm-prefill`, `--ctx-checkpoints 0`) on V4.1 started five times in a row and answered the needle at 1k (`--hybrid-moe-slots 8`, two requests), 1k, 4k, 24k (default sizing, `-fitt 1024`: 35-38 slots per layer, cache sizing 14-17 s at start) and 10k; prefill 47.2 / 48.2 / 62.7 s for 1k / 4k / 24k (the plain server: 46.9 / 47.9 s at 1k / 4k); poller VRAM peak 22.1-22.2 GB with the hybrid cache (15.4-16.4 GB without it): the full GPU is used, as instructed.
- **Decode speed, 10,441-token prompt (the pass), 160 generated tokens, two requests per server, mains, GPU free** (`server_needle.py --long --repeat 2`): plain server (stock decode after the pass) **2.15 tok/s, then 2.76 tok/s**; hybrid server (35 slots, page cache as the host tier) **2.78, then 3.77 tok/s** = **1.29x / 1.37x** the plain decode. These are the HYB-PC and STOCK arms of the acceptance contract at this shape (they are 2-3x below the route-trace short-prompt numbers, 6.3 and 4.5 tok/s: a 10k context and a RAM that decode has just filled with mapped pages).
- **New finding (a requirement for the tier design).** The SECOND request of the same server prefilled in **149.2 s (plain) / 163.2 s (hybrid)** against 49.4 / 49.3 s for the first: the pass ran, but its compute sum was 121.1 s against 18.9 s (load wait unchanged, 27.6 s). Earlier repeat runs with 5-token answers did not show it (second pass 46 s). **Superseded 2026-11-23 (section 11.3): the Engram-eviction explanation and the "decode must not go through the page cache" consequence were wrong.** With a different never-seen prompt in every request (cold Engram rows each time) the slowdown is the same (156.0 s against 49.8 s) and a 5-token decode in between does not cause it (49.8 s); the counters show the cause is the server process's working set (~49 GB of mapped expert pages after the decode, 0.3-2 GB free), which throttles the pass's page-ins behind the working-set trimmer. Trimming the working set at the start of the pass cures it (section 11.3, 11.6). The requirement that stands: X6 = the second request's prefill after a 160-token decode is within 10% of the first (49 s at 10k), measured on every arm, with distinct prompts and a 5-token control.
- **Not run at the time of this entry, run since (section 11.7):** ROUTE_CHECK through the server (3,840 / 3,840 EQ), `test-moe-hybrid-dup-ids` (80 checks, 0 failures), the host suite (78/78), the Qwen hybrid smoke (starts, answers).


### T-HX-2 experiment results (2026-11-22; the agent's runs, NOT owner approval; tools `tools/hybrid-tier/`, raw files `build/dsv4-probe/tier/`)

**E4 pinned memory (`pin_probe.py`).** Quiet machine (61.7 GiB total, 53.5 GiB available): `cudaHostAlloc` takes 0.26 s per 2 GiB and **fails at 44 GiB pinned** (error 2) with 9.2 GiB still available: the practical ceiling is ~72% of RAM, so the owner's 50-55 GB RAM tier cannot be page-locked on this machine. From the pinned memory H2D and D2H each run at **14.3 / 14.2 GB/s**. The ceiling is shared with everything else the process pins: the prefill ring (7.3 GiB), the host slab (2-8 GiB during a pass), staging. Budget formula adopted (D-HX-5): `T1 = 42 GiB - ring - slab headroom` = **~30 GiB (about 90 slots per layer) with the pass enabled**, up to ~38 GiB (~110) when the ring is released between passes (pinned allocation is fast, so per-pass allocation of the ring and slab is cheap).

**E1 swap cost (`swap_bench.py`, 8.6 MB experts).** H2D alone 0.600 ms per expert, D2H alone 0.605 ms; a swap (D2H + H2D) costs **1.21-1.33 ms whichever way it is issued** (sequential 1.334, two streams 1.206, three slice copies per expert 1.220, event-ordered pair 1.209): the two directions do NOT overlap on this card (one copy engine's worth of link bandwidth: 14.3 GB/s in total). So a demotion is a real extra copy (+0.6 ms), not a free parallel one; the spare-slot design stays correct but buys no speed. With the engine's 16 promotions per token an exclusive tier adds ~9.6 ms of copy time per token (about 4-6% of a token today) unless the swap budget is lowered (E2 below).

**E2 / E7 simulation (`tier_sim.py`, 10 traces, 2,964 decoded tokens of sampled text, the engine's policy: EMA 0.97, 8 pairs per layer, B promotions per token).** Warm = the state carries across prompts as a server's does; V = VRAM slots per layer, R = RAM slots per layer; "layers" = layers with at least one disk read per token (reads inside one layer overlap, so this is what costs time, ~4.5 ms each).

| setup (V=47) | T0 hit | T1 hit | disk reads/token | layers with a disk read |
|---|---|---|---|---|
| no RAM tier | 70.5% | 0 | 86.7 | 32.1 |
| inclusive R=90 (~31 GiB: today's page cache size) | 70.5% | 17.6% | 28.5 | 18.8 |
| **exclusive R=90** | 70.5% | 20.7% | **21.1 (0.74x)** | 14.8 |
| inclusive R=137 (~47 GiB) | 70.5% | 21.3% | 19.7 | 14.2 |
| exclusive R=137 | 70.5% | 23.6% | 14.0 (0.71x) | 10.7 |
| inclusive R=160 (~55 GiB) | 70.5% | 22.6% | 16.6 | |
| exclusive R=160 | 70.5% | 24.6% | 11.7 (0.70x) | |
| today's server (V=35, inclusive R=90) | 65.4% | 21.8% | 30.7 | |

Exclusivity is worth about 47 slots per layer of RAM (exclusive R=90 reads about as little as inclusive R=137: 21.1 vs 19.7). Cold starts (each prompt from the initial state): inclusive 22.7 vs exclusive 19.5 reads per token (0.86x): the benefit needs a warm tier. **Swap budget B (exclusive R=90):** B = 16 / 8 / 4 promotions per token give 21.1 / 21.6 / 22.5 reads per token (T0 hit 70.5 / 66.0 / 59.0%, the rest served from RAM by the CPU): the RAM tier makes most promotions unnecessary, so B can fall to ~4-8 with +2-6% disk reads and 2-4x fewer swaps (a minimum-gain rule does little: 14.6 promotions at gain > 1, 8.9 at > 2, reads unchanged). **Seeding from the prompt's routing (E7):** folding the prompt into the EMA alone changes nothing (19.6 vs 19.5), but FILLING T0 and T1 from the prompt's routing ranking halves cold-start disk reads: 19.5 -> 9.8 per token over all traces and 30.0 -> 8.0 on the two 500-token prompts (T0 hit 60.5 -> 69.4%); the prefill pass sees the routing of the whole prompt for free (caveat: the traces have prompts of 26-518 tokens; a 10k-token prompt covers nearly every expert, so the ranking there should be a decayed or frequency-weighted one, to be measured).

**What this says about the value (estimates, NOT measurements).** Disk time per token ~ layers-with-a-read x ~4.5 ms: no tier ~145 ms; today's (V=35 inclusive R=90) ~85-95 ms; exclusive R=90 at V=47 ~67 ms; exclusive R=137 ~48 ms. Against inclusive at equal R the exclusive tier saves ~4 layers (~18 ms) at R=90, minus the demotion copies (~9.6 ms at B=16, ~2.4 ms at B=4): a net of a few percent to ~7% of a token (~150-260 ms); the larger levers are the others: the full-GPU T0 (V 35 -> 47 slots), a pinned tier that decode does not pull through the page cache (the second-pass finding), seeding the tiers from the prompt, and a lower swap budget. The acceptance bar of section 8 (EXCL >= 1.10x INCL and >= 1.10x HYB-PC) stays as written; the likely outcome is that EXCL clears the 0.80x disk-bytes bar (0.70-0.74x in the simulation) and may or may not clear 1.10x INCL in tokens per second at B = 16, which is why the design takes B as a tunable and demotes only what is worth keeping.

**Design changes adopted (D-HX-5..D-HX-7, all reversible).** D-HX-5: the RAM tier budget is derived from the 44 GiB pinned ceiling minus ring and slab (default ~30 GiB, flag `--expert-ram-mib`), per-pass pinned allocation of the ring and slab is allowed. D-HX-6: the swap is a plain `D2H(victim -> spare RAM slot)` followed by `H2D(newcomer -> VRAM slot)` on the copy thread's stream (no second stream: E1 shows no overlap), with the swap budget B an engine parameter whose default for the tiered engine is 8 (E2: +2% reads, half the swaps). D-HX-7: T-HX-3 (a pinned inclusive tier, no demotion) is built first and measured against the page-cache arm; T-HX-4 (exclusivity) only if T-HX-3's measured disk traffic and timeline confirm the simulation's ~0.74x at equal RAM. Still to measure: E3 (CPU cost of a RAM-resident expert), E5 (token anatomy with demotions) and E6 (the Engram page cache under a 30 GiB pin).

### E3 from existing logs and a new candidate, E9 (2026-11-22)

**E3 (the CPU leg's cost per expert, derived from the pool-series logs, `build/dsv4-probe/lm/pool3/*/out.txt`, warm page cache, 3 prompts x 96 tokens).** The host leg served 3,167-3,593 requests per run with a mean of 2.64-2.91 missed experts per request (from the `nmiss` histogram) at an average of 4.46-5.47 ms per request: **1.6-1.9 ms per missed expert** on the CPU (an upper bound: it includes the per-request overhead and any fault). With the pool (disk reads on demand) the same figure is 2.5-6.3 ms. Against that an 8.6 MB expert uploads from pinned memory in **0.60 ms** (E1). A token has ~70-110 non-VRAM expert activations (the 70.5% T0 hit rate leaves 29.5% of 240 = ~71), so the host leg alone is ~120-190 ms of a 160-260 ms token: the CPU compute of the non-VRAM experts, not the disk, is the largest single cost once the page cache is warm (the simulation's disk time adds to it).

**E9 (new, highest expected value, NOT yet tested): serve the current token's missed experts by a just-in-time upload and GPU compute instead of CPU compute.** For these large quantised experts the arithmetic favours the GPU: 0.60 ms per expert over the link (pipelined per layer) against 1.6-1.9 ms on the CPU; per layer 2.6-2.9 missed experts = ~1.6-1.8 ms of upload against ~4.5 ms of CPU, so the host leg could fall from ~4.5 to ~1.7 ms per layer (and CPU and GPU can split the layer's misses). Preconditions that make the RAM tier the key piece: the source of the upload must be PINNED memory (a pageable source uploads at about half speed and takes the driver lock the G5 rule warns about) - exactly what T1 is; and the GPU must be able to compute an expert that is not a cache resident: a handful of scratch slots per layer (the cache's zero-slot mechanism extended) that the host fills and publishes before the expert op reads them (the GPU already waits for the host's reply in `moe_hybrid_wait_add`; the reply would carry "copies done, the ids map to scratch slots"). Risks: the host learns the ids ~50-100 us after the router, the copies then add 0.6 ms each before the GPU can finish the layer (a layer with 3 misses ~ +1.8 ms on the critical path, still below the CPU leg's 4.5 ms); the link is shared with promotions (E1: no overlap of directions, 14.3 GB/s total) and the G17c effect (bulk copies delay the GPU's small mailbox transactions); a pipelined variant (router of layer L+1 cannot run before layer L ends, so no cross-layer overlap is available at decode). **Decision (D-HX-8, autonomous): E9 is tested BEFORE T-HX-3 is built, with a cheap probe**: a micro-benchmark of one layer's miss path (router ids -> upload k experts from a pinned buffer -> GPU expert op on scratch slots) against the CPU lean leg at the real V4.1 shapes, including the mailbox round trip; the probe decides whether T1's first job is "pinned upload source for JIT streaming" (then T1 holds what is likely to be needed next, the exclusive layout still applies) or "a CPU-in-place source" (the design as first written).

### T-HX-1 acceptance (c) through the server (2026-11-22, `bin-srv38`)
`LLAMA_MOE_HYBRID_ROUTE_CHECK=1`, `llama-server --hybrid-moe -fitt 1024 --lm-prefill`, 1,055-token prompt through the pass, 96 generated tokens (1.93 tok/s with the check on): **ids EQ 3,840, NE 0 and weights EQ 3,840, NE 0** (96 tokens x 40 layers: the hook's routing against the stock router on the same input), the answer text coherent ("# Summary of the Generic Prefill Layer Residency Backlog ..."). T-HX-1 (a) starts and answers, (b) with the pass at 4k and 24k, (c) routing identity through the server, (d) host tests and `test-moe-hybrid-dup-ids`: all met. (e) The Qwen hybrid smoke was not run (the changed constructor is the V4.1 one); (d)'s dup-ids test passes. Acceptance of T-HX-1: the agent's autonomous acceptance, certifying only the above on this machine.

## 11. Independent review, revised order and the new tasks (2026-11-23; the agent's decisions under the owner's autonomous grant, NOT owner approval)

### 11.1 Review verdicts (an independent host-only reviewer read the code, the logs and the simulator; report kept outside the repository)

| idea | verdict | what would make it bring value |
|---|---|---|
| The crash fix (`llama_kv_lazy_suppress` in the DSV4 constructor) | Correct and complete for all four sub-caches (raw iswa base + SWA, CSA, HCA, indexer). V4.1's whole KV is ~0.9 GB at `-c 262144` and ~3.2 GB at `-c 1048576`, so the missing laziness cannot make a start fail. | Hardening done (11.2): the switch honours `=0`, an assertion stops a lazy DSV4 cache at construction. |
| Exclusive tiers (demotion) | **Do not build now.** The simulation's 0.70-0.74x holds against an INCLUSIVE tier of the same size, but the real baseline is the OS page cache, which is elastic (all free RAM, not pinned). Against it a pinned exclusive tier breaks even only at ~65-75 slots per layer (22-26 GiB pinned) and wins (0.77x reads) at ~90 slots (31 GiB pinned); at 15 GiB it reads 1.30x MORE. At the owner's decode shape (50-56 tokens) the exclusive/inclusive gap is 0.89x warm / 0.98x cold; it needs >= 250 tokens to approach 0.7x. | A pinned tier of >= ~75 slots per layer is possible with the owner's applications open (E4b), typical decodes >= 250 tokens, and the D2H demotion traffic does not widen the token (E5). |
| Lower swap budget B | Do not build (an env var already: `LLAMA_MOE_HYBRID_B`). | Test B = 8 with zero code; adopt only above the 3-7% session noise. |
| Pinned inclusive tier | Later, on the existing `llama_expert_pool` (alignment, staging and LRU already solved), not a new slab: reads cannot land in a slab slot in place (4 KiB aligned, widened reads, slices not 4 KiB multiples). Elastic size, `cudaHostRegister` of 256 MiB chunks. | Only if the cheap levers below leave a large disk share. |
| Pollution fix, seeding from the pass | **Build now** (largest value at the owner's shape). | Measured below. |
| Layer-ahead disk prefetch (G15 predictor) | Separate plan: a miss costs 3-8 ms per expert through the mapping fault path against ~2.6 ms through the unbuffered reader. | Hit rate of the predictor on V4.1 (unmeasured). |

Corrections to this plan that the review forced: (1) the "13-15 s resize" of T-HX-6 is the one-time start-up sizing from a cold page cache; the per-request shrink costs 0.17-0.33 s and the regrow 1.2-1.7 s after a short decode but **4.2-6.0 s after a 160-token decode (trimmed or not; 6.6-8.3 s with the memory-priority knob)**, billed to the first generated token (round-7 review, from the logs): a tier cannot save "13 s per request"; (2) today's server holds 35-38 expert slots per layer at `-fitt 1024` (the GPU is already full), not 47: "the full GPU" gives nothing new, only a smaller decode `-ub` could free ~1-1.5 GB (+3-5 slots, to be measured); (3) the pin ceiling (44 GiB) was measured on a quiet machine, with the owner's applications open it is ~23 GiB, shared with the ring (7.3 GiB) and the host slab; (4) the X4 bar "same RAM budget" cannot be enforced for the page-cache arm (the OS decides): report the RAM actually used (`Standby` bytes) per arm and compare disk bytes, not tokens per second alone; its disk bar is set by the horizon (<= 0.90x at 56 tokens warm) or the decode lengthened to >= 256 tokens; the 1.10x speed bar needs a pre-registered pooled rule (>= 5 counterbalanced pairs, median and p95); (5) X6 (the second prefill within 10% of the first) needs the protocol of round 57 below.

### 11.2 T-HX-7 (T-HX-1 closeout): the lazy-KV switch, an assertion, a label

- `LLAMA_KV_LAZY` and `LLAMA_KV_LAZY_ONDEMAND` were tested for presence only (`getenv(...) != nullptr`), so `=0` meant ON; every "lazy off" arm of the project's queue scripts (r33, r37, r45, r48) was a lazy-ON arm, which is how this bug hid for 50 rounds. Both now require `atoi(value) != 0`; every producer in the tree sets `"1"` (`llama_hybrid_prepare_env`, the runner). `llama_kv_cache_dsv4` asserts after construction that none of its caches is lazy. The make-room warning no longer says "(a KV commit)" when the pass or the prefill window asked.
- **Validated (bin-srv39, mutex runs, 1,000-token needle through `--lm-prefill`):** `LLAMA_KV_LAZY=0 LLAMA_KV_LAZY_ONDEMAND=0 --hybrid-moe` starts and answers (needle OK, no CUDA error); the default `--hybrid-moe` (lazy requested, V4.1 caches suppressed) starts and answers. `bin-srv40`/`41` carry the assertion and ran the default start in every round-57/58 arm (the assertion did not fire).

### 11.3 T-HX-8 the pass-after-decode slowdown (found 2026-11-22, root-caused 2026-11-23)

Protocol (X6): one server, `--hybrid-moe -fitt 1024 --lm-prefill`, every request a DIFFERENT never-seen 10k-token slice of repo text (cold Engram rows for each), greedy; Windows counters once a second (`tools/dsv4-probe/server_needle.py --distinct --perf --repeat N --n-predict-seq ...`).

| arm (bin-srv40) | request 1 prefill | decode between | request 2 prefill | request 2 decode |
|---|---|---|---|---|
| pol-a baseline | 49.8 s | 160 tokens | **156.0 s** (pass compute 127 s against 19 s) | 3.14 tok/s |
| pol-b control | 49.8 s | **5 tokens** | 49.8 s | 3.13 tok/s |
| pol-c `LLAMA_MOE_HYBRID_MEMPRIO=1` | 49.8 s | 160 tokens | **49.5 s** | 2.56 tok/s |

- The cause is the decode, not the new prompt (control) and not the Engram rows (distinct prompts in every arm). The counters show a correlation: after a 160-token decode the server's working set is 50-56 GB (the expert pages the host leg faulted in through the mapping) and available memory is 0.3-2.2 GB; the slow pass runs in that ~1 GB pool (working set flat, available creeping 0.8 -> 2.2 GB), issues about twice the page reads of a fast pass (688-720k against 295-373k, +23 GB of disk reads) at 2.2-3.5k reads/s, one hard fault per read. With the control the same pass finds 18-23 GB available and runs at full speed. **Superseded by 11.11: the cause was isolated in rounds 66-69 (the background Engram prefetch thread runs too far ahead of the compute and its pages are repurposed in the ~1 GB free pool; a bounded lookahead cures it).** The text below is the state of knowledge before those rounds. (Candidates the arms did not separate then: the Engram prefetch hint dropped or evicted under low memory, single-threaded demand faults at ~290 us each, thrash of pages read before use, CPU effects after a long decode; a ballast process holding ~45 GB after the trim, or `LLAMA_LM_ENGRAM_PF=0/1/2` in the slow state, would decouple them); the cure below works whatever it is.
- Lowering the memory priority of the threads that touch expert pages (the lean team, the engine thread, the copy thread) removes the slowdown (49.5 s) but request 2 then decoded at 2.56 tok/s (-18% against 3.14; one run, outside the 3-7% session noise): the low-priority expert pages are the first the memory manager repurposes, so the next decode finds fewer of them cached. Round 58 tests two alternatives (trimming the working set at the start of the pass; medium priority).

**Round 58 (bin-srv41, three requests per arm, every request a different never-seen 10k-token slice, 160 tokens decoded after each; counters in `build/dsv4-probe/srv/pol-*.perf.csv`):**

| arm | prefill of requests 1 / 2 / 3 | decode tok/s of requests 1 / 2 / 3 |
|---|---|---|
| (r57) baseline, 160-token decode between | 49.8 / **156.0** / n.a. | 2.88 / 3.14 / n.a. |
| pol-d `LLAMA_LM_TRIM_WS=1` | 51.8 / 53.8 / 54.1 s | 2.88 / **3.35 / 3.49** |
| pol-e `LLAMA_MOE_HYBRID_MEMPRIO=1` (replicate of r57's pol-c) | 49.9 / 49.4 / 49.4 s | 2.91 / **2.60 / 2.57** |
| pol-f `LLAMA_MOE_HYBRID_MEMPRIO=3` | 50.0 / 49.4 / 49.4 s | 2.95 / **2.60 / 2.52** |

- **Trimming the working set at the start of every pass (`SetProcessWorkingSetSize(-1, -1)`, 2.1 s the first time, 4.2-4.5 s afterwards) removes the slowdown with no decode loss beyond the session noise** (the server's tok/s includes the 4-6 s cache regrow; ex-regrow means 3.31 untrimmed, 3.80 trimmed) (the pass line itself is 49.2 s in all three requests; the request wall adds the trim). Right after the trim standby holds 46-48 GB, available memory 44-46 GB and the working set 6-9.5 GB (locked ring and staging), so the pass finds free memory; the decode takes its pages back with soft faults. Side effect not measured: the modified-page list peaked at 0.48-0.89 GB in the trim arms against 0.01-0.32 GB untrimmed (pagefile writes and later hard re-reads; the counters have no disk-write item).
- **Any memory priority loses**: the prefill is fast but the next decodes run slower (2.52-2.60 tok/s against 3.35-3.49 in the trim arms and 2.88-3.14 untrimmed; the server's figure includes the cache regrow, 4.2-6.0 s after a 160-token decode and 6.6-8.3 s with the knob; EXCLUDING the regrow the means are 3.31 untrimmed, 3.80 trimmed, 2.91 with the knob: -12% against untrimmed, -23% against trimmed), replicated twice at priority 1 and once at priority 3, with 22 GB more disk reads in the decode (53.5 against 28-32 GB). The low-priority expert pages are repurposed first, so each decode re-reads them. Rejected and **removed from the tree** (D-HX-13).
- Decision D-HX-9 (autonomous, reversible): `LLAMA_LM_TRIM_WS` is ON by default for V4.1 when the hybrid expert cache exists (`model.arch == DEEPSEEK41 && llama_lm_vram_hook != nullptr`), off otherwise; the environment value (`0` / `1`) decides when set. Not measured on Qwen or Flint: their default is unchanged (X5). Residual cost: 2-4.5 s per pass (9% of a 10k pass); an idle-time trim (when the slot ends its decode) would move it off the request path, not built.
- Honest limits: one server session per arm, 3 requests per arm, text slices of one corpus; the baseline slowdown was seen in two independent sessions (163 s on a repeated prompt in `v-hyb-10k-long`, 156 s on a distinct one). The mechanism (working-set pressure, not Engram eviction) is read from the counters, not proven by a second control.

### 11.4 T-HX-9 seeding the VRAM expert cache from the pass's routing (round 59, bin-srv41; A B B A, one 10,441-token prompt, 96 tokens, per-token log `LLAMA_MOE_HYBRID_LOG`)

Mechanism: the layer-major pass installs the existing G31s probe callback on the pieces of its LAST chunk (one node-by-node piece per layer, 40 syncs), reads the router's top-k of the prompt's last 16 tokens and folds them into the engine's popularity (`seed()`) before the first decode and the regrow (`LLAMA_HYBRID_PASS_SEED=1`, opt-in; `--ctx-checkpoints 0` leaves the ordinary-path capture nothing to see).

| | T0 hit tokens 0-8 / 8-24 / 24-48 / 48-96 | whole run | logged decode time, 86 tokens | regrow after the pass | server `predicted_per_second` |
|---|---|---|---|---|---|
| no seeding (2 arms; `--ctx-checkpoints 0`, so NOT the server default, which seeds from the 516-token tail batch; the default is unmeasured) | 0.09 / 0.31 / 0.46 / 0.57-0.59 | 0.44-0.45 | 34.2-35.4 s | **1.6 s** (480 slots kept, 920 uploaded) | 2.39 / 2.54 |
| seed on (2 arms, identical) | **0.35 / 0.47 / 0.53 / 0.61** | 0.535 | 33.1-33.5 s | **22.9 s** (52 kept, 1,348 uploaded from the host) | 1.65 / 1.63 |

- The mechanism works and is deterministic (both ON arms equal to the digit): +9 points of T0 hit, -5% logged token time.
- **It loses overall for decodes below ~1,000 tokens**: the seeded ranking disagrees with what the 12-slot floor cache kept, so the regrow re-uploads 1,348 experts from the model mapping through the page-fault path (0.5 GB/s) instead of 920 (page-cache warm): +21 s against a logged gain of 8-27 ms per token (mean 17, from 86 logged tokens at n = 2 per arm: at the noise floor; the break-even of >= ~1,000 tokens assumes the gain persists, which the hit gap shrinking to +3 points by token 48-85 does not support; nothing was measured past 96 tokens). Decision D-HX-10 (autonomous, reversible): stays opt-in, default OFF.
- **Requirements for it to bring value**: (R1) the regrow's uploads must come from a source at >= 3 GB/s (the unbuffered reader, or the pass's bank ring copied while the bank is resident) so the cost falls to ~4 s; (R2) even then the gain is ~0.5-2 s per request at the owner's shape, so it only matters for decodes of several hundred tokens; (R3) the reviewer's simulated gain (reads -33% in the first 50 tokens) was not reproduced as a time gain: T0 hit +9 points moved the token time by 5%.

### 11.5 Round 60 measurements (bin-srv41, mutex runs; the agent's, NOT owner approval)

- **E1b pageable vs pinned copies (`swap_bench.py --pageable`, 8.6 MB experts):** H2D 0.863 ms and D2H 0.873 ms per expert (9.9 GB/s) against 0.600 / 0.605 ms (14.3 GB/s) from pinned memory; a swap costs 1.72-1.78 ms (pinned 1.21-1.33). Today's promotions copy from pageable mapped memory, so a pinned source would make every promotion 1.44x faster (about 0.26 ms per expert; at B = 16 about 4 ms per token of copy-thread time that overlaps the host leg: expected small, unmeasured in the token).
- **E4b pin ceiling (`pin_probe.py`, floor 6 GiB available):** failed at **44.0 GiB** again (error 2, 9.5 GiB available at the failure, 53.8 GiB available after the free, load 12%): the machine was as quiet as in the first probe, so the "with the owner's applications open" ceiling of ~23 GiB the review estimated was NOT measured; it remains an estimate to re-check with the applications open. H2D / D2H from the pinned blocks 14.3 / 14.2 GB/s.
- **X5 non-regression, Qwen3.6-35B-A3B `--hybrid-moe -fitt 1024` (`qwen-hyb`):** starts and answers (1,125-token prompt 775.6 tok/s, 48 generated tokens at 134.5 tok/s, coherent text). T-HX-1 acceptance (e) met.
- **`-ub 512` with `--lm-prefill`:** refused loudly at start-up (`the raw window cache has 768 cells, the pass needs 2176 (the window 128 + a chunk of 2048 tokens)`): the decode ubatch is coupled to the pass chunk; round 61 repeats it with `--lm-prefill-ubatch 512`.

### 11.6 Round 61 validation (bin-srv42 = the build with `LLAMA_LM_TRIM_WS` default ON for V4.1 + hybrid cache) and the host suite

| arm | request prefill | decode tok/s |
|---|---|---|
| pol-g, default flags, 3 distinct 10k requests | 51.8 / 53.8 / 54.2 s (trim logged 2.0 / 4.2 / 4.6 s) | 3.06 / 3.06 / 3.59 |
| pol-h, `LLAMA_LM_TRIM_WS=0` (control: the default is the cause) | 49.8 / **155.5 s** | 2.93 / 2.92 |
| ub512, `-ub 512 --lm-prefill-ubatch 512` (one 10k request) | pass 49.4 s (21 chunks; 49.3 s at chunk 2048) | n.a. (8 tokens) |

- The explicit off switch restores the slowdown (third independent observation of it: 156.0 s, 163.2 s, 155.5 s), so the trim is the cause of the cure and the default works without any flag.
- `-ub 512` (decode ubatch and pass chunk 512) starts the expert cache at **37 slots per layer instead of 35** (free VRAM 8,927 MiB against 8,489 MiB at the sizing point; after the first pass the regrow lands at 36, i.e. +1 slot, +2.9%; TG not measured, 8 tokens), for the same 10k pass time (the pass is bank-read-bound at 10k). It would not be free at long prompts: the earlier measurements put chunk 512 at 14-22% below chunk 2048 once the pass is compute-bound. Not adopted; requirement to bring value: the pass at 24k-100k with chunk 512 within ~5% of chunk 2048 (unmeasured), and a TG gain from +2 slots worth that (expected ~1-2% from the slot-to-hit curve of the simulation: V = 35 -> 40 reads -5%).
- **The slowdown and the cure are not specific to the hybrid cache (rounds 62, 63; the PLAIN server = `--lm-prefill` without `--hybrid-moe`, stock decode over the mapping, two distinct 10k requests, 160 tokens each):** `LLAMA_LM_TRIM_WS=0` 49.9 / **154.6 s** (decode 2.41 / 2.63 tok/s); `LLAMA_LM_TRIM_WS=1` 51.0 / **63.4 s** (2.17 / 2.73; pass 2 58.7 s with 29.4 s of compute against 17.2 s for the hybrid server: the plain path is not fully cured in that run); bin-srv43 with NO environment variable (the default widened to every V4.1 pass, decision D-HX-12) 50.8 / **53.7 s** (2.53 / 2.69). The 63.4 s against 53.7 s is a 10 s spread between two plain runs of the same remedy (one run each); read the plain cure as "154.6 s -> 54-63 s".
- **Host suite** (`build/llama-cuda`, built with the changed sources: `llama`, the test targets, `make-unsupported-fixture`, `llama-layer-streaming`; the full tree build trips on an unrelated UI-asset download): the ctest list of `tools/run-tests.ps1 -Suite host` run directly (its doc-size guard halts first): **78/78 passed**. `test-moe-hybrid-dup-ids` on the GPU under the mutex: **80 checks, 0 failures**.

### 11.7 Acceptance record (the agent's autonomous acceptance under the owner's grant, NOT owner approval; scope: what the contract below defines)

Contract written before the rounds (2026-11-23): T-HX-7 closeout (the switch honours `=0`, the assertion does not fire on any V4.1 start, T-HX-1 acceptance a-e complete); T-HX-8 (a remedy brings the second 10k prefill within 10% of the first at no decode loss; the control with the switch off reproduces the slowdown); T-HX-9 (seeding measured against its own off control with the regrow cost included). Claims allowed: measured ratios on this machine for the listed arms only; no quality claim.

| criterion | result |
|---|---|
| T-HX-1 (a) three starts answer a 1k needle | met: r56 (two arms) and every arm of rounds 57-61 started and answered |
| (b) `--lm-prefill` at 4k / 24k | met in rounds 24-27 on bin-srv38 (starts, answers, needle OK) |
| (c) ROUTE_CHECK through the server | met: ids EQ 3,840 / NE 0 and weights EQ 3,840 / NE 0 (bin-srv38) |
| (d) dup-ids test and host tests | met: 80 checks 0 failures; host suite 78/78 |
| (e) Qwen hybrid still starts and answers | met: 1,125-token prompt 775.6 tok/s, 48 tokens at 134.5 tok/s, coherent |
| `LLAMA_KV_LAZY=0` honoured, assertion silent | met (r56; every later arm) |
| T-HX-8: second prefill within 10% of the first, no decode loss | **met by `LLAMA_LM_TRIM_WS` on the hybrid server** (53.8 and 54.2 s against 51.8 s: +4.0% and +4.6%; pol-m 54.0 / 54.0 against 50.1 s: +7.8%; default checkpoints 106.1 against 101.0 s: +5%; decode within the session noise); **plain server: 53.7 against 50.8 s (+5.7%, r63) but 63.4 against 51.0 s (+24%, r62)**: one run each, spread unexplained; **not met by the memory-priority route** (decode -12..-23%, removed); control with the switch off reproduces 155.5 s |
| T-HX-9: seeding brings value | **not met** as built (net loss below ~1,000 decoded tokens, 11.4); requirements recorded |

Open at the end of this round (not accepted, not claimed): exclusive tiers (T-HX-3/4/5/6: not built, review verdict "do not build now", requirements in 11.1); the pin ceiling with the owner's applications open (not measured: the machine was quiet); E5 (token anatomy with demotions) and E9 (just-in-time upload of missed experts instead of the CPU leg) have no measurement; the crowded-bar (X: PP >= 0.90x at long prompts) stays withdrawn for DeepSeek (D-DV-34); the idle-time trim (moves the 2-4.5 s off the request path) is not built.

### 11.8 Decisions of this round

- **D-HX-8 (autonomous, reversible).** Adopt the reviewer's order: (1) lazy switch / assertion / label, (2) measurements that need no new engine code, (3) pollution experiment, (4) seeding; the tier build (T-HX-3/4) is deferred behind these, with the requirements of 11.1 as its entry bar.
- **D-HX-9 (autonomous, reversible; widened by D-HX-12 below).** `LLAMA_LM_TRIM_WS` default ON for V4.1 (`LLAMA_LM_TRIM_WS=0` switches it off, `=1` forces it for other models); first version: only with the hybrid expert cache. `LLAMA_MOE_HYBRID_MEMPRIO` stays an opt-in diagnostic, default off (decode -20..-25%).
- **D-HX-10 (autonomous, reversible).** `LLAMA_HYBRID_PASS_SEED` stays opt-in, default off (11.4).
- **D-HX-11 (autonomous, reversible).** `-ub 512` is not adopted (11.6).
- **D-HX-12 (autonomous, reversible).** The trim default is every V4.1 pass (`model.arch == DEEPSEEK41`), not only the hybrid server: the plain server shows the same slowdown (154.6 s) and the same cure (53.7 s with no environment variable, bin-srv43). Other architectures keep today's behaviour (off).

### 11.9 Second independent review of this round's implementations (2026-11-23, host-only reviewer; report kept outside the repository) and round 64

**Verdicts and what was done about each.**
- **Trim: safe at its call site** (decoding thread at the top of `lm_run`, no hybrid graph in flight, no CUDA call, no G5 hazard); worth having; three defects found: it paid 2-4.5 s when not needed, the plain-server arm (pol-j) was not within the 10% bar, and the "throttled behind the working-set trimmer" wording was not what the counters show (working set flat at 52.5 GB during the slow pass, page reads doubled). **Done:** the trim is now conditional on the machine's available memory, the wording is corrected (11.3), the return value is checked, the pass logs the available memory at its start. A background/idle-time trim stays unbuilt: it must be serialised against the next hybrid graph launch (a hybrid decode started while it runs would see its host reply delayed by soft faults: the G5 failure class).
- **Pass seeding:** correct for the single-batch `--ctx-checkpoints 0` case it was measured in; with the server default the pass capture is discarded at the 516-token tail batch (`hybrid_decode_hook` clears `g_seed.valid` for batches > 16 tokens), so it only has value with `--ctx-checkpoints 0` or a fused pass. **Latent bug fixed:** the restore after the probed pieces used `cparams.cb_eval`, which `hybrid_decode_hook` may have changed after the pass scheduler was created (batches of 17-1023 tokens): the probe could be installed on the pass scheduler for the remaining layers. It now restores what the scheduler was created with (`lm_pass_cb`). Fixed by inspection, not exercised (the opt-in flag is off in every later arm).
- **Lazy switch:** correct and complete (every reader checked; no producer sets a value other than 0/1; one DSV4 constructor, the follower included). Truthy words ("true", "on") and the empty value now mean OFF.
- **Memory priority:** no value (decode -12% against untrimmed, -23% against trimmed, +22 GB of disk reads): **removed from the tree** (D-HX-13).
- **Over-claims corrected** in 11.1, 11.3, 11.4, 11.6 and in AGENTS.md / `docs/currentstate.md`: the regrow after a 160-token decode costs 4.2-6.0 s (not 1.0-1.4 s) and is billed to the first generated token, so decode "unchanged" holds only within the 3-9% session noise (ex-regrow means 3.31 untrimmed, 3.80 trimmed); the seeding gain is 8-27 ms per token at n = 2 (noise floor); `-ub 512` is +1 slot after the first pass, not +2; the "no seeding" arms are `--ctx-checkpoints 0`, not the server default.
- **Disclosed, not in the plan before:** the short-decode control (pol-b) and the first memory-priority arm (pol-c) ran under a waived provenance refusal (the binary predated an edit of `llama-hybrid-api.cpp` made while the queue waited): their evidence grade is "uncertified" (the qualitative results do not depend on the edit, which is opt-in code); AC power was not recorded per arm by the needle wrapper (checked afterwards: on mains, battery 100%, GPU power cap not active; the pass takes 49 s in every untrimmed-fast arm, so no battery-class drift is visible); every V4.1 hybrid arm before round 64 used `--ctx-checkpoints 0`.

**Round 64 (bin-srv44; hybrid server unless noted; each request a different never-seen 10k slice).**

| arm | available at the start of request 2's pass | request 1 / 2 prefill | note |
|---|---|---|---|
| s25, trim off, request 1 decodes 25 tokens | 7,279 MiB | 49.8 / **49.5 s** | not slow |
| s50, trim off, 50 tokens | 1,028 MiB | 49.8 / **144.2 s** | slow |
| s100, trim off, 100 tokens | 579 MiB | 49.9 / **155.7 s** | slow |
| pol-m, default flags (conditional trim, 20 GiB then), 160 tokens x 3 | 26,757 (not trimmed) / 595 -> 46,638 / 911 -> 46,764 MiB | 50.1 / 54.0 / 54.0 s | decode 3.02 / 3.58 / 3.98 tok/s |
| pol-n, server DEFAULT checkpoints, trim default | 26,458 / 24,748 / 556 -> 46,756 / 45,510 | 101.0 / **106.1 s** (+5%) | each request = a pass + the 2048-token tail pass (46.8 s: the second bank sweep the server warns about) |
| pol-o, server DEFAULT checkpoints, trim off | 27,204 / 25,481 / 563 / 1,130 | 100.9 / **190.0 s** (+88%; pass 3 137.2 s against 48.7 s) | the slowdown exists in the default configuration |

- **The decode-length threshold is now bracketed**: a 25-token decode leaves 7.3 GB available and the next pass is fast; a 50-token decode leaves 1.0 GB and it is slow (144.2 s). Between 1.0 and 7.3 GB nothing was measured. The default skip threshold is therefore `LLAMA_LM_TRIM_AVAIL_MIB = 8192` (skip the trim when >= 8 GiB is available, the region measured fast), not the 20 GiB of the first version; below it the trim runs (a 25-45 token decode pays 4 s it may not need).
- **The default-checkpoint configuration is covered**: slowdown 100.9 -> 190.0 s without the trim, 101.0 -> 106.1 s with it. The tail pass after a trimmed pass finds 45 GB available and is not trimmed again (46.8 s).
- Not exercised: the final 8 GiB constant (r65 runs the final binary end to end), the idle-time trim, partial trims (`VirtualUnlock` over the mapped ranges until >= ~10 GB are available, ~1 s instead of 4.2 s, reviewer lever L4), a hard working-set cap (L5), a multi-threaded Engram touch instead of the prefetch hint (L3: the discriminating test of the mechanism in the slow state with the trim off), seeding with the server default checkpoints (the existing tail-batch seeding may already pay the 21 s regrow; `--hybrid-moe-seed 0` would show it).

**Requirements for each rejected or deferred idea to bring value (reviewer's thresholds, adopted).**

| idea | requirement |
|---|---|
| Pass seeding | regrow from a >= 3 GB/s source (a pinned stash filled during the pass from the resident bank, or the seed fed as the promotion queue) so the regrow is <= 2 s; net gain >= 0 at 100-token decodes in A B B A with >= 4 pairs and TG >= +3% ex-regrow; measured with the DEFAULT checkpoints and against `--hybrid-moe-seed 0` |
| `-ub 512` + chunk 512 | TG >= +5% over >= 5 counterbalanced pairs at the post-pass slot count (36 against 35) and pass(24k, chunk 512) <= 1.05x chunk 2048 |
| Memory priority | none (removed) |
| Exclusive / pinned tier | >= ~75 slots per layer pinned (22-26 GiB) feasible with the owner's applications open, decodes >= 250 tokens, D2H demotion not widening the token (E5); a cheaper use of pinned RAM is a regrow/seed stash |
| Idle-time trim | joined before any hybrid graph launch; trim cost <= 0.5 s on the request path when the think time is >= 6 s; decode of an immediate small follow-up (trim, then decode with no pass between) not slower than today (the refault cost is unmeasured) |

**Decisions.** D-HX-13 (autonomous, reversible): the memory-priority code is deleted. D-HX-14 (autonomous, reversible): trim skipped while >= 8 GiB is available (`LLAMA_LM_TRIM_AVAIL_MIB`, 0 = always); the first version's 20 GiB came from an unmeasured guess and is superseded by the sweep.

### 11.10 Final validation of the shipped state (bin-srv45; sources of the commit that records this line)

- **Round 65, default flags, `--ctx-checkpoints 0`, three distinct 10k requests decoding 25 / 160 / 5 tokens:** request 1 prefill 49.9 s (26,067 MiB available: trim skipped); request 2 53.6 s (7,452 MiB available after the 25-token decode: below 8,192, so the trim ran, 4.0 s, 7,452 -> 46,166 MiB, although round 64 showed that pass fast untrimmed: the known cost of the conservative threshold); request 3 54.1 s (566 -> 46,521 MiB, 4.2 s); decode 2.09 / 3.21 / 0.60 tok/s (the 25- and 5-token decodes are dominated by the cache regrow).
- **Host suite** rebuilt against the final sources (`build/llama-cuda`): 78/78; `test-moe-hybrid-dup-ids` on the GPU under the mutex: 80 checks, 0 failures.
- Not re-run on the final sources: the Qwen hybrid smoke (the changed code paths are V4.1-only or opt-in; the smoke ran on bin-srv41, before the conditional trim and the removal of the memory-priority code), the seed-restore fix (opt-in flag, fixed by inspection).

### 11.11 The Engram prefetch thread is the cause of the slow pass (rounds 66-69, 2026-11-23/24; the agent's runs, NOT owner approval)

Review lever L3 (discriminate the mechanism in the slow state with the trim off) answered the open question of 11.3.

| round / arm | state at the start of request 2's pass | pass 2 / request 2 prefill | note |
|---|---|---|---|
| r66 pf1: `LLAMA_LM_ENGRAM_PF=1` (inline prefetch inside the piece's input), trim off | 601 MiB available after a 100-token decode | 49.1 s / 49.6 s | **fast without any trim** |
| r66 pf0: no prefetch, trim off | 550 MiB | 152.3 s / 152.8 s; and **pass 1 on a fresh server: 160.3 s** | the Engram gather demand-faults every row: slow in every state |
| r64 / r66 default mode 2 (background thread), trim off | 0.5-1.0 GB | 144-156 s | the slow state |
| r67 pfb-a: bounded lookahead (this change, window 2, layer gate 1), trim off | 603 MiB | **49.2 s** / 49.7 s | cure at no cost |
| r67 pfb-b: the same binary with the old unbounded thread (`LLAMA_LM_ENGRAM_PF_AHEAD=0 ..._LAYERS=-1`) | 598 MiB | 152.6 s / 153.1 s | the control |
| r67 pfb-c: window 2, trim off, 3 x 160 tokens | 543 / 553 MiB | 49.2 s, then **70.2 s** (compute 42.8 s against ~17 s) | window 2 not fully robust |
| r68 pfb-e: window 1, trim off, 3 x 160 tokens | 598 / 540 MiB | 49.2 / 50.4 s (requests 50.1 / 49.7 / 50.9 s) | robust |
| r68 pfb-d: window 2 + the conditional trim (the shipped default of that build), 3 x 160 | trims 4.2 / 4.3 s: 578 -> 46,237, 804 -> 46,402 MiB | passes 49.3 / 49.2 / 49.1 s; requests 50.0 / 53.9 / 54.0 s | trim cost visible |
| r69 pfb-g: PLAIN server, trim off, window 1 | 526 MiB | 51.4 s / 51.8 s (request 1 49.9 s) | the plain-server residual of r62 (+9 s with the trim) is reduced to +3.7% (51.8 against 49.9 s; n = 1) |
| r69 pfb-h: DEFAULT checkpoints, trim off, window 1 | 594 / 563 MiB | passes 50.0 s and 46.7 s (the tail pass); request 103.7 s against 100.6 s | slowdown was 190.0 s |
| r69 pfb-f: a fresh 24k prompt, window 1, trim off | 25 GB | pass 64.8 s (request 65.9 s) against 61.4 s with window 2 (r67 pfb-24a) and 61.1 s unbounded (pfb-24b) | the one-unit window costs +3.4 s (+5.6%) where the pass is compute-bound |

**Mechanism (now supported by a controlled contrast, replacing the "working-set pressure" reading of 11.3).** The background Engram prefetch thread issues all 12 (layer, chunk) units of a 10k pass (2 Engram layers x 6 chunks; measured in rounds 78-79: a full 2,048-token chunk is ~49k random rows (24 per token), 163 MiB of mean page footprint per unit at 4 KiB per row, an estimate; the rows hold only 7-14 MiB of data per unit; thread work 0.41-0.45 s per unit at chunk 2,048 and 0.67-0.80 s at 4,096) as fast as it can; layer 14's rows are read ~15 s after layer 1's. With ~25 GB free they stay resident; with ~0.5 GB free (after a decode of >= 50 tokens) they are repurposed before use, and the compute demand-faults them one hard fault at a time (the doubled page reads and the 3k reads/s of the counters). A thread bounded to the compute's progress (the layer gate: only while the compute is within `LLAMA_LM_ENGRAM_PF_LAYERS` = 1 layers of the Engram layer; the window: at most `LLAMA_LM_ENGRAM_PF_AHEAD` units past the unit the compute waits for) removes it. Why the trim also worked: it makes 46 GB free, so the early prefetches survive. The cause of the slow decode-side behaviour of the memory-priority knob is separate (it re-reads expert pages) and unchanged.

**What ships (bin-srv47):** window 2 by default, window 1 when the machine still has < `LLAMA_LM_TRIM_AVAIL_MIB` (8,192 MiB) available after the optional trim and the window was not set by the environment (`mem_tight`); the trim stays a knob whose default is decided by round 70 (below). Not exercised yet at 50k-250k prompts (the window bounds the prefetch volume there, which the unbounded thread could not do; unmeasured).

**Decision D-HX-15 (autonomous, reversible):** the root-cause fix is the bounded lookahead; the trim is demoted to a second line of defence pending round 70.

**Round 70 (bin-srv47, adaptive window; A B B A; three distinct 10k requests x 160 tokens each, hybrid server, `--ctx-checkpoints 0`; A = `LLAMA_LM_TRIM_WS=0`, B = the trim default (conditional)).** Pre-registered rule (written in `queue-r70.sh` before the first run): B stays the default only if its mean wall of requests 2-3 is lower than A's by more than the A-arms' spread; otherwise the trim becomes opt-in.

| arm | passes 1 / 2 / 3 | request wall 1 / 2 / 3 (prefill + decode) | decode tok/s |
|---|---|---|---|
| A1 (trim off) | 49.3 / 49.2 / **54.7** s | 107.9 / 101.3 / 99.2 s | 2.75 / 3.09 / 3.62 |
| B1 (trim default) | 49.3 / 49.2 / 49.4 s | 105.5 / 102.0 / 96.7 s | 2.86 / 3.31 / 3.75 |
| B2 | 49.3 / 49.3 / 49.1 s | 104.4 / 99.2 / 100.2 s | 2.92 / 3.53 / 3.45 |
| A2 (trim off) | 49.4 / 49.2 / **52.7** s | 104.3 / 101.5 / 98.4 s | 2.93 / 3.07 / 3.53 |

- Mean wall of requests 2-3: A 100.2 / 100.0 s (mean 100.1), B 99.3 / 99.7 s (mean 99.5): **B is 0.6 s (0.6%) lower; the A-A spread is 0.2 s, the larger within-arm spread 0.4 s: the rule is met, B stays the default**, with the honest reading that the difference is at the noise floor of a 100 s request: the 4 s of the trim is paid back by a pass that is 3-5 s shorter in the third request of the trim-off arms (54.7 and 52.7 s: a small residual of the one-unit window / memory pressure) and by decodes that run 0-15% faster. The trim is therefore a neutral second line of defence on this workload, not a win.
- Unchanged caveats: n = 2 arms per condition on one machine; request 3's text slice is the longest (10,938 tokens); no 24k-250k arm of the full default (conditional trim + adaptive window) was run.

**Decision D-HX-16 (autonomous, reversible; rule-based):** `LLAMA_LM_TRIM_WS` stays ON by default for V4.1 (conditional on < 8 GiB available), `LLAMA_LM_ENGRAM_PF_AHEAD` default 8 (1 while memory is tight; 2 in the first version, see 11.11 round 71-72), `LLAMA_LM_ENGRAM_PF_LAYERS` default 1. If a future measurement shows the trim costing more than it returns (long prompts, short decodes), switching it to opt-in is a one-line default change.

**Round 71 (bin-srv47, window 2 / gate 1, trim default, fresh server, `--ctx-checkpoints 0`, one request, 5 tokens; the server hands the pass batches of at most 32,768 tokens: a 100k prompt is four separate one-segment passes plus a 1,684-token tail, so no arm of rounds 71-72 ran a pass with several segments).** Pre-registered bar (written in `queue-r71.sh` before the run): the bounded default within +3% of the unbounded thread on the same binary at 50k and 100k tokens.

| prompt | bounded (window 2) | unbounded (`AHEAD=0 LAYERS=-1`) | difference |
|---|---|---|---|
| 51,311 tokens | request 129.4 s (pass 1: 76.4 s) | 126.9 s (74.7 s) | +2.0% (+2.5 s), bar met |
| 99,988 tokens | request 289.5 s (pass 2: 79.2 s) | 280.9 s (75.8 s) | **+3.06% (+8.6 s), bar missed by 0.06 points** |

**Decision D-HX-17 (autonomous, reversible; rule-based, recorded before the rerun).** The bar is missed, so the default window grows for the normal-memory state: `LLAMA_LM_ENGRAM_PF_AHEAD` default 8 units (~1.3 GB of page footprint in flight at chunk 2,048, ~3 GB at 4,096; small against the 25 GB free in that state); the tight state (< 8 GiB free after the optional trim) keeps window 1. Reason for the cost: a unit takes 0.41-0.45 s of thread time at chunk 2,048 (0.67-0.80 s at 4,096; round 79 pass line) and waiting at window 1 costs 0.34-0.41 s per unit and an Engram piece ~0.1-0.2 s to compute, so a window of 2 leaves the compute waiting on the thread; the unbounded thread hid it by issuing a whole layer early. Round 72 reruns 50k and 100k with window 8 against the same unbounded numbers and the three-request 10k default.

**Round 72 (bin-srv48 = the shipped state: window 8 in the normal-memory state, 1 while < 8 GiB is free, layer gate 1, conditional trim).** Against the unbounded numbers of round 71, same +3% bar: **50k 128.2 s (+1.0%; pass 1 75.5 s against 74.7 s), 100k 286.3 s (+1.9%; pass 2 77.9 s against 75.8 s): bar met.** Three distinct 10k requests x 160 tokens with the default flags: passes 49.3 / 49.2 / 49.1 s, requests 50.0 / 53.9 / 54.1 s (trims 4.2 and 4.5 s: 545 -> 46,463 and 604 -> 46,793 MiB), decode 2.81 / 3.41 / 3.52 tok/s.

- **Shipped defaults** (all switchable, plan 11.9-11.11): `LLAMA_LM_ENGRAM_PF` 2 (background thread) bounded by `LLAMA_LM_ENGRAM_PF_LAYERS` 1 and `LLAMA_LM_ENGRAM_PF_AHEAD` 8 (1 while < `LLAMA_LM_TRIM_AVAIL_MIB` = 8,192 MiB is available); `LLAMA_LM_TRIM_WS` on for V4.1 below the same threshold. Other architectures: unchanged (the thread only exists for V4.1 Engram models, the trim is off).
- **Not measured with the shipped state:** passes at 200k-250k tokens, the plain server and the default checkpoints (rounds 69 used window 1 with the trim off; the adaptive rule makes the tight state window 1 as there), Qwen / Flint (no Engram thread).

- **X5 on the shipped binary (bin-srv48):** Qwen3.6-35B-A3B `--hybrid-moe -fitt 1024` starts and answers (1,125-token prompt 732.1 tok/s over a 1.5 s prefill, 48 generated tokens at 133.4 tok/s, coherent text) against 775.6 / 134.5 tok/s on bin-srv41: a single 1.5 s prefill, read as noise (no claim of equality); host suite 78/78 and `test-moe-hybrid-dup-ids` 80 checks / 0 failures on the final sources.

### 11.12 Third independent review (2026-11-24, host-only; report kept outside the repository), its fixes and rounds 73-74

**Findings and what was done.**
- **Liveness: no deadlock on the single-GPU paths** (proof: the compute stores `epf.layer`, then `epf.started`, then waits; the thread's unit is never past the unit the compute waits for, so neither gate can hold it; early returns are safe because the gate loop checks `stop`). Defects fixed: (1) in the two-GPU interleave the compute never waits on the units of layers it does not own, so a bounded thread would park behind them: the interleave and the peer split (`ilv_run || role != 0`) now keep the unbounded thread (not exercised, single GPU); (2) `epf.join()` came after the chunk contexts were reset: it now precedes the reset; (3) `started + ahead` could overflow `int`: the test is `u - started >= ahead`, MiB environment values are clamped; (4) the callback restored after the seed capture lived in a static shared by all contexts: it is now `llama_lm_state::pass_cb/_ud`.
- **Knob coupling fixed:** `LLAMA_LM_TRIM_AVAIL_MIB=0` also disabled the tight state (window 8 at 0.5 GB free, the 70 s configuration): the tight threshold is its own knob `LLAMA_LM_TIGHT_AVAIL_MIB` (default 8,192); `LLAMA_LM_TRIM_WS=1` is honoured for any architecture again (the block had become V4.1-only).
- **Comments/doc wording:** window 1 is "just in time" (no lookahead), one unit of overlap needs 2; `AHEAD=0` alone does not restore the old thread (`LAYERS=-1` too); trims measured 3.96-4.47 s in all 13 logged runs (not "1-4.5 s"); a 100k prompt is four separate one-segment passes plus a tail (not "segments of 32,768"); r69 pfb-g's residual is reduced to +3.7%, not gone; the per-unit prefetch time and size are estimates (not logged); r71/r72 are n = 1 per arm, not counterbalanced, against ~1 s of run noise, so "window 2 misses the bar by 0.06 points, window 8 meets it" is inside that noise (the direction, waited 6.0 -> 3.7 s, is plausible, not proven); the contrast pfb-a / pfb-b proves the thread is the trigger, "pages repurposed before use" remains an inference from the page-read counters.
- **The trim is not a win at the agentic shape** (reviewer: a post-decode pass there is 1-3 chunks at the 46-47 s bank-sweep floor, window 1 costs +0.3 s on a 1-chunk pass, the trim 4.0-4.5 s; requests 2+3 prefilled 4.2 s LONGER with it in the A B B A, the wall was rescued by decode differences inside the noise). **Decision D-HX-18 (autonomous, reversible; a recorded change of the D-HX-16 default, made before the rerun below, with its reason: the time to first token is what an agentic turn feels, and window 1 is cheaper than the trim below ~16 chunks):** the trim default is ON only for a V4.1 pass of >= 16 chunks (>= 32k tokens at chunk 2048, where window 1 costs more than the trim), OFF below; `LLAMA_LM_TRIM_WS=0/1` decides.

**Round 73 (bin-srv49, the fixed build; hybrid server, `--ctx-checkpoints 0`).**

| arm | result |
|---|---|
| pfb-j, default flags, 3 distinct 10k requests x 160 tokens (6 chunks: trim off, window 1 in the tight state) | passes 49.3 / 49.4 / 49.5 s (553 and 548 MiB available at requests 2-3), requests 50.0 / 49.9 / 50.0 s, decode 2.90 / 3.00 / 3.16 tok/s |
| tight50-t, default, two distinct 50k requests (each = a 32,768-token pass + a rest pass), request 1 decodes 100 tokens | request 2's first pass at 825 MiB available: trimmed (4.0 s, -> 43,669 MiB), pass 74.3 s; requests 127.7 / **129.6 s** (+1.5%) |
| tight50-n, `LLAMA_LM_TRIM_WS=0` (window 1) | request 2's first pass at 793 MiB: **85.5 s** (against 75.1 s in request 1: +10.4 s); requests 127.8 / **137.5 s** (+7.6%) |
| seg3 (segment flag with the host slab on) | still "1 segments": with the host slab the segment rows equal the slab rows, the flag is ignored for V4.1 |

- Pre-registered rule of `queue-r73.sh` (written before the run): the >= 16-chunk trim default stays only if tight50-t request 2 is not slower than tight50-n by more than 3%: **met** (129.6 against 137.5 s, 5.7% faster, n = 1 per arm). The cost of window 1 grows with the chunk count (+3.4 s at 13 chunks, +10.4 s at 16 chunks in this arm), which is the measured basis of the 16-chunk threshold.

**Round 74 (bin-srv49; `LLAMA_LM_HOST_SLAB=0 --lm-prefill-segment 4096`, a pass of THREE segments; two distinct 10k requests, request 1 decodes 100 tokens).** Pass 1: 141.5 s (3 segments, 26,212 MiB available), pass 2 (575 MiB available, tight, window 1 across all three segments): 141.3 s; requests 142.2 / 141.8 s; the answer is correct. **The bounded thread re-initialises per segment without a stall** (the finding c gap of the review is closed for this configuration; each segment re-sweeps the banks, ~47 s each).

**Final validation of the shipped sources.** Host suite 78/78 and `test-moe-hybrid-dup-ids` 80 checks / 0 failures on a `build/llama-cuda` rebuilt after the header change (`llama_lm_state` grew two members).

**Still open (not accepted, not claimed):** a 100k+ pass after a decode in the tight state (the 50k arm is the largest); the two-GPU paths (unbounded by construction, untested); the unmeasured 1.0-7.3 GB band for windows >= 2 (the tight rule gives window 1 there, so it is safe by construction, not by measurement); per-unit thread time in the pass line (the reviewer's request); a host-only test of the gate predicate; a size-in-bytes window; the default-checkpoint tail pass (+46.7 s per request, outside this diff: the in-pass checkpoint exists only for the Qwen hybrid memory).

### 11.13 Checkpoint economics on V4.1: the in-pass checkpoint is not worth building (round 76, bin-srv49; hybrid server, 10k prompt, then a follow-up with ~200 new tokens appended and `cache_prompt` true)

The review's open item "the default-checkpoint second sweep needs a V4.1 in-pass checkpoint (the Qwen G42 analogue)" was tested at its root with the flag that already exists, `--lm-prefill-ckpt-chunk N` (the checkpoint tail is N + 4 tokens instead of n_ubatch + 4 = 2,052).

| arm | request 1 (cold 10,441 tokens) | request 2 (+215 new tokens) | what happened in request 2 |
|---|---|---|---|
| ck-0, `--ctx-checkpoints 0` | 49.7 s | **47.1 s**, prompt_n 10,652, cache_n 0 | no checkpoint: the slot's state (prompt + 5 generated tokens) cannot be rewound, so the whole prompt is prefilled again by one pass |
| ck-a, default checkpoints (tail 2,052) | **100.8 s** (pass 48.7 s + a second pass 46.7 s for the tail) | 50.8 s, prompt_n 215, cache_n 10,437 | checkpoint restored in 2.8 ms; the 215 new tokens still cost a pass (46 s) |
| ck-b, `--lm-prefill-ckpt-chunk 24` (tail 28) | 76.0 s | 68.0 s | the 28-token tail on the ordinary path costs ~26 s (about 0.9 s per token: every expert it touches is faulted through the mapping) |
| ck-c, `--lm-prefill-ckpt-chunk 4` (tail 8) | **55.8 s** (+6.1 s over no checkpoints; one checkpoint creation took 1.76 s) | 53.8 s, cache_n 10,437 | pass for the 207 new tokens: 46.3 s |

- **Findings.** (1) On V4.1 every batch of more than ~100-200 tokens costs one full sweep of the 132 GB of expert banks (46-47 s), whatever its size: a 215-token follow-up costs as much as re-prefilling a 10,652-token prompt. So a restored checkpoint saves nothing at this prompt length (53.8 s with it, 47.1 s without); its value is `pass(whole prompt) - 46 s`: ~0 at 10k, ~80 s at 50k, ~240 s at 100k. (2) The existing flag `--lm-prefill-ckpt-chunk 4` already removes the second sweep: request 1 goes from 100.8 to 55.8 s (-45%) at the price of a rollback depth of 8 tokens (no checkpoint 2,052 tokens before the end); no code was needed. (3) For an append-only conversation (the reply is re-sent verbatim) `--ctx-checkpoints 0` is enough, the server's own warning says so.
- **Decision D-HX-19 (autonomous, reversible): the V4.1 in-pass checkpoint (a G42 analogue: per-layer snapshots of the compressor states and of the SWA raw cells at the cut, blob assembled through a substituting writer, which also needs the SWA cell metadata of the cut) is NOT built.** Its maximum saving over `--lm-prefill-ckpt-chunk 4` is ~5-6 s per request (a 10% gain at 10k, 4% at 50k, 2% at 100k) for a large, risky change in the checkpoint-correctness path (a wrong checkpoint is a silent generation error).
- **Requirements for it to bring value:** a workload with checkpoint-dependent turns (rollbacks, branches from a shared prefix) at contexts of >= 50k tokens where a checkpoint deeper than 8 tokens before the end is needed (for `--lm-prefill-ckpt-chunk 4` it is not), so that the in-pass version saves more than its ~6 s plus the cost of the deeper restore; equality of the in-pass blob with the ordinary one (first-token logprobs within the V4.1 noise floor, identical `cache_n` / `prompt_n`); host suite and dup-ids unchanged.
- **Recommended V4.1 server settings for agentic use (measured here):** `--ctx-checkpoints 0` for append-only conversations; add `--lm-prefill-ckpt-chunk 4` only if rollback checkpoints are wanted (+6 s per request, rollback covers the last 8 tokens); do not use the default tail (+46.7 s per request).

### 11.14 The open items of the third review, closed (2026-11-24; the agent's runs, NOT owner approval)

**100k after a decode in the tight state (round 77, bin-srv49; two distinct 99,988 / 103,969-token requests, request 1 decodes 100 tokens; round 75 had failed with HTTP 400 because the second slice tokenizes longer than the auto-sized context: `-c` is now set explicitly).**

| arm | request 1 prefill | request 2 prefill | request 2's passes |
|---|---|---|---|
| tight100b-t, default (>= 16 chunks: trim on, then window 8) | 285.5 s | **289.5 s** (+1.4%) | trimmed 3.9 s (1,296 -> 43,532 MiB); passes 76.3 / 77.0 / 82.7 s + tail 47.1 s |
| tight100b-n, `LLAMA_LM_TRIM_WS=0` (window 1 all the way, 1.2 GB available throughout) | 286.6 s | **308.1 s** (+7.5%) | passes 82.7 / 85.3 / 89.9 s (+6.4 / +8.3 / +7.2 s each against the trimmed arm) |

Both pre-registered rules (written in `queue-r75.sh` before the first run) are met: the default arm's request 2 is within +5% of request 1 (+1.4%); the trim default stays, since it is 6.0% faster than the window-1 arm (n = 1 per arm). Window 1 costs ~7 s per 16-chunk pass here, the measured basis (with +10.4 s at 50k) of the 16-chunk rule.

**Levers that were not built, with the numbers that decide them.**
- *Idle-time trim.* The trim runs by default only for passes of >= 16 chunks (>= ~32k tokens, requests of >= ~130 s) and costs 4.0-4.5 s: moving it off the request path would save at most ~3.5% of such a request. It also carries the G5 hazard (a hybrid graph launched while a background trim soft-faults would see its host reply delayed: the device-side spin-timeout class) and needs a serialised join before every hybrid launch. Not built. **Requirement to build:** an A B B A at >= 50k tokens with a think time of >= 6 s showing >= +3% on the request wall, and the join proven against the next decode.
- *Partial trim (reviewer lever L4: `VirtualUnlock` over the mapped ranges until ~10 GB are available).* Would cut the 4.0-4.5 s to ~1 s, i.e. save <= ~3 s of a >= 130 s request (<= 2.3%). Not built. **Requirement:** the same A B B A with >= +2% and no hard-fault storm in the decode that follows.
- *Two-GPU interleave / peer paths.* This machine has one GPU (`nvidia-smi -L`: GPU 0 only), so they cannot be exercised; the shipped code keeps the old unbounded thread there by construction (`bounded = !ilv_run && role == 0`), so their behaviour is unchanged.
- *Host-only test of the gate predicate: done.* The predicate lives in `src/llama-lm-epf.h`; `tests/test-layer-streaming-epf-gate.cpp` (ctest `test-layer-streaming-epf-gate`, part of the host suite) proves its meaning, the absence of int overflow and liveness over 8,400 simulated compute/thread runs (7 Engram layer sets x 6 chunk counts x 5 gates x 8 windows x 5 interleavings, none deadlocked) plus a negative control (a gate that parks the unit the compute waits on is reported as a deadlock). The first version of the simulator reported false deadlocks at window 1 under thread-first interleavings: the compute announces `started` and then finds its unit not yet issued, which a real run resolves on the next test of the thread; the simulator now counts a changed announcement as progress (model bug, not a predicate bug).
- *Per-unit thread timing and a byte-capped window.* The pass line now carries `units of N MiB, thread work X ms (Y ms per unit), parked Z ms` and the window is also capped in bytes (`LLAMA_LM_ENGRAM_PF_AHEAD_MIB`, default 3072): see round 78 below.

**Round 78-79 (bin-srv50 / srv51 / srv52; the byte-capped window and the per-unit timing line).** 50k tokens at chunk 4,096 (`-ub 4096 --lm-prefill-ubatch 4096`), one request: byte cap on 119.1 s, cap off 118.6 s (+0.4%, the pre-registered bar was +2%): **the cap never bound**, because the first version counted the logical row bytes (14 MiB per full 4,096-token unit) instead of the page footprint; it now counts rows x 4 KiB (163 MiB mean per unit at chunk 2,048, ~190 MiB for a full chunk; ~380 MiB at 4,096), so the default cap of 3,072 MiB binds only for chunks above 4,096 (window 8 x 384 MiB = 3,072 MiB at 4,096). The measurement also corrected two estimates of this plan: a unit is ~49k random rows (24 per token) with 7-14 MiB of data and ~0.2-0.4 GB of page footprint, not ~0.4-0.8 GB; its thread time is 0.41-0.45 s at chunk 2,048 and 0.67-0.80 s at 4,096 (parked 12-16 s per pass behind the gates). Round 79 (final sources, hybrid server, three distinct 10k requests x 160 tokens): requests 50.1 / 49.7 / 49.9 s, passes 49.3 / 49.2 / 49.4 s, decode 2.79 / 3.09 / 3.17 tok/s (trim off at 6 chunks; window 8 in request 1, window 1 in requests 2-3, pieces waited 0 / 4.5 / 4.9 s).
