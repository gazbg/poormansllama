# Unified expert pool for hybrid decode and layer-major prefill

Status: **implementation in progress, 2026-12-03.** Probe measured; build and server runs recorded under the tasks.
Origin: owner discussion of 2026-12-03 ("treat everything as expert slots, no
separate layer slots"), followed by "design the pool".

This file is a design plus a task list. It changes no default behavior. It
extends the server path described in
[llama-server-integration.md](llama-server-integration.md); it does not replace
the active SDD.

## 0. Short version

* One VRAM pool of **expert units** per device. One unit holds the gate, up and
  down weights of one routed expert.
* The decode cache and the prefill layer window are both regions of that pool.
* The pool lives in a **reserved virtual address range**. Physical memory is
  committed or released at the upper end of the used part. Nothing is
  reallocated.
* The decode graph and the router kernels do not change. The prefill graph does
  not change. Only where the tensors live changes.
* When a pass starts, experts that are already on the card are copied card to
  card into the window. Only the others cross PCIe.

## 0a. Goal, decisions and acceptance contract (2026-12-03)

Owner command: `/goal implement the proposed optimization all tasks`. Owner
message during the same turn: "do not make gated decistions let me see the end
result 1st".

### Decisions

| ID | Decision | Reason | Reversible |
|---|---|---|---|
| D1 | The `/goal` command is treated as autonomous mode for this goal (agent interpretation): local commits allowed, no push or pull request | the command asks to keep working until all tasks are done without asking | yes |
| D2 | No task is stopped by a gate. The T-POOL-00 go bar is measured and reported only; every task is built; failed criteria are reported, not weakened | owner message above | yes |
| D3 | Test vehicle: `Ornith-1.0-35B-TQ3_4S.gguf` (qwen35moe, 40 layers, 256 experts, 8 used, one unit shape: Q2_K gate and up, Q3_K down). Mixed-shape vehicles for T-POOL-04: `ornith-1.0-35b-Q4_K_M.gguf` (down Q4_K or Q6_K by layer) and `Apex-35B-V1.0-Q5_K_S.gguf` (Q5_K layers 0-38, Q8_0 layer 39) | the Qwen3.6-35B-A3B Q4_K_S file that earlier results used is no longer on disk (`qwen-3.6` folder, changed 2026-11-26) | yes |
| D4 | "All tasks" includes T-POOL-04. "Default on" stays the owner's call after seeing the result: every new flag defaults off | a default change is the kind of gated decision the owner asked to keep | yes |
| D5 | GPU runs wait while another session's `llama-server` holds the card; it is never stopped or touched | shared GPU rule | - |
| D6 | Pool commit step (handle) default 16 MiB (`LLAMA_MOE_HYBRID_UPOOL_HANDLE_MIB`), was 32 | probe below: 27.7 ms to release and map 1 GiB again at 16 MiB (21.6 at 32); the zero unit and the guard cost one handle per array, so 16 MiB halves that fixed memory | yes |
| D7 | D3 vehicle cannot be loaded (`blk.0.attn_gate.weight has invalid ggml type 46`: the TQ3 type is not in this tree). Single-shape vehicle is made locally instead: `llama-quantize --allow-requantize --pure` of `ornith-1.0-35b-Q4_K_M.gguf` to all-Q4_K, written under `build/pool/`, not versioned | no other loadable single-shape qwen35moe file is on disk; downloads are not allowed. Equality and speed are compared between arms on the same file; nothing is claimed about the file's answer quality | yes |

### Acceptance contract

* Observable outcome: `llama-server --hybrid-moe --lm-prefill
  --hybrid-moe-pool` runs the hybrid decode from one expert pool, runs the
  layer-major prefill with its window in that pool, copies resident experts card
  to card, and gives the same greedy tokens and logprobs as the same server
  without the pool in the deterministic configuration.
* Criteria: the acceptance lists of T-POOL-01 to T-POOL-03 and of each
  T-POOL-04 item, plus the host and GPU unit tests.
* Allowed claims: equality in the tested configurations; times and speeds
  measured on this machine with the named files. Nothing about answer quality,
  other models or other machines.
* Prompt file: `build/pool/prompts/long.txt`, built from documents at commit
  4d0b3cdc (`tools/pool/mk-prompts.sh`); lengths are token prefixes
  (`FILE:LEN`).
* Required runs: `test-moe-lean-expert`, `test-layer-streaming-trim-gate`
  (host); `test-moe-hybrid-dup-ids` and the pool buffer test (GPU); server
  equivalence, speed and soak runs of the tasks.

## 1. How it works today (read from the tree at 4d0b3cdc)

Two separate memory managers:

| | Hybrid decode cache | Layer-major prefill window |
|---|---|---|
| Owner | `moe_hybrid_engine` (`src/llama-moe-hybrid.cpp`) | `llama_layer_streaming` (`src/llama-layer-streaming.cpp`) |
| Content | `slots_l[l]` experts of every layer, plus one zero slot per layer | `--lm-prefill-slots` (default 2) full banks, 256 experts each |
| Memory | one buffer per layer, tensors `[ne0, ne1, slots + 1]` (`alloc_cache_layer`) | one buffer per slot, `lm_alloc_slots` / `lm_release_slots` per pass |
| Expert lookup | host table `map[layer*n_expert + e]` = slot or -1, read by the publish kernel; -1 goes to the zero slot and to the CPU | none: expert id is the index |
| Size change | `resize()`: new buffer per layer, kept experts copied card to card, others uploaded from the host | allocate and free |

Handover (`hybrid_lm_vram`, `src/llama-hybrid-api.cpp`): the pass asks for slot
window + activation slab + compute buffer. If free memory is short the cache
shrinks (floor `max(2, min_slots/4)` slots per layer), graphs that point at the
old cache tensors are dropped, and the cache regrows at the first decode of
16 tokens or fewer.

Consequence: the pass copies every bank from the host, including the experts
that are already in the cache.

Sizes for Qwen3.6-35B-A3B Q4_K_S: one expert unit is 3 x 589,824 B =
1.6875 MiB; one layer bank is 256 units = 432 MiB; 40 layers are 10,240 units =
16.9 GiB. "20 slots" in the server log means 20 per layer, so 800 units
(1.32 GiB).

## 2. Design

### 2.1 Layout

Three arrays (gate, up, down) in one reserved device buffer. Unit `u` is slice
`u` of all three arrays.

```
unit index:  0            W                              C            N_cap-1
             |  window    |  decode cache                |  reserved,  | zero |
             |  W units   |  committed                   |  no memory  | unit |
             |<------------------- committed prefix ---->|             |      |

W      = lm_prefill_slots x n_expert        (2 x 256 = 512)
C      = usable units, changes at run time
N_cap  = W + min(n_layer x n_expert, units that fit the device) + 1
```

* The picture shows one array. Each of the three arrays has its own committed
  part; the commit step is in bytes per array, and `C` is the number of whole
  units that all three cover.
* Outside a pass the window region is ordinary decode cache.
* The zero unit sits at the top of the range, committed once and cleared once,
  never released. Its fixed index is what the publish kernel receives as the
  "miss" slot, so **the kernel does not change** and the graph parameter does not
  change when the cache grows or shrinks.
* Each array tensor has the fixed shape `[ne0, ne1, N_cap]`. Tensor pointers and
  shapes stay constant for the life of the context.
* The commit step is a multiple of the CUDA allocation granularity, chosen by
  T-POOL-00 (candidate: 32 MiB handles).
* Mapping primitives come from the existing lazy KV buffer
  (`ggml_cuda_lazy_buffer`, `ggml-cuda.cu`). The pool needs three things it does
  not have: handles larger than one granule, commit without clearing, and
  **release**. The pool buffer must not enter the KV commit-by-rows list.

V1 needs all layers to share one unit shape (same gate, up and down type and
size). Mixed-type files (for example the Q8_K_XL quants with bf16 banks in three
layers) are refused at start-up.

### 2.2 Decode on the pool

The engine keeps its per-layer slot numbers, so the promotion and admission
policy does not change. One table is added:

```
unit_of[slot_off[l] + s]  = global unit index of slot s of layer l
map[l*n_expert + e]       = global unit index (was: slot index) or -1
```

Changes:

* `map` values and the destinations of promotion and fill copies go through
  `unit_of`.
* `c_up[l]`, `c_gate[l]`, `c_down[l]` all point at the three pool tensors.
* The publish node receives `N_cap - 1` as its slot count, which is the zero
  unit.

`MUL_MAT_ID` with these ids uses the per-output kernels (`mmvq` for quantized
banks on Pascal, Volta, Ada and Blackwell; `mmvf` through the duplicate-id flag
for floating banks). Their cost does not depend on the third dimension. A device
or width that would take the `mmq` path with `n_experts = N_cap` is refused.

### 2.3 Prefill window in the pool

Window slot `s` is the unit range `[s*n_expert, (s+1)*n_expert)`, in expert
order. The slot's three bank tensors are bound to those addresses instead of to
a slot buffer, so a pass piece sees exactly the shape it sees today and the
expert id stays the index.

Staging layer `l` into window slot `s`, per expert `e`:

* resident in the cache region: copy unit `u` to unit `s*n_expert + e`, card to
  card;
* not resident: copy from the host, with neighbouring experts merged into one
  command.

Both go onto the same copy stream (`ggml_backend_cuda_copy_d2d_aux` already
exists for the card-to-card side), so the existing copy event still marks the
whole bank ready. Slot generation, event wait and reuse rules do not change.

The cache regions of both kinds hold the same bytes (they were uploaded from the
same host tensors), so pass output must be bit identical to a host-only staging.

### 2.4 Entering and leaving a pass

Enter (replaces the shrink in `hybrid_lm_vram`; the window is no longer part of
the memory the pass asks for):

1. Settle the engine: finish or drop queued promotions, publish what completed,
   synchronize the device.
2. Commit the KV rows of the whole batch now. Today the rows can be committed
   inside the pass, chunk by chunk (`lazy_commit_rows`), and a commit that needs
   memory shrinks the cache. With card-to-card staging that must not happen
   while the pass reads the cache.
3. Compute what the slab, the compute buffer and the margin need.
4. Choose the committed size `C'`, at least `W` plus the pass floor: grow if
   free memory allows the window to be added on top; otherwise take the largest
   size that leaves enough free memory. If no such size exists, decline the pass
   (ordinary path), as today. `--hybrid-moe-prefill-free-all` means the smallest
   size.
5. Compute per-layer slot counts for the `C' - W` cache units with the existing
   split rule. Survivors are chosen among the experts that are on the card,
   highest score first (today's `LLAMA_MOE_HYBRID_SHRINK_KEEP_ONLY=1`; the
   default shrink may also upload a higher-scored expert from the host). Nothing
   is uploaded while entering.
6. Move survivors that sit in `[0, W)` or `[C', C)` into free units inside
   `[W, C')`, card to card. Remove dropped experts from `map`.
7. Wait for the moves, then release `[C', C)`.

When free memory already holds the window (for example a cache that holds all
256 experts), step 4 grows and nothing is evicted.

Leave: the window region returns to the decode cache. The regrow at the first
small decode commits more units and uploads the missing experts, as today
(queued only with `LLAMA_MOE_HYBRID_REGROW_ASYNC=1`). V1 does not claim the two
banks left in the window; see section 5.

Idle preparation (`--lm-prefill-prearm`) maps to "enter" plus staging of the
first banks. Disarming maps to "leave".

### 2.5 Memory pressure

A KV commit that needs memory (`hybrid_kv_pressure`) moves survivors down and
releases units from the end of the committed prefix. Because tensors and
pointers do not change, `drop_graph_reuse()` is not needed for a pool resize.
Nothing is released while a pass runs: its KV rows were committed on entry
(2.4 step 2). A pressure call that still arrives then is logged and releases
nothing.

`llama_moe_hybrid_cache_info_impl` and the free-memory watchers report
**committed** bytes, never the reserved range.

### 2.6 Safety rules

1. `map` never names an uncommitted unit. Entries are removed before release and
   added only after the copy event of the unit has completed.
2. Release happens only after the copies out of the released units are done and
   no graph is in flight. No unit is released while a pass can still read it as
   a staging source.
3. Map, unmap and set-access calls run only on the decoding thread with the
   device synchronized. Never on the copy thread or a host engine thread: a CUDA
   call that waits for the device while a kernel spins on the host reply is the
   G5 deadlock.
4. Decode never uses a window unit while a pass or an armed preparation owns the
   window.
5. One guard granule stays committed past each committed region, so a copy or
   kernel read that runs a few bytes past a unit never meets unmapped memory.
6. Routing, expert ids, gate weights and weight bytes do not change.
7. Any refused map or release call fails loudly. No silent fallback after the
   pool has been changed.

### 2.7 Flag, refusals, telemetry

`--hybrid-moe-pool`, default off. Off means today's code paths.

Refused at start-up with a named reason: no `--hybrid-moe`; a model other than
the Qwen3.5/3.6 MoE family (V1); mixed unit shapes; a CUDA device without
virtual memory management; a device whose quantized `MUL_MAT_ID` limit is below
`GGML_MOE_HYBRID_MAX_WIDTH`; `--gpu-instances` or a second-GPU tier; the stash
and manifest options.

Per pass, with `LLAMA_LM_LOG=1`: committed units before and after; units moved;
experts taken from the card and from the host; host bytes copied against bank
bytes; time for settle, move, release, commit.

`LLAMA_MOE_HYBRID_RESIZE_VERIFY=1` and the publish verify read units through
`unit_of`.

## 3. Expected effects (all estimates, none measured)

| Effect | Estimate |
|---|---|
| Host copy per sweep | falls by the resident share `r/256`. `r = 33`: about 13% of 16.9 GiB |
| Prefill speed | up only where the pass waits for the copy (short passes, few thousand tokens); about zero where compute or attention is the bound |
| Cache holds all 256 experts | the sweep needs no host copy |
| Shrink and regrow time | allocation of new layer buffers disappears; moves and the upload of evicted experts remain. Last figures (252 ms shrink, 391 ms regrow) predate keeping survivors on the card and must be re-measured |
| Graph reuse | kept across cache size changes |
| Experts resident during a pass | **same as today**: the window still takes 512 units |
| Slab and compute buffer | **unchanged**: they are not expert shaped and still come out of the cache |
| Token generation | no change expected |

## 4. Unknowns and risks

| Unknown | How it is settled |
|---|---|
| Time of commit and release on this WDDM laptop GPU, per handle size | T-POOL-00 probe |
| Whether released handles return to free memory at once | T-POOL-00 probe |
| Whether one copy or kernel read may cross two handles | T-POOL-00 probe; if not, copies are split at handle borders |
| Resident experts during a real pass at the owner's settings | T-POOL-00 baseline |
| Buffer reports of the engine show the reserved range (about 18 GiB) as allocated | audit memory breakdown and fit code in T-POOL-02 |
| compute-sanitizer behavior with mapped ranges | try in T-POOL-02; record if unsupported |

## 5. Alternatives considered

| Alternative | Decision |
|---|---|
| Lend today's per-layer cache buffers to the window | not possible: a bank must be one contiguous tensor, and no layer buffer holds 256 experts unless the cache is full |
| One `cudaMalloc` pool | rejected: memory cannot be returned in part, so slab, compute buffer and KV growth would need a full reallocation |
| Several fixed segments | rejected: the expert matmul needs one tensor |
| Window anywhere, prefill ids translated through `map` | deferred (T-POOL-04): resident experts are used in place and the window shrinks by `r` per slot, but the pass graph needs an id translation |
| Claim the two banks left in the window after a pass | deferred: saves at most a few hundred unit uploads |
| One pool class per unit shape | deferred (T-POOL-04): needed for mixed-type files |
| Copy resident experts into today's slot buffers, no pool | **kept as T-POOL-01**: same copy saving, small change, reused by the pool |

## 6. Tasks

Build for every task (app terminal, not `ctx_shell`):

```
cmake --build build/llama-cuda --config Release --target llama-server test-moe-hybrid-dup-ids test-moe-lean-expert
```

GPU commands run through `tools/with-gpu-lock.ps1` on mains power, with the
provenance attestation the wrapper requires. Runs are side-copied binaries; no
host analysis during a timing session.

### T-POOL-00: probe and baseline

* Status: ready. Dependencies: none. Commit: -
* Goal: settle whether the pool is worth building and fix the commit step.
* Scope: standalone probe `tools/vmm-pool-probe/`; baseline runs of the
  unchanged server. Non-goals: any product code change.
* Steps:
  1. Probe: reserve 20 GiB; commit and release 4 GiB with handles of 2, 16, 32
     and 64 MiB; time each; read free memory before and after; pinned host to
     device copy, device to device copy and a kernel read across handle borders,
     each compared byte for byte.
  2. Baseline: server with `--hybrid-moe --lm-prefill -np 1 -fitt 16000`,
     `LLAMA_LM_LOG=1`, prompts of about 1k, 4k, 24k and 50k tokens, four
     requests each. Record shrink and regrow time, slots before and during the
     pass, pass wall time. Record the prompt file paths in this task.
* Acceptance (fixed now): probe prints all timings and every byte compare
  passes or the failing case is named. **Go** for T-POOL-02/03 if commit plus
  release of 1 GiB takes at most 100 ms and at least 95% of released memory
  shows as free, **and** the baseline resize cost is at least 0.3 s on a request
  of 5 s or less (the bar already set for an in-place resize).
* Validation:

  ```
  pwsh -File tools/with-gpu-lock.ps1 -Command "<probe exe> --reserve-gib 20 --commit-gib 4 --handles-mib 2,16,32,64"
  python tools/server-config-gen.py cfg-base.json --no-hybrid --no-override --ub 0 --batch 0 --arg=--hybrid-moe --arg=--lm-prefill --arg=-fitt --arg=16000 --env LLAMA_LM_LOG=1
  pwsh -File tools/with-gpu-lock.ps1 -Command "python tools/server_firsttok.py --config cfg-base.json --out build/pool00 --prompt <P1k> --prompt <P4k> --prompt <P24k> --prompt <P50k> --reps 4 --extra-arg=--ctx-checkpoints --extra-arg=0"
  ```

  Expected: exit 0; the server log has one pass line per request.
* State updates: result in `docs/currentstate.md`; go or no-go recorded here.
* Escalation: probe fails to map, release or copy: record, stop the pool tasks,
  keep T-POOL-01.

#### T-POOL-00 probe result (2026-12-03, RTX 5090 Laptop GPU, `tools/vmm-pool-probe`, log `build/pool/pool00-probe2.log`)

Reserve 20 GiB, commit 4 GiB. All byte compares passed at all four handle sizes
(pinned host copy, kernel read and card-to-card copy across handle borders, also
after release and recommit). Released memory showed as free at once (100.0%).

| Handle | commit 4 GiB | release 1 GiB + map again (median) | release all 4 GiB |
|---|---|---|---|
| 2 MiB | 123.1 ms | 110.7 ms | 265.6 ms |
| 16 MiB | 25.1 ms | 27.7 ms | 43.5 ms |
| 32 MiB | 12.0 ms | 21.6 ms | 26.8 ms |
| 64 MiB | 10.6 ms | 18.3 ms | 18.0 ms |

Probe part of the go bar (at most 100 ms per GiB, at least 95% free): met from
16 MiB up, missed at 2 MiB. The first probe run failed at 64 MiB because of a
probe bug (a 128 MiB check copy from a 96 MiB staging span), fixed before this
run.

### T-POOL-01: take resident experts from the card (no pool)

* Status: draft (ready after T-POOL-00 baseline). Dependencies: T-POOL-00 step
  2. Commit: -
* Goal: a pass stops copying experts over PCIe that are already in the cache.
* Scope: an engine query "unit of resident expert (layer, e)"; per-expert
  sources in the bank staging; opt-in `LLAMA_LM_REUSE_RESIDENT=1`. Non-goals:
  allocation changes, dense models, V4.1, Flint, Laguna.
* Design and failure contract: the engine is settled before the first query and
  makes no promotion during the pass. The KV rows of the batch are committed
  before the resident list is built (2.4 step 2), and a cache resize requested
  during the pass is refused and logged: a resize frees the buffers the staging
  reads. A bank with any unreadable source fails the pass loudly.
* Steps: early KV commit; settle and query API; merged copy list per bank; log
  line with experts from card and from host; test hook that corrupts one
  card-to-card source.
* Acceptance:
  1. Generated tokens, logprobs and top lists of 64 tokens equal to flag-off at
     the same chunk shape with `--hybrid-moe-frozen --hybrid-moe-slots 16`, and
     the log shows that the pass ran and took experts from the card.
  2. The corrupt-source hook makes check 1 fail.
  3. Host bytes per bank equal the non-resident share.
  4. Prompt speed at 1k, 4k, 24k and 50k not below flag-off by more than 3%
     (A B B A, two sessions per arm), with at least 25 resident experts per
     layer in one case.
  5. Under `LLAMA_HYBRID_SLACK_MIB=0` no cache resize happens inside a pass.
* Validation:

  ```
  ctest --test-dir build/llama-cuda -C Release -R test-moe-lean-expert
  pwsh -File tools/with-gpu-lock.ps1 -Command "ctest --test-dir build/llama-cuda -C Release -R test-moe-hybrid-dup-ids"
  pwsh -File tools/with-gpu-lock.ps1 -Command "python tools/server_gen.py run --config cfg-off.json --out build/pool01/off --prompt <P4k> --prompt <P24k>"
  pwsh -File tools/with-gpu-lock.ps1 -Command "python tools/server_gen.py run --config cfg-on.json --out build/pool01/on --prompt <P4k> --prompt <P24k>"
  python tools/server_gen.py compare build/pool01/off/gen.json build/pool01/on/gen.json
  python -c "import json,sys; a,b=(json.load(open(p)) for p in sys.argv[1:]); assert a.keys()==b.keys() and all(a[k]['steps']==b[k]['steps'] for k in a); print('equal')" build/pool01/off/gen.json build/pool01/on/gen.json
  ```

  Expected: tests pass; compare reports `identical` for every prompt (a
  near-tie flip is a failure here); the last command prints `equal`.
* State updates: `docs/currentstate.md`, `docs/guide/PARAMETERS.md`.
* Escalation: any non-identical output: stop, find the differing bank with the
  resize verify, do not relax the criterion.

### T-POOL-02: pool for decode

* Status: draft. Dependencies: T-POOL-00 go. Commit: -
* Goal: `--hybrid-moe-pool` runs hybrid decode from the pool; resize by commit
  and release. The pass still uses its own slot buffers.
* Scope: pool buffer API in `ggml-cuda`; `unit_of`; resize, fill, promotion,
  verify and info paths; refusals. Non-goals: policy changes, kernel changes.
* Design and failure contract: sections 2.1, 2.2, 2.5, 2.6, 2.7.
* Steps: buffer API with a GPU unit test (commit, release, recommit, copy
  across handles); engine layout; resize as move plus release; start-up
  refusals.
* Acceptance:
  1. Frozen decode, pool against no pool: identical token ids and top-5 logprobs
     over 400 tokens on three prompts.
  2. Resize verify reports 0 differing units under forced shrink and regrow
     (`LLAMA_HYBRID_SLACK_MIB=0`, `LLAMA_HYBRID_REGROW_STRESS=3`).
  3. Token generation within 3% of no pool (A B B A, pooled).
  4. Soak of 160 requests: no crash, minimum free memory at least 16,000 MiB.
* Validation:

  ```
  pwsh -File tools/with-gpu-lock.ps1 -Command "ctest --test-dir build/llama-cuda -C Release -R test-moe-hybrid"
  pwsh -File tools/with-gpu-lock.ps1 -Command "python tools/server_gen.py run --config cfg-pool-frozen.json --out build/pool02/pool --prompt <P1> --prompt <P2> --prompt <P3> --n-predict 400"
  python tools/server_gen.py compare build/pool02/base/gen.json build/pool02/pool/gen.json
  pwsh -File tools/with-gpu-lock.ps1 -Command "python tools/server_soak.py --config cfg-pool.json --out build/pool02/soak --fixtures <fixtures> --requests 160"
  ```

  Expected: `identical` for every prompt and equal `steps` (the command of
  T-POOL-01); soak exit 0.
* State updates: `docs/currentstate.md`, `docs/guide/DESIGN.md`,
  `docs/guide/PARAMETERS.md`.
* Escalation: release or copy behavior differs from the probe: stop and record.

### T-POOL-03: prefill window in the pool

* Status: draft. Dependencies: T-POOL-01, T-POOL-02. Commit: -
* Goal: no separate slot buffers for MoE; pass enter and leave as in 2.4.
* Scope: slot binding to pool addresses; staging from T-POOL-01; enter, leave,
  arm, disarm. Non-goals: dense models, id translation, claiming leftover banks.
* Acceptance:
  1. Pass output identical to T-POOL-01 at the same chunk shape.
  2. No slot-window allocation in the pass log.
  3. Shrink plus regrow time at most half of the T-POOL-00 baseline.
  4. Declined passes on the soak workloads, in total, not more than baseline
     (at least three seeds).
  5. Minimum free memory at least 16,000 MiB.
  6. Prompt speed at the four lengths not below T-POOL-01 by more than 3%.
* Validation: the T-POOL-01 and T-POOL-02 commands with `--hybrid-moe-pool
  --lm-prefill`, plus `tools/server_mt.py run` on `tools/server-fixtures/agentic-A.json`
  with `--think 3` and `--lm-prefill-prearm auto`. Expected: same expectations
  met as the baseline run.
* State updates: as T-POOL-02, plus the setup wizard profiles only after an
  owner decision.
* Escalation: criterion 3 missed: report the time split; keep T-POOL-01, leave
  the pool off.

### T-POOL-04: later, not scheduled

Pool classes for mixed unit shapes; Flint, Laguna and V4.1; prefill reading
resident experts in place through an id translation; claiming the leftover
banks; default on.

## 6a. Measured so far (2026-12-03, session stopped at a usage limit; goal NOT accepted)

Vehicle: the all-Q4_K file of D7. Binaries: `build/pool/bin-base` (baseline,
provenance waived: it predates the sources) and `build/pool/bin-new`
(llama.dll `79d90427704acd81`, ggml-cuda.dll `e357ff694e8e7d3f`). Full clean
build exit 0. Host tests 88/88. `test-moe-hybrid-pool` 423/423 and
`test-moe-hybrid-dup-ids` 80/80 on the GPU.

Equality (`tools/pool/run-equality.sh`, frozen cache of 16 slots, 400 tokens
with top-5 logprobs on prompts of 1,100 / 4,096 / 24,000 tokens): baseline =
flag-off = reuse = pool = pool in place. Each of the three corrupt-source
controls differs, as required.

Speed (`tools/pool/run-speed.sh`, ten sessions on mains in A B B A order, 128
decoded tokens, median of repetitions 2-4, then mean of the two sessions).
Prompt rate in tokens per second:

| Prompt tokens | baseline | flag-off | reuse | pool | pool in place |
|---|---|---|---|---|---|
| 1,100 | 782 | 784 | 868 | 875 | 884 |
| 4,096 | 2,250 | 2,251 | 2,509 | 2,515 | 2,473 |
| 24,000 | 3,735 | 3,747 | 4,027 | 4,049 | 3,958 |
| 50,000 | 3,300 | 3,298 | 3,449 | 3,468 | 3,411 |
| request wall at 4,096, s | 3.40 | 3.42 | 3.19 | 2.97 | 3.00 |

Cache resize (`tools/pool/resize-split.py`, median over 12 requests per
session, mean of the two sessions): idle shrink plus in-request shrink plus
regrow is about 362 ms (baseline), 363 ms (flag-off), 362 ms (reuse), 137 ms
(pool) and 138 ms (pool in place). The pool regrow (119 ms) is almost all the
host upload of about 836 units.

Decode: the server's figure is about 11% higher with the pool (about 101.5
against 91.3 tokens per second) **only because the regrow is charged to its eval
timer**. Without the regrow: baseline 113.1, flag-off 111.2, reuse 112.9, pool
112.5, pool in place 113.3.

Resident experts during the pass: 35 per layer (reuse), 36 (pool).

| Criterion | State |
|---|---|
| T-POOL-00 go bar | probe part met from 16 MiB handles; baseline resize cost 0.36 s on requests of 2.5-3.4 s (bar 0.3 s) met |
| T-POOL-01 1, 2 | met (equality and corrupt control) |
| T-POOL-01 3 | log shows card and host bytes per pass; not checked bank by bank against the resident list |
| T-POOL-01 4 | met (+4.6% to +11.5% against flag-off, 35 residents per layer) |
| T-POOL-01 5 | NOT RUN (`cfg-reuse-slack`) |
| T-POOL-02 1 | met (frozen equality) |
| T-POOL-02 2 | NOT RUN (`cfg-pool-verify`) |
| T-POOL-02 3 | met without the regrow (+1.2% against flag-off); the server's own figure is above the 3% band, in the pool's favor |
| T-POOL-02 4 | NOT RUN (160-request soak) |
| T-POOL-03 1 | met (pool = reuse in the frozen configuration) |
| T-POOL-03 2 | pass log shows the pool window instead of slot buffers; the one slot-window allocation at start-up remains |
| T-POOL-03 3 | met (137 ms against 362 ms) |
| T-POOL-03 4, 5 | NOT RUN (soaks over three seeds, free-memory minimum, `agentic-A` run) |
| T-POOL-03 6 | met (pool +0.2% to +0.9% against reuse) |
| T-POOL-04 | in place: equality met in the frozen configuration, measured 1-2% slower than card copies at 4k-50k; mixed-shape vehicle runs NOT RUN |

## 7. Design decisions

| Question | Choice | Why | Reversible |
|---|---|---|---|
| How to resize without reallocation | reserved range, commit and release at the end | slab, compute buffer and KV growth need real memory back | yes, flag |
| How decode finds an expert | existing `map` holds a global unit | no kernel or graph change | yes |
| Where the zero unit is | top of the range | its index stays constant across resizes | yes |
| Where the window is | fixed units at the bottom, expert order | pass graph unchanged | yes (T-POOL-04) |
| Policy | per-layer slot counts as today | keeps results comparable with the current cache | yes |

## 8. Terms

* **Expert unit**: gate, up and down weights of one routed expert.
* **Bank**: all expert units of one layer.
* **Window**: the units that hold the banks the prefill is using or loading.
* **Pass**: one layer-major prefill of a prompt batch.
* **Committed**: backed by physical device memory. **Reserved**: address range
  only.
