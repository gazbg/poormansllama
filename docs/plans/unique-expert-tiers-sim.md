# Fixed GPU-only expert core: host replay (2026-12-04)

Owner question in chat: for a theoretical MoE of about 70 GB that fits in RAM plus VRAM but not in RAM
alone, would unique experts pay? Owner then asked to simulate a fixed GPU-only core. No GPU, no model run,
nothing built into the engine.

Tool: `tools/hybrid-tier/tier_replay_core.py` (designs and limits in its docstring).

## Setup

- One trace: `build/dsv4-probe/ramlock/s1-a1.route.bin` in the `deepseek-v4-1-compatibility-e87a92` worktree
  (DeepSeek V4.1 decode, 321 tokens, one prompt, 40 layers x 384 experts, 240 expert uses per token). No
  Qwen routing trace is left on disk.
- It stands in for the theoretical model by shares: 63 GB of experts, 15 GB VRAM (23.8%), 50 GB RAM (79.4%).
- Command: `python tools/hybrid-tier/tier_replay_core.py <trace> --calib-tokens 100 --warm 32 --core-gb 9,13,15`
  (other rows: `--calib-tokens 50|160`, `--calib-last`, no `--calib-tokens` = oracle, `--B 8|32`).
- Check: `--model-gb 384 --vram-gb 19 --ram-gb 300 --core-gb 0 --warm 0 --plain-init` gives VRAM hit 46.9%,
  the same as `tier_replay_v41.py` at 19 slots per layer. Other V4.1 engine sessions measured 43.6-43.9% at
  19 slots, so the replay is probably a few points optimistic.

## VRAM hit rate (simulated)

"core C + M" = C GB of fixed GPU-only experts (chosen from the calibration tokens, global order) plus M GB of
moving cache. B = 16.

| core calibrated on | moving 15 | core 9 + 6 | core 13 + 2 | fixed 15 + 0 |
|---|---|---|---|---|
| first 50 tokens | 82.1% | 82.6% | 80.0% | 71.5% |
| first 100 | 82.1% | 83.6% | 83.1% | 76.8% |
| first 160 | 81.8% | 83.2% | 83.4% | 75.8% |
| last 100 | 82.8% | 82.6% | 80.8% | 72.3% |
| last 160 | 83.4% | 84.1% | 84.2% | 81.5% |
| whole trace (oracle) | 82.9% | 85.4% | 87.8% | 88.6% |
| RAM needed | 63 GB (inclusive) / 48 GB (strict unique) | 54 GB | 50 GB | 48 GB |

- Calibrated rows: core 13 + 2 is -2.1 to +1.6 points against the moving cache; fixed 15 is -1.9 to -10.6.
- B = 8 and B = 32 (first-100 row): moving 81.2 / 83.1%, core 13 + 2 81.6 / 83.8%.
- Strict unique with the moving cache has the moving hit rate, and adds one copy-back per promotion (16 per
  token here).
- SSD reads: not measurable on this trace. It touches only part of the experts; the 3-4 reads per token of
  the inclusive row are mostly experts missing from the warm start. Core 13 + 2 and fixed 15 read nothing by
  construction (everything fits).

## Limits

One prompt, 321 tokens, calibration and evaluation from the same prompt (favours a fixed core; a core taken
from another task does much worse, see "Fixed core across tasks"). Another architecture than the theoretical model.
Speed not modelled. The RAM tier is a strict LRU, which the OS file cache is not.

## Swap overlap probe: down copy by kernel (2026-12-04)

Question (owner chat): the link carries both directions at once, so can the down copy of a swap run at the same
time as the up copy? Today both use the copy engine and a swap costs the sum (E1/E1b, 1.21-1.33 ms at 8.6 MB).

Tool: `tools/swap-overlap-bench/` (standalone CUDA program; cases, buffers and verification in its header).

Rule written before the first run, per swap in a batch of 16 at 8.6 MB, for "CE up + kernel down":
- overlap shown: time <= 1.2 x the slower of (CE up alone, kernel down alone at the same grid);
- serialized: time >= 0.85 x their sum;
- anything between: partial.

Runs: two, same binary plus four backlog cases in the second; main rows repeat within about 1%. Mains power, GPU
clean before and after, verification failures 0. Logs `build/swap-overlap/run1.log`, `run2.log`; verdicts
`swap-overlap`, `swap-overlap2`. Pinned host memory, batch of 16 swaps, median of 15.

ms per swap (or per expert for one direction), run 2:

| case | 8.6 MB | 5.2 MB | 2.2 MB |
|---|---|---|---|
| up only, copy engine | 0.598 | 0.365 | 0.151 |
| down only, copy engine | 0.604 | 0.368 | 0.153 |
| down only, kernel (2+ blocks) | 0.656 | 0.402 | 0.168 |
| swap, both copy engine, one stream | 1.325 | 0.862 | 0.427 |
| swap, both copy engine, two streams, NOT flushed | 1.208 | 0.738 | 0.309 |
| swap, both copy engine, two streams, flushed | **0.681** | **0.424** | **0.189** |
| swap, copy engine up + kernel down (best grid, 4 blocks) | 0.735 | 0.458 | 0.201 |

With a synthetic backlog of VRAM-reading kernels (alone: 15.27 ms):

| case, 8.6 MB | ms per swap | backlog ms |
|---|---|---|
| up only | 0.599 | 16.31 |
| swap, both copy engine, flushed | 0.682 | 16.38 |
| swap, copy engine up + kernel down (also at high stream priority) | 1.66 | 16.31 |

Findings:

- **The copy engine does both directions at once.** Two streams plus a flush (`cudaStreamQuery` on each after
  issuing) give 99-100% overlap, 25.2 GB/s in total. The down copy adds 14% / 16% / 25% to the up copy alone
  (8.6 / 5.2 / 2.2 MB).
- **The earlier "a swap costs the sum" (E1 / E1b, 2026-11-22) was a test artifact.** `swap_bench.py` never flushes
  and syncs the up stream first, so the down copies were only submitted after the ups had finished. The unflushed
  case here reproduces its figure (1.208 against 1.21 ms).
- **The kernel down copy is not needed.** Without load it passes the rule (0.735 / 0.656 = 1.12) but is slower than
  the flushed copy engine; behind a compute backlog it starts only when the backlog is done.
- The flushed copy-engine swap passes the rule too (0.681 / 0.604 = 1.13) and does not change under the backlog;
  the backlog is slowed about 7% by an up copy alone and 0.4% more by the added down copy.

Not measured: anything inside the engine. Open risks: a bulk down copy may delay the small device-to-host traffic
of the CPU miss leg (the same kind of queueing as the prefill's G23 stall), pageable or mapped host memory, and
the real decode kernels.

## Swap in the engine (2026-12-04)

Probe (opt-in, `LLAMA_MOE_HYBRID_SWAP_DOWN`, default off): each promotion of the hybrid decode also copies the VRAM
slot it overwrites back into a pinned host ring; the data is thrown away. This is the traffic of a swap between
exclusive tiers, without the bookkeeping (no spare slots; the copy reads the slot that is being overwritten).
`1`: down copy on a stream of its own, flushed, and the batch's copy event waits for it. `2`: down copy on the same
stream ahead of the up copies.

Contract, written before the first run:
- Vehicle: `Apex-35B-V1.0-Q5_K_S` (2.06 MiB experts, page-locked), `llama-server --hybrid-moe --hybrid-moe-slots 60`
  (23% of the experts in VRAM, about the 15 of 63 GB of the theoretical model), `-c 8192 -np 1`.
- Two promotion budgets: B = 16 (default) and B = 40 (about the bytes per token of 5 MiB experts at B = 16).
- Per budget, server sessions in the order off, 1, 2, 2, 1, off; each session one warm-up request and three measured
  ones (fixed prompt, 400 tokens, greedy, no prompt cache). T = ms per decoded token, median of the six measured
  requests of a mode.
- S0: modes off and 1 give the same text request by request and promotions per token within 1%.
- S1 (overlap in the engine): in mode 1 the mean span of both directions is at most 1.2 x the mean span of the up
  copies.
- S2 (cost): the down copy is "cheap" if T(1)/T(off) - 1 is at most 3% at B = 16 and at most 6% at B = 40. Mode 2 is
  the contrast, no bar.
- If the two off sessions of a budget differ by more than 3% in their median T, that budget is inconclusive.

### Mode 1 is blocked, cause found; arms amended (written before the mode 4 runs)

Short sessions at B = 16 (64 and 128 tokens, not the arms): in modes 1 and 2 the down copies start late (mode 1:
6.4 ms after the up copies, about one graph), the batch is published a token late and promotions drop from 16.4-16.7
to 9.1-9.9 per token. Mode 1 does not meet S0 or S1. Mode 3 (diagnostic: time the up copies, copy nothing down) keeps
16.4 promotions per token; reading the down copies from a separate device buffer (diagnostic switch) changes nothing.

Cause, reproduced in the standalone probe (`tools/swap-overlap-bench`, cases "pending d2h", `build/swap-overlap/run3.log`):
the download copy engine takes copies in submission order across streams. A 1 MiB device-to-host copy queued on the
compute stream behind 16 ms of kernels (as the logits copy of a decode step is) holds back down copies submitted later
on their own flushed stream until it has run: overlap 0% (down starts at 15.7-16.4 ms, up unaffected). The same swap
submitted before that copy overlaps 96-99%.

Mode 4: the down copies are issued in the per-token hook (decoding thread, before the graph is launched, so ahead of
the logits copy), on their own flushed stream; the batch's up copies wait for them before they start (so a slot is read
before it is overwritten). The log adds the delay of the up copies caused by that wait (`dn_wait_ms`).

Amended arms: per budget, off, 4, 4, off; same vehicle, requests and T. Modes 1 and 2 are not run again.
- S0: modes off and 4 give the same text request by request and promotions per token within 1%.
- S1: in mode 4 the mean delay of the up copies is at most 0.2 x the mean span of the up copies (the same bound as
  before on what the down copies add to the up copies).
- S2: T(4)/T(off) - 1 is at most 3% at B = 16 and at most 6% at B = 40. The off-session rule is unchanged.

#### Mode 4, second fix (written before the arms)

First mode 4 smoke (up copies ordered with a stream wait on the down event): promotions still halved, up copies
started about 8.5 ms after the down copies. Cause, replayed in the probe (`order.log`, 34.6 MB each way, up copies
submitted 1 ms later, 1 MiB device-to-host copy pending behind the compute work):

| how the up copies are ordered after the downs | downs end | ups start | compute ends |
| --- | --- | --- | --- |
| stream wait on the down event | 2.45 ms | 10.50 ms | 10.20 ms |
| host waits for the down event, then submits | 2.45 ms | 2.54 ms | 10.65 ms |
| no wait | 2.62 ms | 1.07 ms | 10.73 ms |
| stream wait, nothing pending on the compute stream | 2.48 ms | 2.58 ms | 8.12 ms |

So a stream wait on a download event also waits for download copies queued after it. Mode 4 now waits on the host (copy
thread, `cudaEventSynchronize`) before it queues the up copies; `dn_wait_ms` is that host wait. S0-S2 unchanged. A
design with one batch of spare slots would need no wait at all.

#### Follow-up arm, mode 5 (written before its run, after the mode 4 arms)

Mode 4 failed S0-S2 (results below). To separate the cost of the download traffic from the cost of ordering, mode 5 is
mode 4 without any wait: the up copies are queued as in off, whatever the down copies do. That is the traffic of a
design with one batch of spare slots. The probe throws the downloaded data away, so reading a slot while it is
overwritten changes nothing that is measured. Sessions off, 5, 5, off per budget; same vehicle, requests, S0 and S2
(S1 is met by construction).

#### Results of the arms (2026-12-04)

Run with `tools/hybrid-tier/swap_engine_arms.py` (`run` / `table`, `--mode 4|5`) under the GPU lock, mains power,
GPU clean before and after. Mode 4: `build/swap-overlap/arms`, verdict `swap-arms` (engine digest
`A3B87189E28A6236`). Mode 5: `build/swap-overlap/arms5`, verdict `swap-arms5` (`D0C8C85472AA3ED5`). Each budget has
its own off sessions in the same run. About 34 MiB (B = 16) and up to about 85 MiB (B = 40) are copied each way per
batch.

| budget, arm | off ms/token | arm ms/token | cost | promotions/token off, arm | up / down copy per batch | up wait | S0 | S1 | S2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16, mode 4 (host wait) | 9.081 | 10.084 | +11.0% | 16.12, 16.11 | 2.63 / 2.59 ms | 1.36 ms | fail | fail | fail |
| 16, mode 5 (no wait) | 9.262 | 10.130 | +9.4% | 16.11, 16.12 | 2.97 / 2.93 ms | 0 | fail | met | fail |
| 40, mode 4 | 9.934 | 11.364 | +14.4% | 36.80, 22.26 | 6.56 / 6.44 ms | 5.18 ms | fail | fail | fail |
| 40, mode 5 | 9.720 | 10.968 | +12.8% | 36.76, 32.92 | 7.59 / 7.52 ms | 0 | fail | met | inconclusive (off sessions 3.9% apart) |

- S0 fails as written. At B = 16 the text diverges only after a publication wait: the three probe sessions with no or
  matching waits (`arms/B16-3-m4`, `arms5/B16-2-m5`, `arms5/B16-3-m5`) give exactly the text of a wait-free off
  session, and two off sessions differ from each other when one of them has a single wait. At B = 40 promotions drop
  (mode 4 by 40%, mode 5 by 10%).
- Where the time goes at B = 16 (medians per token, probe against off of the same run): the graph span grows by 0.54 ms
  (mode 4) and 0.32 ms (mode 5), mostly waiting for the CPU miss results, whose host compute time grows by 0.2-0.3 ms;
  the gap between tokens grows by 0.53-0.54 ms, of which the added work in the token hook is 0.09 ms. The rest of the
  gap is not attributed. Contention for host memory (the down copies write about 14 GB/s into it) is the likely cause
  of the slower miss leg, not tested.
- In mode 5 at B = 16 the up copies are queued 1.6 ms after the downs (after the first host request) and run partly
  beside them: down 0 to 2.9 ms, up 1.6 to 4.5 ms. The up copy takes 2.97 ms against 2.63 ms when it starts after the
  downs (+13%).

**Conclusion: the swap's down copy is not free in this engine: +9% to +11% decode time at the default budget, with or
without ordering waits.** The probe has no spare slots and throws the data away; a real exclusive design also has to
keep the downloaded copy in its RAM tier. One model that fits in RAM (page-locked), one prompt, 400 tokens.

## Fixed core across tasks (2026-12-04)

Owner asked to test the fixed GPU-only core on different prompts. Written before any capture.

- Traces: `Apex-35B-V1.0-Q5_K_S` (40 layers x 256 experts, 8 used), `llama-server --hybrid-moe --hybrid-moe-slots 60`,
  routing dump `LLAMA_MOE_HYBRID_TRACE` of the decoded tokens, one server session per task, four tasks (code, story,
  maths, a German explanation), chat request, up to 800 tokens, temperature 0.7, seed 1
  (`tools/hybrid-tier/capture_routes.py`).
- Replay (`tools/hybrid-tier/core_cross_task.py`, designs of `tier_replay_core.py`): shares of the 63 GB theoretical
  model (VRAM 15 GB, RAM 50 GB), B = 16, first 64 tokens of the evaluated trace not counted. The core and the warm
  start of the moving cache it is compared with are both taken from the same calibration tokens.
- C1 (one other task): for each ordered pair of different tasks, core 13 + 2 (global) has a VRAM hit rate of at least
  the moving cache's minus 2.0 points.
- C2 (mix of other tasks): the same bar with the core taken from the other three tasks pooled, for each of the four
  held-out tasks.
- Verdict: the fixed core "holds across tasks" if C2 passes for all four. C1, core 15 + 0, core 9 + 6, calibration on
  the first half of the same task and the in-trace oracle are reported without a bar.
- Check of the replay: its moving cache at 60 slots per layer against the hit rate the engine logged in the same
  session (reported, no bar).

### Results (2026-12-04)

Capture under the GPU lock, verdict `cross-task-routes` (digest `D0C8C85472AA3ED5`, `llama.dll` `9D0EA2735F46C406`),
804 token records per task, all four replies on topic. Code, story and maths stayed in the English reasoning phase for
all 800 tokens; the German task switched from English reasoning to a German answer about half way. Replay:
`python tools/hybrid-tier/core_cross_task.py --dir build/cross-task/apex` (output in `replay.txt` there).

Replay check: moving cache replayed 80.8 / 81.2 / 72.7 / 82.2% (code, German, maths, story) against 79.6 / 79.7 / 71.7 /
81.0% in the engine log, so 1.0-1.5 points optimistic.

VRAM hit rate on the evaluated task:

| core calibrated on | eval | moving 15 | core 9 + 6 | core 13 + 2 | fixed 15 + 0 |
|---|---|---|---|---|---|
| other three pooled | code | 81.5% | 69.7% | 59.4% | 28.7% |
| other three pooled | German | 81.8% | 74.1% | 63.0% | 23.6% |
| other three pooled | maths | 73.1% | 59.8% | 42.7% | 14.5% |
| other three pooled | story | 82.8% | 71.0% | 56.8% | 26.2% |
| one other task (12 pairs, range) | each | 73-83% | 60-77% | 45-67% | 16-36% |
| first half of the same task | code | 82.0% | 82.5% | 82.3% | 77.2% |
| first half of the same task | German | 83.7% | 80.3% | 76.4% | 67.6% |
| first half of the same task | maths | 73.6% | 74.8% | 74.4% | 70.0% |
| first half of the same task | story | 83.1% | 84.2% | 83.1% | 76.0% |
| oracle (same tokens) | code, German, maths, story | 74-83% | 75-84% | 76-85% | 74-83% |

- **C1 fails: 0 of 12 pairs** within 2 points; core 13 + 2 is 14.5 to 34.3 points below the moving cache.
- **C2 fails: 0 of 4**; 18.8 to 30.3 points below. Verdict: the fixed core does not hold across tasks.
- In misses (experts computed on the CPU per token, of 320 uses), C2 rows: 118-183 against 55-86, 2.0 to 2.5 times
  as many.
- Why: the hot set belongs to the task. The 2,438 most used experts of two tasks share only 17-51%. As a fully fixed
  set, 15 GB chosen from the other three tasks hits 24-29% on code, German and story, little above a random set
  (23-25%), and 15% on maths, below random; chosen from the task itself it hits 73-82%. A per-layer core instead of
  the global one changes nothing (13 + 2: -18.9 to -30.1).
- Within one task a core learned from its first half matches the moving cache (13 + 2: 0.0 to +0.8) in the three tasks
  that kept one phase, and loses 7.3 points where the second half changed language and phase (German).
- No SSD reads in any core row, by construction (RAM holds everything outside the core).

Limits: one model (Apex, a Qwen3.6-35B derivative) standing in for the theoretical one by shares; four short tasks of
800 tokens, one seed; decode tokens only (prompt batches are not in the routing dump); a 400-token calibration half is
short; hit rate only, no speed.

## Swapping alone on the four tasks (2026-12-04)

Owner asked how swapping itself fares. Host replay of the same traces, no rule written beforehand (descriptive):
`python tools/hybrid-tier/swap_vs_today.py --dir build/cross-task/apex` (output in `swap_vs_today.txt` there). Swapping
and today's design have the same GPU cache, so the same hit rate and the same CPU misses; they differ only in what the
RAM tier holds. Each stream is replayed twice, the second lap counted. Shares of the 63 GB model, 15 GB VRAM, B = 16.

| stream | GPU hit, both | CPU experts/token, both | SSD reads/token today: RAM 48 / 50 / 55 GB | SSD reads, swap |
|---|---|---|---|---|
| code | 80.8% | 61 | 0 / 0 / 0 | 0 |
| German | 79.8% | 65 | 2.02 / 0.02 / 0 | 0 |
| maths | 73.0% | 86 | 3.45 / 2.32 / 0 | 0 |
| story | 81.7% | 58 | 0 / 0 / 0 | 0 |
| session of all four | 77.6% | 72 | 3.36 / 2.76 / 1.45 | 0 |

- The session uses 10,051 of 10,240 experts; a short single task uses few enough to fit in RAM, so today's design
  reads nothing there and swapping has nothing to save.
- Price of swapping: 16 copy-backs per token, here 98 MB each way (6.15 MB per expert). The engine test measured
  +0.87 ms per token at 33 MiB and +1.25 ms at 68 MiB (mode 5, the second inconclusive); extrapolated about 1.5 ms.
- What it saves, by arithmetic only: one read of 6.15 MB at the 2.9 GB/s this machine's SSD gave the bank reader is
  about 2.1 ms, so the session's 1.45-3.36 reads are about 3-7 ms per token. Break-even near 0.7 reads per token.
  The real added wait could be smaller (reads beside other work) or larger (page faults on a mapping are slower).
- Not covered: strict LRU instead of the OS file cache; a replayed lap repeats the same tokens; the copy-back probe
  threw the data away, while a real swap needs a RAM pool that the engine owns (it cannot write into the file
  mapping) of about 48 GB (44.7 GiB), at or above the ~44 GiB that could be page-locked on this machine.

## Swap copy strategies (2026-12-04)

Owner asked which way of ordering the up and down copies was assumed, and to look at the others (for example pair by
pair with one free slot on each side, against free slots for the whole batch). Used so far: the standalone probe gave
every one of the 16 swaps of a batch its own free slot on both sides; the engine probe had no free VRAM slot (mode 4:
all downs, wait, all ups) or imitated free slots for the whole batch (mode 5). Pair by pair was not tested.

Rule, written before the first run of `swap-overlap-bench --strategy 1` (16 swaps per batch; 2.16, 6.29 and 8.60 MB):
- `quiet`: only the copies. A strategy is near the best if its batch ends within 1.2 x the batch with free slots for
  all 16 swaps.
- `engine-like`: the first copies are queued, then a compute backlog of about 15 ms and a 1 MiB device-to-host copy
  behind it (the decode step and its logits copy); what the host drives itself is submitted after that. Usable if the
  batch ends within 1.2 x the free-slots batch of the same setting and the logits copy ends at most 0.1 ms later than
  with no swap copies.
- Every strategy is first run once into fresh buffers and both destinations (the new expert on the card, the victim in
  host memory) are verified byte for byte, so a wrong ordering fails.
- Added after the second run (the first had an unusable start marker; byte checks passed in both): in `engine-like`
  with kernels and logits copy handed to the driver in one piece, the compute backlog did not start until the swap
  copies were done, which the engine test did not show (mode 5: graph span +0.32 ms for 2.9 ms of copies). Setting
  `engine-like B` submits the kernels before the logits copy is queued; the same rule applies to it. "Ends later" is
  the absolute end of the logits copy.

### Results (2026-12-04)

Probe under the GPU lock, verdicts `swap-strategy3` and `swap-strategy4` (GPU clean before and after, mains power), logs
`build/swap-overlap/strategy3.log` and `strategy4.log`. Every case passed the byte check. Batch of 16 swaps in ms
(2.16 / 6.29 / 8.60 MB), from `strategy4`; in brackets the ratio to free slots for all. `strategy3` agrees within 2% in
the quiet setting. "Host" = the host waits and then submits; "stream" = `cudaStreamWaitEvent` between the streams.

| strategy | free card slots | quiet | engine-like B |
|---|---|---|---|
| free slots for all, queued at once | 16 | 3.04 / 8.11 / 10.92 (1.00) | 3.08 / 8.18 / 11.00 (1.00) |
| pairs: 1 free slot a side, host | 1 | 4.29 / 9.44 / 12.27 (1.41 / 1.16 / 1.12) | 19.8 / 24.9 / 27.7 (6.4 / 3.0 / 2.5) |
| 2 free slots a side, host | 2 | 3.70 / 8.70 / 11.56 (1.22 / 1.07 / 1.06) | 19.2 / 24.3 / 27.1 (6.2 / 3.0 / 2.5) |
| 4 free slots a side, host | 4 | 3.33 / 8.42 / 11.23 (1.09 / 1.04 / 1.03) | 18.8 / 23.9 / 27.0 (6.1 / 2.9 / 2.5) |
| 8 free slots a side, host | 8 | 3.18 / 8.25 / 11.11 (1.04 / 1.02 / 1.02) | 18.6 / 23.8 / 26.8 (6.0 / 2.9 / 2.4) |
| pairs, stream | 1 | 5.83 / 15.15 / 20.35 (1.9) | 5.90 / 15.28 / 20.54 (1.9) |
| 2 to 8 free slots a side, stream | 2-8 | 5.1-5.3 / 14.3-14.7 / 19.5-20.0 (1.7-1.8) | the same within 2% |
| up after its own down, host | 0 | 3.82 / 9.40 / 12.34 (1.26 / 1.16 / 1.13) | 3.91 / 9.56 / 12.50 (1.27 / 1.17 / 1.14) |
| up after its own down, stream | 0 | 5.05 / 14.28 / 19.45 (1.7-1.8) | 5.12 / 14.29 / 19.45 (1.7-1.8) |
| all downs, host waits, all ups | 0 | 5.04 / 14.27 / 19.42 (1.7-1.8) | 5.06 / 14.28 / 19.40 (1.6-1.8) |
| one stream: down, up, down, up | 0 | 6.63 / 16.03 / 21.15 (1.9-2.2) | 6.72 / 16.06 / 21.34 (1.9-2.2) |

- Quiet rule (within 1.2 x at all three sizes): met by free slots for all and by 4 or 8 free slots a side with host
  waits. Pairs, 2 slots and own-down (all with host waits) meet it at 6.29 and 8.60 MB, not at 2.16 MB. Every variant
  with stream waits, all-downs-then-ups and the single stream miss it.
- Engine-like batch rule: with host-driven groups only the first group runs beside the compute work. The later down
  copies are submitted after the logits copy and wait for it, so the batch ends after the compute (2.4 to 6.4 x).
  Own-down with host waits stays at 1.14-1.27 x, because all downs are queued first and the later submissions are
  ups only.
- Engine-like logits clause (ends at most 0.1 ms later than with no swap): **no strategy passes**, so by the rule none
  is "usable". Copies queued before the compute work delayed it by about their own length (free slots for all: +3.1 /
  +8.2 / +11.0 ms; pairs with host waits, whose first pair alone is queued early: +0.36 / +0.68 / +0.86 ms). Setting B
  did not remove this. The engine did not show it (mode 5: graph span +0.32 ms for 2.9 ms of copies), so this part of
  the probe does not reproduce the engine; cause not found.

Where the free card slots would have to be (host replay, no rule, `tools/hybrid-tier/swap_layer_spread.py` on the four
Apex traces, B = 16, output `build/cross-task/apex/swap_layer_spread.txt` and `swap_spare_cost.txt`): the cache keeps
its slots per layer. A token's 16 swaps fall into 13.5 layers on average; the most in one layer is 2 (median), 4 (99%),
6 (max).

| free slots in every layer | slots, memory | swaps in the first round | rounds per token, mean (99%) | more CPU misses |
|---|---|---|---|---|
| 1 | 40, 246 MB | 84% | 2.23 (4) | +1.6 to +2.2% |
| 2 | 80, 492 MB | 98% | 1.24 (2) | +3.1 to +4.6% |
| 4 | 160, 984 MB | 100% | 1.00 (1) | +6.1 to +9.2% |

Reading:
- Free slots for the whole batch, queued at once, is the fastest and needs no ordering. On the card it costs cache
  slots in every layer. On the host side a spare batch is about 100 MB beside a RAM tier of tens of GB.
- Pair by pair (or small groups) works near the best only when nothing else is queued, and only with host waits. In the
  engine's order its later downs wait behind the logits copy.
- With no free card slot, queue all downs before the graph and let the copy thread submit each up when its own down is
  done: 1.13-1.27 x the free-slots batch, no cache capacity lost (the victim's slot is unused for that token anyway).
  The engine's mode 4 was the slower all-downs-then-ups. Not tested in the engine.
- The strategy moves little in the engine: mode 4 (ordered) cost 11.0% and mode 5 (no waits, like free slots for all)
  9.4% at B = 16. The rest comes with moving the bytes at all.
- Not tested: ups into a card staging buffer, then a card-to-card copy into the slot; copying likely victims down
  early (the weights never change, so an early copy stays valid); the batch copy call (the CUDA 13.2 header gives no
  order inside a batch, so a dependent pair cannot go into one).
- Web search (result summaries only, papers not read in full): the usual advice is separate streams and pinned memory
  ([NVIDIA blog](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/),
  [programming guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html),
  [forum](https://forums.developer.nvidia.com/t/cudamemcpyasync-h2d-and-d2h-overlap/13448),
  [arXiv 1802.08557](https://arxiv.org/pdf/1802.08557)); KV-cache swap work uses full-duplex swaps with early copy-out
  ([SuperInfer](https://arxiv.org/html/2601.20309v1)) or large card staging buffers
  ([DirectKV](https://www.usenix.org/system/files/osdi26-luo.pdf)). No source found on pair-wise swapping through spare
  slots under the Windows driver.

## Recommendation

Discard a core fixed at load time: it is only good for the task it was learned from.

Swapping depends on whether the model fits RAM without it. If it fits (Apex): discard, it costs 9-11% decode time and
saves nothing. If it does not fit (the theoretical 70 GB model): keep experimenting. On paper it saves more SSD time
than its copies cost in a mixed session, and nothing in a short single task. This replaces the earlier "neither is
cheap": that judged swapping on a model where it cannot gain. Before building the RAM pool, measure on a real model
above RAM size what today's design actually reads from SSD per token and how long the CPU miss leg waits for it.
The local `Laguna-S-2.1-UD-Q4_K_S` (68.6 GB of files, 64.3 GB of expert banks) is such a model; nothing was run on it
for this.

If a swap is ever built: a spare batch of slots in RAM, none on the card; all downs queued before the graph, each up
released by the copy thread after its own down. No ordering by stream waits, no pair-by-pair.

Built and measured the same day ([expert-swap-plan.md](expert-swap-plan.md)): the bytes are exact, it reads less than the RAM
pool without it, and it does not pay.
