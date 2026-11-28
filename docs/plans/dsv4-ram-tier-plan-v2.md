# DeepSeek V4.1 decode: fewer SSD reads through the RAM expert tier (exclusive tier re-assessed)

Status: **PROPOSED** (owner asked "Plan it" on 2026-11-27). Nothing is approved and no engine file is edited.
Supersedes nothing: it re-assesses the exclusive tier of `dsv4-exclusive-expert-tiers-plan.md` (sections 4, 7, 11.1)
on today's model file and data.

## 1. Verdict first

Do **not** build the exclusive RAM tier now. On today's replay it needs a tier of about **43 GiB**
(3,700 experts) to read **15% fewer** experts from the SSD, and about **37 GiB** just to break even with what
the OS file cache already gives. This machine has 61.7 GiB of RAM, the page-lock ceiling was 44 GiB when quiet
and about 23 GiB under load (plan 11.1), and the server already commits about 33 GiB of private memory.
This confirms the 2026-11-23 review verdict, now on the larger Q2_K_XL file.

The cheaper lever the data points to: **stop holding the prefill read-ahead ring during decode**, so the OS
file cache gets that memory back. Test the premise first (T-RT-1), then build (T-RT-2).

## 2. Facts (measured unless marked)

| Fact | Source |
|---|---|
| `UD-Q2_K_XL`: 178.0 GiB of routed experts, 15,360 experts (40 layers x 384), about 11.9 MiB each; 61.7 GiB RAM | server log |
| Decode 200 tokens, B 16: 2.58-3.02 tok/s; VRAM hit 43.6-43.9%; SSD reads 0.45-0.55 GB per decode token (about 41 experts); about 135 VRAM misses per token | `build/dsv4-probe/promo/`, `dsv4-promotion-budget-ab.md` |
| During decode the OS repurposes about 330k standby pages/s (about 1.35 GB/s) and the disk reads about 1.4 GB/s | `promo/*.perf.csv` |
| One 321-token decode touches 7,904 distinct experts (92 GiB) | replay of `s1-a1.route.bin` |
| Prefill read-ahead ring: 2 x 5,164 MiB pinned (default 2, whatever the slot count), allocated when the pass is enabled and kept for the life of the process | pasted server log; `llama-lm-prefill.cpp` (`LLAMA_LM_BANK_RING`, `start_ring`) |
| Slot staging buffers exist only when the ring is 0, and then also stay between passes | `llama-lm-prefill.cpp` init call (`bank_reader_on && bank_ring == 0`); `llama-layer-streaming.cpp` `lm_release_slots` |
| Server private bytes during the run: median 33.0 GiB (composition not known) | `promo/pb-a1.perf.csv` |
| A swap VRAM <-> pinned RAM costs the sum of both directions (0.6 + 0.6 ms per expert); a pinned allocation of 8-9 GiB takes 1.2 s with free memory, 2.2-11 s once the file cache fills the RAM | plan E1, 12.6-12.10 |

## 3. Replay: today against exclusive (`tools/hybrid-tier/tier_replay_v41.py`)

Trace: `s1-a1.route.bin` (321 decode tokens, one prompt). VRAM tier: the engine's pair policy, 19 slots per layer,
B 16. RAM tier: LRU. **Inclusive** = today's file cache. **Exclusive** = RAM holds only experts not in VRAM, and
an evicted VRAM expert is copied down into RAM.

| RAM experts | GiB | Inclusive SSD reads/token | Exclusive | Exclusive / inclusive |
|---|---|---|---|---|
| 1,930 | 22.4 | 63.3 | 57.0 | 0.90 |
| 2,520 | 29.3 | 54.7 | 47.6 | 0.87 |
| 3,200 | 37.2 | 47.5 | 40.4 | 0.85 |
| **3,700** | **43.0** | **41.3** | 35.1 | 0.85 |
| 4,500 | 52.3 | 34.5 | 30.0 | 0.87 |

- **Calibration:** inclusive at 3,700 experts gives 41.3 reads per token; the server measured about 41. So today's
  file cache behaves like about 3,700 experts.
- Against **today** (41.3): exclusive at 22 GiB reads 1.38x more, at 29 GiB 1.15x more, at 37 GiB 0.98x, at
  43 GiB 0.85x, at 52 GiB 0.73x.
- Each exclusive token also copies 16 experts down (about 10 ms per token, about 3%).
- More VRAM slots help little: 19 -> 30 at the same RAM takes inclusive from 41.3 to 39.0.
- +10 GiB of file cache (3,700 -> 4,500) takes inclusive from 41.3 to 34.5 (**-16%**); +5 GiB about -9%
  (interpolated).

Limits: one trace, LRU instead of the Windows standby policy, no trims modelled, decode only.

## 4. Acceptance contract (written before any run of a criterion)

- **Goal:** fewer SSD reads per decode token with the owner's server command, without a longer request.
- **Claims allowed:** SSD read bytes per decode token, decode tok/s, prompt pass time and request wall, for this
  machine, this model file, this command, the prompt shape used. Nothing about quality, other models or machines.
- **Measures:** SSD bytes = PhysicalDisk Disk Read Bytes/sec summed over each request's decode window; window and
  tok/s from the server's timings (`tools/dsv4-probe/server_needle.py --perf`). Request wall from the harness.
- **Noise:** decode speed moves 3-7% between sessions. SSD bytes per decode token repeated within 1-3% between the
  two arms of each setting in the B comparison, so one A/B pair is enough when the SSD ratio is outside 0.93-0.97;
  inside that band a reversed pair is added (the owner does not want four arms by default).
- Every arm needs: pass taken (no decline), tokens generated, GPU clean before and after, mains power.
  `--long` runs do not grade the answer (the harness marks `needle` true by construction); the output text is only
  read by eye.

## 5. Tasks

### T-RT-0 Replay (done)
Status: done 2026-11-27. Commit: with the study documents on this branch (2026-11-28). Evidence: section 3.

### T-RT-1 Premise probe: ring 2 against ring 1 (no code)
- Status: **closed without a verdict** (2026-11-27). Dependencies: none. Commit: (blank).
- Result: the owner said the ring-1 arm was not needed; it had already run about 8 minutes and the agent stopped it
  during its second request. Only **request 1** exists for both arms (same prompt, 600 decode tokens), so the
  pre-registered two-request R cannot be computed. Indicative figures, one request per arm
  (`build/dsv4-probe/ring/rg-a1`, `rg-b1`):

  | | ring 2 | ring 1 | ratio |
  |---|---|---|---|
  | SSD bytes per decode token | 0.498 GB | 0.435 GB | 0.87 |
  | decode | 2.89 tok/s | 3.25 tok/s | 1.12 |
  | prompt pass | 74.6 s | 87.0 s | 1.17 |
  | request wall | 282.1 s | 271.5 s | 0.96 |
  | private memory in decode | 34.1 GiB | 29.0 GiB | -5.1 GiB |

  The replay had predicted about 0.91 for the reads and the pass cost was predicted at up to about +19%. The private
  memory fell by one ring buffer (5,164 MiB). Derived from this one request: ring 1 pays back its longer pass after
  about 320 decoded tokens. Ring 2 alone, both requests: 0.469 GB per token, 2.96 tok/s.
  The ring-2 arm passed the ring check (2 x 5,164 MiB), no declined pass, mains power.
- Fixed before the run: R = (SSD bytes summed over the decode windows of requests 1 and 2, divided by the tokens
  decoded in them) of arm B over the same of arm A; window bytes = mean `Disk Read Bytes/sec` times decode time.
  Arms `rg-a1` (ring 2) then `rg-b1` (ring 1).
- Goal: show that freeing about 5 GiB of pinned memory lowers SSD reads per decode token about as the replay says.
- Scope: `LLAMA_LM_BANK_RING=1` against the default 2. Same command as the B comparison, plus `-lv 4` (the ring line
  is an INFO line). 10k-token prompts, **600** decode tokens, 2 requests per arm, arms A then B.
- Non-goals: no speed claim for short decodes. Expected (derived, not measured): with one buffer the pass reads and
  copies one after the other, up to about +19% pass time (about +14 s at 10k), which can outweigh the decode gain.
- Failure contract: an arm with a declined pass or a missing ring line of the expected size is void; rerun once, then
  stop.
- Steps: copy `build/dsv4-probe/promo/run-chain.ps1` to `build/dsv4-probe/ring/run-chain.ps1` (the env variable and
  600 tokens are the only changes); save the decode-window counter analysis as `tools/dsv4-probe/decode_io.py`;
  run the chain under `tools/with-gpu-lock.ps1`.
- Acceptance (primary R = SSD bytes per decode token, B / A; the replay predicts about 0.91): premise **holds** if
  R <= 0.93; **fails** if R >= 0.97; between them add the reversed pair and hold only if the mean R <= 0.93.
- Secondary: decode tok/s, pass time, available MB, private bytes.
- Validation: `powershell -NoProfile -File build\dsv4-probe\ring\run-chain.ps1` (exit 0 for both arms), then
  `python tools\dsv4-probe\decode_io.py build\dsv4-probe\ring\rg-a1 build\dsv4-probe\ring\rg-b1`.
- State updates: results here and in `docs/currentstate.md`.
- Escalation: if the premise fails, stop; do not build T-RT-2; account memory first (T-RT-3).

### T-RT-2 Release the ring between passes (code, opt-in)
- Status: built and measured, **owner acceptance open** (2026-11-27). Dependencies: the T-RT-1 dependency was
  replaced by the owner's instruction (see below). Commit: `5e2d1811` (also holds the host-slab release).
- Goal: the full ~10 GiB goes back to the file cache during decode with no slower pass.
- Scope: opt-in `LLAMA_LM_RING_RELEASE=1` (default off): free the ring buffers when a pass ends, allocate them again
  before the next one (the reader thread stops and starts with them). Files: `llama-lm-prefill.cpp` only if possible.
- Non-goals: no exclusive tier; no change to routing or arithmetic; flag off = today's binary behaviour.
- Failure contract: if the pinned allocation of both buffers fails, fail the request loudly. Never one buffer
  (owner, 2026-11-27: do not use ring 1) and never silently the ordinary path (about 27x slower). Log the
  allocation time of every pass.
- Steps: host test for the release / re-allocate sequence with an injected allocation failure; clean CUDA build to a
  side copy; semantic check (needle) flag on and off; then the A/B pair at 600 tokens.
- **Change before the first run (2026-11-27, agent):** the host test is replaced by a fault-injection arm on the real
  server (`LLAMA_LM_RING_FAIL_ALLOC=2`: the second re-allocation, in the third request, fails). Reason: the ring
  lives inside `llama-lm-prefill.cpp` and allocates CUDA pinned memory, so a host test would need a refactor larger
  than the change. Expected: that request fails with a server error, the server stays up, the next request answers.
  The existing host test suite still runs. Tool: `tools/dsv4-probe/ring_check.py`, chain
  `build/dsv4-probe/ring2/run-check.ps1`. Binary: side copy `build/dsv4-probe/bin-ring` of the worktree build
  `build/llama-cuda123` (CUDA 12.3, `LLAMA_USE_PREBUILT_UI=OFF`).
- Status: in-progress (owner: "Build it"). The owner's earlier instruction to continue experimenting replaces the
  dependency on a T-RT-1 verdict.
- **Checks, 2026-11-27 (passed):** flag off, 2 of 2 needle answers; flag on with `LLAMA_LM_RING_FAIL_ALLOC=2`,
  3 of 3 needle answers and the third request refused with HTTP 500 while the server stayed up; no batch took the
  ordinary path. Observed: freeing 10,328 MiB took 0.81-1.14 s, allocating it again 1.47-1.55 s (a first attempt
  failed at start because this tree has no `--hybrid-moe-lean-stall-ms` flag; replaced by
  `LLAMA_MOE_HYBRID_LEAN_STALL_US=0`, a log threshold).
- **Fixed before the speed pair:** arm order is flag **on first** (`rr-b1`), then off (`rr-a1`), so any warm file
  cache left by the first arm can only favour flag off. R = SSD bytes per decode token, on / off, over the decode
  windows of both requests; request wall = sum of both requests; "pass plus re-lock" = mean server prompt time per
  request (the free and the allocation happen inside it), on minus off, must be <= 3 s.
- Acceptance: SSD bytes per decode token <= 0.90 x flag off; request wall <= 0.97 x at 600 tokens; re-allocation
  plus pass time <= pass time of flag off + 3 s; a graded needle run (without `--long`) passes flag on and off; host
  ctest suite passes.
- Expected (derived, assumes decode time follows SSD reads, so an upper bound): -16% reads saves about 0.06 s per
  token, so an allocation of 1.2-11 s pays back after about 20-190 decode tokens.
- Escalation: re-allocation above 5 s on two passes (the stash lesson, plan 12.6-12.10): stop and report; consider
  keeping the ring pinned and using it as a decode-time expert tier instead (new task, needs its own plan).

#### T-RT-2 results (2026-11-27; evidence `build/dsv4-probe/ring2/`, not committed)

Every criterion is met. Acceptance is the owner's call.

- Speed pair, same binary, arm order on then off, 2 requests each, 10k-token prompts, 600 decode tokens, mains,
  GPU clean, no declined pass:

  | | off (`rr-a1`) | on (`rr-b1`) | on / off | bar |
  |---|---|---|---|---|
  | SSD bytes per decode token | 0.470 GB | 0.392 GB | **0.835** | <= 0.90 |
  | decode | 2.99 tok/s | 3.21 tok/s | 1.07 | (reported) |
  | request wall, both requests | 547.8 s | 524.2 s | **0.957** | <= 0.97 |
  | mean prompt time per request | 73.7 s | 75.6 s | **+1.9 s** | <= +3 s |
  | private memory in decode | 34.1 GiB | 24.0 GiB | -10.1 GiB | (reported) |

  Per request the prompt time rose 1.1 s and 2.7 s. Freeing took 0.81-1.18 s, allocating again 1.31-1.55 s
  (escalation bar 5 s not reached). Working-set trims: 22 off, 15 on.
- Checks: flag off and on answer the needle; the injected failure refuses only that request (HTTP 500), the server
  stays up and no batch takes the ordinary path. Host-only ctest suite 81/81 on the worktree build.
- Limits: one A/B pair, one prompt shape, one machine and model file. The SSD effect (-16.5%) is far above the
  repeat noise measured in the B comparison (about 2%) and equals the replay's -16% for +10 GiB; the wall and
  decode gains (4% and 7%) are of the size of session-to-session decode noise (3-7%). Derived: the per-request cost
  pays back after roughly 80 decoded tokens. The test binary has no web UI and not the uncommitted RAM-lock flags
  of the sibling worktree. Output text of `--long` runs is not graded.

### T-RT-3 Account the 33 GiB of private memory (measurement only)
- Status: ready. Dependencies: none. Commit: (blank).
- Goal: a table of where the private bytes and the pinned bytes of the running server go.
- Scope: load-only runs under the mutex, sampling private bytes and available memory after load and after one pass,
  changing one option at a time: no `--lm-prefill`; `LLAMA_LM_BANK_RING=1`; `-c 32768`; no `--hybrid-moe`.
- Non-goals: no code, no speed claim.
- Acceptance: at least 80% of the private bytes attributed to named parts, or the unattributed rest stated.
- Validation: the arms' logs and counter files under `build/dsv4-probe/mem/`.
- Escalation: anything above 5 GiB unattributed and not trimmable: report to the owner before proposing a fix.

### T-RT-4 Exclusive RAM tier
- Status: **blocked, not recommended**. Dependencies: all of: T-RT-3 shows a pinned or private tier of >= 43 GiB can
  be held next to the running server with no pagefile growth; the replay gives <= 0.85 x today's reads on at least
  three traces of different prompts; decodes of >= 250 tokens are the common shape.
- If ever unblocked: follow `dsv4-exclusive-expert-tiers-plan.md` T-HX-3 (pinned inclusive tier on
  `llama_expert_pool`, measured against the file cache) and only then T-HX-4 (copy-down), B <= 8; a private tier
  needs the working-set trim off (trims do not relieve private memory).
- Why it does not pay today: section 3.

## 6. Open unknowns

- Experts touched by the whole prompt (not recorded; `route-trace` can, about 25 minutes of GPU for 10k tokens).
- How much of the file cache holds pages of experts that sit in VRAM (the duplication) in steady state.
- Whether the working-set trims add to the page churn.

## 7. Decisions proposed (owner decides)

- D-RT-1: do not build the exclusive tier now. Reversible. Evidence: section 3, plan 11.1.
- D-RT-2: test the ring premise (T-RT-1) before any code. Reversible.
