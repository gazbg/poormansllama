# Combination study: ring release, expert RAM lock, fit target (DeepSeek V4.1 Q2_K_XL)

Owner request 2026-11-27: find better performance by combining `LLAMA_LM_RING_RELEASE=1` (T-RT-2, ring released
between passes) and the expert RAM lock (`--hybrid-moe-ram-lock-mib`), with the fit target (`-fitt`) at 16 or 32 MiB
instead of 1024 (the card is dedicated to the server; no compensation for Windows drivers).

## Question

On the owner's command, which combination of ring release (R), RAM lock (L) and fit target (F) gives the best decode
speed and prompt time, and does any combination fail?

## Contract (written before the first run)

- Binary: `build/dsv4-probe/bin-combo`, a side copy of `build/llama-cuda123/bin/Release` (all DLLs). Contains ring
  release (`llama.dll`, source 2026-11-27 16:06), RAM lock and `-fitt` (`llama-common.dll`, `llama-server-impl.dll`).
  Uncommitted worktree tree.
- Server arguments: the owner's command with `--lm-prefill-slots 1` (the A/B's fix for the declined pass),
  `-fitt F`, `--hybrid-moe-ram-lock-mib L` (0 written explicitly). Trim default unchanged: it is armed by default for
  V4.1, so it is on in every arm.
- Env: `LLAMA_LM_RING_RELEASE=1` when R=1, unset otherwise. `LLAMA_MOE_HYBRID_LOG` per token (hit rates). No trace.
- Driver: `tools/dsv4-probe/server_needle.py --long --distinct --repeat 3 --n-predict 200 --ctx 262144 --perf`, 10k-token
  prompts, mains, under `tools/with-gpu-lock.ps1`. Scripts: `build/dsv4-probe/combo/run-arm.ps1`, `run-chain.ps1`.
- Smoke (not a result): R1 L30398 F16, 2,048 tokens, graded, 1 request, 30 tokens. Checks that the combination starts,
  the ring and lock lines appear, and the needle is answered. The chain stops on a non-zero exit.
- Pass 1 arms, F=16, in this order: `p1-r0-l0` (base), `p1-r1-l8192`, `p1-r0-l8192`, `p1-r1-l0`, `p1-r1-l30398`
  (full cap, stress: ring 10.1 GiB plus lock 30 GiB of pinned or locked memory at once).
- Measured per arm: decode tok/s of requests 2 and 3 (primary); prompt time per request (pass plus ring
  re-allocation); request wall; SSD bytes per decode token (`tools/dsv4-probe/decode_io.py`); expert cache slots per
  layer at start and after each pass (log); ring release timings; ram-lock lines; HTTP 500s; declined passes.
- Fit 16 versus 32 is not in pass 1. Expectation (derived, not measured): 16 MiB is about 0.05 expert slot per layer
  at ~8.6 MB per expert, so F=16 and F=32 should give the same cache. The log's slot count is the check. A pass-2 pair
  (F=32 against F=16 on the best pass-1 combination) is chosen after pass 1 and recorded then.

## Pre-registered rule

- Effect of R: pairs (`r1-l0` against `r0-l0`) and (`r1-l8192` against `r0-l8192`). Effect of L: (`r0-l8192` against
  `r0-l0`) and (`r1-l8192` against `r1-l0`).
- Ratio = arm mean of decode tok/s (requests 2 and 3) on / off.
- Helps: ratio >= 1.05 and each "on" request above the "off" arm's mean. Hurts: ratio <= 0.95 and each "on" request
  below. Otherwise: no measurable effect at this size and length. Session-to-session decode noise on this machine is
  3-7%, so a 5% threshold sits at the noise edge. A single pass cannot separate such effects cleanly; any effect near
  the threshold is reported as unconfirmed.
- SSD bytes per decode token: ratio <= 0.90 counts as material (the T-RT-2 bar).
- Prompt time: "on" minus "off" <= +3 s per request for R (the T-RT-2 bar).
- Failure: an HTTP 500, a declined pass or a failed pinned allocation is reported as a result. The arm is kept, not
  dropped for its speed.
- Scope: this machine, this model file, 10k-token prompts, 200 generated tokens, one slot.
- Decisions made here: slots 1; needle not graded in speed arms (`--long`, decode must run full length; the smoke
  grades it); lock 8192 (the A/B size) and 30398 (the cap, 63,167 MiB installed minus 32 GiB).

## Results

(to be filled after the chain runs; evidence `build/dsv4-probe/combo/`)

### Pass 1 results (chain finished 17:13; smoke PASS: needle `7391-QX` answered, pass taken, no declines)

Decode tok/s of requests 2 and 3 (rule metric); all three requests in brackets. Pass time and prompt time are per request.

| arm | ring | lock MiB | decode r2-3 | decode all 3 | prompt s/request | wall, 3 requests | SSD GB/decode token |
|---|---|---|---|---|---|---|---|
| p1-r0-l0 (base) | off | 0 | 2.78 | 2.64 [2.41, 2.67, 2.89] | 73.4 | 446.3 s | 0.502 |
| p1-r1-l8192 | on | 8192 | 3.64 | 3.39 [2.97, 3.69, 3.59] | 76.1 | 405.0 s | 0.387 |
| p1-r0-l8192 | off | 8192 | 3.03 | 2.85 [2.57, 2.87, 3.18] | 73.3 | 429.6 s | 0.509 |
| p1-r1-l0 | on | 0 | 3.36 | 2.99 [2.46, 3.34, 3.38] | 78.2 | 434.3 s | 0.376 |
| p1-r1-l30398 | on | 30398 | 3.65 | 3.32 [2.82, 3.62, 3.69] | 75.5 | 406.2 s | 0.381 |

Effects by the rule (requests 2 and 3 only; ratio = on / off):

- Ring release at lock 0: decode 3.36 / 2.78 = 1.21 (helps); both on-requests above the off mean. SSD per token
  0.749 x. Prompt +4.8 s per request: fails the +3 s bar. Re-allocation of 10.3 GiB took 3.8-4.5 s.
- Ring release at lock 8192: decode 3.64 / 3.03 = 1.20 (helps). SSD 0.760 x. Prompt +2.8 s: passes the bar.
  Re-allocation 1.3 s.
- RAM lock at ring off: 3.03 / 2.78 = 1.09 (helps, on-requests 2.87 and 3.18 both above 2.78). SSD 1.015 x (no
  reduction).
- RAM lock at ring on: 3.64 / 3.36 = 1.08 (helps). SSD 1.03 x (no reduction).
- Cap 30398 against 8192 at ring on: 3.65 / 3.64 = 1.00 (no effect). The lock never reached 30 GB: it held 7.3-8.2 GB
  at 8192 and 7.9-9.1 GB at the cap. The wanted set (hot experts outside video memory) is about 9 GB for this run,
  so the cap is not binding here.
- Request wall, best combination against base: 405.0 / 446.3 = 0.91 (ring on, lock 8192).

Other observations (single pass, not replicated):
- Fit 16 gives 19 expert slots per layer at start (14 -> 19). The earlier fit 1024 smoke gave 17 (14 -> 17).
  Fit 16 against fit 1024 is about 2 more slots per layer. No timing arm at 1024 was run (the owner asked not to use it).
- Pinned allocation of 10.3 GiB plus a 30 GB lock coexisted: no failed allocation, no HTTP 500, no declined pass.
- The decode trend rises across requests in every arm (file cache warming), so arm order is a confound. Ring-on arms
  (3.36-3.65) all sit above ring-off arms (2.78-3.03), but the arms ran in fixed order.

### Pass 2 decision (recorded before its run)

- Pass 1 is a single run, so the best combination and the base are replicated in reversed order, and F=32 is
  paired with F=16 on the best combination (the pass-2 pair named in the contract). Arms, in order:
  `p2-r1-l8192-f16` (replicate of the best), `p2-r1-l8192-f32` (fit pair), `p2-r0-l0-f16` (replicate of the base,
  last to reverse the pass-1 trend).
- Same rule as pass 1. Pass 1 and pass 2 are pooled for the ring and lock effects only after the replicates agree in
  direction. The F pair is judged on decode and on expert slots per layer (log).
- Script `build/dsv4-probe/combo/run-chain2.ps1`.

### Pass 2 results (chain finished 17:40; all three arms exit 0; no failed allocation, HTTP 500 or declined pass)

| arm | decode r2-3 | decode r1 | prompt s (r1, r2, r3) | wall, 3 req | SSD GB/decode token |
|---|---|---|---|---|---|
| p2-r1-l8192-f16 (best, replicate) | 3.42 | 3.04 | 75.6, 75.3, 75.4 | 408.3 s | 0.417 |
| p2-r1-l8192-f32 (fit pair) | 3.45 | 2.99 | 75.6, 75.4, 75.6 | 408.9 s | 0.406 |
| p2-r0-l0-f16 (base, replicate, last) | 2.59 | 2.69 | 74.5, 72.7, 73.0 | 448.5 s | 0.494 |

- **Best against base, replicated.** Decode r2-3: 3.42 / 2.59 = 1.32 (pass 1: 1.31). Wall: 408.3 / 448.5 = 0.91
  (pass 1: 0.91). Combined SSD per decode token: 0.844 x. Pass time 1.03 x (about +2 s per request).
- **Fit 32 against fit 16 on the best combination: no effect.** Decode 3.45 / 3.42 = 1.01, SSD 0.975 x, wall 1.00 x.
  Both log `expert cache 14 -> 19 slots per layer`: a 16 MiB margin change does not change the cache.
- **Expert cache shrinks 19 -> 14 slots during every pass** (about 2 GB short of device memory), in base and best
  alike, and regrows afterwards. Ring re-allocation 1.28-1.44 s in pass 2 (pass 1 at lock 0 was 3.8-4.5 s, one pair).
- **Not replicated:** the split between ring release and RAM lock. The lock-only and ring-only arms exist only in pass
  1 (ring at lock 8192 1.20x, lock at ring on 1.08x, lock at ring off 1.09x).
- **Not graded:** speed arms use `--long`, so the answer text is not checked. The smoke (pass 1) checked the needle.

### Pooled conclusion (scope: this machine, this model file, 10k-token prompts, 200 generated tokens, slots 1)

- Ring release plus RAM lock 8192 MiB at fit 16 or 32 gives about +31% decode (requests 2-3) and 9% less wall time over
  three requests, replicated in two passes.
- Fit 16 and fit 32 are equivalent here. Fit 16 gives 19 slots per layer (fit 1024 gave 17 in the smoke).
- The RAM lock cap at 30398 MiB adds nothing over 8192 MiB (pass 1, 3.65 against 3.64): the lock settles at about 9 GB.
- Recommended settings for the owner's command, from this data: `LLAMA_LM_RING_RELEASE=1`,
  `--hybrid-moe-ram-lock-mib 8192`, `-fitt 16`.
- Open: the decomposition of ring against lock, the output check in speed arms, and any other model or prompt length.

### Pass 3 decision (recorded before its run)

- Owner: "Yes, run both". Splits the pass-1 effects with replicates: `p3-r1-l0-f16` (ring on, lock 0) and
  `p3-r0-l8192-f16` (ring off, lock 8192), fit 16, same rule and scope as pass 1. Order: ring on / lock 0 first, then
  ring off / lock 8192. Script `build/dsv4-probe/combo/run-chain3.ps1`.
- With these, the 2x2 (ring x lock) at fit 16 has two runs per cell (base and best from passes 1 and 2).

### Pass 3 results (chain finished 18:13; both arms exit 0; no failed allocation, HTTP 500 or declined pass)

| arm | decode r2-3 | decode r1 | prompt s (r1, r2, r3) | wall, 3 req | SSD GB/decode token |
|---|---|---|---|---|---|
| p3-r1-l0-f16 (ring on, lock 0) | 3.31 | 2.90 | 75.2, 75.4, 75.1 | 415.1 s | 0.386 |
| p3-r0-l8192-f16 (ring off, lock 8192) | 3.03 | 2.37 | 75.3, 74.0, 74.0 | 439.2 s | 0.497 |

### 2x2 table, fit 16, all runs (decode tok/s, requests 2-3; cell mean of its runs)

| | lock 0 | lock 8192 | lock effect |
|---|---|---|---|
| ring off | 2.685 (p1 2.78, p2 2.59) | 3.03 (p1 3.03, p3 3.03) | 1.13 |
| ring on | 3.335 (p1 3.36, p3 3.31) | 3.53 (p1 3.64, p2 3.42) | 1.06 |
| ring effect | 1.24 | 1.17 | combined 1.31 |

- Ring release alone: about +24% decode (1.24 at lock 0, 1.17 at lock 8192). SSD per decode token 0.77-0.80 x.
- RAM lock alone: about +13% decode (1.13 at ring off), about +6% with ring on (1.06, within the 6-7% spread of
  replicates in one cell). SSD per token unchanged (0.99-1.03 x): the lock does not reduce disk reads.
- The two effects are sub-additive: 1.24 x 1.13 = 1.40 would be expected if independent; observed 1.31. The lock adds
  less on top of the ring. Read as a hypothesis (both act on the same expert-read stall), not a proven mechanism.
- Wall, three requests, pooled per cell: base 447 s; ring only 425 s (0.95); lock only 434 s (0.97); both 407 s (0.91).
- Pass cost (per request, pooled): ring at lock 0 about +3.4 s, ring at lock 8192 about +2.4 s (passes 1-2 vs base).
  Ring re-allocation 1.3 s at lock 8192 and in pass 3; 3.8-4.5 s at lock 0 in pass 1 only.
- Fit 16 and 32 remain equivalent (pass 2); pass 3 used fit 16 only.
- Still not graded: speed arms use `--long`.

### Conclusion, updated (scope as before)

- Both features help and their gains do not fully add. Ring release is the larger lever (about +17-24%); the RAM lock adds
  about 6-13%, less when the ring is on.
- Best measured: ring release on, lock 8192 MiB, fit 16 (or 32): decode 3.53 vs 2.69 base (1.31x), wall 0.91x.
- Lock size beyond ~9 GB is not used (cap 30398 = 8192 at ring on in pass 1).
- Open: an output check in the speed arms, another model or prompt length, and why the lock helps without fewer disk reads.

### Pass 4 decision (recorded before its run)

- Owner: "If we use a maximum VOC, would it make any difference? Can you try with 16 gigabytes and maximum?" Read as
  the virtual RAM lock (VLOC): 16 GiB (`--hybrid-moe-ram-lock-mib 16384`) and the maximum (30398 MiB, the cap).
  Ring release on, fit 16, same scope and rule as pass 1.
- Arms, in order: `p4-r1-l16384-f16`, `p4-r1-l30398-f16` (replicate of the pass-1 maximum). Script
  `build/dsv4-probe/combo/run-chain4.ps1`.
- Prior evidence: the lock never grew past about 9 GB (pass 1, cap 30398). The question here is whether a larger
  lock size changes anything, and whether the wanted set grows to fill 16 GiB.

### Log check before pass 4 (owner: "Or look in the logs if there's something already tested")

- Logs under `build/dsv4-probe` show RAM lock sizes 8192 and 30398 only (smoke1, pass 1, pass 2-3 arms). No 16384 run
  exists before pass 4.
- Maximum (30398) already tested with ring on: `p1-r1-l30398` decode 3.65 against 3.64 at 8192 (requests 2-3), locked
  7.9-9.1 GB, no change. Its replicate is in pass 4 (`p4-r1-l30398-f16`), run after the 16 GiB arm for a second data point.
- 16 GiB: not tested before (`p4-r1-l16384-f16`, running).

### Pass 4 results (chain finished 18:49; both arms exit 0; no failed allocation, HTTP 500 or declined pass)

| arm | decode r2-3 | decode r1 | prompt s (r1, r2, r3) | wall, 3 req | SSD GB/decode token | locked, observed |
|---|---|---|---|---|---|---|
| p4-r1-l16384-f16 (ring on, lock 16 GiB) | 3.42 | 2.68 | 77.1, 76.7, 77.5 | 422.5 s | 0.423 | 9.1-10.6 GB |
| p4-r1-l30398-f16 (ring on, maximum, replicate) | 3.26 | 2.79 | 76.1, 76.9, 77.6 | 424.4 s | 0.405 | 8.5-10.2 GB |

Ring on, lock 8192 and above, all runs (decode r2-3): 3.64 (p1), 3.42 (p2), 3.42 (p4 16 GiB), 3.65 (p1 maximum),
3.26 (p4 maximum replicate). Mean 3.48. Range 3.26-3.65, so two runs at the identical maximum setting differ by 11%.

- 16 GiB against 8192 and maximum: no difference beyond the run-to-run spread.
- The lock never fills 16 GiB. The wanted set (hot experts outside video memory) is about 9-10 GB for this run.
- Ring re-allocation 1.6-2.2 s at 16 GiB and at maximum (pass 1 at 8192: 1.3 s).
- Settings unchanged: `LLAMA_LM_RING_RELEASE=1`, `--hybrid-moe-ram-lock-mib 8192`, `-fitt 16`. A larger lock adds
  nothing measurable here.

### Pass 5 decision (recorded before its run): can the lock take more RAM, and does it help?

- Owner: "can we make llama use around 55 GB RAM and test?" The lock's cap is installed minus a keep of 32 GiB
  (30398 MiB), so 55 GB is out of reach as is. Two engine knobs were added for this test (default values unchanged):
  `LLAMA_MOE_HYBRID_RAM_LOCK_KEEP_MIB` (the keep, default 32768) and `LLAMA_MOE_HYBRID_RAM_LOCK_MIN_SCORE` (default 0.005),
  plus a score-histogram log line every 30 s (candidates above 0.005 / 0.001 / 0.0002 / 0.00005, outside and inside video
  memory). Binary `build/dsv4-probe/bin-lockwide` (side copy of the rebuilt tree); `bin-combo` stays the control.
- Ceiling: 63166 MiB installed; keep 16384 gives a cap of 46782 MiB; the arms request 46080 MiB (45 GiB), not capped.
  A 55 GB lock would leave about 8 GiB for Windows and the desktop: not run without the owner's OK.
- Arms (ring on, fit 16, same scope): `p5-r1-l46080-keep16g` (default min score) and `p5-r1-l46080-keep16g-min0002`
  (min score 0.0002, which admits more candidates). Script `build/dsv4-probe/combo/run-chain5.ps1`, arm script `run-arm2.ps1`.
- Measured: requests 2-3 decode, locked MiB, the histogram lines, pinned-allocation results of the ring (lock + ring
  together is the ceiling test), HTTP 500s and declined passes. A failure is a result.

### Pass 6 decision (recorded before its run): 50 GiB lock

- Owner: "Try then 50gb": after pass 5, one arm at 50 GiB (51200 MiB), ring on, fit 16, default min score.
  Keep 11264 MiB (11 GiB) so the cap admits it: 63166 - 11264 = 51902 MiB. About 11 GiB stays for Windows and the desktop.
  Script `build/dsv4-probe/combo/run-chain6.ps1` waits for `CHAIN5 DONE` in `progress.log`, then runs `p6-r1-l51200-keep11g`.
- The 55 GB ask is not run; 50 GiB is the ceiling the owner named.

### Pass 5 results (chain finished 19:23; both arms exit 0; ring re-allocation succeeded beside the 45 GiB lock; no HTTP 500, no declined pass)

| arm | decode r2-3 | decode r1 | prompt s (r1, r2, r3) | wall, 3 req | locked observed | histogram at end, outside VRAM |
|---|---|---|---|---|---|---|
| p5-r1-l46080-keep16g (min score 0.005) | 3.42 | 3.01 | 75.8, 75.4, 76.4 | 410.4 s | 8.4-9.5 GB | >=0.005: 5051-5155 experts; >=0.001: 6399-6883 |
| p5-r1-l46080-keep16g-min0002 (min score 0.0002) | 3.49 | 2.94 | 75.6, 75.3, 78.5 | 411.7 s | 9.9-12.2 GB | >=0.0002: 7427-7702 experts |

- A 45 GiB lock (cap 46080 MiB, not binding) holds about 8-12 GB. Lowering the min score admits more experts but the
  held set only rises to about 12 GB at peak.
- The histogram shows about 5,000 experts outside video memory above 0.005. Candidates are plentiful. The held set is
  limited by the add rate (at most 1 GiB per 5 s update) and by drops of 2-9 GB per 30 s window. The cause of the
  drops is not yet isolated: score flicker around the threshold, or experts entering the VRAM cache, which excludes them.
- Decode is unchanged within noise (3.42 and 3.49 against 3.42 at 16 GiB and 3.53 at 8192).
- The earlier statement that the lock is limited by the hot-set size is withdrawn: candidates are plentiful.

### Pass 6 result: 50 GiB lock failed at load (`p6-r1-l51200-keep11g`, exit 2, 19:25)

- Lock 51200 MiB, keep 11264 MiB, ring on, fit 16. Ring release logged on; the server then died during load:
  `CUDA error: out of memory` in `ggml_backend_cuda_synchronize`, exit 3221226505 (0xC0000409). No request was sent.
- The 45 GiB arms with the same flags except lock and keep passed. Lock plus ring pinned total at 50 GiB was about
  61.5 GB; at 45 GiB about 56.4 GB. The failure sits between those totals. Not confirmed: the ring's pinned allocation
  and the lock were both live at the crash; which one ran out is not isolated.
- No leftover server process and GPU idle at the time (0 MiB used). Free RAM 39.4 GB before the arm.
- Retry `p6b-r1-l51200-keep11g` with the same flags, run to check reproducibility (background).

### Pass 6 retry (`p6b-r1-l51200-keep11g`): same failure

- Same flags as pass 6. Exit after load: `CUDA error: out of memory` in `ggml_backend_cuda_synchronize`, after the ring
  release line. The failure reproduces. The 50 GiB lock with the ring on cannot start on this machine.

### Pass 6c decision: which side of the total fails? (50 GiB lock, ring OFF)

- One variable changed: `LLAMA_LM_RING_RELEASE` unset. Same lock 51200, keep 11264, fit 16.
- If it passes, the ring's pinned buffers plus the lock are the constraint. If it fails the same way, the lock alone
  (or something else at load) is the constraint. Arm `p6c-r0-l51200-keep11g`, run in the background.

### Pass 6c result: 50 GiB lock with ring OFF also fails at load (`p6c-r0-l51200-keep11g`, 19:29)

- Same CUDA out-of-memory in `ggml_backend_cuda_synchronize` during load, right after `ram-lock: on, up to 51200 MiB`.
  No ring line was logged. The ring is not the cause.
- So the 50 GiB lock alone prevents the server from starting here. The 45 GiB lock (46080 MiB) with the ring on passed
  (pass 5). The start-up failure is inside the load, after the lock is set up (`llama_page_lock_os_reserve` raises the
  process's minimum working set; the CUDA driver's host allocations then run out). Not isolated further.
- Practical ceiling on this machine: between 46 and 50 GiB. Recorded: 45 GiB passes, 50 GiB fails twice.
- The earlier note that ring plus lock together caused the failure is withdrawn: ring off fails the same way.

### Pass 7 decision (recorded before its run, 2026-11-28): everything on against everything off, long prompt

- Owner: "Can you test with all". Question: with all memory features together, what changes at a long prompt, where the
  host-slab release also acts (it does nothing at 16,384 tokens or fewer)? Never run together before.
- Arm ON: `LLAMA_LM_RING_RELEASE=1`, host-slab release on (default), `--hybrid-moe-ram-lock-mib 8192`, `-fitt 16`.
- Arm OFF: ring release unset, `LLAMA_LM_HOST_SLAB_RELEASE=0` (first run of this opt-out), lock `0`, `-fitt 16`
  (the owner's fit setting, so it is not a variable). Promotion budget and working-set trim at their defaults in both.
- Binary `build/dsv4-probe/bin-hsrel` (`llama.dll` `90A12CF9D24266B0`, the code of `c6dfb3f1` and `5e2d1811`). Other
  server arguments as in pass 1. Script `build/dsv4-probe/combo/run-all.ps1`, one fresh server per arm.
- Smoke first (not a speed result): ON, 20,000 tokens, 2 requests, needle graded. It must show the pass taken in both
  requests, the needle answered, the ring and lock lines, and the host slab gone between requests.
- Long arms: 130,000-token target (two distinct prompts of that length is the most the source documents hold),
  2 requests, 200 generated tokens, `-c 262144`, `--long` (answers not graded). Order ON then OFF: a file cache left
  warm would favour the second arm, so the order does not flatter ON.
- Primary: decode tok/s of request 2 (the lock is full and the cache warm). Also reported: request 1, prompt pass time,
  request wall, disk bytes per decode token, private memory and cached memory in decode, video-memory hit rate.
- Rule (one run per arm): ON / OFF of 1.10 or more = gain, 0.90 or less = loss, in between = not resolved (session
  noise here is 3-7%). Nothing from one pair is called established.
- Failure (declined pass, failed pinned or device allocation, HTTP error) is a result and the arm is kept. A declined
  pass seen in the log stops that arm at once.

### Pass 7 results (2026-11-28; smoke and both arms exit 0, provenance PASS, GPU clean; no declined pass, no failed allocation, no HTTP error)

Smoke (all-smoke, ON, 20,851 and 20,818 tokens): both passes taken, needle answered in both, ring released and
allocated again, lock on, private memory 25.4-25.8 GB in decode (host slab gone).

Long arms (`all-on`, then `all-off`; the same two prompts; 200 generated tokens each; one run per arm):

| | OFF req 1 | ON req 1 | OFF req 2 | ON req 2 |
|---|---|---|---|---|
| prompt tokens | 127,608 | 127,608 | 139,890 | 139,890 |
| decode tok/s | 2.14 | 2.75 | 2.01 | 2.44 |
| prompt pass time, s | 609.3 | 539.5 | 627.5 | 630.5 |
| request wall, s | 702.4 | 612.0 | 726.9 | 712.3 |
| private memory in decode, MiB | 47,191 | 25,591 | 47,688 | 25,791 |
| cached file memory in decode, MiB | 33,549 | 54,038 | 33,073 | 54,796 |
| disk GB per decode token | 0.671 | 0.484 | 0.609 | 0.393 |
| experts per token from disk, at most (of 240) | 54 | 39 | 49 | 32 |
| experts per token from video memory | 105.8 | 108.3 | 119.4 | 119.4 |

- **Primary (request 2): ON / OFF decode = 1.21, a gain by the rule** (request 1: 1.29). One run per arm, so not
  established. Disk bytes per decode token 0.65x (0.72x in request 1). Video-memory hits unchanged.
- Cached memory holds at most about 4,600 experts ON against 2,800 OFF (of 15,360); upper bounds, other file pages are
  in the same cache.
- Prompt time, request 2: +3.0 s (0.5%) with everything on. The log shows 2.4-2.8 s to release a large pass's buffers
  against 0.1 s when they are kept; allocating them again cost nothing visible (acquire plus ring re-allocation 4.1 s
  against acquire 4.2 s OFF). At 88 ms saved per decoded token this pays back after about 35 tokens.
- **Not explained:** request 1's pass took 534.7 s ON against 606.6 s OFF (compute sum 449 against 521 s) although no
  feature releases or locks anything before a first pass ends (the lock does raise the process's minimum working set at
  start). The second request's first sweep matched (543.8 against 544.5 s). Request 1 figures are therefore secondary.
- The opt-out `LLAMA_LM_HOST_SLAB_RELEASE=0` works: in request 1 OFF held 47,191 MiB private in decode; ON's 25,591
  plus the ring (10,328) plus host slab and carries (11,520) gives 47,439 MiB, 248 MiB more.
- Lowest available memory in the run: 205 MiB OFF, 747 MiB ON. Working-set trims logged: 11 OFF, 6 ON.
- Answers are not graded (`--long`); the texts differ between arms (from character 414 and 239), both read as coherent
  summaries. The features were not separated at this length. Evidence `build/dsv4-probe/combo/all-*`.
