# Promotion budget B on/off comparison (DeepSeek V4.1 Q2_K_XL): B = 16 against B = 64

Owner request of 2026-11-27 ("Yes, test it"). Rules below were written BEFORE the first model run.

## Question

Does `LLAMA_MOE_HYBRID_B=64` (promotions per token) change decode speed of the owner's server command on
`DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL`, compared with the default `B=16`, and what does it do to the
VRAM hit rate and to the SSD reads that the promotions may add?

Background (replay of one 321-token decode trace, scratchpad `route_sim3.py`): the VRAM hit rate rises from
41.9% (B=16) to 43.9% (B=64) at 14 slots, and to 50.0% at 19 slots with B=64. The replay does not model
SSD reads. A promotion can copy an expert that no token of its step routed, so a larger B can add SSD
traffic. This test looks at that too.

## Setup

- Binary: `llama-server.exe` in `build/dsv4-probe/bin-srv106/` of the sibling worktree
  `deepseek-v4-1-compatibility-e87a92` (read only; the side copy the lock A/B used; its DLLs sit next to it).
- Arguments: the lock A/B command (`build/dsv4-probe/ramlock/run-arm.ps1` in that worktree) with the lock at 0:
  `-ngl 99 --cpu-moe -fit off -fa on -np 1 -ub 512 --lm-prefill --lm-prefill-ubatch 512 --lm-prefill-slots 1
  -ctk q8_0 -ctv q8_0 --hybrid-moe -fitt 1024 --cache-ram 4096 --ctx-checkpoints 0 --no-warmup -t 16
  --hybrid-moe-slow-ms 0 --hybrid-moe-lean-stall-ms 0 --hybrid-moe-ram-lock-mib 0`, context 262144.
- The VRAM expert cache is sized by the server (14 slots at start, 19 after the first pass, as in the logs).
  The slot count is not forced.
- Only `LLAMA_MOE_HYBRID_B` differs between arms: `16` (the default) or `64`.
- Driver `tools/dsv4-probe/server_needle.py` under `tools/with-gpu-lock.ps1`: per arm one fresh server,
  3 requests with distinct ~10k-token prompts (the same 3 in every arm), greedy, 200 generated tokens,
  no prompt cache. `--perf` records PhysicalDisk Disk Read Bytes/sec, page faults and the working set once
  a second. `LLAMA_MOE_HYBRID_LOG` gives hits, lookups and promotions per token.
- Arm order A B B A (A = B 16, B = B 64). Chain script `build/dsv4-probe/promo/run-chain.ps1` in this worktree;
  outputs go to `build/dsv4-probe/promo/` here.

## Pre-registered rule

- Primary: server decode speed (`predicted_per_second`) of requests 2 and 3. R = mean of the four B-arm
  values / mean of the four A-arm values.
- "Helps": R >= 1.07 AND each B-arm mean above each A-arm mean.
  "Hurts": R <= 0.93 AND each B-arm mean below each A-arm mean.
  Otherwise "no measurable effect at this size and length". Session-to-session decode noise on this
  machine: 3-7%.
- Secondary, reported but not deciding: VRAM hit rate (sum of hits / sum of lookups, from the token log);
  promotions per token; disk read bytes per generated token (mean PhysicalDisk Disk Read Bytes/sec over the
  decode windows times decode time, divided by tokens generated); tokens over 1.5 s; prompt pass time per
  request; any declined pass.
- An arm that fails, is refused by the GPU wrapper, or has a declined pass is rerun or reported as such.
  No arm is dropped for its speed.
- Scope of any result: this machine, this model file, the owner's command with the lock off, ~10k-token
  prompts, 200 generated tokens. Not a general claim about B.

## Results

All four arms completed (exit 0, GPU clean before and after). Correction (2026-11-27): an earlier version of this
line said the needle was answered in every request. With `--long` the harness does not grade the answer (it marks
`needle` true by construction), so no answer check was done.
Arms in the order A B B A; per-arm files in `build/dsv4-probe/promo/pb-*`.

| Arm | B | Decode tok/s, req 1 / 2 / 3 | Prompt pass, s (req 1 / 2 / 3) | VRAM hit | Promotions per token | SSD read per decode token |
|---|---|---|---|---|---|---|
| pb-a1 | 16 | 2.68 / 2.90 / 3.02 | 74.7 / 76.1 / 72.9 | 43.9% | 15.9 | 0.49 GB (0.55, 0.47, 0.46) |
| pb-b1 | 64 | 2.69 / 2.75 / 2.82 | 74.8 / 73.2 / 72.9 | 43.7% | 27.7 | 0.51 GB (0.55, 0.48, 0.51) |
| pb-b2 | 64 | 2.60 / 2.55 / 2.79 | 74.6 / 73.0 / 72.9 | 43.7% | 27.3 | 0.50 GB (0.56, 0.46, 0.48) |
| pb-a2 | 16 | 2.58 / 2.86 / 2.64 | 74.8 / 72.8 / 72.9 | 43.6% | 15.9 | 0.48 GB (0.53, 0.45, 0.48) |

Primary rule (requests 2 and 3): mean A = 2.855, mean B = 2.728, R = 0.955. Arm means: A 2.96 / 2.75, B 2.79 / 2.67.
Verdict by the pre-registered rule: no measurable effect. R is above 0.93, so not "hurts"; below 1.07, so not "helps".

Secondary:
- VRAM hit rate did not change (43.6-43.9% in all arms).
- Promotions rose from 15.9 to 27.5 per token. SSD reads rose a little: 0.49 GB against 0.51 GB per decode token.
  Correction (2026-11-27): this line first read "no extra SSD reads". Recomputed per arm with
  `tools/dsv4-probe/decode_io.py` the figures are 0.497 / 0.489 (B 16) and 0.521 / 0.521 (B 64) GB per token, so
  B 64 reads about 5% more while the two arms of one setting agree within 2%.
- Prompt pass time is the same in all arms.

Caveats:
- The SSD figure is the whole-disk counter (PhysicalDisk _Total) over the estimated decode window, not the server process alone.
- Decode windows are reconstructed from `predicted_per_second`.
- The offline replay predicted +2 points of hit rate for B = 64 at 14 slots. The server, with the cache at 19 slots after the first pass, shows none.
- Decode noise between arms is about the size of any effect.
