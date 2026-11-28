# Expert memory lock on/off comparison (DeepSeek V4.1 Q2_K_XL)

Owner request of 2026-11-26 ("Yes, run it"). Rules below were written BEFORE the first model run.

Commit (lock code, made after the runs, 2026-11-28): `c6dfb3f1`.

## Question

Does `--hybrid-moe-ram-lock-mib 8192` change decode speed of the owner's server command on `DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL`?

## Setup

- Binary `build/dsv4-probe/bin-srv106/llama-server.exe` (uncommitted tree; the wrapper records the provenance).
- Server arguments: the owner's command: `-c 262144 -ngl 99 --cpu-moe -fit off -fa on -np 1 -ub 512 --lm-prefill --lm-prefill-ubatch 512 --lm-prefill-slots 2 -ctk q8_0 -ctv q8_0 --hybrid-moe -fitt 1024 --cache-ram 4096 --ctx-checkpoints 0 --no-warmup -t 16 --hybrid-moe-slow-ms 0 --hybrid-moe-lean-stall-ms 0`.
- Driver `tools/dsv4-probe/server_needle.py` under `tools/with-gpu-lock.ps1`; per arm one fresh server, 3 requests with distinct ~10k-token prompts (the same 3 in every arm), greedy, 200 generated tokens, no prompt cache; Windows counters once a second; the engine's per-token log.
- Arms: A = lock `0`, B = lock `8192`. Order A B B A. Script `build/dsv4-probe/ramlock/run-arm.ps1`.
- Before the comparison, one smoke arm with the lock on (2 requests, ~2k tokens, 60 generated): it only shows that the code runs, the prompt pass is taken and the lock lines appear. No speed claim from it.

## Pre-registered rule

- Primary: server decode speed (`predicted_per_second`) of requests 2 and 3 (request 1 fills the lock and the file cache). R = mean of the four B values / mean of the four A values.
- "Helps": R >= 1.07 AND each B arm's mean above each A arm's mean. "Hurts": R <= 0.93 AND each B arm's mean below each A arm's mean. Otherwise "no measurable effect at this size and length". (Session-to-session decode noise recorded on this machine: 3-7%.)
- Secondary, reported but not deciding: share of expert uses outside video memory found locked; disk read bytes and page reads during decode; tokens over 1.5 s; prompt-pass time per request (the lock must not slow it) and any declined pass.
- An arm that fails, is refused by the GPU wrapper, runs on battery or has a declined pass is rerun or reported as such; no arm is dropped for its speed.
- Scope of any result: this machine, this model, this command, ~10k-token prompts, 200 generated tokens.

Added before the comparison runs (instrumentation only, same in both arms, the rule is unchanged): `LLAMA_MOE_HYBRID_TRACE` writes the routed expert ids of every decode step, so that a result of "no measurable effect" can be traced to the choice of experts or to the size. Chain script `build/dsv4-probe/ramlock/run-chain.ps1`.

### Change before the rerun (decision of 2026-11-26)

Arm `a1` (lock OFF, the command as above) never took the prompt pass: `hybrid-moe: lm-prefill: no room for 12706 MiB + margin 1184 MiB: free 6663 -> 13769 MiB, expert cache 17 -> 2 slots (min 8)`, then `could not make 12706 MiB of device memory available; this batch takes the ordinary path` (short by 121 MiB after the cache was at its floor). The arm was stopped (its server killed by this session) and is not a result. The smoke prompt of 2,049 tokens did pass with the same flags. All comparison arms therefore use `--lm-prefill-slots 1` instead of 2 (a smaller device window; the smoke passes waited 61-64 of 70 s for the disk, so the cost is expected to be small, not measured). New tags `s1-a1`, `s1-b1`, `s1-b2`, `s1-a2`. The rule is unchanged.

## Results

### Smoke (`ramlock-smoke1`, PASS, provenance complete, GPU clean, mains)

Load 97.5 s. Expert cache 17 slots per layer at start (4 during a pass). Prompt pass taken in both requests (2,049 / 2,295 tokens, 69.6 / 69.9 s, 61-64 s of it waiting for the disk). Decode 2.13 / 2.53 tok/s over 60 tokens. Lock lines: 91 experts / 1,020 MiB, then 439 experts / 5,155 MiB (+6,136 / -2,001 MiB since the first line); 1.1% of 9,325 expert uses outside video memory found the expert locked, in a window that lay almost entirely in the filling phase. No speed claim.
