# Swapping between the card cache and the RAM tier (hybrid decode, opt-in)

Origin: owner, 2026-12-04, after [unique-expert-tiers-sim.md](unique-expert-tiers-sim.md): "build it based on the
recommendation". The recommendation built here: a spare batch of slots in RAM, none on the card, all downs queued
before the GPU work of the token, each up released by the copy thread after its own down; no stream waits, no
pair-by-pair. It also said that swapping can only pay on a model larger than RAM, so the arms run on one.

## Design

Today the CPU computes a missed expert from the mapped model file; the OS file cache is the RAM tier and also keeps
experts that are on the card. The engine already has an opt-in RAM tier of its own, `llama_expert_pool`
(`LLAMA_MOE_HYBRID_POOL_MIB`): a reserved address range per bank, an expert's pages committed while it is resident, read
from the model files on demand, least recently used out. It also keeps experts that are on the card.

New switch `LLAMA_MOE_HYBRID_SWAP=1` (default off, needs the pool): the pool holds only experts that are not on the
card. For a promotion pair (expert c in, victim v out, card slot s):

1. `on_token`, on the decoding thread before the token's graph is launched: v's three slices are copied from slot s into
   a pinned spare batch in RAM, one event per pair, on a copy stream of their own, flushed. No spare card slot.
2. Copy thread, per pair: wait on the host for v's down copy; put v into the pool (memory copy from the spare slot);
   acquire c in the pool (a disk read if it is not there); queue c's up copies into slot s. No stream waits.
3. Next `on_token`, when the batch's up copies are done: c is published; the pool drops its RAM copy.

Also:
- Experts uploaded by the start-up fill or by a cache regrow leave the pool once published.
- v is off the card from step 1 on, and its RAM copy exists only after step 2. If the CPU needs v in between, the pool
  reads it from the model file: right bytes, one disk read, counted.
- A cache resize waits for the down copies too before it touches slots; pairs it drops are not copied back (a later use
  reads the file).
- Refused at start-up: no pool, no copy thread, the swap probe (`LLAMA_MOE_HYBRID_SWAP_DOWN`), a second GPU tier, the
  unified card pool (`--hybrid-moe-pool`).
- `LLAMA_MOE_HYBRID_SWAP_VERIFY=1` (test): every expert put back is compared with the model file.

## Implementation (2026-12-04)

- `ggml_backend_cuda_copyback` / `_wait` / `_synchronize` (new, `ggml-cuda.cu`): device-to-host copies on a stream of
  their own, one event per pair, flushed.
- `llama_expert_pool::put` / `drop` / `compare` (new), covered in `test-expert-pool`.
- `llama-moe-hybrid.cpp`: spare batch = `LLAMA_MOE_HYBRID_B` x 4 experts, pinned. `on_token` issues the copy-backs and
  queues the upload regions without pinning; `submit_swap` (copy thread) does wait, put, pin, upload per pair. The
  pool's mutex is never held across a CUDA call.
- Further refusals found while writing it: `LLAMA_MOE_HYBRID_RESIZE_VERIFY` (it reads host banks that are no longer
  there). The layer-major regrow stash is off with swap.
- `LLAMA_MOE_HYBRID_LOG` lines carry the pool and swap counters (sums so far): `pool_loads`, `pool_read_gb`, `sw_back`,
  `sw_late` (victim read back by the CPU before its copy landed), `sw_checked`, `sw_differ`, `pub_checked`, `pub_differ`.

## Before the new code: the existing pool on this model (observation)

Verdict `swap-smoke0` (`build/swap/smoke0`, pre-change binaries `build/swap/bin-pre`, one session each, warm-up plus one
request of 100 tokens): today 13.8 tok/s and 59 MB disk per token; existing pool 4.1 tok/s and 183 MB per token. The
pool's prompt evaluation took 82 s against 5 s. A 36 GiB pool holds less of the 64 GB of banks than the file cache does,
and with the pool a promoted expert is read on the decoding thread.

## Pass rule (written before any run of the new code)

- Vehicle: `Laguna-S-2.1-UD-Q4_K_S` (68.6 GB of files, 61.7 GiB of RAM installed), `llama-server --hybrid-moe -fitt 1024
  -c 8192 -np 1 -fa on --swa-full --ctx-checkpoints 0 --cache-ram 0`. RAM pool 36 GiB; working-set trim off in the pool
  arms (it would page the pool out), default in the today arm.
- `tools/hybrid-tier/swap_ram_arms.py`: arms T (today), P (pool, no swap), S (pool with swap), SV (S with verify).
  Session order T P S S P T; each session one warm-up request and three measured ones of 200 greedy tokens; the prompt is
  evaluated in a separate request first, so a decode request's disk reads are those of decoding.
- E1 (bytes): the SV session reports 0 copied-back experts and 0 published slots that differ from the model file.
- E2 (text): reported, request by request, S against P; a difference is explained or the arm is not claimed exact.
- R1: S reads at least 25% fewer bytes from disk per decoded token than P (median of the six measured requests).
- R2: S decodes at least 3% faster than P (median ms per token).
- R3: S against T, reported without a bar.
- If the two P sessions differ by more than 5% in median ms per token, R2 is inconclusive.

## Results

Binaries: side copy `build/swap/bin-swap` (post-change build). Host: `test-expert-pool` passes with the new put / drop /
compare checks; host test list 87 of 87 (`build/swap/ctest-host.log`).

### E1, bytes (verdict `swap-sv0`, `build/swap/sv0/SV1`, warm-up plus one request of 50 tokens)

1,584 experts copied back and compared with the model file: 0 differ. 1,584 published slots compared with the pool: 0
banks differ. 4,733 pool drops (3,149 start-up fill + 1,584 published), 0 refused, 0 pairs given up. In 2 cases the CPU
read a victim back from the file before its copy had landed. **E1 passes.** Speed in this arm means nothing: the
comparison reads the model file under the pool's mutex.

### Speed (verdict `swap-arms1`, `build/swap/arms1`, T P S S P T, mains power, GPU clean before and after)

Medians of the six measured requests of each arm (200 greedy tokens each); disk bytes are the machine's read counter.

| arm | ms per token | tok/s | disk MB per token | session medians, ms |
|---|---|---|---|---|
| T today | 54.9 | 18.2 | 29.7 | 63.9, 48.5 |
| P RAM pool | 131.8 | 7.6 | 121.3 | 121.6, 142.0 |
| S pool with swap | 224.7 | 4.5 | 83.2 | 293.0, 190.6 |

- **R1 passes**: S reads 31% fewer bytes from disk per token than P. It still reads 2.8 x what today reads.
- **R2**: inconclusive by the rule (the two P sessions are 17% apart). No sign of a gain: both S session medians are
  above both P medians; per request S is slower in 4 of 6 and faster in the 2 of the third request.
- **R3**: S is 4.1 x slower than today.
- **E2**: S text differs from P text in all four requests. Explained by late publication: the two P sessions publish
  late at token 2 only and give the same text in 4 of 4; S publishes late at 20 and 23 tokens, from token 96 on, and its
  per-token hit counts leave P's at token 102. Today does the same: its second session is late once more at token 544,
  leaves at 545, and its text differs in exactly the two requests after that. A late publication changes which experts
  the CPU computes, and the hybrid decode is known not to be residency invariant. No bytes differ (E1).

Where S loses (per-token log lines, medians over a request unless said):
- The copy thread needs 59 to 65 ms per token to put 16 victims (about 96 MB) into the pool; waiting for the copy-backs
  costs 0.06 ms and pinning candidates 0.05 ms. The put commits fresh pages and copies into them, and shares the pool's
  mutex with the host leg's disk reads; the two parts were not separated.
- `on_token` takes 6.4 to 6.8 ms against 0.03 ms in P (16 publications dropped from the pool, copy-backs issued).
- The median graph time of S is close to P's; the mean is carried by more multi-second token stalls in S (cause not
  looked for).

### Why S is slower although its pool reads less (log re-reading, 2026-12-04, no new run)

Means over the 600 measured tokens, two sessions per arm, ms per token: waiting for the pool P 110, S 70; the rest of the
host serve P 56, S 128; graph time outside the host serve P 6, S 20; gap between tokens P 2, S 9.

- Disk, per measured request of 200 tokens: P's pool loads 21 to 25 GB, the machine read 22 to 29 GB (one request 8 GB
  more than the pool, the others 1 to 2). S's pool loads 6 to 10 GB, the machine read 14 to 20 GB, 6 to 13 GB more than
  the pool asked for. Today reads 3 to 9 GB. Across the four pool sessions the extra reads (P2 4, P1 10, S2 23, S1 29 GB)
  rise with the CPU math time of the logged slow requests (11, 35, 53, 78 s). Source of the extra reads: not measured.
  Guess: pool pages written to the paging file and faulted back during the math.
- One mutex covers the whole of `acquire` (disk read included) and of `put` (commit and copy). S tokens without any disk
  load still spend 7 ms (median, 23 tokens) in the host leg's acquire, and slow requests lose 6 to 8 s per session after
  the reply, where the release takes that mutex (P: 0).

### Paging test, first attempt (2026-12-05): not run to an answer

Added: `tools/hybrid-tier/win_paging_counters.py` (pages read for hard faults, pages written to the paging file, system
cache, the server's file reads and hard faults; checked against WMI on the host), per-request snapshots in
`swap_ram_arms.py` and its `paging` table, and a refusal to start on a machine that is not quiet (`--allow-noisy`).

Verdict `swap-paging1` is FAIL: I stopped it during the first today session. That session read 59 GB in each of its
first two requests (yesterday 11 and 9) and decoded 4.4 tok/s (yesterday 15). After the server was gone the machine
still read about 390 MB/s, all as page-in, with a system cache working set of 54 GB (4 GB available), cache map calls
at about 350,000 per second and no process charged with the faults or the reads. Windows updates had been installed that
morning (build 10.0.26300). The file being read was not identified (needs an elevated tool). Pool and swap sessions did
not start, so the source of S's extra reads is still unmeasured.

### Verdict

The swap works and moves the right bytes, and it reads less than the pool without it. It does not pay: the pool it
needs is itself 2.4 x slower than today on this model, because the file cache holds more of the 64 GB of banks than a
36 GiB pool and reads 4 x less from disk. Even a free swap would start from there. Recommendation: do not use; remove
the swap code or leave it off (owner: keep it off). The verdict is about this implementation on this pool. It does not
show that exclusive tiers cannot pay.

### Qwen4 (2026-12-05)

Measured on Qwen4 35B A3B q8 (`docs/plans/qwen4-layer-major.md`, section "Exclusive VRAM / RAM experts"): bytes exact
(5,606 copy-backs, 0 differ), but S decodes 2.7x slower than today, reads about 5 GB of SSD per request where today reads none and
leaves 10 GiB less RAM, because the layer-major pass keeps every expert bank page-locked and the pool holds a second copy. On a
smaller-RAM proxy (23.5 GiB available) today's server does not start: the pass cannot page-lock 31.9 GiB of banks.
