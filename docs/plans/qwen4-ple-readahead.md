# Qwen4: read the lookup table ahead in the background

Owner goal (2026-12-09): "build The next worthwhile fix is reading the lookup table ahead in the background. I expect it to
help, and optimize it". Status: accepted by the agent against the contract below, and by the owner ("I agree that we should accept it", 2026-12-09).
Commit: e59c94ea (engine), the tools and this record follow it.

## Problem

Qwen4's `per_layer_token_embd` is a 10.73 GiB table (160,003,584 rows of 72 B). Layer 1 reads 16 hashed rows per token
(2-gram and 3-gram). The model (32.8 GiB) is larger than the RAM (30 GiB), so parts of the table are not in the OS file
cache and are read from a SATA SSD. Today each 2,048-token chunk asks for its rows only when layer 1 reaches it
(`llm_graph_input_qwen4exp_ple::set_input` -> `llama_prefetch_rows`), with the GPU waiting.

Host probe (2026-12-09, `bench.cpp` on the real file, file evicted first): random 4 KiB reads top out at 35-37k pages/s
(one thread issuing `MADV_WILLNEED`, or 32-64 faulting / `pread` threads); today's per-chunk pattern reaches 28k. A fully
uncached 16k tokens needs 254k pages (7.0-9.1 s), 3,000 tokens 48k pages (1.7 s).

## Design

All token ids of a batch are known when `llama_decode` starts, and the server knows the rest of the prompt before that.
A background thread computes the row ids and issues the reads in the order layer 1 will use them, so they run beside the
cache resize, layer 0 and, for later segments and batches, whole sweeps. It only asks the OS to cache pages: the graph still
computes and reads its own rows, so no output value can change. Active only with `--lm-prefill`; `LLAMA_LM_PLE_PF=0`
turns it off.

## Acceptance contract (written before the first GPU run)

"Cold": the table file is evicted from the OS cache before the server starts and each cold request uses text no earlier
request used. "Warm": the same request again. "Penalty" = cold prompt time - warm prompt time. Arms use one binary and
differ only in `LLAMA_LM_PLE_PF`; two runs per arm in mirrored order, one card.

- PL1: 32k new tokens cold: penalty at least 50% lower with the read-ahead.
- PL2: a prompt of 3 batches or more (96k) cold: penalty at least 70% lower.
- PL3: agent turns of 1,500 and 3,000 new tokens cold: penalty at least 20% lower.
- PL4: warm requests: prompt time no more than 1% above the arm without read-ahead.
- PL5: same greedy tokens in both arms for the same request sequence; any difference is reported with its cause.
- PL6: server stops cleanly; no new error lines; a prompt with an image still works.
- PL7: without `--lm-prefill`, or with `LLAMA_LM_PLE_PF=0`, no reader thread is started.

Claims allowed: prompt-time change for these request shapes on this machine (2x GTX 1070, 30 GiB RAM, SATA SSD).

## What was built

- `src/llama-ple-readahead.{h,cpp}`: one thread with two jobs, the tokens of the decode that starts and of the one after
  it. It computes the rows of 8,192 tokens at a time, sorts them, and asks for them in slices of 4,096 rows, so a new
  current job is taken up within one slice. One job is bounded to 65,536 tokens.
- `llama_model_qwen4exp::ple_rows` shares the hash with the graph input (`qwen4exp_ple_hash`).
- The pass hints its batch in `lm_decode_begin`, before room is made. The server passes the next batch's tokens
  (`llama_lm_prefill_next_tokens`, from `lm_hint_next`), up to the first image.
- The graph input still asks for its own rows (unchanged). No server flag; `LLAMA_LM_PLE_PF=0` turns it off.

## Results (2026-12-09, `tools/pascal/ple_ab.py`, one card; runs on, off, off, on)

Prompt time in seconds, mean of two runs per arm; the two runs of an arm agree within 0.7%. Sessions
`build/pascal/ple-ab/{full1,A1,A2,B2}`.

| Request | cold off | cold on | warm off | warm on | penalty off | penalty on |
|---|---|---|---|---|---|---|
| 32k | 61.61 | 55.57 | 52.95 | 52.93 | 8.66 | 2.65 (-69%) |
| 96k | 187.21 | 170.99 | 169.74 | 169.79 | 17.47 | 1.21 (-93%) |
| 8k | 13.90 | 13.07 | 12.54 | 12.55 | 1.36 | 0.51 (-62%) |
| turn 600 / 600 | 3.95 / 3.82 | 3.87 / 3.80 | 3.82 / 3.81 | 3.83 / 3.80 | 0.13 / 0.01 | 0.04 / -0.01 |
| turn 1,500 / 1,500 | 4.60 / 4.60 | 4.52 / 4.47 | 4.30 / 4.39 | 4.33 / 4.38 | 0.30 / 0.21 | 0.20 / 0.09 |
| turn 3,000 / 3,000 | 6.41 / 6.17 | 6.20 / 5.99 | 6.00 / 5.91 | 6.01 / 5.91 | 0.41 / 0.26 | 0.19 / 0.07 |

- PL1 met (-69%), PL2 met (-93%), PL3 met (-34% to -72% on the 1,500 and 3,000 turns), PL4 met (warm sum +0.03%, worst
  request +0.6%, 30 ms), PL5 met (the 19 requests of all four runs are token-identical).
- The turns are not fully cold: the earlier requests of a session leave much of their text's rows cached (a 3,000-token
  turn read 27-39 MiB, a fifth of its rows), as in a coding session.

### How it was tuned

- One run with 512-token blocks: 32k cold 56.0 s, reads asked for in 10.5 s. Host probe: rows asked for in table order read
  faster over longer blocks (19k pages/s at 64 tokens, 24k at 512, 30k at 4,096, 36k at 16,384). With 8,192-token blocks:
  55.1 s, 8.4 s.
- Not built: layer 1 waiting for the reader instead of asking for its own rows. Host simulation: 8.04 s against 8.39-8.48 s
  for an uncached 16k segment (4-5%), for a coupling between the pass and the reader.
- What remains is the first segment: its rows are needed about 1 s after the pass starts (embedding and layer 0), and the
  SSD needs several seconds for them. Later segments and batches read during the sweeps before them.

### Functional checks (reader on)

- PL6 met: image history of 20k tokens, one image, two images and a text turn all answered; a 70k-token request aborted by
  the client, the next request answered, and a stop during a long request exits 0 (it waits for the running batch, as
  before); two cards with `--gpu-instances 2`: 3 of 3 code words and two parallel 20k requests answered; no error lines.
- PL7 met: no read-ahead in a server without `--lm-prefill` (3 chat answers and a 6k code word correct) or with
  `LLAMA_LM_PLE_PF=0` (both off runs).
- The library also builds with `GGML_CUDA=OFF LLAMA_LAYER_STREAMING=OFF`. The Windows build was not tried.

### With the expert pool (`--hybrid-moe-pool`) and small batches (2026-12-09)

The pool pass is the same pass: the hint sits in `lm_decode_begin`, ahead of the plan and of the room for the window, so
the window source does not matter. Measured, runs off, on, on, off (`build/pascal/ple-ab/{PA1,PB1,PB2,PA2}`, same flags as
above plus `--hybrid-moe-pool`, plan `cold:32000,turns:4000:30:60:120:250:500`), prompt seconds:

| Request | penalty off (2 runs) | penalty on (2 runs) | table read |
|---|---|---|---|
| 32k | 8.58 / 8.97 | 2.76 / 2.71 (-69%) | 960 MiB |
| 4k first prompt | 0.78 / 0.80 | 0.52 / 0.54 | 107 MiB |
| turn 30 / 60 | 0.56 / 0.55 and 0.55 / 0.54 | 0.54 / 0.53 and 0.49 / 0.53 | 0.7 / 0.8 MiB |
| turn 120 | 0.00 / -0.01 | -0.01 / -0.02 | 2.2 MiB |
| turn 250 | 0.08 / 0.08 | 0.06 / 0.06 | 5.8 MiB |
| turn 500 | 0.09 / 0.05 | 0.03 / 0.02 | 9.5 MiB |

- Warm 32k: 52.36 s off, 52.66 s on (+0.6%); the two off runs differ by 1.8% (51.89, 52.83). All 15 replies identical.
- The read-ahead line appears for every batch of 64 tokens or more, also for the 113 and 243-token batches that are below
  `--lm-prefill-min` and take the ordinary path. The 30 and 60-token turns have none (below 64).
- Below about 500 tokens the table costs less than 0.1 s (turn 500: 9.5 MiB read), so there is nothing to hide there.
- The 0.55 s gap of the 30 and 60-token turns is the same with the reader off and on and the table read is under 1 MiB
  (about 200 pages), so it is not the table. Cause not tested (a guess: the expert cache, which is warm in the repeat).

### A 200,000-token prompt (2026-12-09, pool pass, `-b 32768`, one run per arm: `build/pascal/ple-ab/{Q200A,Q200B}`)

| | reader off | reader on |
|---|---|---|
| cold prompt | 421.2 s | 406.0 s |
| warm prompt (same request again) | 414.3 s | 416.0 s (+0.4%) |
| table pages added to the file cache | 3,763 MiB | 3,763 MiB |
| lowest MemAvailable during the request | 28,281 MiB of 31,531 | 28,333 MiB |

- Memory: the table grew by 3.7 GiB for 200,000 tokens (0.94 GiB at 32k, 1.82 at 96k, so the growth slows). It is clean file
  cache; MemAvailable never fell below 28.3 GiB, and the reader changes nothing about it. Nothing near pressure on this
  machine, so how the cache behaves under pressure is still untested.
- The reads ask for fewer new rows as the prompt goes on: the first batch's rows took 30 s to ask for (the SSD is shared with
  the pass), the next ones 14, 5, 4.6, 4.0, 3.8 s, and from the sixth batch (about 160k tokens) 0.2 s: the rows were cached.
- Speed: the table costs 6.9 s of 414 s with the reader off (1.7%), so 7 s is all a reader can save at this length. The
  cold run with the reader on was 15 s shorter than the one without it, and 10 s shorter than its own warm repeat: that is
  run-to-run noise at 7 minutes, not a saving (the warm runs agree within 0.4%). Not claimed beyond "no harm": tokens
  identical, no error lines, clean stop.
- 12 reader jobs ran, none capped (a batch is at most 32,768 tokens; the 65,536-token cap matters only for `-b` above it).

## Limits and decisions

- Measured on one machine with a SATA SSD. A faster disk has less to gain. A machine that holds the whole model in RAM
  gains nothing after the first read.
- Q1: on by default with `--lm-prefill` (it only fills the file cache), off switch `LLAMA_LM_PLE_PF=0`. Reversible.
  Checked with the variable unset (`DEF1`: 3 read-ahead lines). `run-server-qwen4.sh` and the wizard recipes R10 and R11
  pass `--lm-prefill`, so they get it. A Qwen4 server without `--lm-prefill` has none (the old prefill path, untouched).
  Owner decision 2026-12-09: keep it on by default for Qwen4; other models with such a table are not wired (Q3).
- Q2: the graph input keeps asking for its own rows, so a missing or late hint costs time only.
- Q3: only Qwen4. Gemma4 and Hy-V4 read such tables too and were not wired up.
- Q4: reading the rows is not limited to the pass: any text batch of 64 tokens or more under `--lm-prefill` is hinted,
  also one that then takes the ordinary path.
- A batch above 65,536 tokens (`-b` above that) gets no read-ahead past that point; not measured. A 200k prompt at
  `-b 32768` was run (above).
