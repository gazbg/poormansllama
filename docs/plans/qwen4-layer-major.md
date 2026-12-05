# Qwen4 (qwen4exp) in the layer-major prefill (`--lm-prefill`)

Status: done within the contract below (2026-12-05); Q1-Q5 met. Commit field: (this commit).
Depends on: the upstream sync to b13010 (`upstream-sync-plan.md` section 10), which added the architecture.
Owner request (2026-12-05): "make our layer major also supported"; hardware for now: RTX 5090 Laptop.

## Model

`Qwen4-35B-A3B-UD-Q8_K_XL`, two files, 58 GiB. 40 trunk layers: three Gated DeltaNet layers to one full-attention layer with QSA
(block-sparse attention, an indexer cache beside the KV cache), 256 experts with 8 used, hyper-connections (the residual is 4 streams
wide), per-layer embeddings (PLE) on layer 1 read from a 20.3 GiB table. Routed-expert banks: 816 MiB per layer, 31.9 GiB in all
(q8_0). The MTP block (bf16) is not used here.

## How the pass takes it

- Decode with `--hybrid-moe`: the hybrid expert-cache hook is called from the qwen4exp FFN, and the indexer KV cache is never lazily
  committed (the lazy commit is one process-wide region and the attention KV takes it).
- Package: one layer's routed-expert bank (the Qwen3.5/3.6 MoE rule), adapter `qwen4exp`; the layer-streaming runner does not take it.
- Slab row: the 4-stream residual, 8,192 values per token (4 x the Qwen3.6 row).
- A piece is the ordinary graph of one layer for one chunk (`llama_model_qwen4exp::graph::build_lm_graph`).
- QSA brings its own attention mask (the selected blocks and the tail), over the ordinary KV views: the pass's implicit causal mask is
  not used on these layers, and the views are not cut or shifted.
- The k-pool inputs of a chunk are captured right after its memory context is applied: the pool layout is memory-wide and already
  holds the later chunks' pools when a layer runs.
- PLE: layer 1's piece reads the table rows and keeps a second convolution history; the first chunk's preparation of the recurrent
  cell includes it.
- Declined or refused, by name: embedding (vision) batches, in-pass checkpoints (`--lm-prefill-fuse`), MTP / rollback snapshots.

## Acceptance contract (written 2026-12-05, before the first run of the pass on this model)

| id | criterion |
|---|---|
| Q1 | build of every target; host ctest (layer-streaming regex) 87/87 |
| Q2 | the pass engages on Qwen4 (the pass line in the server log) with `--cpu-moe -fit off` and with `--hybrid-moe` |
| Q3 | equal chunk shape (`--cpu-moe -fit off -ub 512` against the same plus `--lm-prefill --lm-prefill-ubatch 512`): on prompts of about 4k and 16k tokens the first token's top-1 is equal and its logprob differs by at most 0.25 nats; the needle is answered in both arms |
| Q4 | cold-prompt prefill rate of the pass beside the ordinary arms, reported as measured (no bar) |
| Q5 | a follow-up request on the cached prefix answers correctly after a pass |

Claims limited to these. Not claimed: other chunk shapes, hit-versus-fresh equality, vision, MTP, contexts above those run,
the GTX 1070.

## Results (2026-12-05, RTX 5090 Laptop, Windows, CUDA 13.2, every GPU run under `tools/with-gpu-lock.ps1`)

All sessions are provenance-WAIVED (the binary lives in the sync work tree and the command was a script file): treat them as
uncertified. Harness scripts were session scratch files and are not kept. One server, `-np 1`, temperature 0.

| id | result |
|---|---|
| Q1 | met: build of every target and host ctest 87/87 on the final tree (also `test-layer-streaming-route-topk`, `-host-mem`, `test-moe-lean-expert` 3/3) |
| Q2 | met: pass lines with `--cpu-moe -fit off` and with `--hybrid-moe`. The first `--hybrid-moe` run failed at load (`no hybrid engine in this process`): the hook was missing in the qwen4exp graph; added |
| Q3 | met: `-ub 512`, 4,375 and 15,560 tokens: first token and top-5 logprobs equal to 0.0000, text identical, needle answered. At chunk 2,048 with `--ctx-checkpoints 0` on both arms: first token within 0.0015 / 0.0021, text identical |
| Q4 | see the table below |
| Q5 | met on `--cpu-moe`: follow-up on the cached prefix (25 new tokens), a 3,661-token follow-up through the pass at position 4,462, and a rollback to the first prompt: ordinary and pass arms give the same text in all four requests |

Cold prompt prefill rate, tokens/s (two reps agree within 3%):

| arm | 4,375 tokens | 15,560 tokens |
|---|---|---|
| `--cpu-moe -fit off -ub 512` | 179-180 | 185-189 |
| the same with `--lm-prefill --lm-prefill-ubatch 512` | 836 | 1,846-1,851 |
| `--cpu-moe -fit off -ub 2048 --ctx-checkpoints 0` | 466-468 | 559-567 |
| the same with `--lm-prefill` | 1,341-1,344 | 2,756-2,789 |
| `--hybrid-moe` (default checkpoints, prefill window) | 397-410 | 545-554 |
| `--hybrid-moe --lm-prefill` (default checkpoints) | 794-796 | 1,955-1,977 |
| `--hybrid-moe --ctx-checkpoints 0` | 427-443 | 547-556 |
| `--hybrid-moe --lm-prefill --ctx-checkpoints 0` | 1,410-1,411 | 2,852-2,907 |

With default checkpoints the server cuts the last `4 + ubatch` tokens into their own batch; at chunk 2,048 that tail is a second
pass, so `--ctx-checkpoints 0` is faster (no rollback then).

Hybrid decode, teacher-forced one-token steps (`tools/dsv4-probe/tf_decode_compare.py`, 40 positions, distance of the reference's
top-1 logprob, median / max):

| comparison | 300-token context (reference stock `-ub 512`) | 6,000-token context (reference stock `-ub 2048`) |
|---|---|---|
| stock at another `-ub` (noise floor) | 0.015 / 0.421 | 0.029 / 0.231 |
| `--hybrid-moe` | 0.009 / 0.215 | 0.015 / 0.206 |
| `--hybrid-moe --hybrid-moe-slots 16` (miss path forced) | 0.008 / 0.170 | not run |
| `--hybrid-moe --lm-prefill` | not run | 0.012 / 0.289 |

Decode speed from the same sessions (not a controlled measurement): about 24-27 t/s with `--cpu-moe`, 55-83 t/s with
`--hybrid-moe` after 48 generated tokens.

## Observed, not defects of the pass

- Unequal chunk shapes give different first tokens, in the ordinary path too: stock at `-ub 512` against `-ub 2048` differs by 0.56
  nats on one prompt (top-1 flips). With default checkpoints and `--lm-prefill` the tail pass cuts at absolute chunk multiples, so it
  is not the ordinary path's shape (measured 0.11 / 0.43 nats against `-ub 2048`). QSA selects blocks relative to the chunk, which
  is the likely reason this model is shape sensitive (not tested).
- The 4k needle prompt has a near tie after the answer marker (answer the code, or continue the document). Several arms continue the
  document there (`--hybrid-moe` with and without the pass); the first-token distance between them is 0.02-0.05.
- With `--hybrid-moe --lm-prefill` the idle preparation of the pass is on by default (fork behaviour, not Qwen4 specific): a stream of
  one-token requests took 0.74 s each; with `--lm-prefill-prearm off` 0.02-0.04 s after the first two.

## Decisions

- D-Q4-1: QSA layers keep the ordinary masked attention over the ordinary KV views; the pass's implicit causal mask is not used
  there. Reversible.
- D-Q4-2: the k-pool inputs are captured per chunk after its memory context is applied. Reversible.
- D-Q4-3: the layer-streaming runner refuses qwen4exp; only the server's `--lm-prefill` takes it.
- D-Q4-4: the indexer KV cache is allocated in full (160 MiB at 32k context; it grows with `-c`). Alternative, a second lazy region,
  needs a change in ggml-cuda. Reversible.
- D-Q4-5: in-pass checkpoints (`--lm-prefill-fuse`), MTP / rollback snapshots and vision batches are declined by name.

## Not tested

Vision, the MTP block, contexts above 32k, `-np > 1`, `--lm-prefill-fuse`, bf16 slab, other quantisations of this model, Linux, the
GTX 1070. No memcheck run. Hit-versus-fresh equality with `--hybrid-moe` (the dynamic cache is not residency invariant).
