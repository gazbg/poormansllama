# Performance ideas (2026-12-07)

Three read-only passes over the optimisations in commit `5ae1f491` and the code around them. Ideas only: nothing was built, no GPU
run was made, and no gain below is measured unless the line says so. Details, file:line references, risks and rejected ideas are in
the three logs:

- [pass-staging-and-mmid.md](pass-staging-and-mmid.md): the layer-major pass's bank copies, and the `MUL_MAT_ID` expert remap.
- [hybrid-swap-engine.md](hybrid-swap-engine.md): the exclusive VRAM / RAM expert swap and the decode path.
- [expert-pool.md](expert-pool.md): the engine-owned RAM expert pool.

Later (2026-12-14, measured on the RTX 5090 Laptop): [qwen4-5090-prefill-decode-brief.md](qwen4-5090-prefill-decode-brief.md), a research brief
with four short-listed ideas for Qwen4-35B-A3B prefill and decode, three of them measured end to end.

## Merged ranking

Order follows the goal charter: prefill speed first. "PP" = prefill (prompt processing), "decode" = token generation.

| # | Idea | Applies to | Expected gain (estimate) | Code needed | Log, section |
|---|---|---|---|---|---|
| 1 | Paced bank copies on Qwen4 (`LLAMA_LM_COPY_PIECE_MIB=64`): off by default for this model | PP | 0 to +40% | none | pass, 1 |
| 2 | Copy the experts already in VRAM card to card (`LLAMA_LM_REUSE_RESIDENT=1`) | PP, short prompts | +30..45% up to 4k tokens, about 0 from 10k unless idea 1's wait exists | none | pass, 2 |
| 3 | Upload each chunk's graph inputs once per segment, not once per layer piece | PP, more at depth | +2..8% | small | pass, 3 |
| 4 | Swap: move page releases and reservations off the decoding thread | decode, swap on | -10..-13% time per token | medium | swap, 1; pool, 4 |
| 5 | Swap: turn itself off when the expert banks fit in RAM or are already page-locked | decode, swap on | avoids the measured 1.8-2.0x slowdown | small | swap, 2 |
| 6 | Pool without copy-back: drop a pool copy once the expert is on the card | decode, model larger than RAM | direction likely, size unknown | small | pool, 2 |
| 7 | Log the pool's read, commit and lock times (several are not measured today) | all pool work | none itself; decides between 4, 9 and 10 | small | pool, 1 |
| 8 | A small pinned ring instead of page-locking every bank | PP, ~32 GB machines | lets such a machine start; 0..-5% here | large | pass, 4 |
| 9 | Pool hands out committed slots instead of committing and releasing pages | decode, model larger than RAM | 5-10% of token time on Laguna | large | pool, 3 |
| 10 | Predicted read-ahead into the pool, demand reads first | decode, model larger than RAM | unknown; the same idea on the file mapping gave +9% | large | pool, 5 |

Ideas 1 and 2 were run on 2026-12-07 (results in `../qwen4-layer-major.md`): both confirmed; together (reuse + 16 MiB pieces)
the prefill is 43-76% faster than base from 2k to 24k tokens, with identical tokens under a frozen cache.

## Checked against code and logs by the consolidating session

- Pacing default: 64 MiB pieces only for Flint, Laguna and DeepSeek V4.1; 0 (off) for Qwen4 (`llama-lm-prefill.cpp:4047`).
- Per-token bookkeeping (`us` in `hybrid.jsonl`), median: 3.99 ms with the swap (`qwen4-swapkeep-1`, S) against 0.021 ms without
  (`qwen4-swap-sv1`, T, one day earlier).
- Tokens with no promotion: 23% with the swap, 1% without (same two logs).
- Not checked: every gain estimate above, and the agents' own CPU probes (single runs, machine possibly loaded).

## Open risk raised by the review

`5ae1f491` lets the decoding thread wait up to 20 ms for the copy thread (a reserved pool slice), after which it reads the slice
itself. That bends the rule that a thread the GPU spins on never depends on a thread that makes CUDA calls. The wait is bounded
(device timeout 500 ms) and in the measured session it happened 7 times, 14 ms in all, with 0 takeovers. Section 6 of the swap-engine
log would remove it.

## What none of this changes

On a model that fits in RAM (Qwen4 on this machine) no swap or pool variant is expected to beat the plain engine
(15.6 ms per token). Ideas 4, 6, 7, 9 and 10 matter only for models larger than RAM, or for a smaller-RAM machine.
