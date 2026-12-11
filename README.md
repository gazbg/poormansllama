# Optimized llama cpp for single 8GB and 16GB GPUS for 262k context (for GTX 1070)

<p align="center"><img src="docs/readme-banner.svg" alt="35B model on 8 GB VRAM, 262K context, 600+ tok/s prefill, 30+ tok/s generation" width="900"></p>

## What it is

I used black magic to make it run almost as fast as it would if the model is fully in the VRAM.

The main goal was to have max context on a q5 MOE model for agentic work on an old PC with a GTX 1070. 
It also will dynamically load the vision if a vision request came in and process it on the GPU. 

[Qwen3.8-35B-A3B-UD-Q5_K_XL](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/blob/main/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf) (26.6 GB ) on GTX 1070 8GB VRAM 262k context + Vision  : 
```
prompt eval time (Prefill)   =    51886 tokens (    1.64 ms per token,   610.73 tokens per second)
eval time (token generation) =    2328 tokens (    36.31 ms per token,    27.54 tokens per second)
```

This repository is the research record and the code. The llama.cpp fork is
vendored in `third_party/llama.cpp/` as plain files (no submodule). Experiment
history is in `docs/` and in the archive branches listed in
[docs/reference/HISTORY.md](docs/reference/HISTORY.md).

Status as of 2026-10-18. The record ends with entry G42 in
[docs/currentstate.md](docs/currentstate.md).

## Start here

**Quick start** — the setup wizard checks the environment, installs missing
toolchain pieces (behind a y/n), builds the server, downloads the chosen
model, and emits a ready-to-run `run-server.*` with the measured flags:

```powershell
# Windows
git clone https://github.com/gazbg/poormansllama.git; cd poormansllama
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

```bash
# Linux
git clone https://github.com/gazbg/poormansllama.git && cd poormansllama
bash setup.sh
```

On Windows the wizard first asks whether to download the prebuilt CUDA 12 build
([`pml-b274`](docs/release/pml-b274.md), no compiler needed) or compile it here.
See [docs/SETUP.md](docs/SETUP.md#install-method-windows).

There is as wizard when you run the setup. You can go with the default. Min RAM 32gb. Never tested on lower as the model you choose has to fit in the system RAM. Maybe it would work on 16gb but never tested.

The VRAM target is asked first. An 8 GiB target (`8g`) is not offered the Q8 builds.
Choose the model only:
   1) qwen38: dense hybrid - Qwen3.8-27B-UD-Q4_K_M.gguf, 15.4 GiB [Q: q4k_m]
   2) qwen36: MoE - Qwen3.6-35B-A3B-UD-Q4_K_M.gguf, 20.6 GiB [Q: q4k_m]
   3) flint: SWA MoE - flint-UD-Q5_K_XL.gguf, 27.9 GiB [Q: q5k_xl]
   4) qwen38: dense hybrid - Qwen3.8-27B-UD-Q5_K_XL.gguf, 19.4 GiB [Q: q5k_xl (alt)]
   5) qwen36: MoE - Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf, 24.7 GiB [Q: q5k_xl (alt)]
   6) qwen36: MoE + MTP - Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf, 36.4 GiB [Q: q8k_xl (alt)]
   7) apex35: MoE + MTP - Apex-35B-V1.0-Q5_K_M.gguf, 23.6 GiB [Q: q5k_m]
   8) qwen4: MoE - Qwen4-35B-A3B-UD-Q4_K_M (2 files), 32.8 GiB [Q: q4k_m (alt)]
   9) qwen4: MoE - Qwen4-35B-A3B-UD-Q4_K_XL (2 files), 33.8 GiB [Q: q4k_xl]  (default)
  10) qwen4: MoE - Qwen4-35B-A3B-UD-IQ4_XS (2 files), 29.8 GiB [Q: iq4_xs (alt)]
  11) qwen4: MoE - Qwen4-35B-A3B-UD-Q8_K_XL (2 files), 58.0 GiB [Q: q8k_xl (alt)]

Qwen4 has settings for `8g` and `full` only, measured on other builds of the same model (docs/SETUP.md).

You should not see a difference in speed between Q4 and Q5 models , the main difference is how much free RAM will it leave when loaded for your needs. 

## What it does

- Weights of the target model stay in host RAM. The routed expert banks are
  large (about 432 MiB per layer for Qwen3.6-35B-A3B, about 17 GiB in total),
  so they cannot all live on an 8 GiB budget.
- `--hybrid-moe` keeps the experts on the host, keeps a VRAM cache of the
  experts used most, and runs the cold ones on the CPU.
- `--lm-prefill` runs a long prompt layer by layer, so each layer's expert bank is
  copied once per batch instead of once per micro-batch.
- A keep-free margin (`-fitt 16000`) leaves 16,000 MiB of the 24 GiB card free
  for other work. The rest is the budget the server may use.

## Status

Best configuration measured so far, called G42 in the record:

| Measurement | Result | Source |
|---|---|---|
| Token generation vs stock `llama-server`, same flags, 4k / 24k / 100k context | 3.0x to 3.7x | G31 entry |
| Prompt processing vs stock, same flags | 3.65x to 4.11x | G31 entry |
| Request wall time, fixture A, G42 against its baseline BASE (the configuration before G42) | 4.84 s to 3.66 s (0.755x) | G42 entry |

These numbers were measured on a 24 GiB RTX 5090 Laptop GPU with the 16,000 MiB
keep-free margin applied. That is not a physical 8 GiB card.

Limits:
- Only `-np 1` for the newest prefill features. `-np 2` works for the earlier
  layer-major prefill but with declines under concurrency.
- Qwen3.5/3.6 MoE only, q8_0 KV only, CUDA only. The record above was measured on
  Windows; a Linux build and measurements on a GTX 1070 are in
  [docs/guide/LINUX-PASCAL.md](docs/guide/LINUX-PASCAL.md).
- `--lm-prefill` acts only on prompt batches of 1,024 tokens or more, so small
  turns are not helped. Decoding is handled by `--hybrid-moe`. See
  [DESIGN](docs/guide/DESIGN.md#6-limits) for the full list.



| Document | Read it for |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | The setup wizard: flags, exit codes, recipes, troubleshooting |
| [docs/guide/USAGE.md](docs/guide/USAGE.md) | Build, run, first request, measuring, troubleshooting |
| [docs/guide/LINUX-PASCAL.md](docs/guide/LINUX-PASCAL.md) | Building and running on Linux, and the measured prefill and decode work on a GTX 1070 (8 GiB, no tensor cores) |
| [docs/guide/DESIGN.md](docs/guide/DESIGN.md) | Why it is built this way, what is on by default, current state and limits |
| [docs/guide/PARAMETERS.md](docs/guide/PARAMETERS.md) | Every flag and environment variable, defaults, profiles |
| [docs/reference/LEDGER.md](docs/reference/LEDGER.md) | What was tried, what worked, what did not and why. Read before proposing an optimization |
| [docs/reference/HISTORY.md](docs/reference/HISTORY.md) | Where each older branch, fork and folder went |
| [docs/reference/README.md](docs/reference/README.md) | Index of the large reference material (generated indexes, plans, specs) |
| [AGENTS.md](AGENTS.md) | Rules for agents working in this repository (GPU lock, provenance, evidence) |

## Qwen 4: this build vs mainline llama.cpp

Measured single runs of prompt processing (PP) and token generation (TG), for this build and for mainline llama.cpp. One run per point, no repeats. Runs are grouped by workload, so each group compares the same task on both engines. The ratios are arithmetic on those runs and are **uncertified**: no pre-registered contract, no repeats, and the launch flags and prompt text were not recorded (see caveats).

| Group | Workload | Mainline run | This build run |
|---|---|---|---|
| <500 tokens | One-sentence prompt: explain the DFS algorithm | M4 (11 tokens) | P1 (360 tokens) |
| ~20k tokens | Build a web-app program that explains DFS, from the same file | M1 (21,095 tokens) | P2 (20,746 tokens) |
| ~50k tokens | Summarize a quarter of the Frankenstein book | M2 (51,920 tokens) | P3 (51,886 tokens) |
| ~100k tokens | Summarize half of the Frankenstein book in 3 paragraphs | M3 (99,860 tokens) | P4 (99,861 tokens) |
| ~200k tokens (bonus) | Full Frankenstein book | none | P5 (197,729 tokens) |

### Charts

Chart 1, prompt processing (log scale):

![Qwen 4 prompt processing tok/s by workload group, this build vs mainline llama.cpp. Measured single runs, one per point, log scale.](docs/img/qwen4-pp-line.svg)

Chart 2, token generation (linear scale from 0):

![Qwen 4 token generation tok/s by workload group, this build vs mainline llama.cpp. Measured single runs, one per point.](docs/img/qwen4-tg-line.svg)

Both charts plot the source table below; every value in them is in that table, rounded to whole numbers. Chart files: [docs/img/qwen4-pp-line.svg](docs/img/qwen4-pp-line.svg) and [docs/img/qwen4-tg-line.svg](docs/img/qwen4-tg-line.svg).

Terms: **PP** (prompt processing, also prefill) is reading the input prompt. **TG** (token generation, also decode) is writing the output one token at a time. **tok/s** is tokens per second; higher is faster. **KV cache** is the attention memory kept per token; **q8_0** is its 8-bit storage type. **ms** is milliseconds.

### Setup

| Item | Value | Where it comes from |
|---|---|---|
| Model | Qwen 4, UD Q8_K_XL quant | Run notes. GGUF file name not recorded. |
| Context | 262,000 tokens | Run notes |
| KV cache | q8_0, both engines | Run notes |
| Card | 24 GB VRAM | Run notes |
| GPU | NVIDIA GeForce RTX 5090, 24,463 MiB VRAM | [docs/AGENT_ENVIRONMENT.md](docs/AGENT_ENVIRONMENT.md). The timing logs do not name the GPU, so this is assumed, not verified. |
| Launch flags, prompt text, mainline llama.cpp commit, this build's flags | Not recorded | Not in the timing data |

### Source table

Copied from the `llama-server` `print_timing` lines, one measured run per row, sorted by group, and rounded to whole numbers (tok/s, ms and token counts). M = mainline llama.cpp, P = this build.

| Run | Group | Engine | Prompt tok | PP ms | PP tok/s | Gen tok | Gen ms | TG tok/s | Total ms (total tok) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| M4 | <500 | mainline | 11 | 345 | 32 | 833 | 21,477 | 39 | 21,822 (844) |
| P1 | <500 | this build | 360 | 5,399 | 67 | 806 | 6,948 | 116 | 12,347 (1,166) |
| M1 | ~20k | mainline | 21,095 | 83,683 | 252 | 7,698 | 200,554 | 38 | 284,236 (28,793) |
| P2 | ~20k | this build | 20,746 | 9,309 | 2,229 | 7,856 | 70,201 | 112 | 79,510 (28,602) |
| M2 | ~50k | mainline | 51,920 | 158,972 | 327 | 733 | 21,042 | 35 | 180,015 (52,653) |
| P3 | ~50k | this build | 51,886 | 13,906 | 3,731 | 641 | 5,974 | 107 | 19,880 (52,527) |
| M3 | ~100k | mainline | 99,860 | 297,207 | 336 | 794 | 22,396 | 35 | 319,603 (100,654) |
| P4 | ~100k | this build | 99,861 | 26,498 | 3,769 | 661 | 6,850 | 96 | 33,348 (100,522) |
| P5 | ~200k (bonus) | this build | 197,729 | 56,833 | 3,479 | 1,414 | 18,092 | 78 | 74,925 (199,143) |

### Ratios

Derived from the source table, uncertified. Each ratio is computed from the logged values and rounded to a whole number, and sits beside its two numbers: this build first, mainline second. Ratio = this build / mainline.

PP:

| Group | Mainline | This build | Ratio |
|---|---|---|---|
| <500 tokens (prompt sizes differ, see caveats) | 32 tok/s (M4, 11 tok) | 67 tok/s (P1, 360 tok) | **2x** (67 / 32) |
| ~20k tokens | 252 tok/s (M1, 21,095 tok) | 2,229 tok/s (P2, 20,746 tok) | **9x** (2,229 / 252) |
| ~50k tokens | 327 tok/s (M2, 51,920 tok) | 3,731 tok/s (P3, 51,886 tok) | **11x** (3,731 / 327) |
| ~100k tokens | 336 tok/s (M3, 99,860 tok) | 3,769 tok/s (P4, 99,861 tok) | **11x** (3,769 / 336) |
| ~200k tokens (bonus) | none | 3,479 tok/s (P5, 197,729 tok) | no ratio, no mainline run |

TG:

| Group | Mainline | This build | Ratio |
|---|---|---|---|
| <500 tokens | 39 tok/s (M4, 833 gen tok) | 116 tok/s (P1, 806 gen tok) | **3x** (116 / 39) |
| ~20k tokens | 38 tok/s (M1, 7,698 gen tok) | 112 tok/s (P2, 7,856 gen tok) | **3x** (112 / 38) |
| ~50k tokens | 35 tok/s (M2, 733 gen tok) | 107 tok/s (P3, 641 gen tok) | **3x** (107 / 35) |
| ~100k tokens | 35 tok/s (M3, 794 gen tok) | 96 tok/s (P4, 661 gen tok) | **3x** (96 / 35) |
| ~200k tokens (bonus) | none | 78 tok/s (P5, 1,414 gen tok) | no ratio, no mainline run |

### Caveats

- **Single runs.** Every figure is one run. No repeats, no variance, no confidence interval. Each ratio is one pair of runs. Small differences are not measured to be real.
- **Rounding.** Values are shown as whole numbers. The rounding hides the spread between the four TG ratios, so all four show as 3x. Ratios are computed before rounding.
- **Uncertified.** The repo's rule is that speedup claims need a pre-registered contract and a recorded run. These runs have neither. They are reported as measurements, not as validated speedups.
- **Not recorded.** The GGUF file name, the launch flags and the prompt text of each engine, the mainline llama.cpp commit, and this build's commit and flags. Because the prompt text is not recorded, it is not shown that both engines received the same input.
- **Hardware not named in the logs.** The GPU in the setup table comes from [docs/AGENT_ENVIRONMENT.md](docs/AGENT_ENVIRONMENT.md) and is assumed to be the card used. That file also says the GPU is shared by default and another process may hold VRAM. The logs do not say whether anything else was on the card during either run.
- **Grouping.** Runs are grouped by the workload in the table above and by rounded prompt size. Inside the ~20k, ~50k and ~100k groups the prompt sizes are approximately matched: M1 vs P2 is 21,095 vs 20,746 (349 tokens shorter for P2); M2 vs P3 is 51,920 vs 51,886 (34 tokens); M3 vs P4 is 99,860 vs 99,861 (1 token).
- **The <500 group does not have the same prompt length.** The run notes describe the same one-sentence task, but mainline ran 11 tokens and this build 360 tokens, a difference of 349 tokens. The cause was not checked (it may be template or system text that one engine counts and the other does not; this is not recorded). The PP ratio for this group therefore compares a 360-token prompt with an 11-token one and is not like-for-like. The TG ratio is closer, since both engines generated 806 to 833 tokens, but the prompts still differ.
- **The bonus group has no pair.** Only this build ran the full book (about 200,000 tokens). It is plotted for reference and has no ratio.
- **Generated lengths differ inside groups.** 833 vs 806 (<500); 7,698 vs 7,856 (~20k); 733 vs 641 (~50k); 794 vs 661 (~100k). The TG ratios compare decodes of different lengths.
- **Logged TG values are not exactly recomputable.** Gen tokens divided by gen ms gives a TG value that differs from the logged figure by less than 1 tok/s on some rows (P3: 641 tokens over 5,974 ms gives 107, logged 107). The table, charts and ratios use the logged values. Recomputed, the four TG ratios still round to 3x. The cause of the difference was not checked.
- **Log scale on the PP chart.** Equal vertical distances mean equal ratios, not equal differences. The value labels carry the numbers.
- **Throughput only.** Nothing here measures output quality, whether the two engines give the same answers, or correctness. A higher tok/s is not evidence that an answer is right.
- **No general claim.** These ratios describe these runs on this setup. They do not show a speedup for other prompts, models, cards or launch flags.

To turn these into certified numbers, the runs need a pre-registered contract, repeated runs under [tools/with-gpu-lock.ps1](tools/with-gpu-lock.ps1), and recorded commands, flags, prompt text and model file identity.

## Repository layout

```
AGENTS.md              rules for agents, measured gotchas
docs/guide/            main documentation (usage, design, parameters)
docs/reference/        ledger, history, generated indexes
docs/currentstate.md   dated record of every experiment (newest entries first)
docs/currentstate/     older entries, split into shards
docs/plans/            plans, contracts and results for each workstream
docs/*-sdd.md          design documents (layer residency, Qwen3.8 streaming)
tools/                 harnesses, checkers, GPU lock wrapper, provenance tools
third_party/llama.cpp/ the vendored fork (see third_party/README.md)
archive/               git-ignored: old branch bundles and evidence (not published)
releases/              git-ignored: prebuilt binaries from earlier builds
build/                 git-ignored: build trees and verdicts
```

## Rules that apply to every change

- GPU jobs run under `tools/with-gpu-lock.ps1`, which takes a shared named mutex
  so one project at a time uses the card.
- Default llama.cpp behaviour must not change unless a flag is given. Every new
  feature is opt-in.
- Speedups and quality claims need a pre-registered contract and a recorded run.
  Results without that are recorded as uncertified.
- Record every experiment in `docs/currentstate.md` with its outcome, including
  the ones that failed.
