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

There is as wizard when you run the setup. You can go with the default. Min RAM 32gb. Never tested on lower as the model you choose has to fit in the system RAM. Maybe it would work on 16gb but never tested.

Choose the model only:
   1) qwen38: dense hybrid - Qwen3.8-27B-UD-Q4_K_M.gguf, 15.4 GiB [Q: q4k_m]
   2) qwen36: MoE - Qwen3.6-35B-A3B-UD-Q4_K_M.gguf, 20.6 GiB [Q: q4k_m] (default)
   3) flint: SWA MoE - flint-UD-Q5_K_XL.gguf, 27.9 GiB [Q: q5k_xl]
   4) qwen38: dense hybrid - Qwen3.8-27B-UD-Q5_K_XL.gguf, 19.4 GiB [Q: q5k_xl (alt)]
   5) qwen36: MoE - Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf, 24.7 GiB [Q: q5k_xl (alt)]
   6) qwen36: MoE + MTP - Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf, 36.4 GiB [Q: q8k_xl (alt)]
   7) apex35: MoE + MTP - Apex-35B-V1.0-Q5_K_M.gguf, 23.6 GiB [Q: q5k_m]
   8) qwen4: MoE - Qwen4-35B-A3B-UD-Q4_K_M (2 files), 32.8 GiB [Q: q4k_m]
   9) qwen4: MoE - Qwen4-35B-A3B-UD-Q4_K_XL (2 files), 33.8 GiB [Q: q4k_xl (alt)]
  10) qwen4: MoE - Qwen4-35B-A3B-UD-IQ4_XS (2 files), 29.8 GiB [Q: iq4_xs (alt)]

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

## Qwen 4: this build vs mainline llama.cpp vs Strata ultra

Measured single runs of prompt processing (PP) and token generation (TG) for three engines: this build, mainline llama.cpp, and Strata ultra. One run per point, no repeats. Runs are grouped by workload, so each group compares one task across engines. The ratios and charts are arithmetic on those runs and are **uncertified**: there is no pre-registered contract, no repeats, and the launch flags and prompt text were not recorded (see caveats).

Mainline and this build come from `llama-server` timing logs. Strata ultra's timings were pasted in by the owner, not taken from a log file in this repo, so they cannot be traced to a command or a file.

| Group | Workload | Mainline run | This build run | Strata ultra run |
|---|---|---|---|---|
| <500 tokens | One-sentence prompt: explain the DFS algorithm | M4 (11 tokens) | P1 (360 tokens) | S1 (232 tokens) |
| ~20k tokens | Build a web-app program that explains DFS, from the same file | M1 (21,095 tokens) | P2 (20,746 tokens) | S2 (20,967 tokens) |
| ~50k tokens | Summarize a quarter of the Frankenstein book | M2 (51,920 tokens) | P3 (51,886 tokens) | S3 (52,106 tokens) |
| ~100k tokens | Summarize half of the Frankenstein book in 3 paragraphs | M3 (99,860 tokens) | P4 (99,861 tokens) | S4 (100,081 tokens) |
| ~200k tokens (bonus) | Full Frankenstein book | none | P5 (197,729 tokens) | S5 (197,949 tokens) |

The workload column describes M and P. Strata's runs were matched to the other engines by prompt size only; its prompt text was not given. The bonus group now has a pair (P5 against S5), still with no mainline run.

### Charts

Chart 1, prompt processing (PP), tok/s, log scale:

![Qwen 4 prompt processing tok/s by workload group: this build, mainline llama.cpp and Strata ultra. Measured single runs, one per point, log scale.](docs/img/qwen4-pp-line.svg)

Chart 2, token generation (TG), tok/s, linear scale from 0:

![Qwen 4 token generation tok/s by workload group: this build, mainline llama.cpp and Strata ultra. Measured single runs, one per point.](docs/img/qwen4-tg-line.svg)

Chart 3, prefill time, seconds to process the prompt, log scale:

![Qwen 4 prefill time in seconds by workload group: this build, mainline llama.cpp and Strata ultra. Measured single runs, log scale, lower is faster.](docs/img/qwen4-pp-time-line.svg)

Chart 4, decode time, seconds to generate each run's output, log scale:

![Qwen 4 decode time in seconds by workload group: this build, mainline llama.cpp and Strata ultra. Measured single runs, log scale, lower is faster.](docs/img/qwen4-tg-time-line.svg)

The four charts are drawn from the source table below by [tools/perf-charts/qwen4_perf_charts.py](tools/perf-charts/qwen4_perf_charts.py), which also prints the ratios. Every value in them is in that table. Speeds are rounded to whole numbers; times are shown to two decimals below 1 s, one decimal below 10 s, and whole seconds above that.

Terms: **PP** (prompt processing, also prefill) is reading the input prompt. **TG** (token generation, also decode) is writing the output one token at a time. **tok/s** is tokens per second; higher is faster. **Time** is the wall time of that phase in seconds; lower is faster. **Gen** is the number of generated tokens in a run. **KV cache** is the attention memory kept per token; **q8_0** is its 8-bit storage type. **Log scale** spaces the points by ratio, so equal vertical distances mean equal ratios. **ms** is milliseconds; **s** is seconds.

### Setup

| Item | Value | Where it comes from |
|---|---|---|
| Model | Qwen 4, UD Q8_K_XL quant (M and P) | Run notes. GGUF file name not recorded. Strata: not given. |
| Context | 262,000 tokens (M and P) | Run notes. Strata: not given. |
| KV cache | q8_0 (M and P) | Run notes. Strata: not given. |
| Card | 24 GB VRAM (M and P) | Run notes. Strata: not given. |
| GPU | NVIDIA GeForce RTX 5090, 24,463 MiB VRAM | [docs/AGENT_ENVIRONMENT.md](docs/AGENT_ENVIRONMENT.md). The timing logs do not name the GPU, so this is assumed, not verified. Strata's GPU is not given. |
| Launch flags, prompt text, mainline commit, this build's commit and flags, Strata's model file, build and flags | Not recorded | Not in the timing logs or the Strata paste |

### Source table

M and P are copied from the `llama-server` `print_timing` lines, with the logged milliseconds divided by 1,000. S is copied from the Strata paste as displayed (whole seconds, so 22 s for 20,967 tokens). One measured run per row. M = mainline llama.cpp, P = this build, S = Strata ultra. Rounded to the precision shown.

| Run | Group | Engine | Prompt tok | PP time (s) | PP tok/s | Gen tok | TG time (s) | TG tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| M4 | <500 | mainline | 11 | 0.35 | 32 | 833 | 21.48 | 39 |
| P1 | <500 | this build | 360 | 5.40 | 67 | 806 | 6.95 | 116 |
| S1 | <500 | Strata ultra | 232 | 0.6 | 401 | 713 | 12 | 59 |
| M1 | ~20k | mainline | 21,095 | 83.68 | 252 | 7,698 | 200.55 | 38 |
| P2 | ~20k | this build | 20,746 | 9.31 | 2,229 | 7,856 | 70.20 | 112 |
| S2 | ~20k | Strata ultra | 20,967 | 22 | 924 | 7,669 | 165 | 46 |
| M2 | ~50k | mainline | 51,920 | 158.97 | 327 | 733 | 21.04 | 35 |
| P3 | ~50k | this build | 51,886 | 13.91 | 3,731 | 641 | 5.97 | 107 |
| S3 | ~50k | Strata ultra | 52,106 | 28 | 1,839 | 876 | 10 | 86 |
| M3 | ~100k | mainline | 99,860 | 297.21 | 336 | 794 | 22.40 | 35 |
| P4 | ~100k | this build | 99,861 | 26.50 | 3,769 | 661 | 6.85 | 96 |
| S4 | ~100k | Strata ultra | 100,081 | 51 | 1,931 | 485 | 6.7 | 73 |
| P5 | ~200k (bonus) | this build | 197,729 | 56.83 | 3,479 | 1,414 | 18.09 | 78 |
| S5 | ~200k (bonus) | Strata ultra | 197,949 | 104 | 1,895 | 911 | 11 | 79 |

### Ratios

Ratio = this build / the other engine, computed from the logged values before rounding. Uncertified; each ratio is one pair of runs.

PP (tok/s):

| Group | Mainline | Strata ultra | This build | This build / mainline | This build / Strata ultra |
|---|---|---|---|---|---|
| <500 tokens (prompt sizes differ, see caveats) | 32 (M4, 11 tok) | 401 (S1, 232 tok) | 67 (P1, 360 tok) | **2.1x** | **0.17x** |
| ~20k tokens | 252 (M1, 21,095 tok) | 924 (S2, 20,967 tok) | 2,229 (P2, 20,746 tok) | **8.8x** | **2.4x** |
| ~50k tokens | 327 (M2, 51,920 tok) | 1,839 (S3, 52,106 tok) | 3,731 (P3, 51,886 tok) | **11.4x** | **2.0x** |
| ~100k tokens | 336 (M3, 99,860 tok) | 1,931 (S4, 100,081 tok) | 3,769 (P4, 99,861 tok) | **11.2x** | **2.0x** |
| ~200k tokens (bonus) | none | 1,895 (S5, 197,949 tok) | 3,479 (P5, 197,729 tok) | no mainline run | **1.8x** |

TG (tok/s):

| Group | Mainline | Strata ultra | This build | This build / mainline | This build / Strata ultra |
|---|---|---|---|---|---|
| <500 tokens | 39 (M4, 833 gen) | 59 (S1, 713 gen) | 116 (P1, 806 gen) | **3.0x** | **2.0x** |
| ~20k tokens | 38 (M1, 7,698 gen) | 46 (S2, 7,669 gen) | 112 (P2, 7,856 gen) | **2.9x** | **2.4x** |
| ~50k tokens | 35 (M2, 733 gen) | 86 (S3, 876 gen) | 107 (P3, 641 gen) | **3.1x** | **1.2x** |
| ~100k tokens | 35 (M3, 794 gen) | 73 (S4, 485 gen) | 96 (P4, 661 gen) | **2.7x** | **1.3x** |
| ~200k tokens (bonus) | none | 79 (S5, 911 gen) | 78 (P5, 1,414 gen) | no mainline run | **0.99x** |

### What these runs show

Measured in these single runs only:

- **Prefill.** This build's PP was 2.0x to 2.4x Strata's at 20k to 100k tokens and 1.8x at the 200k pair. As times: 9.31 s against 22 s at ~20k, 13.91 s against 28 s at ~50k, 26.50 s against 51 s at ~100k, and 56.83 s against 104 s at ~200k. The <500 row is not like-for-like.
- **Decode.** This build's TG was 1.2x to 2.4x Strata's at 20k to 100k tokens and level with it at 200k (78 against 79 tok/s). At ~20k both engines generated about 7.7k to 7.9k tokens: P2 took 70.20 s, S2 took 165 s.
- **Mainline** stays at 35 to 38 tok/s TG and 252 to 336 tok/s PP in the 20k to 100k groups.

### Caveats

- **Single runs.** Every figure is one run. No repeats, no variance, no confidence interval. Each ratio is one pair of runs. Small differences are not measured to be real.
- **Rounding.** Speeds are shown as whole numbers; times as described above. Ratios are computed before rounding. The 0.99x at 200k is a difference of one tok/s in two single runs.
- **Uncertified.** The repo's rule is that speedup claims need a pre-registered contract and a recorded run. These runs have neither. They are reported as measurements, not as validated speedups.
- **Not recorded.** The GGUF file name, the launch flags and the prompt text of each engine, the mainline llama.cpp commit, this build's commit and flags, and Strata's model file, context, KV type, flags, build and hardware. Because prompt text is not recorded, it is not shown that the engines received the same input.
- **Strata figures come from a paste.** The paste's "7.669 tokens" for the ~20k run is read as 7,669 (a thousands separator). This is the only reading that fits its own timing: 7,669 tokens at 46.22 tok/s is 165.9 s, matching the displayed 2 min 45 s, while 7.669 tokens cannot take that long. Strata's times are whole seconds as displayed. Its displayed 22 s and 51 s are below tokens divided by tok/s (22.7 s and 51.8 s), so the display may truncate. The time charts use the displayed values. Not checked further.
- **Workload match.** M, P and S prompt sizes in each group are within 2% of each other. The match is by size; the prompt text of Strata was not given.
- **The <500 group does not have the same prompt length.** It is 11 tokens for M, 360 for P and 232 for S. The PP ratios for this group compare different prompts and are not like-for-like. Strata's 232-token run reached 401 tok/s and this build's 360-token run 67 tok/s; the cause of the gap was not checked, and the first run of a server may include warm-up (not recorded).
- **The bonus group has one pair.** P5 and S5 both ran a full-book prompt (197,729 and 197,949 tokens). There is still no mainline run at this size.
- **Generated lengths differ inside groups.** Gen counts are 833 / 806 / 713 (<500), 7,698 / 7,856 / 7,669 (~20k), 733 / 641 / 876 (~50k), 794 / 661 / 485 (~100k) and 1,414 / 911 (~200k, P and S). The TG time charts show the time to produce each run's output, so they are not per-token speeds; read speed from the tok/s charts.
- **Logged tok/s values are used as logged,** not recomputed from token counts and times.
- **Log scale on the PP and time charts.** Equal vertical distances mean equal ratios, not equal differences. The value labels carry the numbers.
- **Throughput only.** Nothing here measures output quality, whether the engines give the same answers, or correctness. A higher tok/s is not evidence that an answer is right.
- **Hardware not named in the logs.** The GPU in the setup table comes from [docs/AGENT_ENVIRONMENT.md](docs/AGENT_ENVIRONMENT.md) and is assumed to be the card used. That file also says the GPU is shared by default and another process may hold VRAM. The logs do not say whether anything else was on the card during any run.
- **No general claim.** These ratios describe these runs on this setup. They do not show a speedup for other prompts, models, cards or launch flags.

To turn these into certified numbers, the runs need a pre-registered contract, repeated runs under [tools/with-gpu-lock.ps1](tools/with-gpu-lock.ps1), and recorded commands, flags, prompt text, model file identity and, for Strata, its build and hardware.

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
