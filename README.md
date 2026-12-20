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
([`pml-b318`](docs/release/pml-b318.md), no compiler needed) or compile it here.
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

## Qwen 4: this build vs mainline llama.cpp vs Strata ultra

Measured single runs of prompt processing (PP) and token generation (TG) for three engine setups: this build at two quantizations (UD Q4 K XL and UD Q8 K XL), mainline llama.cpp (UD Q4 K XL), and Strata ultra (quant not stated). One run per point, no repeats. Runs are grouped by workload, so each group compares one task across setups. The ratios and charts are arithmetic on those runs and are **uncertified**: there is no pre-registered contract, no repeats, and the launch flags and prompt text were not recorded (see caveats).

**Source of the charts.** The raw benchmark text is [docs/benchmarks/qwen4-benchmark-llm.txt](docs/benchmarks/qwen4-benchmark-llm.txt), copied unchanged. [docs/benchmarks/qwen4-runs.csv](docs/benchmarks/qwen4-runs.csv) has one row per run; the RTX 5090 and Strata rows are copied from that text, with the raw line numbers in `source_lines`. The charts and the tables below are generated from the CSV by [tools/perf-charts/qwen4_perf_charts.py](tools/perf-charts/qwen4_perf_charts.py). Its `--check` mode re-matches all 35 rows against their raw lines: the 15 logged RTX 5090 rows on every value, the 5 Strata rows on their displayed values, and the 15 [GTX 1070 rows](#qwen-4-on-one-gtx-1070-linux) against their raw records.

**Re-measuring.** `python tools/perf-charts/bench_server.py --kv q4,q5,q8` starts your `run-server` script once per KV cache type (with context checkpoints and prompt caching off), sends the five prompts (files in [tools/perf-charts/prompts/](tools/perf-charts/prompts/)) and updates the CSV; a server that already runs on `--host`/`--port` (default localhost:8090) is used as it is. Then run the chart script again. The charts show the q8_0 rows. New rows are measured with a clean prefill, so their prefill speed is not directly comparable with the older hand-logged rows, which kept the server's default checkpoints.

| Group | Workload | Mainline Q4 | This build Q4 | This build Q8 | Strata ultra |
|---|---|---|---|---|---|
| <500 tokens | One-sentence prompt: explain the DFS algorithm | M4 (11 tokens) | P1 (360 tokens) | P8-1 (360 tokens) | S1 (232 tokens) |
| ~20k tokens | Build a web-app program that explains DFS, from the same file | M1 (21,095 tokens) | P2 (20,746 tokens) | P8-6 (20,746 tokens) | S2 (20,967 tokens) |
| ~50k tokens | Summarize a quarter of the Frankenstein book | M2 (51,920 tokens) | P3 (51,886 tokens) | P8-2 (51,886 tokens) | S3 (52,106 tokens) |
| ~100k tokens | Summarize half of the Frankenstein book in 3 paragraphs | M3 (99,860 tokens) | P4 (99,861 tokens) | P8-3 (99,861 tokens) | S4 (100,081 tokens) |
| ~200k tokens (bonus) | Full Frankenstein book | none | P5 (197,729 tokens) | P8-4 (197,729 tokens) | S5 (197,949 tokens) |

The workload column describes the mainline and this-build Q4 runs, as given in the run notes. Strata's prompts were matched to the others by size only; its prompt text was not given. Inside each group the prompt sizes agree within 2%. The <500 Q8 point is P8-1, the 360-token run, matched to P1 by length (an inference; the prompt text is not recorded). A second Q8 run of 4 tokens (P8-5) is in the source table only. The ~20k Q8 run (P8-6) has the same prompt length as P2, 20,746 tokens, which suggests the same prompt; the prompt text is not recorded. There is no mainline Q8 run at any length.

### Charts

Chart 1, prompt processing (PP), tok/s, log scale:

![Qwen 4 prompt processing tok/s by workload group: this build Q4 and Q8, mainline llama.cpp Q4 and Strata ultra. Measured single runs, one per point, log scale.](docs/img/qwen4-pp-line.svg)

Chart 2, token generation (TG), tok/s, linear scale from 0:

![Qwen 4 token generation tok/s by workload group: this build Q4 and Q8, mainline llama.cpp Q4 and Strata ultra. Measured single runs, one per point.](docs/img/qwen4-tg-line.svg)

Chart 3, prefill time, seconds to process the prompt, log scale:

![Qwen 4 prefill time in seconds by workload group: this build Q4 and Q8, mainline llama.cpp Q4 and Strata ultra. Measured single runs, log scale, lower is faster.](docs/img/qwen4-pp-time-line.svg)

Chart 4, decode time, seconds to generate each run's output, log scale:

![Qwen 4 decode time in seconds by workload group: this build Q4 and Q8, mainline llama.cpp Q4 and Strata ultra. Measured single runs, log scale, lower is faster.](docs/img/qwen4-tg-time-line.svg)

Q8 is drawn as a dashed cyan line, Q4 as a solid teal line. Every value in the charts is in the source table. Speeds are rounded to whole numbers; times are shown to two decimals below 1 s, one decimal below 10 s, and whole seconds above that.

Terms: **PP** (prompt processing, also prefill) is reading the input prompt. **TG** (token generation, also decode) is writing the output one token at a time. **tok/s** is tokens per second; higher is faster. **Time** is the wall time of that phase in seconds; lower is faster. **Gen** is the number of generated tokens in a run. **Q4 / Q8** is the weight quantization of the model file (UD Q4 K XL, UD Q8 K XL). **KV cache** is the attention memory kept per token; **q8_0** is its 8-bit storage type. **Log scale** spaces the points by ratio, so equal vertical distances mean equal ratios. **ms** is milliseconds; **s** is seconds.

### Setup

| Item | Value | Where it comes from |
|---|---|---|
| Model, mainline and this build Q4 | Qwen 4, UD Q4 K XL | Log headings (`## UD Q4 K XL`). GGUF file name not recorded. |
| Model, this build Q8 | Qwen 4, UD Q8 K XL | Log heading (`## UD Q8 K XL quant`). GGUF file name not recorded. |
| Model, Strata ultra | Qwen 4 (run label); quant not stated | Paste heading `## Strata ultra quant` names no quant |
| Context | 262,000 tokens (mainline and this build) | Log headers (`context 262000`). Strata: not given. |
| KV cache | q8_0 (mainline and this build) | Log headers (`kv q8`). Strata: not given. |
| Card | 24 GB VRAM (mainline and this build) | Log headers (`on 24 vram`). Strata: not given. |
| GPU | NVIDIA GeForce RTX 5090, 24,463 MiB VRAM | [docs/AGENT_ENVIRONMENT.md](docs/AGENT_ENVIRONMENT.md). The timing logs do not name the GPU, so this is assumed, not verified. |
| Not recorded | Launch flags, prompt text, mainline and this-build commits and flags, Strata's model file, context, KV type, flags, build and hardware | Not in the logs or the paste |

An earlier version of this section listed UD Q8_K_XL for every run. The logs show UD Q4 K XL for the mainline runs and this build's main runs; UD Q8 K XL appears only in this build's Q8 runs.

### Source table

Every RTX 5090 and Strata row of [docs/benchmarks/qwen4-runs.csv](docs/benchmarks/qwen4-runs.csv), including the one Q8 run that is not charted. Times: mainline and this build are the logged milliseconds divided by 1,000; Strata times are as displayed by its timer (whole seconds). One measured run per row. `Charted` marks the points in the charts. Strata's totals were not given.

| Run | Group | Engine | Quant | Prompt tok | PP time (s) | PP tok/s | Gen tok | TG time (s) | TG tok/s | Total time (s) | Total tok | Charted |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| M4 | <500 | mainline | UD Q4 K XL | 11 | 0.34466 | 31.92 | 833 | 21.47688 | 38.74 | 21.82 | 844 | yes |
| M1 | ~20k | mainline | UD Q4 K XL | 21,095 | 83.68265 | 252.08 | 7,698 | 200.55353 | 38.38 | 284.24 | 28,793 | yes |
| M2 | ~50k | mainline | UD Q4 K XL | 51,920 | 158.97233 | 326.60 | 733 | 21.04221 | 34.79 | 180.01 | 52,653 | yes |
| M3 | ~100k | mainline | UD Q4 K XL | 99,860 | 297.20667 | 336.00 | 794 | 22.39649 | 35.41 | 319.60 | 100,654 | yes |
| P1 | <500 | this build | UD Q4 K XL | 360 | 5.39913 | 66.68 | 806 | 6.94811 | 115.86 | 12.35 | 1,166 | yes |
| P2 | ~20k | this build | UD Q4 K XL | 20,746 | 9.30894 | 2,228.61 | 7,856 | 70.20062 | 111.89 | 79.51 | 28,602 | yes |
| P3 | ~50k | this build | UD Q4 K XL | 51,886 | 13.90608 | 3,731.17 | 641 | 5.97379 | 107.13 | 19.88 | 52,527 | yes |
| P4 | ~100k | this build | UD Q4 K XL | 99,861 | 26.49805 | 3,768.62 | 661 | 6.85001 | 96.35 | 33.35 | 100,522 | yes |
| P5 | ~200k | this build | UD Q4 K XL | 197,729 | 56.83252 | 3,479.15 | 1,414 | 18.09201 | 78.10 | 74.92 | 199,143 | yes |
| P8-1 | <500 | this build | UD Q8 K XL | 360 | 3.67353 | 98.00 | 749 | 9.56283 | 78.22 | 13.24 | 1,109 | yes |
| P8-2 | ~50k | this build | UD Q8 K XL | 51,886 | 17.09371 | 3,035.39 | 832 | 11.06734 | 75.09 | 28.16 | 52,718 | yes |
| P8-3 | ~100k | this build | UD Q8 K XL | 99,861 | 33.42262 | 2,987.83 | 642 | 9.29261 | 68.98 | 42.72 | 100,503 | yes |
| P8-4 | ~200k | this build | UD Q8 K XL | 197,729 | 62.08948 | 3,184.58 | 1,038 | 17.37206 | 59.69 | 79.46 | 198,767 | yes |
| P8-5 | <500 | this build | UD Q8 K XL | 4 | 0.34585 | 11.57 | 669 | 8.20793 | 81.38 | 8.55 | 673 | no |
| P8-6 | ~20k | this build | UD Q8 K XL | 20,746 | 7.90466 | 2,624.53 | 702 | 9.09006 | 77.12 | 16.99 | 21,448 | yes |
| S1 | <500 | strata ultra | not stated | 232 | 0.6 | 400.55 | 713 | 12 | 59.00 | not given | not given | yes |
| S2 | ~20k | strata ultra | not stated | 20,967 | 22 | 923.91 | 7,669 | 165 | 46.22 | not given | not given | yes |
| S3 | ~50k | strata ultra | not stated | 52,106 | 28 | 1,839.04 | 876 | 10 | 86.06 | not given | not given | yes |
| S4 | ~100k | strata ultra | not stated | 100,081 | 51 | 1,931.04 | 485 | 6.7 | 72.67 | not given | not given | yes |
| S5 | ~200k | strata ultra | not stated | 197,949 | 104 | 1,895.13 | 911 | 11 | 79.03 | not given | not given | yes |

### Ratios

Ratio = the first setup divided by the second, computed from the charted runs before rounding. Uncertified; each ratio is one pair of runs.

**PP (tok/s)**

| Group | Mainline Q4 | Strata ultra | This build Q4 | This build Q8 | Q4 / mainline | Q4 / Strata | Q8 / Strata | Q8 / Q4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| <500 tok | 32 | 401 | 67 | 98 | 2.1x | 0.17x | 0.24x | 1.5x |
| ~20k tok | 252 | 924 | 2,229 | 2,625 | 8.8x | 2.4x | 2.8x | 1.2x |
| ~50k tok | 327 | 1,839 | 3,731 | 3,035 | 11.4x | 2.0x | 1.7x | 0.81x |
| ~100k tok | 336 | 1,931 | 3,769 | 2,988 | 11.2x | 2.0x | 1.5x | 0.79x |
| ~200k tok | none | 1,895 | 3,479 | 3,185 | no pair | 1.8x | 1.7x | 0.92x |

**TG (tok/s)**

| Group | Mainline Q4 | Strata ultra | This build Q4 | This build Q8 | Q4 / mainline | Q4 / Strata | Q8 / Strata | Q8 / Q4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| <500 tok | 39 | 59 | 116 | 78 | 3.0x | 2.0x | 1.3x | 0.68x |
| ~20k tok | 38 | 46 | 112 | 77 | 2.9x | 2.4x | 1.7x | 0.69x |
| ~50k tok | 35 | 86 | 107 | 75 | 3.1x | 1.2x | 0.87x | 0.70x |
| ~100k tok | 35 | 73 | 96 | 69 | 2.7x | 1.3x | 0.95x | 0.72x |
| ~200k tok | none | 79 | 78 | 60 | no pair | 0.99x | 0.76x | 0.76x |

### What these runs show

Measured in these single runs only:

- **Prefill.** This build Q4 ran at 2.0x to 2.4x Strata's PP at 20k to 100k tokens and 1.8x at the 200k pair (3,479 against 1,895 tok/s). As times: 9.31 s against 22 s at ~20k, 13.91 s against 28 s at ~50k, 26.50 s against 51 s at ~100k, and 56.83 s against 104 s at ~200k. Q8 PP was 0.79x to 0.92x of Q4 at 50k to 200k, and 1.5x to 1.7x Strata's. At ~20k Q8 PP was 1.2x Q4's (2,625 against 2,229 tok/s) and 2.8x Strata's (one pair of runs each). At the <500 length Q8 was also faster than Q4 (98 against 67 tok/s, one pair of runs, not explained). That row is not like-for-like with Strata (232 tokens).
- **Decode.** This build Q4 TG was 1.2x to 2.4x Strata's at 20k to 100k tokens and level with it at 200k (78 against 79 tok/s). Q8 TG was 0.68x to 0.76x of Q4 in every group. Against Strata, Q8 was faster at <500 (1.3x) and ~20k (1.7x); at 50k, 100k and 200k it was 0.87x, 0.95x and 0.76x of Strata's TG. So the Q4 lead over Strata in decode does not carry over to Q8. At ~20k this build Q4 generated 7,856 tokens in 70.20 s, and Strata generated 7,669 tokens in 165 s. The Q8 run at ~20k generated 702 tokens in 9.09 s, so its decode time is not comparable with those two; compare tok/s instead (77 for Q8, 112 for Q4, 46 for Strata).
- **Mainline** runs at 35 to 38 tok/s TG and 252 to 336 tok/s PP in the 20k to 100k groups. No mainline Q8 was run, so the quant effect can be read only within this build.

### Caveats

- **Single runs.** Every figure is one run. No repeats, no variance, no confidence interval. Each ratio is one pair of runs; the Q8 / Q4 ratios are one pair per group, so they are not a measured quantization effect with error bars. Small differences are not measured to be real.
- **Rounding.** Speeds are shown as whole numbers; times as described above. Ratios are computed before rounding. The 0.99x at 200k is a difference of one tok/s in two single runs.
- **Uncertified.** The repo's rule is that speedup claims need a pre-registered contract and a recorded run. These runs have neither. They are reported as measurements, not as validated speedups.
- **Not recorded.** The GGUF file names, the launch flags and the prompt text of each run, the mainline and this-build commits and flags, and Strata's model file, context, KV type, flags, build and hardware. Because prompt text is not recorded, it is not shown that the setups received the same input.
- **Quantization is not matched across engines.** Mainline ran Q4 only, Strata's quant is not stated, and this build ran both Q4 and Q8. Comparisons with Strata therefore do not hold quantization fixed.
- **The Q8 <500 point.** The log has two Q8 runs at short length: the 360-token P8-1, charted, and a 4-token P8-5, in the table only. The 360-token run was chosen because P1 is also 360 tokens. Whether the two 360-token prompts are the same text is not recorded.
- **Strata figures come from a paste.** The paste's "7.669 tokens" for the ~20k run is read as 7,669 (a thousands separator). This is the only reading that fits its own timing: 7,669 tokens at 46.22 tok/s is 165.9 s, matching the displayed 2 min 45 s, while 7.669 tokens cannot take that long. Strata's times are whole seconds as displayed. Its displayed 22 s and 51 s are below tokens divided by tok/s (22.7 s and 51.8 s), so the display may truncate. The time charts use the displayed values. Not checked further.
- **Workload match.** Mainline, this-build and Strata prompt sizes in each group agree within 2%. The match is by size; Strata's prompt text was not given.
- **The <500 group does not have the same prompt length.** It is 11 tokens for mainline, 360 for this build Q4 and Q8, and 232 for Strata. The PP ratios for this group compare different prompts and are not like-for-like. The cause of the Strata-against-this-build PP gap at this length was not checked.
- **The bonus group has pairs for this build and Strata only.** P5 and S5 (and P8-4 at Q8) ran a full-book prompt of 197,729 to 197,949 tokens. There is still no mainline run at this size.
- **Generated lengths differ inside groups.** Gen counts are 833 / 806 / 749 / 713 (<500, mainline / this build Q4 / Q8 / Strata), 7,698 / 7,856 / 702 / 7,669 (~20k), 733 / 641 / 832 / 876 (~50k), 794 / 661 / 642 / 485 (~100k) and 1,414 / 1,038 / 911 (~200k, Q4 / Q8 / Strata). The TG time charts show the time to produce each run's output, so they are not per-token speeds; read speed from the tok/s charts.
- **Logged tok/s values are used as logged,** not recomputed from token counts and times. For P8-6 this matters: its eval line says 702 tokens, but its logged ms per token (12.97) and tok/s (77.12) equal 701 tokens over 9.09 s. 702 tokens would give 77.23 tok/s, 0.1% higher. The charts use the logged 77.12.
- **Log scale on the PP and time charts.** Equal vertical distances mean equal ratios, not equal differences. The value labels carry the numbers. Some labels sit close to other lines where points cluster; the labels are placed to avoid overlap but a few are tight.
- **Throughput only.** Nothing here measures output quality, whether the setups give the same answers, or correctness. A higher tok/s is not evidence that an answer is right.
- **Hardware not named in the logs.** The GPU in the setup table comes from [docs/AGENT_ENVIRONMENT.md](docs/AGENT_ENVIRONMENT.md) and is assumed to be the card used. That file also says the GPU is shared by default and another process may hold VRAM. The logs do not say whether anything else was on the card during any run.
- **No general claim.** These ratios describe these runs on this setup. They do not show a speedup or a quantization effect for other prompts, models, cards or launch flags.

To turn these into certified numbers, the runs need a pre-registered contract, repeated runs under [tools/with-gpu-lock.ps1](tools/with-gpu-lock.ps1), and recorded commands, flags, prompt text, model file identity and, for Strata, its quant, build and hardware.

## Qwen 4 on one GTX 1070 (Linux)

This build, UD Q4 K XL (`Qwen4-35B-A3B-UD-Q4_K_XL`), three K/V cache types, 262,144 context, build `b775-cf046d4b`, 2026-12-14. Measured with [tools/perf-charts/bench_server.py](tools/perf-charts/bench_server.py): **one run per point**, uncertified. Each request was served by one GTX 1070 (8 GB); the hardware is as stated by the owner, and the server ran `--gpu-instances 2` on a two-card machine. These rows are **not** comparable with the RTX 5090 rows above and are not in the charts: other card, clean prefill (`--ctx-checkpoints 0 --cache-ram 0 --no-cache-prompt`) and, for the shortest group, another prompt.

| Group | Prompt tok | PP q4_0 | PP q5_0 | PP q8_0 | TG q4_0 | TG q5_0 | TG q8_0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| <500 | 24 | 45.13 | 46.04 | 46.86 | 28.47 | 29.28 | 28.73 |
| ~20k | 20,745 | 569.69 | 563.90 | 573.65 | 18.94 | 27.86 | 27.51 |
| ~50k | 51,864 | 578.18 | 489.08 | 558.24 | 13.90 | 28.25 | 27.55 |
| ~100k | 99,824 | 562.32 | 559.18 | 561.82 | 9.28 | 26.61 | 25.80 |
| ~200k | 197,638 | 515.82 | 519.32 | 498.94 | 5.45 | 23.63 | 22.26 |

PP = prompt processing, TG = token generation, both in tokens per second.

- **`q4_0` K/V decodes much slower as the context grows** (28.5 to 5.5 tok/s); `q5_0` and `q8_0` stay between 22 and 29. The likely cause, not profiled: the packed decode attention kernel takes `q8_0` and `q5_0` K/V only, not `q4_0`.
- **The 24-token prefill figure is fixed overhead**, not a throughput.
- **`q5_0` prefill at ~50k (489 tok/s) is below its neighbours**; one run, not explained.
- Generated lengths differ between K/V types (669 to 7,830 tokens), and output quality was not checked.

Raw records, with the full server flags, one line per prompt: [docs/benchmarks/raw/](docs/benchmarks/raw/). The rows are in [docs/benchmarks/qwen4-runs.csv](docs/benchmarks/qwen4-runs.csv) under engine `this build GTX 1070`. To measure again on that machine, pass the same name (`--engine "this build GTX 1070"`): with the default name `bench_server.py` **replaces** the RTX 5090 `this build` `q8_0` rows in the CSV.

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
