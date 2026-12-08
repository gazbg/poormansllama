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
