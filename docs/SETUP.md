# Setup wizard (`setup.ps1` / `setup.sh`)

A cross-platform setup wizard for this repository. It checks the local
environment, offers to install missing toolchain pieces, clones the repository
when run outside one, builds `llama-server` with the fork's required options,
asks for model / VRAM target / context, downloads the selected GGUF from
Hugging Face when it is not already on disk, and emits a ready-to-run
`run-server.ps1` / `run-server.sh` containing the **measured** launch command
for the chosen combination. It then offers to start the server.

Design: [docs/setup-wizard-sdd.md](setup-wizard-sdd.md) · Plan and acceptance:
[docs/plans/setup-wizard-plan.md](plans/setup-wizard-plan.md)

## Quick start

### Windows (PowerShell 5.1 or 7)

```powershell
git clone https://github.com/gazbg/poormansllama.git
cd poormansllama
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Interactive: it asks for model, VRAM target, and context, and confirms every
write (tool install, clone, download, run-script overwrite, server start).

### Install method (Windows)

The wizard asks first how to get `llama-server`:

1. **Download the prebuilt build** (`pml-b310`: Windows x64, CUDA 12.3; see
   [docs/release/pml-b310.md](release/pml-b310.md)). It needs git and the NVIDIA
   driver only. Two zips are fetched: this build, and the CUDA runtime from the
   llama.cpp release. Both are checked against pinned SHA-256 values before
   anything is extracted, then extracted into `build\llama-cuda\bin\Release`,
   the folder a compile writes to.
2. **Compile here** from `third_party\llama.cpp` (CMake, CUDA toolkit, MSVC).

Unattended: `-Install release` or `-Install compile`. Without the flag and with
`-NonInteractive`, the default is `release`. After a release install, a compile
rebuilds (the file `PML-RELEASE.txt` in that folder marks the binaries as a
release, so they count as stale). If a download or a hash check fails, the
wizard stops with exit 5 and prints the manual URL; it does not compile by itself.

Fully unattended (example: the R5 recipe, qwen3.6 MTP Q8_K_XL / full VRAM / 262k):

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -NonInteractive -YesInstall -Model qwen36 -Quant q8k_xl -Vram full -Context 262k
```

### Linux

```bash
git clone https://github.com/gazbg/poormansllama.git
cd poormansllama
bash setup.sh                 # interactive
# or unattended:
bash setup.sh --non-interactive --yes-install --model qwen36 --vram full --context 262k
```

Run the wizard from outside a checkout and it clones the repository itself
(`-CloneDir` / `--clone-dir` picks the target; default
`%LOCALAPPDATA%\llama-setup` on Windows, `~/poormansllama` on Linux).

## What it does, in order

1. **Environment check** — git, CMake, CUDA toolkit, C++ toolchain (MSVC on
   Windows / g++ on Linux), `nvidia-smi` (GPU + driver), RAM. Missing pieces
   are offered as an install (winget on Windows, apt on Linux) behind a single
   y/n, then re-checked. **The NVIDIA driver is never auto-installed** — a
   missing GPU/driver is fatal with manual guidance (exit 2).
2. **Repository** — uses the checkout the wizard is running in, or clones
   (default `--depth 1`, branch `claude/flint-support`). If the branch is not
   on the remote (in-flight work), it falls back to the remote default branch
   and tells you; the flag-capability check below then decides which rows the
   resulting binary can run.
3. **Settings (asked BEFORE anything heavy runs)** — the VRAM target first
   (Windows: asked right after the install method), then the model + quant
   (qwen38 / qwen36 / flint / apex35 / qwen4, each in its default quant or an alt build: `q5k_xl`, `q8k_xl`, for apex35 `q5k_m`, for qwen4 `q4k_m`, `q4k_xl` (default), `iq4_xs`, `q8k_xl`,
   via `-Quant`/`--quant`; an `8g` target is not offered the Q8 builds, and `-Quant q8k_xl` with `-Vram 8g` exits 1),
   the local model path (other `*.gguf` files in the directory are offered), a disk-space check, and the
   context. **An unmeasured model/VRAM/context combination is refused HERE
   (exit 3) — no build and no download have started yet.** Small-VRAM rows
   print a warning on a card that is bigger than the one they were measured
   on; they are never refused.
4. **Build + download (in parallel)** — `llama-server` with `GGML_CUDA=ON`
   and `LLAMA_LAYER_STREAMING=ON` into `build/llama-cuda/` (Windows: MSVC via
   the detected VS instance; Linux: CUDA arch list detected from
   `nvidia-smi`, refused when unknown) runs at the same time as the model
   download from Hugging Face (resumable; partial data kept on interruption;
   the `HF_TOKEN` env var is honored and never printed). One combined status
   line tracks both; the first hard failure stops the other leg (build
   failure → exit 4, download failure → exit 5, Ctrl-C → exit 6 with the
   `.part` kept). Skipped when the binary is newer than the sources
   (`-FullBuild` forces a rebuild); if the model file is already on disk only
   the build runs, and vice versa. Build logs:
   `build/llama-cuda/setup-wizard-cmake-*.log`.
5. **Flag-capability gate** — every `--flag` of the chosen row must appear in
   the built binary's `--help` (host-only; refuses rows the binary cannot run).
6. **Emit** — `run-server.ps1` / `run-server.sh` in the repository root: the
   row's flags verbatim with only the model path, bind default, and port
   substituted; one-generation `run-server.last.*` backup; server log under
   `build/llama-cuda/server-<row>.log`. Re-running the wizard on the same day
   rewrites the file byte-identically.
7. **Start?** — asks whether to start the server now (or `-NoStart`).

## Models (SDD table D7/D13/D19)

Flat (model, quant) table; `-Model` picks the model, `-Quant`/`--quant`
(`q4k_m`, `q5k_xl`, `q8k_xl`; apex35: `q5k_m`; qwen4: `q4k_m`, `q4k_xl`, `iq4_xs`, `q8k_xl`) picks the quant (default = the model's
default entry; qwen4's default is `q4k_xl`), and numeric picks `1-11` address the rows directly:

| #  | key    | quant       | Hugging Face repo            | file                                | size    | type        |
|----|--------|-------------|------------------------------|-------------------------------------|---------|-------------|
| 1  | qwen38 | q4k_m (def) | unsloth/Qwen3.8-27B-GGUF     | Qwen3.8-27B-UD-Q4_K_M.gguf          | 15.4 GiB| dense       |
| 2  | qwen36 | q4k_m (def) | unsloth/Qwen3.6-35B-A3B-GGUF | Qwen3.6-35B-A3B-UD-Q4_K_M.gguf      | 20.6 GiB| MoE (A3B)   |
| 3  | flint  | q5k_xl (only)| unsloth/flint-GGUF          | flint-UD-Q5_K_XL.gguf               | 27.9 GiB| SWA MoE     |
| 4  | qwen38 | q5k_xl (alt)| unsloth/Qwen3.8-27B-GGUF     | Qwen3.8-27B-UD-Q5_K_XL.gguf         | 19.4 GiB| dense       |
| 5  | qwen36 | q5k_xl (alt)| unsloth/Qwen3.6-35B-A3B-GGUF | Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf     | 24.7 GiB| MoE (A3B)   |
| 6  | qwen36 | q8k_xl (alt, MTP)| unsloth/Qwen3.6-35B-A3B-MTP-GGUF | Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf | 36.4 GiB| MoE (A3B) + MTP head |
| 7  | apex35 | q5k_m (def) | Apexintelligence-AI/Apex-35B-V1.0-GGUF | Apex-35B-V1.0-Q5_K_M.gguf   | 23.6 GiB| MoE (qwen35moe) + MTP head |
| 8  | qwen4  | q4k_m (alt) | unsloth/Qwen4-35B-A3B-GGUF   | UD-Q4_K_M/ (2 files)                | 32.8 GiB| MoE (qwen4exp) |
| 9  | qwen4  | q4k_xl (def)| unsloth/Qwen4-35B-A3B-GGUF   | UD-Q4_K_XL/ (2 files)               | 33.8 GiB| MoE (qwen4exp) |
| 10 | qwen4  | iq4_xs (alt)| unsloth/Qwen4-35B-A3B-GGUF   | UD-IQ4_XS/ (2 files)                | 29.8 GiB| MoE (qwen4exp) |
| 11 | qwen4  | q8k_xl (alt; not offered at 8g)| unsloth/Qwen4-35B-A3B-GGUF | UD-Q8_K_XL/ (2 files) | 58.0 GiB| MoE (qwen4exp) |

A Qwen4 build is split into two files; both are downloaded into `models/qwen4/<build>/` and the server is given the first.
The Q8_K_XL build is 58.0 GiB: it needs at least that much system RAM to stay out of disk reads (the wizard warns below it).
Under `-Vram 8g` the Q8 builds (qwen36 `q8k_xl` and qwen4 `q8k_xl`) are not offered.

Recipe rows are keyed on the MODEL only (their flags do not depend on the
quant) and were measured on the default entries; picking an alt quant prints
a note that the row's speed/VRAM numbers are for the default build. An
unknown quant for a model fails loudly with the available list.

`-ModelFile` / `--model-file` points at a local GGUF that is not the table
file (e.g. a different quant); the recipe is still chosen by `-Model`.

## Recipes (measured rows only)

| row | model  | VRAM | ctx  | measured on                          | note |
|-----|--------|------|------|--------------------------------------|------|
| R1  | qwen38 | full | 262k | RTX 5090 Laptop 24 GiB               | spec-MTP, dense layer-major pass |
| R2  | qwen38 | 16g  | 262k | RTX 5090 Laptop 24 GiB               | 48 host layers |
| R3  | qwen38 | 8g   | 128k | RTX 5090 Laptop 24 GiB (8 g budget)  | 64 host layers, `--lm-prefill-prearm always` |
| R4  | flint  | full | 262k | RTX 5090 Laptop 24 GiB               | hybrid MoE + 3-slot pass, binds 0.0.0.0 |
| R5  | qwen36 | full | 262k | RTX 5090 Laptop 24 GiB (q8k_xl MTP)  | PP 3600 t/s @50k, TG 77 t/s @50k (Windows, one MoE model) |
| R6  | qwen36 | 16g  | 262k | RTX 5090 Laptop 24 GiB (q8k_xl MTP)  | PP 2000 t/s, TG 51 t/s @200k (Windows, one MoE model) |
| R7  | qwen36 | 8g   | 262k | GTX 1070 8 GiB (q4k_m)               | PP 590 t/s, TG 33 t/s @20k (Windows, one MoE model) |
| R8  | qwen36 | 16g  | 262k | RTX 5090 Laptop 24 GiB (q4k_m, G42)  | TG 3.0-3.7x stock, PP 3.65-4.11x stock (USAGE.md) |
| R9  | apex35 | full | 262k | RTX 5090 Laptop 24 GiB (measured on Apex Q5_K_S, not on q5k_m) | TG ~100-110 tok/s, PP ~3,900 t/s at 20.7k (2026-11-09, Windows); 16g is refused (exit 3); 8g uses the shared MoE profile R7 (D24) |
| R7 (shared) | apex35 | 8g | 262k | 8 GiB card (q5k_m, Apex-35B-V1.0-Q5_K_M.gguf) | PP 537.42 t/s on a 51,885-token prompt (96.5 s), TG 30.88 t/s over 1,400 tokens (32.39 ms per token) (owner log, 2026-11-09, Linux; card model not recorded) |
| R10 | qwen4  | 8g   | 262k | 2 x GTX 1070 8 GiB, Linux (measured on UD-Q3_K_XL, none of the offered builds) | prefill 554-560 t/s at 100k, decode 23 t/s up to 100k and 15 t/s past 200k |
| R11 | qwen4  | full | 262k | RTX 5090 Laptop 24 GiB, Windows (measured on UD-Q8_K_XL) | 10-turn agent replay 46.3 s; decode +14% / +26% at 100k / 200k tokens from the sparse q8_0 read (UD-Q4_K_XL; builds from 2026-12-14 on, not the pml-b274 download). KV cache q5_0 since 2026-12-14 (q8_0 with the pml-b274 download); the replay ran with q8_0 |

**Qwen4 (D36)** has rows of its own and never takes the shared 8g profile; `16g` and `128k` are refused. None of the three offered builds has been run: read the two rows as the closest measured settings. The builds are 30-34 GiB and the experts and the embedding table stay in system RAM, so use a machine with more RAM than the file size (the wizard warns otherwise).

**8g is one profile for every MoE model (D24).** At the `8g` target, 262k, a MoE
model (qwen36, flint, apex35, and any added later without a row of its own: qwen4 has R10) takes R7 whatever its name
and whether or not it has its own benchmark; the wizard prints a warning that
R7's numbers were measured on qwen36 (GTX 1070); for apex35 q5k_m the wizard also
prints the owner's own run of that model through R7 (table above). `full` and `16g` keep their
per-model rows. 8g + 128k is still refused for a MoE model (R7 exists at 262k
only); dense models keep R3.

**KV cache: q5_0 (D43).** Every row except R3 writes a q5_0 K/V cache (`-ctk q5_0 -ctv q5_0`, and
`-ctkd` / `-ctvd` on the MTP rows). q5_0 takes about two thirds of the memory of q8_0. The speeds in
the table above were measured with q8_0 (R11: see its row). R3 keeps q4_0, which is smaller still.
The prebuilt pml-b310 download has the q5 kernels, so the wizard writes q5_0 there (the older pml-b274 had none and
got q8_0). To go back to q8_0, replace `q5_0` with `q8_0` in the generated command.

**Experts stay on the card (D44).** No MoE row passes `--hybrid-moe-prefill-free-all` any more: a layer-major pass shrinks the expert cache only by what it needs and copies the experts it keeps card to card. On a 24 GiB card this took an 8-request multi-turn test with Apex-35B from 42 s to 27 s. Every MoE row prepares the pass after each request (`--lm-prefill-prearm always`). `--lm-prefill-slots` stays: a pass needs a window that holds two layers' experts while it runs. With `--hybrid-moe-pool` the pool provides that window only when all layers of the file have the same expert shape; UD quants such as Qwen4's have three, so the window stays separate there.

Full flag text per row: the recipe tables in `setup.ps1` / `setup.sh` and
[docs/setup-wizard-sdd.md](setup-wizard-sdd.md) section 3.

## Exit codes

| code | meaning |
|------|---------|
| 0    | success (wizard finished; run script emitted when a recipe was chosen) |
| 1    | hard error (clone, build output missing, flag gate, unexpected) |
| 2    | environment not ready after the install attempt (incl. missing driver) |
| 3    | no measured recipe for the chosen model/VRAM/context |
| 4    | build failure (configure or compile) |
| 5    | model not found and download refused/failed; or a release zip or CUDA runtime zip failed its SHA-256 check (nothing extracted) |
| 6    | user abort (Ctrl-C / declined mandatory step) |

## Flags

PowerShell parameter names cannot contain hyphens, so `setup.ps1` uses
single-dash names; `setup.sh` uses conventional dashed names. Since 2026-11-05
(SDD D19) `setup.ps1` also accepts the dashed forms listed below - it
normalizes them up front, because PowerShell used to DROP hyphenated flags
silently (a `--dry-run` invocation ran for real and started the model
download); unrecognized arguments now fail loudly. `setup.sh` also fails
loudly on unknown options.

| purpose                    | setup.ps1      | setup.sh              |
|----------------------------|----------------|-----------------------|
| dry run (no writes)        | -DryRun        | --dry-run             |
| never ask                  | -NonInteractive| --non-interactive     |
| model key                  | -Model         | --model               |
| quant build                | -Quant         | --quant               |
| VRAM target                | -Vram          | --vram                |
| context                    | -Context       | --context             |
| port / bind                | -Port, -Bind   | --port, --host        |
| CUDA device (R5/R6/R7)     | -Device        | --device              |
| several cards (8g profiles R7 and R10, Linux only) | (not available) | --gpus 0,1 or all |
| model dir / explicit file  | -ModelDir, -ModelFile | --model-dir, --model-file |
| vision (every model but flint) | -NoVision, -MmprojFile | --no-vision, --mmproj-file |
| clone target / branch / url| -CloneDir, -Branch, -RepoUrl | --clone-dir, --branch, --repo-url |
| full clone / full build    | -FullClone, -FullBuild | --full-clone, --full-build |
| skip build / model / download | -SkipBuild, -SkipModel, -SkipDownload | --skip-build, --skip-model, --skip-download |
| allow auto-install (NI)    | -YesInstall    | --yes-install         |
| install method (Windows)   | -Install release\|compile | (not available) |
| release zips, test hooks (Windows) | -ReleaseZip, -CudartZip | (not available) |
| start / do not start       | -Start, -NoStart | (start asked), --no-start |
| HF token                   | -HfToken (or env HF_TOKEN) | --hf-token (or env HF_TOKEN) |
| CUDA arch (Linux)          | —              | --cuda-arch           |
| stop download at N MiB     | -MaxDownloadMib| --max-download-mib    |

`-SkipModel` still validates the recipe (exit 3 on an unmeasured combo); it
only skips model-file resolution and download. With `-SkipModel` and no
`-Model`, the wizard stops after environment + clone + build (exit 0).

## Vision support (every model that has a projector)

For every recipe row that does not already carry `--mmproj` the wizard asks "Vision support?" (default yes; `-NoVision` / `--no-vision` skips the question and the download). With vision on it fetches the model's projector, next to the model (or next to `-ModelFile`), and the emitted script defines `$mmproj` / `MMPROJ` and adds `--mmproj ... --mmproj-on-demand` to the measured flags: the projector then lives in host RAM and is on the GPU only while a request's images are encoded (docs/guide/PARAMETERS.md section 4.3, evidence in docs/plans/vision-on-demand-results.md). `-MmprojFile` / `--mmproj-file` uses a local projector instead (implies vision).

| Model | Projector | Taken from | Size |
|---|---|---|---|
| Qwen3.6-35B-A3B (Q4_K_M, Q5_K_XL) | `mmproj-BF16.gguf` | `unsloth/Qwen3.6-35B-A3B-GGUF` | 903 MB |
| Qwen3.6-35B-A3B + MTP (Q8_K_XL) | `mmproj-BF16.gguf` | `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` | 903 MB |
| Qwen3.8-27B (Q4_K_M, Q5_K_XL) | `mmproj-BF16.gguf` | `unsloth/Qwen3.8-27B-GGUF` | 931 MB |
| Apex-35B-V1.0 (Q5_K_M) | `mmproj-Apexintelligence-AI_Apex-35B-V1.0-bf16.gguf` | `bartowski/Apexintelligence-AI_Apex-35B-V1.0-GGUF` (the model's own repo publishes none) | 903 MB |
| flint | none: a text-only model, no projector is published | - | - |

The MTP / draft rows are included (the Q8_K_XL MTP command ran with the projector). `--mmproj-on-demand` was measured on Qwen3.6-35B-A3B only (Apex-35B has the same architecture); on Qwen3.8 and Apex the emitted script says "vision on this model is NOT measured", and the first image request is the test: say no to the question, or remove the two vision flags from the script, to go back to text only. The vision flags are an addition to the measured row, not part of it (the emitted script says so).

## Response length cap (SDD D28)

The generated `run-server.ps1` / `run-server.sh` limits one response to 65000 new tokens by default: a `$maxTokens` (`MAX_TOKENS` in the shell script) = 65000 near the top, passed to the server as `-n`. It also caps the thinking tokens of one response at 12000 by default: a `$reasoningBudget` (`REASONING_BUDGET` in the shell script) = 12000 near the top, passed as `--reasoning-budget`; a request that sets `reasoning_budget_tokens` itself is not capped by it. Just before the server starts the script prints "max new tokens per response: 65000 (-n). Edit $maxTokens at the top of this script if you need more (a request that sets max_tokens itself overrides it)." Edit that one number if you need longer answers; `-n -1` removes the limit. A request that sends its own `max_tokens` is not capped by it. A recipe that already sets `-n` keeps its own value.

## Test hooks (not for daily use)

- `SETUP_WIZARD_FORCE_MISSING='cmake,git'` (env var, both platforms) makes the
  named tools report missing, to exercise the install path.
- `-MaxDownloadMib N` / `--max-download-mib N` stops the transfer at N MiB
  (the partial file is kept, so the next run resumes).

## Troubleshooting

- **"clone of branch 'claude/flint-support' failed … falling back to the
  remote default branch"** — the branch is unpublished (in-flight work). The
  wizard continues on `main` and the **flag-capability check** then refuses to
  emit rows whose flags the built binary does not know (`binary does not
  support row R4 flags: --lm-prefill-copy-piece …`). R1-R3, R8 work on
  `main`; R4-R7 need a build from a branch that contains the in-flight flags
  (`--lm-prefill-copy-piece`, the MTP and `--lm-prefill-fuse` flags).
- **VRAM warning on a big card** (e.g. choosing R7 on a 24 GiB card) — the row
  was measured on a smaller card with a keep-free margin; the wizard warns and
  proceeds. The `-fitt` value is MiB of VRAM the CUDA runtime must keep free.
- **Download interrupted** — re-run the wizard; the `.part` file resumes.
- **Linux: unknown GPU arch** — the wizard refuses to guess `-DGGL_CUDA_ARCH`;
  pass `--cuda-arch` (e.g. `--cuda-arch 75` for a GTX 1070).
- **Server start refused while another GPU workload runs on this machine** —
  the shared-GPU tools in this repository use the `Global\AI-GPU-EXCLUSIVE-v1`
  mutex (`tools/with-gpu-lock.ps1`). The emitted run script does not take it
  itself; run it when the card is free.

## FAQ

**How do I know the server works?** (USAGE.md section 5, verbatim)

```
curl http://127.0.0.1:8090/health
# {"status":"ok"}

curl http://127.0.0.1:8090/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen3.6-35b-a3b","messages":[{"role":"user","content":"Reply with exactly one word: pong"}],"max_tokens":64,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
```

(The `model` field may be any string; the server serves the loaded model.)

**I changed the emitted command by hand — will re-running the wizard kill it?**
No: the current `run-server.*` is moved to `run-server.last.*` first.

## Safety notes

- Downloads happen only from `huggingface.co` (model files) — the clone URL
  defaults to this repository's GitHub.
- Auto-install runs only the verified package set (winget: `Git.Git`,
  `Kitware.CMake`, `Nvidia.CUDA`, `Microsoft.VisualStudio.2022.BuildTools`;
  apt: `git`, `cmake`, `build-essential`, `nvidia-cuda-toolkit`) and only
  behind the explicit y/n (or `-YesInstall`).
- No firewall changes, no services, no driver installation, no registry edits
  beyond `core.longpaths` in the cloned repo.
- `HF_TOKEN` is read from the environment or `-HfToken`, used only for the
  download, never printed or written to files.

## Several GPUs (Linux, 8 GiB profile)

On a machine with two or more NVIDIA cards, `setup.sh` (interactive) lists them with the memory that is free right now and marks the cards that have room for the chosen profile (96% of the card size the row was measured on: 7,864 MiB free for `8g`). Pick one number for one card (`run-server.sh` then exports `CUDA_VISIBLE_DEVICES=n` so the server keeps no CUDA context on the other cards, and says `--device CUDA0`; `setup.ps1` still writes `--device CUDAn`), or several numbers (`0 1`) or `all` for one server instance per card inside the one server process (`--gpu-instances N`; each card has its own context window, `-np` counts per instance). The same choice without the menu: `--gpus 0,1` (or `all`); `--device N` keeps meaning one card; a non-interactive run without either keeps the automatic single-card pick. For several cards the script also exports `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=<the cards>`, so the numbers are the ones `nvidia-smi` shows.

Several cards are offered for the 8g profiles (R7 and, for Qwen4, R10) only: those are the configurations measured with two GTX 1070. With two or more cards R10 also switches to the short-turn flags (`--lm-prefill-min 400 --lm-prefill-ckpt-chunk 4`). The server build must have `--gpu-instances` (pull request 34 of this repository); the wizard checks the row's flags against the built binary. `setup.ps1` (Windows) has no multi-card choice: the shared model mapping that the instances rely on is Linux-only for now.

## Web UI of the server

The build embeds the server's web UI. The prebuilt UI archive that the engine's own build downloads is no longer available for this tree's version, so `setup.sh` and `setup.ps1` build the UI from the tree's source with `npm` when `npm` is on the PATH (Node 18 or newer; the first build runs `npm ci`, which needs network access), and build the server **without** the embedded UI when it is not (the API and `/health` work; install Node.js / npm and run the wizard again with `-FullBuild` / `--full-build` for the UI). A server binary that is newer than the sources is not rebuilt, so an existing build without the UI also needs that flag. If a build directory from an earlier failed run exists, remove `build/llama-cuda/tools/ui/dist` and `build/llama-cuda/tools/ui/.ui-stamp` first.
