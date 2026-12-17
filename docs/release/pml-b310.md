# poormansllama pml-b310 (Windows x64, CUDA 12)

The llama.cpp fork in this repository, built for Windows with CUDA 12.3, as a
direct download. Engine source: commit `15d2b905`, which the server reports as
`build 310, commit 15d2b905`. The `pml-b310` tag is the commit that pins this release
in the setup wizard and adds these notes; the engine code is the same in both. The
engine is llama.cpp `b13010` (the vendored base, see `third_party/UPSTREAM_BASE`) plus
this fork's changes.

## What changed since pml-b274

Three engine commits, all in `ggml-cuda`:

- `457161f1`: q5_0 and q5_1 K/V cache flash attention is compiled by default, and
  q5_0 runs in the packed decode kernel. **pml-b274 had no q5 kernels.** With
  `-ctk q5_0 -ctv q5_0` it converted the whole K/V cache to f16 at every decode step
  (the server log says so), which is why the wizard wrote q8_0 with that release.
  This release has them, so the wizard writes q5_0 (SDD D43).
- `86ced521`: the sparse decode read of the keys Qwen4 selects is on by default from
  Volta on (`LLAMA_FATTN_DECODE_SPARSE=0` turns it off). Measured on the repository's
  RTX 5090 Laptop with q8_0: +14% / +26% decode at 100k / 200k tokens
  (`docs/currentstate.md`); not re-measured on this zip.
- `bcc0afb3`: the opt-in version of the same read.

The setup wizard changes of D43 and D44 (q5_0 default, MoE rows keep their experts
across a prefill pass) are in the tag, not in the zip.

## Binaries

| Asset | Size | SHA-256 | Platform | Backend |
|---|---|---|---|---|
| `poormansllama-pml-b310-win-cuda-12.3-x64.zip` | 228,353,695 bytes (217.8 MiB) | `799e85d9550d315470714bd383fa7545b07aeb5725efe66f766d3d97f282c318` | Windows 10/11 x64 | CUDA 12.3 build; native code for sm_61, sm_75, sm_86, sm_89; PTX for sm_90 (Hopper, Blackwell through JIT) |

The zip contains `llama-server.exe`, `llama-completion.exe`,
`llama-layer-streaming.exe`, the engine DLLs, OpenSSL 3, the Visual C++
runtime, and `README.txt`.

## CUDA runtime (separate download)

The CUDA runtime DLLs are not in the zip. Download the llama.cpp CUDA 12.4
runtime and copy its `.dll` files next to `llama-server.exe`:

| Asset | Size | SHA-256 | Link |
|---|---|---|---|
| `cudart-llama-bin-win-cuda-12.4-x64.zip` | 391,443,627 bytes (373.3 MiB) | `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6` | [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/download/b13171/cudart-llama-bin-win-cuda-12.4-x64.zip) |

The build used CUDA 12.3. It has been run with this 12.4 runtime on one card
(see Validation status).

## Requirements

- Windows 10 or 11, x64.
- An NVIDIA GPU with a current driver. Pascal (GTX 10xx) is native; newer cards
  run the PTX copy first and are compiled by the driver on first use.
- No CUDA toolkit, CMake or Visual Studio is needed to run this build.
- RAM: the wizard recommends 48 GiB or more for the MoE models, whose expert banks
  stay in host memory, and warns below that.

## Install

**Option A, the wizard (recommended).** Clone this release's tag and run `setup.ps1`.
It downloads both zips, checks both SHA-256 values before anything is extracted, and
installs them where the compile would have put them.

```powershell
git clone --depth 1 --branch pml-b310 https://github.com/gazbg/poormansllama.git
cd poormansllama
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Install release
```

**Option B, by hand.** Download both zips above, check the SHA-256 values
(`Get-FileHash <file> -Algorithm SHA256`), extract both into one folder, and run:

```powershell
.\llama-server.exe -m <model.gguf> --port 8090
```

**Option C, compile.** `setup.ps1 -Install compile` (or the second choice in
the wizard) builds from `third_party/llama.cpp` with the local CUDA toolkit.

## Validation status of this release

- Built from commit `15d2b905` with CUDA 12.3 and Visual Studio 2026 Build Tools
  (MSVC 19.50.35726), exit 0, about 13 minutes.
- The zip was extracted to a clean folder; `llama-server.exe --version` and
  `llama-completion.exe --version` run without a GPU and report `build 310, commit 15d2b905`.
- **GPU smoke check** (2026-12-17, before publishing): RTX 5090 Laptop (24 GiB,
  driver 621.01, Windows 11, mains power), the extracted zip plus the 12.4 CUDA runtime
  DLLs, Qwen4-35B-A3B `UD-Q4_K_XL`, the R11 flags (`-c 262144 -ctk q5_0 -ctv q5_0
  --hybrid-moe -fitt 32 --lm-prefill --hybrid-moe-pool --mmproj-on-demand`) on
  127.0.0.1:8044, greedy, 300 tokens per request, prompt cache off. The server log
  has no `no FlashAttention vector kernel compiled for K/V types q5_0-q5_0` warning.
  Second start of the new binary:

  | Request | Prompt tokens | Decode |
  |---|---|---|
  | short prompt | 14 | 116.2 t/s |
  | short prompt | 17 | 113.3 t/s |
  | file prompt | 10,230 | 113.4 t/s (prompt 311 t/s on the first long prompt, 2,378 t/s on the repeat) |
  | file prompt, other question | 10,230 | 113.1 t/s |

  First start of the new binary: ready in about 42 s and the first request took 42 s
  with 73.7 t/s decode (first-use kernel compile; the second start was ready in 9 s).
  The same flags on the pml-b274 download decoded a long generation at 53 t/s on the
  same machine; that run used other prompts, so the two are not a controlled
  comparison.
- These numbers are indicative: one machine, one model, one run per request, and
  two idle desktop apps (`explorer.exe`, `TypeWhisper.exe`) held GPU contexts
  (`-AllowBusy`). The generated text was not checked.
- **Not done on this zip:** the semantic and performance gates, `test-backend-ops`,
  image input, a GTX 10xx card, other models, and the wizard's download from the
  public link (it needs the release to exist). See `docs/RELEASE.md`.

## Known limitations

- Windows x64 only. No Linux or macOS binary in this release (the Linux path is
  the setup script's compile route).
- CUDA 12 only. The CUDA 13.2 toolkit on the build machine has a known
  miscompilation of the IQ1_S / IQ2_S / IQ3_S matmul kernels, so no CUDA 13 build
  is published.
- The first start and the first requests on a Blackwell card (RTX 50xx) are
  slower while the driver compiles the PTX kernels (about 40 s extra on the first
  request in the check above); the result is cached by the driver.
- The web UI is embedded (built with npm at build time). The build uses npm
  packages from the lock file.
