# poormansllama pml-b318 (Windows x64, CUDA 12)

The llama.cpp fork in this repository, built for Windows with CUDA 12.3, as a
direct download. Engine source: commit `7a53b28a`, which the server reports as
`build 318, commit 7a53b28a`. The `pml-b318` tag is the commit that pins this release
in the setup wizard and adds these notes; the engine code is the same in both. The
engine is llama.cpp `b13010` (the vendored base, see `third_party/UPSTREAM_BASE`) plus
this fork's changes.

## What changed since pml-b310

- `e1d71c56`: the MoE hybrid engine writes its slot count wherever it assigns it
  (`moe_hybrid_publish_slots`, `resize()`, `resize_upool()`), fixing the abort on an
  image request with the pooled window (see `docs/currentstate.md`, 2026-12-18).
- `1c4cffa2`: `setup.sh` pins a one-card run with `CUDA_VISIBLE_DEVICES` (D45).
- `7a53b28a`: run-script generation defaults — 65000 max tokens per response and a
  12000-token reasoning budget (`--reasoning-budget`), in `setup.ps1` / `setup.sh`
  and the hand-written `run-server-qwen4.sh` (SDD D28).

## Binaries

| Asset | Size | SHA-256 | Platform | Backend |
|---|---|---|---|---|
| `poormansllama-pml-b318-win-cuda-12.3-x64.zip` | 228,354,300 bytes (217.8 MiB) | `0c1ffb4fd0d1c5c2d8d3846bc0c9d2553619aa36b951135ed173beb69811cd21` | Windows 10/11 x64 | CUDA 12.3 build; native code for sm_61, sm_75, sm_86, sm_89; PTX for sm_90 (Hopper, Blackwell through JIT) |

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
(see the pml-b310 notes for that check).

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
git clone --depth 1 --branch pml-b318 https://github.com/gazbg/poormansllama.git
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

- Built from commit `7a53b28a` with CUDA 12.3 and Visual Studio 2026 Build Tools
  (MSVC 19.50.35726), exit 0.
- The zip was extracted to a clean folder; `llama-server.exe --version` and
  `llama-completion.exe --version` run with `CUDA_VISIBLE_DEVICES=-1` (no GPU) and
  report `build 318, commit 7a53b28a`.
- **Not done on this zip: any GPU check.** The GPU was occupied by another process
  at build time, so no GPU smoke check, `test-backend-ops`, image input,
  semantic/performance gates, or wizard-download check was run for pml-b318.
  The q5-kernel and decode figures of pml-b310 carry over only as evidence about
  that earlier zip, not this one. The generation defaults (65000 / 12000) are
  covered host-only by `tools/setup-wizard/test-d28.{ps1,sh}` (48 and all checks
  passing).

## Known limitations

- Windows x64 only. No Linux or macOS binary in this release (the Linux path is
  the setup script's compile route).
- CUDA 12 only. The CUDA 13.2 toolkit on the build machine has a known
  miscompilation of the IQ1_S / IQ2_S / IQ3_S matmul kernels, so no CUDA 13 build
  is published.
- The first start and the first requests on a Blackwell card (RTX 50xx) are
  slower while the driver compiles the PTX kernels; the result is cached by the driver.
- The web UI is embedded (built with npm at build time). The build uses npm
  packages from the lock file.
