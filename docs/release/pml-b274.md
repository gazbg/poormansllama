# poormansllama pml-b274 (Windows x64, CUDA 12)

The llama.cpp fork in this repository, built for Windows with CUDA 12.3, as a
direct download. Engine source: commit `0b122af1`, which the server reports as
`build 274, commit 0b122af1`. The `pml-b274` tag is the commit that adds the
wizard's install choice and these release files; the engine code is the same in both. The engine is llama.cpp `b13010` (the vendored
base, see `third_party/UPSTREAM_BASE`) plus this fork's changes.

## What is in this release

- **Setup wizard with a choice.** `setup.ps1` asks first: download this prebuilt
  build (needs only the NVIDIA driver), or compile it here (CMake, CUDA toolkit,
  MSVC). Unattended: `-Install release` or `-Install compile`.
- **Layer residency and hybrid MoE** for `llama-server` and `llama-completion`.
  Both are opt-in; with the flags off the engine behaves as stock llama.cpp.
- **`llama-layer-streaming.exe`**, the layer-residency runner used for the
  measurements in the repository.

Performance and quality numbers are in the repository docs (`README.md`,
`docs/currentstate.md`). They were measured on the owner's RTX 5090 Laptop, not
with this zip. This release does not add a new performance claim.

## Binaries

| Asset | Size | SHA-256 | Platform | Backend |
|---|---|---|---|---|
| `poormansllama-pml-b274-win-cuda-12.3-x64.zip` | 223,043,560 bytes (212.7 MiB) | `4d340d4fe3dcc69469d475a3a37529673b6b4e59d520b4ecc9c2bbb88441b84d` | Windows 10/11 x64 | CUDA 12.3 build; native code for sm_61, sm_75, sm_86, sm_89; PTX for sm_90 (Hopper, Blackwell through JIT) |

The zip contains `llama-server.exe`, `llama-completion.exe`,
`llama-layer-streaming.exe`, the engine DLLs, OpenSSL 3, the Visual C++
runtime, and `README.txt`.

## CUDA runtime (separate download)

The CUDA runtime DLLs are not in the zip. Download the llama.cpp CUDA 12.4
runtime and copy its `.dll` files next to `llama-server.exe`:

| Asset | Size | SHA-256 | Link |
|---|---|---|---|
| `cudart-llama-bin-win-cuda-12.4-x64.zip` | 391,443,627 bytes (373.3 MiB) | `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6` | [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/download/b13171/cudart-llama-bin-win-cuda-12.4-x64.zip) |

The build used CUDA 12.3. The 12.4 runtime should work with it (same major
version); this combination has not been run on a GPU yet (see Validation status).

## Requirements

- Windows 10 or 11, x64.
- An NVIDIA GPU with a current driver. Pascal (GTX 10xx) is native; newer cards
  run the PTX copy first and are compiled by the driver on first use.
- No CUDA toolkit, CMake or Visual Studio is needed to run this build.
- RAM: the wizard recommends 48 GiB or more for the MoE models, whose expert banks
  stay in host memory, and warns below that.

## Install

**Option A, the wizard (recommended).** Run `setup.ps1` from a clone, choose
`1) download the prebuilt Windows x64 build`. It downloads both zips, checks
both SHA-256 values before anything is extracted, and installs them where the
compile would have put them.

```powershell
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

- Built from commit `0b122af1` with CUDA 12.3 and Visual Studio 2026 Build Tools
  (MSVC 19.50). The build finished with no errors.
- The zip was extracted to a clean folder; `llama-server.exe --version` and
  `llama-completion.exe --version` run and report `build 274, commit 0b122af1`.
  This did not initialise CUDA.
- The wizard's release path was tested with the real zip (SHA-256 check, extract,
  marker file) and with stand-in CUDA runtime zips (refusal on a wrong hash and on
  a missing `cudart64_12.dll`).
- **Not yet done on this zip:** a GPU run (model load, token generation, the
  semantic and performance gates). Those need the owner's go-ahead and are listed
  in the repository's release checklist (`docs/RELEASE.md`).

## Known limitations

- Windows x64 only. No Linux or macOS binary in this release (the Linux path is
  the setup script's compile route).
- CUDA 12 only. The CUDA 13.2 toolkit on the build machine has a known
  miscompilation of the IQ1_S / IQ2_S / IQ3_S matmul kernels, so no CUDA 13 build
  is published.
- The first start on a Blackwell card (RTX 50xx) is slower while the driver
  compiles the PTX kernels; the result is cached by the driver.
- The web UI is embedded (built with npm at build time). The build uses npm
  packages from the lock file.
