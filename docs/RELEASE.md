# Releases (Windows x64, CUDA 12)

How a release of this repository is built, checked, published and offered by
the setup wizard. The first release was `pml-b274` (`docs/release/pml-b274.md`); the current one is
`pml-b318` (`docs/release/pml-b318.md`).

## What is released, and what is not

- **Released:** Windows x64 binaries built from this tree with the CUDA 12.3
  toolkit: `llama-server.exe`, `llama-completion.exe`, `llama-layer-streaming.exe`
  and the engine DLLs, with OpenSSL 3 and the Visual C++ runtime.
- **Not re-hosted:** the CUDA runtime (`cudart64_12.dll`, `cublas64_12.dll`,
  `cublasLt64_12.dll`). The release notes and `setup.ps1` link the llama.cpp
  release that publishes it, pinned by SHA-256.
- **Not released:** Linux and macOS binaries (not built here), CUDA 13 binaries
  (the CUDA 13.2 compiler miscompiles the IQ1_S / IQ2_S / IQ3_S matmul kernels,
  see `AGENTS.md`), and any build with the owner's private models or data.

## Why CUDA 12.3

- CUDA 13.2 (nvcc 13.2.51) miscompiles the IQ1_S / IQ2_S / IQ3_S kernels for
  sm_120 (`AGENTS.md`, vendored-engine gotchas).
- CUDA 13 dropped offline code generation for Pascal (sm_61). The GTX 1070 is the
  project's 8 GiB target, so a CUDA 12 build is needed for it.
- CUDA 12.3 is installed on the build machine; 12.4 is not.

## Target architectures

`61-real;75-real;86-real;89-real;90-virtual`: native code for Pascal (GTX 10xx),
Turing, Ampere and Ada, and PTX for Hopper and Blackwell, which the driver
compiles on first use. The engine's default list for CUDA 12 also builds
Maxwell, Volta and Ampere-A100 code; this release leaves those out to keep the
build and the zip smaller. Change `$archs` in `tools/release/build-windows-cuda12.ps1`
to add them.

## Procedure

Run from the repository root. Each step is CPU work except the optional GPU
checks, which need the GPU mutex (`tools/with-gpu-lock.ps1`) and the owner's go-ahead.

1. **Clean source state.** `git status` shows no changes under
   `third_party/llama.cpp/`. Note the commit: the release is that commit.
2. **Build (CPU compile only).**
   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\release\build-windows-cuda12.ps1
   ```
   Output: `build\release-cuda123\bin\Release`. About 20 minutes on a 16-core
   machine. The UI step runs `npm ci` for the embedded web UI (network access to
   the npm registry).
3. **Package.**
   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\release\package-windows.ps1 -Tag pml-b274
   ```
   Output: `build\release-package\poormansllama-pml-b274-win-cuda-12.3-x64.zip`
   and `SHA256SUMS.txt`. The script prints the values the wizard pins.
4. **Check the zip without a GPU.** Extract it to an empty folder and run
   `llama-server.exe --version` and `llama-completion.exe --version` with
   `CUDA_VISIBLE_DEVICES=-1`. They print the build number and commit.
5. **Pin the wizard.** In `setup.ps1`, set `$script:RELEASE.Tag`, `.Asset`, `.Url`
   and `.Sha256` to the printed values. Keep `$script:CUDART` as it is unless the
   CUDA runtime changes (then pin the new asset and its SHA-256 from the GitHub
   API `digest` field). Run the release-install checks (see "Tests" below).
6. **Release notes.** Update `docs/release/<tag>.md`: the zip size and SHA-256,
   the source commit, and the validation status as it is at that moment.
7. **Publish (owner's decision: outward-facing).** Push the commit and create
   the tag and the release:
   ```powershell
   gh release create pml-b274 build\release-package\poormansllama-pml-b274-win-cuda-12.3-x64.zip --target <commit> --title "poormansllama pml-b274 (Windows x64, CUDA 12)" --notes-file docs\release\pml-b274.md
   ```
8. **Verify the public link.** Download the asset from the release page, check
   its SHA-256 against the pinned value, then run `setup.ps1 -Install release` on a
   clean folder. The wizard must refuse a wrong hash (exit 5) and accept the right one.

## Tests

- Release-install logic (no GPU, no network): the wizard's functions are loaded
  through the PowerShell AST and run with fake zips. Cases: good zips extract and
  write the marker; second run is a no-op; wrong SHA-256 refuses (exit 5); a CUDA
  runtime zip without `cudart64_12.dll` refuses (exit 5); dry-run touches nothing;
  `-Install` skips the question; no pinned release means compile; default is
  release when non-interactive; a bad `-Install` value exits 1; a release marker
  makes compile mode rebuild.
- Optional GPU checks, not run for `pml-b274` yet: `test-backend-ops -o MUL_MAT`
  on the CUDA backend (the IQ families must pass on this build), a short
  `llama-server` completion on a small model, and the wizard's release path end to
  end. Each needs the GPU mutex and the owner's go-ahead.

## Not automatic

Nothing in this procedure pushes, tags or publishes. Those steps are the owner's
decision.
