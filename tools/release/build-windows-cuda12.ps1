# build-windows-cuda12.ps1 - configure and build the Windows x64 CUDA 12 release binaries.
#
# CPU-side compile only: nothing here initialises CUDA or touches the GPU. The
# GPU mutex (tools/with-gpu-lock.ps1) is needed only for runs, not for building.
#
# Why CUDA 12.3 and not the newest toolkit: nvcc 13.2 miscompiles the IQ1_S /
# IQ2_S / IQ3_S matmul kernels (AGENTS.md, vendored-engine gotchas); 12.3 does
# not, and it still targets Pascal (GTX 10xx, sm_61), which CUDA 13 dropped.
#
# Usage (from the repository root):
#   powershell -ExecutionPolicy Bypass -File tools\release\build-windows-cuda12.ps1
#   powershell -ExecutionPolicy Bypass -File tools\release\build-windows-cuda12.ps1 -CudaRoot "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3"
param(
    [string]$CudaRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3',
    [string]$Generator = 'Visual Studio 18 2026',
    [string]$BuildDir = '',
    [int]$Parallel = [Environment]::ProcessorCount
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$src  = Join-Path $repo 'third_party\llama.cpp'
if (-not $BuildDir) { $BuildDir = Join-Path $repo 'build\release-cuda123' }
$cuda = $CudaRoot -replace '\\', '/'

if (-not (Test-Path (Join-Path $CudaRoot 'bin\nvcc.exe'))) { throw "nvcc not found under $CudaRoot" }
if (-not (Test-Path (Join-Path $src 'CMakeLists.txt'))) { throw "vendored engine not found: $src" }
New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null

# The same host-compiler flags the repository's CUDA 12.3 build has always used
# (CUDA 12.3 does not list the installed MSVC/STL as supported).
$env:CUDA_PATH = $CudaRoot
$env:NVCC_APPEND_FLAGS = '-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH'

# sm_61 Pascal, sm_75 Turing, sm_86 Ampere, sm_89 Ada real; PTX for 90 so the
# driver JIT-compiles for Hopper and Blackwell (sm_120) on first use.
$archs = '61-real;75-real;86-real;89-real;90-virtual'

Write-Host "configure: $BuildDir (CUDA $cuda, archs $archs)"
& cmake -S $src -B $BuildDir -G $Generator -A x64 -T "cuda=$cuda" `
    "-DCUDAToolkit_ROOT=$cuda" `
    -DGGML_CUDA=ON -DLLAMA_LAYER_STREAMING=ON `
    -DLLAMA_BUILD_UI=ON -DLLAMA_USE_PREBUILT_UI=OFF `
    "-DCMAKE_CUDA_ARCHITECTURES=$archs"
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed (rc $LASTEXITCODE)" }

Write-Host "build: llama-server llama-completion llama-layer-streaming (Release, $Parallel jobs)"
& cmake --build $BuildDir --config Release --parallel $Parallel `
    --target llama-server llama-completion llama-layer-streaming `
    -- /nodeReuse:false
if ($LASTEXITCODE -ne 0) { throw "cmake build failed (rc $LASTEXITCODE)" }

Write-Host "done: $(Join-Path $BuildDir 'bin\Release')"
