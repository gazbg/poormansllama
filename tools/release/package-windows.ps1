# package-windows.ps1 - zip the Windows x64 CUDA 12 release from a finished build.
#
# Takes the Release output of tools/release/build-windows-cuda12.ps1, adds the
# two runtime pieces that are not part of the build (OpenSSL 3 for the HTTPS
# code, the Visual C++ runtime), writes the zip and its SHA-256, and prints the
# values that setup.ps1 pins ($script:RELEASE.Asset / .Url / .Sha256).
#
# The CUDA runtime (cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll) is NOT
# packaged: the release notes and setup.ps1 point at the llama.cpp release that
# publishes it (cudart-llama-bin-win-cuda-12.4-x64.zip), pinned by SHA-256.
#
# Usage (repository root):
#   powershell -ExecutionPolicy Bypass -File tools\release\package-windows.ps1 -Tag pml-b274
param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [string]$BuildDir = '',
    [string]$OpenSslDir = 'C:\Program Files\OpenSSL-Win64\bin',
    [string]$VcRedistDir = '',
    [string]$OutDir = ''
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $BuildDir) { $BuildDir = Join-Path $repo 'build\release-cuda123' }
$bin = Join-Path $BuildDir 'bin\Release'
if (-not $OutDir) { $OutDir = Join-Path $repo 'build\release-package' }

# the build's Release output (exe stubs load the *-impl.dll files)
$fromBuild = @(
    'llama-server.exe', 'llama-server-impl.dll',
    'llama-completion.exe', 'llama-completion-impl.dll',
    'llama-layer-streaming.exe',
    'llama.dll', 'llama-common.dll', 'mtmd.dll',
    'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll', 'ggml-cuda.dll'
)
$fromOpenSsl = @('libcrypto-3-x64.dll', 'libssl-3-x64.dll')

# the Visual C++ runtime the build imports (MSVCP140, VCRUNTIME140, VCRUNTIME140_1)
if (-not $VcRedistDir) {
    $redist = Get-ChildItem 'C:\Program Files (x86)\Microsoft Visual Studio\2022\*\VC\Redist\MSVC\*\x64\Microsoft.VC143.CRT' -Directory -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1
    if ($redist) { $VcRedistDir = $redist.FullName }
}
$fromVc = @('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')

$stage = Join-Path $OutDir 'stage'
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Path $stage -Force | Out-Null

function Copy-Required([string]$dir, [string[]]$names, [string]$what) {
    foreach ($n in $names) {
        $p = Join-Path $dir $n
        if (-not (Test-Path $p)) { throw "$what missing: $p" }
        Copy-Item $p -Destination $stage
    }
}
Copy-Required $bin $fromBuild 'build output'
Copy-Required $OpenSslDir $fromOpenSsl 'OpenSSL 3 (set -OpenSslDir)'
if (-not $VcRedistDir) { throw 'Visual C++ redistributable folder not found (set -VcRedistDir)' }
Copy-Required $VcRedistDir $fromVc 'Visual C++ runtime (set -VcRedistDir)'

Copy-Item (Join-Path $repo 'third_party\llama.cpp\LICENSE') -Destination (Join-Path $stage 'LICENSE-llama.cpp.txt')
Copy-Item (Join-Path $repo 'docs\release\RELEASE-README.txt') -Destination (Join-Path $stage 'README.txt')

$asset = "poormansllama-$Tag-win-cuda-12.3-x64.zip"
$zip = Join-Path $OutDir $asset
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $zip -CompressionLevel Optimal
Remove-Item $stage -Recurse -Force

$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLower()
$size = [math]::Round((Get-Item $zip).Length / 1MB, 1)
Set-Content -Path (Join-Path $OutDir 'SHA256SUMS.txt') -Value "$hash  $asset" -Encoding ASCII

Write-Host "asset:  $zip ($size MiB)"
Write-Host "sha256: $hash"
Write-Host ''
Write-Host 'setup.ps1 pin:'
Write-Host "  Tag    = '$Tag'"
Write-Host "  Asset  = '$asset'"
Write-Host "  Url    = 'https://github.com/gazbg/poormansllama/releases/download/$Tag/$asset'"
Write-Host "  Sha256 = '$hash'"
