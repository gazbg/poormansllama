# DeepSeek V4.1 Flash (UD-Q2_K_XL) server, best measured settings of 2026-11-30 (plan sections 15-17 of
# docs/plans/dsv4-exclusive-expert-tiers-plan.md). Web page and API on http://127.0.0.1:9931. Stop with Ctrl-C.
#   -NoReadAhead : the same server without the read-ahead, to compare
# The program is not in git: build llama-server with CUDA 12.3, -DLLAMA_LAYER_STREAMING=ON and -DLLAMA_BUILD_UI=ON (web page),
# then copy llama-server.exe and its DLLs to build/dsv4-probe/bin-best/ of this checkout.
param(
    [int]    $Port = 9931,
    [switch] $NoReadAhead,
    [switch] $NoLock      # only when the caller already holds the GPU mutex
)
$root  = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$exe   = Join-Path $root 'build\dsv4-probe\bin-best\llama-server.exe'
$model = 'C:\Models\ALL\other\deepseekv4\UD-Q2_K_XL\DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL-00001-of-00007.gguf'
foreach ($p in $exe, $model) { if (-not (Test-Path -LiteralPath $p)) { throw "missing: $p" } }

$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3'
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
$env:CUDA_CACHE_MAXSIZE = '4294967296'       # keeps the one-time kernel compile for later starts
# only the settings below: no leftover experiment settings from this shell
Get-ChildItem Env: | Where-Object { $_.Name -like 'LLAMA_*' } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
$env:LLAMA_LM_RING_RELEASE = '1'             # free the 10 GiB prefill read-ahead ring during decode
if (-not $NoReadAhead) {
    $env:LLAMA_MOE_HYBRID_AHEAD_READ     = '2'      # read guessed experts of the next 2 layers in the gaps of the needed reads
    $env:LLAMA_MOE_HYBRID_MISS_READ      = '1'      # needed experts go first, in one request
    $env:LLAMA_MOE_HYBRID_AHEAD_THREADS  = '4'      # tuned (plan 17): more read ahead in time; speed gain over 2 threads not proven
    $env:LLAMA_MOE_HYBRID_AHEAD_CHUNK_KB = '1024'
    $env:LLAMA_MOE_HYBRID_AHEAD_TOUCH    = '0'
}

$serverArgs = @(
    '-m', $model, '--host', '127.0.0.1', '--port', $Port,
    '-c', '262144', '-np', '1', '-ngl', '99', '--cpu-moe', '-fit', 'off', '-fa', 'on', '-t', '16', '--no-warmup',
    '-ctk', 'q8_0', '-ctv', 'q8_0', '-ub', '512',
    '--lm-prefill', '--lm-prefill-ubatch', '512', '--lm-prefill-slots', '1',
    '--hybrid-moe', '-fitt', '16', '--hybrid-moe-ram-lock-mib', '8192',
    '--hybrid-moe-slow-ms', '0', '--hybrid-moe-lean-stall-ms', '0',
    '--cache-ram', '4096', '--ctx-checkpoints', '0'
)

$mutex = $null
if (-not $NoLock) {
    $mutex = [System.Threading.Mutex]::new($false, 'Global\AI-GPU-EXCLUSIVE-v1')
    Write-Host 'waiting for the shared GPU mutex ...'
    try { $null = $mutex.WaitOne() } catch [System.Threading.AbandonedMutexException] { }
}
try {
    & $exe @serverArgs
} finally {
    if ($mutex) { $mutex.ReleaseMutex(); $mutex.Dispose() }
}
