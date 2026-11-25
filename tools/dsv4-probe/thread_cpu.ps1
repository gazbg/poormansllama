# Per-thread CPU time of llama-server, sampled at -Hz (default 1) until the stop file exists or the process is gone (plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 12.34, the decode excess after a pass).
# No administrator rights: Process.Threads[].TotalProcessorTime. One CSV line per thread and sample: epoch_ms,tid,cpu_ms,state,start_address
#   powershell -NoProfile -File tools/dsv4-probe/thread_cpu.ps1 -Out build/dsv4-probe/srv/<tag>.threadcpu.csv -StopFile <file>
param(
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$StopFile = "",
    [double]$Hz = 1.0,
    [string]$Name = "llama-server",
    [int]$WaitSeconds = 900
)
$ErrorActionPreference = "SilentlyContinue"
"epoch_ms,tid,cpu_ms,state,start_address" | Set-Content -Path $Out
$deadline = [DateTime]::UtcNow.AddSeconds($WaitSeconds)
$p = $null
while ($null -eq $p -and [DateTime]::UtcNow -lt $deadline) {
    $p = Get-Process -Name $Name | Select-Object -First 1
    if ($null -eq $p) { Start-Sleep -Milliseconds 500 }
}
if ($null -eq $p) { exit 2 }
$id = $p.Id
$delay = [int](1000.0 / $Hz)
while ($true) {
    if ($StopFile -ne "" -and (Test-Path $StopFile)) { break }
    $proc = Get-Process -Id $id
    if ($null -eq $proc) { break }
    $t = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    $lines = foreach ($th in $proc.Threads) {
        "{0},{1},{2:F1},{3},{4}" -f $t, $th.Id, $th.TotalProcessorTime.TotalMilliseconds, $th.ThreadState, $th.StartAddress
    }
    $lines | Add-Content -Path $Out
    Start-Sleep -Milliseconds $delay
}
