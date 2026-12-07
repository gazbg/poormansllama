# etw_capture.ps1 - a bounded kernel ETW capture for the V4.1 hybrid-server stall study (plan 12.25).
#
# RUN IT IN AN ELEVATED POWERSHELL WINDOW (Run as administrator) and leave the window open:
#   powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Development\AI\poormansllama\.claude\worktrees\deepseek-v4-1-compatibility-e87a92\tools\dsv4-probe\etw_capture.ps1"
#
# WHAT IT DOES (and nothing else):
#   1. refuses to run when it is not elevated, or when a kernel trace session named 'NT Kernel Logger' already exists (it never touches a session it did not start);
#   2. waits (idle, one file check every 0.25 s) for the start marker file  <Dir>\etw.start  that the test queue creates when the decode of the one test request begins;
#   3. starts ONE kernel trace session, 'NT Kernel Logger', with these providers: process, thread, img, cswitch (context switches with the wait reason), dispatcher (who readied a thread),
#      hf (HARD page faults, with their service time), disk (disk I/O), file (file names for the disk and fault records). NOT recorded: all page faults, stacks, registry, network, file contents.
#      It records system-wide events (every process's thread switches and the names of files it faults on) for about two minutes: the file stays on this machine under <Dir> and is not uploaded;
#   4. waits for the stop marker  <Dir>\etw.stop  (or a time limit), then stops that session and writes <Dir>\etw.done;
#   5. whatever happens (Ctrl-C, an error, the time limit) a 'finally' block stops the session it started, so no trace is left running.
# It changes no setting, registry value or service; the only files it writes are the .etl trace, etw.running, etw.done under <Dir>.
param(
    [string]$Dir = 'C:\Development\AI\poormansllama\.claude\worktrees\deepseek-v4-1-compatibility-e87a92\build\dsv4-probe\etw',
    [int]$WaitStartMinutes = 120,
    [int]$MaxTraceMinutes = 10,
    [int]$MaxFileMB = 3000
)
$ErrorActionPreference = 'Continue'   # native-command exit codes are checked explicitly below
$session = 'NT Kernel Logger'

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Host 'NOT ELEVATED: close this window, open PowerShell with "Run as administrator" and paste the command again.' -ForegroundColor Red
    exit 1
}
cmd /c "logman query ""$session"" -ets >nul 2>&1"
if ($LASTEXITCODE -eq 0) {
    Write-Host "A trace session named '$session' is already running (another tool owns it). Not touching it; nothing was started." -ForegroundColor Red
    exit 2
}
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
foreach ($f in 'etw.start', 'etw.stop', 'etw.running', 'etw.done') { Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $Dir $f) }
Set-Content -Path (Join-Path $Dir 'etw.armed') -Value (Get-Date -Format 'o')      # tells the test queue that this window is ready
$etl = Join-Path $Dir ('kernel-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.etl')
$started = $false
try {
    Write-Host "Armed. Waiting for $Dir\etw.start (the test queue creates it when the decode begins). Leave this window open."
    $deadline = (Get-Date).AddMinutes($WaitStartMinutes)
    while (-not (Test-Path (Join-Path $Dir 'etw.start'))) {
        if ((Get-Date) -gt $deadline) { Write-Host 'Gave up waiting for the start marker; nothing was recorded.'; exit 3 }
        Start-Sleep -Milliseconds 250
    }
    logman start $session -p 'Windows Kernel Trace' '(process,thread,img,cswitch,dispatcher,hf,disk,file)' -o $etl -ets -bs 1024 -nb 64 256 -max $MaxFileMB | Out-Host
    if ($LASTEXITCODE -ne 0) { Write-Host 'logman start failed; nothing was recorded.' -ForegroundColor Red; exit 4 }
    $started = $true
    Set-Content -Path (Join-Path $Dir 'etw.running') -Value $etl
    Write-Host "Recording to $etl"
    $stopAt = (Get-Date).AddMinutes($MaxTraceMinutes)
    while (-not (Test-Path (Join-Path $Dir 'etw.stop'))) {
        if ((Get-Date) -gt $stopAt) { Write-Host 'Time limit reached; stopping.'; break }
        Start-Sleep -Milliseconds 250
    }
}
finally {
    Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $Dir 'etw.armed')
    if ($started) {
        logman stop $session -ets | Out-Host
        if (Test-Path $etl) {
            $mb = [math]::Round((Get-Item $etl).Length / 1MB, 1)
            Write-Host "Trace stopped: $etl ($mb MB)"
            Set-Content -Path (Join-Path $Dir 'etw.done') -Value "$etl $mb MB"
        }
    }
}
Write-Host 'DONE. You can close this window and tell Claude.' -ForegroundColor Green
