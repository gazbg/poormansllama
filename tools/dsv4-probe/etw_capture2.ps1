# etw_capture2.ps1 - bounded kernel ETW captures for the post-pass FREEZE study (plan 12.34, round 192). Several short windows in one elevated run.
#
# RUN IT IN AN ELEVATED POWERSHELL WINDOW (Run as administrator) and leave the window open:
#   powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Development\AI\poormansllama\.claude\worktrees\deepseek-v4-1-compatibility-e87a92\tools\dsv4-probe\etw_capture2.ps1"
#
# WHAT IT DOES (and nothing else):
#   1. refuses to run when it is not elevated, or when a kernel trace session named 'NT Kernel Logger' already exists (it never touches a session it did not start);
#   2. writes <Dir>\etw2.armed, then for window k = 1..<Windows> waits for the marker <Dir>\etw2.start.k that the test queue creates when the decode of request k begins;
#   3. starts ONE kernel trace session, 'NT Kernel Logger', with: process, thread, img, cswitch (context switches with the wait reason), dispatcher (who readied a thread),
#      hf (HARD page faults), disk, file (file names), profile (1 kHz CPU instruction-pointer samples, to see WHICH MODULE runs during a freeze). No stacks, registry, network or file contents.
#      It records system-wide events (every process's thread switches, the names of files it faults on). The files stay on this machine under <Dir> and are not uploaded;
#   4. stops that window at the marker <Dir>\etw2.stop.k (or after <MaxWindowSeconds>), writes <Dir>\etw2.done.k;
#   5. whatever happens (Ctrl-C, an error, a time limit) a 'finally' block stops the session it started, so no trace is left running. It gives up after <WaitStartMinutes> without a start marker,
#      and stops waiting when <Dir>\etw2.end appears.
# It changes no setting, registry value or service. Disk: at most <MaxFileMB> per window; it refuses to start a window with less than 20 GB free.
param(
    [string]$Dir = 'C:\Development\AI\poormansllama\.claude\worktrees\deepseek-v4-1-compatibility-e87a92\build\dsv4-probe\etw2',
    [int]$Windows = 3,
    [int]$WaitStartMinutes = 120,
    [int]$MaxWindowSeconds = 90,
    [int]$MaxFileMB = 2500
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
Get-ChildItem -Path $Dir -Filter 'etw2.*' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
Set-Content -Path (Join-Path $Dir 'etw2.armed') -Value (Get-Date -Format 'o')      # tells the test queue that this window is ready
$started = $false
try {
    for ($k = 1; $k -le $Windows; $k++) {
        Write-Host "Armed for window $k of $Windows. Waiting for $Dir\etw2.start.$k. Leave this window open."
        $deadline = (Get-Date).AddMinutes($WaitStartMinutes)
        while (-not (Test-Path (Join-Path $Dir "etw2.start.$k"))) {
            if (Test-Path (Join-Path $Dir 'etw2.end')) { Write-Host 'The test queue ended; stopping.'; return }
            if ((Get-Date) -gt $deadline) { Write-Host 'Gave up waiting for a start marker.'; return }
            Start-Sleep -Milliseconds 200
        }
        $free = (Get-PSDrive -Name ($Dir.Substring(0, 1))).Free
        if ($free -lt 20GB) { Write-Host "Less than 20 GB free ($([math]::Round($free/1GB,1)) GB): not recording." -ForegroundColor Red; return }
        $etl = Join-Path $Dir ("freeze-w$k-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.etl')
        logman start $session -p 'Windows Kernel Trace' '(process,thread,img,cswitch,dispatcher,hf,disk,file,profile)' -o $etl -ets -bs 1024 -nb 128 512 -max $MaxFileMB | Out-Host
        if ($LASTEXITCODE -ne 0) { Write-Host 'logman start failed; nothing was recorded.' -ForegroundColor Red; return }
        $started = $true
        Set-Content -Path (Join-Path $Dir "etw2.running.$k") -Value $etl
        Write-Host "Recording window $k to $etl"
        $stopAt = (Get-Date).AddSeconds($MaxWindowSeconds)
        while (-not (Test-Path (Join-Path $Dir "etw2.stop.$k"))) {
            if ((Get-Date) -gt $stopAt) { Write-Host 'Window time limit reached; stopping.'; break }
            Start-Sleep -Milliseconds 200
        }
        logman stop $session -ets | Out-Host
        $started = $false
        if (Test-Path $etl) {
            $mb = [math]::Round((Get-Item $etl).Length / 1MB, 1)
            Write-Host "Window $k stopped: $etl ($mb MB)"
            Set-Content -Path (Join-Path $Dir "etw2.done.$k") -Value "$etl $mb MB"
        }
    }
}
finally {
    if ($started) { logman stop $session -ets | Out-Host }
    Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $Dir 'etw2.armed')
}
Write-Host 'DONE. You can close this window and tell Claude.' -ForegroundColor Green
