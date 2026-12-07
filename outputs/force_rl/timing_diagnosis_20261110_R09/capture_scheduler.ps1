# Administrator-only OFFLINE capture. Fake sensor only; never opens the gripper or X518.
$ErrorActionPreference = 'Stop'
$diagIdentity = [Security.Principal.WindowsIdentity]::GetCurrent()
$diagPrincipal = New-Object Security.Principal.WindowsPrincipal($diagIdentity)
if (-not $diagPrincipal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Windows CPU scheduler tracing requires an administrator PowerShell session. No capture was started.'
}
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$stopLatch = Join-Path $repoRoot 'outputs\force_rl\matched_repeat_20261110_01\STOP'
if (-not (Test-Path -LiteralPath $stopLatch)) { throw 'Expected experiment STOP latch is absent; aborting offline diagnostic.' }
$wprState = & wpr -status 2>&1 | Out-String
if (-not $wprState.Contains('WPR is not recording')) { throw 'Existing or unknown WPR state; leaving it untouched.' }
$captureLabel = 'scheduler_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$tracePath = Join-Path $PSScriptRoot ($captureLabel + '.etl')
$previousUvEnvironment = $env:UV_PROJECT_ENVIRONMENT
$ownsRecording = $false
Push-Location -LiteralPath $repoRoot
try {
    & wpr -start CPU -filemode
    if ($LASTEXITCODE -ne 0) { throw 'WPR failed to start. No benchmark was launched.' }
    $ownsRecording = $true
    $env:UV_PROJECT_ENVIRONMENT = 'outputs/force_student/.venv'
    & uv run --offline --no-sync python (Join-Path $PSScriptRoot 'replay.py') --label $captureLabel --count 9000 --paced --fault-only --recorders both --core 8
    if ($LASTEXITCODE -ne 0) { throw 'Offline replay failed; the trace will still be saved.' }
}
finally {
    if ($ownsRecording) {
        & wpr -stop $tracePath 'Offline Force-VLA inference waiting diagnosis; no real device access'
        if ($LASTEXITCODE -ne 0) { Write-Warning 'WPR stop failed; inspect wpr -status and retain the recording.' }
    }
    $env:UV_PROJECT_ENVIRONMENT = $previousUvEnvironment
    Pop-Location
}
Write-Output ('Saved offline scheduler trace: ' + $tracePath)
