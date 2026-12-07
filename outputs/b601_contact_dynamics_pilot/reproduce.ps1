param([string]$ScientificPython = (Get-Command python -CommandType Application | Select-Object -First 1 -ExpandProperty Source))

$ErrorActionPreference = 'Stop'
$outputDir = $PSScriptRoot
$projectDir = (Get-Item -LiteralPath $outputDir).Parent.Parent.FullName
$scriptDir = Join-Path $outputDir 'scripts'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'

function Invoke-Analysis([string]$Name, [string]$Executable, [string[]]$Arguments) {
    $lines = & $Executable @Arguments
    $code = $LASTEXITCODE
    $lines | Set-Content -Encoding utf8 -LiteralPath (Join-Path $outputDir ($Name + '.log'))
    if ($code -ne 0) { throw "$Name failed with code $code" }
    Write-Output "$Name completed"
}

Push-Location -LiteralPath $projectDir
try {
    $proj = @('run','--no-sync','python','-B')
    $predictionFile = Join-Path $scriptDir 'predict_force.py'
    Invoke-Analysis 'extraction_run' 'uv' ($proj + (Join-Path $outputDir 'extract.py'))
    Invoke-Analysis 'stiffness_run' $ScientificPython @('-B', (Join-Path $scriptDir 'stiffness.py'))
    Invoke-Analysis 'dynamic_run' $ScientificPython @('-B', (Join-Path $scriptDir 'analyze_dynamics.py'))
    Invoke-Analysis 'prediction_run' 'uv' ($proj + $predictionFile)
    Invoke-Analysis 'prediction_run_wide_ridge' 'uv' ($proj + $predictionFile + '--wide-ridge')
    Invoke-Analysis 'prediction_causal_audit' 'uv' ($proj + $predictionFile + '--audit')
    Invoke-Analysis 'decision_timing_run' 'uv' ($proj + (Join-Path $scriptDir 'predict_at_decision.py'))
    Invoke-Analysis 'force_trend_run' 'uv' ($proj + (Join-Path $scriptDir 'force_trend_check.py'))
    Invoke-Analysis 'prediction_plot' $ScientificPython @('-B', $predictionFile,'--plot-only')
    Invoke-Analysis 'prediction_plot_wide_ridge' $ScientificPython @('-B', $predictionFile,'--plot-only','--wide-ridge')
    Invoke-Analysis 'verification_run' 'uv' ($proj + (Join-Path $outputDir 'verify.py'))
} finally {
    Pop-Location
}
