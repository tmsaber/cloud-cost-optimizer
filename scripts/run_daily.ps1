<#
.SYNOPSIS
    Runs the daily cloud-cost-optimizer ingestion, contract check, and forecasting pipeline.
.DESCRIPTION
    Designed for local execution or Windows Task Scheduler. Uses mock mode by default
    (no AWS credentials or paid services required) and writes logs under logs/.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\run_daily.ps1
#>
param(
    [switch]$AllowStale,
    [switch]$Retrain,
    [double]$DriftMaeThreshold = 8.0,
    [int]$LookbackDays = 30
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

$LogDir = Join-Path $RepoRoot "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$DateTag = (Get-Date).ToUniversalTime().ToString("yyyy-MM-dd")
$LogFile = Join-Path $LogDir "daily_pipeline_$DateTag.log"

function Invoke-Step {
    param([string]$Label, [string[]]$ArgsList)
    $ts = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    "[$ts] >>> $Label" | Tee-Object -FilePath $LogFile -Append
    $prevErrorAction = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        # Python logging writes INFO/WARNING to stderr; stringify 2>&1 records so PS 5.1 does not abort on NativeCommandError.
        & $Python @ArgsList 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $LogFile -Append
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $prevErrorAction
    }
    if ($exitCode -ne 0) {
        throw "$Label failed with exit code $exitCode"
    }
}

Invoke-Step "Step 1: Deterministic mock ingestion" @(
    "src/ingest_aws_data.py", "--mock", "--lookback-days", "$LookbackDays"
)
Invoke-Step "Step 2: Data contract validation" @(
    "-m", "src.data.contract", "data/processed/cloud_metrics_hourly.csv"
)

$PipelineArgs = @(
    "-m", "src.pipeline.daily_pipeline",
    "--skip-ingest",
    "--drift-mae-threshold", "$DriftMaeThreshold"
)
if ($AllowStale) { $PipelineArgs += "--allow-stale" }
if ($Retrain) { $PipelineArgs += "--retrain" }

Invoke-Step "Step 3: Daily pipeline + MLOps lifecycle" $PipelineArgs
"[$((Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ"))] Daily run completed successfully." | Tee-Object -FilePath $LogFile -Append
