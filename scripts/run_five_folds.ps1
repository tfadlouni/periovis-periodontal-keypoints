param(
    [Parameter(Mandatory = $true)]
    [string]$Config,

    [ValidateSet("A", "B")]
    [string]$Mode = "B"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

function Invoke-CheckedPython {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Arguments)
    & py -3.11 @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE: py -3.11 $($Arguments -join ' ')"
    }
}

$LockJson = & py -3.11 scripts/lock_config.py --config $Config
if ($LASTEXITCODE -ne 0) { throw "Unable to lock configuration." }
$Lock = $LockJson | ConvertFrom-Json
$LockedConfig = [string]$Lock.locked_config
$OutputRoot = [string]$Lock.output_root
$Variant = [string]$Lock.model_variant
$ConfigHash = [string]$Lock.config_hash

$Checkpoints = @()
$Metrics = @()
for ($Fold = 0; $Fold -lt 5; $Fold++) {
    Write-Host "=== Fold $Fold: preprocessing train ==="
    Invoke-CheckedPython scripts/preprocess_crops.py --config $LockedConfig --partition fold --fold $Fold --split train --mode $Mode
    Write-Host "=== Fold $Fold: preprocessing validation ==="
    Invoke-CheckedPython scripts/preprocess_crops.py --config $LockedConfig --partition fold --fold $Fold --split val --mode $Mode
    Write-Host "=== Fold $Fold: training ==="
    Invoke-CheckedPython scripts/train_fold.py --config $LockedConfig --fold $Fold --mode $Mode

    $RunDir = Join-Path $OutputRoot "runs/f$Fold/mode_$Mode/$Variant"
    $Checkpoint = Join-Path $RunDir "best_prck005.pt"
    if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
        throw "Fold $Fold did not produce checkpoint: $Checkpoint"
    }
    Write-Host "=== Fold $Fold: validation evaluation ==="
    Invoke-CheckedPython scripts/evaluate_fold.py --config $LockedConfig --fold $Fold --checkpoint $Checkpoint --mode $Mode
    $MetricPath = Join-Path $RunDir "metrics.json"
    if (-not (Test-Path -LiteralPath $MetricPath -PathType Leaf)) {
        throw "Fold $Fold did not produce metrics: $MetricPath"
    }
    $Checkpoints += (Resolve-Path $Checkpoint).Path
    $Metrics += (Resolve-Path $MetricPath).Path
}

$AggregatePath = Join-Path $OutputRoot "evaluations/five_fold_aggregate.json"
$AggregateArgs = @("scripts/aggregate_folds.py", "--metrics") + $Metrics + @(
    "--output", $AggregatePath
)
Invoke-CheckedPython @AggregateArgs

$RunIndexPath = Join-Path $OutputRoot "run_index.json"
$RunIndex = [ordered]@{
    schema_version = 1
    mode = $Mode
    config_hash = $ConfigHash
    locked_config = $LockedConfig
    checkpoints = $Checkpoints
    fold_metrics = $Metrics
    aggregate_metrics = (Resolve-Path $AggregatePath).Path
}
$RunIndexJson = $RunIndex | ConvertTo-Json -Depth 5
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($RunIndexPath, $RunIndexJson, $Utf8NoBom)
Write-Host "Five-fold run index: $RunIndexPath"
