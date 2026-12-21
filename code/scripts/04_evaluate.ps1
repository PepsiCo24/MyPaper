param(
    [Parameter(Mandatory)][ValidateSet('DIOR','HRRSD')][string]$Dataset,
    [Parameter(Mandatory)][string]$Weights,
    [Parameter(Mandatory)][string]$Out,
    [ValidateSet('full','base','fasterrcnn','retinanet','ours_onestage','v2_control','no_conditional','no_scene','no_cbam','no_asff','no_context','no_ugsf','no_cir','no_interaction','no_regret','dense')][string]$Variant = 'full', [ValidateSet(42,43,44)][int]$Seed = 42, [switch]$NoTTA
)
$Weights = (Resolve-Path -LiteralPath $Weights -ErrorAction Stop).Path
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '../.venv/Scripts/python.exe'
if (!(Test-Path -LiteralPath $python)) { $python = 'python' }
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $stage = if ($Dataset -eq 'DIOR') { 'dior_800' } else { 'hrrsd_640' }
    $config = "configs/v21/$($stage)_$Variant.yaml"
    if (Test-Path -LiteralPath $Out) { throw "Output exists: $Out" }
    $view = if ($NoTTA) { '--no-flip' } else { '--flip' }
    & $python -m rsdet.tools.evaluate_tta_ms --config $config --weights $Weights --split test $view --iou 0.5 --out $Out --set "seed=$Seed"
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $config ($LASTEXITCODE)" }
} finally { Pop-Location }
