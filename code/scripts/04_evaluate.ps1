param(
    [Parameter(Mandatory)][ValidateSet('DIOR','HRRSD')][string]$Dataset,
    [Parameter(Mandatory)][string]$Weights,
    [Parameter(Mandatory)][string]$Out,
    [ValidateSet('full','no_scene','v2_control','no_cbam','no_asff','no_context')][string]$Variant = 'full'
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
    & $python -m rsdet.tools.evaluate_tta_ms --config $config --weights $Weights --split test --flip --iou 0.5 --out $Out
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $config ($LASTEXITCODE)" }
} finally { Pop-Location }
