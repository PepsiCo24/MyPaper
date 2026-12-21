param([ValidateSet('full','base','fasterrcnn','retinanet','ours_onestage','v2_control','no_conditional','no_scene','no_cbam','no_asff','no_context','no_ugsf','no_cir','no_interaction','no_regret','dense')][string]$Variant = 'full', [ValidateSet(42,43,44)][int]$Seed = 42)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '../.venv/Scripts/python.exe'
if (!(Test-Path -LiteralPath $python)) { $python = 'python' }
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    foreach ($stage in @('dior_640','dior_800')) {
        $config = "configs/v21/$($stage)_$Variant.yaml"
        & $python -m rsdet.tools.train --config $config --set "seed=$Seed"
        if ($LASTEXITCODE -ne 0) { throw "Training failed: $config ($LASTEXITCODE)" }
    }
} finally { Pop-Location }
