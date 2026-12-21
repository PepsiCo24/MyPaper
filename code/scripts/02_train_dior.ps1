param([ValidateSet('full','no_scene','v2_control','no_cbam','no_asff','no_context')][string]$Variant = 'full')
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '../.venv/Scripts/python.exe'
if (!(Test-Path -LiteralPath $python)) { $python = 'python' }
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    foreach ($stage in @('dior_640','dior_800')) {
        $config = "configs/v21/$($stage)_$Variant.yaml"
        & $python -m rsdet.tools.train --config $config
        if ($LASTEXITCODE -ne 0) { throw "Training failed: $config ($LASTEXITCODE)" }
    }
} finally { Pop-Location }
