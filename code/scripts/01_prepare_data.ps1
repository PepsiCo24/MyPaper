param([ValidateSet('all','DIOR','HRRSD')][string]$Dataset='all')
$ErrorActionPreference='Stop'
$python = Join-Path $PSScriptRoot '../.venv/Scripts/python.exe'
if (!(Test-Path -LiteralPath $python)) { $python = 'python' }
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    & $python -m rsdet.tools.prepare_data --dataset $Dataset --data-root ../datasets
    if ($LASTEXITCODE -ne 0) { throw 'Official split conversion failed' }
} finally { Pop-Location }
