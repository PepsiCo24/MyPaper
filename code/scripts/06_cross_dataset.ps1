# 跨数据集评估
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\Activate.ps1

python -m rsdet.tools.cross_dataset --config configs/dior_ours.yaml `
    --weights results/DIOR/ours/best_model.pth --target HRRSD
python -m rsdet.tools.cross_dataset --config configs/hrrsd_ours.yaml `
    --weights results/HRRSD/ours/best_model.pth --target DIOR
