# 消融实验
param([string]$Dataset = "dior")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\Activate.ps1
python -m rsdet.tools.ablation --config "configs/ablation_$Dataset.yaml" --out "results/ablation/$Dataset"
