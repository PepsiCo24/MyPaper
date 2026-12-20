# 数据准备: VOC XML -> COCO json
# 用法: .\scripts\01_prepare_data.ps1 [-Dataset DIOR|HRRSD|all]
param([string]$Dataset = "all")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\Activate.ps1
python -m rsdet.tools.prepare_data --dataset $Dataset --data-root ..\datasets
