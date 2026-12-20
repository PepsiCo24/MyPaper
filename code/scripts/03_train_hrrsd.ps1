# HRRSD 全量训练
param([int]$Epochs = 100, [int]$Batch = 16, [int]$Imgsz = 640)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\Activate.ps1
$common = @("train.epochs=$Epochs", "train.batch_size=$Batch", "model.size=$Imgsz")

python -m rsdet.tools.train --config configs/hrrsd_fasterrcnn.yaml --set @common
python -m rsdet.tools.train --config configs/hrrsd_retinanet.yaml  --set @common
python -m rsdet.tools.train --config configs/hrrsd_ours.yaml        --set @common
Write-Host "训练完成, 结果见 results/HRRSD/" -ForegroundColor Green
