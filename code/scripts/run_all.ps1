# 一键复现: 环境 -> 数据 -> 训练 -> 评估 -> 消融 -> 跨数据集
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\scripts\00_setup.ps1
& .\scripts\01_prepare_data.ps1 -Dataset all
& .\scripts\02_train_dior.ps1
& .\scripts\03_train_hrrsd.ps1
& .\scripts\04_evaluate.ps1 -Dataset DIOR -Exp ours
& .\scripts\05_ablation.ps1 -Dataset dior
& .\scripts\06_cross_dataset.ps1
Write-Host "全部流程完成" -ForegroundColor Green
