# 评估 + 绘图
param([string]$Dataset = "DIOR", [string]$Exp = "ours")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\Activate.ps1

$cfg = "configs/" + $Dataset.ToLower() + "_" + $Exp + ".yaml"
$w   = "results/$Dataset/$Exp/best_model.pth"
python -m rsdet.tools.evaluate --config $cfg --weights $w --split test --save-preds
python -m rsdet.tools.plot_curves --csv "results/$Dataset/$Exp/metrics.csv" `
    --out "results/$Dataset/$Exp/curves.png"
python -m rsdet.tools.plot_pr_curve --preds "results/$Dataset/$Exp/eval_test_preds.json" `
    --gt "../datasets/$Dataset/annotations/instances_test.json" `
    --out "results/$Dataset/$Exp/pr_curve.png"
