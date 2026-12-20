# 环境安装 (Windows PowerShell)
# 用法: .\scripts\00_setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

Write-Host "== 创建虚拟环境 ==" -ForegroundColor Cyan
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

Write-Host "== 安装 PyTorch (CUDA 12.1) ==" -ForegroundColor Cyan
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

Write-Host "== 安装其余依赖 ==" -ForegroundColor Cyan
pip install -r requirements.txt

Write-Host "== 校验 ==" -ForegroundColor Cyan
python -c "import torch, torchvision; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
