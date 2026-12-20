#!/usr/bin/env bash
# macOS/Linux 快速开始
set -e
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m rsdet.tools.prepare_data --dataset all
python -m rsdet.tools.self_test            # 端到端自检
python -m rsdet.tools.train --config configs/smoke_dior.yaml
