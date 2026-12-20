"""``python -m rsdet.tools.train``: 模型训练入口。"""
from __future__ import annotations

import argparse

from ..engine.train import train
from ..utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="训练遥感目标检测模型")
    parser.add_argument("--config", required=True, help="YAML 配置文件")
    parser.add_argument("--set", nargs="*", default=[], help="覆盖配置, 如 train.epochs=100")
    parser.add_argument("--output-dir", default=None, help="输出目录 (覆盖配置)")
    parser.add_argument("--resume", default=None, help="从 checkpoint 恢复")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if args.output_dir:
        cfg.train.output_dir = args.output_dir
    if args.resume:
        cfg.train.resume = args.resume
    train(cfg)


if __name__ == "__main__":
    main()
