"""``python -m rsdet.tools.ablation``: 批量消融实验。

配置示例 (configs/ablation_dior.yaml)::

    base: dior_ours.yaml
    variants:
      - {name: full, overrides: {}}
      - {name: no_attention, overrides: {model.attention: none}}
"""
from __future__ import annotations

import argparse
import json
import os
import time

import yaml

from ..engine.train import train
from ..utils.config import merge_options, _read_config, resolve_model
from ..utils.misc import setup_logger


def main():
    parser = argparse.ArgumentParser(description="批量消融实验")
    parser.add_argument("--config", required=True, help="消融实验清单 YAML")
    parser.add_argument("--epochs", type=int, default=None, help="统一覆盖训练轮数")
    parser.add_argument("--only", nargs="*", default=None, help="只运行指定 name")
    parser.add_argument("--out", default="results/ablation")
    args = parser.parse_args()
    logger = setup_logger()

    with open(args.config, "r", encoding="utf-8") as fp:
        suite = yaml.safe_load(fp)
    base_path = suite["base"]
    if not os.path.isabs(base_path):
        base_path = os.path.join(os.path.dirname(os.path.abspath(args.config)), base_path)
    base_cfg = _read_config(base_path)
    results = []
    os.makedirs(args.out, exist_ok=True)
    for variant in suite["variants"]:
        name = variant["name"]
        if args.only and name not in args.only:
            continue
        overrides = variant.get("overrides", {}) or {}
        cfg = merge_options(base_cfg, overrides)
        cfg.model = resolve_model(cfg.model)
        if args.epochs:
            cfg.train.epochs = args.epochs
        cfg.train.output_dir = os.path.join(args.out, name)
        logger.info(f"==== 消融实验: {name} ====")
        started = time.time()
        summary = train(cfg)
        metrics = summary.get("test") or {}
        results.append({
            "name": name, "overrides": overrides,
            "mAP": metrics.get("mAP"), "AP50": metrics.get("AP50"),
            "AP75": metrics.get("AP75"), "F1": metrics.get("F1"),
            "APs": metrics.get("APs"), "APm": metrics.get("APm"), "APl": metrics.get("APl"),
            "minutes": round((time.time() - started) / 60, 1),
        })
        with open(os.path.join(args.out, "ablation_results.json"), "w", encoding="utf-8") as fp:
            json.dump(results, fp, ensure_ascii=False, indent=2)
    if results:
        print(f"{'variant':<22}{'mAP':>8}{'AP50':>8}{'AP75':>8}{'F1':>8}")
        for row in results:
            print(f"{row['name']:<22}{row['mAP'] or 0:>8.4f}{row['AP50'] or 0:>8.4f}"
                  f"{row['AP75'] or 0:>8.4f}{row['F1'] or 0:>8.4f}")


if __name__ == "__main__":
    main()
