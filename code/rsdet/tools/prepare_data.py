"""``python -m rsdet.tools.prepare_data``: DIOR / HRRSD -> COCO 标注。"""
from __future__ import annotations

import argparse
import json
import os

from ..data.dior import prepare_dior, prepare_hrrsd
from ..utils.misc import setup_logger

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(os.path.dirname(ROOT), "datasets")


def main():
    parser = argparse.ArgumentParser(description="构建 DIOR/HRRSD 的 COCO 标注")
    parser.add_argument("--dataset", default="all", choices=["DIOR", "HRRSD", "all"])
    parser.add_argument("--data-root", default=DATA_ROOT, help="datasets 根目录")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratios", default="0.8,0.1,0.1", help="保留兼容参数，正式数据只读取官方清单")
    parser.add_argument("--sample-fraction", type=float, default=1.0,
                        help="只使用部分样本 (调试/冒烟测试)")
    args = parser.parse_args()
    ratios = tuple(float(x) for x in args.ratios.split(","))
    logger = setup_logger()

    targets = ["DIOR", "HRRSD"] if args.dataset == "all" else [args.dataset]
    summary = {}
    for name in targets:
        root = os.path.join(args.data_root, name)
        out = os.path.join(root, "coco_official" if args.sample_fraction == 1 else "coco_debug")
        os.makedirs(out, exist_ok=True)
        logger.info(f"==== 处理 {name}: {root} ====")
        try:
            if name == "DIOR":
                res = prepare_dior(root, out, ratios, args.seed, logger, args.sample_fraction)
            else:
                res = prepare_hrrsd(root, out, ratios, args.seed, logger, args.sample_fraction)
            summary[name] = res["stats"]
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"{name}: {exc}") from exc
    if summary:
        with open(os.path.join(args.data_root, "dataset_stats.json"), "w", encoding="utf-8") as fp:
            json.dump(summary, fp, ensure_ascii=False, indent=2)
        for name, stats in summary.items():
            logger.info(f"{name}: {stats['num_images']} 图 / {stats['num_instances']} 实例 / "
                        f"{stats['num_classes']} 类 / {stats['images_per_split']}")
            logger.info(f"{name} 尺寸占比: {stats['size_ratio']}")
    else:
        logger.error("没有可处理的数据集")


if __name__ == "__main__":
    main()
