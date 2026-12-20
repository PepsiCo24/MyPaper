"""``python -m rsdet.tools.cross_dataset``: 跨数据集评估 (域迁移)。

在源数据集上训练的模型, 直接在目标数据集测试集上评估。
两个数据集类别不完全一致, 默认只统计**共有类别** (按类别名匹配)。
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import torch

from ..data.dataset import CocoDetectionDataset, build_eval_transforms, collate_fn
from ..engine.common import ann_dir, device_of, load_trained
from ..utils.config import load_config
from ..utils.misc import setup_logger
from ..data.voc import save_json
from torch.utils.data import DataLoader


def build_common_gt(gt_file: str, src_classes: List[str], out_file: str) -> Dict:
    with open(gt_file, "r", encoding="utf-8") as fp:
        gt = json.load(fp)
    img_root = gt.get("info", {}).get("image_root", "")
    if img_root and not os.path.isabs(img_root):
        img_root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(gt_file)), img_root))
    target_names = {c["id"]: c["name"] for c in gt["categories"]}
    common = [name for name in src_classes if name in set(target_names.values())]
    if not common:
        raise RuntimeError("源与目标数据集没有共有类别, 请检查 --class-map")
    name_to_src_label = {name: i + 1 for i, name in enumerate(src_classes) if name in common}
    new_gt = {
        "info": dict(gt["info"], image_root=img_root, source=gt["info"].get("name", "")),
        "licenses": [],
        "images": gt["images"],
        "annotations": [
            {**ann, "category_id": name_to_src_label[target_names[ann["category_id"]]]}
            for ann in gt["annotations"] if target_names[ann["category_id"]] in name_to_src_label
        ],
        "categories": [{"id": name_to_src_label[n], "name": n, "supercategory": "object"}
                       for n in sorted(name_to_src_label, key=lambda x: name_to_src_label[x])],
    }
    save_json(new_gt, out_file)
    return {"common": common, "label_map": name_to_src_label, "num_anns": len(new_gt["annotations"])}


def main():
    parser = argparse.ArgumentParser(description="跨数据集评估")
    parser.add_argument("--config", required=True, help="源数据集训练配置")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--target", required=True, choices=["DIOR", "HRRSD"])
    parser.add_argument("--target-annotations", default=None,
                        help="目标数据集 COCO 目录 (默认 datasets/<target>/coco)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", default=None)
    parser.add_argument("--limit", type=int, default=None, help="只评估前 N 张 (调试)")
    args = parser.parse_args()

    logger = setup_logger()
    cfg = load_config(args.config)
    model, meta, device = load_trained(cfg, args.weights)
    src_classes = meta["classes"]

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_root = os.path.join(os.path.dirname(os.path.dirname(root)), "datasets")
    target_ann_dir = args.target_annotations or os.path.join(data_root, args.target, "coco")
    gt_file = os.path.join(target_ann_dir, f"instances_{args.split}.json")
    out_dir = args.out or os.path.join(cfg.train.output_dir, f"cross_{args.target}")
    os.makedirs(out_dir, exist_ok=True)
    common_gt = os.path.join(out_dir, f"instances_{args.split}_common.json")
    info = build_common_gt(gt_file, src_classes, common_gt)
    logger.info(f"共有类别 {len(info['common'])}/{len(src_classes)}: {info['common']}")
    logger.info(f"目标域标注实例数: {info['num_anns']}")

    dataset = CocoDetectionDataset(common_gt, transforms=build_eval_transforms(cfg.data),
                                   max_samples=args.limit)
    loader = DataLoader(dataset, batch_size=int(cfg.train.get("eval_batch_size", 4)), shuffle=False,
                        num_workers=0, collate_fn=collate_fn)
    from ..metrics import DetectionEvaluator

    label_to_cat = {label: label for label in range(1, len(src_classes) + 1)}
    evaluator = DetectionEvaluator(common_gt, label_to_cat)
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            images = [img.to(device) for img in images]
            evaluator.update(model(images), targets)
    metrics = evaluator.compute(verbose=True)
    metrics["setting"] = {"source": cfg.data.dataset, "target": args.target,
                          "common_classes": info["common"], "num_anns": info["num_anns"]}
    with open(os.path.join(out_dir, "cross_metrics.json"), "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, ensure_ascii=False, indent=2)
    logger.info(f"跨数据集结果: mAP={metrics['mAP']:.4f} AP50={metrics['AP50']:.4f} -> {out_dir}")


if __name__ == "__main__":
    main()
