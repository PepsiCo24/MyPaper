"""``python -m rsdet.tools.evaluate``: 在验证/测试集上评估已训练模型。"""
from __future__ import annotations

import argparse
import json
import os

import torch

from ..engine.common import ann_dir, device_of, evaluator_for, load_trained, make_dataset
from ..utils.config import load_config
from ..utils.misc import setup_logger
from torch.utils.data import DataLoader

from ..data.dataset import collate_fn


def main():
    parser = argparse.ArgumentParser(description="评估模型")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--out", default=None, help="指标 json 输出路径")
    parser.add_argument("--save-preds", action="store_true", help="保存预测结果 json (用于 PR 曲线)")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    logger = setup_logger()
    model, meta, device = load_trained(cfg, args.weights)
    ann_file = os.path.join(ann_dir(cfg), f"instances_{args.split}.json")
    dataset = make_dataset(cfg, ann_file)
    loader = DataLoader(dataset, batch_size=int(cfg.train.get("eval_batch_size", 4)), shuffle=False,
                        num_workers=int(cfg.data.get("num_workers", 0)), collate_fn=collate_fn)
    evaluator = evaluator_for(cfg, ann_file, dataset)
    model.eval()
    logger.info(f"评估 {len(dataset)} 张图像, {len(meta['classes'])} 类, 权重 epoch={meta['epoch']}")
    with torch.no_grad():
        for images, targets in loader:
            images = [img.to(device) for img in images]
            outputs = model(images)
            evaluator.update(outputs, targets)
    metrics = evaluator.compute(verbose=True)
    out = args.out or os.path.join(cfg.train.output_dir, f"eval_{args.split}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, ensure_ascii=False, indent=2)
    logger.info(f"指标已写入 {out}")
    if args.save_preds:
        pred_path = os.path.splitext(out)[0] + "_preds.json"
        with open(pred_path, "w", encoding="utf-8") as fp:
            json.dump(evaluator.predictions, fp)
        logger.info(f"预测结果写入 {pred_path}")


if __name__ == "__main__":
    main()
