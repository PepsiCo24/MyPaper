"""``python -m rsdet.tools.self_test``: 端到端自检。

在合成的"亮矩形"小数据集(8 张图)上过拟合若干轮, 若 mAP 明显大于 0,
说明 数据读取 → 增强 → 模型 → 训练 → COCO 评估 整条链路连通。
注意: 这是**链路连通性检查**, 不是精度基准; CPU 上约 3-4 分钟, 典型 mAP 0.07~0.4。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np
from PIL import Image, ImageDraw

from ..engine.train import train
from ..utils.config import Config, load_config


def make_synthetic(root: str, num_images: int = 100, size: int = 256, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    img_dir = os.path.join(root, "images")
    os.makedirs(img_dir, exist_ok=True)
    images, annotations = [], []
    ann_id = 0
    for i in range(num_images):
        arr = (rng.normal(110, 18, (size, size, 3))).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        draw = ImageDraw.Draw(img)
        n_obj = int(rng.integers(1, 4))
        for _ in range(n_obj):
            w = int(rng.integers(24, 72))
            h = int(rng.integers(24, 72))
            x = int(rng.integers(0, size - w))
            y = int(rng.integers(0, size - h))
            color = (int(rng.integers(180, 255)), int(rng.integers(180, 255)), int(rng.integers(180, 255)))
            draw.rectangle([x, y, x + w, y + h], fill=color)
            ann_id += 1
            annotations.append({"id": ann_id, "image_id": i + 1, "category_id": 1,
                                "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
        name = f"{i:05d}.jpg"
        img.save(os.path.join(img_dir, name), quality=92)
        images.append({"id": i + 1, "file_name": name, "width": size, "height": size,
                       "split": "train" if i < num_images - 40 else ("val" if i < num_images - 20 else "test")})
    coco = {"info": {"name": "SYNTH", "image_root": os.path.abspath(img_dir)},
            "licenses": [], "images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "block", "supercategory": "object"}]}
    os.makedirs(os.path.join(root, "annotations"), exist_ok=True)
    for split in ("train", "val", "test"):
        ids = {im["id"] for im in images if im["split"] == split}
        sub = dict(coco)
        sub["images"] = [im for im in images if im["id"] in ids]
        sub["annotations"] = [a for a in annotations if a["image_id"] in ids]
        with open(os.path.join(root, "annotations", f"instances_{split}.json"), "w") as fp:
            json.dump(sub, fp)
    return os.path.join(root, "annotations")


def main():
    parser = argparse.ArgumentParser(description="端到端自检")
    parser.add_argument("--work-dir", default="results/self_test")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--size", type=int, default=160)
    args = parser.parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    data_root = os.path.join(args.work_dir, "data")
    if os.path.isdir(data_root):
        shutil.rmtree(data_root)
    ann_dir = make_synthetic(data_root, num_images=48, size=args.size)
    # 自检目标: 能否在少量样本上"过拟合"。把验证/测试集设成训练集, 便于快速判定链路是否正常。
    import json as _json

    with open(os.path.join(ann_dir, "instances_train.json"), "r") as fp:
        _train = _json.load(fp)
    for split in ("val", "test"):
        with open(os.path.join(ann_dir, f"instances_{split}.json"), "w") as fp:
            _json.dump(_train, fp)
    cfg = Config({
        "seed": 0,
        "data": {"dataset": "SYNTH", "annotations_dir": ann_dir, "train_size": [args.size, args.size],
                 "test_size": [args.size, args.size], "num_workers": 0, "skip_empty": False,
                 "augment": {"hflip": 0.5, "random_scale": False, "color_jitter": 0.0, "blur_prob": 0.0}},
        "model": {"name": "ours_fasterrcnn", "backbone": "resnet18", "size": args.size,
                  "anchor_sizes": [32, 64, 128, 256, 512], "attention": "cbam", "asff": True, "context": True},
        "train": {"epochs": args.epochs, "batch_size": 2, "eval_batch_size": 4, "lr": 0.004,
                  "warmup_epochs": 1, "scheduler": "cosine", "eval_every": 50, "log_interval": 10,
                  "device": "cpu", "amp": False, "output_dir": os.path.join(args.work_dir, "run")},
    })
    summary = train(cfg)
    mAP = (summary.get("test") or {}).get("mAP", 0.0)
    print(f"\n[自检] 合成数据测试 mAP = {mAP:.4f}")
    if mAP < 0.05:
        raise SystemExit(f"自检失败: mAP={mAP:.4f} < 0.05, 请检查训练/评估链路")
    print("[自检] 通过: 数据 -> 模型 -> 训练 -> COCO 评估 全链路正常")


if __name__ == "__main__":
    main()
