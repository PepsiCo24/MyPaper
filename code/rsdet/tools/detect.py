"""``python -m rsdet.tools.detect``: 单图/文件夹推理与可视化。"""
from __future__ import annotations

import argparse
import glob
import os
from typing import List

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from ..engine.common import device_of, load_trained
from ..utils.config import load_config

PALETTE = [(255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29), (207, 210, 49),
           (72, 249, 10), (146, 204, 23), (61, 219, 134), (26, 147, 52), (0, 212, 187),
           (44, 153, 168), (0, 194, 255), (52, 69, 147), (100, 115, 255), (0, 24, 236),
           (132, 56, 255), (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199)]


def preprocess(path: str, size=(640, 640)) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((size[1], size[0]), Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1))


def draw(image_path: str, boxes, scores, labels, classes: List[str], out_path: str,
         thr: float = 0.3, size: int = 640):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    sx, sy = w / float(size), h / float(size)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("Arial.ttf", max(12, int(min(w, h) / 40)))
    except OSError:
        font = ImageFont.load_default()
    for box, score, label in zip(boxes, scores, labels):
        if score < thr:
            continue
        x1, y1, x2, y2 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
        color = PALETTE[int(label) % len(PALETTE)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        text = f"{classes[label]} {score:.2f}"
        tw, th = draw.textbbox((0, 0), text, font=font)[2:]
        draw.rectangle([x1, max(0, y1 - th - 2), x1 + tw + 2, y1], fill=color)
        draw.text((x1 + 1, max(0, y1 - th - 1)), text, fill=(255, 255, 255), font=font)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="推理与可视化")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True, help="图像或目录")
    parser.add_argument("--out", default="results/detect")
    parser.add_argument("--size", type=int, default=None, help="默认取配置中的 model.size")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--save-txt", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.size is None:
        args.size = int(cfg.model.get("size", 640))
    model, meta, device = load_trained(cfg, args.weights)
    classes = meta["classes"]
    paths = sorted(glob.glob(os.path.join(args.source, "**", "*.jpg"), recursive=True)) \
        if os.path.isdir(args.source) else [args.source]
    os.makedirs(args.out, exist_ok=True)
    model.eval()
    for path in paths:
        tensor = preprocess(path, (args.size, args.size)).to(device)
        with torch.no_grad():
            out = model([tensor])[0]
        boxes = out["boxes"].cpu().tolist()
        scores = out["scores"].cpu().tolist()
        labels = out["labels"].cpu().tolist()
        stem = os.path.splitext(os.path.basename(path))[0]
        draw(path, boxes, scores, labels, classes, os.path.join(args.out, f"{stem}_pred.jpg"),
             args.conf, args.size)
        if args.save_txt:
            with open(os.path.join(args.out, f"{stem}.txt"), "w", encoding="utf-8") as fp:
                for box, score, label in zip(boxes, scores, labels):
                    if score >= args.conf:
                        fp.write(f"{classes[label]} {score:.4f} "
                                 f"{box[0]:.1f} {box[1]:.1f} {box[2]:.1f} {box[3]:.1f}\n")
        print(f"{path}: {sum(s >= args.conf for s in scores)} objects")
    print(f"结果保存在 {args.out}")


if __name__ == "__main__":
    main()
