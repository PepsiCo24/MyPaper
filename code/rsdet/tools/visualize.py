"""Dataset visualisation: GT boxes (green) and optional predictions (red)."""
import argparse
import json
import os
import random

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import nms


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw(img, items, color, classes, show_score=False, width=3):
    draw = ImageDraw.Draw(img)
    f = _font(max(12, img.width // 55))
    for box, lab, score in items:
        x1, y1, x2, y2 = [float(v) for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        name = classes[lab] if 0 <= lab < len(classes) else str(lab)
        text = "%s %.2f" % (name, score) if show_score else name
        tw, th = draw.textbbox((0, 0), text, font=f)[2:]
        ty = max(0, y1 - th - 2)
        draw.rectangle([x1, ty, x1 + tw + 4, ty + th + 2], fill=color)
        draw.text((x1 + 2, ty), text, fill=(255, 255, 255), font=f)


def _nms_filter(boxes, scores, labels, iou=0.4, max_per_class=30):
    keep_all = []
    for c in torch.unique(labels):
        idx = torch.nonzero(labels == c).flatten()
        k = nms(boxes[idx], scores[idx], iou)[:max_per_class]
        keep_all.append(idx[k])
    if not keep_all:
        return [], [], []
    keep = torch.cat(keep_all)
    return boxes[keep], scores[keep], labels[keep]


def main():
    ap = argparse.ArgumentParser(description="dataset visualisation")
    ap.add_argument("--ann", required=True, help="COCO json")
    ap.add_argument("--out", default="results/figures/vis")
    ap.add_argument("--num", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=None, help="optional: draw predictions too")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--nms", type=float, default=0.4)
    args = ap.parse_args()

    with open(args.ann, "r", encoding="utf-8") as fp:
        coco = json.load(fp)
    root = coco.get("info", {}).get("image_root") or ""
    if not os.path.isabs(root):
        root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(args.ann)), root))
    classes = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    cat2idx = {c["id"]: i for i, c in enumerate(sorted(coco["categories"], key=lambda c: c["id"]))}
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)

    pool = [im for im in coco["images"] if len(by_img.get(im["id"], [])) >= 2]
    random.Random(args.seed).shuffle(pool)
    picked = pool[: args.num]

    model = None
    device = None
    size = 640
    if args.config and args.weights:
        from ..engine.common import load_trained
        from ..utils.config import load_config
        cfg = load_config(args.config)
        size = int(cfg.model.get("size", 640))
        model, meta, device = load_trained(cfg, args.weights)
        classes = meta["classes"]
        model.eval()

    os.makedirs(args.out, exist_ok=True)
    for im in picked:
        path = os.path.join(root, im["file_name"])
        if not os.path.exists(path):
            print("missing", path)
            continue
        img = Image.open(path).convert("RGB")
        gt_items = []
        for a in by_img.get(im["id"], []):
            x, y, w, h = a["bbox"]
            gt_items.append(([x, y, x + w, y + h], cat2idx[a["category_id"]], None))
        gt = img.copy()
        _draw(gt, gt_items, (0, 200, 0), classes, False)
        stem = os.path.splitext(os.path.basename(im["file_name"]))[0]
        gt.save(os.path.join(args.out, "%s_gt.jpg" % stem), quality=90)

        if model is not None:
            arr = np.asarray(img.resize((size, size), Image.BILINEAR)).astype(np.float32) / 255.0
            tensor = torch.from_numpy(arr.transpose(2, 0, 1)).to(device)
            with torch.no_grad():
                out = model([tensor])[0]
            boxes = out["boxes"].cpu()
            scores = out["scores"].cpu()
            labels = out["labels"].cpu()
            m = scores >= args.conf
            boxes, scores, labels = boxes[m], scores[m], labels[m]
            boxes, scores, labels = _nms_filter(boxes, scores, labels, args.nms)
            w0, h0 = img.size
            sx, sy = w0 / float(size), h0 / float(size)
            pred_items = []
            for b, s, l in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
                pred_items.append(([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], int(l) - 1, s))
            overlay = img.copy()
            _draw(overlay, gt_items, (0, 200, 0), classes, False)
            _draw(overlay, pred_items, (255, 60, 60), classes, True)
            overlay.save(os.path.join(args.out, "%s_pred.jpg" % stem), quality=90)
        print("saved", stem)

    print("output:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
