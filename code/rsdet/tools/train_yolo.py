"""``python -m rsdet.tools.train_yolo``: YOLOv8 基线 (Ultralytics)。

把 COCO 标注转换成 YOLO txt 数据集, 再调用 Ultralytics 训练/评估。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import yaml


def coco_to_yolo(ann_dir: str, out_dir: str, splits=("train", "val", "test")) -> str:
    with open(os.path.join(ann_dir, "instances_train.json"), "r", encoding="utf-8") as fp:
        train_json = json.load(fp)
    classes = [c["name"] for c in sorted(train_json["categories"], key=lambda c: c["id"])]
    cat_to_idx = {c["id"]: i for i, c in enumerate(sorted(train_json["categories"], key=lambda c: c["id"]))}
    root = train_json["info"]["image_root"]
    if not os.path.isabs(root):
        root = os.path.normpath(os.path.join(os.path.abspath(ann_dir), root))
    for split in splits:
        with open(os.path.join(ann_dir, f"instances_{split}.json"), "r", encoding="utf-8") as fp:
            coco = json.load(fp)
        img_dir = os.path.join(out_dir, "images", split)
        lbl_dir = os.path.join(out_dir, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        by_img = {}
        for ann in coco["annotations"]:
            by_img.setdefault(ann["image_id"], []).append(ann)
        for im in coco["images"]:
            src = os.path.join(root, im["file_name"])
            dst = os.path.join(img_dir, os.path.basename(im["file_name"]))
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
            w, h = im["width"], im["height"]
            lines = []
            for ann in by_img.get(im["id"], []):
                x, y, bw, bh = ann["bbox"]
                cx = min(max((x + bw / 2) / w, 0.0), 1.0)
                cy = min(max((y + bh / 2) / h, 0.0), 1.0)
                bw_n = min(max(bw / w, 1e-6), 1.0)
                bh_n = min(max(bh / h, 1e-6), 1.0)
                lines.append(f"{cat_to_idx[ann['category_id']]} "
                             f"{cx:.6f} {cy:.6f} {bw_n:.6f} {bh_n:.6f}")
            with open(os.path.join(lbl_dir, os.path.splitext(os.path.basename(im["file_name"]))[0] + ".txt"),
                      "w", encoding="utf-8") as fp:
                fp.write("\n".join(lines))
    data = {
        "path": os.path.abspath(out_dir),
        "train": "images/train", "val": "images/val", "test": "images/test",
        "names": {i: n for i, n in enumerate(classes)},
    }
    data_file = os.path.join(out_dir, "data.yaml")
    with open(data_file, "w", encoding="utf-8") as fp:
        yaml.safe_dump(data, fp, allow_unicode=True, sort_keys=False)
    return data_file


def verify_labels(ann_dir: str, out_dir: str, split: str = "val", num_images: int = 200) -> dict:
    """Round-trip check: YOLO txt -> xyxy vs COCO xyxy, report max/mean IoU error."""
    import random as _random

    with open(os.path.join(ann_dir, f"instances_{split}.json"), "r", encoding="utf-8") as fp:
        coco = json.load(fp)
    by_img = {}
    for ann in coco["annotations"]:
        by_img.setdefault(ann["image_id"], []).append(ann)
    sample = coco["images"][:]
    _random.Random(0).shuffle(sample)
    sample = sample[:num_images]
    worst, total, count = 1.0, 0.0, 0
    for im in sample:
        w, h = im["width"], im["height"]
        stem = os.path.splitext(os.path.basename(im["file_name"]))[0]
        path = os.path.join(out_dir, "labels", split, stem + ".txt")
        if not os.path.exists(path):
            return {"ok": False, "reason": "missing label file: " + path}
        rows = [ln.split() for ln in open(path, encoding="utf-8").read().strip().splitlines() if ln.strip()]
        anns = by_img.get(im["id"], [])
        if len(rows) != len(anns):
            return {"ok": False, "reason": "count mismatch %d vs %d for %s" % (len(rows), len(anns), stem)}
        for row, ann in zip(rows, anns):
            cx, cy, bw, bh = float(row[1]) * w, float(row[2]) * h, float(row[3]) * w, float(row[4]) * h
            x1, y1 = cx - bw / 2, cy - bh / 2
            gx, gy, gw, gh = ann["bbox"]
            ix1, iy1 = max(x1, gx), max(y1, gy)
            ix2, iy2 = min(x1 + bw, gx + gw), min(y1 + bh, gy + gh)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = bw * bh + gw * gh - inter
            iou = inter / union if union > 0 else 0.0
            worst = min(worst, iou)
            total += abs(iou - 1.0)
            count += 1
    return {"ok": worst > 0.999, "min_iou": round(worst, 6), "mean_abs_err": round(total / max(count, 1), 8),
            "checked_images": len(sample), "checked_boxes": count}


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 基线训练/评估")
    parser.add_argument("--annotations", required=True, help="annotations 目录 (COCO json)")
    parser.add_argument("--out", default="datasets/yolo_format")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--project", default="runs/yolo")
    parser.add_argument("--name", default="dior_yolov8")
    parser.add_argument("--convert-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--verify", action="store_true", help="round-trip check of YOLO labels")
    parser.add_argument("--weights", default=None)
    args = parser.parse_args()

    data_file = coco_to_yolo(args.annotations, args.out)
    print(f"YOLO 数据集已生成: {data_file}")
    if args.verify:
        report = verify_labels(args.annotations, args.out)
        print("LABEL_VERIFY " + json.dumps(report, ensure_ascii=False))
        if not report.get("ok"):
            raise SystemExit("label verification failed")
    if args.convert_only:
        return
    from ultralytics import YOLO

    device = None if args.device == "auto" else args.device
    if args.eval_only:
        model = YOLO(args.weights or args.model)
        model.val(data=data_file, imgsz=args.imgsz, batch=args.batch, device=device)
    else:
        model = YOLO(args.model)
        model.train(data=data_file, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                    project=args.project, name=args.name, device=device, pretrained=True)


if __name__ == "__main__":
    main()
