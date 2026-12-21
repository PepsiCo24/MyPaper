"""E01: dataset / model / metric audits.

Usage:
  python -m rsdet.tools.audit dataset --ann-dir ..\\datasets\\DIOR\\coco --out runs/E01_audit/DIOR
  python -m rsdet.tools.audit model   --config configs/v21/hrrsd_640_full.yaml --out runs/E01_audit/model
  python -m rsdet.tools.audit metrics --out runs/E01_audit/metrics
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import tempfile
import time

import numpy as np


def _iou_xywh(a, b):
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _load(path):
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def audit_dataset(args):
    ann_dir = os.path.abspath(args.ann_dir)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    splits = {}
    cat_maps = {}
    names = {}
    for split in ("train", "val", "test"):
        path = os.path.join(ann_dir, "instances_%s.json" % split)
        if not os.path.exists(path):
            splits[split] = {"missing": path}
            continue
        coco = _load(path)
        cats = sorted(coco["categories"], key=lambda c: c["id"])
        cat_maps[split] = [c["id"] for c in cats]
        names[split] = [c["name"] for c in cats]
        by_img = {}
        for ann in coco["annotations"]:
            by_img.setdefault(ann["image_id"], []).append(ann)
        imgs = {im["id"]: im for im in coco["images"]}
        issues = {"invalid_box": 0, "out_of_bounds": 0, "tiny_box": 0, "duplicate_pairs": 0,
                  "empty_images": 0, "zero_area": 0, "nonfinite": 0}
        cls_count = {c["name"]: 0 for c in cats}
        sizes = []
        aspects = []
        for im in coco["images"]:
            anns = by_img.get(im["id"], [])
            if not anns:
                issues["empty_images"] += 1
            w_img, h_img = im["width"], im["height"]
            per_class = {}
            for ann in anns:
                x, y, w, h = ann["bbox"]
                if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y, w, h)):
                    issues["nonfinite"] += 1
                    continue
                if w <= 0 or h <= 0:
                    issues["invalid_box"] += 1
                    continue
                if x < -1 or y < -1 or x + w > w_img + 1 or y + h > h_img + 1:
                    issues["out_of_bounds"] += 1
                if w < 2 or h < 2:
                    issues["tiny_box"] += 1
                if w * h < 1:
                    issues["zero_area"] += 1
                sizes.append([w, h, w * h])
                aspects.append(w / h if h else 0)
                cls_count[names[split][[c["id"] for c in cats].index(ann["category_id"])]] += 1
                per_class.setdefault(ann["category_id"], []).append([x, y, w, h])
            for cat_id, boxes in per_class.items():
                for i in range(len(boxes)):
                    for j in range(i + 1, len(boxes)):
                        if _iou_xywh(boxes[i], boxes[j]) > 0.95:
                            issues["duplicate_pairs"] += 1
        sample = list(coco["images"])
        random.Random(0).shuffle(sample)
        missing_files = 0
        for im in sample[:100]:
            root = coco.get("info", {}).get("image_root", "")
            if not os.path.isabs(root):
                root = os.path.normpath(os.path.join(ann_dir, root))
            if not os.path.exists(os.path.join(root, im["file_name"])):
                missing_files += 1
        sizes = np.array(sizes, dtype=np.float64) if sizes else np.zeros((0, 3))
        split_entry = {"json": path, "images": len(coco["images"]), "annotations": len(coco["annotations"]),
                       "categories": len(cats), "issues": issues, "missing_files_in_100": missing_files,
                       "class_counts": cls_count,
                       "image_sizes": {"count": len(coco["images"]),
                                       "unique": len({(im["width"], im["height"]) for im in coco["images"]}),
                                       "sample": [coco["images"][0]["width"], coco["images"][0]["height"]] if coco["images"] else None},
                       "box_stats": None if not len(sizes) else {
                           "mean_wh_area": [round(float(v), 3) for v in sizes.mean(axis=0)],
                           "median_wh_area": [round(float(v), 3) for v in np.median(sizes, axis=0)],
                           "p95_area": round(float(np.percentile(sizes[:, 2], 95)), 3),
                           "min_wh": [round(float(sizes[:, 0].min()), 3), round(float(sizes[:, 1].min()), 3)],
                           "aspect_mean": round(float(np.mean(aspects)), 3)}}
        splits[split] = split_entry

    overlap = {}
    filenames = {}
    for split in ("train", "val", "test"):
        path = os.path.join(ann_dir, "instances_%s.json" % split)
        if os.path.exists(path):
            filenames[split] = {im["file_name"] for im in _load(path)["images"]}
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a < b and a in filenames and b in filenames:
                overlap["%s_%s" % (a, b)] = len(filenames[a] & filenames[b])

    cat_consistent = len({tuple(cat_maps.get(s, [])) for s in cat_maps}) == 1 and len(cat_maps) == 3
    report = {"ann_dir": ann_dir, "splits": splits, "split_overlap": overlap,
              "category_ids_consistent": cat_consistent,
              "classes": names.get("train"), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not cat_consistent:
        report["category_ids_by_split"] = {k: v for k, v in cat_maps.items()}
    with open(os.path.join(out, "dataset_audit.json"), "w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "class_stats.csv"), "w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["split", "class", "instances"])
        for split, entry in splits.items():
            for name, count in (entry.get("class_counts") or {}).items():
                writer.writerow([split, name, count])
    print("DATASET_AUDIT", json.dumps({s: {k: v for k, v in e.items() if k in ("images", "annotations", "issues", "missing_files_in_100")} for s, e in splits.items()}, ensure_ascii=False))
    print("split_overlap", overlap, "categories_consistent", cat_consistent)
    print("written", out)


def audit_model(args):
    import torch
    from ..models.detectors import build_model
    from ..utils.config import load_config, merge_options

    cfg = load_config(args.config, args.set)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    size = int(cfg.model.get("size", 640))
    results = {}
    base = dict(cfg.model)
    variants = {"configured": {}, "no_attention": {"attention": "none"}, "no_asff": {"asff": False},
                "no_context": {"context": False}, "plain": {"attention": "none", "asff": False, "context": False}}
    for name, override in variants.items():
        mcfg = merge_options({"model": base}, {"model": override}).model
        model = build_model(mcfg, args.num_classes)
        total = sum(p.numel() for p in model.parameters())
        backbone = getattr(model, "backbone", None)
        neck = getattr(backbone, "neck", None)
        info = {"params_m": round(total / 1e6, 3),
                "attention": None if getattr(backbone, "attention", None) is None else "on",
                "asff": bool(getattr(neck, "use_asff", False)),
                "context": bool(getattr(neck, "use_context", False))}
        if name == "configured":
            model.eval()
            shapes = {}
            def hook(_m, _i, o):
                shapes.update({k: tuple(v.shape) for k, v in o.items()})
            handle = neck.register_forward_hook(hook)
            with torch.no_grad():
                model([torch.rand(3, size, size)])
            handle.remove()
            info["feature_shapes"] = shapes
            info["rpn_anchors_per_location"] = model.rpn.anchor_generator.num_anchors_per_location()
            info["anchor_sizes"] = model.rpn.anchor_generator.sizes
        results[name] = info
        del model
    with open(os.path.join(out, "model_audit.json"), "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2)[:2000])


def audit_metrics(args):
    from ..metrics import DetectionEvaluator

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="audit_metrics_")
    gt = {"info": {"image_root": "."}, "licenses": [], "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
          "images": [{"id": 1, "file_name": "1.jpg", "width": 100, "height": 100},
                     {"id": 2, "file_name": "2.jpg", "width": 100, "height": 100}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 30], "area": 900, "iscrowd": 0},
                          {"id": 2, "image_id": 2, "category_id": 2, "bbox": [50, 50, 20, 20], "area": 400, "iscrowd": 0}]}
    ann = os.path.join(tmp, "instances_test.json")
    with open(ann, "w", encoding="utf-8") as fp:
        json.dump(gt, fp)

    def run(preds, mapping):
        ev = DetectionEvaluator(ann, mapping)
        for rec in preds:
            ev.predictions.extend(rec)
        return ev.compute()

    mapping = {1: 1, 2: 2}
    perfect = [[{"image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 30], "score": 0.9}],
               [{"image_id": 2, "category_id": 2, "bbox": [50, 50, 20, 20], "score": 0.9}]]
    shifted = [[{"image_id": 1, "category_id": 1, "bbox": [30, 30, 30, 30], "score": 0.9}],
               [{"image_id": 2, "category_id": 2, "bbox": [70, 70, 20, 20], "score": 0.9}]]
    wrong = [[{"image_id": 1, "category_id": 2, "bbox": [10, 10, 30, 30], "score": 0.9}],
             [{"image_id": 2, "category_id": 1, "bbox": [50, 50, 20, 20], "score": 0.9}]]
    r = {"perfect": run(perfect, mapping), "shifted": run(shifted, mapping), "wrong_label": run(wrong, mapping),
         "empty": run([[], []], mapping)}
    checks = {"perfect_ap50": r["perfect"]["AP50"], "shifted_ap50": r["shifted"]["AP50"],
              "wrong_ap50": r["wrong_label"]["AP50"], "empty_ap50": r["empty"]["AP50"]}
    checks["pass"] = (abs(checks["perfect_ap50"] - 1.0) < 1e-6 and checks["shifted_ap50"] < 0.5
                      and checks["wrong_ap50"] < 1e-6 and checks["empty_ap50"] == 0.0)
    with open(os.path.join(out, "metrics_audit.json"), "w", encoding="utf-8") as fp:
        json.dump({"checks": checks, "raw": {k: {kk: vv for kk, vv in v.items() if kk != "per_class_ap"} for k, v in r.items()}},
                  fp, ensure_ascii=False, indent=2)
    print("METRICS_AUDIT", json.dumps(checks))
    if not checks["pass"]:
        raise SystemExit("metric audit failed")


def main():
    ap = argparse.ArgumentParser(description="project audits")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dataset")
    d.add_argument("--ann-dir", required=True)
    d.add_argument("--out", required=True)
    m = sub.add_parser("model")
    m.add_argument("--config", required=True)
    m.add_argument("--set", nargs="*", default=[])
    m.add_argument("--num-classes", type=int, default=21)
    m.add_argument("--out", required=True)
    e = sub.add_parser("metrics")
    e.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "dataset":
        audit_dataset(args)
    elif args.cmd == "model":
        audit_model(args)
    else:
        audit_metrics(args)


if __name__ == "__main__":
    main()
