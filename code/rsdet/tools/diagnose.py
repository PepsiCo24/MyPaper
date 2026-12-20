"""E03: per-class AP, GT size stats and anchor coverage for one trained model."""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou

from ..data.dataset import CocoDetectionDataset, build_eval_transforms, collate_fn
from ..engine.common import ann_dir, device_of, evaluator_for, load_trained
from ..utils.config import load_config


def _anchor_stats(model, size, gt_boxes, gt_labels, classes):
    device = next(model.parameters()).device
    dummy = torch.zeros(1, 3, size, size, device=device)
    with torch.no_grad():
        feats = model.backbone(dummy)
        anchors = model.rpn.anchor_generator(feats)
    anchors = torch.cat([a.to(device) for a in anchors], dim=0)
    best = []
    for start in range(0, len(gt_boxes), 256):
        chunk = gt_boxes[start:start + 256].to(device)
        ious = box_iou(chunk, anchors)
        best.append(ious.max(dim=1).values)
    best = torch.cat(best) if best else torch.zeros(0)
    arr = best.detach().cpu().numpy()
    return {"num_anchors": int(len(anchors)), "mean_best_iou": float(arr.mean()) if arr.size else 0.0,
            "coverage@0.3": float((arr >= 0.3).mean()) if arr.size else 0.0,
            "coverage@0.5": float((arr >= 0.5).mean()) if arr.size else 0.0,
            "coverage@0.7": float((arr >= 0.7).mean()) if arr.size else 0.0,
            "p10": float(np.percentile(arr, 10)) if arr.size else 0.0,
            "p50": float(np.percentile(arr, 50)) if arr.size else 0.0}


def main():
    ap = argparse.ArgumentParser(description="diagnose one model")
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-images", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = device_of(cfg)
    model, meta, device = load_trained(cfg, args.weights)
    ann_file = os.path.join(ann_dir(cfg), "instances_%s.json" % args.split)
    ds = CocoDetectionDataset(ann_file, transforms=build_eval_transforms(cfg.data),
                              max_samples=args.max_images or None)
    loader = DataLoader(ds, batch_size=int(cfg.train.get("eval_batch_size", 4)), shuffle=False,
                        num_workers=0, collate_fn=collate_fn)
    ev = evaluator_for(cfg, ann_file, ds)
    size = int(model.transform.min_size[0])
    gt_boxes, gt_labels = [], []
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            images = [i.to(device) for i in images]
            ev.update(model(images), targets)
            for t, im in zip(targets, [img for img in images]):
                sx = size / float(t["size"][1])
                sy = size / float(t["size"][0])
                b = t["boxes"].clone()
                b[:, 0::2] *= sx
                b[:, 1::2] *= sy
                gt_boxes.append(b)
                gt_labels.append(t["labels"])
    gt_boxes = torch.cat(gt_boxes) if gt_boxes else torch.zeros((0, 4))
    gt_labels = torch.cat(gt_labels) if gt_labels else torch.zeros((0,), dtype=torch.long)

    metrics = ev.compute()
    from pycocotools.cocoeval import COCOeval
    coco_dt = ev.coco_gt.loadRes(ev.predictions)
    with contextlib.redirect_stdout(io.StringIO()):
        ce = COCOeval(ev.coco_gt, coco_dt, iouType="bbox")
        ce.params.catIds = sorted(ev.coco_gt.getCatIds())
        ce.evaluate()
        ce.accumulate()
    prec = ce.eval["precision"]
    cat_ids = sorted(ev.coco_gt.getCatIds())
    names = {c["id"]: c["name"] for c in ds.coco["categories"]}
    rows = []
    for k, cid in enumerate(cat_ids):
        p50 = prec[0, :, k, 0, -1]
        p75 = prec[5, :, k, 0, -1]
        pall = prec[:, :, k, 0, -1]
        p50 = p50[p50 > -1]
        p75 = p75[p75 > -1]
        pall = pall[pall > -1]
        label = ds.cat_id_to_label.get(cid)
        mask = gt_labels == label
        boxes = gt_boxes[mask]
        wh = (boxes[:, 2:] - boxes[:, :2]) if len(boxes) else torch.zeros((0, 2))
        area = (wh[:, 0] * wh[:, 1]) if len(boxes) else torch.zeros(0)
        rows.append({
            "category": names.get(cid, str(cid)), "gt": int(len(boxes)),
            "AP50": float(p50.mean()) if p50.size else 0.0,
            "AP75": float(p75.mean()) if p75.size else 0.0,
            "AP": float(pall.mean()) if pall.size else 0.0,
            "mean_w": float(wh[:, 0].mean()) if len(wh) else 0.0,
            "mean_h": float(wh[:, 1].mean()) if len(wh) else 0.0,
            "mean_area": float(area.mean()) if len(area) else 0.0,
            "small": int((area < 32 ** 2).sum()), "medium": int(((area >= 32 ** 2) & (area < 96 ** 2)).sum()),
            "large": int((area >= 96 ** 2).sum()),
        })
    rows.sort(key=lambda r: r["AP50"])
    anchor = _anchor_stats(model, size, gt_boxes, gt_labels, ds.classes)
    ss = (gt_boxes[:, 2:] - gt_boxes[:, :2]) if len(gt_boxes) else torch.zeros((0, 2))
    aa = (ss[:, 0] * ss[:, 1]) if len(ss) else torch.zeros(0)
    summary = {"weights": args.weights, "split": args.split, "images": len(ds),
               "AP50": metrics["AP50"], "mAP": metrics["mAP"], "AP75": metrics["AP75"],
               "APs": metrics["APs"], "APm": metrics["APm"], "APl": metrics["APl"],
               "gt_count": int(len(gt_boxes)), "size_buckets": {"small": int((aa < 32 ** 2).sum()),
               "medium": int(((aa >= 32 ** 2) & (aa < 96 ** 2)).sum()), "large": int((aa >= 96 ** 2).sum())},
               "anchor_coverage": anchor, "per_class": rows}
    os.makedirs(os.path.abspath(args.out), exist_ok=True)
    with open(os.path.join(args.out, "diagnosis.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "per_class_ap.csv"), "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()) if rows else ["category"])
        writer.writeheader()
        writer.writerows(rows)
    print("DIAGNOSIS", json.dumps({k: summary[k] for k in ("AP50", "mAP", "AP75", "APs", "gt_count", "size_buckets", "anchor_coverage")}, ensure_ascii=False))
    print("worst classes:", [(r["category"], round(r["AP50"], 3)) for r in rows[:5]])


if __name__ == "__main__":
    main()
