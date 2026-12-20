"""E04: training-free parameter sweep (input resolution x ROI NMS) on val/test."""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from ..data.dataset import CocoDetectionDataset, build_eval_transforms, collate_fn
from ..engine.common import ann_dir, evaluator_for
from ..metrics import DetectionEvaluator
from ..models.detectors import build_model, infer_aspect_ratios
from ..utils.config import load_config
from ..utils.misc import load_checkpoint
from ..engine.versions import checkpoint_model, managed


def _build(cfg, ckpt, classes, size, device):
    mcfg = checkpoint_model(cfg, ckpt)
    ratios = infer_aspect_ratios(ckpt["model"], len(classes) + 1)
    if ratios and not managed(cfg):
        mcfg["aspect_ratios"] = ratios
    mcfg["size"] = size
    mcfg["min_size"] = size
    mcfg["max_size"] = size * 2
    model = build_model(mcfg, len(classes) + 1).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser(description="inference parameter sweep")
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[640])
    ap.add_argument("--nms", nargs="+", type=float, default=[0.5])
    ap.add_argument("--score-thresh", type=float, default=0.01)
    ap.add_argument("--detections", type=int, default=300)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--out", default=os.path.join("runs", "E04_inference_sweep"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(args.weights, map_location="cpu")
    classes = ckpt.get("classes") or []
    ann_file = os.path.join(ann_dir(cfg), "instances_%s.json" % args.split)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for size in args.sizes:
        ds = CocoDetectionDataset(ann_file, transforms=build_eval_transforms({**cfg.data, "test_size": [size, size]}),
                                  max_samples=args.max_images or None)
        batch = args.batch or int(cfg.train.get("eval_batch_size", 4))
        loader = DataLoader(ds, batch_size=batch, shuffle=False,
                            num_workers=0, collate_fn=collate_fn)
        model = _build(cfg, ckpt, classes, size, device)
        for nms in args.nms:
            model.roi_heads.nms_thresh = float(nms)
            model.roi_heads.detections_per_img = int(args.detections)
            model.roi_heads.score_thresh = float(args.score_thresh)
            ev = evaluator_for(cfg, ann_file, ds)
            started = time.time()
            with torch.no_grad():
                for images, targets in loader:
                    images = [i.to(device) for i in images]
                    ev.update(model(images), targets)
            metrics = ev.compute()
            row = {"size": size, "nms": nms, "images": len(ds), "seconds": round(time.time() - started, 1),
                   "AP50": round(metrics["AP50"], 4), "mAP": round(metrics["mAP"], 4),
                   "AP75": round(metrics["AP75"], 4), "APs": round(metrics["APs"], 4),
                   "num_pred": metrics["num_pred"]}
            rows.append(row)
            print("SWEEP size=%d nms=%.2f AP50=%.4f mAP=%.4f (%.1fs)" % (size, nms, row["AP50"], row["mAP"], row["seconds"]))
            del ev
        del model
        torch.cuda.empty_cache()
    path = os.path.join(args.out, "inference_sweep.csv")
    with open(path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    best = max(rows, key=lambda r: r["AP50"]) if rows else None
    with open(os.path.join(args.out, "inference_sweep.json"), "w", encoding="utf-8") as fp:
        json.dump({"config": args.config, "weights": args.weights, "split": args.split,
                   "rows": rows, "best": best}, fp, ensure_ascii=False, indent=2)
    print("SWEEP_DONE", path, "best:", best)


if __name__ == "__main__":
    main()
