"""Multi-scale / multi-orientation TTA evaluation (E04-C).

Views = for each scale s and rotation k in {0} (or {0,1,2,3} with --rot90),
        optionally horizontally flipped.
Predictions are mapped back to the original image coordinates, merged by
class-wise NMS, and evaluated with pycocotools.
"""
from __future__ import annotations

import argparse
import json
import os
from time import perf_counter

import torch
from torch.utils.data import DataLoader
from torchvision.ops import nms

from ..data.dataset import CocoDetectionDataset, build_eval_transforms, collate_fn
from ..engine.common import ann_dir, evaluator_for
from ..models.detectors import build_model, infer_aspect_ratios
from ..utils.config import load_config
from ..utils.misc import load_checkpoint
from ..engine.versions import checkpoint_model, managed


def _rot_boxes(boxes, k, W, H):
    """Rotate xyxy boxes by k*90 deg (CCW) inside a W x H image."""
    k = k % 4
    if k == 0 or len(boxes) == 0:
        return boxes
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    if k == 1:
        out = torch.stack([y1, W - x2, y2, W - x1], dim=1)
    elif k == 2:
        out = torch.stack([W - x2, H - y2, W - x1, H - y1], dim=1)
    else:
        out = torch.stack([H - y2, x1, H - y1, x2], dim=1)
    return out


def _flip_boxes(boxes, W):
    if len(boxes) == 0:
        return boxes
    out = boxes.clone()
    out[:, 0] = W - boxes[:, 2]
    out[:, 2] = W - boxes[:, 0]
    return out


def _merge(dets, iou):
    boxes = torch.cat([d["boxes"] for d in dets]) if dets else torch.zeros((0, 4))
    scores = torch.cat([d["scores"] for d in dets]) if dets else torch.zeros((0,))
    labels = torch.cat([d["labels"] for d in dets]) if dets else torch.zeros((0,), dtype=torch.long)
    if boxes.numel() == 0:
        return boxes.reshape(0, 4), scores, labels
    keep = []
    for c in torch.unique(labels):
        idx = torch.nonzero(labels == c).flatten()
        k = nms(boxes[idx], scores[idx], iou)
        keep.append(idx[k])
    if not keep:
        return boxes[:0], scores[:0], labels[:0]
    keep = torch.cat(keep)
    return boxes[keep], scores[keep], labels[keep]


def main():
    ap = argparse.ArgumentParser(description="multi-scale / multi-orientation TTA")
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--scales", nargs="+", type=int)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--flip", action=argparse.BooleanOptionalAction, default=None,
                    help="add horizontal flip views (default for the frozen protocol)")
    ap.add_argument("--vflip", action="store_true", help="add vertical flip views")
    ap.add_argument("--rot90", action="store_true", help="add 90/180/270 rotated views")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    frozen = cfg.train.get("frozen_protocol", False)
    if args.scales is None:
        args.scales = [cfg.model.size] if frozen else [800]
    if args.flip is None:
        args.flip = bool(frozen)
    if frozen:
        matches_tta = (args.scales == [cfg.model.size] and args.flip and not args.vflip
                       and not args.rot90 and args.iou == 0.5)
        if not matches_tta:
            print("Warning: frozen TTA uses the configured scale, original + horizontal flip and NMS IoU 0.5.")
        if args.split != "test" or args.max_images or cfg.train.stage == "dior_640":
            print("Warning: intermediate stage or partial/validation split. Not a final frozen test result.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(args.weights, map_location="cpu")
    classes = ckpt["classes"]
    num_classes = len(classes) + 1
    mcfg0 = checkpoint_model(cfg, ckpt)
    if frozen and cfg.train.get("study21") and args.split == "test":
        if cfg.train.stage == "dior_640" or ckpt["epoch"] + 1 != cfg.train.epochs:
            raise ValueError("Test requires the completed final stage")
    ratios = infer_aspect_ratios(ckpt["model"], num_classes)
    if ratios and not managed(cfg):
        mcfg0["aspect_ratios"] = ratios
    ann_file = os.path.join(ann_dir(cfg), "instances_%s.json" % args.split)

    ks = [0, 1, 2, 3] if args.rot90 else [0]
    fh_opts = [False, True] if args.flip else [False]
    fv_opts = [False, True] if args.vflip else [False]
    flip_opts = [(a, b) for a in fh_opts for b in fv_opts]
    views = [(k, a, b) for k in ks for (a, b) in flip_opts]
    print("views:", views, "scales:", args.scales, flush=True)

    tuned = cfg.train.get("hardware_profile") == "rtx4090" and device.type == "cuda"
    batch = int(cfg.train.get("tta_batch_size", 1)) if tuned else 1
    workers = int(cfg.data.get("num_workers", 0)) if tuned else 0
    io = {"pin_memory": tuned, "num_workers": workers}
    if workers:
        io["prefetch_factor"] = int(cfg.data.get("prefetch_factor", 2))
    store = {}
    timing = []
    ref_ds = None
    for s in args.scales:
        ds = CocoDetectionDataset(ann_file, transforms=build_eval_transforms({**cfg.data, "test_size": [s, s]}),
                                  max_samples=args.max_images or None)
        if managed(cfg) and ds.classes != classes:
            raise ValueError("TTA dataset and checkpoint class order differ")
        ref_ds = ref_ds or ds
        loader = DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=collate_fn, **io)
        mcfg = dict(mcfg0)
        mcfg["size"] = s
        mcfg["min_size"] = s
        mcfg["max_size"] = s * 2
        model = build_model(mcfg, num_classes).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        n_done = 0
        if tuned:
            torch.cuda.synchronize(device)
        started = perf_counter()
        with torch.inference_mode():
            for images, targets in loader:
                # One image upload, then create views on device. Keep each view
                # separate so the peak detector batch never exceeds the limit.
                originals = [img.to(device, non_blocking=tuned) for img in images]
                for k, fh, fv in views:
                    inputs = []
                    for img in originals:
                        v = torch.rot90(img, k, dims=[1, 2]) if k else img
                        if fh:
                            v = torch.flip(v, dims=[2])
                        if fv:
                            v = torch.flip(v, dims=[1])
                        inputs.append(v)
                    outputs = model(inputs)
                    for out, t in zip(outputs, targets, strict=True):
                        iid = int(t["image_id"])
                        oh, ow = t["orig_size"].tolist()
                        sx, sy = ow / float(s), oh / float(s)
                        b = out["boxes"].detach().cpu().float().clone()
                        if fv and len(b):
                            y1 = b[:, 1].clone()
                            b[:, 1] = s - b[:, 3]
                            b[:, 3] = s - y1
                        if fh:
                            b = _flip_boxes(b, s)
                        if k:
                            b = _rot_boxes(b, (4 - k) % 4, s, s)
                        if len(b):
                            b[:, 0::2] *= sx
                            b[:, 1::2] *= sy
                            b[:, 0::2] = b[:, 0::2].clamp(0, ow)
                            b[:, 1::2] = b[:, 1::2].clamp(0, oh)
                        store.setdefault(iid, []).append({
                            "boxes": b,
                            "scores": out["scores"].detach().cpu().float(),
                            "labels": out["labels"].detach().cpu().long(),
                        })
                n_done += len(targets)
                if n_done % 200 < len(targets):
                    print("  scale %d: %d/%d" % (s, n_done, len(ds)), flush=True)
        elapsed = max(perf_counter() - started, 1e-9)
        timing.append(dict(scale=s, images=n_done, views=len(views), batch=batch,
                           seconds=elapsed, images_per_second=n_done/elapsed))
        print("scale done:", s, timing[-1], flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ev = evaluator_for(cfg, ann_file, ref_ds)
    ev.predictions = []
    for im in ref_ds.images:
        iid = int(im["id"])
        dets = store.get(iid, [])
        boxes, scores, labels = _merge(dets, args.iou)
        for b, sc, lb in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
            cid = ev.label_to_cat.get(int(lb))
            if cid is None:
                continue
            ev.predictions.append({"image_id": iid, "category_id": int(cid),
                                   "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                                   "score": float(sc)})
    metrics = ev.compute(verbose=True)
    metrics["tta_passes"] = timing
    metrics["view_config"] = {"scales": args.scales, "views": [[int(k), bool(a), bool(b)] for k, a, b in views], "iou": args.iou}
    if frozen:
        metrics["protocol_record"] = {
            "stage": cfg.train.stage, "split": args.split, "max_images": args.max_images,
            "seed": cfg.seed, "official_digest": cfg.data.get("official_digest"),
            "matches_frozen_tta": matches_tta and not args.max_images and args.split=="test", "weights": args.weights,
            "epoch_1based": ckpt["epoch"] + 1, "stage_source": ckpt.get("stage_source"),
            "lr": ckpt["config"]["train"].get("lr"),
            "warmup_epochs": ckpt["config"]["train"].get("warmup_epochs"),
        }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, ensure_ascii=False, indent=2)
    print("wrote", args.out)
    print({k: metrics[k] for k in ("AP50", "mAP", "AP75", "APs", "APm", "APl")})


if __name__ == "__main__":
    main()
