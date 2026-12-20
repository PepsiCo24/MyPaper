"""Ensemble evaluation: multiple checkpoints (+ optional hflip), fused by per-class NMS."""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader
from torchvision.ops import nms

from ..data.dataset import collate_fn
from ..engine.common import ann_dir, device_of, make_dataset
from ..metrics import DetectionEvaluator
from ..models.detectors import build_model, infer_aspect_ratios
from ..utils.config import load_config
from ..utils.misc import load_checkpoint
from ..engine.versions import checkpoint_model, managed


def load_model(cfg, weights, device):
    ckpt = load_checkpoint(weights, map_location="cpu")
    classes = ckpt.get("classes")
    mcfg = {"model": checkpoint_model(cfg, ckpt)}
    ratios = infer_aspect_ratios(ckpt["model"], len(classes) + 1)
    if ratios and not managed(cfg):
        mcfg["model"] = {**mcfg["model"], "aspect_ratios": ratios}
    model = build_model(mcfg["model"], len(classes) + 1).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, classes, int(mcfg["model"].get("size", 640))


def fuse(dets, iou=0.5):
    boxes = torch.cat([d["boxes"] for d in dets]) if dets else torch.zeros((0, 4))
    scores = torch.cat([d["scores"] for d in dets]) if dets else torch.zeros((0,))
    labels = torch.cat([d["labels"] for d in dets]) if dets else torch.zeros((0,), dtype=torch.long)
    if boxes.numel() == 0:
        return {"boxes": boxes.reshape(0, 4), "scores": scores, "labels": labels}
    keep = []
    for c in torch.unique(labels):
        idx = torch.nonzero(labels == c).flatten()
        keep.append(idx[nms(boxes[idx], scores[idx], iou)])
    keep = torch.cat(keep)
    return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}


def main():
    ap = argparse.ArgumentParser(description="ensemble evaluation")
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = device_of(cfg)
    models, classes, sizes = [], None, []
    for w in args.weights:
        m, cls, size = load_model(cfg, w, device)
        if classes is not None and cls != classes:
            raise SystemExit("class order mismatch between checkpoints: %s" % w)
        classes = classes or cls
        models.append(m)
        sizes.append(size)
    data_size = int(cfg.data.get("test_size", [640, 640])[0])
    if len(set(sizes)) > 1 or sizes[0] != data_size:
        raise SystemExit("model size %s != test_size %s; rebuild data config first" % (set(sizes), data_size))
    print("models:", len(models), "| flip:", args.flip, "| size:", data_size, "| device:", device)

    ann_file = os.path.join(ann_dir(cfg), "instances_%s.json" % args.split)
    ds = make_dataset(cfg, ann_file)
    if args.limit:
        ds.images = ds.images[: args.limit]
    loader = DataLoader(ds, batch_size=int(cfg.train.get("eval_batch_size", 4)),
                        shuffle=False, num_workers=0, collate_fn=collate_fn)
    label_to_cat = {v: k for k, v in ds.cat_id_to_label.items()}
    ev = DetectionEvaluator(ann_file, label_to_cat)

    with torch.no_grad():
        for images, targets in loader:
            images = [i.to(device) for i in images]
            views = [images]
            if args.flip:
                views.append([torch.flip(i, dims=[2]) for i in images])
            per_image = [[] for _ in images]
            for vi, view in enumerate(views):
                for m in models:
                    for k, o in enumerate(m(view)):
                        if vi == 1:
                            w = images[k].shape[2]
                            b = o["boxes"].clone()
                            if len(b):
                                x1 = b[:, 0].clone()
                                x2 = b[:, 2].clone()
                                b[:, 0] = w - x2
                                b[:, 2] = w - x1
                            o = {"boxes": b, "scores": o["scores"], "labels": o["labels"]}
                        per_image[k].append(o)
            ev.update([fuse(d, args.iou) for d in per_image], targets)

    metrics = ev.compute(verbose=True)
    out = args.out or os.path.join(cfg.train.output_dir, "ensemble_%s.json" % args.split)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, ensure_ascii=False, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
