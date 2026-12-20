"""COCO 指标评估 (mAP / AP50 / AP75 / APs/APm/APl / F1)。"""
from __future__ import annotations

import contextlib
import io
import json
import os
from typing import Dict, List, Optional

import numpy as np
import torch
from torchvision.ops import box_iou


class DetectionEvaluator:
    """累积模型输出, 计算 COCO 指标与最优 F1。"""

    def __init__(self, ann_file: str, label_to_cat: Dict[int, int],
                 cat_names: Optional[Dict[int, str]] = None, iou_thresh: float = 0.5):
        from pycocotools.coco import COCO

        self.ann_file = ann_file
        with open(ann_file, "r", encoding="utf-8") as fp:
            self.gt = json.load(fp)
        self.coco_gt = COCO(ann_file)
        self.label_to_cat = label_to_cat
        self.cat_names = cat_names or {c["id"]: c["name"] for c in self.gt["categories"]}
        self.iou_thresh = iou_thresh
        self.predictions: List[Dict] = []
        self.records: List[Dict] = []  # 用于 F1: 每图 GT 与预测

    def update(self, outputs: List[Dict], targets: List[Dict]) -> None:
        for out, tgt in zip(outputs, targets):
            img_id = int(tgt["image_id"])
            orig_h, orig_w = tgt["orig_size"].tolist()
            size_h, size_w = tgt["size"].tolist()
            sx, sy = orig_w / size_w, orig_h / size_h
            boxes = out["boxes"].detach().cpu().float()
            scores = out["scores"].detach().cpu().float()
            labels = out["labels"].detach().cpu().long()
            if len(boxes):
                boxes = boxes.clone()
                boxes[:, 0::2] *= sx
                boxes[:, 1::2] *= sy
                boxes[:, 0::2] = boxes[:, 0::2].clamp(0, orig_w)
                boxes[:, 1::2] = boxes[:, 1::2].clamp(0, orig_h)
            for box, score, label in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
                cat_id = self.label_to_cat.get(label)
                if cat_id is None:
                    continue
                x1, y1, x2, y2 = box
                self.predictions.append({
                    "image_id": img_id, "category_id": cat_id,
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score),
                })
            # F1 records use the same original image coordinates as the predictions.
            gt_boxes = tgt["boxes"].detach().cpu().float().clone()
            gt_boxes[:, 0::2] *= sx
            gt_boxes[:, 1::2] *= sy
            self.records.append({
                "image_id": img_id,
                "pred": {"boxes": boxes.numpy(), "scores": scores.numpy(), "labels": labels.numpy()},
                "gt": {"boxes": gt_boxes.numpy(), "labels": tgt["labels"].detach().cpu().numpy()},
            })

    def compute(self, verbose: bool = False) -> Dict:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        result = {"mAP": 0.0, "AP50": 0.0, "AP75": 0.0, "APs": 0.0, "APm": 0.0, "APl": 0.0,
                  "F1": 0.0, "num_pred": len(self.predictions)}
        if not self.predictions:
            return result
        coco_dt = self.coco_gt.loadRes(self.predictions)
        # 只保留有 GT 的类别, 避免空类别污染均值
        cat_ids = sorted(self.coco_gt.getCatIds())
        with contextlib.redirect_stdout(io.StringIO()):
            coco_eval = COCOeval(self.coco_gt, coco_dt, iouType="bbox")
            coco_eval.params.catIds = cat_ids
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
        stats = coco_eval.stats
        result.update({
            "mAP": float(stats[0]), "AP50": float(stats[1]), "AP75": float(stats[2]),
            "APs": float(stats[3]), "APm": float(stats[4]), "APl": float(stats[5]),
        })
        # 逐类别 AP@0.5:0.95
        precision = coco_eval.eval["precision"]  # [T, R, K, A, M]
        per_class = {}
        for k, cat_id in enumerate(cat_ids):
            p = precision[:, :, k, 0, -1]
            p = p[p > -1]
            per_class[self.cat_names.get(cat_id, str(cat_id))] = float(np.mean(p)) if p.size else 0.0
        result["per_class_ap"] = per_class
        result["F1"] = self._best_f1()
        if verbose:
            print(json.dumps({k: v for k, v in result.items() if k != "per_class_ap"},
                             indent=2, ensure_ascii=False))
        return result

    def _best_f1(self) -> float:
        """在 IoU=0.5 上以置信度阈值扫描, 取最大 micro-F1。"""
        if not self.records:
            return 0.0
        all_scores = np.concatenate([r["pred"]["scores"] for r in self.records]) if self.records else np.array([])
        if all_scores.size == 0:
            return 0.0
        thresholds = np.arange(0.05, 1.0, 0.05)
        best = 0.0
        for th in thresholds:
            tp = fp = n_gt = 0
            for rec in self.records:
                gt_boxes, gt_labels = rec["gt"]["boxes"], rec["gt"]["labels"]
                n_gt += len(gt_boxes)
                pred = rec["pred"]
                keep = pred["scores"] >= th
                pb, pl = pred["boxes"][keep], pred["labels"][keep]
                if len(pb) == 0:
                    continue
                matched = np.zeros(len(gt_boxes), dtype=bool)
                order = np.argsort(-pred["scores"][keep])
                pb, pl = pb[order], pl[order]
                if len(gt_boxes) == 0:
                    fp += len(pb)
                    continue
                ious = box_iou(torch.as_tensor(pb), torch.as_tensor(gt_boxes)).numpy()
                for i in range(len(pb)):
                    same = gt_labels == pl[i]
                    if not same.any():
                        fp += 1
                        continue
                    iou_row = np.where(same, ious[i], -1)
                    j = int(np.argmax(iou_row))
                    if iou_row[j] >= self.iou_thresh and not matched[j]:
                        matched[j] = True
                        tp += 1
                    else:
                        fp += 1
            precision = tp / max(tp + fp, 1)
            recall = tp / max(n_gt, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-9)
            best = max(best, f1)
        return float(best)

    def reset(self) -> None:
        self.predictions.clear()
        self.records.clear()
