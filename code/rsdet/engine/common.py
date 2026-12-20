"""训练/评估公共工具。"""
from __future__ import annotations

import json
import os
from typing import Dict, Tuple

import torch

from ..data.dataset import CocoDetectionDataset, build_eval_transforms
from ..metrics import DetectionEvaluator
from ..models.detectors import build_model, infer_aspect_ratios
from ..utils.config import Config
from ..utils.misc import load_checkpoint
from .versions import checkpoint_model, managed


def ann_dir(cfg: Config) -> str:
    path = str(cfg.data.annotations_dir)
    try:
        return path.format(dataset=cfg.data.dataset)
    except (KeyError, IndexError):
        return path


def device_of(cfg: Config) -> torch.device:
    name = cfg.train.get("device", "auto") if "train" in cfg else "auto"
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_trained(cfg: Config, weights: str = None) -> Tuple[torch.nn.Module, Dict, torch.device]:
    """根据配置/权重加载模型与类别信息。"""
    device = device_of(cfg)
    filename = "last_model.pth" if cfg.data.get("train_split") == "trainval" else "best_model.pth"
    if cfg.train.get("study21") and cfg.data.get("train_split") != "trainval":
        filename = "best_map50.pth"
    weights = weights or cfg.eval.get("weights") or os.path.join(cfg.train.output_dir, filename)
    ckpt = load_checkpoint(weights, map_location="cpu")
    classes = ckpt.get("classes")
    if classes is None:
        classes_path = os.path.join(os.path.dirname(weights), "classes.json")
        with open(classes_path, "r", encoding="utf-8") as fp:
            classes = json.load(fp)["classes"]
    mcfg = checkpoint_model(cfg, ckpt)
    ratios = infer_aspect_ratios(ckpt["model"], len(classes) + 1)
    if ratios and not managed(cfg):
        mcfg = {**mcfg, "aspect_ratios": ratios}
    model = build_model(mcfg, len(classes) + 1).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, {"classes": classes, "epoch": ckpt.get("epoch"), "best_map": ckpt.get("best_map")}, device


def make_dataset(cfg: Config, ann_file: str) -> CocoDetectionDataset:
    return CocoDetectionDataset(ann_file, transforms=build_eval_transforms(cfg.data),
                                max_samples=cfg.data.get("max_test_samples"))


def evaluator_for(cfg: Config, ann_file: str, dataset) -> DetectionEvaluator:
    label_to_cat = {v: k for k, v in dataset.cat_id_to_label.items()}
    return DetectionEvaluator(ann_file, label_to_cat)
