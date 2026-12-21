"""COCO 标注数据集与数据增强。"""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float().div_(255.0)
    return t


def _resize(img: np.ndarray, boxes: np.ndarray, size: Tuple[int, int]):
    """size=(h, w)"""
    h, w = size
    oh, ow = img.shape[:2]
    if (oh, ow) == (h, w):
        return img, boxes
    img = np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))
    sx, sy = w / ow, h / oh
    boxes = boxes.copy()
    boxes[:, [0, 2]] *= sx
    boxes[:, [1, 3]] *= sy
    return img, boxes


class Compose:
    def __init__(self, ops: Sequence):
        self.ops = ops

    def __call__(self, img: np.ndarray, boxes: np.ndarray, labels: np.ndarray):
        for op in self.ops:
            img, boxes, labels = op(img, boxes, labels)
        return img, boxes, labels


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img, boxes, labels):
        if random.random() < self.p:
            img = img[:, ::-1, :]
            w = img.shape[1]
            if len(boxes):
                x1 = boxes[:, 0].copy()
                boxes[:, 0] = w - boxes[:, 2]
                boxes[:, 2] = w - x1
        return img, boxes, labels


class RandomResize:
    """在给定尺寸范围内随机缩放 (长边/短边策略: 直接缩放到 size*scale)。"""

    def __init__(self, base_size=(640, 640), scale_range=(0.75, 1.25), p: float = 0.5):
        self.base = base_size
        self.range = scale_range
        self.p = p

    def __call__(self, img, boxes, labels):
        h, w = self.base
        scale = random.uniform(*self.range) if random.random() < self.p else 1.0
        size = (max(32, int(round(h * scale))), max(32, int(round(w * scale))))
        img, boxes = _resize(img, boxes, size)
        return img, boxes, labels


class FixedResize:
    def __init__(self, size=(640, 640)):
        self.size = size

    def __call__(self, img, boxes, labels):
        img, boxes = _resize(img, boxes, self.size)
        return img, boxes, labels


class ColorJitter:
    def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2, p: float = 0.5):
        self.p = p
        self.b, self.c, self.s = brightness, contrast, saturation

    def __call__(self, img, boxes, labels):
        if random.random() >= self.p:
            return img, boxes, labels
        x = img.astype(np.float32)
        if self.b > 0:
            x = x * random.uniform(1 - self.b, 1 + self.b)
        if self.c > 0:
            mean = x.mean(axis=(0, 1), keepdims=True)
            x = (x - mean) * random.uniform(1 - self.c, 1 + self.c) + mean
        if self.s > 0:
            gray = x.mean(axis=2, keepdims=True)
            x = (x - gray) * random.uniform(1 - self.s, 1 + self.s) + gray
        return np.clip(x, 0, 255).astype(np.uint8), boxes, labels


class RandomBlur:
    def __init__(self, p: float = 0.1):
        self.p = p

    def __call__(self, img, boxes, labels):
        if random.random() < self.p:
            from PIL import ImageFilter

            img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(1.0)))
        return img, boxes, labels


def build_train_transforms(cfg: Dict):
    size = tuple(cfg.get("train_size", [640, 640]))
    aug = cfg.get("augment", {}) or {}
    ops = [RandomHorizontalFlip(p=aug.get("hflip", 0.5))]
    if aug.get("random_scale", True):
        ops.append(RandomResize(size, tuple(aug.get("scale_range", [0.8, 1.25])),
                                p=aug.get("scale_prob", 0.5)))
    if aug.get("color_jitter", 0.2) > 0:
        ops.append(ColorJitter(aug.get("color_jitter", 0.2), aug.get("color_jitter", 0.2),
                               aug.get("color_jitter", 0.2), p=aug.get("color_prob", 0.5)))
    if aug.get("blur_prob", 0.0) > 0:
        ops.append(RandomBlur(aug["blur_prob"]))
    ops.append(FixedResize(size))
    return Compose(ops)


def build_eval_transforms(cfg: Dict):
    return Compose([FixedResize(tuple(cfg.get("test_size", cfg.get("train_size", [640, 640]))))])


class CocoDetectionDataset(Dataset):
    """读取 COCO 格式标注, 输出 torchvision detection 模型的 (image, target)。"""

    def __init__(self, ann_file: str, transforms=None, skip_empty: bool = False,
                 max_samples: Optional[int] = None, min_box: float = 1.0, *,
                 uint8_images: bool = False):
        self.uint8_images = uint8_images
        with open(ann_file, "r", encoding="utf-8") as fp:
            self.coco = json.load(fp)
        self.root = self.coco.get("info", {}).get("image_root") or os.path.dirname(ann_file)
        if not os.path.isabs(self.root):
            self.root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(ann_file)), self.root))
        self.transforms = transforms
        self.images = self.coco["images"]
        self.min_box = min_box
        self.anns_by_img: Dict[int, List[Dict]] = {}
        for ann in self.coco["annotations"]:
            self.anns_by_img.setdefault(ann["image_id"], []).append(ann)

        # 连续类别 id (torchvision 要求 1..N)
        cats = sorted(self.coco["categories"], key=lambda c: c["id"])
        self.classes = [c["name"] for c in cats]
        self.cat_id_to_label = {c["id"]: i + 1 for i, c in enumerate(cats)}
        self.num_classes = len(self.classes)

        if skip_empty:
            self.images = [im for im in self.images if im["id"] in self.anns_by_img]
        if max_samples:
            self.images = self.images[: max_samples]
        self.img_ids = [im["id"] for im in self.images]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index: int):
        info = self.images[index]
        path = os.path.join(self.root, info["file_name"])
        with Image.open(path) as im:
            img = np.asarray(im.convert("RGB"))
        anns = self.anns_by_img.get(info["id"], [])
        boxes = np.array([a["bbox"] for a in anns], dtype=np.float32).reshape(-1, 4)
        labels = np.array([self.cat_id_to_label[a["category_id"]] for a in anns], dtype=np.int64)
        # xywh -> xyxy
        if len(boxes):
            boxes[:, 2] = boxes[:, 0] + boxes[:, 2]
            boxes[:, 3] = boxes[:, 1] + boxes[:, 3]
        h0, w0 = img.shape[:2]
        if self.transforms is not None:
            img, boxes, labels = self.transforms(img, boxes, labels)
        if len(boxes):
            boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, img.shape[1])
            boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, img.shape[0])
            keep = ((boxes[:, 2] - boxes[:, 0]) >= self.min_box) & ((boxes[:, 3] - boxes[:, 1]) >= self.min_box)
            boxes, labels = boxes[keep], labels[keep]
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64).reshape(-1),
            "image_id": int(info["id"]),
            "area": torch.as_tensor(
                (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), dtype=torch.float32
            ).reshape(-1) if len(boxes) else torch.zeros(0),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
            "orig_size": torch.tensor([h0, w0], dtype=torch.int64),
            "size": torch.tensor(img.shape[:2], dtype=torch.int64),
        }
        if self.uint8_images:
            # PIL transforms have finished. Normalize once per batch on the GPU.
            return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))), target
        return _to_tensor(img), target


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_dataset(cfg: Dict, split: str, transforms=None, dataset: Optional[str] = None):
    dataset = dataset or cfg.get("dataset", "DIOR")
    ann_dir = cfg["annotations_dir"].format(dataset=dataset)
    ann_file = os.path.join(ann_dir, f"instances_{split}.json")
    if not os.path.exists(ann_file):
        raise FileNotFoundError(
            f"未找到 {ann_file}, 请先运行 python -m rsdet.tools.prepare_data --dataset {dataset}"
        )
    return CocoDetectionDataset(
        ann_file, transforms=transforms, skip_empty=bool(cfg.get("skip_empty", False)),
        max_samples=cfg.get("max_samples"),
    )
