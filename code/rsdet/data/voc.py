"""VOC XML 解析与 COCO 格式构建。"""
from __future__ import annotations

import glob
import json
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def parse_voc_xml(path: str) -> Dict:
    """解析单个 VOC 标注文件, 返回 size / objects。"""
    tree = ET.parse(path)
    root = tree.getroot()
    size = root.find("size")
    width = int(float(size.findtext("width"))) if size is not None and size.findtext("width") else 0
    height = int(float(size.findtext("height"))) if size is not None and size.findtext("height") else 0
    objs = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bnd = obj.find("bndbox")
        if not name or bnd is None:
            continue
        try:
            x1 = float(bnd.findtext("xmin"))
            y1 = float(bnd.findtext("ymin"))
            x2 = float(bnd.findtext("xmax"))
            y2 = float(bnd.findtext("ymax"))
        except (TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        objs.append({"name": name, "bbox": [x1, y1, x2, y2]})
    return {"width": width, "height": height, "objects": objs, "path": path}


def canonical_class(name: str, class_map: Optional[Dict[str, str]] = None) -> str:
    """类别名规范化 (去空格/小写匹配, 但保留 T junction 的写法)。"""
    raw = " ".join(name.replace("_", " ").split())
    if class_map:
        for key, value in class_map.items():
            if key.lower() == raw.lower():
                return value
    return raw


def scan_images(image_dirs: Sequence[str]) -> Dict[str, str]:
    """建立 文件名(不含扩展名) -> 图像绝对路径 的索引。"""
    index: Dict[str, str] = {}
    for directory in image_dirs:
        if not os.path.isdir(directory):
            continue
        for ext in IMAGE_EXTS:
            for path in glob.glob(os.path.join(directory, "**", "*" + ext), recursive=True):
                stem = os.path.splitext(os.path.basename(path))[0]
                if stem in index:  # 保留第一个, 避免 train/test 同名覆盖
                    continue
                index[stem] = os.path.abspath(path)
    return index


def read_split_file(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as fp:
        return [line.strip() for line in fp if line.strip()]


def build_coco(
    name: str,
    xml_files: Sequence[str],
    image_index: Dict[str, str],
    splits: Dict[str, Sequence[str]],
    image_root: str,
    class_map: Optional[Dict[str, str]] = None,
    min_size: float = 1.0,
    ignore_classes: Sequence[str] = (),
    logger=None,
) -> Dict:
    """把 VOC 标注集合转换为 COCO 字典。

    Args:
        xml_files: 标注文件列表
        image_index: stem -> 图像路径
        splits: {"train": [stems], "val": [...], "test": [...]}
        image_root: 图像根目录, 写入 json 供 Dataset 使用
    """
    stem_to_split = {}
    for split, stems in splits.items():
        for stem in stems:
            stem_to_split.setdefault(stem, split)

    images, annotations = [], []
    categories: Dict[str, int] = {}
    missing_images, skipped_boxes = 0, 0
    img_id = 0
    ann_id = 0

    for xml_path in xml_files:
        stem = os.path.splitext(os.path.basename(xml_path))[0]
        if stem not in stem_to_split:
            continue
        img_path = image_index.get(stem)
        if img_path is None:
            missing_images += 1
            continue
        info = parse_voc_xml(xml_path)
        width, height = info["width"], info["height"]
        if width <= 0 or height <= 0:
            from PIL import Image

            with Image.open(img_path) as im:
                width, height = im.size
        img_id += 1
        rel = os.path.relpath(img_path, image_root)
        images.append({
            "id": img_id, "file_name": rel, "width": width, "height": height,
            "split": stem_to_split[stem],
        })
        for obj in info["objects"]:
            if obj["name"] in ignore_classes:
                continue
            cname = canonical_class(obj["name"], class_map)
            if cname not in categories:
                categories[cname] = len(categories) + 1
            x1, y1, x2, y2 = obj["bbox"]
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(width), x2), min(float(height), y2)
            w, h = x2 - x1, y2 - y1
            if w < min_size or h < min_size:
                skipped_boxes += 1
                continue
            ann_id += 1
            annotations.append({
                "id": ann_id, "image_id": img_id, "category_id": categories[cname],
                "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                "area": round(w * h, 2), "iscrowd": 0,
            })

    coco = {
        "info": {"name": name, "image_root": os.path.abspath(image_root)},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": cid, "name": cname, "supercategory": "object"}
            for cname, cid in sorted(categories.items(), key=lambda kv: kv[1])
        ],
    }
    if logger:
        logger.info(
            f"[{name}] images={len(images)} anns={len(annotations)} classes={len(categories)} "
            f"missing_images={missing_images} skipped_boxes={skipped_boxes}"
        )
    return coco


def random_split(stems: Iterable[str], ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
                 seed: int = 42) -> Dict[str, List[str]]:
    stems = sorted(set(stems))
    rng = random.Random(seed)
    rng.shuffle(stems)
    n = len(stems)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    return {
        "train": stems[:n_train],
        "val": stems[n_train:n_train + n_val],
        "test": stems[n_train + n_val:],
    }


def dataset_stats(coco: Dict) -> Dict:
    """类别分布 / 目标尺寸分布, 供论文数据集描述使用。"""
    from collections import defaultdict as _dd

    cats = {c["id"]: c["name"] for c in coco["categories"]}
    per_class = Counter()
    areas = []
    boxes_per_img = _dd(int)
    for ann in coco["annotations"]:
        per_class[cats[ann["category_id"]]] += 1
        areas.append(ann["area"])
        boxes_per_img[ann["image_id"]] += 1
    split_counts = Counter(img.get("split", "unknown") for img in coco["images"])

    def size_bucket(area):
        # COCO 定义: small < 32^2, medium < 96^2, large >= 96^2
        if area < 32 * 32:
            return "small"
        if area < 96 * 96:
            return "medium"
        return "large"

    buckets = Counter(size_bucket(a) for a in areas)
    total = max(len(areas), 1)
    return {
        "num_images": len(coco["images"]),
        "num_instances": len(coco["annotations"]),
        "num_classes": len(coco["categories"]),
        "images_per_split": dict(split_counts),
        "instances_per_class": dict(sorted(per_class.items(), key=lambda kv: -kv[1])),
        "size_ratio": {k: round(v / total, 4) for k, v in buckets.items()},
        "boxes_per_image_mean": round(sum(boxes_per_img.values()) / max(len(boxes_per_img), 1), 3),
        "class_names": [c["name"] for c in coco["categories"]],
    }


def save_json(obj: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(obj, fp, ensure_ascii=False)
