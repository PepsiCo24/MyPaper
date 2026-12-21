"""DIOR / HRRSD 数据集目录发现与 COCO 标注构建。

两个数据集的原始发布结构并不统一, 这里做尽力而为的自动发现:
- DIOR: Images_{trainval,test}.zip / Annotations_trainval.zip, 也可能已解压为
  JPEGImages-trainval/ + Annotations/Horizontal Bounding Boxes/
- HRRSD: OPT2017/{JPEGImages,Annotations,labels,ImageSets/Main}
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional

from .official import split_lists, verify_images
from .voc import (build_coco, dataset_stats,
                  save_json, scan_images)


def _find_dirs(root: str, keywords: List[str]) -> List[str]:
    hits = []
    for dirpath, dirnames, _ in os.walk(root):
        base = os.path.basename(dirpath).lower()
        if any(k in base for k in keywords):
            hits.append(dirpath)
    return hits


def _xmls(dirs: List[str]) -> List[str]:
    out = []
    for d in dirs:
        out.extend(glob.glob(os.path.join(d, "**", "*.xml"), recursive=True))
    return sorted(set(out))


# --------------------------------------------------------------------------- #
# DIOR
# --------------------------------------------------------------------------- #
# 原始标注中的类别名 -> 论文中使用的可读名称
DIOR_CLASS_MAP = {
    "storagetank": "storage tank",
    "tenniscourt": "tennis court",
    "baseballfield": "baseball field",
    "groundtrackfield": "ground track field",
    "basketballcourt": "basketball court",
    "golffield": "golf field",
    "trainstation": "train station",
    "Expressway-Service-area": "expressway service area",
    "Expressway-toll-station": "expressway toll station",
}

def discover_dior(root: str) -> Dict:
    """返回 {'annotations': [xml...], 'image_dirs': [...], 'image_root': str}"""
    ann_dirs = _find_dirs(root, ["annotation"])
    if not ann_dirs:
        raise FileNotFoundError(f"{root} 下未找到 Annotations 目录, 请先解压 DIOR")
    xml_files = _xmls(ann_dirs)
    horizontal = [p for p in xml_files if "horizontal" in p.lower() or "hbb" in p.lower()]
    xml_files = horizontal or xml_files
    if not xml_files:
        raise FileNotFoundError(f"{root} 下未找到 xml 标注")

    image_dirs = _find_dirs(root, ["jpegimage", "image"])
    image_dirs = [d for d in image_dirs if "annot" not in d.lower()]
    if not image_dirs:
        raise FileNotFoundError(f"{root} 下未找到图像目录")

    # 图像根目录: 取所有图像目录的公共父级 (单目录时即其父级, 保持 file_name 简洁)
    common = os.path.commonpath([os.path.abspath(d) for d in image_dirs]) if len(image_dirs) > 1 else os.path.dirname(os.path.abspath(image_dirs[0]))
    if len(image_dirs) == 1:
        common = os.path.abspath(image_dirs[0])
    return {"annotations": xml_files, "image_dirs": image_dirs, "image_root": common}


def prepare_dior(root: str, out_dir: str, ratios=(0.8, 0.1, 0.1), seed: int = 42,
                 logger=None, sample_fraction: float = 1.0) -> Dict:
    info = discover_dior(root)
    image_index = scan_images(info["image_dirs"])
    if logger:
        logger.info(f"DIOR: xml={len(info['annotations'])}, images={len(image_index)}")

    splits = split_lists(root, "DIOR")

    if sample_fraction < 1.0:
        import random as _random

        rng = _random.Random(seed)
        splits = {k: rng.sample(v, max(1, int(len(v) * sample_fraction))) for k, v in splits.items()}

    coco = build_coco("DIOR", info["annotations"], image_index, splits, info["image_root"],
                      class_map=DIOR_CLASS_MAP, logger=logger)
    # 存相对路径, 便于把 datasets 整体拷到别的机器/盘符
    verify_images(coco["images"], splits)
    coco["info"]["split_protocol"] = "ImageSets" if sample_fraction == 1 else "debug"
    coco["info"]["image_root"] = os.path.relpath(info["image_root"], out_dir).replace(os.sep, "/")
    coco["info"]["root"] = os.path.relpath(os.path.abspath(root), out_dir).replace(os.sep, "/")
    save_json(coco, os.path.join(out_dir, "instances_all.json"))
    for split in ("train", "val", "test"):
        sub = {k: v for k, v in coco.items()}
        sub["images"] = [im for im in coco["images"] if im["split"] == split]
        ids = {im["id"] for im in sub["images"]}
        sub["annotations"] = [a for a in coco["annotations"] if a["image_id"] in ids]
        save_json(sub, os.path.join(out_dir, f"instances_{split}.json"))
    stats = dataset_stats(coco)
    save_json(stats, os.path.join(out_dir, "stats.json"))
    return {"stats": stats, "coco": coco}


# --------------------------------------------------------------------------- #
# HRRSD
# --------------------------------------------------------------------------- #
def discover_hrrsd(root: str) -> Dict:
    ann_dirs = _find_dirs(root, ["annotation"])
    if not ann_dirs:
        raise FileNotFoundError(f"{root} 下未找到 Annotations 目录, 请先解压 HRRSD")
    xml_files = _xmls(ann_dirs)
    image_dirs = [d for d in _find_dirs(root, ["jpegimage", "image"]) if "annot" not in d.lower()]
    if not image_dirs:
        raise FileNotFoundError(f"{root} 下未找到 JPEGImages 目录")
    common = os.path.abspath(image_dirs[0]) if len(image_dirs) == 1 else os.path.commonpath(
        [os.path.abspath(d) for d in image_dirs])
    # 划分文件
    split_dir = None
    for d in _find_dirs(root, ["imagesets"]):
        split_dir = os.path.join(d, "Main") if os.path.isdir(os.path.join(d, "Main")) else d
        break
    return {"annotations": xml_files, "image_dirs": image_dirs, "image_root": common,
            "split_dir": split_dir}


def prepare_hrrsd(root: str, out_dir: str, ratios=(0.8, 0.1, 0.1), seed: int = 42,
                  logger=None, sample_fraction: float = 1.0) -> Dict:
    info = discover_hrrsd(root)
    image_index = scan_images(info["image_dirs"])
    if logger:
        logger.info(f"HRRSD: xml={len(info['annotations'])}, images={len(image_index)}")

    splits = split_lists(root, "HRRSD")

    if sample_fraction < 1.0:
        import random as _random

        rng = _random.Random(seed)
        splits = {k: rng.sample(v, max(1, int(len(v) * sample_fraction))) for k, v in splits.items()}

    coco = build_coco("HRRSD", info["annotations"], image_index, splits, info["image_root"],
                      ignore_classes=("snail_crowling",), logger=logger)
    verify_images(coco["images"], splits)
    coco["info"]["split_protocol"] = "ImageSets" if sample_fraction == 1 else "debug"
    coco["info"]["image_root"] = os.path.relpath(info["image_root"], out_dir).replace(os.sep, "/")
    coco["info"]["root"] = os.path.relpath(os.path.abspath(root), out_dir).replace(os.sep, "/")
    save_json(coco, os.path.join(out_dir, "instances_all.json"))
    for split in ("train", "val", "test"):
        sub = {k: v for k, v in coco.items()}
        sub["images"] = [im for im in coco["images"] if im["split"] == split]
        ids = {im["id"] for im in sub["images"]}
        sub["annotations"] = [a for a in coco["annotations"] if a["image_id"] in ids]
        save_json(sub, os.path.join(out_dir, f"instances_{split}.json"))
    stats = dataset_stats(coco)
    save_json(stats, os.path.join(out_dir, "stats.json"))
    return {"stats": stats, "coco": coco}
