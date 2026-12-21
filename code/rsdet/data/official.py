"""Require the published split lists. Counts alone cannot prove provenance."""
import hashlib
import json
from pathlib import Path

COUNTS = {"DIOR": (5862, 5863, 11738), "HRRSD": (5401, 5417, 10943)}
PARTS = ("train", "val", "test")


def split_lists(root, name):
    folders = [p.parent for p in Path(root).rglob("train.txt")
               if p.parent.name.lower() == "imagesets" or
               (p.parent.name.lower() == "main" and p.parent.parent.name.lower() == "imagesets")]
    if len(folders) != 1:
        raise ValueError(f"{name}: expected one official ImageSets[/Main] directory, got {folders}")
    def read(part):
        rows = (folders[0] / (part + ".txt")).read_text(encoding="utf-8-sig").splitlines()
        return [Path(row.split()[0]).stem for row in rows if row.strip()]
    splits = {k: read(k) for k in PARTS}
    flat = sum(splits.values(), [])
    if tuple(map(len, splits.values())) != COUNTS[name] or len(set(flat)) != len(flat):
        raise ValueError(f"{name}: wrong official counts or duplicate image IDs")
    if (folders[0] / "trainval.txt").exists():
        tv = read("trainval")
        if sorted(tv) != sorted(splits["train"] + splits["val"]):
            raise ValueError("trainval differs from train + val")
    return splits


def verify_images(images, splits):
    for part, ids in splits.items():
        actual = [Path(im["file_name"].replace(chr(92), "/")).stem for im in images
                  if im["split"] == part]
        if sorted(actual) != sorted(ids):
            raise ValueError(f"{part}: missing or duplicate images/XML, check horizontal annotations")


def fingerprint(folder, name):
    folder = Path(folder)
    splits = split_lists(folder.parent, name)
    digest = hashlib.sha256()
    seen = set()
    for part in PARTS:
        raw = (folder / f"instances_{part}.json").read_bytes()
        obj = json.loads(raw)
        if obj["info"].get("split_protocol") != "ImageSets" or obj["info"]["name"] != name:
            raise ValueError("Rebuild official COCO files before training")
        images = obj["images"]
        if len(images) != len(splits[part]) or len(obj["categories"]) != (20 if name == "DIOR" else 13):
            raise ValueError(f"{name} {part}: unexpected image or class count")
        verify_images(images, {part: splits[part]})
        ids = {im["id"] for im in images}
        if seen & ids or len(ids) != len(images):
            raise ValueError("Duplicate COCO image IDs")
        seen.update(ids)
        digest.update(raw)
    return digest.hexdigest()
