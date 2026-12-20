"""E02: scan result directories and map checkpoints to their config/metrics."""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import torch


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="scan checkpoints")
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default=os.path.join("runs", "E02_reproduce", "checkpoint_index.json"))
    ap.add_argument("--max", type=int, default=0, help="limit number of checkpoints (0 = all)")
    args = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(args.root, "**", "*.pth"), recursive=True))
    best = [p for p in paths if os.path.basename(p) == "best_model.pth"]
    chosen = best or paths
    if args.max:
        chosen = chosen[: args.max]
    rows = []
    for path in chosen:
        row = {"checkpoint": path, "size_mb": round(os.path.getsize(path) / 2 ** 20, 1),
               "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))}
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            cfg = ckpt.get("config") or {}
            model_cfg = cfg.get("model") or {}
            data_cfg = cfg.get("data") or {}
            row.update({"epoch": ckpt.get("epoch"), "best_map": ckpt.get("best_map"),
                        "classes": len(ckpt.get("classes") or []),
                        "model": {k: model_cfg.get(k) for k in ("name", "backbone", "attention", "asff", "context", "size", "aspect_ratios")},
                        "dataset": data_cfg.get("dataset"), "train_size": data_cfg.get("train_size"),
                        "epochs": (cfg.get("train") or {}).get("epochs")})
        except Exception as exc:
            row["error"] = str(exc)
        run_dir = os.path.dirname(path)
        tm = _read_json(os.path.join(run_dir, "test_metrics.json"))
        if tm:
            row["test_AP50"] = tm.get("AP50")
            row["test_mAP"] = tm.get("mAP")
        cfg_yaml = os.path.join(run_dir, "config.yaml")
        if os.path.exists(cfg_yaml):
            row["config_yaml"] = cfg_yaml
        rows.append(row)
        print("%-70s AP50=%s epoch=%s" % (path, row.get("test_AP50"), row.get("epoch")))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump({"root": args.root, "count": len(rows), "checkpoints": rows}, fp, ensure_ascii=False, indent=2)
    print("CHECKPOINT_INDEX", args.out, "count=", len(rows))


if __name__ == "__main__":
    main()
