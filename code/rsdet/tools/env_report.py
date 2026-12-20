"""E00: collect environment / dataset / checkpoint facts into a JSON report."""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time


def _run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return (out.stdout or out.stderr or "").strip()
    except Exception as exc:  # pragma: no cover
        return "ERR: %s" % exc


def _pkg(name):
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return None


def _json_split(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return {"images": len(data.get("images", [])), "annotations": len(data.get("annotations", [])),
                "categories": len(data.get("categories", [])), "bytes": os.path.getsize(path)}
    except Exception as exc:
        return {"error": str(exc)}


def main():
    ap = argparse.ArgumentParser(description="environment report")
    ap.add_argument("--out", default=os.path.join("runs", "E00_environment", "environment_report.json"))
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_root = args.data_root or os.path.join(os.path.dirname(root), "datasets")

    rep = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "cwd": os.getcwd(),
           "python": {"version": sys.version, "executable": sys.executable,
                      "prefix": sys.prefix, "conda_env": os.environ.get("CONDA_DEFAULT_ENV")},
           "platform": {"system": platform.system(), "release": platform.release(),
                        "machine": platform.machine(), "processor": platform.processor()}}

    try:
        import torch
        import torchvision
        rep["torch"] = {"version": torch.__version__, "torchvision": torchvision.__version__,
                        "cuda_available": bool(torch.cuda.is_available()),
                        "cuda_version": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                        "device_count": torch.cuda.device_count(), "amp_bf16": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False}
        gpus = []
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            gpus.append({"index": i, "name": prop.name, "total_memory_gb": round(prop.total_memory / 2 ** 30, 2),
                         "capability": "%d.%d" % (prop.major, prop.minor), "multi_processor_count": prop.multi_processor_count})
        rep["gpu"] = {"devices": gpus, "nvidia_smi_L": _run(["nvidia-smi", "-L"]),
                      "nvidia_smi_query": _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu", "--format=csv"])}
    except Exception as exc:
        rep["torch"] = {"error": str(exc)}

    mem = None
    try:
        import psutil
        vm = psutil.virtual_memory()
        mem = {"total_gb": round(vm.total / 2 ** 30, 2), "available_gb": round(vm.available / 2 ** 30, 2)}
    except Exception:
        pass
    rep["system"] = {"cpu_count": os.cpu_count(), "ram": mem,
                     "disk_cwd": {k: round(v / 2 ** 30, 2) for k, v in zip(("total_gb", "used_gb", "free_gb"), shutil.disk_usage(os.getcwd()))},
                     "disk_data": {k: round(v / 2 ** 30, 2) for k, v in zip(("total_gb", "used_gb", "free_gb"), shutil.disk_usage(data_root))} if os.path.exists(data_root) else None}

    rep["packages"] = {p: _pkg(p) for p in ("numpy", "PIL", "yaml", "pycocotools", "cv2", "matplotlib", "pandas", "ultralytics", "scipy")}

    datasets = {}
    for name in ("DIOR", "HRRSD"):
        base = os.path.join(data_root, name)
        entry = {"root": base, "exists": os.path.exists(base), "splits": {}}
        for split in ("train", "val", "test"):
            entry["splits"][split] = _json_split(os.path.join(base, "coco", "instances_%s.json" % split))
        entry["trainval_json"] = os.path.exists(os.path.join(base, "trainval", "instances_train.json"))
        entry["image_dirs"] = [p for p in ("Images", "JpegImages", "images") if os.path.isdir(os.path.join(base, p))]
        datasets[name] = entry
    rep["datasets"] = datasets

    results = os.path.join(root, "results")
    ckpts = sorted(glob.glob(os.path.join(results, "**", "best_model.pth"), recursive=True))
    rep["checkpoints"] = {"count": len(ckpts), "sample": ckpts[:40], "results_dir": results}

    rep["git"] = {"commit": _run(["git", "rev-parse", "HEAD"]), "status": _run(["git", "status", "--porcelain"])}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(rep, fp, ensure_ascii=False, indent=2)

    torch_info = rep.get("torch", {})
    gpu0 = (torch_info.get("devices") or [{}])[0] if isinstance(torch_info.get("devices"), list) else {}
    print("ENV_REPORT %s" % args.out)
    print("python=%s torch=%s cuda=%s gpu=%s" % (sys.version.split()[0], torch_info.get("version"),
                                                  torch_info.get("cuda_available"), gpu0.get("name")))
    for name, entry in datasets.items():
        print("%s: %s" % (name, {k: (v or {}).get("images") for k, v in entry["splits"].items()}))
    print("checkpoints=%d" % len(ckpts))


if __name__ == "__main__":
    main()
