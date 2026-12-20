"""``python -m rsdet.tools.bench``: 参数量 / 推理时延基准。"""
from __future__ import annotations

import argparse
import time

import torch

from ..engine.common import device_of
from ..models.detectors import build_model
from ..utils.config import load_config
from ..utils.misc import count_parameters


def main():
    parser = argparse.ArgumentParser(description="模型参数量与推理速度")
    parser.add_argument("--config", required=True)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--classes", type=int, default=21)
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = device_of(cfg)
    model = build_model(cfg.model, args.classes).to(device).eval()
    params = count_parameters(model)
    dummy = torch.rand(3, args.size, args.size, device=device)
    with torch.no_grad():
        model([dummy])  # warmup
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.time()
        for _ in range(args.iters):
            model([dummy])
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.time() - start) / args.iters
    print(f"model       : {cfg.model.name}")
    print(f"device      : {device}")
    print(f"params      : {params / 1e6:.2f} M")
    print(f"latency     : {elapsed * 1000:.1f} ms/img  ({1 / elapsed:.1f} FPS, batch=1)")


if __name__ == "__main__":
    main()
