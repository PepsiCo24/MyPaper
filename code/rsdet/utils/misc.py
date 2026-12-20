"""日志、随机种子、checkpoint、通用小工具。"""
from __future__ import annotations

import csv
import logging
import os
import random
import sys
import time
from typing import Dict, Optional

import numpy as np


def setup_logger(log_file: Optional[str] = None, name: str = "rsdet") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


class CsvLogger:
    """把每个 epoch 的训练/验证指标写入 CSV, 便于 plot_curves.py 绘图。"""

    def __init__(self, path: str, fieldnames=None):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.fieldnames = fieldnames or [
            "epoch", "lr", "train_loss", "loss_cls", "loss_box", "loss_rpn_box", "loss_obj",
            "mAP", "AP50", "AP75", "F1", "time",
        ]
        self._init = os.path.exists(path)

    def log(self, row: Dict) -> None:
        row = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}
        with open(self.path, "a", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=self.fieldnames, extrasaction="ignore")
            if not self._init:
                writer.writeheader()
                self._init = True
            writer.writerow(row)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1):
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / max(self.count, 1)


class Timer:
    def __init__(self):
        self.start = time.time()

    def elapsed(self) -> str:
        sec = time.time() - self.start
        m, s = divmod(int(sec), 60)
        h, m = divmod(m, 60)
        if h:
            return f"{h}h{m:02d}m{s:02d}s"
        return f"{m}m{s:02d}s"


def save_checkpoint(state: Dict, path: str) -> None:
    import torch

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, map_location="cpu") -> Dict:
    import torch

    return torch.load(path, map_location=map_location, weights_only=False)
