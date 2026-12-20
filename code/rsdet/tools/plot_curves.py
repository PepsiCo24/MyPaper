"""``python -m rsdet.tools.plot_curves``: 绘制训练损失与验证 mAP 曲线。"""
from __future__ import annotations

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_csv(path):
    with open(path, "r", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def main():
    parser = argparse.ArgumentParser(description="绘制训练曲线")
    parser.add_argument("--csv", nargs="+", required=True, help="metrics.csv 路径 (可多个)")
    parser.add_argument("--out", default="results/curves.png")
    parser.add_argument("--title", default="Training curves")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for path in args.csv:
        rows = read_csv(path)
        if not rows:
            continue
        label = os.path.basename(os.path.dirname(path))
        epochs = [int(r["epoch"]) for r in rows]
        losses = [float(r["train_loss"] or 0) for r in rows]
        maps = [float(r["mAP"]) if r.get("mAP") else float("nan") for r in rows]
        axes[0].plot(epochs, losses, label=label)
        axes[1].plot(epochs, maps, marker="o", markersize=3, label=label)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("train loss")
    axes[0].set_title("Training loss")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("mAP@0.5:0.95")
    axes[1].set_title("Validation mAP")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(args.title)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
