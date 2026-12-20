"""``python -m rsdet.tools.plot_pr_curve``: 由预测 json 绘制 PR 曲线。"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="绘制 PR 曲线")
    parser.add_argument("--preds", required=True, help="evaluate.py --save-preds 生成的 json")
    parser.add_argument("--gt", required=True, help="instances_test.json")
    parser.add_argument("--out", default="results/pr_curve.png")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-classes", type=int, default=12)
    args = parser.parse_args()
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.preds, "r", encoding="utf-8") as fp:
        preds = json.load(fp)
    coco_gt = COCO(args.gt)
    if not preds:
        raise SystemExit("预测为空")
    coco_dt = coco_gt.loadRes(preds)
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
        ev.params.iouThrs = np.array([args.iou])
        ev.evaluate()
        ev.accumulate()
    names = {c["id"]: c["name"] for c in coco_gt.dataset["categories"]}
    cat_ids = coco_gt.getCatIds()
    # 按 AP 排序取前 max_classes 类
    aps = []
    for k, cid in enumerate(cat_ids):
        p = ev.eval["precision"][0, :, k, 0, -1]
        aps.append((float(np.mean(p[p > -1])) if (p > -1).any() else 0.0, cid))
    aps.sort(reverse=True)

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for ap, cid in aps[: args.max_classes]:
        k = cat_ids.index(cid)
        p = ev.eval["precision"][0, :, k, 0, -1]
        r = ev.params.recThrs
        valid = p > -1
        if not valid.any():
            continue
        # 单调化
        p = np.maximum.accumulate(p[::-1])[::-1]
        ax.plot(r[valid], p[valid], label=f"{names[cid]} ({ap:.3f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.set_title(f"PR curves @ IoU={args.iou}")
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
