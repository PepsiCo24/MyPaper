"""数据子模块。"""
from .dior import prepare_dior, prepare_hrrsd

try:  # 标注构建不需要 torch, 缺失时仍可使用 prepare_data
    from .dataset import (CocoDetectionDataset, build_dataset, build_eval_transforms,
                          build_train_transforms, collate_fn)
except ImportError:  # pragma: no cover
    CocoDetectionDataset = build_dataset = None  # type: ignore
    build_train_transforms = build_eval_transforms = collate_fn = None  # type: ignore

__all__ = [
    "CocoDetectionDataset", "build_dataset", "build_train_transforms",
    "build_eval_transforms", "collate_fn", "prepare_dior", "prepare_hrrsd",
]
