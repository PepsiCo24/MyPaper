"""检测模型构建: Faster R-CNN / RetinaNet / SSD / 本文方法。"""
from __future__ import annotations

from functools import partial
from typing import Dict, List

import torch
import torch.nn as nn
from torchvision.models.detection import FasterRCNN, RetinaNet, SSD300_VGG16_Weights, ssd300_vgg16
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead
from torchvision.models.detection.retinanet import RetinaNetHead
from torchvision.ops import MultiScaleRoIAlign
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, retinanet_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.retinanet import RetinaNet_ResNet50_FPN_V2_Weights

from .backbone import build_backbone
from ..utils.config import resolve_model

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_ANCHORS = [32, 64, 128, 256, 512]


def _anchor_generator(sizes: List[int], ratios=(0.5, 1.0, 2.0)) -> AnchorGenerator:
    return AnchorGenerator(sizes=tuple((s,) for s in sizes),
                           aspect_ratios=tuple(ratios for _ in sizes))


def _two_stage(backbone: nn.Module, num_classes: int, min_size: int, max_size: int,
               anchor_sizes: List[int], aspect_ratios=(0.5, 1.0, 2.0)) -> FasterRCNN:
    roi_pool = MultiScaleRoIAlign(featmap_names=["0", "1", "2", "3"], output_size=7, sampling_ratio=2)
    box_head = TwoMLPHead(backbone.out_channels * 7 * 7, 1024)
    box_predictor = FastRCNNPredictor(1024, num_classes)
    return FasterRCNN(
        backbone, num_classes=None, min_size=min_size, max_size=max_size,
        image_mean=IMAGENET_MEAN, image_std=IMAGENET_STD,
        rpn_anchor_generator=_anchor_generator(anchor_sizes, aspect_ratios),
        box_roi_pool=roi_pool, box_head=box_head, box_predictor=box_predictor,
        rpn_pre_nms_top_n_train=2000, rpn_pre_nms_top_n_test=1000,
        rpn_post_nms_top_n_train=2000, rpn_post_nms_top_n_test=1000,
        rpn_nms_thresh=0.7, box_nms_thresh=0.5, box_detections_per_img=300,
        box_score_thresh=0.01,
    )


def _one_stage(backbone: nn.Module, num_classes: int, min_size: int, max_size: int,
               anchor_sizes: List[int], aspect_ratios=(0.5, 1.0, 2.0)) -> RetinaNet:
    num_anchors = len(aspect_ratios)  # 每层 1 个 size * 3 个 ratio
    head = RetinaNetHead(backbone.out_channels, num_anchors, num_classes,
                         norm_layer=partial(nn.GroupNorm, 32))
    return RetinaNet(
        backbone, num_classes=None, min_size=min_size, max_size=max_size,
        image_mean=IMAGENET_MEAN, image_std=IMAGENET_STD,
        anchor_generator=_anchor_generator(anchor_sizes, aspect_ratios), head=head,
        score_thresh=0.01, nms_thresh=0.5, detections_per_img=300,
    )


RATIOS_BY_COUNT = {3: (0.5, 1.0, 2.0), 5: (0.25, 0.5, 1.0, 2.0, 4.0)}


def infer_aspect_ratios(state_dict: Dict, num_classes: int):
    """Infer anchor aspect ratios from a checkpoint (3 or 5 per location)."""
    n = None
    key = "rpn.head.cls_logits.weight"
    if key in state_dict:
        n = int(state_dict[key].shape[0])
    else:
        key = "head.classification_head.cls_logits.weight"
        if key in state_dict and num_classes:
            n = int(state_dict[key].shape[0]) // int(num_classes)
    return RATIOS_BY_COUNT.get(n)


def build_model(cfg: Dict, num_classes: int) -> nn.Module:
    """按配置构建模型 (num_classes 含背景)。"""
    cfg = resolve_model(cfg)
    name = str(cfg.get("name", "ours_fasterrcnn")).lower()
    size = int(cfg.get("size", 640))
    min_size = int(cfg.get("min_size", size))
    max_size = int(cfg.get("max_size", size * 2))
    anchors = list(cfg.get("anchor_sizes", DEFAULT_ANCHORS))
    ratios = tuple(cfg.get("aspect_ratios", (0.5, 1.0, 2.0)))
    pretrained = str(cfg.get("pretrained", "imagenet")).lower()
    use_pretrained = pretrained != "none" and bool(cfg.get("backbone_pretrained", True))

    if name in ("fasterrcnn", "faster_rcnn", "frcnn"):
        if pretrained == "coco":
            model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                                               min_size=min_size, max_size=max_size)
            in_f = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
            return model
        backbone = build_backbone({**cfg, "attention": "none", "asff": False, "context": False,
                                   "backbone_pretrained": use_pretrained})
        return _two_stage(backbone, num_classes, min_size, max_size, anchors, ratios)

    if name in ("retinanet", "retina"):
        if pretrained == "coco":
            model = retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1,
                                              min_size=min_size, max_size=max_size)
            num_anchors = model.anchor_generator.num_anchors_per_location()[0]
            model.head = RetinaNetHead(model.backbone.out_channels, num_anchors, num_classes,
                                       norm_layer=partial(nn.GroupNorm, 32))
            return model
        backbone = build_backbone({**cfg, "attention": "none", "asff": False, "context": False,
                                   "backbone_pretrained": use_pretrained})
        return _one_stage(backbone, num_classes, min_size, max_size, anchors, ratios)

    if name in ("ssd", "ssd300"):
        model = ssd300_vgg16(weights=SSD300_VGG16_Weights.COCO_V1 if pretrained == "coco" else None,
                             num_classes=num_classes)
        return model

    if name in ("ours", "ours_fasterrcnn", "ours_two_stage", "proposed"):
        backbone = build_backbone({**cfg, "backbone_pretrained": use_pretrained})
        model = _two_stage(backbone, num_classes, min_size, max_size, anchors, ratios)
        if cfg.get("version") in ("v2", "v2_1") and (cfg.ugsf or cfg.cir):
            from .roi_v2 import V2RoIHeads
            model.roi_heads = V2RoIHeads(model.roi_heads, backbone.out_channels, cfg)
        return model

    if name in ("ours_retinanet", "ours_one_stage"):
        backbone = build_backbone({**cfg, "backbone_pretrained": use_pretrained})
        return _one_stage(backbone, num_classes, min_size, max_size, anchors, ratios)

    raise ValueError(f"未知模型: {name}")
