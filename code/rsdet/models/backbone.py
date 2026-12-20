"""检测骨干网络: ResNet (+注意力) + 多尺度融合颈部。"""
from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet34, resnet50, resnet101
from torchvision.models._utils import IntermediateLayerGetter

from .attention import build_attention
from .neck import Neck

_RESNETS = {
    "resnet18": (resnet18, "ResNet18_Weights"),
    "resnet34": (resnet34, "ResNet34_Weights"),
    "resnet50": (resnet50, "ResNet50_Weights"),
    "resnet101": (resnet101, "ResNet101_Weights"),
}
_CHANNELS = {"resnet18": (128, 256, 512), "resnet34": (128, 256, 512),
             "resnet50": (512, 1024, 2048), "resnet101": (512, 1024, 2048)}


def _load_resnet(name: str, pretrained: bool):
    import torchvision.models as tvm

    if name not in _RESNETS:
        raise ValueError(f"不支持的骨干: {name}, 可选 {list(_RESNETS)}")
    ctor, weights_enum_name = _RESNETS[name]
    weights = None
    if pretrained:
        weights = getattr(tvm, weights_enum_name).IMAGENET1K_V1
        try:
            weights = getattr(tvm, weights_enum_name).IMAGENET1K_V2
        except AttributeError:
            pass
    return ctor(weights=weights)


class DetBackbone(nn.Module):
    """输出 5 个尺度特征 (P3..P7) 的检测骨干。

    Attributes:
        out_channels: 各层输出通道数 (供 RPN / ROI head 使用)
    """

    def __init__(self, name: str = "resnet50", pretrained: bool = True,
                 attention: str = "cbam", attention_reduction: int = 16,
                 use_asff: bool = True, use_context: bool = True,
                 context_dilations: Sequence[int] = (1, 2, 3),
                 out_channels: int = 256, frozen_stages: int = 0,
                 attention_on: Sequence[str] = ("0", "1", "2")):
        super().__init__()
        body = _load_resnet(name, pretrained)
        self.body = IntermediateLayerGetter(body, return_layers={
            "layer2": "0", "layer3": "1", "layer4": "2"})
        self.in_channels = _CHANNELS[name]
        self.attention = nn.ModuleDict({
            level: build_attention(attention, ch, attention_reduction)
            for level, ch in zip(("0", "1", "2"), self.in_channels)
        }) if attention not in (None, "none") else None
        self.attention_on = set(attention_on)
        if self.attention is not None:
            for level, module in self.attention.items():
                if level not in self.attention_on:
                    module.requires_grad_(False)
        self.neck = Neck(self.in_channels, out_channels, use_asff=use_asff,
                         use_context=use_context, context_dilations=context_dilations)
        self.out_channels = out_channels
        self.frozen_stages = frozen_stages
        if frozen_stages > 0:
            self._freeze(frozen_stages)

    def _freeze(self, stages: int) -> None:
        layers = [self.body.conv1, self.body.bn1, self.body.layer1, self.body.layer2]
        for layer in layers[: stages + 1]:
            for p in layer.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.body(x)
        if self.attention is not None:
            feats = {k: (self.attention[k](v) if k in self.attention_on else v)
                     for k, v in feats.items()}
        return self.neck(feats)


def build_backbone(cfg: Dict) -> DetBackbone:
    return DetBackbone(
        name=cfg.get("backbone", "resnet50"),
        pretrained=bool(cfg.get("backbone_pretrained", True)),
        attention=cfg.get("attention", "cbam"),
        attention_reduction=int(cfg.get("attention_reduction", 16)),
        attention_on=tuple(str(i) for i in cfg.get("attention_on", ("0", "1", "2"))),
        use_asff=bool(cfg.get("asff", True)),
        use_context=bool(cfg.get("context", True)),
        context_dilations=tuple(cfg.get("context_dilations", [1, 2, 3])),
        out_channels=int(cfg.get("out_channels", 256)),
        frozen_stages=int(cfg.get("frozen_stages", 0)),
    )
