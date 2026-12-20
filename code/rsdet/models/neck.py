"""多尺度特征融合颈部: FPN + ASFF 注意力融合 + 空洞上下文模块。"""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNormAct(nn.Module):
    def __init__(self, cin, cout, k=3, s=1, p=None, d=1, groups=1, act=True):
        super().__init__()
        p = k // 2 * d if p is None else p
        self.conv = nn.Conv2d(cin, cout, k, s, p, dilation=d, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DilatedContext(nn.Module):
    """空洞卷积上下文模块 (ASPP-lite), 扩大感受野而不显著增加计算量。"""

    def __init__(self, channels: int, dilations: Sequence[int] = (1, 2, 3), reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 32)
        self.reduce = ConvNormAct(channels, hidden, 1, p=0)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden, hidden, 3, padding=d, dilation=d, groups=hidden, bias=False),
                nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
                nn.Conv2d(hidden, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            ) for d in dilations
        ])
        self.project = nn.Sequential(
            nn.Conv2d(hidden * (len(dilations) + 1), channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        h = self.reduce(x)
        feats = [h] + [branch(h) for branch in self.branches]
        return x + self.project(torch.cat(feats, dim=1))


class ASFF(nn.Module):
    """Adaptively Spatial Feature Fusion: 学习各尺度融合权重。"""

    def __init__(self, channels: int, num_levels: int = 3):
        super().__init__()
        self.num_levels = num_levels
        self.weight_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, max(channels // 4, 16), 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(max(channels // 4, 16), 1, 1, bias=False),
            ) for _ in range(num_levels)
        ])
        self.fuse = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, feats: List[torch.Tensor], target_idx: int) -> torch.Tensor:
        target = feats[target_idx]
        weights, aligned = [], []
        for i, feat in enumerate(feats):
            if i != target_idx:
                feat = F.interpolate(feat, size=target.shape[-2:], mode="nearest")
            aligned.append(feat)
            weights.append(self.weight_convs[i](feat))
        weight = torch.softmax(torch.cat(weights, dim=1), dim=1)
        out = 0.0
        for i, feat in enumerate(aligned):
            out = out + feat * weight[:, i:i + 1]
        return F.relu(self.bn(self.fuse(out)) + target)


class Neck(nn.Module):
    """FPN + 可选 ASFF / 上下文模块, 输出 5 个尺度 (P3..P7)。"""

    def __init__(self, in_channels_list: Sequence[int], out_channels: int = 256,
                 use_asff: bool = True, use_context: bool = True,
                 context_dilations: Sequence[int] = (1, 2, 3), norm_layer=None):
        super().__init__()
        assert len(in_channels_list) == 3, "输入应为 C3/C4/C5 三个尺度"
        self.use_asff = use_asff
        self.use_context = use_context
        self.lateral = nn.ModuleList([ConvNormAct(c, out_channels, 1, p=0) for c in in_channels_list])
        self.output = nn.ModuleList([ConvNormAct(out_channels, out_channels, 3) for _ in range(3)])
        self.context = DilatedContext(out_channels, context_dilations) if use_context else nn.Identity()
        self.asff = nn.ModuleList([ASFF(out_channels, 3) for _ in range(3)]) if use_asff else None
        self.p6 = ConvNormAct(out_channels, out_channels, 3, s=2, p=1)
        self.p7 = ConvNormAct(out_channels, out_channels, 3, s=2, p=1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1)

    def forward(self, feats: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        c3, c4, c5 = feats["0"], feats["1"], feats["2"]
        p3, p4, p5 = self.lateral[0](c3), self.lateral[1](c4), self.lateral[2](c5)
        if self.use_context:
            p5 = self.context(p5)
        # 自顶向下
        p4 = p4 + F.interpolate(p5, size=p4.shape[-2:], mode="nearest")
        p3 = p3 + F.interpolate(p4, size=p3.shape[-2:], mode="nearest")
        p3, p4, p5 = self.output[0](p3), self.output[1](p4), self.output[2](p5)
        if self.asff is not None:
            fused = [p3, p4, p5]
            p3, p4, p5 = (self.asff[i](fused, i) for i in range(3))
        p6 = self.p6(p5)
        p7 = self.p7(F.relu(p6))
        return {"0": p3, "1": p4, "2": p5, "3": p6, "4": p7}
