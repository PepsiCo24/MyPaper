"""Context intervention on visible near/far rings in transformed image coordinates."""
import torch
from torch import nn
import torch.nn.functional as F

from .ugsf import residual


class CIR(nn.Module):
    def __init__(self, width, channels, classes, cfg):
        super().__init__()
        self.cfg = cfg
        # 16 bins across 2x put both the 1x and 1.5x boundaries at bin edges.
        axis = (torch.arange(16) + .5) / 8 - 1
        grid = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).flatten(0, 1)
        radius = grid.abs().amax(1)
        bands = torch.stack(((radius > .5) & (radius < .75), radius > .75))
        self.register_buffer("grid", grid[bands.any(0)], persistent=False)
        self.register_buffer("bands", bands[:, bands.any(0)], persistent=False)
        ring_dim = 2 * channels + 2
        self.context = nn.Sequential(nn.LayerNorm(ring_dim), nn.Linear(ring_dim, 128), nn.SiLU())
        self.gate = nn.Sequential(nn.LayerNorm(width + 128 + 2), nn.Linear(width + 128 + 2, 64),
                                  nn.SiLU(), nn.Linear(64, 1))
        self.inject = residual(128, width)
        # Separate from the zero-initialized detection projection. Last two inputs
        # denote band presence even if a valid ring happens to have zero response.
        self.probe = nn.Sequential(nn.LayerNorm(width + ring_dim), nn.Linear(width + ring_dim, 256),
                                   nn.SiLU(), nn.Linear(256, classes))

    def _sample(self, feature, boxes, shape, scale):
        wh = boxes[:, 2:] - boxes[:, :2]
        xy = boxes[:, None, :2] + wh[:, None] * (.5 + self.grid)
        h, w = shape
        x, y = xy.unbind(-1)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        # Match unaligned RoIAlign pixel coordinates. Only one feature map per image.
        grid = torch.stack(((x * scale + .5) * (2 / feature.size(-1)) - 1,
                            (y * scale + .5) * (2 / feature.size(-2)) - 1), -1)
        samples = F.grid_sample(feature, grid[None], padding_mode="border",
                                align_corners=False)[0].permute(1, 2, 0)
        inside = inside & torch.isfinite(samples).all(-1)
        mask = (inside[:, None] & self.bands).float()
        count = mask.sum(-1)
        # Invalid positions are masked before reduction (0 * NaN is still NaN).
        samples.masked_fill_(~inside[..., None], 0.)
        means = (mask @ samples) / count.clamp_min(1)[..., None]
        raw = torch.cat((means.flatten(1), (count > 0).float()), 1)
        area = count * wh.prod(1, keepdim=True) / 64
        return raw, area

    def forward(self, z, geom, feature, proposals, shapes, scale):
        raw, area = [], []
        if not len(z):
            raw.append(z.new_empty((0, 2 * feature.size(1) + 2), dtype=torch.float32))
            area.append(z.new_empty((0, 2), dtype=torch.float32))
        with torch.autocast(device_type=z.device.type, enabled=False):
            for image, boxes, (h, w) in zip(feature, proposals, shapes):
                if not len(boxes):
                    continue
                fmap = image[None].float()
                for block in boxes.float().split(self.cfg["roi_chunk"]):
                    value, visible = self._sample(fmap, block, (h, w), scale)
                    raw.append(value)
                    area.append(visible)
            raw, area = torch.cat(raw), torch.cat(area)
        valid = area.sum(1) > 0
        with torch.autocast(device_type=z.device.type, enabled=False):
            ctx = self.context(raw)
            logits = self.gate(torch.cat((z.float(), ctx, geom), 1)).flatten()
        delta = self.inject(ctx * logits.sigmoid()[:, None])
        return torch.where(valid[:, None], delta, 0.), (raw.detach(), area, logits, valid)

    @torch.no_grad()
    def _swap(self, features, targets, ids, boxes, y, geom, area, raw, z, real):
        # Match within the sampled minibatch. Exclude the entire donor image if
        # any instance of the recipient class is present, even outside the ring.
        scene = F.normalize(features["2"].detach().float().mean((2, 3)), dim=1)
        similarity = (scene @ scene.T)[ids[:, None], ids[None, :]]
        image_ids = torch.as_tensor([t["image_id"] for t in targets], device=y.device)
        eligible = image_ids[ids, None] != image_ids[ids][None, :]
        contains = torch.stack([(y[:, None] == t["labels"][None]).any(1) for t in targets], 1)
        eligible &= ~contains[:, ids]
        # A negative RoI may still touch an annotated object. Exclude any donor
        # whose 2x envelope minus its central box intersects annotated foreground.
        half = (boxes[:, 2:] - boxes[:, :2]) * .5
        outer_lo, outer_hi = boxes[:, :2] - half, boxes[:, 2:] + half
        clean = y == 0
        for image, target in enumerate(targets):
            gt = target["boxes"]
            lo = torch.maximum(outer_lo[:, None], gt[None, :, :2])
            hi = torch.minimum(outer_hi[:, None], gt[None, :, 2:])
            overlap = (hi > lo).all(-1)
            in_ring = ((lo < boxes[:, None, :2]) | (hi > boxes[:, None, 2:])).any(-1)
            clean &= (ids != image) | ~(overlap & in_ring).any(1)
        eligible &= clean[None]
        scale_diff = (geom[:, None, 0] - geom[None, :, 0]).abs()
        area_diff = (area.log1p()[:, None] - area.log1p()[None]).abs().amax(2)
        eligible &= (scale_diff <= .5) & (area_diff <= .4) & (similarity >= .7)
        eligible &= ((area[:, None] > 0) == (area[None] > 0)).all(2)
        rows = torch.where(eligible.any(1))[0]
        risk = torch.zeros_like(real)
        if rows.numel():
            score = similarity - scale_diff - area_diff
            donor = score.masked_fill(~eligible, -torch.inf)[rows].argmax(1)
            swap = self.probe(torch.cat((z[rows], raw[donor]), 1))
            risk[rows] = (F.cross_entropy(swap, y[rows], reduction="none") - real[rows]).relu()
        return risk

    def supervision(self, state, idx, z, y, geom, ids, boxes, features, targets, gain_step):
        raw, area, logits, valid = state
        idx = idx[valid[idx]]
        z, raw, y = z[idx].detach().float(), raw[idx], y[idx]
        with torch.autocast(device_type=z.device.type, enabled=False):
            real = F.cross_entropy(self.probe(torch.cat((z, raw), 1)), y, reduction="none")
            empty = F.cross_entropy(self.probe(torch.cat((z, torch.zeros_like(raw)), 1)),
                                    y, reduction="none")
            denom = max(len(idx), 1)
            probe = (empty + real).sum() / (2 * denom)
            if not gain_step:
                return probe, logits[:0].sum()
            with torch.no_grad():
                gain = empty - real
                penalty = self.cfg["context_risk_weight"]
                if penalty and len(idx) and len(targets) > 1:
                    gain -= penalty * self._swap(features, targets, ids[idx], boxes[idx], y, geom[idx],
                                                  area[idx], raw, z, real)
                target = (gain / self.cfg["context_temperature"]).sigmoid()
            bce = F.binary_cross_entropy_with_logits(logits[idx], target, reduction="sum") / denom
            return probe, bce
