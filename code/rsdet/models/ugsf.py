"""Task-specific routing on the sampled Faster R-CNN proposals."""
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.ops import roi_align


def residual(cin, cout):
    layer = nn.Linear(cin, cout)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class UGSF(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.cfg = cfg
        self.summary = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.SiLU())
        # Fixed slots: unchanged, finer, coarser. Jointly condition on all slots.
        self.router = nn.Sequential(nn.Linear(3 * 64 + 2 + 2, 64), nn.SiLU(), nn.Linear(64, 6))
        rank = cfg.get("scale_rank", 0)
        if type(rank) is not int or not 0 <= rank < width:
            raise ValueError("scale_rank must be zero (dense) or smaller than the RoI width")
        # A common channel basis, applied to two different routed differences.
        # Independent diagonal paths keep a full-width response in each task.
        self.basis = nn.Linear(width, rank, bias=False) if rank else None
        if rank:
            self.diagonal = nn.Parameter(torch.zeros(2, width))
        self.cls = residual(rank or width, width)
        self.reg = residual(rank or width, width)
        self.register_buffer("gain_power", torch.zeros(2))
        self.register_buffer("gain_count", torch.zeros(2))

    @staticmethod
    def _encode(feature, boxes, scale, pool, head):
        pooled = roi_align(feature, boxes, pool.output_size,
                           spatial_scale=scale, sampling_ratio=pool.sampling_ratio, aligned=False)
        pooled = pooled.to(feature.dtype)
        finite = torch.isfinite(pooled).flatten(1).all(1)
        encoded = head(torch.where(finite[:, None, None, None], pooled, 0.))
        good = finite & torch.isfinite(encoded).all(1)
        return torch.where(good[:, None], encoded, 0.), good

    def candidates(self, z, features, boxes, levels, pool, head):
        # Each valid (RoI, adjacent level) is pooled once. Scatter to original order.
        ids, values, flags = [], [], []
        for level, (feature, scale) in enumerate(zip(features, pool.scales)):
            rows = torch.where((levels - level).abs() == 1)[0]
            if not rows.numel():
                continue
            ids.append(2 * rows + (level > levels[rows]).long())
            for chunk in rows.split(self.cfg["roi_chunk"]):
                args = feature, boxes[chunk], scale, pool, head
                if self.training and torch.is_grad_enabled():
                    # Recompute only the extra pooling + MLP, never the backbone/RPN.
                    value, good = checkpoint(self._encode, *args, use_reentrant=False,
                                             preserve_rng_state=False)
                else:
                    value, good = self._encode(*args)
                values.append(value.to(z.dtype))
                flags.append(good)
        extra = z.new_zeros((2 * len(z), z.size(1)))
        valid = levels.new_zeros(2 * len(z), dtype=torch.bool)
        if ids:
            index = torch.cat(ids)
            extra.index_copy_(0, index, torch.cat(values))
            valid[index] = torch.cat(flags)
        valid = valid.view(-1, 2)
        extra = torch.where(valid[..., None], extra.view(len(z), 2, z.size(1)), z[:, None])
        return torch.cat((z[:, None], extra), 1), valid

    def forward(self, z, geom, features, boxes, levels, pool, head, *, increments=False):
        candidates, valid = self.candidates(z, features, boxes, levels, pool, head)
        mask = torch.cat((valid.new_ones((len(z), 1)), valid), 1)
        with torch.autocast(device_type=z.device.type, enabled=False):
            vectors = candidates.float()
            summary = self.summary(vectors).flatten(1)
            logits = self.router(torch.cat((summary, geom, valid.float()), 1)).view(-1, 2, 3)
            logw = logits.masked_fill(~mask[:, None], -torch.inf).log_softmax(-1)
            delta = logw[:, :, 1:].exp() @ (vectors[:, 1:] - vectors[:, :1])
        active = valid.any(1, keepdim=True)
        x = delta.to(z.dtype)
        if self.basis is None:
            ds, dr = self.cls(x[:, 0]), self.reg(x[:, 1])
        else:
            compact = self.basis(x)
            direct = x * self.diagonal.to(x.dtype)
            ds = self.cls(compact[:, 0]) + direct[:, 0]
            dr = self.reg(compact[:, 1]) + direct[:, 1]
        ds, dr = torch.where(active, ds, 0.), torch.where(active, dr, 0.)
        state = (candidates.detach(), mask, logits)
        if increments:
            return ds, dr, state
        return z + ds, z + dr, state

    @torch.no_grad()
    def _targets(self, candidates, mask, y, offsets, predictor, baseline_ce):
        n = len(y)
        labels = y[:, None].expand(-1, 2)
        logits = predictor.cls_score(candidates[:, 1:].float())
        adjacent = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none")
        ce = torch.cat((baseline_ce[:, None], adjacent.view(n, 2)), 1)
        pos = torch.where(y > 0)[0]
        costs = torch.zeros_like(ce)
        if pos.numel():
            boxes = predictor.bbox_pred(candidates[pos].float()).view(len(pos), 3, -1, 4)
            chosen = boxes.gather(2, y[pos, None, None, None].expand(-1, 3, 1, 4)).squeeze(2)
            costs[pos] = F.smooth_l1_loss(chosen, offsets[pos, None].float().expand_as(chosen),
                                          reduction="none", beta=1 / 9).sum(-1)
        # Per-proposal contributions before the common Faster R-CNN batch divisor.
        loss = torch.stack((ce, costs), 1)
        gain = loss[:, :, :1] - loss
        valid = mask[:, None].expand_as(gain).clone()
        valid[:, 1] &= (y > 0)[:, None]
        # A failed score must not become a negative example in the predicted distribution.
        valid &= torch.isfinite(gain) & torch.isfinite(gain.square())
        valid[:, :, 0] = True
        gain = torch.where(valid, gain, 0.)
        gain[:, :, 0] = 0.
        extra = gain[:, :, 1:]
        stats = torch.stack((extra.square().sum((0, 2)), valid[:, :, 1:].float().sum((0, 2))))
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats)
        self.gain_power.add_(stats[0])
        self.gain_count.add_(stats[1])
        rms = (self.gain_power / self.gain_count.clamp_min(1)).sqrt().clamp_min(1e-6)
        gain = gain / rms[None, :, None]
        span = gain.amax(-1) - gain.amin(-1)  # invalid gains and the baseline are zero
        weight = torch.where(span < self.cfg["gain_threshold"], 0.1, 1.) * valid[:, :, 1:].any(-1)
        q = (gain / self.cfg["route_temperature"]).masked_fill(~valid, -torch.inf).softmax(-1)
        return q, weight, valid

    def supervision(self, state, idx, y, offsets, predictor, hardness):
        candidates, mask, logits = state
        with torch.autocast(device_type=y.device.type, enabled=False):
            q, weight, valid = self._targets(candidates[idx], mask[idx], y[idx], offsets[idx],
                                              predictor, hardness[idx])
            logp = logits[idx].masked_fill(~valid, -torch.inf).log_softmax(-1).masked_fill(~valid, 0.)
            kl = F.kl_div(logp, q, reduction="none").sum(-1)
            return ((weight * kl).sum(0) / (weight.sum(0) + 1e-6)).sum()
