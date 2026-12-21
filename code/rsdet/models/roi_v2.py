"""Box-only torchvision RoIHeads with two optional post-MLP residuals."""
import torch
import torch.nn.functional as F
from torchvision.models.detection.roi_heads import RoIHeads, fastrcnn_loss

from .cir import CIR
from .ugsf import UGSF


class V2RoIHeads(RoIHeads):
    def __init__(self, original, channels, cfg):
        matcher, sampler = original.proposal_matcher, original.fg_bg_sampler
        predictor = original.box_predictor
        super().__init__(original.box_roi_pool, original.box_head, predictor,
                         matcher.high_threshold, matcher.low_threshold,
                         sampler.batch_size_per_image, sampler.positive_fraction,
                         original.box_coder.weights, original.score_thresh,
                         original.nms_thresh, original.detections_per_img)
        width = predictor.cls_score.in_features
        self.ugsf = UGSF(width, cfg) if cfg["ugsf"] else None
        self.cir = CIR(width, channels, predictor.cls_score.out_features, cfg) if cfg["cir"] else None
        self.upgrade = None
        if cfg.get("version") == "v2_1":
            from .rsdet_v21 import RoIUpgrade
            self.upgrade = RoIUpgrade(channels=channels, dim=width, scene=cfg["scene"],
                                       start=cfg["aux_warmup_steps"], every=cfg["gain_interval"],
                                       activate=cfg["action_start"], chunk=cfg["roi_chunk"],
                                       margin_cls=cfg["action_margin_cls"],
                                       margin_reg=cfg["action_margin_reg"],
                                       interaction=cfg.get("action_interaction", False),
                                       regret=cfg.get("action_regret", 0.),
                                       conditional=cfg.get("conditional", 0.))
        self.cfg = cfg
        self.update_step = 0  # supplied by the trainer, shared by all accumulation microbatches

    @torch.no_grad()
    def _sample_aux(self, z, labels):
        y = torch.cat(labels)
        with torch.autocast(device_type=z.device.type, enabled=False):
            hardness = F.cross_entropy(self.box_predictor.cls_score(z.detach().float()), y,
                                       reduction="none")
        selected, keep = [], []
        offset = 0
        for lab, loss in zip(labels, hardness.split([len(x) for x in labels])):
            # Compact once per batch instead of two CUDA nonzero calls per image.
            for group, limit in ((lab > 0, self.cfg["aux_positive"]), (lab == 0, self.cfg["aux_negative"])):
                valid = group & torch.isfinite(loss)
                rows = loss.masked_fill(~valid, -torch.inf).topk(min(len(lab), limit)).indices
                selected.append(rows + offset)
                keep.append(valid[rows])
            offset += len(lab)
        return torch.cat(selected)[torch.cat(keep)], y, hardness

    def _losses(self, z, route, rings, geom, ids, boxes, features, targets, labels, regression, sampled=None):
        cfg = self.cfg
        step = self.update_step - cfg["aux_warmup_steps"]
        gain_step = step >= 0 and step % cfg["gain_interval"] == 0
        losses = {}
        if self.cir is not None or gain_step:
            idx, y, hardness = sampled if sampled is not None else self._sample_aux(z, labels)
        if self.ugsf is not None:
            # Empty slices keep every rank connected even on skipped steps.
            kl = route[2][:0].sum()
            if gain_step:
                kl = self.ugsf.supervision(route, idx, y, torch.cat(regression),
                                            self.box_predictor, hardness)
            losses["loss_route"] = kl * cfg["route_loss_weight"]
        if self.cir is not None:
            probe, bce = self.cir.supervision(rings, idx, z, y, geom, ids, boxes,
                                              features, targets, gain_step)
            losses["loss_probe"] = probe * cfg["probe_loss_weight"]
            losses["loss_context"] = bce * cfg["context_loss_weight"]
        return losses

    def _predict(self, features, proposals, shapes, targets=None, labels=None, regression=None):
        pool = self.box_roi_pool
        # Inference receives a single image. Bound the large C x 7 x 7 tensor,
        # then group all its adjacent RoIs once per level, not once per block.
        if self.training:
            z = self.box_head(pool(features, proposals, shapes))
        else:
            z = torch.cat([self.box_head(pool(features, [block], shapes))
                           for block in proposals[0].split(self.cfg["roi_chunk"])])
        keys = [key for key in features if key in pool.featmap_names]
        if len(keys) != len(pool.scales):
            raise ValueError("RoI feature levels changed after MultiScaleRoIAlign initialization")
        ids = torch.cat([p.new_full((len(p),), i, dtype=torch.long) for i, p in enumerate(proposals)])
        boxes = torch.cat(proposals).float()
        wh = (boxes[:, 2:] - boxes[:, :2]).clamp_min(1e-6).log()
        geom = torch.stack((wh.sum(1), wh[:, 0] - wh[:, 1]), 1)
        upgraded = self.upgrade is not None
        cls = reg = z
        if upgraded and self.ugsf is None:
            cls = reg = torch.zeros_like(z)
        if upgraded and self.cir is None:
            delta = torch.zeros_like(z)
        route = rings = None
        if self.ugsf is not None:
            rois = torch.cat((ids[:, None].float(), boxes), 1)
            levels = pool.map_levels(proposals)
            cls, reg, route = self.ugsf(z, geom, [features[k] for k in keys],
                                        rois, levels, pool, self.box_head, increments=upgraded)
        if self.cir is not None:
            delta, rings = self.cir(z, geom, features[keys[0]],
                                    proposals, shapes, pool.scales[0])
            if not upgraded:
                cls = cls + delta
        sampled = None
        gain_offset = self.update_step - self.cfg["aux_warmup_steps"]
        gain_step = gain_offset >= 0 and gain_offset % self.cfg["gain_interval"] == 0
        if upgraded and self.training and (self.cir is not None or gain_step):
            sampled = self._sample_aux(z, labels)
        aux = self._losses(z, route, rings, geom, ids, boxes, features, targets, labels,
                           regression, sampled) if self.training else {}
        if upgraded:
            info = None
            if self.training:
                info = dict(gt_boxes=[t["boxes"] for t in targets])
                if gain_step:
                    idx, y, _ = sampled
                    # Match the previous Boolean selection order without a second nonzero.
                    info.update(labels=y, targets=torch.cat(regression), sampled_rows=idx.sort().values)
            off = torch.zeros_like(ids, dtype=torch.bool)
            scale_ok = route[1][:, 1:].any(1) if route is not None else off
            ring_ok = rings[3] if rings is not None else off
            cls, reg, extra = self.upgrade(
                features[keys[0]], proposals, shapes, z, cls, reg, delta, scale_ok, ring_ok,
                step=self.update_step, train_info=info, predictor=self.box_predictor,
                stride=1.0 / pool.scales[0])
            aux.update(extra)
        return self.box_predictor.cls_score(cls), self.box_predictor.bbox_pred(reg), aux

    def forward(self, features, proposals, image_shapes, targets=None):
        if self.training:
            proposals, _, labels, regression = self.select_training_samples(proposals, targets)
            scores, boxes, losses = self._predict(features, proposals, image_shapes, targets,
                                                   labels, regression)
            if len(scores):
                ce, reg = fastrcnn_loss(scores, boxes, labels, regression)
            else:
                ce, reg = scores.sum(), boxes.sum()
            losses.update(loss_classifier=ce, loss_box_reg=reg)
            return [], losses

        # Preserve the full padded batch's scale calibration even for unequal image sizes.
        extent = tuple(max(axis) for axis in zip(*image_shapes))
        scores, boxes = [], []
        for i, proposals_i in enumerate(proposals):
            if not len(proposals_i):
                continue
            local = {k: v[i:i + 1] for k, v in features.items()}
            if self.box_roi_pool.scales is None and image_shapes[i] != extent:
                self.box_roi_pool(local, [proposals_i[:0]], [extent])
            s, b, _ = self._predict(local, [proposals_i], [image_shapes[i]])
            scores.append(s)
            boxes.append(b)
        if not scores:
            return [dict(boxes=p, scores=p.new_empty(0), labels=p.new_empty(0, dtype=torch.long))
                    for p in proposals], {}
        decoded, confidence, categories = self.postprocess_detections(
            torch.cat(scores), torch.cat(boxes), proposals, image_shapes)
        return [dict(boxes=b, scores=s, labels=y)
                for b, s, y in zip(decoded, confidence, categories)], {}
