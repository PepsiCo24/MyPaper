"""Tensor boundary for rsdet.models.roi_v2. Call after computing v2 residuals."""
from dataclasses import dataclass
import torch
from torch import nn
from .policy import SceneEvidence,ResidualPolicy


@dataclass(frozen=True)
class Options:
    channels: int = 256
    dim: int = 1024
    stride: int = 8
    chunk: int = 128
    start: int = 500
    every: int = 4
    activate: int = 1500
    scene: bool = True
    margin_cls: float = .01
    margin_reg: float = .01
    weight_cls: float = .05
    weight_reg: float = .05
    weight_occ: float = .05
    interaction: bool = False
    regret: float = 0.
    conditional: float = 0.


class RoIUpgrade(nn.Module):
    """Single-device RoI batches, concatenated in image order.
    Keep this module OUT of legacy and v2 factories. Register once in __init__.
    train_info: dict with gt_boxes (list), labels, targets, sampled_rows (or a sampled mask).
    The sampler belongs to v2. Reuse the same fixed sampled indices for all actions.
    """
    def __init__(self, **options):
        super().__init__()
        self.cfg = c = Options(**options)
        if min(c.channels,c.dim,c.stride,c.chunk,c.every)<=0 or not 0<=c.start<c.activate:
            raise ValueError("invalid sizes or policy schedule")
        if min(c.margin_cls,c.margin_reg,c.weight_cls,c.weight_reg,c.weight_occ)<0:
            raise ValueError("negative margin or loss weight")
        self.scene = SceneEvidence(c.channels) if c.scene else None
        if not 0 <= c.regret <= 1 or type(c.interaction) is not bool:
            raise ValueError("invalid interaction or regret option")
        self.policy = ResidualPolicy(c.dim, interaction=c.interaction)

    def forward(self,p3,boxes,sizes,z,ds,dr,dc,scale_ok,ring_ok,*,
                step=None,train_info=None,predictor=None,force_v2=False,stride=None):
        c = self.cfg
        stride = c.stride if stride is None else stride
        if not (len(boxes)==len(sizes)==p3.shape[0]) or sum(map(len,boxes))!=z.shape[0]:
            raise ValueError("batch must follow sampled proposal order")
        if self.training and (step is None or train_info is None or predictor is None):
            raise ValueError("missing training inputs")
        if not self.training and train_info is not None:
            raise ValueError("inference does not consume ground truth")
        losses = {}
        # force_v2 is for a separately identified bypass configuration only.
        if force_v2:
            if self.training:
                raise ValueError("use the original v2 factory for v2 training")
            return z+ds+dc,z+dr,losses
        signal = action_logits = None
        if c.interaction:
            if predictor is None:
                raise ValueError("interaction needs the detector's linear classifier")
            signal, action_logits = self.policy.action_evidence(
                z, ds, dc, scale_ok, ring_ok, predictor.cls_score)
        if self.scene is not None:
            maps,logits = self.scene(p3)
            if self.training:
                losses['loss_v21_occ'] = c.weight_occ*self.scene.occupancy_loss(
                    logits,train_info['gt_boxes'],sizes,stride)
        # Pool only the three scalar maps in larger blocks. The expensive
        # 256-channel CIR / adjacent RoI feature blocks retain their own limit.
        evidence = []
        if self.scene is not None:
            for i, b in enumerate(boxes):
                for bb in b.split(512):
                    if len(bb):
                        e, _ = SceneEvidence.pool_image(maps[i], bb, sizes[i], stride,
                                                        offsets=self.scene.offsets)
                        evidence.append(e)
            e = torch.cat(evidence, 0) if evidence else z.new_empty((0, 14))
        else:
            all_boxes = torch.cat(boxes, 0) if boxes else z.new_empty((0, 4))
            geo = ((all_boxes[:,2:]-all_boxes[:,:2]).float().clamp_min(1)/stride).log()
            e = torch.cat((geo.new_zeros((len(z),12)),geo),1)
        # Row-wise LayerNorm and MLP do not mix proposals or images.
        cls, reg, cl, rg = self.policy(
            z, ds, dr, dc, e, scale_ok, ring_ok, active=not self.training or step>=c.activate,
            use_scene=c.scene, signal=signal)
        if self.training:
            if step>=c.start and (step-c.start)%c.every==0:
                rows = train_info.get("sampled_rows")
                if rows is None:
                    m = train_info['sampled']
                    if m.dtype!=torch.bool or m.shape!=(z.shape[0],):
                        raise ValueError("sampled must be a Boolean vector")
                    rows = torch.where(m)[0]
                lc,lr = self.policy.supervision(
                    cl[rows],rg[rows],z[rows],ds[rows],dr[rows],dc[rows],
                    train_info['labels'][rows],train_info['targets'][rows],
                    predictor.cls_score,predictor.bbox_pred,
                    margin_cls=c.margin_cls,margin_reg=c.margin_reg,regret=c.regret,conditional=c.conditional,
                    action_logits=None if action_logits is None else action_logits[rows])
            else:
                lc = lr = (cl[:,0].sum()+rg[:,0].sum())*0.
            losses.update(loss_v21_cls=lc*c.weight_cls,loss_v21_reg=lr*c.weight_reg)
            # Preserve a zero gradient path if no sample chooses a branch.
            losses['loss_v21_cls'] += (ds.sum(dtype=torch.float32)+dc.sum(dtype=torch.float32))*0.
            losses['loss_v21_reg'] += dr.sum(dtype=torch.float32)*0.
        return cls,reg,losses
