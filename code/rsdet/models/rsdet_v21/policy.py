"""Optional RoI policy for an existing RSDet v2. No detector or dataset imports."""
import torch
from torch import nn
from torch.nn import functional as F


def _smooth(x):
    return F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)


class SceneEvidence(nn.Module):
    """Compute once per minibatch, before splitting RoIs. Input P3: [B,C,H,W]."""
    def __init__(self, channels=256, width=16):
        super().__init__()
        self.foreground = nn.Sequential(nn.Conv2d(channels, width, 1),
                                        nn.SiLU(), nn.Conv2d(width, 1, 1))
        nn.init.constant_(self.foreground[-1].bias, -2.)

    def forward(self, p3):
        # A separate auxiliary predictor: gradients do not alter v2 backbone.
        x = p3.detach()
        logits = self.foreground(x).float()
        with torch.no_grad():
            x = x.float()
            energy = (x - _smooth(x)).abs().mean(1, keepdim=True)
            pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
            gx = pad[:, :, 1:-1, 2:] - pad[:, :, 1:-1, :-2]
            gy = pad[:, :, 2:, 1:-1] - pad[:, :, :-2, 1:-1]
            # Structure tensor coherence. Flat cells produce zero, not NaN.
            a = _smooth(gx.square().mean(1, keepdim=True))
            b = _smooth(gy.square().mean(1, keepdim=True))
            c = _smooth((gx * gy).mean(1, keepdim=True))
            coherence = ((a-b).square() + 4*c.square()).sqrt() / (a+b+1e-6)
            maps = torch.cat([energy.log1p(), coherence.clamp(0, 1),
                              logits.detach().sigmoid()], dim=1)
        return maps, logits

    @staticmethod
    def occupancy_loss(logits, boxes, sizes, stride=8):
        """Box coverage proxy, NOT an instance count. boxes: list of transformed
        GT xyxy tensors; sizes: list of (height,width) excluding detector padding.
        Handles empty images, ignored/padded cells excluded by the caller/mask.
        """
        if len(boxes) != len(sizes) or len(boxes) != logits.shape[0]:
            raise ValueError("one GT tensor and size per image required")
        if stride <= 0:
            raise ValueError("feature stride must be positive")
        h,w = logits.shape[-2:]
        y = torch.arange(h, device=logits.device, dtype=torch.float32)*stride
        x = torch.arange(w, device=logits.device, dtype=torch.float32)*stride
        masks, targets = [], []
        with torch.no_grad():
            for gt,(ih,iw) in zip(boxes,sizes):
                valid = (y[:,None] < ih) & (x[None,:] < iw)
                target = logits.new_zeros((h,w), dtype=torch.float32)
                for g in gt.detach().to(device=x.device,dtype=x.dtype).split(32):
                    if g.numel() == 0:
                        continue
                    dx = (torch.minimum(x+stride,g[:,2:3].clamp(0,iw)) -
                          torch.maximum(x,g[:,0:1].clamp(0,iw))).clamp_min(0)
                    dy = (torch.minimum(y+stride,g[:,3:4].clamp(0,ih)) -
                          torch.maximum(y,g[:,1:2].clamp(0,ih))).clamp_min(0)
                    frac = dy[:,:,None]*dx[:,None,:]/float(stride**2)
                    target = torch.maximum(target,frac.amax(0))
                targets.append(target)
                masks.append(valid)
        loss = F.binary_cross_entropy_with_logits(logits[:,0].float(),
                                                  torch.stack(targets), reduction="none")
        mask = torch.stack(masks)
        return loss.masked_fill(~mask,0).sum()/mask.sum().clamp_min(1)

    @staticmethod
    @torch.no_grad()
    def pool_image(maps, boxes, size, stride=8, side=16):
        """One image [3,H,W], one RoI chunk [N,4] in transformed pixels.
        Returns [N,14] and ring-valid bool [N]. Keep row order of v2.
        Grid follows CIR and unaligned RoIAlign at x * scale.
        """
        if side < 4 or stride <= 0:
            raise ValueError("invalid grid size or stride")
        n = boxes.shape[0]
        if not n:
            return maps.new_empty((0,14)), maps.new_empty((0,),dtype=torch.bool)
        ih,iw = size
        h,w = maps.shape[-2:]
        boxes = boxes.float()
        wh = boxes[:,2:]-boxes[:,:2]
        center = (boxes[:,2:]+boxes[:,:2])/2
        t = (torch.arange(side,device=maps.device,dtype=torch.float32)+.5)*2/side-1
        yy,xx = torch.meshgrid(t,t,indexing="ij")
        offsets = torch.stack((xx,yy),-1).reshape(1,-1,2)
        xy = center[:,None,:] + wh[:,None,:]*offsets
        limit = xy.new_tensor([iw,ih])
        valid = ((xy>=0)&(xy<limit)).all(-1) & (wh>0).all(-1,keepdim=True)
        grid = 2*(xy/stride + .5)/xy.new_tensor([w,h])-1
        # One map per image: no expansion to [N,C,H,W].
        samples = F.grid_sample(maps[None].float(), grid[None], mode="bilinear",
                                padding_mode="border",align_corners=False)[0].permute(1,2,0)
        valid = valid & torch.isfinite(samples).all(-1)
        radius = offsets.abs().amax(-1)
        zones = [radius<=.5,(radius>.5)&(radius<=.75),radius>.75]
        features, counts = [], []
        for region in zones:
            mask = valid & region
            count = mask.sum(1,keepdim=True)
            mean = samples.masked_fill(~mask[...,None],0).sum(1)/count.clamp_min(1)
            features.extend([mean,count.float()/region.sum().clamp_min(1)])
            counts.append(count)
        features.append((wh.clamp_min(1)/stride).log())
        return torch.cat(features,1), (counts[1]+counts[2]).squeeze(1)>0


class ResidualPolicy(nn.Module):
    """Select v2 actions. Classification order: neither, scale, ring, both.
    Regression order: neither, scale. Delta inputs are AFTER v2 projections/gates.
    Always pass zero deltas and false availability for disabled branches.
    """
    def __init__(self, dim=1024, hidden=64):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,hidden),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(hidden+14,hidden),nn.SiLU(),nn.Linear(hidden,6))
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight,std=.001)
        self.register_buffer("actions", torch.tensor([[0,0],[1,0],[0,1],[1,1]],
                                                    dtype=torch.bool),persistent=False)

    def forward(self,z,scale_cls,scale_reg,ring_cls,evidence,scale_ok,ring_ok,
                *,active, use_scene=True):
        """active=False bypasses extra selection (initial v2 behavior).
        Returns final cls/reg vectors and masked policy logits for training.
        During warmup calculate labels before activating the hard selector.
        """
        n = z.shape[0]
        if evidence.shape != (n,14) or any(t.shape != z.shape for t in
                                          (scale_cls,scale_reg,ring_cls)):
            raise ValueError("RoI alignment/width mismatch")
        if scale_ok.shape != (n,) or ring_ok.shape != (n,):
            raise ValueError("availability masks must be vectors")
        s,r = scale_ok.bool(),ring_ok.bool()
        features = evidence.detach().float()
        if not use_scene:
            features = torch.cat((torch.zeros_like(features[:,:12]),features[:,12:]),1)
        obj = self.project(z.detach().float())
        raw = self.head(torch.cat((obj,features.to(obj.dtype)),1)).float()
        one = torch.ones_like(s)
        cm = torch.stack((one,s,r,s&r),1)
        rm = torch.stack((one,s),1)
        cl = raw[:,:4].masked_fill(~cm,-torch.inf)
        rg = raw[:,4:].masked_fill(~rm,-torch.inf)
        # Discrete decisions: policy trained by explicit CE only.
        if active:
            sel = self.actions[cl.argmax(1)]
            take_s,take_r,take_reg = sel[:,0],sel[:,1],rg.argmax(1).bool()
        else:
            take_s,take_r,take_reg = s,r,s
        cls = z + torch.where(take_s[:,None],scale_cls,0.) + torch.where(take_r[:,None],ring_cls,0.)
        reg = z + torch.where(take_reg[:,None],scale_reg,0.)
        return cls,reg,cl,rg

    @staticmethod
    def supervision(cl,rg,z,scale_cls,scale_reg,ring_cls,labels,targets,
                    cls_score,bbox_pred,*,margin_cls=.01,margin_reg=.01):
        """Call ONCE on concatenated sampled rows for the entire minibatch.
        cls_score and bbox_pred must be the existing pure linear predictor layers.
        labels: int64, background 0, ignore <0; targets: encoded offsets [N,4].
        Sums over 4 coordinates, SmoothL1 beta=1/9. No GT needed at inference.
        """
        if min(margin_cls,margin_reg)<0:
            raise ValueError("nonnegative per-branch margins required")
        zero = (cl[:,0].sum()+rg[:,0].sum())*0.
        valid, pos = labels>=0, labels>0
        loss_cls,loss_reg = zero,zero
        if labels[valid].numel():
            with torch.no_grad(), torch.autocast(device_type=z.device.type, enabled=False):
                base = z[valid].float()
                ds,dc = scale_cls[valid].float(),ring_cls[valid].float()
                losses = torch.stack([
                    F.cross_entropy(cls_score(v).float(),labels[valid],reduction='none')
                    for v in (base,base+ds,base+dc,base+ds+dc)],1)
                costs = losses + losses.new_tensor([0,1,1,2])*margin_cls
                costs.masked_fill_(~torch.isfinite(cl[valid]),torch.inf)
                y = costs.argmin(1)
            loss_cls = F.cross_entropy(cl[valid],y)
        if labels[pos].numel():
            with torch.no_grad(), torch.autocast(device_type=z.device.type, enabled=False):
                y = labels[pos]
                rows = torch.arange(y.shape[0],device=y.device)
                def box_loss(v):
                    pred = bbox_pred(v.float()).float().reshape(y.shape[0],-1,4)[rows,y]
                    return F.smooth_l1_loss(pred,targets[pos].float(),beta=1/9,
                                            reduction="none").sum(1)
                cost0 = box_loss(z[pos])
                cost1 = box_loss(z[pos].float()+scale_reg[pos].float())+margin_reg
                choose = ((cost1<cost0)&torch.isfinite(rg[pos,1])).long()
            loss_reg = F.cross_entropy(rg[pos],choose)
        return loss_cls,loss_reg
