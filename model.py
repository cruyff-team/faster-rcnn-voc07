"""Faster R-CNN (Ren et al. 2015) with VGG-16, written from scratch.

Library ops used (allowed by the task): torchvision.ops.nms, torchvision.ops.roi_pool, torchvision.ops.box_iou,
and torchvision.models.vgg16 as the ImageNet-pretrained backbone. Nothing from torchvision.models.detection.

Box convention: continuous (x1, y1, x2, y2) in pixels of the resized image, width = x2 - x1 (no "+1").
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops import box_iou, nms, roi_pool

CFG = dict(
    # anchors: paper p.6 "3 scales with box areas of 128^2, 256^2, and 512^2 pixels, and 3 aspect ratios of 1:1, 1:2, and 2:1"
    anchor_areas=(128 ** 2, 256 ** 2, 512 ** 2), anchor_ratios=(0.5, 1.0, 2.0), stride=16,
    # RPN training targets: paper p.4-5
    rpn_pos_iou=0.7, rpn_neg_iou=0.3, rpn_batch=256, rpn_pos_frac=0.5, rpn_lambda=10.0,
    # proposal layer: NMS 0.7 (p.7), 2000 train-time proposals (p.7), 300 test-time (Table 3)
    rpn_nms=0.7, train_pre_nms=12000, train_post_nms=2000, test_pre_nms=6000, test_post_nms=300,
    rpn_min_size=16,  # py-faster-rcnn convention (in original-image pixels), not in the paper
    # Fast R-CNN head: Fast R-CNN paper p.3 (128 RoIs, 25% fg IoU>=0.5, bg [0.1,0.5))
    roi_batch=128, roi_fg_frac=0.25, roi_fg_iou=0.5, roi_bg_hi=0.5, roi_bg_lo=0.1,
    bbox_std=(0.1, 0.1, 0.2, 0.2),  # target normalisation (py-faster-rcnn); FRCN paper says "zero mean, unit variance"
    # test: per-class NMS 0.3, score threshold 0.05, max 100 dets / image (py-faster-rcnn test defaults)
    test_nms=0.3, test_score_thresh=0.05, test_max_dets=100,
)
BBOX_CLIP = math.log(1000.0 / 16)


def make_anchors(feat_h, feat_w, cfg, device):
    """(feat_h*feat_w*A, 4) anchors, ordered (y, x, a)."""
    base = []
    for r in cfg['anchor_ratios']:      # r = h / w
        for area in cfg['anchor_areas']:
            w = math.sqrt(area / r)
            h = w * r
            base.append([-w / 2, -h / 2, w / 2, h / 2])
    base = torch.tensor(base, device=device, dtype=torch.float32)  # (A,4)
    s = cfg['stride']
    ys = (torch.arange(feat_h, device=device, dtype=torch.float32) + 0.5) * s
    xs = (torch.arange(feat_w, device=device, dtype=torch.float32) + 0.5) * s
    cy, cx = torch.meshgrid(ys, xs, indexing='ij')
    ctr = torch.stack([cx, cy, cx, cy], -1).reshape(-1, 1, 4)
    return (ctr + base[None]).reshape(-1, 4)


def encode(boxes, gt):
    """Eq. 2 of the paper: (tx, ty, tw, th) of gt relative to boxes."""
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    cx, cy = boxes[:, 0] + 0.5 * w, boxes[:, 1] + 0.5 * h
    gw, gh = gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]
    gx, gy = gt[:, 0] + 0.5 * gw, gt[:, 1] + 0.5 * gh
    return torch.stack([(gx - cx) / w, (gy - cy) / h, torch.log(gw / w), torch.log(gh / h)], 1)


def decode(boxes, d):
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    cx, cy = boxes[:, 0] + 0.5 * w, boxes[:, 1] + 0.5 * h
    dx, dy = d[:, 0], d[:, 1]
    dw, dh = d[:, 2].clamp(max=BBOX_CLIP), d[:, 3].clamp(max=BBOX_CLIP)
    pcx, pcy = dx * w + cx, dy * h + cy
    pw, ph = torch.exp(dw) * w, torch.exp(dh) * h
    return torch.stack([pcx - 0.5 * pw, pcy - 0.5 * ph, pcx + 0.5 * pw, pcy + 0.5 * ph], 1)


def clip(boxes, h, w):
    return torch.stack([boxes[:, 0].clamp(0, w), boxes[:, 1].clamp(0, h),
                        boxes[:, 2].clamp(0, w), boxes[:, 3].clamp(0, h)], 1)


def smooth_l1(x, sigma=1.0):
    """Fast R-CNN Eq. 3 (sigma=1)."""
    s2 = sigma * sigma
    ax = x.abs()
    return torch.where(ax < 1.0 / s2, 0.5 * s2 * x * x, ax - 0.5 / s2)


def sample(mask, n, gen=None):
    idx = mask.nonzero().flatten()
    if idx.numel() > n:
        idx = idx[torch.randperm(idx.numel(), device=idx.device, generator=gen)[:n]]
    return idx


class FasterRCNN(nn.Module):
    def __init__(self, num_classes=21, cfg=CFG, vgg_weights=None):
        super().__init__()
        self.cfg, self.num_classes = cfg, num_classes
        vgg = torchvision.models.vgg16(weights=None)
        if vgg_weights is not None:
            vgg.load_state_dict(torch.load(vgg_weights, map_location='cpu'))
        self.backbone = vgg.features[:30]  # up to conv5_3 + ReLU, stride 16 (last max-pool dropped)
        for p in self.backbone[:10].parameters():  # paper p.5: "conv3_1 and up for the VGG net"
            p.requires_grad_(False)
        A = len(cfg['anchor_areas']) * len(cfg['anchor_ratios'])
        self.A = A
        self.rpn_conv = nn.Conv2d(512, 512, 3, padding=1)
        self.rpn_cls = nn.Conv2d(512, 2 * A, 1)  # 2-class softmax per anchor (paper p.3)
        self.rpn_reg = nn.Conv2d(512, 4 * A, 1)
        # fc6/fc7 from the ImageNet VGG-16 (as in Fast R-CNN), dropout kept
        self.head = nn.Sequential(vgg.classifier[0], nn.ReLU(True), nn.Dropout(0.5),
                                  vgg.classifier[3], nn.ReLU(True), nn.Dropout(0.5))
        self.cls_score = nn.Linear(4096, num_classes)
        self.bbox_pred = nn.Linear(4096, 4 * num_classes)
        for m in (self.rpn_conv, self.rpn_cls, self.rpn_reg):  # paper p.5: N(0, 0.01)
            nn.init.normal_(m.weight, std=0.01); nn.init.zeros_(m.bias)
        nn.init.normal_(self.cls_score.weight, std=0.01); nn.init.zeros_(self.cls_score.bias)  # FRCN p.4
        nn.init.normal_(self.bbox_pred.weight, std=0.001); nn.init.zeros_(self.bbox_pred.bias)
        self.register_buffer('bbox_std', torch.tensor(cfg['bbox_std']))

    # ---------------- RPN ----------------
    def rpn_forward(self, feat):
        x = F.relu(self.rpn_conv(feat))
        n, _, fh, fw = x.shape
        logits = self.rpn_cls(x).permute(0, 2, 3, 1).reshape(fh * fw * self.A, 2)  # channel = a*2 + {bg,fg}
        deltas = self.rpn_reg(x).permute(0, 2, 3, 1).reshape(fh * fw * self.A, 4)
        return logits, deltas, fh, fw

    @torch.no_grad()
    def proposals(self, anchors, logits, deltas, img_h, img_w, scale):
        c = self.cfg
        pre, post = (c['train_pre_nms'], c['train_post_nms']) if self.training else (c['test_pre_nms'], c['test_post_nms'])
        scores = F.softmax(logits, 1)[:, 1]
        boxes = clip(decode(anchors, deltas), img_h, img_w)
        ms = c['rpn_min_size'] * scale
        keep = ((boxes[:, 2] - boxes[:, 0]) >= ms) & ((boxes[:, 3] - boxes[:, 1]) >= ms)
        boxes, scores = boxes[keep], scores[keep]
        order = scores.argsort(descending=True)[:pre]
        boxes, scores = boxes[order], scores[order]
        keep = nms(boxes, scores, c['rpn_nms'])[:post]
        return boxes[keep], scores[keep]

    def rpn_targets(self, anchors, gt, img_h, img_w):
        c = self.cfg
        n = anchors.shape[0]
        labels = torch.full((n,), -1, dtype=torch.long, device=anchors.device)
        tgt = torch.zeros((n, 4), device=anchors.device)
        # paper p.6: ignore all cross-boundary anchors during training
        inside = ((anchors[:, 0] >= 0) & (anchors[:, 1] >= 0) & (anchors[:, 2] <= img_w) & (anchors[:, 3] <= img_h))
        ii = inside.nonzero().flatten()
        if gt.numel() == 0 or ii.numel() == 0:
            labels[ii] = 0
        else:
            iou = box_iou(anchors[ii], gt)              # (Ni, G)
            max_iou, argmax = iou.max(1)
            lab = torch.full((ii.numel(),), -1, dtype=torch.long, device=anchors.device)
            lab[max_iou < c['rpn_neg_iou']] = 0
            # (i) anchor(s) with the highest IoU for each gt box; (ii) IoU >= 0.7 (p.4)
            gt_max = iou.max(0).values
            best = ((iou == gt_max[None]) & (gt_max[None] > 0)).any(1)
            lab[best] = 1
            lab[max_iou >= c['rpn_pos_iou']] = 1
            labels[ii] = lab
            tgt[ii] = encode(anchors[ii], gt[argmax])
        # sample 256 anchors, up to 1:1 pos:neg (p.5)
        pos = sample(labels == 1, int(c['rpn_batch'] * c['rpn_pos_frac']))
        neg = sample(labels == 0, c['rpn_batch'] - pos.numel())
        return pos, neg, tgt

    # ---------------- Fast R-CNN head ----------------
    def roi_targets(self, props, gt, gt_labels):
        c = self.cfg
        rois = torch.cat([props, gt], 0)   # gt boxes added to the RoI set (as in py-faster-rcnn)
        iou = box_iou(rois, gt)
        max_iou, argmax = iou.max(1)
        n_fg = int(round(c['roi_batch'] * c['roi_fg_frac']))
        fg = sample(max_iou >= c['roi_fg_iou'], n_fg)
        bg = sample((max_iou < c['roi_bg_hi']) & (max_iou >= c['roi_bg_lo']), c['roi_batch'] - fg.numel())
        keep = torch.cat([fg, bg])
        rois = rois[keep]
        labels = gt_labels[argmax[keep]].clone()
        labels[fg.numel():] = 0
        tgt = encode(rois, gt[argmax[keep]]) / self.bbox_std
        return rois, labels, tgt

    def head_forward(self, feat, rois):
        r = torch.cat([rois.new_zeros(rois.shape[0], 1), rois], 1)
        pooled = roi_pool(feat, r, (7, 7), 1.0 / self.cfg['stride'])  # Fast R-CNN RoI max-pooling
        x = self.head(pooled.flatten(1))
        return self.cls_score(x), self.bbox_pred(x)

    # ---------------- training / inference ----------------
    def forward_train(self, img, gt, gt_labels, scale):
        """Approximate joint training (paper p.6, scheme (ii)): proposals are treated as fixed inputs."""
        c = self.cfg
        _, _, H, W = img.shape
        feat = self.backbone(img)
        logits, deltas, fh, fw = self.rpn_forward(feat)
        anchors = make_anchors(fh, fw, c, img.device)
        pos, neg, rtgt = self.rpn_targets(anchors, gt, H, W)
        idx = torch.cat([pos, neg])
        lbl = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)])
        # Eq. 1: cls normalised by mini-batch size (256), reg by number of anchor locations (~2400), lambda=10
        rpn_cls = F.cross_entropy(logits[idx], lbl, reduction='sum') / max(idx.numel(), 1)
        rpn_reg = c['rpn_lambda'] * smooth_l1(deltas[pos] - rtgt[pos]).sum() / (fh * fw)
        props, _ = self.proposals(anchors, logits.detach(), deltas.detach(), H, W, scale)
        rois, labels, ttgt = self.roi_targets(props, gt, gt_labels)
        cls, bbox = self.head_forward(feat, rois)
        frcn_cls = F.cross_entropy(cls, labels)
        fgm = labels > 0
        bbox = bbox.view(-1, self.num_classes, 4)[fgm.nonzero().flatten(), labels[fgm]]
        # Fast R-CNN Eq.1 with lambda=1; loc loss averaged over all sampled RoIs (as in py-faster-rcnn)
        frcn_reg = smooth_l1(bbox - ttgt[fgm]).sum() / max(labels.numel(), 1)
        losses = dict(rpn_cls=rpn_cls, rpn_reg=rpn_reg, frcn_cls=frcn_cls, frcn_reg=frcn_reg)
        stats = dict(n_props=props.shape[0], n_rpn_pos=pos.numel(), n_roi_fg=int(fgm.sum()), n_rois=labels.numel())
        return losses, stats

    @torch.no_grad()
    def detect(self, img, scale, orig_hw):
        """Returns list (per class 1..C-1) of (N,5) tensors [x1,y1,x2,y2,score] in original-image pixels."""
        c = self.cfg
        _, _, H, W = img.shape
        feat = self.backbone(img)
        logits, deltas, fh, fw = self.rpn_forward(feat)
        anchors = make_anchors(fh, fw, c, img.device)
        props, _ = self.proposals(anchors, logits, deltas, H, W, scale)
        cls, bbox = self.head_forward(feat, props)
        probs = F.softmax(cls, 1)
        bbox = bbox.view(-1, self.num_classes, 4) * self.bbox_std
        oh, ow = orig_hw
        out, all_scores = [], []
        for k in range(1, self.num_classes):
            b = clip(decode(props, bbox[:, k]) / scale, oh, ow)
            s = probs[:, k]
            m = s > c['test_score_thresh']
            b, s = b[m], s[m]
            keep = nms(b, s, c['test_nms'])
            out.append(torch.cat([b[keep], s[keep, None]], 1))
            all_scores.append(s[keep])
        allsc = torch.cat(all_scores)
        if allsc.numel() > c['test_max_dets']:
            th = allsc.sort(descending=True).values[c['test_max_dets'] - 1]
            out = [d[d[:, 4] >= th] for d in out]
        return out
