"""Draw detections of a checkpoint on 8 VOC07 test images chosen by a fixed rule (CPU).

Rule: ids = test.txt lines, random.Random(2015).shuffle(ids), take ids[:8]. Draw predictions with score >= 0.5.
Predictions: yellow-ish/red boxes with "class score"; ground truth: green (difficult GT: dashed-look thin green).
A prediction is 'correct' if IoU >= 0.5 (devkit +1 convention) with an unmatched non-difficult GT of the same class
(greedy by score), the same rule as VOCevaldet.m. Writes <out>/<id>.jpg and <out>/summary.json.
"""
import argparse, json, os, random, sys
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import FasterRCNN
from voc import CLASSES, VOC2007
from voc_eval import iou_plus1

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True); ap.add_argument('--data-root', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--n', type=int, default=8); ap.add_argument('--seed', type=int, default=2015); ap.add_argument('--thresh', type=float, default=0.5)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
ids = [l.strip() for l in open(os.path.join(a.data_root, 'ImageSets/Main/test.txt')) if l.strip()]
random.Random(a.seed).shuffle(ids)
ids = ids[:a.n]
ds = VOC2007(a.data_root, 'test', train=False, ids=ids)
m = FasterRCNN(); m.load_state_dict(torch.load(a.ckpt, map_location='cpu')['model']); m.eval()
try:
    font = ImageFont.load_default(size=15)
except TypeError:
    font = ImageFont.load_default()
summary = []
for k, iid in enumerate(ids):
    b = ds[k]
    dets = m.detect(b['image'][None], b['scale'], b['orig_size'])
    preds = [(float(r[4]), c + 1, r[:4].numpy()) for c, d in enumerate(dets) for r in d if float(r[4]) >= a.thresh]
    preds.sort(key=lambda p: -p[0])
    gb, gl, gd = ds.ann[iid]
    used = np.zeros(len(gb), bool); res = []
    for s, c, box in preds:
        m_ = (gl == c)
        ok = 'FP'
        if m_.any():
            idx = np.where(m_)[0]; ov = iou_plus1(box.astype(float), gb[idx].astype(float)); j = int(ov.argmax())
            if ov[j] >= 0.5:
                g = idx[j]
                if gd[g]: ok = 'difficult'
                elif not used[g]: ok = 'TP'; used[g] = True
                else: ok = 'dup'
        res.append((s, c, box, ok))
    img = Image.open(os.path.join(a.data_root, 'JPEGImages', iid + '.jpg')).convert('RGB')
    W, H = img.size; f = min(1.0, 1000 / W)
    img = img.resize((round(W * f), round(H * f)))
    dr = ImageDraw.Draw(img)
    for bx, l, d in zip(gb, gl, gd):  # GT boxes: 0-based coords
        dr.rectangle([v * f for v in bx], outline=(0, 230, 0), width=1 if d else 3)
    for s, c, box, ok in res:
        col = (255, 40, 40) if ok in ('FP', 'dup') else (255, 200, 0)
        x1, y1 = box[0] * f, box[1] * f
        dr.rectangle([v * f for v in box], outline=col, width=2)
        t = f'{CLASSES[c - 1]} {s:.2f}' + ('' if ok in ('TP', 'difficult') else f' [{ok}]')
        tb = dr.textbbox((x1, y1), t, font=font)
        ty = y1 - (tb[3] - tb[1]) - 4 if y1 > 20 else y1
        dr.rectangle([x1, ty, x1 + tb[2] - tb[0] + 4, ty + tb[3] - tb[1] + 4], fill=col)
        dr.text((x1 + 2, ty), t, fill=(0, 0, 0), font=font)
    img.save(os.path.join(a.out, iid + '.jpg'), quality=90)
    gts = [(CLASSES[l - 1], bool(d)) for l, d in zip(gl, gd)]
    missed = [CLASSES[gl[i] - 1] for i in range(len(gb)) if not gd[i] and not used[i]]
    e = dict(id=iid, gt=[g[0] + (' (difficult)' if g[1] else '') for g in gts], n_gt_nondifficult=int((~gd).sum()),
             found=int(used.sum()), missed=missed, preds=[(CLASSES[c - 1], round(s, 3), ok) for s, c, _, ok in res])
    summary.append(e); print(json.dumps(e), flush=True)
json.dump(dict(rule=f'test.txt ids, random.Random({a.seed}).shuffle, first {a.n}', score_thresh=a.thresh,
               ckpt=a.ckpt, images=summary), open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
