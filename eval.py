"""Evaluate a Faster R-CNN checkpoint on VOC2007 test (11-point mAP) and compare to final_metrics.json.

python eval.py --ckpt runs/x/checkpoints/final.pt --data-root .../VOC2007 [--subset N] [--metrics runs/x/final_metrics.json]
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from model import FasterRCNN
from voc import CLASSES, VOC2007, collate_one
from voc_eval import evaluate


@torch.no_grad()
def run_eval(model, ds, device, workers=2, log_every=500):
    model.eval()
    dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=collate_one)
    dets, t0 = {}, time.perf_counter()
    for i, b in enumerate(dl):
        out = model.detect(b['image'][None].to(device), b['scale'], b['orig_size'])
        dets[b['id']] = [d.cpu().numpy() for d in out]
        if log_every and (i + 1) % log_every == 0:
            print(f'eval {i + 1}/{len(ds)}  {(time.perf_counter() - t0) / (i + 1):.3f} s/img', flush=True)
    ann = {i: ds.ann[i] for i in ds.ids}
    aps, mAP = evaluate(dets, ann, CLASSES)
    return aps, mAP, dets, (time.perf_counter() - t0) / max(len(ds), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data-root', required=True, help='.../VOCdevkit/VOC2007')
    ap.add_argument('--split', default='test', help="ImageSets/Main split name (smoke test uses 'trainval')")
    ap.add_argument('--subset', type=int, default=0, help='first N test images only (smoke test)')
    ap.add_argument('--metrics', default='', help='final_metrics.json to compare with')
    ap.add_argument('--out', default='')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    ds = VOC2007(a.data_root, a.split, train=False)
    if a.subset:
        ds.ids = ds.ids[:a.subset]
    model = FasterRCNN()
    sd = torch.load(a.ckpt, map_location='cpu')
    model.load_state_dict(sd['model'] if 'model' in sd else sd)
    model.to(a.device)
    aps, mAP, _, spi = run_eval(model, ds, a.device, a.workers)
    for k, v in aps.items():
        print(f'{k:12s} {100 * v:6.2f}')
    print(f'mAP {100 * mAP:.2f} on {len(ds)} images ({spi:.3f} s/img, device {a.device})')
    res = dict(mAP=mAP, aps=aps, n_images=len(ds), device=a.device,
               gpu_name=torch.cuda.get_device_name() if a.device.startswith('cuda') else 'cpu')
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(res, open(a.out, 'w'), indent=1)
    if a.metrics:
        ref = json.load(open(a.metrics))
        d = abs(ref['test_mAP'] - mAP)
        # GPU kernels / NMS ties can shift a few detections; allow 0.05 mAP points
        print(f"{'MATCH' if d < 5e-4 else 'MISMATCH'}: final_metrics.json {100 * ref['test_mAP']:.2f} vs now {100 * mAP:.2f}")


if __name__ == '__main__':
    main()
