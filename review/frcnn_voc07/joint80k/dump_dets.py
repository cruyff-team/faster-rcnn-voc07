"""Reviewer: run the project's detector on test images [start,end) and write VOC devkit-format result lines
(1-based pixel coords, as the devkit expects) to <out>/comp4_det_test_<cls>_<start>.txt. Scoring is done separately
by indep_voc07_eval.py, which does not import any project code."""
import argparse, hashlib, os, sys, time
sys.path.insert(0, '/code')
import torch
from model import FasterRCNN
from voc import CLASSES, VOC2007

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt'); ap.add_argument('--root'); ap.add_argument('--out')
ap.add_argument('--start', type=int); ap.add_argument('--end', type=int)
a = ap.parse_args()
h = hashlib.sha256(open(a.ckpt, 'rb').read()).hexdigest()
print('ckpt sha256', h, flush=True)
print('gpu', torch.cuda.get_device_name(), flush=True)
ds = VOC2007(a.root, 'test', train=False)
ids = ds.ids[a.start:a.end]
sd = torch.load(a.ckpt, map_location='cpu')
print('ckpt keys', [k for k in sd.keys() if k != 'model'], 'iter', sd.get('iter', sd.get('it')), flush=True)
m = FasterRCNN(); m.load_state_dict(sd['model'] if 'model' in sd else sd); m.cuda().eval()
files = {c: open(os.path.join(a.out, f'comp4_det_test_{c}_{a.start}.txt'), 'w') for c in CLASSES}
t0 = time.perf_counter()
with torch.no_grad():
    for n, iid in enumerate(ids):
        b = ds[ds.ids.index(iid)]
        out = m.detect(b['image'][None].cuda(), b['scale'], b['orig_size'])
        for k, c in enumerate(CLASSES):
            for r in out[k].cpu().double().numpy():
                files[c].write(f'{iid} {r[4]:.6f} {r[0]+1:.2f} {r[1]+1:.2f} {r[2]+1:.2f} {r[3]+1:.2f}\n')
        if (n + 1) % 250 == 0:
            print(f'{n+1}/{len(ids)} {(time.perf_counter()-t0)/(n+1):.3f} s/img', flush=True)
for f in files.values(): f.close()
print('done', len(ids), 'images', flush=True)
