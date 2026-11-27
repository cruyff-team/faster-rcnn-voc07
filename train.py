"""Approximate joint training of Faster R-CNN (VGG-16) on VOC2007 trainval, then VOC2007 test mAP.

Schedule default: lr 1e-3 for 60k iterations, 1e-4 for 20k (paper p.5, Sec. 3.1.3), 1 image per iteration,
momentum 0.9, weight decay 5e-4 (p.5). Biases: lr x2, decay applied (Fast R-CNN p.4).
Resumable: writes <out>/checkpoints/last.pt every --ckpt-every iterations.
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch

from eval import run_eval
from model import CFG, FasterRCNN
from voc import VOC2007, collate_one


def infinite(dl):
    while True:
        for b in dl:
            yield b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trainval-root', required=True)
    ap.add_argument('--test-root', required=True)
    ap.add_argument('--vgg-weights', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--iters', type=int, default=80000)
    ap.add_argument('--lr-step', type=int, default=60000)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=2015)
    ap.add_argument('--subset', type=int, default=0, help='train on first N trainval images (smoke test)')
    ap.add_argument('--test-subset', type=int, default=0)
    ap.add_argument('--no-flip', action='store_true')
    ap.add_argument('--log-every', type=int, default=20)
    ap.add_argument('--ckpt-every', type=int, default=5000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--no-tf32', action='store_true')
    ap.add_argument('--skip-eval', action='store_true')
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, 'checkpoints'), exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = not a.no_tf32
    torch.backends.cudnn.allow_tf32 = not a.no_tf32
    torch.backends.cudnn.benchmark = False  # variable image sizes
    dev = torch.device(a.device)
    gpu = torch.cuda.get_device_name() if dev.type == 'cuda' else 'cpu'
    print(f'device {dev} gpu_name {gpu} torch {torch.__version__}', flush=True)

    ds = VOC2007(a.trainval_root, 'trainval', train=True)
    if a.subset:
        ds.ids = ds.ids[:a.subset]
    ds.flip = not a.no_flip
    print(f'trainval images used: {len(ds)}', flush=True)
    g = torch.Generator(); g.manual_seed(a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=True, num_workers=a.workers, collate_fn=collate_one,
                                     generator=g, persistent_workers=a.workers > 0)  # DataLoader seeds python `random` per worker

    model = FasterRCNN(vgg_weights=a.vgg_weights).to(dev)
    weights = [p for n, p in model.named_parameters() if p.requires_grad and not n.endswith('bias')]
    biases = [p for n, p in model.named_parameters() if p.requires_grad and n.endswith('bias')]
    opt = torch.optim.SGD([{'params': weights, 'lr_mult': 1.0}, {'params': biases, 'lr_mult': 2.0}],
                          lr=a.lr, momentum=0.9, weight_decay=5e-4)
    n_train = sum(p.numel() for p in weights + biases)
    print(f'trainable params {n_train:,}', flush=True)

    start = 0
    last = os.path.join(a.out, 'checkpoints', 'last.pt')
    if os.path.exists(last):
        ck = torch.load(last, map_location='cpu')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); start = ck['iter']
        torch.set_rng_state(ck['rng'])
        print(f'resumed from iteration {start}', flush=True)

    log_path = os.path.join(a.out, 'train_log.csv')
    new_log = not os.path.exists(log_path)
    logf = open(log_path, 'a', newline='')
    w = csv.writer(logf)
    if new_log:
        w.writerow(['iter', 'lr', 'loss', 'rpn_cls', 'rpn_reg', 'frcn_cls', 'frcn_reg', 'n_props', 'n_rpn_pos',
                    'n_roi_fg', 's_per_iter', 'gpu_mem_gb'])
    model.train()
    it = infinite(dl)
    acc, t0 = {}, time.perf_counter()
    t_start = time.perf_counter()
    for i in range(start, a.iters):
        lr = a.lr * (0.1 if i >= a.lr_step else 1.0)
        for gp in opt.param_groups:
            gp['lr'] = lr * gp['lr_mult']
        b = next(it)
        img = b['image'][None].to(dev, non_blocking=True)
        losses, stats = model.forward_train(img, b['boxes'].to(dev), b['labels'].to(dev), b['scale'])
        loss = sum(losses.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        for k, v in list(losses.items()) + [('loss', loss)]:
            acc[k] = acc.get(k, 0.0) + float(v.detach())
        for k, v in stats.items():
            acc[k] = acc.get(k, 0.0) + v
        if (i + 1) % a.log_every == 0 or i + 1 == a.iters:
            n = a.log_every if (i + 1) % a.log_every == 0 else (i + 1 - start) % a.log_every
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            spi = (time.perf_counter() - t0) / n
            mem = torch.cuda.max_memory_allocated() / 1e9 if dev.type == 'cuda' else 0.0
            row = [i + 1, lr] + [acc[k] / n for k in ('loss', 'rpn_cls', 'rpn_reg', 'frcn_cls', 'frcn_reg',
                                                       'n_props', 'n_rpn_pos', 'n_roi_fg')] + [spi, mem]
            w.writerow([f'{x:.6g}' if isinstance(x, float) else x for x in row]); logf.flush()
            print(f"it {i + 1} lr {lr:g} loss {acc['loss'] / n:.4f} rpn_cls {acc['rpn_cls'] / n:.4f} "
                  f"rpn_reg {acc['rpn_reg'] / n:.4f} frcn_cls {acc['frcn_cls'] / n:.4f} "
                  f"frcn_reg {acc['frcn_reg'] / n:.4f} {spi:.3f}s/it mem {mem:.1f}GB", flush=True)
            acc, t0 = {}, time.perf_counter()
        if (i + 1) % a.ckpt_every == 0 and i + 1 < a.iters:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'iter': i + 1,
                        'rng': torch.get_rng_state()}, last + '.tmp')
            os.replace(last + '.tmp', last)
    train_s = time.perf_counter() - t_start
    final = os.path.join(a.out, 'checkpoints', 'final.pt')
    torch.save({'model': model.state_dict(), 'iter': a.iters, 'cfg': CFG}, final)
    metrics = dict(iters=a.iters, lr_step=a.lr_step, seed=a.seed, n_train_images=len(ds), gpu_name=gpu,
                   train_seconds_this_session=train_s, start_iter=start, tf32=not a.no_tf32)
    if not a.skip_eval:
        tds = VOC2007(a.test_root, 'test', train=False)
        if a.test_subset:
            tds.ids = tds.ids[:a.test_subset]
        aps, mAP, _, spi = run_eval(model, tds, dev, a.workers)
        metrics.update(test_mAP=mAP, test_aps=aps, n_test_images=len(tds), eval_s_per_img=spi)
        print(f'TEST mAP {100 * mAP:.2f} on {len(tds)} images', flush=True)
    json.dump(metrics, open(os.path.join(a.out, 'final_metrics.json'), 'w'), indent=1)
    print(json.dumps(metrics, indent=1))


if __name__ == '__main__':
    main()
