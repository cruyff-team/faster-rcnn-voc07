#!/bin/bash
# CPU smoke test inside Docker (no GPU, no network). Run from Git Bash:  bash smoke_test.sh
# 1) overfit 2 trainval images for 60 iterations (loss must fall), 2) eval.py end-to-end on those 2 images
#    and on 5 test images (pipeline check only; numbers are NOT results).
set -e
export MSYS_NO_PATHCONV=1
HERE="$(cd "$(dirname "$0")" && pwd -W)"
ASSETS="$(cd "$(dirname "$0")/../assets" && pwd -W)"
mkdir -p smoke
docker run --rm --network none -v "$HERE:/code" -v "$ASSETS:/assets:ro" -w /code \
  pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime bash -c "
set -e
python voc_eval.py
TV=/assets/voc2007/trainval/VOCdevkit/VOC2007; TE=/assets/voc2007/test/VOCdevkit/VOC2007
rm -rf smoke/run && python train.py --device cpu --trainval-root \$TV --test-root \$TE \
   --vgg-weights /assets/pretrained/vgg16_torchvision/vgg16-397923af.pth --out smoke/run \
   --subset 2 --no-flip --iters 60 --lr-step 50 --log-every 5 --ckpt-every 30 --workers 0 --test-subset 5
python eval.py --device cpu --ckpt smoke/run/checkpoints/final.pt --data-root \$TV --split trainval --subset 2 --workers 0 --out smoke/eval_trainval2.json
python eval.py --device cpu --ckpt smoke/run/checkpoints/final.pt --data-root \$TE --subset 5 --workers 0 --metrics smoke/run/final_metrics.json --out smoke/eval_test5.json
" 2>&1 | tee smoke/smoke_stdout.txt
