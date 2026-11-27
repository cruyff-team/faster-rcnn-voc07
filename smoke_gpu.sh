#!/bin/bash
# Short laptop-GPU smoke test in Docker (allowed for short tests only; hard cap 10 min via `timeout` inside the container, so the container itself stops).
# 1) overfit 4 trainval images (no flip), 150 iters: loss must fall; eval.py on those 4 images (pipeline check, NOT a result)
# 2) timing: 300 iters on full trainval with flip, the real schedule's lr; s/iter is read from the log (NOT a result)
# 3) (if test data present) eval.py end to end on 20 test images
set -e
export MSYS_NO_PATHCONV=1
HERE="$(cd "$(dirname "$0")" && pwd -W)"; ASSETS="$(cd "$(dirname "$0")/../assets" && pwd -W)"
mkdir -p smoke
docker run --rm --gpus all --network none -v "$HERE:/code" -v "$ASSETS:/assets:ro" -w /code \
  pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime timeout 600 bash -c "
set -e
nvidia-smi --query-gpu=name,temperature.gpu,clocks.sm --format=csv
python voc_eval.py
TV=/assets/voc2007/trainval/VOCdevkit/VOC2007; TE=/assets/voc2007/test/VOCdevkit/VOC2007; W=/assets/pretrained/vgg16_torchvision/vgg16-397923af.pth
python train.py --trainval-root \$TV --test-root \$TE --vgg-weights \$W --out smoke/overfit --subset 4 --no-flip \
   --iters 150 --lr-step 120 --log-every 10 --ckpt-every 100 --workers 2 --skip-eval
python eval.py --ckpt smoke/overfit/checkpoints/final.pt --data-root \$TV --split trainval --subset 4 --out smoke/eval_overfit_trainval4.json
python train.py --trainval-root \$TV --test-root \$TE --vgg-weights \$W --out smoke/timing \
   --iters 300 --lr-step 60000 --log-every 50 --ckpt-every 1000 --workers 3 --skip-eval
if [ -d \$TE ]; then python eval.py --ckpt smoke/overfit/checkpoints/final.pt --data-root \$TE --subset 20 --out smoke/eval_test20.json; fi
nvidia-smi --query-gpu=name,temperature.gpu --format=csv
" > smoke/smoke_gpu_stdout.txt 2>&1
