#!/bin/bash
# Local laptop-GPU re-evaluation of a run's final checkpoint on all 4952 VOC07 test images (short; 15-min cap inside container).
# The test tar is unpacked inside the container first: reading 5k small JPEGs through the Windows bind mount ran at ~0.24 s/img.
# Usage: bash eval_local.sh <run-name>
set -e
RUN=${1:?run name}
export MSYS_NO_PATHCONV=1
HERE="$(cd "$(dirname "$0")" && pwd -W)"; ASSETS="$(cd "$(dirname "$0")/../assets" && pwd -W)"
docker run --rm --gpus all --network none -v "$HERE:/code" -v "$ASSETS:/assets:ro" -w /code -e PYTHONDONTWRITEBYTECODE=1 \
  pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime timeout 900 bash -c "
set -e; mkdir -p /tmp/t; tar -xf /assets/voc2007/test_tar/VOCtest_06-Nov-2007.tar -C /tmp/t
nvidia-smi --query-gpu=name --format=csv,noheader
python eval.py --ckpt runs/$RUN/checkpoints/final.pt --data-root /tmp/t/VOCdevkit/VOC2007 --workers 4 \
  --metrics runs/$RUN/final_metrics.json --out runs/$RUN/eval_local.json" > runs/$RUN/eval_local_stdout.txt 2>&1
