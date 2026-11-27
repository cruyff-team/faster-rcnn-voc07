# Reviewer re-eval of faster_rcnn_voc07/runs/joint80k (project mounted read-only; outputs only in review/).
export MSYS_NO_PATHCONV=1
S="$(cd <repo>/workspace/shared && pwd -W)"; O=review/frcnn_voc07/joint80k
mkdir -p $O/dets
for rng in "0 2476" "2476 4952"; do set -- $rng
  docker run --rm --gpus all --network none -e PYTHONDONTWRITEBYTECODE=1 -v "$S/faster_rcnn_voc07:/code:ro" -v "$S/assets:/assets:ro" \
    -v "$S/$O:/rev" pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime timeout 600 bash -c "
    mkdir -p /tmp/t && tar -xf /assets/voc2007/test_tar/VOCtest_06-Nov-2007.tar -C /tmp/t
    nvidia-smi --query-gpu=name,temperature.gpu --format=csv,noheader
    python /rev/dump_dets.py --ckpt /code/runs/joint80k/checkpoints/final.pt --root /tmp/t/VOCdevkit/VOC2007 --out /rev/dets --start $1 --end $2
    nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader" > $O/dump_$1.txt 2>&1
  echo "chunk $1 exit $?"; cat $O/dump_$1.txt; sleep 120
done
docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -v "$S/assets:/assets:ro" -v "$S/$O:/rev" pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime bash -c "
  mkdir -p /tmp/t && tar -xf /assets/voc2007/test_tar/VOCtest_06-Nov-2007.tar -C /tmp/t
  python -I /rev/indep_voc07_eval.py /tmp/t/VOCdevkit/VOC2007 /rev/dets /rev/indep_result.json > /rev/indep_eval_stdout.txt 2>&1"
cat $O/indep_eval_stdout.txt
