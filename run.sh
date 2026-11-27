#!/bin/bash
# Full reproduction: data checksums -> Modal training + test eval (A10) -> local re-evaluation of the checkpoint.
# Usage (Git Bash, from this folder):  bash run.sh <run-name> ["extra train.py args"]
# NOTE: step 2 spends Modal credit. Only run with an approved budget.
set -e
RUN=${1:-full_s2015}; EXTRA=${2:-}
mkdir -p logs runs/$RUN
exec > >(tee -a logs/run_stdout_$RUN.txt) 2>&1
echo "== $(date -u) run $RUN extra='$EXTRA'"
echo "== 1. data checksums (expected md5 from torchvision voc.py)"
( cd ../assets/voc2007 && md5sum trainval_tar/VOCtrainval_06-Nov-2007.tar test_tar/VOCtest_06-Nov-2007.tar ) | tee logs/data_md5_$RUN.txt
grep -q c52e279531787c972589f7e41ab4ae64 logs/data_md5_$RUN.txt && grep -q b6e924de25625d8de591ea690078ad9f logs/data_md5_$RUN.txt || { echo "CHECKSUM MISMATCH"; exit 1; }
echo "== 2. Modal training + eval (GPU name is logged in runs/$RUN/gpu_check.txt)"
PYTHONIOENCODING=utf-8 modal run modal_train.py --run-name "$RUN" --train-args "$EXTRA"
echo "== 3. independent re-evaluation of the returned checkpoint (local Docker, short eval)"
bash eval_local.sh "$RUN"   # unpacks the test tar inside the container (bind-mount reads of 5k JPEGs are slow)
tail -3 runs/$RUN/eval_local_stdout.txt
