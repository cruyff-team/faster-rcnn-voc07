# Results: Faster R-CNN VGG-16, VOC07 trainval → VOC07 test

**67.91% mAP** (VOC07 11-point, all 4952 test images), `runs/joint80k/final_metrics.json` (`test_mAP` 0.679075).
Paper: 69.9% (arXiv 1506.01497v3, Table 3, p.8, "RPN+VGG, shared | 300 | 07 | 69.9"). Gap: −2.0 points.

- Run: approximate joint training, 80k iters (1e-3 for 60k, then 1e-4 for 20k), seed 2015, final-iteration checkpoint (no
  selection on test), Modal "NVIDIA A10G", 5,720 s container time, no retry. Checkpoint `runs/joint80k/checkpoints/final.pt`,
  sha256 61629fc4e0a841ff6fce2cfebadde9153233d12bb963198c1071461849dbb5b8. Per-100-iter log: `runs/joint80k/train_log.csv`.
- Re-evaluation in a separate Modal container ("NVIDIA A10", the same checkpoint sha256): 67.91, **MATCH** (difference 7e-6),
  `runs/joint80k/eval_modal_stdout.txt`. The local laptop re-evaluation hit its 15-min cap twice (0.20–0.24 s/img) and
  was stopped. Partial logs: `runs/joint80k/eval_local_stdout.txt`.
- Per class vs Table 6 (p.9): 16/20 below. Largest gaps: chair −6.2, dog −5.6, train −5.5, bicycle −3.8; above: sheep +3.3, horse +2.9.
- Timing: A10 0.058 s/it (timing run, `runs/timing/`), 0.068 s/it in the full run.
- Gap causes: untested hypotheses: (a) joint instead of 4-step training (DEVIATIONS #1), (b) torchvision rather than Caffe
  VGG-16 (#2), (c) seed noise (single run).

## Modal bill (`modal billing report`, `logs/billing_final.json`, summary `logs/billing_final_summary.txt`)
| App | What | Billed |
|---|---|---|
| ap-XwflMOOOQuQ4gzeVpFgKbf | timing run | $0.026 |
| ap-CUyJROAhHHMZQf1Ull7QlE | full run joint80k | $2.164 |
| ap-9KeKHFRdBtC1vbqbx2yNco | re-eval (06:00 hour only; its ~1.5 min after 07:00 UTC is not reported until 08:00) | $0.049 (+≈$0.03) |
| **Total** | | **$2.24 billed (≈ $2.27 incl. the unreported minute)**, ceiling $10, estimate $6.1 |
