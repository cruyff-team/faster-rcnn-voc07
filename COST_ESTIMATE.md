# Modal cost estimate: Faster R-CNN VOC07 (2026-11-27, nothing run yet)

## Inputs
| Item | Value | Source / status |
|---|---|---|
| GPU | Modal `gpu="A10"`: **$0.000306/s = $1.10/h** | modal.com/pricing, re-fetched 2026-11-27: `diagnostics/modal_pricing_2026-11-27.html` (sha256 61e50afb…3156), extract `diagnostics/modal_pricing_extract_2026-11-27.txt` |
| CPU | 4 physical cores × $0.0000131/s = $0.189/h | same page |
| Memory | 8 GiB × $0.00000222/s = $0.064/h | same page |
| Container all-in | **$0.000376/s = $1.35/h** (preemptible) | sum of the above. ResNet-56 runs measured $1.23/h with 2 cores + 4 GiB (notebook) |
| Iterations | **80,000** (1e-3 for 60k, 1e-4 for 20k), 1 image/iter, approximate joint training | FRCNN p.5 §3.1.3, the RPN schedule; the paper has no separate joint schedule |
| 4-step alternative | ≈ 240,000 = 2 × (80k RPN + 40k Fast R-CNN) + 2 proposal passes over 5011 images | 80k: FRCNN p.5; 40k: Fast R-CNN p.4 (30k + 10k). FRCNN does not state the step 2/4 counts |
| Time per iteration | **0.15 s/iter, ASSUMED** (plausible range 0.10–0.30) | Reasoning below. Not measured |
| Eval | 4952 test images × ~0.06 s ≈ 5 min, inside the same container | ASSUMED (FRCNN Table 5: VGG 198 ms/img on a K40; A10 ≈ 4–6× K40 fp32) |
| Fixed overhead | ≈ 5 min per container start (image pull, untar 900 MB from the Volume) | ASSUMED |

Reasoning for 0.15 s/iter: FRCNN Table 5 (p.8) gives 141 ms for the VGG conv layers per test image on a K40. Training
costs about 3× the forward pass (forward + backward; conv1–2 frozen), so about 420 ms on a K40. The A10 has about 31 TFLOPS
fp32 against the K40's about 4.3, and TF32 is on, so assume ×5 → ~85 ms. Add the RoI head, NMS, Python overhead and data
loading → ~0.15 s. CPU smoke test on real VOC images: 3.2–3.4 s/iter on the laptop CPU (`smoke/cpu_smoke_stdout.txt`), which says nothing
about GPU speed. A laptop-GPU timing test (`smoke_gpu.sh`, 300 iterations, 10-min cap) is written, but the auto-mode
permission classifier denied starting it twice, so it has not run.

## Measured on the LAPTOP RTX 3080 (not an A10), run by the human
`smoke/smoke_gpu_stdout.txt`: 300 iterations on real trainval with flip: 0.148, 0.128, 0.121, 0.120, 0.124, 0.131 s/it at
the six log points, **mean 0.129 s/it**, 2.2 GB GPU memory. If a Modal A10 runs at that speed (hypothesis until the
timing run): 80k × 0.129 s = 2.87 h + 0.17 h = 3.0 h × $1.35 = **$4.1 per run**, and the expected total = $0.23 + $4.1 +
¼ × $4.1 ≈ **$5.4** (PM's rounding gives $3.9 per run and about $5.1 total). The planning number stays **$6.1** (0.15 s/it)
until the A10 is measured. The one negative s/it in that log's overfit section (−0.397 at it 100, then 2.090 at it 110)
was a wall-clock jump inside the Docker VM, because `time.time()` is not monotonic. Fixed: train.py and eval.py now use `time.perf_counter()`.

## Per-run cost (joint, 80k)
| s/iter | train | + eval + overhead | hours | cost at $1.35/h |
|---|---|---|---|---|
| 0.10 | 2.22 h | 0.17 h | 2.4 h | $3.2 |
| **0.15** | 3.33 h | 0.17 h | 3.5 h | **$4.7** |
| 0.25 | 5.56 h | 0.17 h | 5.7 h | $7.7 |
| 0.30 | 6.67 h | 0.17 h | 6.8 h | $9.2 |

4-step at 0.15 s/iter: about 10 h (minus some savings from frozen convs in steps 3–4), so **about $11–13 for one run.
That alone is over the $10 ceiling**, which is why I picked joint training.

## Expected total (joint)
| Item | Cost |
|---|---|
| Timing run: 300 iters + eval on 200 test images, A10, ≤ 10 min container (30-min hard timeout, 0 retries) | **≈ $0.23** (cap $0.68) |
| 1 full run, 80k | $4.7 |
| Failure allowance: 1 failed/partial run at ~25% of a run (training resumes from `last.pt`, so a crash loses at most 5k iters) | $1.2 |
| **Expected total** | **≈ $6.1** (fits under $10) |
| Same plan at 0.25 s/iter | ≈ $9.8 (right at the ceiling) |

Decision rule after the timing run: if the measured time is ≤ 0.25 s/iter, go ahead with one 80k joint run. If it is
higher, cut the schedule (below) before starting.

## Cuts if needed (the mAP costs are HYPOTHESES, untested)
- 70k (50k + 20k), the py-faster-rcnn end-to-end VOC07 config (from memory, not checked): −12% cost. Hypothesis: ≤ 0.5 mAP loss.
- 40k (30k + 10k), the Fast R-CNN VOC07 schedule: −50% cost. Hypothesis: −1 to −3 mAP.
- T4 instead of A10: $0.59/h GPU, but the T4 has ~8 TFLOPS fp32 against the A10's 31, so assume ≥ 3× slower → more
  expensive overall. Hypothesis, not measured.

## Comparison with the human's $10 guess
Human: about $1.25/GPU-h all-in (measured, ResNet-56 bills), 2–4 h per run (assumed), plus 1–2 failed runs → $3–8 → $10.
Ours: $1.35/h (4 cores + 8 GiB instead of 2 + 4; more data-loader workers for JPEG decoding), 3.5 h per run (assumed
0.15 s/iter), plus 1 timing run and ¼ of a failed run → $6.1. Both rest on an assumed run length; the timing run replaces it.
