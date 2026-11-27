# Faster R-CNN (VGG-16) on VOC 2007: target and deviations from the paper

Paper: Ren, He, Girshick, Sun, "Faster R-CNN", arXiv 1506.01497v3, `../assets/papers/faster_rcnn_1506.01497v3.pdf`
(text in `paper/paper_text.txt`, page renders in `paper/page-0*.png`).
Fast R-CNN (Girshick 2015, arXiv 1504.08083v2): `../assets/papers/fast_rcnn_1504.08083v2.pdf` (`paper/fast_rcnn_text.txt`).

## Target
**69.9% mAP on VOC 2007 test**, Table 3, p.8, row "RPN+VGG, shared | 300 | 07 | 69.9" (checked against `paper/page-08.png`).
Caption: "Table 3: Detection results on PASCAL VOC 2007 test set. The detector is Fast R-CNN and VGG-16. Training data:
"07": VOC 2007 trainval [...] For RPN, the train-time proposals for Fast R-CNN are 2000."
Same number with per-class APs: Table 6, p.9, row "RPN 300 07 69.9". Text p.8: "For the feature-shared variant, the result is 69.9%".

## Schedule as quoted
- p.5 (Sec. 3.1.3): "We use a learning rate of 0.001 for 60k mini-batches, and 0.0001 for the next 20k mini-batches on the
  PASCAL VOC dataset. We use a momentum of 0.9 and a weight decay of 0.0005". "Each mini-batch arises from a single image";
  "we randomly sample 256 anchors in an image [...] ratio of up to 1:1". "We tune [...] conv3_1 and up for the VGG net".
  New layers ~ N(0, 0.01).
- p.6 (Sec. 3.2): "(i) Alternating training. [...] This is the solution that is used in all experiments in this paper."
  "(ii) Approximate joint training [...] we have empirically found this solver produces close results, yet reduces the
  training time by about 25-50% comparing with alternating training."
- p.6 (Sec. 3.3): "We re-scale the images such that their shorter side is s = 600 pixels". Anchors: 3 scales
  128²/256²/512², 3 ratios. Cross-boundary anchors ignored in training. RPN proposal NMS IoU 0.7, 2000 train-time proposals.
- Fast R-CNN p.3-4: R = 128 RoIs from N images, 25% foreground (IoU ≥ 0.5), background IoU in [0.1, 0.5), horizontal flip
  with p = 0.5, longest side capped at 1000 (p.6), lr ×1 weights / ×2 biases.

## Deviations (deliberate)
| # | Paper | Ours | Why |
|---|---|---|---|
| 1 | 4-step alternating training (all reported numbers, p.6) | Approximate joint training, one 80k-iteration run | Paper says it gives "close results"; one run instead of four stages (cheaper, simpler). The 80k schedule is the paper's RPN schedule (p.5); the paper gives no separate schedule for joint training. Risk: may land below 69.9. |
| 2 | Caffe VGG-16 (BGR, mean subtraction, 0-255) | torchvision ImageNet VGG-16 (`vgg16-397923af.pth`, sha256 397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0), RGB, /255, ImageNet mean/std | Allowed by the task; inputs normalised the way torchvision trained it. |
| 3 | RoI pooling in Caffe | `torchvision.ops.roi_pool` (7×7, scale 1/16) | Library op allowed by the task. |
| 4 | Not stated | bbox targets for the Fast R-CNN head divided by (0.1,0.1,0.2,0.2); RPN min box size 16 px; test: score > 0.05, per-class NMS 0.3, max 100 dets/img; gt boxes added to the RoI candidates | py-faster-rcnn defaults (the released code the paper points to), not quoted from the paper. |
| 5 | Caffe fp32 on K40 | PyTorch, TF32 matmul/conv allowed by default on Ampere (`--no-tf32` to turn off) | Speed. Hypothesis (untested): no measurable mAP effect. |
| 6 | Training excludes 'difficult' objects (Fast R-CNN/py-faster-rcnn practice) | same; images with only difficult objects are dropped | — |
| 8 | Fast R-CNN p.3: "N = 2 images ... R = 128, sampling 64 RoIs from each image" | 1 image per iteration, 128 RoIs from it | Joint training uses one image per mini-batch for the RPN (p.5); we use the same image for the head, as in py-faster-rcnn's end-to-end mode. |
| 9 | Fast R-CNN on VOC07: 30k at 1e-3 + 10k at 1e-4 (FastRCNN p.4); 4-step = 2×(80k RPN + 40k FRCN) = 240k | one joint 80k run (60k + 20k) | see #1. The 40k FRCN step count is from the Fast R-CNN paper; FRCNN does not state step 2/4 iteration counts (PAPER_SPEC.md). |
| 10 | Pre-NMS top-N, min box size, test per-class NMS threshold: not in either paper | 12000/6000 pre-NMS, min size 16, NMS 0.3 | py-faster-rcnn / R-CNN code defaults (PAPER_SPEC.md "Not in the paper"). |
| 7 | Eq. 1: L_reg normalised by N_reg ≈ 2400 anchor locations, λ = 10 | same (divide by feature-map H×W, λ = 10) | as paper. |

## Evaluation
VOC07 11-point interpolated AP, difficult objects ignored, duplicates = FP, written to match the official
`../frcnn_voc07/devkit_doc/VOCdevkit/VOCcode/VOCevaldet.m` line by line: match if `ovmax>=VOCopts.minoverlap` (0.5; I first
had `>`, fixed after comparing), +1-pixel box widths, `npos=sum(~diff)`, `for t=0:0.1:1 ... ap=ap+p/11`. `voc_eval.py` has a
self-test incl. the IoU = 0.5 boundary. Full recipe with quotes: `../frcnn_voc07/PAPER_SPEC.md`. Test set: all 4952 VOC2007 test images.
