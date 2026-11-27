# Faster R-CNN on VOC 2007: target and recipe, as stated in the papers

Sources: `assets/papers/faster_rcnn_1506.01497v3.pdf` ("FRCNN") and `assets/papers/fast_rcnn_1504.08083v2.pdf` ("FastRCNN").
The text was extracted with pypdf (`paper_txt/`), and the pages were rendered at 150 dpi (`paper_img/`). I checked FRCNN Tables 2 and 3 against `paper_img/faster-07.png` and `faster-08.png`.
Page numbers are the numbers printed on the pages.

## Target
- **69.9% mAP**, VOC 2007 test, VGG-16, trained on 07 trainval, shared features, 300 test proposals.
  FRCNN Table 3, p.8, row: `RPN+VGG, shared | 300 | 07 | 69.9`.
  Text (p.8): "For the feature-shared variant, the result is 69.9%—better than the strong SS baseline".
  The same 69.9 appears in Table 6 (p.9, per-class), Table 8 (3 scales × 3 ratios) and Table 9 (λ=10).
- Related numbers: unshared VGG gives 68.5 (Table 3). The SS + Fast R-CNN VGG baseline is 66.9, or 68.1 with the released repo (Table 3 footnote †).
- ZF is **not in Table 3**. It is in Table 2, p.7: `RPN+ZF, shared | 2000 | RPN+ZF, shared | 300 | 59.9`.
- Footnote 8 (p.7): "the number of proposals (e.g., 300) is the maximum number for an image".

## Training recipe
### FRCNN (paper's own)
- Training scheme, p.6: "4-Step Alternating Training. In this paper, we adopt a pragmatic 4-step training algorithm". Step 1 trains the RPN from ImageNet. Step 2 trains Fast R-CNN on the step-1 proposals, also from ImageNet. Step 3 initializes the RPN from the detector, freezes the shared conv layers, and tunes only the RPN layers. Step 4 freezes the shared conv layers and tunes the Fast R-CNN layers.
  - Approximate joint training, p.6: "we have empirically found this solver produces close results, yet reduces the training time by about 25-50% comparing with alternating training." The paper gives no number for joint training on VOC07.
- RPN schedule, p.5 §3.1.3: "We use a learning rate of 0.001 for 60k mini-batches, and 0.0001 for the next 20k mini-batches on the PASCAL VOC dataset. We use a momentum of 0.9 and a weight decay of 0.0005". Also: "We tune ... conv3_1 and up for the VGG net". New layers are initialized from "Gaussian distribution with standard deviation 0.01".
- RPN mini-batch, p.5: one image; "we randomly sample 256 anchors in an image ... ratio of up to 1:1. If there are fewer than 128 positive samples ... pad ... with negative ones."
- Anchor labels, pp.4–5: a positive is (i) the highest-IoU anchor for a GT box, or (ii) IoU > 0.7 with any GT box. A negative has IoU < 0.3 with all GT boxes. All other anchors are ignored.
- RPN loss, p.5 Eq.(1): log loss + smooth L1. "Ncls = 256 ... Nreg ∼ 2,400 ... By default we set λ = 10". Also: "the normalization as above is not required and could be simplified." Box parameterization is Eq.(2), the R-CNN tx, ty, tw, th.
- Scale, p.6 §3.3: "shorter side is s = 600 pixels". FastRCNN p.7 caps the longer side at 1000. Stride 16.
- Anchors, p.6: "3 scales with box areas of 128², 256², and 512² pixels, and 3 aspect ratios of 1:1, 1:2, and 2:1". 9 anchors per position. RPN head: 3×3 conv, 512-d for VGG, with ReLU (p.3).
- Cross-boundary anchors, p.6: during training, "we ignore all cross-boundary anchors". At test time, proposals are clipped to the image.
- Proposal NMS, p.7: "We fix the IoU threshold for NMS at 0.7, which leaves us about 2000 proposal regions per image ... we train Fast R-CNN using 2000 RPN proposals". At test time the top 300 are used (Table 3).
- **Not in the paper** (it is in the released py-faster-rcnn config, not quoted here): the pre-NMS top-N (12000 train / 6000 test), the minimum box size, and the step 2/4 iteration counts for 4-step training.

### FastRCNN (where FRCNN defers to it, via "[2]")
- Detector mini-batch, p.3: "N = 2 images ... R = 128, sampling 64 RoIs from each image ... 25% of the RoIs from object proposals that have IoU ... at least 0.5 ... [background] maximum IoU with ground truth in the interval [0.1, 0.5)". Also: "images are horizontally flipped with probability 0.5. No other data augmentation is used."
- RoI pooling, p.2: "H = W = 7 for VGG16".
- Loss, p.3: Eq.(1) with smooth L1 (Eq.3) and "All experiments use λ = 1".
- Initialization and LR, p.4: the classifier and box FC layers start from N(0, 0.01) and N(0, 0.001). "per-layer learning rate of 1 for weights and 2 for biases and a global learning rate of 0.001. When training on VOC07 ... 30k mini-batch iterations, and then lower the learning rate to 0.0001 and train for another 10k iterations ... momentum of 0.9 and parameter decay of 0.0005 (on weights and biases)".
- Test, p.4: "perform non-maximum suppression independently for each class using the algorithm and settings from R-CNN [9]". The threshold value (0.3 in R-CNN's code) is not stated in the text.

## Evaluation protocol (VOC 2007 devkit, `assets/voc2007/devkit_tar/VOCdevkit_08-Jun-2007.tar`)
- A match needs IoU > 50%: devkit_doc.pdf p.10, "must exceed 50%". The code uses `ovmax>=VOCopts.minoverlap`.
- Duplicate detections count as false positives (doc p.10).
- Difficult objects, doc p.20: "Currently the evaluation ignores such objects, contributing nothing to the precision/recall curve". In VOCevaldet.m, `npos=npos+sum(~gt(i).diff)`, and a detection that matches a difficult GT is neither a TP nor an FP.
- AP is 11-point: VOCevaldet.m has `for t=0:0.1:1, p=max(prec(rec>=t)) ... ap=ap+p/11`.

## Known deviations to expect (not decided yet)
- Backbone: the paper uses the Caffe VGG-16 (BGR, mean-subtracted). We have torchvision VGG-16 (RGB, ImageNet mean/std).
