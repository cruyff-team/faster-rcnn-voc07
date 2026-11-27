"""PASCAL VOC 2007 detection AP, 11-point interpolated (VOC2007 devkit rule), written from the devkit's definition:
- a detection is a TP if IoU >= 0.5 (VOCevaldet.m: `ovmax>=VOCopts.minoverlap`; IoU with the devkit's +1 pixel widths) with an unmatched GT box of that class;
- GT boxes marked 'difficult' are ignored: a detection matched to them counts as neither TP nor FP;
- AP = mean over t in {0, 0.1, ..., 1} of max precision at recall >= t.
"""
import numpy as np


def iou_plus1(box, gts):
    ix1 = np.maximum(gts[:, 0], box[0]); iy1 = np.maximum(gts[:, 1], box[1])
    ix2 = np.minimum(gts[:, 2], box[2]); iy2 = np.minimum(gts[:, 3], box[3])
    iw = np.maximum(ix2 - ix1 + 1., 0.); ih = np.maximum(iy2 - iy1 + 1., 0.)
    inter = iw * ih
    ua = (box[2] - box[0] + 1.) * (box[3] - box[1] + 1.) + \
         (gts[:, 2] - gts[:, 0] + 1.) * (gts[:, 3] - gts[:, 1] + 1.) - inter
    return inter / ua


def ap_11point(rec, prec):
    ap = 0.0
    for t in np.arange(0., 1.1, 0.1):
        p = prec[rec >= t].max() if (rec >= t).any() else 0.0
        ap += p / 11.
    return ap


def voc07_ap(dets, gts, thresh=0.5):
    """dets: list of (image_id, score, box[4]); gts: {image_id: (boxes (N,4), difficult (N,) bool)} for ONE class."""
    npos = sum(int((~d).sum()) for _, d in gts.values())
    used = {k: np.zeros(len(v[0]), bool) for k, v in gts.items()}
    dets = sorted(dets, key=lambda d: -d[1])
    tp = np.zeros(len(dets)); fp = np.zeros(len(dets))
    for i, (iid, _, box) in enumerate(dets):
        g = gts.get(iid)
        if g is None or len(g[0]) == 0:
            fp[i] = 1; continue
        ov = iou_plus1(np.asarray(box, float), g[0])
        j = int(ov.argmax())
        if ov[j] >= thresh:   # VOCevaldet.m: ovmax>=VOCopts.minoverlap (0.5)
            if g[1][j]:
                continue      # difficult: ignored
            if not used[iid][j]:
                tp[i] = 1; used[iid][j] = True
            else:
                fp[i] = 1
        else:
            fp[i] = 1
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec = tp / max(npos, 1)
    prec = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
    return ap_11point(rec, prec), npos


def evaluate(all_dets, annotations, classes):
    """all_dets: {image_id: list over classes of (N,5) arrays}; annotations: {image_id: (boxes, labels(1-based), difficult)}."""
    aps = {}
    for k, name in enumerate(classes):
        gts = {}
        for iid, (b, l, d) in annotations.items():
            m = l == k + 1
            gts[iid] = (b[m], d[m])
        dets = [(iid, float(r[4]), r[:4]) for iid, per in all_dets.items() for r in per[k]]
        aps[name], _ = voc07_ap(dets, gts)
    return aps, float(np.mean(list(aps.values())))


if __name__ == '__main__':
    # self-test of the AP rules on a hand-made case
    gts = {'a': (np.array([[0, 0, 9, 9], [20, 20, 29, 29]], float), np.array([False, True]))}
    dets = [('a', 0.9, [0, 0, 9, 9]), ('a', 0.8, [0, 0, 9, 9]), ('a', 0.7, [20, 20, 29, 29]), ('a', 0.6, [50, 50, 60, 60])]
    ap, npos = voc07_ap(dets, gts)
    assert npos == 1 and abs(ap - 1.0) < 1e-12, (ap, npos)   # dup -> FP after recall already 1; difficult ignored
    dets2 = [('a', 0.9, [50, 50, 60, 60]), ('a', 0.8, [0, 0, 9, 9])]
    ap2, _ = voc07_ap(dets2, gts)
    assert abs(ap2 - 0.5) < 1e-12, ap2   # precision 0.5 at recall 1 for all 11 points
    # IoU exactly 0.5 must match (devkit >=): det 0..9 x 0..4 vs gt 0..9 x 0..9 -> 50/100
    ap3, _ = voc07_ap([('a', 0.9, [0, 0, 9, 4])], gts)
    assert abs(ap3 - 1.0) < 1e-12, ap3
    print('voc_eval self-test OK')
