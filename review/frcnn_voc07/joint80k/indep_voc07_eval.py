"""Reviewer's independent VOC2007 11-point AP, a line-by-line port of VOCevaldet.m. Imports no project code.
Reads raw XML (1-based coords, as PASreadrecord) and devkit-format result files."""
import glob, sys, json, xml.etree.ElementTree as ET
import numpy as np
root, detdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
CLS = 'aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor'.split()
gtids = [l.split()[0] for l in open(f'{root}/ImageSets/Main/test.txt') if l.strip()]
recs = {}
for i in gtids:
    objs = []
    for o in ET.parse(f'{root}/Annotations/{i}.xml').getroot().iter('object'):
        bb = o.find('bndbox')
        objs.append((o.find('name').text.strip(), [float(bb.find(t).text) for t in ('xmin','ymin','xmax','ymax')],
                     int(o.find('difficult').text)))
    recs[i] = objs
res = {}
for c in CLS:
    gt = {i: (np.array([o[1] for o in recs[i] if o[0] == c]).reshape(-1, 4),
              np.array([o[2] for o in recs[i] if o[0] == c], bool), np.zeros(sum(o[0] == c for o in recs[i]), bool)) for i in gtids}
    npos = sum(int((~g[1]).sum()) for g in gt.values())
    lines = [l.split() for f in sorted(glob.glob(f'{detdir}/comp4_det_test_{c}_*.txt')) for l in open(f)]
    ids = [l[0] for l in lines]; conf = np.array([float(l[1]) for l in lines]); BB = np.array([[float(x) for x in l[2:]] for l in lines]).reshape(-1, 4)
    si = np.argsort(-conf, kind='stable')
    tp = np.zeros(len(si)); fp = np.zeros(len(si))
    for d, k in enumerate(si):
        BBgt, diff, det = gt[ids[k]]; bb = BB[k]; ovmax = -np.inf; jmax = -1
        for j in range(len(BBgt)):
            g = BBgt[j]
            iw = min(bb[2], g[2]) - max(bb[0], g[0]) + 1; ih = min(bb[3], g[3]) - max(bb[1], g[1]) + 1
            if iw > 0 and ih > 0:
                ua = (bb[2]-bb[0]+1)*(bb[3]-bb[1]+1) + (g[2]-g[0]+1)*(g[3]-g[1]+1) - iw*ih
                ov = iw*ih/ua
                if ov > ovmax: ovmax, jmax = ov, j
        if ovmax >= 0.5:
            if not diff[jmax]:
                if not det[jmax]: tp[d] = 1; det[jmax] = True
                else: fp[d] = 1
        else: fp[d] = 1
    tp, fp = np.cumsum(tp), np.cumsum(fp); rec = tp / npos; prec = tp / np.maximum(tp + fp, 1e-300)
    ap = sum((prec[rec >= t].max() if (rec >= t).any() else 0.0) / 11 for t in np.linspace(0, 1, 11))
    res[c] = dict(ap=ap, npos=npos, ndet=len(si)); print(f'{c:12s} {100*ap:6.2f}  npos {npos} ndet {len(si)}')
mAP = float(np.mean([r['ap'] for r in res.values()]))
print(f'mAP {100*mAP:.4f} over {len(gtids)} images')
json.dump(dict(mAP=mAP, per_class=res), open(out, 'w'), indent=1)
