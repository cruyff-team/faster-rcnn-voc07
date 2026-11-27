"""PASCAL VOC 2007 dataset: XML parsing, resize (shorter side 600, longer <= 1000), horizontal flip."""
import os
import random
import xml.etree.ElementTree as ET

import numpy as np
import torch
from PIL import Image

CLASSES = ('aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
           'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa',
           'train', 'tvmonitor')
# torchvision VGG-16 was trained on RGB in [0,1] normalised with these (torchvision docs).
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def parse_annotation(path):
    root = ET.parse(path).getroot()
    boxes, labels, difficult = [], [], []
    for obj in root.findall('object'):
        name = obj.find('name').text.strip()
        bb = obj.find('bndbox')
        # VOC is 1-based inclusive; convert to 0-based (x1,y1,x2,y2) like py-faster-rcnn.
        b = [float(bb.find(t).text) - 1 for t in ('xmin', 'ymin', 'xmax', 'ymax')]
        boxes.append(b)
        labels.append(CLASSES.index(name) + 1)  # 0 = background
        d = obj.find('difficult')
        difficult.append(int(d.text) if d is not None else 0)
    return (np.array(boxes, dtype=np.float32).reshape(-1, 4), np.array(labels, dtype=np.int64),
            np.array(difficult, dtype=bool))


class VOC2007(torch.utils.data.Dataset):
    def __init__(self, root, split, train, min_size=600, max_size=1000, ids=None):
        """root = .../VOCdevkit/VOC2007; split in {'trainval','test'}."""
        self.root, self.train = root, train
        self.min_size, self.max_size = min_size, max_size
        self.flip = train
        if ids is None:
            with open(os.path.join(root, 'ImageSets', 'Main', split + '.txt')) as f:
                ids = [l.strip() for l in f if l.strip()]
        self.ids = ids
        self.ann = {i: parse_annotation(os.path.join(root, 'Annotations', i + '.xml')) for i in self.ids}
        if train:  # Fast R-CNN / py-faster-rcnn train without 'difficult' objects; drop images left empty
            self.ids = [i for i in self.ids if (~self.ann[i][2]).any()]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        iid = self.ids[idx]
        img = Image.open(os.path.join(self.root, 'JPEGImages', iid + '.jpg')).convert('RGB')
        w, h = img.size
        boxes, labels, diff = self.ann[iid]
        if self.train:
            keep = ~diff
            boxes, labels, diff = boxes[keep], labels[keep], diff[keep]
        scale = self.min_size / min(w, h)
        if round(scale * max(w, h)) > self.max_size:
            scale = self.max_size / max(w, h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        img = img.resize((nw, nh), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.).permute(2, 0, 1)
        x = (x - MEAN) / STD
        boxes = boxes.copy()
        flipped = False
        if self.flip and random.random() < 0.5:  # Fast R-CNN p.3: flip with probability 0.5
            x = x.flip(2)
            # 0-based inclusive coords in the original image: x' = W-1-x
            boxes[:, [0, 2]] = (w - 1) - boxes[:, [2, 0]]
            flipped = True
        return {
            'image': x, 'boxes': torch.from_numpy(boxes * scale), 'labels': torch.from_numpy(labels),
            'difficult': torch.from_numpy(diff), 'scale': scale, 'orig_size': (h, w), 'id': iid,
            'flipped': flipped,
        }


def collate_one(batch):
    assert len(batch) == 1
    return batch[0]
