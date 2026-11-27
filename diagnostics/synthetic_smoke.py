"""Synthetic CPU check (NOT a result): random 600x800 image, 2 boxes, 15 SGD steps on one image; loss should fall."""
import sys, time, torch
sys.path.insert(0, '/code')
from model import FasterRCNN
torch.manual_seed(0)
m = FasterRCNN(vgg_weights='/assets/pretrained/vgg16_torchvision/vgg16-397923af.pth')
print('trainable', sum(p.numel() for p in m.parameters() if p.requires_grad))
img = torch.randn(1, 3, 600, 800)
gt = torch.tensor([[100., 120., 300., 400.], [400., 50., 700., 350.]]); lab = torch.tensor([3, 15])
opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1e-3, momentum=0.9)
m.train()
for i in range(15):
    t = time.time()
    L, S = m.forward_train(img, gt, lab, 1.0)
    loss = sum(L.values()); opt.zero_grad(); loss.backward(); opt.step()
    print(i, f'{loss.item():.4f}', {k: round(v.item(), 4) for k, v in L.items()}, S, f'{time.time()-t:.1f}s', flush=True)
m.eval(); out = m.detect(img, 1.0, (600, 800))
print('detect ok, dets per class:', [d.shape[0] for d in out])
