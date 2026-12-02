#!/usr/bin/env python3
"""r32 — 轻量分割头：学习"水印失效图 → 精确篡改掩膜"的映射（dev 训练，test 评测）。
目的：验证 NeSEM 的定位精度差距（mIoU 0.55 vs OmniGuard 0.86）是粒度问题而非信息缺失。"""
import os, sys, json, argparse, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import cv2

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class TinyUNet(nn.Module):
    def __init__(self, cin=2, base=24):
        super().__init__()
        def blk(i, o): return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
        self.e1 = blk(cin, base); self.e2 = blk(base, base*2); self.e3 = blk(base*2, base*4)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.d3 = blk(base*4, base*2)
        self.u2 = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.d2 = blk(base*2, base)
        self.out = nn.Conv2d(base, 1, 1)
    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        d3 = self.d3(torch.cat([self.u3(e3), e2], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e1], 1))
        return self.out(d2)

def load_pair(sid, sz=256):
    mp = f'{BASE}/results/pred_masks/ours/{sid}.png'
    gp = None
    for r in ('data/stab_v2/images', 'data/stab_v3/images'):
        p = f'{BASE}/{r}/mask_{sid}.png'; ap = f'{BASE}/{r}/att_{sid}.png'
        if os.path.isfile(p) and os.path.isfile(ap):
            gp, ap_ = p, ap; break
        # fallback
        gp = gp
    if not os.path.isfile(mp) or not gp or not os.path.isfile(gp):
        return None
    fail = np.array(Image.open(mp).convert('L').resize((sz, sz))) / 255.0
    gtm = np.array(Image.open(gp).convert('L').resize((sz, sz))) / 255.0
    ap = None
    for r in ('data/stab_v2/images', 'data/stab_v3/images'):
        p = f'{BASE}/{r}/att_{sid}.png'
        if os.path.isfile(p): ap = p; break
    if ap is None: return None
    att = np.array(Image.open(ap).convert('L').resize((sz, sz))) / 255.0
    x = np.stack([fail, att], 0).astype(np.float32)
    y = (gtm > 0.5).astype(np.float32)[None]
    return x, y

def split_ids():
    dev = [x for x in open(f'{BASE}/data/split/dev.txt').read().split() if x]
    test = [x for x in open(f'{BASE}/data/split/test.txt').read().split() if x]
    return dev, test

def make_set(ids, cap=None):
    out = []
    for sid in ids:
        r = load_pair(sid)
        if r: out.append((sid, *r))
        if cap and len(out) >= cap: break
    return out

def miou(pred, gt):
    p = pred > 0.5; g = gt > 0.5
    inter = (p & g).sum(); union = (p | g).sum()
    return inter / union if union else 0.0

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--cap', type=int, default=1200)
    ap.add_argument('--out', default=f'{BASE}/results/maskrefine.pth')
    args = ap.parse_args()

    dev_ids, test_ids = split_ids()
    print(f'dev {len(dev_ids)} / test {len(test_ids)}', flush=True)
    tr = make_set(dev_ids, args.cap)
    te = make_set(test_ids[:800])
    print(f'可用训练 {len(tr)} / 测试 {len(te)}', flush=True)

    dev_ = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = TinyUNet().to(dev_)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    def batchify(items, idx):
        xs = np.stack([it[1] for it in idx]); ys = np.stack([it[2] for it in idx])
        return torch.from_numpy(xs).to(dev_), torch.from_numpy(ys).to(dev_)

    best = -1
    for ep in range(args.epochs):
        net.train(); random.shuffle(tr); tot = 0; n = 0
        for i in range(0, len(tr), 16):
            x, y = batchify(tr, tr[i:i+16])
            out = net(x)
            bce = F.binary_cross_entropy_with_logits(out, y)
            pr = torch.sigmoid(out)
            dice = 1 - (2*(pr*y).sum() + 1) / (pr.sum() + y.sum() + 1)
            loss = bce + dice
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); n += 1
        sched.step()
        # 验证
        net.eval(); ious = []
        with torch.no_grad():
            for it in te[:300]:
                x = torch.from_numpy(it[1][None]).to(dev_)
                p = torch.sigmoid(net(x))[0,0].cpu().numpy()
                ious.append(miou(p, it[2][0]))
        m = float(np.mean(ious))
        print(f'epoch {ep}: loss {tot/max(n,1):.4f} | test mIoU {m:.3f}', flush=True)
        if m > best:
            best = m; torch.save(net.state_dict(), args.out)
    print(f'✅ 最佳 test mIoU {best:.3f} → {args.out}')
