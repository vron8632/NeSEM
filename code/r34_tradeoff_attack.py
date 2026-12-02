#!/usr/bin/env python3
"""r34 — 容量-鲁棒性权衡曲线 + 邻域定向攻击（鲁棒性与对抗分析）。
① δ 扫描（15/20/25/30/35）× 攻击：PSNR vs 语义恢复率
② 定向攻击（针对邻域语义副本）：均值/中值/高斯平滑、局部重采样
"""
import os, sys, json
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9_lexicon_capacity as R9

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-9))

def median_img(img, k=5):
    return cv2.medianBlur(img, k)

def smooth_img(img, k=5):
    return cv2.GaussianBlur(img, (k, k), 0)

def resample_img(img, s=0.9):
    h, w = img.shape[:2]
    return cv2.resize(cv2.resize(img, (int(w*s), int(h*s)), interpolation=cv2.INTER_CUBIC),
                      (w, h), interpolation=cv2.INTER_CUBIC)

ATTACKS = [
    ('clean', lambda im: im),
    ('JPEG q75', lambda im: R9.jpeg_img(im, 75)),
    ('JPEG q60', lambda im: R9.jpeg_img(im, 60)),
    ('blur 3x3', lambda im: R9.blur_img(im)),
    ('median 5x5', lambda im: median_img(im, 5)),
    ('Gauss smooth 5', lambda im: smooth_img(im, 5)),
    ('resample x0.9', lambda im: resample_img(im, 0.9)),
]

def main():
    test = [x for x in open(f'{BASE}/data/split/test.txt').read().split() if x][:60]
    paths = []
    for sid in test:
        for r in ('data/stab_v2/images', 'data/stab_v3/images'):
            p = f'{BASE}/{r}/orig_{sid}.png'
            if os.path.isfile(p): paths.append(p); break
    print(f'样本 {len(paths)} 张', flush=True)
    deltas = [15, 20, 25, 30, 35]
    res = {}
    for d in deltas:
        acc = {name: [] for name, _ in ATTACKS}
        ps = []
        for p in paths:
            arr = np.array(Image.open(p).convert('RGB'))
            y = R9.y_channel(arr); _, nh, nw = R9.blocks_of(y)
            rng = np.random.RandomState(abs(hash(p)) % (2**31))
            bm = rng.randint(0, 2, size=(nh, nw)).astype(np.float32)
            stego = R9.embed(arr, bm, delta=d)
            ps.append(psnr(arr, stego))
            for name, fn in ATTACKS:
                v = R9.read_votes(fn(stego), delta=d)
                acc[name].append(float(((v > 0.5).astype(np.int8) == bm.astype(np.int8)).mean()))
        res[d] = {'psnr': float(np.mean(ps)), **{k: float(np.mean(v)) for k, v in acc.items()}}
        print(f'δ={d}: PSNR {res[d]["psnr"]:.1f} dB | ' +
              ' '.join(f'{k}={res[d][k]*100:.1f}%' for k, _ in ATTACKS), flush=True)
    json.dump(res, open(f'{BASE}/results/tradeoff_delta.json', 'w'), indent=2)

    print('\n=== 表：容量-鲁棒性权衡（δ vs PSNR/恢复率）===')
    hdr = ['δ', 'PSNR'] + [n for n, _ in ATTACKS]
    print(' | '.join(f'{h:>13}' for h in hdr))
    for d in deltas:
        r = res[d]
        print(' | '.join([f'{d:>13}', f'{r["psnr"]:>13.1f}'] + [f'{r[n]*100:>12.1f}%' for n, _ in ATTACKS]))

if __name__ == '__main__':
    main()
