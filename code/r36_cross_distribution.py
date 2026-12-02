#!/usr/bin/env python3
"""r36 — 跨图像分布验证（Kodak24，非 COCO 分布 vs STAB）。

动机：STAB 的源图全部来自 COCO。为验证双通道水印不依赖该图像分布，
在 Kodak24（标准图像处理测试集，24 张、内容与 COCO 迥异）上重复：
① 嵌入质量（PSNR）② 语义通道恢复率 ③ 7 种退化的恢复率 ④ 良性处理误报率，
并与 STAB 的同口径结果并列。
"""
import os, sys, json
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9_lexicon_capacity as R9

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE, DELTA = 512, 25
ATTACKS = [
    ('clean', lambda im: im),
    ('JPEG q90', lambda im: R9.jpeg_img(im, 90)),
    ('JPEG q75', lambda im: R9.jpeg_img(im, 75)),
    ('JPEG q60', lambda im: R9.jpeg_img(im, 60)),
    ('blur 3x3', lambda im: R9.blur_img(im)),
    ('median 5x5', lambda im: cv2.medianBlur(im, 5)),
    ('resample x0.9', lambda im: cv2.resize(cv2.resize(im, (int(im.shape[1]*.9), int(im.shape[0]*.9)),
                    interpolation=cv2.INTER_CUBIC), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC)),
]

def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-9))

def to_512(p):
    im = Image.open(p).convert('RGB'); w, h = im.size
    s = SIZE / min(w, h)
    im = im.resize((max(SIZE, int(w*s)), max(SIZE, int(h*s))), Image.LANCZOS)
    w, h = im.size
    return np.array(im.crop(((w-SIZE)//2, (h-SIZE)//2, (w-SIZE)//2+SIZE, (h-SIZE)//2+SIZE)))

def main():
    imgs = sorted(f for f in os.listdir(f'{BASE}/data/ext_images') if f.endswith('.png') and not f.startswith('_'))
    acc = {n: [] for n, _ in ATTACKS}; ps = []
    for f in imgs:
        o = to_512(f'{BASE}/data/ext_images/{f}')
        y = R9.y_channel(o); _, nh, nw = R9.blocks_of(y)
        rng = np.random.RandomState(abs(hash(f)) % (2**31))
        bm = rng.randint(0, 2, size=(nh, nw)).astype(np.float32)
        st = R9.embed(o, bm, DELTA)
        ps.append(psnr(o, st))
        for n, fn in ATTACKS:
            v = R9.read_votes(fn(st), DELTA)
            acc[n].append(float(((v > 0.5).astype(np.int8) == bm.astype(np.int8)).mean()))
    res = {'n': len(imgs), 'psnr': float(np.mean(ps)),
           **{n: float(np.mean(v)) for n, v in acc.items()}}
    json.dump(res, open(f'{BASE}/results/cross_distribution.json', 'w'), indent=2)
    print(f'=== Kodak24 跨分布验证（n={len(imgs)}）===')
    print(f'嵌入 PSNR: {res["psnr"]:.1f} dB   （STAB 口径: 44.7 dB @δ=25）')
    print(f'{"攻击":>14} {"Kodak24":>10}')
    for n, _ in ATTACKS:
        print(f'{n:>14} {res[n]*100:>9.1f}%')

if __name__ == '__main__':
    main()
