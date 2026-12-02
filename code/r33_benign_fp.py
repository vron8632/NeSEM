#!/usr/bin/env python3
"""r33 — 良性处理误报率：把"水印失效"当作篡改证据时，常见的良性操作会不会触发误报。
对 test 抽样图像：嵌入随机校验比特 → 施加良性处理 → 读回 → 统计**块判决错误率**
（该错误率即"良性处理导致的水印失效比例"，等价于假阳性来源）。"""
import os, sys, json, io, random
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9_lexicon_capacity as R9

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def benign_ops(img):
    """5 种良性处理（不涉及内容编辑）。"""
    out = {}
    bio = io.BytesIO()
    img.save(bio, 'JPEG', quality=90); bio.seek(0)
    out['JPEG q90'] = Image.open(bio).convert('RGB')
    bio = io.BytesIO()
    img.save(bio, 'JPEG', quality=75); bio.seek(0)
    out['JPEG q75'] = Image.open(bio).convert('RGB')
    w, h = img.size
    out['resize x0.90'] = img.resize((int(w*0.9), int(h*0.9)), Image.BICUBIC).resize((w, h), Image.BICUBIC)
    out['resize x0.75'] = img.resize((int(w*0.75), int(h*0.75)), Image.BICUBIC).resize((w, h), Image.BICUBIC)
    out['screen-shot'] = img.resize((int(w*0.8), int(h*0.8)), Image.BILINEAR).resize((w, h), Image.NEAREST)
    return out

def main():
    test = [x for x in open(f'{BASE}/data/split/test.txt').read().split() if x]
    random.Random(7).shuffle(test)
    n_target = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    stats = {}
    done = 0
    for sid in test:
        p = None
        for root in ('data/stab_v2/images', 'data/stab_v3/images'):
            q = f'{BASE}/{root}/orig_{sid}.png'
            if os.path.isfile(q): p = q; break
        if not p: continue
        img = Image.open(p).convert('RGB')
        arr = np.array(img)
        y = R9.y_channel(arr)
        blocks, nh, nw = R9.blocks_of(y)
        rng = np.random.RandomState(abs(hash(sid)) % (2**31))
        bit_map = rng.randint(0, 2, size=(nh, nw)).astype(np.float32)
        stego = R9.embed(arr, bit_map)
        for name, proc in benign_ops(Image.fromarray(stego)).items():
            votes = R9.read_votes(np.array(proc))
            pred = (votes > 0.5).astype(np.int8)
            err = float((pred != bit_map.astype(np.int8)).mean())
            stats.setdefault(name, []).append(err)
        done += 1
        if done % 25 == 0:
            print(f'  [{done}/{n_target}]', flush=True)
        if done >= n_target: break
    print(f'\n=== 良性处理导致的块判决错误率（=误报为篡改的比例, n={done}）===')
    print(f'{"处理":>16} {"错误率均值":>10} {"中位数":>8} {"P95":>8}')
    for k, v in stats.items():
        a = np.array(v)
        print(f'{k:>16} {a.mean()*100:>9.2f}% {np.median(a)*100:>7.2f}% {np.percentile(a,95)*100:>7.2f}%')
    json.dump({k: [float(np.mean(v)), float(np.median(v)), float(np.percentile(v, 95))]
               for k, v in stats.items()},
              open(f'{BASE}/results/benign_fp.json', 'w'), indent=2)

if __name__ == '__main__':
    main()
