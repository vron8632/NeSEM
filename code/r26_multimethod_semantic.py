import os
#!/usr/bin/env python3
"""r26 — 协议对齐：给每个 baseline 配**同一个语义判读头**，使 QUAD 可比。

问题：OmniGuard/TruFor/EditGuard/WAM 只输出 mask，没有 op/src/tgt 字段，
      直接按"未输出 = 未命中"记 0 是不公平的对比（评的是"有没有这个功能"，
      而不是"定位能力 + 语义判读能力"的组合水平）。

做法：对每个 baseline 的 mask：
  ① 由 mask 求 bbox（它自己的定位结果，不用 GT）
  ② 送同一个 MLLM 判读（与 NeSEM 完全相同的 QUERY_SYS，含 fill_like）
  ③ 用同一个 adjudicate 得 operation；source 取 MLLM 的 source_guess（无侧信息），
     target 取 now_in_box 的类别
  ⇒ baseline 的 QUAD = "它的定位 + 通用 MLLM 语义"；NeSEM 的额外增益只能来自水印
     （源实体从 20% 级跃到 98.9%），这才是公平且有意义的对比。

用法:
  python r26_multimethod_semantic.py --preds ../results/pred_omniguard_n200.jsonl,../results/pred_trufor_n200.jsonl \
      --out ../results/pred_omniguard_sem_n200.jsonl --workers 6
"""
import sys, os, json, argparse, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

import stab_annotate as A
import stab_lexicon as L
import r21_fusion_attribution as R

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def mask_bbox(mp):
    m = np.array(Image.open(mp).convert('L')) > 127
    ys, xs = np.where(m)
    if len(xs) == 0:
        return None
    h, w = m.shape
    return [xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h]


def one(r, cfg):
    sid = r['id']
    mp = r.get('mask')
    if not mp or not os.path.isfile(mp):
        return None
    bbox = mask_bbox(mp)
    if bbox is None:
        return None
    # 待检图：优先用 att（被编辑后的图），与 NeSEM 的输入一致
    img = None
    for root in (f'{BASE}/data/stab_v2/images', f'{BASE}/data/stab_v3/images'):
        p = f'{root}/att_{sid}.png'
        if os.path.isfile(p):
            img = np.array(Image.open(p).convert('RGB'))
            break
    if img is None:
        return None
    v = R.mllm_query(img, bbox, cfg, with_box=True)
    if not v:
        return None
    now_raw = v.get('now_in_box')
    now_cls = L.class_id(now_raw)
    src_cls = L.class_id(v.get('source_guess'))
    op, conf = R.adjudicate(now_raw, now_cls, src_cls, None, None, False,
                            v.get('operation'), v.get('background_like'),
                            v.get('edit_happened'), v.get('fill_like'))
    return {
        'method': r.get('method', 'baseline') + '+MLLM',
        'id': sid,
        'mask': mp,
        'bbox': bbox,
        'operation': op,
        'source': v.get('source_guess') if src_cls else None,
        'target': now_raw if (now_cls and now_cls not in R.BG_CLASSES) else None,
        'conf': conf,
        'raw': v,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds', required=True, help='逗号分隔的 jsonl，每个方法一个')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--ids-file', default='', help='只判读这些 id（每行/逗号分隔）')
    args = ap.parse_args()

    A.load_env()
    cfg = {'qw_key': os.environ.get('VIS_API_KEY'), 'qw_url': os.environ.get('VIS_BASE_URL'),
           'qw_model': os.environ.get('VIS_MODEL')}
    print(f'r26 协议对齐: judge={cfg.get("qw_model")}', flush=True)

    only = None
    if args.ids_file and os.path.isfile(args.ids_file):
        txt = open(args.ids_file).read().replace('\n', ',')
        only = set(x.strip() for x in txt.split(',') if x.strip())
        print(f'  按 id 过滤: {len(only)}', flush=True)
    files = args.preds.split(',')
    rows = []
    for fp in files:
        tag = os.path.basename(fp).replace('pred_', '').replace('_n200.jsonl', '')
        for l in open(fp):
            r = json.loads(l)
            r.setdefault('method', tag)
            if only and r['id'] not in only:
                continue
            rows.append(r)
    print(f'  待判读: {len(rows)} 条（{len(files)} 个方法）', flush=True)

    out, done = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, r, cfg): r for r in rows}
        for f in as_completed(futs):
            try:
                v = f.result()
                if v:
                    out.append(v)
            except Exception as e:
                print(f'  ✗ {repr(e)[:100]}', flush=True)
            done += 1
            if done % 25 == 0:
                print(f'  [{done}/{len(rows)}]', flush=True)

    with open(args.out, 'w') as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'\n✅ {len(out)} 条 → {args.out}')


if __name__ == '__main__':
    main()
