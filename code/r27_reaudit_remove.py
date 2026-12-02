import os
#!/usr/bin/env python3
"""r27 — remove 样本重审：GT 按"视觉结果"而非"编辑指令"。

问题（对照公开基准后确认）：我们的 GT 是按指令定的（指令 remove → GT remove），
但生成器执行 remove 时会**填充新内容**（树/建筑/天空）。若填充出可命名的新物体，
则该样本视觉上其实是 replace —— MLLM 判成 replace 是对的，是我们的 GT 错了。

本脚本对每条 remove 样本问 MLLM（att 图 + GT bbox）：
  - fill_like=true  → 纯背景/纹理填充 ⇒ **保持 remove**
  - fill_like=false 且 now_in_box 是可命名物体 ⇒ **候选改标 replace**
输出：reaudit_remove.jsonl，供后续"改标"或"重绘删除"决策。

用法:
  python r27_reaudit_remove.py --n 400 --workers 5 --out ../results/reaudit_remove.jsonl
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

import stab_annotate as A
import stab_lexicon as L
import r21_fusion_attribution as R

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_remove(n, only_ids=None):
    rows, seen = [], set()
    for sl in ['clean', 'v2', 'v2c', 'v2d', 'v2e', 'v2f']:
        fp = f'{BASE}/data/stab_v2/meta_{sl}.jsonl'
        if not os.path.isfile(fp):
            continue
        for line in open(fp):
            r = json.loads(line)
            if r['id'] in seen or r.get('operation') != 'remove':
                continue
            seen.add(r['id'])
            rows.append(r)
    for sl in ['replace', 'attribute']:
        fp = f'{BASE}/data/stab_v3/meta_v3_{sl}.jsonl'
        if not os.path.isfile(fp):
            continue
        for line in open(fp):
            r = json.loads(line)
            if r['id'] in seen or r.get('operation') != 'remove':
                continue
            seen.add(r['id'])
            if only_ids is None or r['id'] in only_ids:
                rows.append(r)
    return rows[:n]


def one(r, cfg):
    sid = r['id']
    ip = None
    for root in (f'{BASE}/data/stab_v2/images', f'{BASE}/data/stab_v3/images'):
        p = f'{root}/att_{sid}.png'
        if os.path.isfile(p):
            ip = p
            break
    if ip is None:
        return None
    img = np.array(Image.open(ip).convert('RGB'))
    v = R.mllm_query(img, r['bbox'], cfg, with_box=True)
    if not v:
        return None
    now = v.get('now_in_box')
    now_cls = L.class_id(now)
    fill = bool(v.get('fill_like')) or bool(v.get('background_like'))
    # 结论：纯填充 -> 保持 remove；出现可命名新物体 -> 视觉上是 replace
    if fill or (now_cls is None) or (now_cls in R.BG_CLASSES) or str(now).lower() in R.BG_WORDS:
        verdict = 'keep_remove'
    else:
        verdict = 'looks_like_replace'
    return {'id': sid, 'gt_op': 'remove', 'now_in_box': now, 'now_cls': now_cls,
            'fill_like': v.get('fill_like'), 'mllm_op': v.get('operation'),
            'verdict': verdict, 'raw': v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--out', required=True)
    ap.add_argument('--backend', default='qwen', choices=['qwen', 'mimo'])
    ap.add_argument('--ids', default='', help='逗号分隔，只重审这些 id')
    ap.add_argument('--ids-file', default='', help='id 列表文件（逗号或换行分隔）')
    args = ap.parse_args()

    A.load_env()
    cfg = {'qw_key': os.environ.get('VIS_API_KEY'), 'qw_url': os.environ.get('VIS_BASE_URL'),
           'qw_model': os.environ.get('VIS_MODEL')}
    if args.backend == 'mimo':
        # 小米 MiMo：比 qwen-omni 便宜，且已验证兼容本 prompt（输出同款 JSON）
        cfg = {'qw_key': os.environ.get('MIMO_API_KEY'),
               'qw_url': os.environ.get('MIMO_BASE_URL'),
               'qw_model': os.environ.get('MIMO_MODEL', 'mimo-v2.6-flash')}
        if not str(cfg['qw_model']).startswith('mimo-v2.6'):
            cfg['qw_model'] = 'mimo-v2.6-flash'
    only = set(x.strip() for x in args.ids.split(',') if x.strip())
    if not only and args.ids_file and os.path.isfile(args.ids_file):
        only = set(x.strip() for x in open(args.ids_file).read().replace('\n', ',').split(',') if x.strip())
    only = only or None
    rows = load_remove(99999 if only else args.n, None)
    if only:
        rows = [r for r in rows if r['id'] in only]
        print(f'  按 id 过滤后: {len(rows)} 条 remove 样本', flush=True)
    print(f'r27 remove 重审: n={len(rows)} judge={cfg["qw_model"]}', flush=True)

    out = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, r, cfg): r for r in rows}
        done = 0
        for f in as_completed(futs):
            try:
                v = f.result()
                if v:
                    out.append(v)
            except Exception as e:
                print(f'  ✗ {repr(e)[:90]}', flush=True)
            done += 1
            if done % 25 == 0:
                print(f'  [{done}/{len(rows)}]', flush=True)

    with open(args.out, 'w') as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    keep = sum(1 for r in out if r['verdict'] == 'keep_remove')
    rep = sum(1 for r in out if r['verdict'] == 'looks_like_replace')
    print(f'\n✅ {len(out)} 条 → {args.out}')
    print(f'   保持 remove: {keep} ({keep/max(len(out),1)*100:.1f}%)')
    print(f'   视觉上是 replace: {rep} ({rep/max(len(out),1)*100:.1f}%)')


if __name__ == '__main__':
    main()
