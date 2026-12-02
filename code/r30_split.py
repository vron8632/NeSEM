#!/usr/bin/env python3
"""r30 — 数据集划分：dev / test（分层，按操作类型比例）。"""
import json, glob, random, collections, os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
seen = set()
for fp in sorted(glob.glob(f'{BASE}/data/stab_v2/meta_*.jsonl')):
    if 'revised' in fp:
        continue
    for l in open(fp):
        r = json.loads(l)
        if r['id'] in seen:
            continue
        seen.add(r['id'])
        rows.append({'id': r['id'], 'operation': r.get('operation')})
# v3 增量（replace/attribute 难样本，与 v2 零重叠）
for fp in sorted(glob.glob(f'{BASE}/data/stab_v3/meta_v3_*.jsonl')):
    for l in open(fp):
        r = json.loads(l)
        if r['id'] in seen:
            continue
        seen.add(r['id'])
        rows.append({'id': r['id'], 'operation': r.get('operation'), 'slice': 'v3'})
print(f'总样本: {len(rows)}')
by_op = collections.defaultdict(list)
for r in rows:
    by_op[r['operation']].append(r['id'])
DEV_RATIO = 1/3   # dev:test = 1:2
rng = random.Random(20261129)
dev, test = [], []
for op, ids in by_op.items():
    rng.shuffle(ids)
    n_dev = round(len(ids) * DEV_RATIO)
    dev += ids[:n_dev]; test += ids[n_dev:]
print('dev:', len(dev), '| test:', len(test))
for op, ids in by_op.items():
    print(f'  {op}: 总 {len(ids)} → dev {round(len(ids)*DEV_RATIO)}')
random.Random(7).shuffle(dev); random.Random(7).shuffle(test)
os.makedirs(f'{BASE}/data/split', exist_ok=True)
for name, lst in [('dev', dev), ('test', test)]:
    open(f'{BASE}/data/split/{name}.txt', 'w').write('\n'.join(lst))
    print(f'→ data/split/{name}.txt ({len(lst)})')
