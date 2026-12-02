#!/usr/bin/env python3
"""r28 — 应用 r27 的重审结论，生成"按视觉结果"修正后的 GT。

规则（对齐 PIXAR 的"按结果标注"）：
  verdict=keep_remove          → operation 保持 remove，target 置空
  verdict=looks_like_replace   → operation 改为 replace，
                                 target_class/target_phrase 取重审时 MLLM 看到的新物体
只写新文件（不覆盖原始 meta），保持可追溯。
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stab_lexicon as L

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--audit', default=f'{BASE}/results/reaudit_remove.jsonl')
ap.add_argument('--out', default=f'{BASE}/data/stab_v2/meta_v2revised.jsonl')
args = ap.parse_args()

audit = {}
for l in open(args.audit):
    r = json.loads(l)
    audit[r['id']] = r
print(f'重审记录: {len(audit)}')

SLICES = ['clean', 'v2', 'v2c', 'v2d', 'v2e', 'v2f']
stat = collections.Counter()
out_rows = []
for sl in SLICES:
    fp = f'{BASE}/data/stab_v2/meta_{sl}.jsonl'
    if not os.path.isfile(fp):
        continue
    for line in open(fp):
        r = json.loads(line)
        a = audit.get(r['id'])
        if a and a['verdict'] == 'looks_like_replace':
            r = dict(r)
            r['operation'] = 'replace'
            now = a.get('now_in_box')
            r['target_phrase'] = now
            r['target_class'] = L.class_id(now)
            r['gt_revised'] = 'remove2replace_by_visual_audit'
            stat['revised'] += 1
        elif a:
            stat['kept_remove'] += 1
        out_rows.append(r)

out_fp = args.out
with open(out_fp, 'w') as f:
    for r in out_rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f'✅ 写出 {len(out_rows)} 条 → {out_fp}')
print(f'   改标 remove→replace: {stat["revised"]}')
print(f'   保持 remove: {stat["kept_remove"]}')
c = collections.Counter(r['operation'] for r in out_rows)
print(f'   修正后操作分布: {dict(c)}')
