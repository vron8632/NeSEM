import os
#!/usr/bin/env python3
"""r9 — 真实语义词表的分层墓碑编码：容量-恢复率-保真度曲线（口径 A 混合分层）。

r8/r8b 只验证了"5 bit 哈希 ID 可恢复"；本实验换成真实语义词表并做**逐层**评测：
  L1 类别层  7 bit  (COCO80+48 扩展 = 128 类)        -> "原本是书架"
  L2 属性层  3 bit  (主色 8 bin)                     -> "原本是白色书架"
  L3 短语层  8 bit  (核心短语哈希 256 槽)            -> "原本是'窗边那个白色书架'"

扫 three 个预算（7 / 10 / 18 bit），同一批数据、同一嵌入协议（邻域环带 + 双系数 QIM δ=25 +
循环中点判决 + 块组多数投票），报告：
  - 层命中率（clean / 攻击后）
  - 容量覆盖率（邻域块数是否够 n_bit 位）
  - 按 bbox 面积分层
  - PSNR

与 r8 的差别（选型注意事项）：
  1. 用稳定哈希 crc32（r8 用的 Python hash(str) 每进程随机化，不可复现）
  2. 真实类名可还原（解码值 -> VOCAB 中文名），不再只是"ID 命中"
  3. 编码向量化（scipy DCT 批处理），比 r8 的逐块 cv2.dct 快约一个数量级

输出: results/r9_capacity_<ts>.json
用法: apjf-python r9_lexicon_capacity.py [--n 1200] [--delta 25] [--ring 3]
"""
import sys, os, json, argparse, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cv2
from PIL import Image
from scipy.fftpack import dct, idct

import stab_lexicon as L

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AS = (os.environ.get('EXT_ROOT', '')
      '/results/attackset_20261001_222447')
GT_JSONL = f'{BASE}/data/annotations/stab_gt_v1.jsonl'
COEFS = [(1, 0), (0, 1)]          # 低频双系数冗余（r8b 校准结论：单系数不足）
BUDGETS = [('cls', 7), ('cls+color', 10), ('cls+color+phrase', 18)]


# ------------------------------------------------------------------ 规则解析（与 r8 同源，升级版）
import re
PAT_ATTR = re.compile(r'(?:把|将)(.+?)(?:涂|刷|染|改)(?:成|为)(?:了)?\s*([红橙黄绿蓝紫粉棕褐黑灰白金银][\u4e00-\u9fff]{0,3})')
PAT_REPLACE = [re.compile(r'(?:把|将)(.+?)(?:替换|换)(?:成|为)(.+)'),
               re.compile(r'(?:把|将)(.+?)(?:改|变)(?:成|为|做)(.+)')]
PAT_REMOVE = [re.compile(r'(?:把|将)(.+?)(?:删除|移除|去掉|去除|擦除|抹掉|消除)'),
              re.compile(r'(?:删除|移除|去掉|去除|擦除|抹掉|消除)(?:掉)?(.+)')]


def strip_loc(s):
    s = s.strip(' ，,。.').strip()
    s = re.sub(r'^(?:图片|照片|画面|图|场景)?\s*'
               r'(?:中央|中间|中心|左侧|右边|右侧|左边|左上|右上|左下|右下|'
               r'上方|下方|顶部|底部|角落|前景|背景|画面中|中|里|上)?\s*(?:的)?',
               '', s)
    return s.strip(' 的，,。.')


def rule_parse(instr):
    s = instr.strip()
    m = PAT_ATTR.search(s)
    if m:
        return {'op': 'attribute', 'src': strip_loc(m.group(1)), 'tgt': m.group(2)}
    for p in PAT_REPLACE:
        m = p.search(s)
        if m:
            return {'op': 'replace', 'src': strip_loc(m.group(1)), 'tgt': m.group(2).strip(' ，,。.')}
    for p in PAT_REMOVE:
        m = p.search(s)
        if m:
            return {'op': 'remove', 'src': strip_loc(m.group(1)), 'tgt': None}
    return None


# ------------------------------------------------------------------ 向量化 QIM 编解码
def blocks_of(y):
    nh, nw = y.shape[0] // 8, y.shape[1] // 8
    return y[:nh * 8, :nw * 8].reshape(nh, 8, nw, 8).transpose(0, 2, 1, 3), nh, nw


def dct2(b):
    return dct(dct(b, axis=2, norm='ortho'), axis=3, norm='ortho')


def idct2(d):
    return idct(idct(d, axis=3, norm='ortho'), axis=2, norm='ortho')


def y_channel(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)


def embed(img, bit_map, delta=25, coefs=COEFS):
    """bit_map (nh,nw) 中 nan=不嵌入；其余 0/1 按 QIM 双系数写入 Y 低频。"""
    y = y_channel(img)
    b, nh, nw = blocks_of(y)
    D = dct2(b)
    m = ~np.isnan(bit_map)
    bits = np.nan_to_num(bit_map)
    for c in coefs:
        v = D[:, :, c[0], c[1]]
        q0 = np.round(v / delta) * delta
        q1 = np.floor(v / delta) * delta + delta / 2
        D[:, :, c[0], c[1]] = np.where(m, np.where(bits > 0.5, q1, q0), v)
    y2 = idct2(D).transpose(0, 2, 1, 3).reshape(nh * 8, nw * 8)
    y = y.copy()
    y[:nh * 8, :nw * 8] = np.clip(y2, 0, 255)
    yc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    yc[:, :, 0] = y
    return cv2.cvtColor(yc, cv2.COLOR_YCrCb2RGB).astype(np.uint8)


def read_votes(img, delta=25, coefs=COEFS):
    """返回每块 bit 投票均值 ∈[0,1]（>0.5 判 1）。"""
    y = y_channel(img)
    b, nh, nw = blocks_of(y)
    D = dct2(b)
    votes = np.zeros((nh, nw), np.float32)
    for c in coefs:
        r = np.mod(D[:, :, c[0], c[1]], delta)
        d0 = np.minimum(r, delta - r)
        d1 = np.abs(r - delta / 2)
        votes += (d1 < d0).astype(np.float32)
    return votes / len(coefs)


# ---------------------------------------------------------------- 攻击通道
def jpeg_img(img, q):
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) if ok else img


def blur_img(img, k=3):
    return cv2.GaussianBlur(img, (k, k), 0)


def noise_img(img, sigma, rng):
    n = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def edit_diff_mask(img_o, img_a, bbox01, pix_thresh=8, dilate=5):
    """真实编辑影响范围：像素差分 > thresh 的区域 ∪ bbox（SD inpainting 的实际波及面）。"""
    d = np.abs(img_o.astype(np.int16) - img_a.astype(np.int16)).max(axis=2)
    m = (d > pix_thresh).astype(np.uint8) * 255
    m = cv2.dilate(m, np.ones((dilate, dilate), np.uint8))
    H, W = img_o.shape[:2]
    x1, y1, x2, y2 = bbox01
    m[int(y1 * H):int(y2 * H), int(x1 * W):int(x2 * W)] = 255
    return m > 0


def paste_mask(wm, att, mask):
    out = wm.copy()
    out[mask] = att[mask]
    return out


ATTACKS = [
    ('clean', lambda im, rng: im),
    ('jpeg90', lambda im, rng: jpeg_img(im, 90)),
    ('jpeg75', lambda im, rng: jpeg_img(im, 75)),
    ('jpeg60', lambda im, rng: jpeg_img(im, 60)),
    ('blur3', lambda im, rng: blur_img(im)),
    ('noise2', lambda im, rng: noise_img(im, 2.0, rng)),
]


def paste_edit(wm, att, bbox01):
    H, W = wm.shape[:2]
    x1, y1, x2, y2 = bbox01
    bx1, by1 = int(round(x1 * W)), int(round(y1 * H))
    bx2, by2 = int(round(x2 * W)), int(round(y2 * H))
    out = wm.copy()
    out[by1:by2, bx1:bx2] = att[by1:by2, bx1:bx2]
    return out


def group_size(n_blk, n_bit):
    """每 bit 分到的块数（组内块写成同一 bit -> 解码按组多数投票）。"""
    return max(n_blk // n_bit, 1)


def write_grouped(bm, blk, bits, g):
    """把 bits 按 LSB-first 顺序写入 blk：第 k 位占 blk[k*g:(k+1)*g]。"""
    used = 0
    for k, b in enumerate(bits):
        for (i, j) in blk[k * g:(k + 1) * g]:
            bm[i, j] = float(b)
            used += 1
    return used


def read_grouped(votes, blk, widths, g):
    """按 widths（各层位宽）依次解出多个整数；分组必须与 write_grouped 用同一个 g。"""
    out, off = [], 0
    for nb in widths:
        v = 0
        for k in range(nb):
            seg = blk[(off + k) * g:(off + k + 1) * g]
            if seg and np.mean([votes[i, j] for i, j in seg]) > 0.5:
                v |= (1 << k)
        out.append(v)
        off += nb
    return out


def bits_of(val, nb):
    return [(val >> k) & 1 for k in range(nb)]


# ------------------------------------------------------------------ 主流程
def load_gt():
    """优先用 MLLM 标注（stab_gt_v1.jsonl），缺失时回落规则解析。"""
    gt = {}
    if os.path.isfile(GT_JSONL):
        for line in open(GT_JSONL):
            r = json.loads(line)
            gt[r['id']] = r
    return gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1200)
    ap.add_argument('--delta', type=int, default=25)
    ap.add_argument('--ring', type=int, default=3)
    args = ap.parse_args()

    meta = json.load(open(f'{AS}/meta.json'))
    samples = (meta['samples'] if isinstance(meta, dict) else meta)[:args.n]
    gt = load_gt()
    print(f'r9 分层容量实验: n={len(samples)} delta={args.delta} ring={args.ring} '
          f'词表 {L.N_CLASS} 类/{L.N_BIT_CLASS}bit + {L.N_COLOR} 色/{L.N_BIT_COLOR}bit '
          f'+ {L.N_PHRASE} 短语/{L.N_BIT_PHRASE}bit   (GT from {"MLLM 标注" if gt else "规则"})',
          flush=True)

    rng = np.random.default_rng(42)
    rows = []
    for idx, s in enumerate(samples):
        sid = s['id']
        # ---- 真值：L1 类别 / L2 颜色 / L3 短语 ----
        src_phrase, cls_id, color_id = None, None, None
        g = gt.get(sid)
        if g:
            if g.get('dirty'):
                continue
            t = g.get('text') or {}
            if t.get('class_id') is not None:
                cls_id = int(t['class_id'])
                src_phrase = t.get('head') or t.get('src') or ''
            else:                              # 文本 MLLM 判 other -> 回落规则映射
                r0 = g.get('rule') or {}
                if r0.get('class_id') is not None:
                    cls_id = int(r0['class_id'])
                    src_phrase = r0.get('src') or ''
                else:
                    rp = rule_parse(g.get('instruction') or s['instruction'])
                    if rp and L.class_id(rp['src']) is not None:
                        cls_id = L.class_id(rp['src'])
                        src_phrase = rp['src']
        else:
            rp = rule_parse(s['instruction'])
            if rp:
                src_phrase = rp['src']
                cls_id = L.class_id(rp['src'])
        if cls_id is None:
            continue
        if src_phrase is None:
            src_phrase = L.VOCAB[cls_id][1]
        phrase_id = L.phrase_id(src_phrase)

        try:
            o = np.array(Image.open(f'{AS}/images/orig_{sid}.png').convert('RGB'))
            a = np.array(Image.open(f'{AS}/images/att_{sid}.png').convert('RGB'))
        except FileNotFoundError:
            continue
        h, w = o.shape[:2]
        h, w = h - h % 8, w - w % 8
        o, a = o[:h, :w], a[:h, :w]
        nh, nw = h // 8, w // 8

        # L2 属性真值：原图 bbox 区域实测主色（客观、owner 侧可知）
        color_id = L.dominant_color_id(o, s['bbox'])
        if color_id is None:
            continue
        row_color = int(color_id)

        x1, y1, x2, y2 = s['bbox']
        by1, bx1 = int(round(y1 * h)), int(round(x1 * w))
        by2, bx2 = int(round(y2 * h)), int(round(x2 * w))
        i1, i2 = by1 // 8, (by2 + 7) // 8
        j1, j2 = bx1 // 8, (bx2 + 7) // 8
        RING = args.ring
        blk = [(i, j) for i in range(max(0, i1 - RING), min(nh, i2 + RING))
               for j in range(max(0, j1 - RING), min(nw, j2 + RING))
               if not (i1 <= i < i2 and j1 <= j < j2)]
        if not blk:
            continue

        dmask = edit_diff_mask(o, a, s['bbox'])
        row = {'id': sid, 'area': float((x2 - x1) * (y2 - y1)),
               'frac_edit': float(dmask.mean()),
               'cls': int(cls_id), 'cls_name': L.VOCAB[cls_id][0],
               'color': row_color, 'color_src': bool(gt.get(sid) and (gt[sid].get('text') or {}).get('color')),
               'phrase': int(phrase_id), 'src': src_phrase,
               'n_blk': len(blk), 'res': {}}

        for tag, budget in BUDGETS:
            vals = [int(cls_id)] if budget == 7 else \
                   ([int(cls_id), row_color] if budget == 10 else
                    [int(cls_id), row_color, int(phrase_id)])
            widths = [L.N_BIT_CLASS] + ([L.N_BIT_COLOR] if budget >= 10 else []) + \
                     ([L.N_BIT_PHRASE] if budget >= 18 else [])
            allbits = []
            for v, nb in zip(vals, widths):
                allbits += bits_of(v, nb) if v < (1 << nb) else [0] * nb
            nb_tot = len(allbits)
            if len(blk) < nb_tot * 2:      # 每组至少 2 块，否则容量不足记为 skip
                row['res'][tag] = {'skip': True, 'n_bit': nb_tot}
                continue

            g = group_size(len(blk), nb_tot)
            bm = np.full((nh, nw), np.nan)
            write_grouped(bm, blk, allbits, g)
            wmv = embed(o, bm, args.delta)
            attv = paste_edit(wmv, a, s['bbox'])
            mse = np.mean((o.astype(np.float32) - wmv.astype(np.float32)) ** 2)
            psnr = float('inf') if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
            hit = lambda ids: (ids[0] == cls_id,
                               len(ids) < 2 or ids[1] == row_color,
                               len(ids) < 3 or ids[2] == phrase_id)
            ids_c = read_grouped(read_votes(wmv, args.delta), blk, widths, g)
            hc = hit(ids_c)
            attv_dm = paste_mask(wmv, a, dmask)      # 真实波及面协议（diff ∪ bbox）
            ch = {}
            for cname, fn in ATTACKS:
                im = attv if cname == 'clean' else fn(attv, rng)
                ids_a = read_grouped(read_votes(im, args.delta), blk, widths, g)
                ha = hit(ids_a)
                ch[cname] = {'cls': bool(ha[0]), 'all': bool(all(ha)),
                             'col': bool(ha[1]), 'phr': bool(ha[2])}
            ids_dm = read_grouped(read_votes(attv_dm, args.delta), blk, widths, g)
            hdm = hit(ids_dm)
            ch['sd_diff'] = {'cls': bool(hdm[0]), 'all': bool(all(hdm)),
                             'col': bool(hdm[1]), 'phr': bool(hdm[2])}
            row['res'][tag] = {
                'skip': False, 'n_bit': nb_tot, 'psnr': psnr,
                'cls_c': bool(hc[0]), 'cls_a': ch['clean']['cls'],
                'col_c': bool(hc[1]), 'col_a': ch['clean']['col'],
                'phr_c': bool(hc[2]), 'phr_a': ch['clean']['phr'],
                'all_c': all(hc), 'all_a': ch['clean']['all'],
                'ch': ch,
            }
        rows.append(row)
        if (idx + 1) % 200 == 0:
            print(f'  [{idx + 1}/{len(samples)}]', flush=True)

    # ---- 汇总 ----
    print(f'\n=== r9 汇总 (n={len(rows)}) ===')
    summary = {}
    for tag, budget in BUDGETS:
        rr = [r for r in rows if tag in r['res']]
        ok = [r for r in rr if not r['res'][tag]['skip']]
        skip = len(rr) - len(ok)
        if not ok:
            continue
        agg = {
            'n': len(ok), 'skip': skip, 'n_bit': ok[0]['res'][tag]['n_bit'],
            'cls_clean': float(np.mean([r['res'][tag]['cls_c'] for r in ok])),
            'cls_att': float(np.mean([r['res'][tag]['cls_a'] for r in ok])),
            'all_clean': float(np.mean([r['res'][tag]['all_c'] for r in ok])),
            'all_att': float(np.mean([r['res'][tag]['all_a'] for r in ok])),
            'psnr': float(np.mean([r['res'][tag]['psnr'] for r in ok])),
            'min_blk': int(min(r['n_blk'] for r in ok)),
        }
        if budget >= 10:
            agg['color_att'] = float(np.mean([r['res'][tag]['col_a'] for r in ok]))
        if budget >= 18:
            agg['phrase_att'] = float(np.mean([r['res'][tag]['phr_a'] for r in ok]))
        summary[tag] = agg
        print(f"  {tag:18s} {agg['n_bit']:2d}bit n={agg['n']:4d} skip={agg['skip']:4d} | "
              f"类别 clean={agg['cls_clean']*100:5.1f}% att={agg['cls_att']*100:5.1f}% | "
              f"全层 att={agg['all_att']*100:5.1f}% | PSNR={agg['psnr']:.1f}dB")

    print('\n=== 按攻击通道（全层恢复率）===')
    ch_names = [c for c, _ in ATTACKS] + ['sd_diff']
    print('  {:18s} '.format('budget') + ' '.join(f'{c:>8s}' for c in ch_names))
    for tag, budget in BUDGETS:
        rr = [r for r in rows if tag in r['res'] and not r['res'][tag]['skip']]
        if not rr:
            continue
        cells = []
        for c in ch_names:
            v = float(np.mean([r['res'][tag]['ch'][c]['all'] for r in rr]))
            cells.append(f'{v*100:7.1f}%')
            summary[tag].setdefault('channel_all', {})[c] = v
            cv = float(np.mean([r['res'][tag]['ch'][c]['cls'] for r in rr]))
            summary[tag].setdefault('channel_cls', {})[c] = cv
        print('  {:18s} '.format(tag) + ' '.join(cells))

    fe = float(np.mean([r['frac_edit'] for r in rows])) if rows else 0.0
    print(f'\n真实编辑波及面积（像素差分∪bbox）均值: {fe*100:.1f}% of image')

    print('\n=== 按 bbox 面积分层（全层恢复率 att）===')
    for lo, hi, nm in [(0, .1, 'small'), (.1, .3, 'mid'), (.3, .6, 'big'), (.6, 1.01, 'huge')]:
        rr = [r for r in rows if lo <= r['area'] < hi]
        if not rr:
            continue
        cells = []
        for tag, budget in BUDGETS:
            okl = [r for r in rr if tag in r['res'] and not r['res'][tag]['skip']]
            cells.append(f"{tag.split('+')[-1]}={np.mean([r['res'][tag]['all_a'] for r in okl])*100:5.1f}%"
                         f"(n={len(okl)})" if okl else f'{tag}=NA')
        fe_b = float(np.mean([r['frac_edit'] for r in rr]))
        print(f'  {nm:6s} n={len(rr):4d} 波及={fe_b*100:4.1f}%  ' + '  '.join(cells))

    os.makedirs(f'{BASE}/results', exist_ok=True)
    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    fp = f'{BASE}/results/r9_capacity_{ts}.json'
    json.dump({'meta': {'n': len(rows), 'delta': args.delta, 'ring': args.ring,
                        'coefs': COEFS, 'lexicon': f'{L.N_CLASS}/{L.N_COLOR}/{L.N_PHRASE}',
                        'gt_source': 'stab_gt_v1.jsonl' if gt else 'rule',
                        'ts': datetime.datetime.now().isoformat()},
               'summary': summary,
               'rows': [{k: v for k, v in r.items() if k != 'res'} |
                        {'res': {t: {kk: vv for kk, vv in r['res'][t].items() if kk != 'dec_a'}
                                 for t in r['res']}} for r in rows]},
              open(fp, 'w'), ensure_ascii=False, indent=1)
    print(f'\n结果: {fp}')


if __name__ == '__main__':
    main()
