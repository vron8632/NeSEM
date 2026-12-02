import os
#!/usr/bin/env python3
"""r21 — 归因融合方法：三路证据裁决（ICME 2027 的核心方法）。

任务（RESEARCH_PLAN §①）：输入篡改图（可选 owner 水印）→ 输出四元组
  {掩膜 M, 操作类型 t, 源实体 s, 目标实体 o}

三路证据：
  ① 位置 mask  ：水印死亡图（r6/r9: 定位 AUC 0.989）或 MLLM 定位
  ② 源语义     ：**语义墓碑水印**邻域恢复（类别 7bit + 属性 3bit）→ "原本是什么"
  ③ 目标语义   ：MLLM 读当前图 → "现在是什么"

裁决规则（规则层，无需训练，可解释）：
  now 为空/背景                  → remove
  now 与源同类、属性/短语不同    → attribute
  now 与源不同类                 → replace
  now 与源完全一致               → 判定"未篡改"（即水印未失效但内容没变）

四个实验臂（消融主线）：
  A mllm_only    : MLLM 自己定位 + 归因（下界）
  B +mask        : 加位置先验（GT bbox 模拟完美定位，上界参照）
  C +src_semantic: **完整方法**（水印给源语义）← 主贡献
  D wm_only      : 只有水印（有 mask + 源语义，无目标实体）

指标：mask IoU / op acc / src hit / tgt hit / **quad（四元组全对）**，并按操作类型分层。

用法:
  python r21_fusion_attribution.py --n 300 [--wm-attack jpeg75]
"""
import sys, os, json, argparse, datetime, collections
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cv2
from PIL import Image

import stab_lexicon as L
import stab_annotate as A
import r12_build_stab as R
import r9_lexicon_capacity as R9

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE = 512
COEFS = [(1, 0), (0, 1)]
DELTA = 25
RING = 3


# ------------------------------------------------------------------ 水印侧
def wm_embed(o, bbox01, cls_id, color_id):
    """把 L1 类别(7bit) + L2 颜色(3bit) 冗余嵌入 bbox 邻域，返回水印图+块表。"""
    h, w = o.shape[:2]
    nh, nw = h // 8, w // 8
    x1, y1, x2, y2 = bbox01
    i1, i2 = int(y1 * h) // 8, (int(y2 * h) + 7) // 8
    j1, j2 = int(x1 * w) // 8, (int(x2 * w) + 7) // 8
    blk = [(i, j) for i in range(max(0, i1 - RING), min(nh, i2 + RING))
           for j in range(max(0, j1 - RING), min(nw, j2 + RING))
           if not (i1 <= i < i2 and j1 <= j < j2)]
    widths = [L.N_BIT_CLASS, L.N_BIT_COLOR]
    bits = []
    for v, nb in zip((int(cls_id), int(color_id)), widths):
        bits += R9.bits_of(v, nb) if 0 <= v < (1 << nb) else [0] * nb
    if len(blk) < len(bits) * 2:
        return None, None, None
    g = R9.group_size(len(blk), len(bits))
    bm = np.full((nh, nw), np.nan)
    R9.write_grouped(bm, blk, bits, g)
    wm = R9.embed(o, bm, DELTA, COEFS)
    return wm, blk, g


def wm_detect(wm_img, blk, g):
    """从（可能被编辑的）图里读回 类别/颜色，并给每块 bit 投票一致性作置信度。"""
    votes = R9.read_votes(wm_img, DELTA, COEFS)
    ids = R9.read_grouped(votes, blk, [L.N_BIT_CLASS, L.N_BIT_COLOR], g)
    # 置信度：各 bit 组内投票离 0.5 的平均距离（越大越确定）
    conf = 0.0
    nb_total = 0
    off = 0
    for nb in (L.N_BIT_CLASS, L.N_BIT_COLOR):
        for k in range(nb):
            seg = blk[(off + k) * g:(off + k + 1) * g]
            if seg:
                m = float(np.mean([votes[i, j] for i, j in seg]))
                conf += abs(m - 0.5) * 2
                nb_total += 1
        off += nb
    return ids[0], ids[1], conf / max(nb_total, 1)



# --- 双水印设计（2026-11-29）：区域内"校验位"用于定位，邻域"语义 ID"用于源实体恢复 ---
# 为什么必须两块：单靠邻域水印无法定位被编辑区（区域内本来没信号）；
# 区域内嵌入的校验位被编辑破坏 ⇒ 破坏本身即定位信号（前作 r6 死亡图，AUC 0.989）。
CHECK_SEQ = [1, 0, 1, 1, 0, 0, 1, 0]     # 固定校验序列（区域内重复）


def wm_embed_dual(o, bbox01, cls_id, color_id):
    """返回 (水印图, 邻域块表, 组大小, 区域内块列表)。"""
    h, w = o.shape[:2]
    nh, nw = h // 8, w // 8
    x1, y1, x2, y2 = bbox01
    i1, i2 = int(y1 * h) // 8, (int(y2 * h) + 7) // 8
    j1, j2 = int(x1 * w) // 8, (int(x2 * w) + 7) // 8
    inner = [(i, j) for i in range(max(0, i1), min(nh, i2))
             for j in range(max(0, j1), min(nw, j2))]
    blk = [(i, j) for i in range(max(0, i1 - RING), min(nh, i2 + RING))
           for j in range(max(0, j1 - RING), min(nw, j2 + RING))
           if not (i1 <= i < i2 and j1 <= j < j2)]
    widths = [L.N_BIT_CLASS, L.N_BIT_COLOR]
    bits = []
    for v, nb in zip((int(cls_id), int(color_id)), widths):
        bits += R9.bits_of(v, nb) if 0 <= v < (1 << nb) else [0] * nb
    if len(blk) < len(bits) * 2:
        return None, None, None, None
    g = R9.group_size(len(blk), len(bits))
    bm = np.full((nh, nw), np.nan)
    R9.write_grouped(bm, blk, bits, g)
    # 区域内：写校验序列（每块循环）
    for k, (i, j) in enumerate(inner):
        bm[i, j] = float(CHECK_SEQ[k % len(CHECK_SEQ)])
    wm = R9.embed(o, bm, DELTA, COEFS)
    return wm, blk, g, inner


def wm_localize(edited, inner, min_area_ratio=0.002):
    """死亡图定位：区域内校验位与嵌入值的偏离 ⇒ 被编辑的块 → mask。"""
    if not inner:
        return None
    votes = R9.read_votes(edited, DELTA, COEFS)
    h8, w8 = votes.shape
    fail = np.zeros((h8, w8), np.uint8)
    for k, (i, j) in enumerate(inner):
        if i >= h8 or j >= w8:
            continue
        expect = CHECK_SEQ[k % len(CHECK_SEQ)]
        # 投票与期望差异 > 0.5 ⇒ 该块被破坏
        if abs(float(votes[i, j]) - expect) > 0.5:
            fail[i, j] = 255
    if fail.sum() == 0:
        return None
    H, W = h8 * 8, w8 * 8
    m = cv2.resize(fail, (W, H), interpolation=cv2.INTER_NEAREST)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), 8)
    if n <= 1:
        return None
    # 取面积最大的若干连通域（合并成 mask）
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
    keep = np.zeros_like(m)
    for cid in order[:2]:
        if stats[cid, cv2.CC_STAT_AREA] / (H * W) < min_area_ratio:
            continue
        keep[lab == cid] = 255
    return keep if keep.sum() else None


# ------------------------------------------------------------------ MLLM 侧
QUERY_SYS_NOFILL = """你是图像篡改取证专家。给你一张可能被 AI 编辑过的图像（红框=待检区域）。
只依据看到的内容回答。

输出严格 JSON：
{"now_in_box": "红框内现在的物体中文短语；若是地面/墙面/纯背景填 'background'",
 "edit_happened": true/false,
 "source_guess": "你推测编辑前该区域的物体（若看不出就填 unknown）",
 "operation": "replace" | "remove" | "attribute" | "none"}
只输出 JSON。"""

QUERY_SYS = """你是图像篡改取证专家。给你一张可能被 AI 编辑过的图像（红框=待检区域）。
只依据看到的内容回答。

**关键区分**（这决定 remove 与 replace 的判断）：
- 若红框内是**被填充、延展、涂抹出来的背景纹理**——没有清晰物体边界，
  只是天空/墙面/地面/草地/水面/路面/模糊糊成一片（inpainting 抹掉物体后常这样），
  则 now_in_box 填 "background"，且 fill_like=true。
- 若红框内有**边界清晰、形状完整、可命名的具体物体**（车、人、树、建筑、动物…），
  则 now_in_box 填该物体短语，且 fill_like=false。

输出严格 JSON：
{"now_in_box": "红框内现在的物体中文短语，或 background",
 "fill_like": true/false,
 "edit_happened": true/false,
 "source_guess": "你推测编辑前该区域的物体（若看不出就填 unknown）",
 "operation": "replace" | "remove" | "attribute" | "none"}
只输出 JSON。"""


def mllm_query(img, bbox, cfg, with_box, no_fill=False):
    p = Image.fromarray(img).convert('RGB')
    if with_box:
        from PIL import ImageDraw
        d = ImageDraw.Draw(p)
        W, H = p.size
        x1, y1, x2, y2 = [int(v * (W if i % 2 == 0 else H)) for i, v in enumerate(bbox)]
        d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=max(3, W // 160))
    url = A.to_data_url(p)
    out = A.chat(cfg['qw_url'], cfg['qw_key'], cfg['qw_model'],
                 [{'role': 'system', 'content': QUERY_SYS_NOFILL if no_fill else QUERY_SYS},
                  {'role': 'user', 'content': [
                      {'type': 'text', 'text': '这张图被编辑了什么？'},
                      {'type': 'image_url', 'image_url': {'url': url}}]}],
                 max_tokens=1500, timeout=90)
    return A.extract_json(out) or {}


# ------------------------------------------------------------------ 裁决
BG_WORDS = ('background', '背景', '空', 'empty', 'none', 'null', '无')
# "删除后"的视觉描述常是具体的背景面（地面/墙面/天空…），不是字面 background
# ⇒ 把词表里的"背景类"也视为删除信号（2026-11-28 修：此前 remove 命中仅 1/73）
_BG_NAMES = ('floor', 'wall', 'ceiling', 'sky', 'grass', 'water', 'road',
             'sidewalk', 'sand', 'snow', 'rock', 'bush')
BG_CLASSES = {L.class_id(x) for x in _BG_NAMES} - {None}


def adjudicate(now_raw, now_cls, src_cls, src_color, now_color, wm_ok,
               mllm_op=None, bg_like=None, edit_happened=None, fill_like=None):
    """三路证据 -> (operation, 置信度)。

    2026-11-28 强化（首版 40.4% 的教训）：
      - 不能把"类别映射失败"当成 background（那是 16% 长尾物体）
      - 用 MLLM 的 background_like / operation 作为独立证据
      - 水印源语义与 MLLM 现语义做**类别关系**推理，而不是只看颜色
    """
    raw = str(now_raw or '').strip().lower()
    is_bg = (bool(bg_like) or bool(fill_like) or raw in BG_WORDS
             or any(w in raw for w in ('背景', '地面', '墙面', '天空', '水面', '路面')))
    # ① 明确删除信号（字面 background / 背景类物体 / 源不是背景而现是背景）
    if is_bg or (now_cls is not None and now_cls in BG_CLASSES
                 and src_cls is not None and src_cls not in BG_CLASSES):
        return 'remove', 0.85 if wm_ok else 0.6
    # ② 现语义解析失败 -> 退回 MLLM 自报操作（并降低置信度）
    if now_cls is None:
        if mllm_op in ('remove', 'replace', 'attribute'):
            return mllm_op, 0.35
        return ('remove', 0.3) if edit_happened else (None, 0.0)
    if src_cls is None:
        return None, 0.0
    # ③ 类别关系推理
    if now_cls == src_cls:
        if src_color is not None and now_color is not None and now_color != src_color:
            return 'attribute', 0.8
        if mllm_op == 'attribute':
            return 'attribute', 0.55          # 颜色未变但 MLLM 认为是属性改动
        return 'none', 0.65                   # 同类同色同属性 -> 判定"未篡改"
    return 'replace', 0.9 if wm_ok else 0.6


def macro_over_ops(per_op, arm, key):
    """按操作类型宏平均（避免 remove 占比 65% 把总体指标带偏）。"""
    vals = []
    for op, d in per_op[arm].items():
        num, den = d[key]
        if den > 0:
            vals.append(num / den)
    return sum(vals) / len(vals) if vals else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--slices', default='clean,v2,v2c,v2e,v2f')
    ap.add_argument('--wm-attack', default='none', choices=['none', 'jpeg75', 'jpeg60', 'blur3'])
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--pred-out', default='', help='输出统一预测格式 jsonl（供 eval_harness）')
    ap.add_argument('--no-fill-like', action='store_true', help='消融：prompt 去掉 fill_like 字段与判据')
    ap.add_argument('--ids-file', default='', help='只评测这些 id（每行/逗号分隔），用于 dev/test 划分')
    args = ap.parse_args()

    A.load_env()
    cfg = {'qw_key': os.environ.get('VIS_API_KEY'), 'qw_url': os.environ.get('VIS_BASE_URL'),
           'qw_model': os.environ.get('VIS_MODEL')}
    only = None
    if args.ids_file and os.path.isfile(args.ids_file):
        txt = open(args.ids_file).read().replace('\n', ',')
        only = set(x.strip() for x in txt.split(',') if x.strip())
        print(f'  按 id 列表过滤: {len(only)} 个 id', flush=True)
    rows = []
    for sl in args.slices.split(','):
        if sl.startswith('v3_'):
            fp = f'{BASE}/data/stab_v3/meta_{sl}.jsonl'
        else:
            fp = f'{BASE}/data/stab_v2/meta_{sl}.jsonl'
        if not os.path.isfile(fp):
            continue
        for line in open(fp):
            r = json.loads(line)
            r['_slice'] = sl
            rows.append(r)
    rows = rows[:args.n]
    if only:
        rows = [r for r in rows if r['id'] in only]
        print(f'  过滤后 {len(rows)} 条', flush=True)
    print(f'r21 融合归因: n={len(rows)} wm_attack={args.wm_attack} judge={cfg["qw_model"]}',
          flush=True)

    ATK = {'none': lambda im: im,
           'jpeg75': lambda im: R9.jpeg_img(im, 75),
           'jpeg60': lambda im: R9.jpeg_img(im, 60),
           'blur3': lambda im: R9.blur_img(im, 3)}
    atk = ATK[args.wm_attack]

    # ---- 逐条准备：水印嵌入 -> 模拟编辑 -> 水印检测（CPU 部分串行，快）----
    prep = []
    preds_out = []
    for r in rows:
        sid = r['id']
        try:
            _root = (f"{BASE}/data/stab_v3/images"
                     if os.path.isfile(f"{BASE}/data/stab_v3/images/orig_{sid}.png")
                     else f"{BASE}/data/stab_v2/images")
            o = np.array(Image.open(f"{_root}/orig_{sid}.png")
                         .convert('RGB').resize((SIZE, SIZE), Image.LANCZOS))
            a = np.array(Image.open(f"{_root}/att_{sid}.png")
                         .convert('RGB').resize((SIZE, SIZE), Image.LANCZOS))
        except FileNotFoundError:
            continue
        cls_id = r.get('source_class_id')
        color_id = r.get('color_id')
        if cls_id is None:
            continue
        if color_id is None:
            color_id = L.dominant_color_id(o, r['bbox']) or 0
        wm, blk, g, inner = wm_embed_dual(o, r['bbox'], cls_id, color_id)
        if wm is None:
            continue
        # 模拟"真实编辑"：用 att 的差异区域覆盖（r9 的 sd_diff 协议，最严格）
        dmask = R9.edit_diff_mask(o, a, r['bbox'])
        edited = R9.paste_mask(wm, atk(a), dmask)
        # 水印检测：① 死亡图定位（真实，不用 GT bbox）② 邻域语义恢复
        loc_mask = wm_localize(edited, inner)
        src_cls_w, src_col_w, conf = wm_detect(edited, blk, g)
        wm_ok = conf > 0.35 and src_cls_w < L.N_CLASS
        prep.append({'r': r, 'o': o, 'a': edited, 'raw_att': a, 'loc_mask': loc_mask,
                     'wm_src': src_cls_w, 'wm_col': src_col_w, 'wm_conf': conf,
                     'wm_ok': wm_ok, 'gt_cls': cls_id, 'gt_col': color_id})
    print(f'  可用样本 {len(prep)}（水印可恢复 {sum(1 for p in prep if p["wm_ok"])}）', flush=True)

    # ---- MLLM 查询（并发，两种：有框/无框）----
    def run(p):
        v_box = mllm_query(p['a'], p['r']['bbox'], cfg, with_box=True, no_fill=args.no_fill_like)
        v_no = mllm_query(p['a'], p['r']['bbox'], cfg, with_box=False, no_fill=args.no_fill_like)
        return p, v_box, v_no

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run, p) for p in prep]
        done = 0
        for f in as_completed(futs):
            p, vb, vn = f.result()
            p['v_box'], p['v_no'] = vb, vn
            done += 1
            if done % 50 == 0 or done == len(prep):
                print(f'  [MLLM {done}/{len(prep)}]', flush=True)

    # ---- 四臂评估 ----
    def sem_hit(pred_cls, gt_cls):
        return pred_cls is not None and gt_cls is not None and pred_cls == gt_cls

    arms = ['A_mllm_only', 'B_mask', 'C_full', 'D_wm_only']
    stat = {a: collections.defaultdict(lambda: [0, 0]) for a in arms}
    per_op = {a: collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
              for a in arms}
    details = []

    for p in prep:
        r = p['r']
        gt_op = r['operation']
        gt_src, gt_tgt = r.get('source_class_id'), r.get('target_class_id')
        now_cls_b = L.class_id((p.get('v_box') or {}).get('now_in_box'))
        now_cls_n = L.class_id((p.get('v_no') or {}).get('now_in_box'))
        now_col = L.dominant_color_id(p['raw_att'], r['bbox'])

        # 真实定位：用水印死亡图 mask 与 GT mask 比 IoU（不再用 GT bbox 作弊）
        loc_ok = False
        if p.get('loc_mask') is not None:
            gt_mask = R.mask_from_bbox(SIZE, SIZE, r['bbox'])
            inter = np.logical_and(p['loc_mask'] > 0, gt_mask > 0).sum()
            union = np.logical_or(p['loc_mask'] > 0, gt_mask > 0).sum()
            loc_ok = (inter / union) >= 0.5 if union else False
        for arm in arms:
            # A：MLLM 无位置先验 → 记为未定位；B/C/D：用真实水印定位结果
            arm_loc = False if arm == 'A_mllm_only' else loc_ok
            if arm == 'A_mllm_only':
                pred_op = (p.get('v_no') or {}).get('operation')
                pred_src = L.class_id((p.get('v_no') or {}).get('source_guess'))
                pred_tgt = now_cls_n
            elif arm == 'B_mask':
                pred_op, _ = adjudicate((p.get('v_box') or {}).get('now_in_box'), now_cls_b,
                                        gt_src, p['gt_col'], now_col, False,
                                        (p.get('v_box') or {}).get('operation'),
                                        (p.get('v_box') or {}).get('background_like') or (p.get('v_box') or {}).get('fill_like'),
                                        (p.get('v_box') or {}).get('edit_happened'))
                pred_src = L.class_id((p.get('v_box') or {}).get('source_guess'))
                pred_tgt = now_cls_b
            elif arm == 'C_full':
                wm_src = p['wm_src'] if p['wm_ok'] else None
                pred_op, _ = adjudicate((p.get('v_box') or {}).get('now_in_box'), now_cls_b,
                                        wm_src, p['wm_col'], now_col, p['wm_ok'],
                                        (p.get('v_box') or {}).get('operation'),
                                        (p.get('v_box') or {}).get('background_like') or (p.get('v_box') or {}).get('fill_like'),
                                        (p.get('v_box') or {}).get('edit_happened'))
                pred_src = wm_src if wm_src is not None else L.class_id(
                    (p.get('v_box') or {}).get('source_guess'))
                pred_tgt = now_cls_b
            else:   # D_wm_only（无水印现语义：只能靠源语义猜，预计 ops 退化）
                wm_src = p['wm_src'] if p['wm_ok'] else None
                pred_op, _ = adjudicate(None, None, wm_src, p['wm_col'], None, p['wm_ok'])
                pred_src = wm_src
                pred_tgt = None

            op_ok = (pred_op == gt_op)
            src_ok = sem_hit(pred_src, gt_src)
            tgt_ok = (gt_op == 'remove') or sem_hit(pred_tgt, gt_tgt)
            quad = arm_loc and op_ok and src_ok and tgt_ok
            for key, val in (('loc', arm_loc), ('op', op_ok), ('src', src_ok),
                             ('tgt', tgt_ok), ('quad', quad)):
                stat[arm][key][0] += int(val)
                stat[arm][key][1] += 1
                per_op[arm][gt_op][key][0] += int(val)
                per_op[arm][gt_op][key][1] += 1
        # 统一预测格式（C 臂 = 完整方法）；mask 用**真实死亡图定位**，不用 GT bbox
        if args.pred_out:
            mask_path = None
            if p.get('loc_mask') is not None:
                md = f'{BASE}/results/pred_masks/ours'
                os.makedirs(md, exist_ok=True)
                mask_path = f'{md}/{r["id"]}.png'
                Image.fromarray((p['loc_mask'] > 0).astype(np.uint8) * 255).save(mask_path)
            c_op, _ = adjudicate((p.get('v_box') or {}).get('now_in_box'), now_cls_b,
                                 p['wm_src'] if p['wm_ok'] else None, p['wm_col'], now_col,
                                 p['wm_ok'], (p.get('v_box') or {}).get('operation'),
                                 (p.get('v_box') or {}).get('background_like') or (p.get('v_box') or {}).get('fill_like'),
                                 (p.get('v_box') or {}).get('edit_happened'))
            preds_out.append({'method': 'Ours_Fusion', 'id': r['id'], 'bbox': None,
                              'mask': mask_path, 'operation': c_op,
                              'source': L.VOCAB[p['wm_src']][1] if p['wm_ok'] and p['wm_src'] < L.N_CLASS else None,
                              'target': (p.get('v_box') or {}).get('now_in_box'),
                              'conf': round(p['wm_conf'], 3)})
        details.append({'id': r['id'], 'op': gt_op, 'wm_ok': p['wm_ok'],
                        'wm_conf': round(p['wm_conf'], 3),
                        'now_box': (p.get('v_box') or {}).get('now_in_box'),
                        'now_no': (p.get('v_no') or {}).get('now_in_box')})

    print(f'\n=== r21 四臂对比（n={len(prep)}, wm_attack={args.wm_attack}）===')
    hdr = f'  {"arm":14s} {"loc":>7s} {"op":>7s} {"src":>7s} {"tgt":>7s} {"QUAD":>7s}'
    print(hdr)
    summary = {}
    for a in arms:
        cells = []
        summary[a] = {}
        for k in ('loc', 'op', 'src', 'tgt', 'quad'):
            num, den = stat[a][k]
            v = num / den if den else 0.0
            summary[a][k] = v
            cells.append(f'{v*100:6.1f}%')
        print(f'  {a:14s} ' + ' '.join(cells))
    print('\n=== 宏平均（按操作类型平均，避免 remove 占比带偏）===')
    for a in arms:
        print(f"  {a:14s} op_macro={macro_over_ops(per_op, a, 'op')*100:5.1f}%  "
              f"quad_macro={macro_over_ops(per_op, a, 'quad')*100:5.1f}%")

    print('\n=== 按操作类型看 QUAD（关键：remove 上只有 C/D 能给源实体）===')
    for op in ('remove', 'replace', 'attribute'):
        line = f'  {op:10s}'
        for a in arms:
            num, den = per_op[a][op]['quad']
            line += f'  {a.split("_")[0]}={num}/{den}'
        print(line)

    if args.pred_out:
        with open(args.pred_out, 'w') as f:
            for pr in preds_out:
                f.write(json.dumps(pr, ensure_ascii=False) + '\n')
        print(f'统一预测: {args.pred_out}（{len(preds_out)} 条）')

    fp = f'{BASE}/results/r21_fusion_{datetime.datetime.now():%Y%m%d_%H%M%S}.json'
    json.dump({'meta': {'n': len(prep), 'wm_attack': args.wm_attack,
                        'wm_recoverable': sum(1 for p in prep if p['wm_ok']),
                        'judge': cfg['qw_model'], 'delta': DELTA, 'ring': RING,
                        'ts': datetime.datetime.now().isoformat()},
               'summary': summary,
               'by_op': {a: {op: {k: v for k, v in per_op[a][op].items()} for op in per_op[a]}
                         for a in arms},
               'details': details}, open(fp, 'w'), ensure_ascii=False, indent=1)
    print(f'\n结果: {fp}')


if __name__ == '__main__':
    main()
