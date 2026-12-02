import os
#!/usr/bin/env python3
"""r12 — STAB-v2 数据集构建：target-prompt 执行 + best-of-N 采样 + 视觉筛选。

背景：
  r9a 测得现有数据集 replace 指令→目标类命中 4.9%（根因：前作 inpaint 丢弃 target 语义）。
  r10 证明 target 进 prompt 后单次生成可救回一部分。
  r11 三引擎横评（n=30，同一样本/同一视觉核验）：sd15@512 **43.3%** > sdxl@768 33.3% > ip2p@512 30.0%
       （ip2p 有 43.3% "原物残留"——经常不执行编辑）。
  但 43% 仍低于可用门槛（60%）。本脚本用 **best-of-N + 视觉筛选**把它推到门槛以上：
       单次 p=0.43，N=4 时至少一次命中 = 1-(1-p)^4 ≈ 89%
  这正是数据集构建流程本身（不通过就重采样，通过才收录），产出的是"语义忠实子集"。

判定（视觉核验，qwen3-vl-plus，三栏拼图）：
  replace: 编辑后框内类别 == 指令目标类别                    -> 收录
  remove : 框内变背景 或 框内已不是原物体类别                -> 收录

输出：
  data/stab_v2/images/{orig,att,mask}_{id}.png   （512×512，orig 由 256 upscale）
  data/stab_v2/meta.jsonl                        每行一条三元组 GT + 生成参数 + 尝试次数
  results/r12_build_<ts>.json                    产出率 / 尝试次数分布 / 按类别与面积分层

用法：
  HF_HOME=... apjf-python r12_build_stab.py --n 30 --max-try 4        # 验证
  HF_HOME=... apjf-python r12_build_stab.py --n 300 --max-try 4       # 小规模构建
"""
import sys, os, json, time, argparse, datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cv2
from PIL import Image

import stab_lexicon as L
import stab_annotate as A
from r11_engine_bench import mask_from_bbox, make_prompts, local_snap, NEGATIVE
from r13_audit_stab import audit_pair

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AS = A.AS
GT_JSONL = f'{BASE}/data/annotations/stab_gt_v1.jsonl'
OUT_DIR = f'{BASE}/data/stab_v2'
SIZE = 512


def pick(n, gt, ops=('replace', 'remove', 'attribute')):
    """按面积分桶 + 操作类型尽量均衡地取样。"""
    buckets = {}
    for sid, g in gt.items():
        if g.get('dirty'):
            continue
        t = g.get('text') or {}
        if t.get('op') not in ops:
            continue
        if t.get('class_id') is None:
            # 文本 MLLM 判 other -> 回落规则映射（否则白丢 ~8% 样本）
            r0 = g.get('rule') or {}
            if r0.get('class_id') is None:
                continue
            t = dict(t)
            t['class_id'] = r0['class_id']
            t.setdefault('head', r0.get('src'))
            t.setdefault('class', r0.get('class'))
        a = g.get('area', 0.0)
        b = (t.get('op'), 0 if a < 0.1 else 1 if a < 0.3 else 2 if a < 0.6 else 3)
        buckets.setdefault(b, []).append(g)
    keys = sorted(buckets)
    out, i = [], 0
    while len(out) < n and any(buckets[k] for k in keys):
        k = keys[i % len(keys)]
        if buckets[k]:
            out.append(buckets[k].pop(0))
        i += 1
    return out


def _sim(a, b):
    return SequenceMatcher(None, str(a or ''), str(b or '')).ratio()


def judge(op, tgt_cls, src_cls, v):
    """视觉核验判定 -> (通过?, 原因)。

    类别映射会漏（"客机"映射不到 airplane），所以 remove 额外用**描述字符串相似度**
    兜底判断"原物是否还在"，避免把"只改了个形态"误判成删除成功。
    """
    if not v:
        return False, 'no_vision'
    now = v.get('now_in_box')
    orig = v.get('orig_in_box')
    now_cls = L.class_id(now)
    orig_cls = L.class_id(orig)
    bg = bool(v.get('background_like'))
    if v.get('edit_happened') is False:
        return False, 'no_change'
    if op == 'replace':
        if tgt_cls is not None and now_cls == tgt_cls:
            return True, 'target_hit'
        if bg:
            return False, 'collapsed_to_bg'
        if (now_cls is not None and now_cls == src_cls) or _sim(orig, now) > 0.7:
            return False, 'source_kept'
        return False, 'wrong_object'
    if op == 'attribute':
        # 属性修改: 物体必须还是同类别, 但描述(颜色/材质)确实变了
        if bg:
            return False, 'collapsed_to_bg'
        same_obj = ((now_cls is not None and src_cls is not None and now_cls == src_cls)
                    or _sim(orig, now) > 0.5)
        if not same_obj:
            return False, 'wrong_object'
        if _sim(orig, now) < 0.85:
            return True, 'attr_changed'
        return False, 'attr_no_change'
    # remove：原物必须真的不在了
    if bg:
        return True, 'removed_to_bg'
    if _sim(orig, now) > 0.55:
        return False, 'source_kept'
    if now_cls is not None and orig_cls is not None and now_cls == orig_cls:
        return False, 'source_kept'
    if now_cls is not None and src_cls is not None and now_cls != src_cls:
        return True, 'removed_replaced'
    if now_cls is None and now:
        return True, 'removed_other'
    return False, 'unclear'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100000, help='最多取多少条（默认全量）')
    ap.add_argument('--max-try', type=int, default=6)
    ap.add_argument('--no-audit', action='store_true', help='跳过内嵌二审（调试用）')
    ap.add_argument('--batch-gen', type=int, default=4,
                    help='GPU 一次生成几张（吞吐加速；显存不足时降为 1-2）')
    ap.add_argument('--vis-workers', type=int, default=6,
                    help='视觉核验并发数（合并调用后每样本只需 1 次）')
    ap.add_argument('--resume-from', default='',
                    help='已有 jsonl：跳过其中已收录的 id（断点续跑）')
    ap.add_argument('--append', action='store_true', help='输出追加而非覆盖')
    ap.add_argument('--instr-jsonl', default='',
                    help='逗号分隔的新指令文件（r14 产出）；替代 gt+meta 输入源')
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()

    A.load_env()
    cfg = {'ds_key': os.environ.get('DEEPSEEK_API_KEY', ''),
           'ds_url': os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com'),
           'ds_model': os.environ.get('DEEPSEEK_MODEL', 'deepseek-v4-flash'),
           'qw_key': os.environ.get('QWEN_API_KEY', ''),
           'qw_url': os.environ.get('QWEN_BASE_URL', ''),
           'qw_model': os.environ.get('QWEN_MODEL', 'qwen3-vl-plus')}
    import torch
    from diffusers import StableDiffusionInpaintPipeline

    if args.instr_jsonl:
        rows = []
        for fp in [x for x in args.instr_jsonl.split(',') if x]:
            for line in open(fp):
                rec = json.loads(line)
                plan = rec.get('plan') or {}
                op = plan.get('operation')
                if op not in ('replace', 'remove', 'attribute'):
                    continue
                cls = L.class_id(plan.get('source_entity'))
                if cls is None:
                    continue
                tgt_cls = L.class_id(plan.get('target_entity')) if plan.get('target_entity') else None
                if op == 'replace' and tgt_cls is None:
                    continue
                x1, y1, x2, y2 = rec['bbox']
                g = {'id': rec['id'], 'dirty': None, 'area': (x2-x1)*(y2-y1),
                     'text': {'op': op, 'class_id': cls, 'class': L.VOCAB[cls][0],
                              'head': plan.get('source_entity'),
                              'tgt': plan.get('target_entity'),
                              'tgt_class_id': tgt_cls}}
                smp = {'id': rec['id'], 'instruction': rec['instruction'],
                       'bbox': rec['bbox'], 'source': rec.get('source')}
                rows.append((smp, g))
        if args.n and args.n < len(rows):
            rows = rows[:args.n]
        print(f'新指令输入: {len(rows)} 条（{args.instr_jsonl}）', flush=True)
    else:
        gt = {}
        for line in open(GT_JSONL):
            r = json.loads(line)
            gt[r['id']] = r
        rows = [(None, g) for g in pick(args.n, gt)]
    done_ids = set()
    if args.resume_from and os.path.isfile(args.resume_from):
        done_ids = {json.loads(l)['id'] for l in open(args.resume_from)}
        rows = [r for r in rows
                if (r[1] if isinstance(r, tuple) else r)['id'] not in done_ids]
        print(f'断点续跑: 已收录 {len(done_ids)} 条，本轮待构建 {len(rows)} 条', flush=True)
    prompts = make_prompts([{'id': smp['id'], 'text': g['text']} for smp, g in rows], cfg)

    meta_all = json.load(open(f'{AS}/meta.json'))
    S = {s['id']: s for s in (meta_all['samples'] if isinstance(meta_all, dict) else meta_all)}
    os.makedirs(f'{OUT_DIR}/images', exist_ok=True)

    print(f'[SD] 加载双引擎 sd15 + ip2p（交替采样）...', flush=True)
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        'runwayml/stable-diffusion-inpainting', torch_dtype=torch.float16,
        safety_checker=None, requires_safety_checker=False, local_files_only=True).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    pipe2 = None
    try:
        from diffusers import StableDiffusionInstructPix2PixPipeline
        pipe2 = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            local_snap('timbrooks/instruct-pix2pix'), torch_dtype=torch.float16,
            safety_checker=None, requires_safety_checker=False, local_files_only=True).to('cuda')
        pipe2.set_progress_bar_config(disable=True)
        print('[SD] ip2p 就绪', flush=True)
    except Exception as e:
        print(f'[SD] ip2p 加载失败，退回单引擎: {repr(e)[:120]}', flush=True)

    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    tag = f'_{args.tag}' if args.tag else ''
    meta_fp = f'{OUT_DIR}/meta{tag}.jsonl'
    mf = open(meta_fp, 'a' if args.append else 'w')
    # 视觉核验线程池（生成串行、核验与下一张生成重叠）
    pool = ThreadPoolExecutor(max_workers=4)

    stats = {'n_target': len(rows) + len(done_ids), 'n_done_prev': len(done_ids), 'n_ok': 0, 'attempts': [], 'reasons': {},
             'by_op': {}, 'by_area': {}, 'sec': 0.0}
    t_start = time.time()
    B = max(1, args.batch_gen)

    def load_orig(sid, s):
        """按三种来源找原图（attackset / v2a same / COCO 新图）。"""
        cand = [f'{AS}/images/orig_{sid}.png']
        src_name = s.get('source') or ''
        if src_name.startswith('orig_'):
            cand.append(f'{AS}/images/{src_name}')
        else:
            cand.append(os.path.join(
                os.environ.get('EXT_ROOT', ''),
                src_name))
            cand.append(os.path.join(
                os.environ.get('DUETGUARD_ROOT', ''),
                src_name))
        for cp in cand:
            if os.path.isfile(cp):
                return np.array(Image.open(cp).convert('RGB'))
        return None

    def save_rec(c, v, why, tries):
        sid, o, ed, m, g, s_in = c['sid'], c['o'], c['ed'], c['m'], c['g'], c['s_in']
        op, tgt_cls, src_cls = c['op'], c['tgt_cls'], c['src_cls']
        t = g['text']
        Image.fromarray(o).save(f'{OUT_DIR}/images/orig_{sid}.png')
        Image.fromarray(ed).save(f'{OUT_DIR}/images/att_{sid}.png')
        Image.fromarray(m).save(f'{OUT_DIR}/images/mask_{sid}.png')
        rec = {'id': sid, 'source_file': (g.get('source_file') or (s_in or {}).get('source')),
               'size': SIZE, 'bbox': c['bbox'], 'area': g.get('area'),
               'operation': op,
               'source_class': L.VOCAB[src_cls][0] if src_cls is not None else None,
               'source_class_id': src_cls,
               'source_phrase': t.get('head') or t.get('src'),
               'target_class': L.VOCAB[tgt_cls][0] if tgt_cls is not None else None,
               'target_class_id': tgt_cls,
               'target_phrase': t.get('tgt'),
               'color_id': L.dominant_color_id(o, c['bbox']),
               'phrase_id': L.phrase_id(t.get('head') or t.get('src') or ''),
               'prompt': c['prompt'],
               'attempts': tries, 'pass_reason': why,
               'audit_note': v.get('note'),
               'audit': {'pass': True, 'note': v.get('note'), 'q1': v.get('q1'), 'q2': v.get('q2')},
               'generator': f'sd15/ip2p@512+target_prompt+best_of_N(batch={B})',
               'vision_orig': v.get('orig_in_box'), 'vision_now': v.get('now_in_box'),
               'instruction_orig': g.get('instruction')}
        mf.write(json.dumps(rec, ensure_ascii=False) + '\n')
        mf.flush()
        stats['n_ok'] += 1
        stats['attempts'].append(tries)
        stats['by_op'].setdefault(op, [0, 0])
        stats['by_op'][op][0] += 1
        return rec

    # ---- attempt 轮次循环：每轮对全部 pending 样本批量生成 -> 并发核验 -> 判定 ----
    pending = list(rows)
    tries_of = {}
    for attempt in range(args.max_try):
        if not pending:
            break
        # (a) 组装本轮输入（每样本只读一次图）
        prep = []
        for (s_in, g) in pending:
            sid = g['id']
            s = s_in if s_in is not None else S[sid]
            t = g['text']
            op = t['op']
            o256 = load_orig(sid, s)
            if o256 is None:
                stats['reasons']['missing_orig'] = stats['reasons'].get('missing_orig', 0) + 1
                continue
            o = np.array(Image.fromarray(o256).resize((SIZE, SIZE), Image.LANCZOS))
            prep.append({'sid': sid, 's_in': s_in, 'g': g, 'op': op,
                         'tgt_cls': int(t['tgt_class_id']) if t.get('tgt_class_id') is not None else None,
                         'src_cls': int(t['class_id']) if t.get('class_id') is not None else None,
                         'o': o, 'm': mask_from_bbox(SIZE, SIZE, s['bbox']),
                         'bbox': s['bbox'], 'prompt': prompts[sid],
                         'sp': t.get('head') or t.get('src') or '原物体',
                         'tp': t.get('tgt') or t.get('target_class') or '目标物体',
                         'ed': None, 'v': None})
        if not prep:
            break
        # (b) GPU 批量生成
        use_p2 = (attempt % 2 == 1) and pipe2 is not None
        n_batch_total = (len(prep) + B - 1) // B
        n_batch_done = 0
        for i in range(0, len(prep), B):
            chunk = prep[i:i + B]
            gens = [torch.Generator(device='cuda').manual_seed(1000 * attempt + int(c['sid']))
                    for c in chunk]
            imgs = [Image.fromarray(c['o']) for c in chunk]
            try:
                if use_p2:
                    outs = pipe2(prompt=[c['prompt'] for c in chunk], image=imgs,
                                 num_inference_steps=args.steps, image_guidance_scale=1.5,
                                 guidance_scale=7.0, generator=gens).images
                else:
                    outs = pipe(prompt=[c['prompt'] for c in chunk],
                                negative_prompt=[NEGATIVE] * len(chunk), image=imgs,
                                mask_image=[Image.fromarray(c['m']) for c in chunk],
                                height=SIZE, width=SIZE, num_inference_steps=args.steps,
                                guidance_scale=7.5, generator=gens).images
            except Exception as e:                     # 显存不足时降批次重试
                if len(chunk) > 1:
                    B = max(1, len(chunk) // 2)
                    print(f'  ! 批次生成失败({repr(e)[:60]}) -> batch 降为 {B}', flush=True)
                    for j in range(0, len(chunk), B):
                        sub = chunk[j:j + B]
                        gs = [torch.Generator(device='cuda').manual_seed(1000 * attempt + int(c['sid']))
                              for c in sub]
                        im2 = [Image.fromarray(c['o']) for c in sub]
                        if use_p2:
                            o2 = pipe2(prompt=[c['prompt'] for c in sub], image=im2,
                                       num_inference_steps=args.steps, image_guidance_scale=1.5,
                                       guidance_scale=7.0, generator=gs).images
                        else:
                            o2 = pipe(prompt=[c['prompt'] for c in sub],
                                      negative_prompt=[NEGATIVE] * len(sub), image=im2,
                                      mask_image=[Image.fromarray(c['m']) for c in sub],
                                      height=SIZE, width=SIZE, num_inference_steps=args.steps,
                                      guidance_scale=7.5, generator=gs).images
                        for c, out in zip(sub, o2):
                            c['ed'] = np.where(np.stack([c['m'] > 0] * 3, -1),
                                               np.array(out.convert('RGB')), c['o']).astype(np.uint8)
                    continue
                raise
            for c, out in zip(chunk, outs):
                c['ed'] = np.where(np.stack([c['m'] > 0] * 3, -1),
                                   np.array(out.convert('RGB')), c['o']).astype(np.uint8)
            n_batch_done = n_batch_done + 1
            if n_batch_done % 20 == 0 or n_batch_done == n_batch_total:
                print(f'    生成 {n_batch_done}/{n_batch_total} 批 ({(time.time()-t_start):.0f}s)', flush=True)
        # (c) 并发"核验+二审"（合并为一次 API 调用）
        with ThreadPoolExecutor(max_workers=args.vis_workers) as ex:
            futs = {ex.submit(A.check_pair, c['o'], c['ed'], c['bbox'], cfg,
                              c['sp'], c['tp'], c['op'], f"{c['sid']}_a{attempt}"): c
                    for c in prep}
            for f in as_completed(futs):
                c = futs[f]
                try:
                    c['v'] = f.result()
                except Exception as e:
                    c['v'] = {}
                    print(f'  ! check 失败 {c["sid"]}: {repr(e)[:60]}', flush=True)
        # (d) 判定（judge + 内嵌二审断言）
        nxt = []
        n_pass = 0
        for c in prep:
            sid = c['sid']
            tries_of[sid] = tries_of.get(sid, 0) + 1
            v = c['v'] or {}
            ok, why = judge(c['op'], c['tgt_cls'], c['src_cls'], v)
            stats['reasons'][why] = stats['reasons'].get(why, 0) + 1
            if not ok:
                nxt.append((c['s_in'], c['g']))
                continue
            if not args.no_audit:
                if v.get('q1') is False:               # bbox 错位：重试无用
                    stats['reasons']['bbox_mismatch'] = stats['reasons'].get('bbox_mismatch', 0) + 1
                    continue
                reject = ((c['op'] in ('replace', 'attribute') and v.get('q2') is False)
                          or (c['op'] == 'remove' and v.get('q2') is True))
                if reject:
                    stats['reasons']['audit_reject'] = stats['reasons'].get('audit_reject', 0) + 1
                    nxt.append((c['s_in'], c['g']))
                    continue
            rec = save_rec(c, v, why, tries_of[sid])
            n_pass += 1
            print(f"  [{stats['n_ok']}/{stats['n_target']}] {sid} {c['op']:8s} ✓ "
                  f"try={tries_of[sid]} {str(c['sp'])[:10]:10s} -> {str(v.get('now_in_box'))[:12]:12s} "
                  f"({(time.time()-t_start)/stats['n_ok']:.1f}s/收录)", flush=True)
        pending = nxt
        print(f'  轮 {attempt + 1}/{args.max_try} ({"ip2p" if use_p2 else "sd15"}): '
              f'通过 {n_pass}，待续 {len(pending)}，已收录 {stats["n_ok"]}，'
              f'{(time.time()-t_start):.0f}s', flush=True)
    pool.shutdown()
    mf.close()
    stats['sec'] = time.time() - t_start
    if stats['n_ok']:
        print(f'\n=== r12 产出（{meta_fp}）===')
        print(f'  收录 {stats["n_ok"]}/{stats["n_target"]} = '
              f'{stats["n_ok"]/stats["n_target"]*100:.1f}%   '
              f'平均尝试 {np.mean(stats["attempts"]):.2f} 次   耗时 {stats["sec"]:.0f}s')
        print(f'  通过原因: {stats["reasons"]}')
    else:
        print('\n❌ 全部未通过，需调整执行器/prompt')

    fp = f'{BASE}/results/r12_build_{ts}.json'
    json.dump({'meta': {'n': len(rows), 'max_try': args.max_try, 'steps': args.steps,
                        'engine': 'sd15@512', 'size': SIZE,
                        'ts': datetime.datetime.now().isoformat(),
                        'meta_jsonl': meta_fp},
               'summary': stats}, open(fp, 'w'), ensure_ascii=False, indent=1)
    print(f'结果: {fp}')


if __name__ == '__main__':
    main()
