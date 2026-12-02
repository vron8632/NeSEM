import os
#!/usr/bin/env python3
"""r24 — OmniGuard / WAM 适配器：把两个主动水印方法的定位输出转成统一预测格式。

为什么这两个一定要有：
  - **OmniGuard (CVPR'25)** 是 EditGuard 的官方升级版，评审人必问"为什么不用更新的"；
  - **WAM (Watermark Anything)** 把水印表述为分割任务，是"局部水印"路线的代表作。
  两者都只输出**定位掩膜**、无操作类型/源/目标 → 正好用来证明"定位再强也给不出语义"。

OmniGuard 调用链（官方 demo.py，前作已下载权重 checkpoint-175.pth）：
  嵌入: EditGuard_Hide(net, cover)         # cover + 2D 定位水印模板 bluesky_white2.png
  编辑: steg 的 bbox 区域 ← att 图（模拟真实篡改）
  定位: EditGuard_Reveal(net, steg_edit)   # 重建定位水印 → 残差 + MaskExtractor → mask

用法:
  python r24_baselines2.py --method omniguard --n 50 --gt v2 --out ../results/pred_omniguard.jsonl
  python r24_baselines2.py --method wam --n 50 --gt v2 --out ../results/pred_wam.jsonl
"""
import sys, os, json, argparse, datetime, traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cv2
import torch
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OMNIGUARD = os.environ.get('DUETGUARD_ROOT', '')
WAM_DIR = f'{BASE}/third_party/wam'
MASK_DIR = f'{BASE}/results/pred_masks'


def load_rows(gt, n):
    if gt == 'v2':
        d, pats = f'{BASE}/data/stab_v2', ['clean', 'v2', 'v2c', 'v2d', 'v2e', 'v2f']
        imgroot = f'{BASE}/data/stab_v2/images'
    else:
        d, pats = f'{BASE}/data/stab_v3', ['replace', 'attribute']
        imgroot = f'{BASE}/data/stab_v3/images'
    rows = []
    seen = set()
    for sl in pats:
        for fp in [f'{d}/meta_{sl}.jsonl', f'{d}/meta_v3_{sl}.jsonl']:
            if not os.path.isfile(fp):
                continue
            for line in open(fp):
                r = json.loads(line)
                if r['id'] in seen:
                    continue
                seen.add(r['id'])
                r['_imgroot'] = imgroot
                rows.append(r)
    return rows[:n]


# ---------------------------------------------------------------- OmniGuard
def run_omniguard(rows, args):
    """用官方 demo.py 的 Hide/Reveal 批量产生掩膜。"""
    cwd0 = os.getcwd()
    os.chdir(OMNIGUARD)
    sys.path.insert(0, OMNIGUARD)
    # torch>=2.6 的 weights_only 默认 True 会让老 checkpoint 加载失败（TruFor 同款坑）
    _orig_load = torch.load
    torch.load = lambda *a, **k: _orig_load(*a, **{**k, 'weights_only': False})
    # 官方代码把中间图硬编码写到作者机器路径 /data03/zxy/...，改到可写目录
    import config as _c0
    os.makedirs('/tmp/omniguard_demo', exist_ok=True)
    _c0.IMAGE_PATH_demo = '/tmp/omniguard_demo/'
    try:
        import demo   # 顶层会加载 net + MaskExtractor(checkpoint-175.pth)
        print('  OmniGuard 已加载（demo.py）', flush=True)
    except Exception as e:
        print(f'❌ OmniGuard 导入失败: {repr(e)[:200]}')
        traceback.print_exc()
        os.chdir(cwd0)
        return []
    finally:
        torch.load = _orig_load

    device = demo.device
    # demo.py 只提供 EditGuard_Hide/Reveal，主网需自建（前作 load_model 同款）
    try:
        import config as c_
        from model_invert import Model, init_model
        net = Model()
        init_model(net)
        net = torch.nn.DataParallel(net, device_ids=c_.device_ids).to(device)
        sd = torch.load(os.path.join(OMNIGUARD, c_.MODEL_PATH, c_.suffix), map_location='cpu')
        ck = sd.get('net', sd)
        st = {k: v for k, v in ck.items() if 'tmp_var' not in k and 'bm' not in k}
        # ⚠️ checkpoint 的 key 带 `module.` 前缀（存的是 DataParallel 包装的模型）
        #    ⇒ 必须加载到 DataParallel **外层** net；加载到 net.module 会静默全部 missing（831 个）
        r = net.load_state_dict(st, strict=False)
        print(f'  权重: missing={len(r.missing_keys)} unexpected={len(r.unexpected_keys)}', flush=True)
        if len(r.missing_keys) > 50:
            print('  ⚠️ 大量权重缺失，可能加载层级不对', flush=True)
        net.eval()
        print('  OmniGuard 主网已加载', flush=True)
    except Exception as e:
        print(f'❌ 无法构造 OmniGuard 主网: {repr(e)[:180]}')
        traceback.print_exc()
        os.chdir(cwd0)
        return []

    out_dir = f'{MASK_DIR}/omniguard_{datetime.datetime.now():%Y%m%d_%H%M%S}'
    os.makedirs(out_dir, exist_ok=True)
    preds = []
    for k, r in enumerate(rows):
        sid = r['id']
        o_p = f"{r['_imgroot']}/orig_{sid}.png"
        a_p = f"{r['_imgroot']}/att_{sid}.png"
        if not (os.path.isfile(o_p) and os.path.isfile(a_p)):
            continue
        try:
            o = Image.open(o_p).convert('RGB')
            a = np.array(Image.open(a_p).convert('RGB'))
            # ① 嵌入（demo.EditGuard_Hide 返回 PIL）
            cov = np.asarray(o.convert('RGB'), np.float32) / 255.0
            cov_t = torch.from_numpy(cov).permute(2, 0, 1)[None].to(device)
            steg_pil = demo.EditGuard_Hide(net, cov_t)
            steg = np.array(steg_pil.convert('RGB'))
            # ② 编辑：bbox 区域用 att 覆盖
            H, W = steg.shape[:2]
            x1, y1, x2, y2 = r['bbox']
            a_resized = np.array(Image.fromarray(a).resize((W, H), Image.BICUBIC))
            bx1, by1 = int(x1 * W), int(y1 * H)
            bx2, by2 = int(x2 * W), int(y2 * H)
            edited = steg.copy()
            edited[by1:by2, bx1:bx2] = a_resized[by1:by2, bx1:bx2]
            # ③ 定位（demo.EditGuard_Reveal 接收 tensor）
            ed_t = torch.from_numpy(edited.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
            mask = demo.EditGuard_Reveal(net, ed_t)
            if hasattr(mask, 'detach'):
                m = mask.detach().float().cpu().numpy()
            else:
                m = np.array(mask)
            while m.ndim > 2:
                m = m[0]
            if m.max() <= 1.5:
                m = m * 255.0
            m = (m > 127).astype(np.uint8) * 255
            mp = f'{out_dir}/{sid}.png'
            Image.fromarray(m).save(mp)
            preds.append({'method': 'OmniGuard', 'id': sid, 'mask': mp, 'bbox': None,
                          'operation': None, 'source': None, 'target': None, 'conf': None})
            if (k + 1) % 10 == 0:
                print(f'  [omniguard {k+1}/{len(rows)}]', flush=True)
        except Exception as e:
            print(f'  {sid} ✗ {repr(e)[:110]}', flush=True)
            traceback.print_exc()
            break        # 首次失败直接退出（避免刷屏），便于定位
    os.chdir(cwd0)
    return preds


# ---------------------------------------------------------------- WAM
def run_wam(rows, args):
    """Watermark Anything：detect 输出"水印存在概率"，被编辑区概率下降 ⇒ 差分即篡改区域。"""
    cwd0 = os.getcwd()
    os.chdir(WAM_DIR)
    sys.path.insert(0, WAM_DIR)
    try:
        from notebooks.inference_utils import load_model_from_checkpoint
        params = 'checkpoints/params.json'
        ckpt = 'checkpoints/wam_mit.pth'
        for f in (params, ckpt):
            if not os.path.isfile(f):
                print(f'❌ 缺 {f}')
                os.chdir(cwd0)
                return []
        model = load_model_from_checkpoint(params, ckpt).to('cuda').eval()
        print('  WAM 已加载（官方 load_model_from_checkpoint）', flush=True)
    except Exception as e:
        print(f'❌ WAM 加载失败: {repr(e)[:200]}')
        traceback.print_exc()
        os.chdir(cwd0)
        return []

    out_dir = f'{MASK_DIR}/wam_{datetime.datetime.now():%Y%m%d_%H%M%S}'
    os.makedirs(out_dir, exist_ok=True)
    preds = []
    nb = 32
    for k, r in enumerate(rows):
        sid = r['id']
        o_p = f"{r['_imgroot']}/orig_{sid}.png"
        a_p = f"{r['_imgroot']}/att_{sid}.png"
        if not (os.path.isfile(o_p) and os.path.isfile(a_p)):
            continue
        try:
            o = np.array(Image.open(o_p).convert('RGB').resize((256, 256), Image.LANCZOS)).astype(np.float32) / 255.
            ot = torch.from_numpy(o).permute(2, 0, 1)[None].cuda() * 2 - 1     # WAM 输入 [-1,1]
            msg = torch.randint(0, 2, (1, nb)).float().cuda()
            with torch.no_grad():
                out = model.embed(ot, msg)
                wm = out['imgs_w'] if isinstance(out, dict) else out[0]
                # 基线：未编辑水印图的检测概率
                base = model.detect(wm)
                prob_base = (base['preds'] if isinstance(base, dict) else base)[0, 0].detach().float()
                wm_np = ((wm[0].permute(1, 2, 0).detach().cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
                # 编辑：bbox 区域贴 att
                H, W = wm_np.shape[:2]
                x1, y1, x2, y2 = r['bbox']
                a_s = np.array(Image.open(a_p).convert('RGB').resize((W, H), Image.BICUBIC))
                bx1, by1, bx2, by2 = int(x1*W), int(y1*H), int(x2*W), int(y2*H)
                edited = wm_np.copy()
                edited[by1:by2, bx1:bx2] = a_s[by1:by2, bx1:bx2]
                et = torch.from_numpy(edited.astype(np.float32)/255.).permute(2, 0, 1)[None].cuda() * 2 - 1
                det = model.detect(et)
                prob_ed = (det['preds'] if isinstance(det, dict) else det)[0, 0].detach().float()
            # 篡改区 = 水印概率相对基线的下降（差值 > 0.15）
            drop = (prob_base - prob_ed).cpu().numpy()
            drop = cv2.resize(drop, (W, H), interpolation=cv2.INTER_LINEAR) if drop.shape != (H, W) else drop
            mask = (drop > 0.15).astype(np.uint8) * 255
            mp = f'{out_dir}/{sid}.png'
            Image.fromarray(mask).save(mp)
            np.savez_compressed(f'{out_dir}/{sid}.npz', drop=drop.astype(np.float32))
            preds.append({'method': 'WAM', 'id': sid, 'mask': mp, 'bbox': None,
                          'operation': None, 'source': None, 'target': None,
                          'conf': float(np.abs(drop).max())})
            if (k + 1) % 10 == 0:
                print(f'  [wam {k+1}/{len(rows)}] 前景={mask.mean()/255*100:.1f}%', flush=True)
        except Exception as e:
            print(f'  {sid} ✗ {repr(e)[:130]}', flush=True)
            traceback.print_exc()
            break
    os.chdir(cwd0)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['omniguard', 'wam'])
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--gt', default='v2', choices=['v2', 'v3'])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    rows = load_rows(args.gt, args.n)
    print(f'r24 {args.method}: n={len(rows)} gt={args.gt}', flush=True)
    t0 = datetime.datetime.now()
    preds = run_omniguard(rows, args) if args.method == 'omniguard' else run_wam(rows, args)

    with open(args.out, 'w') as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    dur = (datetime.datetime.now() - t0).total_seconds()
    print(f'\n{"✅" if preds else "❌"} {args.method}: {len(preds)} 条 → {args.out} '
          f'({dur:.0f}s, {dur/max(len(preds),1):.1f}s/条)')


if __name__ == '__main__':
    main()
