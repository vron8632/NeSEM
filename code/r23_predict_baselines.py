import os
#!/usr/bin/env python3
"""r23 — 各 baseline 的统一预测适配器（输出 eval_harness 的标准格式）。

设计要点（ICME 公平对比）：
  1. **所有方法共用同一个 MLLM 后端**（`--judge`/`--mllm` 指向同一模型），
     增益只能来自水印，不能来自模型差距。
  2. 纯定位方法（TruFor / EditGuard / OmniGuard）默认只输出掩膜；
     加 `--with-mllm` 后会**补上同一个 MLLM 的语义读取**（op/源/目标），
     这样对比才公平——否则评审人会说"你故意让 baseline 只会定位"。
  3. 已知原理性差异：即使补上 MLLM，定位类方法在 **remove** 上
     也拿不到源实体（物体已从图像消失），这正是我们的方法空间。

方法：
  mllm       MLLM 直接归因（无位置先验，下界）
  trufor     TruFor (CVPR'23) 被动定位 → mask
  editguard  EditGuard (CVPR'24) 主动水印定位 → mask
  omniguard  OmniGuard (CVPR'25) 主动水印定位 → mask

用法:
  python r23_predict_baselines.py --method mllm --n 200 --out pred_mllm.jsonl
  python r23_predict_baselines.py --method editguard --n 200 --with-mllm --out pred_eg.jsonl
  python r23_predict_baselines.py --method trufor --n 200 --trufor-weights <path>
"""
import sys, os, json, argparse, subprocess, datetime, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw

import stab_lexicon as L
import stab_annotate as A

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRUFOR = f'{BASE}/third_party/TruFor'
EG = os.environ.get('DUETGUARD_ROOT', '')
OG = os.environ.get('DUETGUARD_ROOT', '')
SIZE = 512


# ------------------------------------------------------------------ 通用
def load_rows(gt, n):
    if gt == 'v2':
        d = f'{BASE}/data/stab_v2'
        pats = ['clean', 'v2', 'v2c', 'v2d', 'v2e', 'v2f']
    else:
        d = f'{BASE}/data/stab_v3'
        pats = ['replace', 'attribute']
    rows = []
    for sl in pats:
        for fp in [f'{d}/meta_{sl}.jsonl', f'{d}/meta_v3_{sl}.jsonl']:
            if not os.path.isfile(fp):
                continue
            for line in open(fp):
                rows.append(json.loads(line))
    return rows[:n]


def img_paths(gt, sid):
    d = 'stab_v3' if gt == 'v3' else 'stab_v2'
    return (f'{BASE}/data/{d}/images/orig_{sid}.png',
            f'{BASE}/data/{d}/images/att_{sid}.png')


def mllm_cfg(which):
    A.load_env()
    if which == 'local':
        return {'qw_url': 'http://127.0.0.1:8080/v1', 'qw_key': 'local', 'qw_model': 'local'}
    return {'qw_url': os.environ.get('VIS_BASE_URL'), 'qw_key': os.environ.get('VIS_API_KEY'),
            'qw_model': os.environ.get('VIS_MODEL')}


ATTR_SYS = """你是图像篡改取证专家。给你一张可能被 AI 编辑过的图像；如画了红框，那是待检验区域。
只依据图像内容回答，不要臆测。

输出严格 JSON：
{"now_in_box": "红框内现在的物体中文短语；若是地面/墙面/背景填 'background'",
 "operation": "replace" | "remove" | "attribute" | "none",
 "source_guess": "你推测编辑前该区域的物体（看不出就填 'unknown'）",
 "target_guess": "编辑后的物体（operation=remove 时填 null）"}
只输出 JSON。"""


def mllm_read(img_arr, bbox, cfg, with_box=True, raw_only=False):
    p = Image.fromarray(img_arr).convert('RGB')
    if with_box and bbox:
        d = ImageDraw.Draw(p)
        W, H = p.size
        x1, y1, x2, y2 = [int(v * (W if i % 2 == 0 else H)) for i, v in enumerate(bbox)]
        d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=max(3, W // 160))
    if max(p.size) > 768:
        sc = 768 / max(p.size)
        p = p.resize((int(p.width * sc), int(p.height * sc)), Image.LANCZOS)
    out = A.chat(cfg['qw_url'], cfg['qw_key'], cfg['qw_model'],
                 [{'role': 'system', 'content': ATTR_SYS},
                  {'role': 'user', 'content': [
                      {'type': 'text', 'text': '这张图被编辑了什么？'},
                      {'type': 'image_url', 'image_url': {'url': A.to_data_url(p)}}]}],
                 max_tokens=1500, timeout=120)
    v = A.extract_json(out) or {}
    return v


# ------------------------------------------------------------------ mllm
def run_mllm(rows, args, cfg):
    preds = []
    for k, r in enumerate(rows):
        sid = r['id']
        op, att = img_paths(args.gt, sid)
        if not os.path.isfile(att):
            continue
        a = np.array(Image.open(att).convert('RGB'))
        v = mllm_read(a, None, cfg, with_box=False)      # 无位置先验：盲归因
        preds.append({'method': 'MLLM_only', 'id': sid, 'mask': None, 'bbox': None,
                      'operation': v.get('operation'), 'source': v.get('source_guess'),
                      'target': v.get('target_guess'), 'conf': None})
        if (k + 1) % 20 == 0:
            print(f'  [mllm {k+1}/{len(rows)}]', flush=True)
    return preds



# ------------------------------------------------------------------ basicsr 最小 shim
def _install_basicsr_shim():
    """EditGuard 只需 basicsr.archs.arch_util 的 flow_warp / ResidualBlockNoBN。

    不装 basicsr 包（会拉旧版本依赖、与 torch 2.8 冲突），改用等价实现注入。
    """
    try:
        import basicsr  # noqa: F401
        return
    except ImportError:
        pass
    import types
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def flow_warp(x, flow, interp_mode='bilinear', padding_mode='zeros', align_corners=True):
        if x.size()[-2:] == flow.size()[1:3]:
            _, _, h, w = x.size()
            grid_y, grid_x = torch.meshgrid(
                torch.arange(0, h).type_as(flow), torch.arange(0, w).type_as(flow), indexing='ij')
            grid = torch.stack((grid_x, grid_y), 2).float()
            grid_flow = grid + flow
            grid_flow_x = 2.0 * grid_flow[:, :, :, 0] / max(w - 1, 1) - 1.0
            grid_flow_y = 2.0 * grid_flow[:, :, :, 1] / max(h - 1, 1) - 1.0
            grid_flow = torch.stack((grid_flow_x, grid_flow_y), dim=3)
            output = F.grid_sample(x, grid_flow, mode=interp_mode, padding_mode=padding_mode,
                                   align_corners=align_corners)
        else:
            _, _, h, w = x.size()
            flow = F.interpolate(flow, size=(h, w), mode='bilinear', align_corners=align_corners) * 1.0
            grid_y, grid_x = torch.meshgrid(
                torch.arange(0, h).type_as(flow), torch.arange(0, w).type_as(flow), indexing='ij')
            grid = torch.stack((grid_x, grid_y), 2).float()
            grid_flow = grid + flow
            grid_flow_x = 2.0 * grid_flow[:, :, :, 0] / max(w - 1, 1) - 1.0
            grid_flow_y = 2.0 * grid_flow[:, :, :, 1] / max(h - 1, 1) - 1.0
            grid_flow = torch.stack((grid_flow_x, grid_flow_y), dim=3)
            output = F.grid_sample(x, grid_flow, mode=interp_mode, padding_mode=padding_mode,
                                   align_corners=align_corners)
        return output

    class ResidualBlockNoBN(nn.Module):
        def __init__(self, mid_channels=64, res_scale=1.0):
            super().__init__()
            self.res_scale = res_scale
            self.conv1 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
            self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
            self.relu = nn.ReLU(inplace=True)
            if res_scale == 1.0:
                self._init_default_initializer()

        def _init_default_initializer(self):
            for m in (self.conv1, self.conv2):
                nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        def forward(self, x):
            identity = x
            out = self.conv1(x)
            out = self.relu(out)
            out = self.conv2(out)
            out = out * self.res_scale + identity
            return out

    bs = types.ModuleType('basicsr')
    archs = types.ModuleType('basicsr.archs')
    arch_util = types.ModuleType('basicsr.archs.arch_util')
    arch_util.flow_warp = flow_warp
    arch_util.ResidualBlockNoBN = ResidualBlockNoBN
    archs.arch_util = arch_util
    bs.archs = archs
    sys.modules['basicsr'] = bs
    sys.modules['basicsr.archs'] = archs
    sys.modules['basicsr.archs.arch_util'] = arch_util
    print('  [shim] 已注入 basicsr.archs.arch_util (flow_warp / ResidualBlockNoBN)', flush=True)


# ------------------------------------------------------------------ TruFor
TRUFOR_WEIGHT_HINT = """TruFor 主权重缺失。下载方式（官方）：
  cd third_party/TruFor/TruFor_train_test
  wget https://github.com/grip-unina/TruFor/releases/download/v1.0/trufor.pth.tar -P pretrained_models/
或从 https://www.grip.unina.it/download/prog/TruFor/ 申请。"""


def run_trufor(rows, args, cfg):
    """TruFor 官方 CLI：一次跑一个文件夹，输出 .npz（含 pred 概率图）。"""
    w = args.trufor_weights
    if not w:
        for cand in (f'{TRUFOR}/TruFor_train_test/pretrained_models/trufor.pth.tar',
                     f'{TRUFOR}/TruFor_train_test/pretrained_models/weights/trufor.pth.tar'):
            if os.path.isfile(cand):
                w = cand
                break
        w = w or f'{TRUFOR}/TruFor_train_test/pretrained_models/weights/trufor.pth.tar'
    if not os.path.isfile(w):
        print('❌ ' + TRUFOR_WEIGHT_HINT)
        return []
    work = f'{BASE}/results/pred_masks/trufor_{datetime.datetime.now():%Y%m%d_%H%M%S}'
    os.makedirs(work, exist_ok=True)
    in_dir, out_dir = os.path.join(work, 'in'), os.path.join(work, 'out')
    os.makedirs(in_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    idmap = {}
    for r in rows:
        sid = r['id']
        _, att = img_paths(args.gt, sid)
        if not os.path.isfile(att):
            continue
        dst = os.path.join(in_dir, f'{sid}.png')
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(att), dst)
        idmap[f'{sid}.png'] = sid
    if not idmap:
        print('❌ 没有可用图')
        return []
    print(f'  TruFor 批量推理 {len(idmap)} 张…', flush=True)
    cmd = [sys.executable, 'test.py', '-in', in_dir, '-out', out_dir,
           '-exp', 'trufor_ph3', 'TEST.MODEL_FILE', w]
    try:
        p = subprocess.run(cmd, cwd=f'{TRUFOR}/TruFor_train_test', capture_output=True,
                           timeout=args.trufor_timeout, text=True)
        if p.returncode != 0:
            print(f'  ⚠️ TruFor 退出码 {p.returncode}: {p.stderr[-400:]}')
    except Exception as e:
        print(f'  ❌ TruFor 调用失败: {repr(e)[:150]}')
        return []

    preds = []
    for fn, sid in idmap.items():
        stem = os.path.splitext(fn)[0]
        npz = None
        # TruFor 输出命名是 <原文件名>.npz（如 0019.png.npz），也兼容 <stem>.npz
        for cand in (os.path.join(out_dir, fn + '.npz'),
                     os.path.join(out_dir, 'trufor_ph3', fn + '.npz'),
                     os.path.join(out_dir, stem + '.npz'),
                     os.path.join(out_dir, 'trufor_ph3', stem + '.npz')):
            if os.path.isfile(cand):
                npz = cand
                break
        if npz is None:
            continue
        try:
            d = np.load(npz, allow_pickle=True)
            prob = None
            for key in ('map', 'pred', 'prob'):
                if key in d:
                    prob = d[key]
                    break
            if prob is None:      # 退而求其次：选形状最大的 float 数组（避免取到 imgsize/score）
                cands = [(np.asarray(v).size, v) for k, v in d.items()
                         if hasattr(v, 'shape') and len(getattr(v, 'shape', ())) == 2]
                prob = max(cands, key=lambda x: x[0])[1] if cands else list(d.values())[0]
            prob = np.asarray(prob, dtype=np.float32)
            if prob.ndim == 3:
                prob = prob.squeeze()
            if prob.max() <= 1.0:
                mask = (prob > 0.5).astype(np.uint8) * 255
            else:
                mask = (prob > 127).astype(np.uint8) * 255
            mp = os.path.join(out_dir, f'{sid}_mask.png')
            Image.fromarray(mask).save(mp)
            preds.append({'method': 'TruFor', 'id': sid, 'mask': mp, 'bbox': None,
                          'operation': None, 'source': None, 'target': None, 'conf': None})
        except Exception as e:
            print(f'  {sid} npz 解析失败: {repr(e)[:80]}')
    return preds


# ------------------------------------------------------------------ EditGuard
def _to_np(x):
    """CUDA tensor / (tuple|list of tensor) / ndarray -> uint8 numpy。"""
    while isinstance(x, (list, tuple)):
        x = x[0] if len(x) else None
        if x is None:
            raise ValueError('empty container from EditGuard')
    if isinstance(x, dict):
        for k in ('mask', 'pred', 'out', 'image'):
            if k in x:
                return _to_np(x[k])
        x = next(iter(x.values()))
        return _to_np(x)
    if hasattr(x, 'detach'):
        x = x.detach().float().cpu().numpy()
    x = np.asarray(x, dtype=np.float32)
    while x.ndim > 3:
        x = x[0]
    if x.ndim == 3 and x.shape[0] in (1, 3):
        x = x.transpose(1, 2, 0) if x.shape[0] == 3 else x[0]
    if x.max() <= 1.5:
        x = x * 255.0
    return np.clip(x, 0, 255).astype(np.uint8)


def run_editguard(rows, args, cfg, name='EditGuard', root=EG):
    """复用前作 r15 的调用方式：orig 嵌入水印 → att 的 bbox 区域粘贴 → 定位 → mask。"""
    eg_code = f'{root}/code'
    if not os.path.isdir(eg_code):
        print(f'❌ 找不到 EditGuard 代码: {eg_code}')
        return []
    _install_basicsr_shim()
    sys.path.insert(0, eg_code)
    cwd0 = os.getcwd()
    os.chdir(eg_code)
    try:
        import torch
        _orig_load = torch.load
        torch.load = lambda *a, **k: _orig_load(*a, **{**k, 'weights_only': False})
        import options.options as option
        from models import create_model
        from test_gradio import load_image
        opt = option.dict_to_nonedict(option.parse('options/test_editguard.yml', is_train=False))
        for kk in ['sdinpaint', 'controlnetinpaint', 'sdxl', 'repaint', 'degrade_shuffle']:
            opt[kk] = False
        eg = create_model(opt)
        ck = f'{root}/checkpoints/clean.pth'
        eg.load_network(ck, eg.netG)
        eg.netG.to('cuda').eval()
        print(f'  {name} 已加载', flush=True)
    except Exception as e:
        print(f'❌ {name} 加载失败: {repr(e)[:200]}')
        os.chdir(cwd0)
        return []

    msg = np.random.RandomState(42).choice([-0.5, 0.5], (1, 64)).astype(np.float32)
    msg_t = torch.from_numpy(msg).cuda()
    out_dir = f'{BASE}/results/pred_masks/{name}_{datetime.datetime.now():%Y%m%d_%H%M%S}'
    os.makedirs(out_dir, exist_ok=True)
    preds = []
    try:
        for k, r in enumerate(rows):
            sid = r['id']
            o_p, a_p = img_paths(args.gt, sid)
            if not (os.path.isfile(o_p) and os.path.isfile(a_p)):
                continue
            o = np.array(Image.open(o_p).convert('RGB'))
            a = np.array(Image.open(a_p).convert('RGB'))
            H, W = o.shape[:2]
            S = 512
            x1, y1, x2, y2 = r['bbox']
            with torch.no_grad():
                # ① 嵌入水印（load_image 返回 5 维张量，必须用它构造 real_H/ref_L）
                d0 = load_image(o, msg)
                eg.real_H, eg.ref_L, eg.mes = d0['GT'].cuda(), d0['LQ'].cuda(), msg_t
                wm512 = _to_np(eg.image_hiding())
                # ② 用 att 的 bbox 区域覆盖（模拟真实编辑）
                ebx1, eby1 = int(x1 * S), int(y1 * S)
                ebx2, eby2 = int(x2 * S), int(y2 * S)
                att512 = np.array(Image.fromarray(a).resize((S, S), Image.BICUBIC))
                edit = wm512.copy()
                edit[eby1:eby2, ebx1:ebx2] = att512[eby1:eby2, ebx1:ebx2]
                # ③ 定位：host=原图（GT），secret=被编辑的水印图（LQ）→ 恢复残差即篡改区
                d_host = load_image(o, msg)
                d_sec = load_image(edit, msg)
                eg.real_H, eg.ref_L, eg.mes = d_host['GT'].cuda(), d_sec['LQ'].cuda(), msg_t
                mask = _to_np(eg.image_recovery(0.2))
            mp = os.path.join(out_dir, f'{sid}.png')
            Image.fromarray((mask > 127).astype(np.uint8) * 255).save(mp)
            preds.append({'method': name, 'id': sid, 'mask': mp, 'bbox': None,
                          'operation': None, 'source': None, 'target': None, 'conf': None})
            if (k + 1) % 20 == 0:
                print(f'  [{name} {k+1}/{len(rows)}]', flush=True)
    except Exception as e:
        import traceback
        print(f'  {name} 推理异常: {repr(e)[:160]}')
        traceback.print_exc()
    finally:
        os.chdir(cwd0)
    return preds


# ------------------------------------------------------------------ 补 MLLM 语义
def augment_with_mllm(preds, rows, args, cfg):
    """给定位方法补上同一个 MLLM 的语义读取（公平对比的关键）。"""
    rmap = {r['id']: r for r in rows}
    for k, p in enumerate(preds):
        r = rmap.get(p['id'])
        if not r:
            continue
        o_p, a_p = img_paths(args.gt, p['id'])
        if not os.path.isfile(a_p):
            continue
        a = np.array(Image.open(a_p).convert('RGB'))
        # 定位方法给了 mask → 转 bbox 作提示；没给则用 GT bbox（上界参照，需在使用时注明）
        bbox = None
        if p.get('mask') and os.path.isfile(p['mask']):
            m = np.array(Image.open(p['mask']).convert('L')) > 127
            ys, xs = np.where(m)
            if len(xs):
                h, w = m.shape
                bbox = [xs.min()/w, ys.min()/h, (xs.max()+1)/w, (ys.max()+1)/h]
        if bbox is None:
            bbox = r['bbox']
        v = mllm_read(a, bbox, cfg, with_box=True)
        p['operation'] = v.get('operation')
        p['source'] = v.get('source_guess')
        p['target'] = v.get('target_guess')
        p['mllm_bbox'] = bbox
        if (k + 1) % 20 == 0:
            print(f'  [+mllm {k+1}/{len(preds)}]', flush=True)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True,
                    choices=['mllm', 'trufor', 'editguard', 'omniguard'])
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--gt', default='v2', choices=['v2', 'v3'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--with-mllm', action='store_true',
                    help='给定位方法补同一 MLLM 的语义（公平对比）')
    ap.add_argument('--mllm', default='api', choices=['api', 'local'])
    ap.add_argument('--trufor-weights', default='')
    ap.add_argument('--trufor-timeout', type=int, default=3600)
    args = ap.parse_args()

    rows = load_rows(args.gt, args.n)
    print(f'r23 {args.method}: n={len(rows)} gt={args.gt} with_mllm={args.with_mllm}', flush=True)
    cfg = mllm_cfg(args.mllm)

    t0 = datetime.datetime.now()
    if args.method == 'mllm':
        preds = run_mllm(rows, args, cfg)
    elif args.method == 'trufor':
        preds = run_trufor(rows, args, cfg)
    elif args.method == 'editguard':
        preds = run_editguard(rows, args, cfg, 'EditGuard', EG)
    else:
        preds = run_editguard(rows, args, cfg, 'OmniGuard', OG)

    if args.with_mllm and preds:
        print('  补 MLLM 语义…', flush=True)
        preds = augment_with_mllm(preds, rows, args, cfg)

    with open(args.out, 'w') as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    dur = (datetime.datetime.now() - t0).total_seconds()
    print(f'\n✅ {args.method}: {len(preds)} 条预测 → {args.out}  ({dur:.0f}s, {dur/max(len(preds),1):.1f}s/条)')


if __name__ == '__main__':
    main()
