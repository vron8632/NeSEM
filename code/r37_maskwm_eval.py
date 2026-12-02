#!/usr/bin/env python3
"""r37 — MaskWM 对比评测（公平协议：与 EditGuard/OmniGuard 相同的 paste 协议）。

协议：
1. MaskWM 在 orig + GT mask 上嵌入 32 位载荷 → stego（记录 PSNR）
2. 用 paste_mask 把 att 的编辑区域贴到 stego 上（保持未编辑区域的水印）
3. MaskWM decoder → 定位掩膜 + 载荷比特
4. 指标：定位 IoU（vs GT mask）、编辑后比特准确率、PSNR
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from omegaconf import OmegaConf
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from torchvision.transforms.functional import InterpolationMode

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MW = f'{BASE}/third_party/maskwm'
sys.path.insert(0, MW)
sys.path.insert(0, f'{BASE}/code')
import r9_lexicon_capacity as R9

SIZE = 512
MODEL = 'ED_32bits'


def load_model(device):
    from models.Mask_Model import WatermarkModel
    cfg = OmegaConf.load(f'{MW}/configs/model/{MODEL}.yaml')
    m = WatermarkModel(**cfg)
    sd = torch.load(f'{MW}/checkpoints/{MODEL}.pth', map_location='cpu', weights_only=False)
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval()


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-9))


@torch.no_grad()
def embed(model, img01, mask01, msg, device):
    """img01/mask01: HxWx3 / HxW in [0,1] -> 返回 stego(0..1), mask_pred"""
    im = torch.from_numpy(img01).permute(2, 0, 1).float().to(device) * 2 - 1
    mk = torch.from_numpy(mask01).float().unsqueeze(0).unsqueeze(0).to(device)
    im256 = F.interpolate(im.unsqueeze(0), size=[256, 256], mode='bilinear')
    mk256 = F.interpolate(mk, size=[256, 256], mode='bilinear')
    wm256 = model.encoder(im256, msg, mk256[:, :1], use_jnd=True, jnd_factor=1.75, blue=True)
    wm = (F.interpolate((wm256 - im256), size=[SIZE, SIZE], mode='bilinear') + im.unsqueeze(0)).clamp_(-1, 1)
    fused = wm * (mk.expand(-1, 3, -1, -1) * 2 - 1) * 0.5 + 0.5  # 仅在 mask 内的水印，简化：直接取 wm
    stego = ((wm[0] + 1) / 2).permute(1, 2, 0).cpu().numpy()
    return stego


@torch.no_grad()
def extract(model, img01, device):
    x = torch.from_numpy(img01).permute(2, 0, 1).float().to(device) * 2 - 1
    x256 = F.interpolate(x.unsqueeze(0), size=[256, 256], mode='bilinear')
    dec_msg, mask_pred = model.decoder(x256)
    mp = F.interpolate(mask_pred, size=[SIZE, SIZE], mode='bilinear')
    return dec_msg, (mp[0, 0].cpu().numpy() > 0.5).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--out', default=f'{BASE}/results/maskwm_eval.json')
    args = ap.parse_args()
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model = load_model(device)
    nbit = model_config_bits = 32
    ids = [x for x in open(f'{BASE}/data/split/test.txt').read().split() if x][:args.n]

    rows = []
    for sid in ids:
        po = pm = pa = None
        for r in ('data/stab_v2/images', 'data/stab_v3/images'):
            if os.path.isfile(f'{BASE}/{r}/orig_{sid}.png'):
                po, pm, pa = (f'{BASE}/{r}/orig_{sid}.png', f'{BASE}/{r}/mask_{sid}.png',
                              f'{BASE}/{r}/att_{sid}.png')
                break
        if not po or not os.path.isfile(pm):
            continue
        orig = np.array(Image.open(po).convert('RGB').resize((SIZE, SIZE)), np.float32) / 255
        mask = np.array(Image.open(pm).convert('L').resize((SIZE, SIZE), Image.NEAREST), np.float32) / 255
        mask = (mask > 0.5).astype(np.float32)
        if mask.mean() < 0.005 or mask.mean() > 0.95:
            continue
        att = np.array(Image.open(pa).convert('RGB').resize((SIZE, SIZE)), np.float32) / 255

        rng = np.random.RandomState(int(sid) if sid.isdigit() else 0)
        msg = torch.from_numpy(rng.randint(0, 2, (1, nbit)).astype(np.float32)).to(device)
        stego = embed(model, orig, mask, msg, device)
        ps = psnr(orig, stego)

        # paste 协议：编辑区域用 att，其余保留 stego 水印
        edited = stego.copy()
        m3 = np.repeat(mask[:, :, None], 3, axis=2)
        edited = stego * (1 - m3) + att * m3

        # 检测：编辑前 vs 编辑后
        _, pred_clean = extract(model, stego, device)
        dec, pred_edited = extract(model, edited, device)
        acc_edited = float((dec.gt(0.5).float() == msg.gt(0.5).float()).float().mean())
        acc_clean = float((extract(model, stego, device)[0].gt(0.5).float() == msg.gt(0.5).float()).float().mean())

        def iou(a, b):
            a, b = a > 0.5, b > 0.5
            u = np.logical_or(a, b).sum()
            return float(np.logical_and(a, b).sum() / u) if u else 0.0

        rows.append({'id': sid, 'psnr': ps, 'bit_acc_clean': acc_clean,
                     'bit_acc_edited': acc_edited,
                     'iou_gt': iou(pred_edited, mask),
                     'iou_clean_gt': iou(pred_clean, mask)})
        if len(rows) % 20 == 0:
            print(f'  ...{len(rows)} 条', flush=True)

    json.dump(rows, open(args.out, 'w'), indent=2)
    print(f'\n=== MaskWM（{MODEL}，n={len(rows)}）===')
    for k in ('psnr', 'bit_acc_clean', 'bit_acc_edited', 'iou_clean_gt', 'iou_gt'):
        print(f'{k:>16}: {np.mean([r[k] for r in rows]):.4f}')


if __name__ == '__main__':
    main()
