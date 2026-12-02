#!/usr/bin/env python3
"""local_vl — 本地多模态推理（Qwen3-VL-8B，4bit 量化），替代 qwen omni-flash API。

动机（2026-11-27）：视觉调用累计 1.8 万次 × 三栏大图烧穿阿里云额度；
本地部署零 token 成本。模型落在项目内 `models/Qwen3-VL-8B-Instruct/`，
与 SD 模型的 HF_HOME 解耦（加载用显式路径）。

接口与 stab_annotate.chat 兼容的最小封装：
  local_chat(messages, max_tokens=2000) -> str   # OpenAI 风格 messages

用法（pilot 对比）:
  python local_vl.py --pilot 20        # 与 omni-flash 同题对比核验质量
"""
import os, sys, json, time, argparse, threading

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = f'{BASE}/models/Qwen3-VL-8B-Instruct'

_lock = threading.Lock()
_pipe = None


def load():
    """懒加载（4bit nf4，约 6-7G 显存）。"""
    global _pipe
    if _pipe is not None:
        return _pipe
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    print(f'[local_vl] 加载 {MODEL_DIR} (4bit nf4) ...', flush=True)
    t0 = time.time()
    from transformers import BitsAndBytesConfig
    qconf = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, quantization_config=qconf, torch_dtype='auto',
        device_map='auto', local_files_only=True)
    proc = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    _pipe = (model, proc)
    print(f'[local_vl] 就绪 ({time.time()-t0:.0f}s)', flush=True)
    return _pipe


def _to_pil(x):
    from PIL import Image
    import numpy as np
    if isinstance(x, Image.Image):
        return x
    if isinstance(x, np.ndarray):
        return Image.fromarray(x)
    if isinstance(x, str) and x.startswith('data:image'):
        import base64, io
        b = x.split(',', 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(b)))
    return x


def local_chat(messages, max_tokens=2000, temperature=0.1):
    """OpenAI 风格 messages -> content 字符串（图片用 data-url 或 PIL 均可）。"""
    model, proc = load()
    # 把 image_url 内容换成 PIL（transformers 原生吃 PIL 列表）
    msgs = []
    for m in messages:
        m = dict(m)
        c = m.get('content')
        if isinstance(c, list):
            newc = []
            for item in c:
                item = dict(item)
                if item.get('type') == 'image_url':
                    url = item['image_url']['url'] if isinstance(item.get('image_url'), dict) else item.get('image_url')
                    newc.append({'type': 'image', 'image': _to_pil(url)})
                else:
                    newc.append(item)
            c = newc
        m['content'] = c
        msgs.append(m)
    with _lock:
        inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors='pt')
        inputs = {k: (v.to(model.device) if hasattr(v, 'to') else v) for k, v in inputs.items()}
        out = model.generate(**inputs, max_new_tokens=max_tokens,
                             do_sample=(temperature > 0), temperature=max(temperature, 1e-4))
        gen = out[0][inputs['input_ids'].shape[1]:]
        return proc.batch_decode([gen], skip_special_tokens=True)[0]


def pilot(n=20):
    """与 omni-flash 同题对比：STAB 视觉核验任务（check_pair 同 prompt）。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np
    from PIL import Image
    import stab_annotate as A
    A.load_env()
    cfg = {'qw_key': os.environ.get('VIS_API_KEY') or os.environ.get('QWEN_API_KEY'),
           'qw_url': os.environ.get('VIS_BASE_URL') or os.environ.get('QWEN_BASE_URL'),
           'qw_model': os.environ.get('VIS_MODEL') or 'qwen3.5-omni-flash'}
    rows = [json.loads(l) for l in open(f'{BASE}/data/stab_v2/meta_clean.jsonl')][:n]
    ok = {'local': 0, 'api': 0}
    both = 0
    t0 = time.time()
    for r in rows:
        o = np.array(Image.open(f"{BASE}/data/stab_v2/images/orig_{r['id']}.png").convert('RGB'))
        a = np.array(Image.open(f"{BASE}/data/stab_v2/images/att_{r['id']}.png").convert('RGB'))
        sp = r.get('source_phrase') or r.get('source_class') or '原物体'
        tp = r.get('target_phrase') or r.get('target_class') or '目标物体'
        op = r['operation']
        q1 = f'原图红框内是「{sp}」吗'
        q2 = (f'现在红框内是「{tp}」吗' if op in ('replace', 'attribute')
              else f'现在红框内还能看到「{sp}」吗（能=true）')
        url = A.to_data_url(A.make_pair(o, a, r['bbox']))
        msgs = [{'role': 'system', 'content': A.CHECK_SYS},
                {'role': 'user', 'content': [
                    {'type': 'text', 'text': f"样本 {r['id']}\nQ1: {q1}\nQ2: {q2}"},
                    {'type': 'image_url', 'image_url': {'url': url}}]}]
        tl = time.time()
        try:
            pl = A.extract_json(local_chat(msgs)) or {}
        except Exception as e:
            pl = {}
            print(f'  local 异常: {repr(e)[:80]}', flush=True)
        dl = time.time() - tl
        ta = time.time()
        out = A.chat(cfg['qw_url'], cfg['qw_key'], cfg['qw_model'], msgs, max_tokens=2000)
        pa = A.extract_json(out) or {}
        da = time.time() - ta
        # 判分：与 GT 一致 = (q1 应为 true) 且 (q2 按 op 应为 true/remove 反向)
        gt_q1 = True
        gt_q2 = True if op != 'remove' else False   # remove: GT 是"看不到了"=q2 false
        hl = (pl.get('q1') is gt_q1) and (pl.get('q2') is gt_q2)
        ha = (pa.get('q1') is gt_q1) and (pa.get('q2') is gt_q2)
        ok['local'] += hl; ok['api'] += ha; both += 1
        print(f"  {r['id']} {op:8s} local={'✓' if hl else '✗'}({dl:.1f}s) "
              f"api={'✓' if ha else '✗'}({da:.1f}s) | L:{str(pl.get('note',''))[:18]} "
              f"A:{str(pa.get('note',''))[:18]}", flush=True)
    print(f'\n=== pilot n={both} ===')
    print(f"  local 8B-4bit: {ok['local']}/{both} = {ok['local']/max(both,1)*100:.0f}%  "
          f"({(time.time()-t0)/max(both,1)*2:.1f}s/条 含API)")
    print(f"  api  omni-flash: {ok['api']}/{both} = {ok['api']/max(both,1)*100:.0f}%")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', type=int, default=20)
    ap.add_argument('--smoke', action='store_true', help='只测一次前向')
    args = ap.parse_args()
    if args.smoke:
        r = local_chat([{'role': 'user', 'content': '只回答：可用'}])
        print('smoke ->', r.strip()[:50])
    else:
        pilot(args.pilot)
