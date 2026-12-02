#!/usr/bin/env python3
"""STAB 语义词表（词表口径 A：混合分层）。

分层设计（供 r9 墓碑水印按层嵌入）:
  L1 类别层  7 bit (128 槽) = COCO 80 类 + 48 个"编辑常见扩展类"
  L2 属性层  3 bit (8 bin)  = 主色调 8 色
  L3 短语层  8 bit (256)    = 源实体核心短语的稳定哈希（细粒度扩展层）

为什么不是纯 COCO 80: 实测 1200 条指令的源实体是开放词表（1141 unique / 1104 singleton），
其中高频核心名词大量落在 COCO 之外（bookshelf/desk/wall/tree/towel…）。7 bit 天然有 128 槽，
用 80+48 既保留 COCO 语义对齐，又不至于把"书架"强行映射成"餐桌"。

稳定哈希: 用 crc32（Python 内置 hash(str) 每进程随机化，会在跨进程复现时漂移）。
"""
import re
import zlib

# ---------------------------------------------------------------- L1 类别层
# COCO 80 类（官方顺序），中文名用于词表映射与报告
COCO80 = [
    ('person', '人'), ('bicycle', '自行车'), ('car', '汽车'), ('motorcycle', '摩托车'),
    ('airplane', '飞机'), ('bus', '公交车'), ('train', '火车'), ('truck', '卡车'),
    ('boat', '船'), ('traffic light', '红绿灯'), ('fire hydrant', '消防栓'),
    ('stop sign', '停车标志'), ('parking meter', '停车计时器'), ('bench', '长椅'),
    ('bird', '鸟'), ('cat', '猫'), ('dog', '狗'), ('horse', '马'), ('sheep', '绵羊'),
    ('cow', '牛'), ('elephant', '大象'), ('bear', '熊'), ('zebra', '斑马'),
    ('giraffe', '长颈鹿'), ('backpack', '背包'), ('umbrella', '雨伞'),
    ('handbag', '手提包'), ('tie', '领带'), ('suitcase', '行李箱'), ('frisbee', '飞盘'),
    ('skis', '滑雪板'), ('snowboard', '单板滑雪板'), ('sports ball', '运动球'),
    ('kite', '风筝'), ('baseball bat', '棒球棒'), ('baseball glove', '棒球手套'),
    ('skateboard', '滑板'), ('surfboard', '冲浪板'), ('tennis racket', '网球拍'),
    ('bottle', '瓶子'), ('wine glass', '酒杯'), ('cup', '杯子'), ('fork', '叉子'),
    ('knife', '刀'), ('spoon', '勺子'), ('bowl', '碗'), ('banana', '香蕉'),
    ('apple', '苹果'), ('sandwich', '三明治'), ('orange', '橙子'),
    ('broccoli', '西兰花'), ('carrot', '胡萝卜'), ('hot dog', '热狗'),
    ('pizza', '披萨'), ('donut', '甜甜圈'), ('cake', '蛋糕'), ('chair', '椅子'),
    ('couch', '沙发'), ('potted plant', '盆栽'), ('bed', '床'),
    ('dining table', '餐桌'), ('toilet', '马桶'), ('tv', '电视'),
    ('laptop', '笔记本电脑'), ('mouse', '鼠标'), ('remote', '遥控器'),
    ('keyboard', '键盘'), ('cell phone', '手机'), ('microwave', '微波炉'),
    ('oven', '烤箱'), ('toaster', '烤面包机'), ('sink', '水槽'),
    ('refrigerator', '冰箱'), ('book', '书'), ('clock', '时钟'), ('vase', '花瓶'),
    ('scissors', '剪刀'), ('teddy bear', '泰迪熊'), ('hair drier', '吹风机'),
    ('toothbrush', '牙刷'),
]  # 80

# 扩展类 48：语义编辑（替换/删除）在真实场景里高频、但不在 COCO 80 的对象/背景
EXT48 = [
    ('bookshelf', '书架'), ('desk', '书桌'), ('cabinet', '柜子'), ('shelf', '架子'),
    ('box', '箱子'), ('basket', '篮子'), ('bag', '袋子'), ('towel', '毛巾'),
    ('curtain', '窗帘'), ('carpet', '地毯'), ('pillow', '枕头'), ('blanket', '毯子'),
    ('lamp', '灯'), ('mirror', '镜子'), ('painting', '画'), ('poster', '海报'),
    ('sign', '牌子'), ('flag', '旗子'), ('fence', '篱笆'), ('wall', '墙'),
    ('floor', '地板'), ('ceiling', '天花板'), ('window', '窗户'), ('door', '门'),
    ('stairs', '楼梯'), ('roof', '屋顶'), ('building', '建筑'), ('bridge', '桥'),
    ('tree', '树'), ('bush', '灌木'), ('flower', '花'), ('grass', '草地'),
    ('sky', '天空'), ('cloud', '云'), ('mountain', '山'), ('water', '水面'),
    ('rock', '岩石'), ('road', '道路'), ('sidewalk', '人行道'), ('sand', '沙滩'),
    ('snow', '雪'), ('food', '食物'), ('clothes', '衣物'), ('hat', '帽子'),
    ('shoe', '鞋'), ('helmet', '头盔'), ('bicycle_rack', '自行车架'),
    ('trash can', '垃圾桶'),
]  # 48

VOCAB = COCO80 + EXT48          # 128 类 -> L1 7 bit
N_CLASS = len(VOCAB)            # 128
N_BIT_CLASS = 7
CLASS2ID = {en: i for i, (en, _) in enumerate(VOCAB)}
ZH2EN = {zh: en for en, zh in VOCAB}

# 中文同义词/近义表达 -> 词表英文类名（规则兜底，MLLM 标注失败时仍可映射）
ZH_SYNONYM = {
    '桌子': 'dining table', '餐桌': 'dining table', '办公桌': 'dining table',
    '书桌': 'desk', '柜台': 'desk', '茶几': 'dining table',
    '电视': 'tv', '电视机': 'tv', '显示器': 'tv', '屏幕': 'tv',
    '滑雪的人': 'person', '人物': 'person', '男人': 'person', '女人': 'person',
    '行人': 'person', '球员': 'person', '运动员': 'person', '儿童': 'person',
    '小孩': 'person', '游客': 'person', '滑雪者': 'person', '冲浪者': 'person',
    '猫': 'cat', '猫咪': 'cat', '狗': 'dog', '小狗': 'dog', '马': 'horse',
    '棕熊': 'bear', '大象': 'elephant', '长颈鹿': 'giraffe', '斑马': 'zebra',
    '绵羊': 'sheep', '牛': 'cow', '鸟': 'bird', '飞鸟': 'bird',
    '汽车': 'car', '车': 'car', '轿车': 'car', '卡车': 'truck', '公交': 'bus',
    '巴士': 'bus', '公交车': 'bus', '摩托车': 'motorcycle', '自行车': 'bicycle',
    '飞机': 'airplane', '客机': 'airplane', '直升机': 'airplane', '战斗机': 'airplane',
    '滑翔机': 'airplane', '船': 'boat', '小船': 'boat', '帆船': 'boat', '游艇': 'boat',
    '火车': 'train', '列车': 'train', '电车': 'train',
    '网球拍': 'tennis racket', '球拍': 'tennis racket', '滑雪板': 'skis',
    '滑板': 'skateboard', '冲浪板': 'surfboard', '飞盘': 'frisbee',
    '风筝': 'kite', '球': 'sports ball', '运动球': 'sports ball',
    '苹果': 'apple', '香蕉': 'banana', '橙子': 'orange', '披萨': 'pizza',
    '蛋糕': 'cake', '胡萝卜': 'carrot', '西兰花': 'broccoli', '三明治': 'sandwich',
    '甜甜圈': 'donut', '热狗': 'hot dog',
    '杯子': 'cup', '酒杯': 'wine glass', '瓶子': 'bottle', '碗': 'bowl',
    '叉子': 'fork', '刀': 'knife', '勺子': 'spoon',
    '椅子': 'chair', '沙发': 'couch', '床': 'bed', '盆栽': 'potted plant',
    '植物': 'potted plant', '马桶': 'toilet', '水槽': 'sink', '冰箱': 'refrigerator',
    '微波炉': 'microwave', '烤箱': 'oven', '烤面包机': 'toaster',
    '笔记本': 'laptop', '电脑': 'laptop', '鼠标': 'mouse', '键盘': 'keyboard',
    '手机': 'cell phone', '遥控器': 'remote', '书': 'book', '时钟': 'clock',
    '钟': 'clock', '花瓶': 'vase', '剪刀': 'scissors', '泰迪熊': 'teddy bear',
    '玩具熊': 'teddy bear', '背包': 'backpack', '手提包': 'handbag',
    '行李箱': 'suitcase', '雨伞': 'umbrella', '领带': 'tie',
    '停车标志': 'stop sign', '红绿灯': 'traffic light', '消防栓': 'fire hydrant',
    '长椅': 'bench', '长凳': 'bench',
    # 2026-11-27 补：剥离"画面/图片"前缀后高频出现的表达
    '小女孩': 'person', '男孩': 'person', '女孩': 'person', '男子': 'person',
    '女子': 'person', '老人': 'person', '骑手': 'person', '游客': 'person',
    '店面': 'building', '房屋': 'building', '房子': 'building',
    '桌面': 'dining table', '台面': 'dining table',
    '地面': 'floor', '土地': 'floor', '草地': 'grass', '草皮': 'grass',
    '石块': 'rock', '石头': 'rock', '岩石': 'rock',
    '百叶窗': 'window', '车窗': 'window', '窗户': 'window',
    '柜体': 'cabinet', '柜门': 'cabinet', '衣柜': 'cabinet',
    '小艇': 'boat', '小船': 'boat', '皮划艇': 'boat',
    '网球场地': 'floor', '球场': 'floor', '场地': 'floor',
    '桌布': 'blanket', '标记': 'sign',
    # painting 的双字表达（单字"画"已不做子串匹配）
    '油画': 'painting', '壁画': 'painting', '挂画': 'painting', '绘画': 'painting',
    '画作': 'painting', '素描': 'painting', '插画': 'painting', '海报画': 'painting',
}

# ---------------------------------------------------------------- L2 属性层
# 3 bit = 8 bin，语义为"主色调"。任何颜色都归到这 8 个桶之一（阈值化而非开放词表）。
COLORS8 = ['red', 'orange_yellow', 'green', 'blue', 'purple_pink',
           'brown', 'black_gray', 'white']
COLOR8_ZH = ['红', '橙黄', '绿', '蓝', '紫粉', '棕', '黑灰', '白']
N_COLOR = len(COLORS8)          # 8
N_BIT_COLOR = 3

COLOR_SYNONYM = {
    '红': 0, '大红': 0, '鲜红': 0, '红色': 0,
    '橙': 1, '黄': 1, '橙色': 1, '黄色': 1, '金色': 1,
    '绿': 2, '绿色': 2, '青色': 2,
    '蓝': 3, '蓝色': 3, '天蓝': 3, '深蓝': 3,
    '紫': 4, '紫色': 4, '粉': 4, '粉色': 4, '桃红': 4,
    '棕': 5, '棕色': 5, '褐': 5, '褐色': 5, '咖啡色': 5,
    '黑': 6, '黑色': 6, '灰': 6, '灰色': 6, '深灰': 6,
    '白': 7, '白色': 7, '银': 7, '银色': 7,
}

# 8 桶参考色（RGB）：属性层不从指令文本取色，而是从原图 bbox 区域实测主色取桶，
# 这样"owner 发布前从原图取属性"是客观可复现的，也不受指令描述偏差影响。
COLOR8_RGB = [(205, 40, 45), (230, 175, 45), (65, 140, 70), (55, 90, 195),
              (165, 75, 175), (120, 80, 50), (70, 72, 75), (232, 232, 228)]


def dominant_color_id(img, bbox01, margin=0.0):
    """从原图 bbox 区域取主色（逐通道中位数）并归到 8 色桶。"""
    import numpy as np
    H, W = img.shape[:2]
    x1, y1, x2, y2 = bbox01
    bx1, by1 = int(round(x1 * W)), int(round(y1 * H))
    bx2, by2 = int(round(x2 * W)), int(round(y2 * H))
    if bx2 - bx1 < 2 or by2 - by1 < 2:
        bx1, by1 = max(0, bx1 - 4), max(0, by1 - 4)
        bx2, by2 = min(W, bx2 + 4), min(H, by2 + 4)
    patch = np.asarray(img[by1:by2, bx1:bx2], dtype=np.float32).reshape(-1, 3)
    if patch.size == 0:
        return None
    med = np.median(patch, axis=0)
    d = [float(np.linalg.norm(med - np.array(c, dtype=np.float32))) for c in COLOR8_RGB]
    return int(np.argmin(d))


# ---------------------------------------------------------------- L3 短语层
N_BIT_PHRASE = 8
N_PHRASE = 1 << N_BIT_PHRASE   # 256


def stable_hash(s, bits):
    """稳定哈希（crc32），返回 [0, 2**bits)。"""
    return zlib.crc32(str(s).encode('utf-8')) % (1 << bits)


# 子串兜底用的 (中文表面形式 -> 英文类名) 表，按表面形式长度降序
_SURFACE = sorted(
    [(zh, en) for en, zh in VOCAB] + [(zh, en) for zh, en in ZH_SYNONYM.items()],
    key=lambda kv: -len(kv[0]))


_LOC_RE = re.compile(
    r'^(?:画面|图片|照片|图像|场景|照片中|图中|图里|图)\s*'
    r'(?:中|里|上)?\s*'
    r'(?:中央|中间|中心|左侧|右边|右侧|左边|左上|右上|左下|右下|正中|前景|背景|'
    r'上方|下方|顶部|底部|角落|边缘|偏左|偏右|偏上|偏下)?\s*(?:的)?')


def class_id(name):
    """英文类名 / 中文短语 -> L1 类 ID；无法判定返回 None。

    ⚠️ 2026-11-27 修复：此前子串匹配会把"**画**面右侧的小女孩"里的"画"匹配成
    painting（816 条 GT 被错标）。现在先剥离"画面/图片/照片…"等位置前缀再匹配。
    """
    if name in CLASS2ID:
        return CLASS2ID[name]
    zh = str(name).strip()
    if zh in ZH2EN:
        return CLASS2ID[ZH2EN[zh]]
    if zh in ZH_SYNONYM:
        return CLASS2ID[ZH_SYNONYM[zh]]
    core = _LOC_RE.sub('', zh) or zh          # 先剥位置前缀
    if core in ZH2EN:
        return CLASS2ID[ZH2EN[core]]
    if core in ZH_SYNONYM:
        return CLASS2ID[ZH_SYNONYM[core]]
    for surf, en in _SURFACE:
        # 只排除"画"：它是唯一会误伤"画面/图片"位置前缀的单字类名
        # （"树/门/床/云/山/鞋/花"等单字类名仍需要子串匹配，如"一棵大树"）
        if surf == '画':
            continue
        if surf in core:
            return CLASS2ID[en]
    return None


def color_id(name):
    """颜色表达 -> L2 3 bit ID；无法判定返回 None。"""
    s = str(name).strip()
    if s in COLOR_SYNONYM:
        return COLOR_SYNONYM[s]
    for k, v in COLOR_SYNONYM.items():   # 子串兜底："深红色" -> 红
        if k in s:
            return v
    return None


def phrase_id(core_phrase):
    """核心短语 -> L3 8 bit ID（相对 L1 类别内的短语哈希，减少类间碰撞影响）。"""
    return stable_hash(str(core_phrase).strip(), N_BIT_PHRASE)


def describe(class_id_, color_id_=None, phrase=None):
    """把解码出的 ID 还原成人类可读名称（正文里的"源实体名称恢复"）。"""
    c = VOCAB[class_id_][1] if class_id_ is not None and 0 <= class_id_ < N_CLASS else '?'
    out = c
    if color_id_ is not None:
        out = COLOR8_ZH[color_id_] + out
    if phrase is not None:
        out += f'#{phrase:02x}'
    return out


if __name__ == '__main__':
    _bad = {k: v for k, v in ZH_SYNONYM.items() if v not in CLASS2ID}
    assert not _bad, f'ZH_SYNONYM 含词表外类名: {_bad}'
    assert len(COCO80) == 80, len(COCO80)
    assert len(EXT48) == 48, len(EXT48)
    assert N_CLASS == 128
    print(f'L1 {N_CLASS} 类 / {N_BIT_CLASS} bit; L2 {N_COLOR} 色 / {N_BIT_COLOR} bit; '
          f'L3 {N_PHRASE} 槽 / {N_BIT_PHRASE} bit')
    for q in ['书架', '电视', '棕熊', '画面中央正在滑雪的人物', '网球拍', '红色停车标志']:
        c = class_id(q)
        print(f'  {q:22s} -> {VOCAB[c][0] if c is not None else "UNMAPPED"}'
              f'  color={color_id(q)}  phrase={phrase_id(q):02x}')
