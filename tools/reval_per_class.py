#!/usr/bin/env python3
"""Xuất lại bảng per-class với tên lớp đúng — KHÔNG train lại.

Chạy val hai lần: checkpoint gốc (tên sai) và checkpoint đã sửa tên. mAP tổng và
AP từng chỉ số lớp phải trùng khít — đó là bằng chứng chỉ nhãn hiển thị đổi, trọng
số không đổi.
"""
import numpy as np
from ultralytics import YOLO

DATA = 'data/URPC2020_CLAHE/data.yaml'
SPLIT = 'test'
NAMES = {0: 'holothurian', 1: 'echinus', 2: 'scallop', 3: 'starfish'}

RUNS = [
    ('goc (ten SAI)', '../best_p2s_urpc2020_paper_split.pt', None, 'val_orig_wrongnames'),
    ('da sua ten', '../best_p2s_urpc2020_fixednames.pt', NAMES, 'val_fixednames'),
]

out = {}
for label, ckpt, override, name in RUNS:
    print(f'\n{"=" * 70}\n{label}: {ckpt}\n{"=" * 70}')
    m = YOLO(ckpt)
    if override:
        # bắt buộc: detect/val.py lấy self.names = model.names, KHÔNG từ data.yaml
        m.model.names = dict(override)
    print('names dùng cho val:', m.model.names)
    r = m.val(data=DATA, split=SPLIT, imgsz=960, batch=8, device=0,
              name=name, exist_ok=True, verbose=True, plots=True)
    out[label] = {
        'names': dict(m.model.names),
        'map50': float(r.box.map50),
        'map': float(r.box.map),
        'ap50': np.array(r.box.ap50, dtype=float),
        'ap': np.array(r.box.ap, dtype=float),
        'idx': list(r.box.ap_class_index),
    }

a, b = out['goc (ten SAI)'], out['da sua ten']

print(f'\n{"=" * 70}\nBẢNG PER-CLASS VỚI TÊN ĐÚNG (split={SPLIT})\n{"=" * 70}')
print(f'{"lớp":<14}{"AP50":>10}{"AP50-95":>10}')
order = sorted(range(len(b['idx'])), key=lambda k: b['idx'][k])
for k in order:
    c = b['idx'][k]
    print(f'{NAMES[c]:<14}{b["ap50"][k]:>10.4f}{b["ap"][k]:>10.4f}')
print(f'{"mAP":<14}{b["map50"]:>10.4f}{b["map"]:>10.4f}')

print(f'\n{"=" * 70}\nĐỐI CHIẾU: trọng số có đổi không?\n{"=" * 70}')
same_map = abs(a['map50'] - b['map50']) < 1e-9 and abs(a['map'] - b['map']) < 1e-9
same_ap = (np.allclose(a['ap50'], b['ap50'], atol=1e-9)
           and np.allclose(a['ap'], b['ap'], atol=1e-9))
print(f'mAP50   goc={a["map50"]:.6f}  sua={b["map50"]:.6f}')
print(f'mAP50-95 goc={a["map"]:.6f}  sua={b["map"]:.6f}')
print(f'AP từng chỉ số lớp trùng khít : {same_ap}')
print(f'mAP tổng trùng khít           : {same_map}')
print('\nKẾT LUẬN: ' + ('CHỈ NHÃN HIỂN THỊ ĐỔI, TRỌNG SỐ KHÔNG ĐỔI'
                        if same_map and same_ap else
                        'LỆCH — điều tra, không dùng số này'))
print(f'\nTên lớp ứng với cùng chỉ số:')
for c in sorted(NAMES):
    print(f'  {c}: goc={a["names"][c]:<13} -> sua={b["names"][c]}')
