#!/usr/bin/env python3
"""Sửa thứ tự tên lớp bị hoán vị đã baked trong checkpoint.

Chỉ đổi nhãn hiển thị — KHÔNG chạm vào trọng số, không train lại. Cần thiết vì
ultralytics lấy tên lớp từ model chứ không từ data.yaml:
    models/yolo/detect/val.py -> self.names = model.names
nên sửa data.yaml một mình không làm output của val đúng lên được.

Ghi ra file MỚI, không ghi đè bản gốc.
"""
import sys
from pathlib import Path

import torch

NAMES = {0: 'holothurian', 1: 'echinus', 2: 'scallop', 3: 'starfish'}

SRC = Path(sys.argv[1] if len(sys.argv) > 1
           else '../best_p2s_urpc2020_paper_split.pt')
DST = Path(sys.argv[2] if len(sys.argv) > 2
           else '../best_p2s_urpc2020_fixednames.pt')

if not SRC.exists():
    sys.exit(f'Không tìm thấy checkpoint: {SRC.resolve()}')
if DST.resolve() == SRC.resolve():
    sys.exit('Đích trùng nguồn — từ chối ghi đè bản gốc.')

ck = torch.load(SRC, map_location='cpu', weights_only=False)

patched = []
for key in ('model', 'ema'):
    obj = ck.get(key)
    if obj is None or not hasattr(obj, 'names'):
        continue
    print(f'  {key}.names cũ : {obj.names}')
    obj.names = dict(NAMES)
    patched.append(key)

if not patched:
    sys.exit('Không tìm thấy .names trong checkpoint — dừng, không ghi gì.')

torch.save(ck, DST)
print(f'\nĐã sửa: {", ".join(patched)}')
print(f'Tên mới: {NAMES}')
print(f'Ghi ra : {DST.resolve()}')
print(f'Bản gốc giữ nguyên: {SRC.resolve()}')

# đọc lại để chắc chắn đã ghi đúng
back = torch.load(DST, map_location='cpu', weights_only=False)
assert back['model'].names == NAMES, 'Đọc lại không khớp!'
print('Đọc lại xác nhận: OK')
