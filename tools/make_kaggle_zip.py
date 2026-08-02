#!/usr/bin/env python3
"""Đóng gói data/URPC2020ZJ_pack thành zip để upload Kaggle một lần duy nhất.

Dùng ZIP_STORED (không nén) thay vì deflate: nội dung gần như toàn bộ là JPEG, đã
nén sẵn, nên deflate chỉ tốn thời gian mà không giảm được dung lượng.
"""
import shutil
import sys
import zipfile
from pathlib import Path

SRC = Path('data/URPC2020ZJ_pack')
DST = Path('data/URPC2020ZJ_pack.zip')
NEED_GB = 6

if not SRC.is_dir():
    sys.exit(f'Không thấy {SRC} — chạy tools/freeze_and_pack.py trước.')

files = sorted(p for p in SRC.rglob('*') if p.is_file())
payload = sum(p.stat().st_size for p in files) / 2 ** 30
free = shutil.disk_usage('.').free / 2 ** 30

print(f'nội dung : {len(files)} file, {payload:.2f} GB')
print(f'trống    : {free:.1f} GB')
if free < NEED_GB:
    sys.exit(f'DỪNG: chỉ còn {free:.1f} GB trống, cần ≥{NEED_GB} GB cho zip. '
             f'make_archive chết giữa chừng sẽ để lại zip hỏng.')

tmp = DST.with_suffix('.zip.part')
with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
    for i, p in enumerate(files, 1):
        z.write(p, p.relative_to(SRC))
        if i % 2000 == 0:
            print(f'  {i}/{len(files)}', flush=True)

# chỉ đặt tên cuối cùng khi đã ghi xong — không để lại zip hỏng nếu bị ngắt
tmp.replace(DST)

with zipfile.ZipFile(DST) as z:
    bad = z.testzip()
    n = len(z.namelist())
print(f'\n{DST} — {DST.stat().st_size / 2 ** 30:.2f} GB, {n} entry')
print('kiểm tra toàn vẹn:', 'OK' if bad is None and n == len(files) else f'LỖI ({bad})')
