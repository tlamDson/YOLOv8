#!/usr/bin/env python3
"""Đóng băng split hiện có thành manifest + đóng gói dataset phẳng cho Kaggle.

KHÔNG chia lại split. KHÔNG chạy lại CLAHE. Chỉ đọc, kiểm tra, và sắp xếp lại.

Chạy từ /home/t1amp/YOLOv_with_P2/YOLOv_with_P2 (thư mục chứa data/).
"""
import collections
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import cv2

# ---- SỬA 3 DÒNG NÀY CHO KHỚP REPO ----
RAW = Path('data/URPC2020_YOLO')
ENH = Path('data/URPC2020_CLAHE')
OUT = Path('data/URPC2020ZJ_pack')
# --------------------------------------

SPLITS = ['train', 'val', 'test']
NAMES = ['holothurian', 'echinus', 'scallop', 'starfish']
EXP_IMG = {'train': 3861, 'val': 590, 'test': 1092}
EXP_BOX = [5537, 22343, 6720, 6841]
IMG_EXT = {'.jpg', '.jpeg', '.png'}

CLAHE_GATE_N = 200        # số ảnh train lấy mẫu cho gate CLAHE
DHASH_THR = 6             # ngưỡng Hamming coi là near-duplicate

# Giá trị tham chiếu của lần đo trước — chỉ để cảnh báo lệch, README luôn ghi số MỚI.
REF_LEAK = {'val': (66, 590), 'test': (104, 1092)}
REF_ADJ = {'val': (531, 590), 'test': (975, 1092)}

fail = []


def note(ok, msg):
    print(('  OK   ' if ok else '  FAIL ') + msg)
    if not ok:
        fail.append(msg)


def locate(root, sp, kind):
    """Hỗ trợ cả hai layout: <root>/<split>/<kind> và <root>/<kind>/<split>."""
    for p in (root / sp / kind, root / kind / sp):
        if p.is_dir():
            return p
    sys.exit(f'Không tìm thấy {kind} của split "{sp}" trong {root}')


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def read_boxes(label_file):
    if not label_file.exists():
        return []
    return [int(l.split()[0]) for l in label_file.read_text().split('\n') if l.strip()]


# ---------- BƯỚC 1: đọc split hiện có ----------
print('\n[1] Đọc cấu trúc split hiện có')
manifest = []          # (filename, split)
stems = {}             # split -> set stem
for sp in SPLITS:
    d = locate(RAW, sp, 'images')
    fs = sorted(f for f in d.iterdir() if f.suffix.lower() in IMG_EXT)
    stems[sp] = {f.stem for f in fs}
    manifest += [(f.name, sp) for f in fs]
    note(len(fs) == EXP_IMG[sp], f'{sp}: {len(fs)} ảnh (kỳ vọng {EXP_IMG[sp]})')

total = len(manifest)
note(total == 5543, f'tổng: {total} ảnh (kỳ vọng 5543)')

# ---------- BƯỚC 2: kiểm tra toàn vẹn ----------
print('\n[2] Kiểm tra toàn vẹn')

for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
    ov = stems[a] & stems[b]
    note(not ov, f'không trùng tên file {a}/{b}'
         + (f' — TRÙNG {len(ov)}: {sorted(ov)[:5]}' if ov else ''))

box = collections.Counter()
per = {sp: collections.Counter() for sp in SPLITS}
for sp in SPLITS:
    ld = locate(RAW, sp, 'labels')
    missing = [s for s in stems[sp] if not (ld / f'{s}.txt').exists()]
    note(not missing, f'{sp}: mọi ảnh có file nhãn'
         + (f' — THIẾU {len(missing)}' if missing else ''))
    for s in stems[sp]:
        for c in read_boxes(ld / f'{s}.txt'):
            box[c] += 1
            per[sp][c] += 1

got = [box[i] for i in range(4)]
note(got == EXP_BOX, f'số box mỗi lớp: {got} (kỳ vọng {EXP_BOX})')
print(f'         tổng box = {sum(got)}')

# nhãn của bản CLAHE phải giống hệt bản gốc
if ENH.exists():
    diff = 0
    for sp in SPLITS:
        r, e = locate(RAW, sp, 'labels'), locate(ENH, sp, 'labels')
        for s in stems[sp]:
            fr, fe = r / f'{s}.txt', e / f'{s}.txt'
            if not fe.exists() or md5(fr) != md5(fe):
                diff += 1
    note(diff == 0, 'nhãn CLAHE giống nhãn gốc'
         + (f' — LỆCH {diff} file' if diff else ''))
else:
    note(False, f'không thấy {ENH}')

# đối chiếu chéo với manifest JSON mà resplit_paper.py đã ghi
mf = RAW / 'split_paper_manifest.json'
if mf.exists():
    j = json.loads(mf.read_text())
    bad = [sp for sp in SPLITS if set(j['splits'][sp]) != stems[sp]]
    note(not bad, f'khớp {mf.name} (seed={j.get("seed")})'
         + (f' — LỆCH ở {bad}' if bad else ''))
else:
    note(False, f'không thấy {mf} — không đối chiếu chéo được')

# ---------- BƯỚC 2b: gate xác minh CLAHE thật sự được áp dụng ----------
print(f'\n[2b] Gate CLAHE (mẫu {CLAHE_GATE_N} ảnh train)')


def local_std(x, n=8):
    """Trung bình độ lệch chuẩn trên lưới n×n tile — thống kê đúng cho CLAHE.

    Global std KHÔNG dùng được làm gate: Gray World color correction thu hẹp biên
    độ toàn cục nên global std giảm ở ~35% ảnh, dù CLAHE vẫn tăng tương phản cục bộ.
    """
    h, w = x.shape
    th, tw = h // n, w // n
    return float(np.mean([x[i * th:(i + 1) * th, j * tw:(j + 1) * tw].std()
                          for i in range(n) for j in range(n)]))


raw_tr, enh_tr = locate(RAW, 'train', 'images'), locate(ENH, 'train', 'images')
same, dloc, dglob = 0, [], []
for s in sorted(stems['train'])[:CLAHE_GATE_N]:
    a = np.asarray(Image.open(raw_tr / f'{s}.jpg').convert('L'), float)
    b = np.asarray(Image.open(enh_tr / f'{s}.jpg').convert('L'), float)
    if a.shape != b.shape:
        note(False, f'{s}: kích thước raw/CLAHE lệch {a.shape} vs {b.shape}')
        continue
    if np.array_equal(a, b):
        same += 1
    dloc.append(local_std(b) - local_std(a))
    dglob.append(b.std() - a.std())

note(same == 0, f'{same}/{len(dloc)} ảnh CLAHE giống hệt ảnh gốc')
note(min(dloc) > 0, f'std cục bộ tăng trên mọi ảnh: '
                    f'mean {np.mean(dloc):+.2f}, min {min(dloc):+.2f}')
print(f'         (tham khảo) global std delta: mean {np.mean(dglob):+.2f}, '
      f'{sum(d < 0 for d in dglob)}/{len(dglob)} ảnh giảm — bình thường, do Gray World')

if fail:
    print('\n' + '=' * 60)
    print('DỪNG — có kiểm tra thất bại, không đóng gói:')
    for m in fail:
        print('  - ' + m)
    print('=' * 60)
    sys.exit(1)

# ---------- BƯỚC 3: phân bố lớp theo split ----------
print('\n[3] Phân bố lớp theo split (cần cho bài báo)')
print(f'  {"lớp":<13}' + ''.join(f'{sp:>18}' for sp in SPLITS) + f'{"tổng":>10}')
for i, n in enumerate(NAMES):
    row = f'  {n:<13}'
    for sp in SPLITS:
        c, t = per[sp][i], sum(per[sp].values())
        row += f'{c:>10} ({100 * c / t:4.1f}%)'
    row += f'{sum(per[s][i] for s in SPLITS):>10}'
    print(row)

# ---------- BƯỚC 4: đóng gói phẳng ----------
print('\n[4] Đóng gói')
for sub in ['images', 'images_clahe', 'labels']:
    (OUT / sub).mkdir(parents=True, exist_ok=True)


def place(src, dst):
    """Hardlink (cùng filesystem, ~0 byte thêm); fallback copy nếu không được."""
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return 'link'
    except OSError:
        shutil.copy2(src, dst)
        return 'copy'


def only(d, stem):
    hits = sorted(d.glob(f'{stem}.*'))
    if not hits:
        sys.exit(f'Không tìm thấy ảnh cho stem "{stem}" trong {d}')
    return hits[0]


modes = collections.Counter()
for sp in SPLITS:
    for s in stems[sp]:
        src_i = only(locate(RAW, sp, 'images'), s)
        modes[place(src_i, OUT / 'images' / src_i.name)] += 1
        modes[place(locate(RAW, sp, 'labels') / f'{s}.txt',
                    OUT / 'labels' / f'{s}.txt')] += 1
        src_e = only(locate(ENH, sp, 'images'), s)
        modes[place(src_e, OUT / 'images_clahe' / src_e.name)] += 1

with open(OUT / 'split_random.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['filename', 'split'])
    w.writerows(sorted(manifest))

(OUT / 'data.yaml').write_text(
    'path: /kaggle/working/ds\n'
    'train: images/train\n'
    'val: images/val\n'
    'test: images/test\n\n'
    'nc: 4\n'
    'names:\n' + ''.join(f'  {i}: {n}\n' for i, n in enumerate(NAMES))
)

for sub in ['images', 'images_clahe', 'labels']:
    print(f'  {sub}/ -> {len(list((OUT / sub).iterdir()))} file')
print(f'  hardlink: {modes["link"]}  |  copy (fallback): {modes["copy"]}')

# ---------- BƯỚC 4b: đo trùng lặp thị giác ----------
print('\n[4b] Đo trùng lặp thị giác (dHash trên ảnh RAW)')

files = [(OUT / 'images' / f, sp) for f, sp in sorted(manifest)]
H = np.zeros((len(files), 64), dtype=np.uint8)
for i, (p, _) in enumerate(files):
    im = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if im is None:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    r = cv2.resize(im, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    H[i] = (r[:, 1:] > r[:, :-1]).ravel()
    if i % 1000 == 0:
        print(f'         hash {i}/{len(files)}', flush=True)

sp_of = np.array([sp for _, sp in files])
nm_of = np.array([p.name for p, _ in files])

pairs = []
for a in range(0, len(H), 512):
    d = (H[a:a + 512, None, :] != H[None, :, :]).sum(2)
    for i, j in zip(*np.where(d <= DHASH_THR)):
        if a + i < j:
            pairs.append((a + i, int(j), int(d[i, j])))

leak = {sp: set() for sp in SPLITS}
for i, j, _ in pairs:
    if sp_of[i] == 'train' and sp_of[j] in ('val', 'test'):
        leak[sp_of[j]].add(j)
    if sp_of[j] == 'train' and sp_of[i] in ('val', 'test'):
        leak[sp_of[i]].add(i)

# chỉ số frame liền kề: ảnh val/test có frame kề chỉ số nằm trong train
where = {p.stem: sp for p, sp in files}
adj = {}
for sp in ('val', 'test'):
    n = sum(1 for s in where if where[s] == sp and any(
        where.get(f'{int(s) + k:06d}') == 'train' for k in (-1, 1)))
    adj[sp] = n

with open(OUT / 'near_duplicate_pairs.csv', 'w', newline='') as f:
    f.write('# Trùng lặp thị giác giữa các split. dHash 9x8 (64-bit), '
            f'Hamming <= {DHASH_THR}.\n')
    f.write('# Đo trên ảnh RAW (images/). Đo trên ảnh CLAHE sẽ ra ~2% — thấp giả,\n')
    f.write('# vì CLAHE khuếch đại tương phản làm lật thêm bit trong dHash.\n')
    w = csv.writer(f)
    w.writerow(['img_a', 'split_a', 'img_b', 'split_b', 'hamming'])
    for i, j, d in pairs:
        if sp_of[i] != sp_of[j]:
            w.writerow([nm_of[i], sp_of[i], nm_of[j], sp_of[j], d])

for sp in ('val', 'test'):
    tot = EXP_IMG[sp]
    print(f'  {sp}: near-dup với train {len(leak[sp])}/{tot} '
          f'({100 * len(leak[sp]) / tot:.1f}%) | frame liền kề trong train '
          f'{adj[sp]}/{tot} ({100 * adj[sp] / tot:.1f}%)')

for label, cur, ref in [('near-dup', {s: len(leak[s]) for s in ('val', 'test')}, REF_LEAK),
                        ('frame liền kề', adj, REF_ADJ)]:
    for sp in ('val', 'test'):
        if cur[sp] != ref[sp][0]:
            print(f'  CẢNH BÁO: {label} {sp} = {cur[sp]}, lần trước {ref[sp][0]} '
                  f'— README ghi số MỚI')

pct = lambda n, sp: f'{n}/{EXP_IMG[sp]} ({100 * n / EXP_IMG[sp]:.1f}%)'
(OUT / 'README_dataset.md').write_text(f"""# URPC2020ZJ — gói dataset đã đóng băng

**{total} ảnh**, 4 lớp, split đóng băng trong `split_random.csv`.
`images/` = ảnh gốc, `images_clahe/` = cùng ảnh đó sau Gray World + CLAHE, nhãn dùng chung
(`labels/`, đã xác minh md5 giống hệt giữa hai bản).

## Split

| | train | val | test | tổng |
|---|---|---|---|---|
| ảnh | {EXP_IMG['train']} | {EXP_IMG['val']} | {EXP_IMG['test']} | {total} |
| box | {sum(per['train'].values())} | {sum(per['val'].values())} | {sum(per['test'].values())} | {sum(got)} |

Tỉ lệ 7:2:1 theo thứ tự train:test:val, random shuffle seed=42
(`split_paper_manifest.json`).

### Thứ tự lớp

`0: holothurian, 1: echinus, 2: scallop, 3: starfish` — xác minh bằng số box mỗi lớp
{got}: class 1 chiếm {100 * got[1] / sum(got):.0f}% tổng box, trong URPC2020 chỉ echinus
(cầu gai) mới áp đảo như vậy.

### Provenance

Nguồn là bộ URPC2020 7.543 ảnh (`train` 5.543 + `valid` 1.200 + `test` 800). `resplit_paper.py`
gom mẫu và dedup theo tên file; tên file trong `valid/` và `test/` **trùng với `train/`**, nên
2.000 ảnh đó bị bỏ. Tổng còn lại đúng {total} ảnh = train set chính thức của URPC2020ZJ. Đúng
kết quả, nhưng do trùng tên chứ không do chủ ý — ghi lại ở đây để ai đọc số {total} không phải
đoán nó từ đâu ra.

## Limitations — trùng lặp giữa các split

Ảnh URPC2020 là **frame trích từ video**. Split được chia ngẫu nhiên ở mức từng ảnh, nên nó
**cắt ngang các cú quay**: frame liền nhau của cùng một cảnh bị chia về hai tập khác nhau.

- **{pct(adj['val'], 'val')}** ảnh val và **{pct(adj['test'], 'test')}** ảnh test có frame liền
  kề chỉ số nằm trong tập train.
- dHash 9×8, Hamming ≤ {DHASH_THR}: **{pct(len(leak['val']), 'val')}** ảnh val và
  **{pct(len(leak['test']), 'test')}** ảnh test là near-duplicate của một ảnh train.
  Chi tiết từng cặp: `near_duplicate_pairs.csv`.

Chỉ số frame liền kề quan trọng hơn chỉ số dHash, vì nó chỉ ra **nguyên nhân** chứ không chỉ
hệ quả. Và **~10% là cận dưới, không phải con số thật**: dHash ≤ {DHASH_THR} chỉ bắt được frame
gần như y hệt; hai frame cách nhau một giây vẫn cùng cảnh, cùng con vật, mà đã trượt khỏi ngưỡng.

Số đo trên **ảnh RAW**. Đo trên ảnh CLAHE sẽ ra ~2% — thấp giả, vì CLAHE khuếch đại tương phản
làm lật thêm bit trong dHash.

Split **không** được chia lại: checkpoint hiện có đã train trên đúng split này. Cách chia sạch
là gom frame cùng cú quay thành nhóm rồi chia theo nhóm — bộ này có 4.998 nhóm (118 nhóm nhiều
frame, hai nhóm lớn nhất 188 và 159 frame).

## Dùng trên Kaggle

```python
import csv, os
from pathlib import Path
SRC = Path('/kaggle/input/<slug>')
OUT = Path('/kaggle/working/ds')
IMG = 'images_clahe'   # đổi thành 'images' cho thí nghiệm không CLAHE

for sp in ['train', 'val', 'test']:
    (OUT / 'images' / sp).mkdir(parents=True, exist_ok=True)
    (OUT / 'labels' / sp).mkdir(parents=True, exist_ok=True)

for r in csv.DictReader(open(SRC / 'split_random.csv')):
    f, sp, s = r['filename'], r['split'], Path(r['filename']).stem
    os.symlink(SRC / IMG / f, OUT / 'images' / sp / f)
    os.symlink(SRC / 'labels' / f'{{s}}.txt', OUT / 'labels' / sp / f'{{s}}.txt')
```
""")
print(f'  ghi {OUT / "near_duplicate_pairs.csv"} và {OUT / "README_dataset.md"}')

# ---------- BƯỚC 5: quét thứ tự lớp sai còn sót trong repo ----------
print('\n[5] Quét thứ tự lớp sai còn sót trong repo')
found = False
for pat in ('*.yaml', '*.yml', '*.py', '*.ipynb'):
    for y in Path('.').rglob(pat):
        if OUT in y.parents or 'site-packages' in str(y):
            continue
        try:
            t = y.read_text(errors='ignore')
        except OSError:
            continue
        if 'echinus' not in t:
            continue
        # Bỏ dòng comment trước khi so thứ tự — nếu không, một comment có nhắc
        # "echinus" đứng trên khai báo đúng sẽ bị báo sai. Với .ipynb comment nằm
        # trong chuỗi JSON nên phải bỏ cả dấu nháy đầu dòng.
        code = '\n'.join(l for l in t.split('\n')
                         if not l.strip().lstrip('"\'').lstrip().startswith('#'))
        if 'echinus' not in code:
            continue
        # sai khi echinus xuất hiện trước holothurian
        ie, ih = code.find('echinus'), code.find('holothurian')
        if ih == -1 or ie < ih:
            print(f'  CẦN SỬA: {y}')
            found = True
for pt in Path('.').rglob('*.pt'):
    try:
        import torch
        ck = torch.load(pt, map_location='cpu', weights_only=False)
        nm = getattr(ck.get('model'), 'names', None)
        if isinstance(nm, dict) and nm.get(0) != 'holothurian' and 'echinus' in nm.values():
            print(f'  CẦN SỬA (checkpoint): {pt} -> {nm}')
            found = True
    except Exception:
        pass
if not found:
    print('  (không còn nơi nào)')

print('\n' + ('=' * 60))
if fail:
    print('THẤT BẠI: ' + '; '.join(fail))
else:
    print('TẤT CẢ KIỂM TRA ĐỀU ĐẠT (chỉ trùng tên file — '
          'xem near_duplicate_pairs.csv cho trùng lặp thị giác)')
print('=' * 60)
