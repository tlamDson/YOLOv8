#!/usr/bin/env python3
"""
Kiem tra ro ri du lieu (data leakage) giua cac tap train / val / test
cua mot dataset anh dinh dang YOLO.

Boi canh: URPC2020 gom cac frame trich tu video. Neu chia ngau nhien o muc
tung anh, cac frame lien tiep cua cung mot cu quay se bi tach ra hai ben
train va test -> mo hinh "da nhin thay" anh test khi huan luyen -> mAP bi
thoi phong.

Script nay do hai chi so doc lap:
  1. Near-duplicate: bam anh bang dHash 64-bit, dem so anh val/test co mot
     anh train giong gan het (khoang cach Hamming nho).
  2. Frame lien ke: dem so anh val/test co chi so file lien ke (n-1 hoac n+1)
     nam trong train. Chi so file cua URPC2020 di theo thu tu thoi gian.

CACH DUNG
  pip install numpy pillow
  python check_leak.py /duong/dan/toi/dataset

Ho tro ca hai bo cuc thu muc:
  <root>/train/images/*.jpg          va   <root>/images/train/*.jpg
  <root>/val/images/*.jpg                 <root>/images/val/*.jpg

LUU Y QUAN TRONG
  Chay tren ANH GOC (chua qua CLAHE hay tang cuong tuong phan).
  CLAHE khuech dai tuong phan cuc bo -> lat them bit trong dHash ->
  khoang cach Hamming tang gia -> ket qua bao it ro ri hon thuc te.
"""

import argparse
import sys
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError:
    sys.exit('Thieu thu vien. Chay: pip install numpy pillow')

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp'}
THRESHOLDS = [0, 2, 4, 6, 8]


def find_split_dir(root: Path, split: str):
    """Tra ve thu muc chua anh cua mot split, ho tro nhieu bo cuc."""
    for cand in (root / split / 'images', root / 'images' / split, root / split):
        if cand.is_dir() and any(f.suffix.lower() in IMG_EXT for f in cand.iterdir()):
            return cand
    return None


def dhash(path: Path, size: int = 8):
    """dHash 64-bit: so sanh do sang cac pixel ke nhau theo hang."""
    img = Image.open(path).convert('L').resize((size + 1, size))
    a = np.asarray(img, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())


def popcount_rows(mat, vec):
    """So bit khac nhau giua tung hang cua mat va vector vec."""
    return np.unpackbits(np.bitwise_xor(mat, vec), axis=-1).sum(-1)


def frame_index(path: Path):
    """Lay cum chu so cuoi cung trong ten file lam chi so frame."""
    digits, cur = [], ''
    for ch in path.stem:
        if ch.isdigit():
            cur += ch
        elif cur:
            digits.append(cur)
            cur = ''
    if cur:
        digits.append(cur)
    return int(digits[-1]) if digits else None


def main():
    ap = argparse.ArgumentParser(description='Kiem tra ro ri giua cac tap du lieu')
    ap.add_argument('root', type=Path, help='Thu muc goc cua dataset')
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'test'],
                    help="Ten cac split, mac dinh: train val test (dung 'valid' neu can)")
    ap.add_argument('--report-threshold', type=int, default=6,
                    help='Nguong Hamming dung cho ket luan (mac dinh 6)')
    ap.add_argument('--examples', type=int, default=10,
                    help='So cap vi du in ra')
    args = ap.parse_args()

    if not args.root.is_dir():
        sys.exit(f'Khong tim thay thu muc: {args.root}')

    train_name, query_names = args.splits[0], args.splits[1:]

    # ---------- doc anh va bam ----------
    files, hashes = {}, {}
    print(f'\nDataset: {args.root.resolve()}\n')
    for sp in args.splits:
        d = find_split_dir(args.root, sp)
        if d is None:
            sys.exit(f'Khong tim thay thu muc anh cua split "{sp}" trong {args.root}')
        fs = sorted(f for f in d.iterdir() if f.suffix.lower() in IMG_EXT)
        print(f'  bam {len(fs):5d} anh tu {d} ...', flush=True)
        files[sp] = fs
        hashes[sp] = np.stack([dhash(f) for f in fs])

    total = sum(len(v) for v in files.values())
    print(f'\nTong cong {total} anh.\n')

    # ---------- 1. near-duplicate ----------
    print('=' * 68)
    print('CHI SO 1 - NEAR-DUPLICATE (dHash 64-bit, so voi tap train)')
    print('=' * 68)
    print(f'\n{"nguong Hamming":<18}' + ''.join(f'{sp:>22}' for sp in query_names))

    best_match = {}
    for sp in query_names:
        dists, idxs = [], []
        for i in range(len(hashes[sp])):
            d = popcount_rows(hashes[train_name], hashes[sp][i])
            j = int(d.argmin())
            dists.append(int(d[j]))
            idxs.append(j)
        best_match[sp] = (np.array(dists), idxs)

    for t in THRESHOLDS:
        row = f'  <= {t:<13}'
        for sp in query_names:
            d = best_match[sp][0]
            n = int((d <= t).sum())
            row += f'{n:>12} / {len(d):<4} ({100*n/len(d):4.1f}%)'
        print(row)

    T = args.report_threshold
    print(f'\nVi du cac cap trung o nguong <= {T}:')
    for sp in query_names:
        d, idxs = best_match[sp]
        hits = [i for i in range(len(d)) if d[i] <= T]
        print(f'\n  [{sp}] {len(hits)} cap')
        for i in hits[:args.examples]:
            print(f'    {files[sp][i].name:>16}  <->  '
                  f'{files[train_name][idxs[i]].name:<16} (hamming={d[i]})')

    # ---------- 2. frame lien ke ----------
    print('\n' + '=' * 68)
    print('CHI SO 2 - FRAME LIEN KE (chi so file canh nhau nam trong train)')
    print('=' * 68 + '\n')

    train_idx = {frame_index(f) for f in files[train_name]}
    train_idx.discard(None)
    adjacency = {}
    for sp in query_names:
        v = [frame_index(f) for f in files[sp]]
        v = [n for n in v if n is not None]
        if not v:
            print(f'  [{sp}] khong doc duoc chi so tu ten file - bo qua')
            continue
        adj = sum(1 for n in v if (n - 1) in train_idx or (n + 1) in train_idx)
        adjacency[sp] = 100 * adj / len(v)
        print(f'  {sp:<6} {adj:>5} / {len(v):<5} = {adjacency[sp]:5.1f}%')

    # ---------- ket luan ----------
    print('\n' + '=' * 68)
    print('KET LUAN')
    print('=' * 68 + '\n')

    worst_dup = max(100 * (best_match[sp][0] <= T).sum() / len(best_match[sp][0])
                    for sp in query_names)
    worst_adj = max(adjacency.values()) if adjacency else 0.0

    if worst_dup < 2 and worst_adj < 20:
        verdict = 'SACH - split khong co dau hieu ro ri dang ke.'
    elif worst_dup < 10 and worst_adj < 50:
        verdict = ('RO RI NHE - can neu trong phan Limitations. '
                   'Ket qua mAP hoi lac quan.')
    else:
        verdict = ('RO RI NANG - split ngau nhien o muc tung anh tren du lieu '
                   'video. Nen chia lai theo cu quay (group / shot-wise split), '
                   'hoac bat buoc phai cong bo muc ro ri kem ket qua.')

    print(f'  Near-duplicate (<= {T}) cao nhat : {worst_dup:.1f}%')
    print(f'  Frame lien ke cao nhat           : {worst_adj:.1f}%')
    print(f'\n  {verdict}\n')

    if worst_adj > 50:
        print('  Ghi chu: chi so frame lien ke quan trong hon chi so dHash.')
        print('  dHash <= 6 chi bat duoc frame gan nhu y het. Hai frame cach')
        print('  nhau mot giay van cung canh, cung vat the, nhung da truot khoi')
        print('  nguong. Nen con so near-duplicate la CAN DUOI cua muc ro ri.\n')


if __name__ == '__main__':
    main()
