"""
Re-split URPC2020 theo paper (Chương III):
  - Random shuffle (seed cố định)
  - Tỉ lệ 7:2:1  ->  train : test : val
  - Paper (7649 ảnh): 5328 / 1507 / 814

Nguồn ảnh+label gom từ toàn bộ train/valid/test hiện có.
Nếu tổng ảnh != 7649, chia theo đúng tỉ lệ paper trên số ảnh thực tế.

Sau khi chạy:
  python preprocessing_data/resplit_paper.py
  python preprocessing_data/clahe.py
  python preprocessing_data/create_yaml.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

# Paper: URPC2020 random 7:2:1 trên 7649 ảnh
PAPER_TRAIN = 5328
PAPER_TEST = 1507
PAPER_VAL = 814
PAPER_TOTAL = PAPER_TRAIN + PAPER_TEST + PAPER_VAL  # 7649
DEFAULT_SEED = 42

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "test", "val")


def _find_source_roots(source: Path) -> list[tuple[str, Path, Path]]:
    """Trả về [(split_name, images_dir, labels_dir), ...]."""
    # YOLO layout: images/train + labels/train
    yolo = [
        ("train", source / "images" / "train", source / "labels" / "train"),
        ("val", source / "images" / "val", source / "labels" / "val"),
        ("test", source / "images" / "test", source / "labels" / "test"),
    ]
    if all(img.is_dir() and lbl.is_dir() for _, img, lbl in yolo):
        return yolo

    # Raw URPC layout: train/valid/test mỗi folder có images/ + labels/
    raw = [
        ("train", source / "train" / "images", source / "train" / "labels"),
        ("val", source / "valid" / "images", source / "valid" / "labels"),
        ("test", source / "test" / "images", source / "test" / "labels"),
    ]
    if all(img.is_dir() and lbl.is_dir() for _, img, lbl in raw):
        return raw

    raise FileNotFoundError(
        f"Không nhận diện cấu trúc dataset tại {source}. "
        "Cần URPC2020_YOLO (images/labels) hoặc URPC2020 gốc (train/valid/test)."
    )


def collect_samples(source: Path) -> list[dict]:
    """Gom tất cả cặp (image, label) unique theo stem."""
    samples: dict[str, dict] = {}

    for split_name, img_dir, lbl_dir in _find_source_roots(source):
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            stem = img_path.stem
            lbl_path = lbl_dir / f"{stem}.txt"
            if not lbl_path.is_file():
                print(f"  [skip] thiếu label: {img_path.name}")
                continue
            if stem in samples:
                continue
            samples[stem] = {
                "stem": stem,
                "image": str(img_path.resolve()),
                "label": str(lbl_path.resolve()),
                "orig_split": split_name,
            }

    return list(samples.values())


def paper_split_counts(n: int) -> tuple[int, int, int]:
    """Tính số lượng train/test/val theo tỉ lệ paper."""
    if n <= 0:
        raise ValueError("Không có ảnh để split.")

    if n >= PAPER_TOTAL:
        return PAPER_TRAIN, PAPER_TEST, PAPER_VAL

    # Giữ đúng tỉ lệ 5328:1507:814 khi thiếu ảnh so với paper
    n_train = round(n * PAPER_TRAIN / PAPER_TOTAL)
    n_test = round(n * PAPER_TEST / PAPER_TOTAL)
    n_val = n - n_train - n_test
    return n_train, n_test, n_val


def prepare_output_dirs(output: Path) -> None:
    for split in SPLITS:
        shutil.rmtree(output / "images" / split, ignore_errors=True)
        shutil.rmtree(output / "labels" / split, ignore_errors=True)
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)


def copy_split(items: list[dict], split: str, output: Path) -> None:
    img_out = output / "images" / split
    lbl_out = output / "labels" / split
    for item in items:
        src_img = Path(item["image"])
        shutil.copy2(src_img, img_out / src_img.name)
        shutil.copy2(item["label"], lbl_out / f"{item['stem']}.txt")


def run(
    source: Path,
    output: Path,
    seed: int = DEFAULT_SEED,
    dry_run: bool = False,
) -> dict:
    print(f"Nguồn : {source.resolve()}")
    print(f"Đích  : {output.resolve()}")
    print(f"Seed  : {seed}")

    samples = collect_samples(source)
    n = len(samples)
    n_train, n_test, n_val = paper_split_counts(n)

    print(f"\nTổng ảnh unique : {n}")
    print(f"Paper mục tiêu  : {PAPER_TOTAL} (5328 / 1507 / 814)")
    if n != PAPER_TOTAL:
        print(f"  ⚠ Khác paper {PAPER_TOTAL - n:+d} ảnh — chia theo tỉ lệ 7:2:1 trên {n} ảnh")
        print("    (Bộ hiện tại có thể chỉ 5543 ảnh unique; val/test gốc trùng tên với train)")
    print(f"Split sẽ tạo     : train={n_train}, test={n_test}, val={n_val}")

    rng = random.Random(seed)
    rng.shuffle(samples)

    partitioned = {
        "train": samples[:n_train],
        "test": samples[n_train : n_train + n_test],
        "val": samples[n_train + n_test :],
    }

    manifest = {
        "seed": seed,
        "source": str(source.resolve()),
        "output": str(output.resolve()),
        "paper_target": {
            "total": PAPER_TOTAL,
            "train": PAPER_TRAIN,
            "test": PAPER_TEST,
            "val": PAPER_VAL,
        },
        "actual": {
            "total": n,
            "train": len(partitioned["train"]),
            "test": len(partitioned["test"]),
            "val": len(partitioned["val"]),
        },
        "splits": {
            split: [item["stem"] for item in partitioned[split]]
            for split in SPLITS
        },
    }

    if dry_run:
        print("\n[dry-run] Không ghi file.")
        return manifest

    prepare_output_dirs(output)
    for split in SPLITS:
        print(f"  Copy {split}: {len(partitioned[split])} ảnh...")
        copy_split(partitioned[split], split, output)

    manifest_path = output / "split_paper_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\nManifest: {manifest_path}")
    print("Xong. Chạy tiếp: python preprocessing_data/clahe.py")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-split URPC2020 theo paper 7:2:1")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/URPC2020"),
        help="Dataset gốc (URPC2020 hoặc URPC2020_YOLO)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/URPC2020_YOLO"),
        help="Thư mục YOLO output sau khi split",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.source.exists():
        fallback = Path("data/URPC2020_YOLO")
        if fallback.exists():
            print(f"Không thấy {args.source}, dùng {fallback}")
            args.source = fallback
        else:
            raise FileNotFoundError(f"Không tìm thấy nguồn: {args.source}")

    run(args.source, args.output, seed=args.seed, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
