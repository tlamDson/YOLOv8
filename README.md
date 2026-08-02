# YOLOv8 with P2 Branch for URPC2020

Dự án này sử dụng kiến trúc mạng YOLOv8 đã được tinh chỉnh (thêm nhánh phát hiện P2 cho các vật thể có kích thước nhỏ) để nhận diện các sinh vật dưới nước trong tập dữ liệu URPC 2020. Dự án cũng đi kèm với các bước tiền xử lý dữ liệu mạnh mẽ bao gồm cân bằng màu sắc (Color Correction) và tăng cường độ tương phản (CLAHE) để cải thiện chất lượng ảnh dưới nước.

## Cấu trúc thư mục

Toàn bộ dữ liệu nằm trong thư mục `data/` và **không** được commit lên git (xem `.gitignore`). Người dùng tự đặt dataset vào `data/URPC2020`.

```
YOLOv_with_P2/
├── environment.yml / requirements.txt   # môi trường
├── yolov8n_p2.yaml                       # kiến trúc YOLOv8n + nhánh P2
├── train.py                              # script huấn luyện
├── preprocessing_data/
│   ├── resplit_paper.py                  # chia split 7:2:1 (seed=42) -> data/URPC2020_YOLO
│   ├── clahe.py                          # Gray World + CLAHE -> data/URPC2020_CLAHE
│   ├── create_yaml.py                    # tạo data/URPC2020_CLAHE/data.yaml
│   └── scripts.sh                        # pipeline đầy đủ, đúng thứ tự
├── tools/
│   ├── freeze_and_pack.py                # kiểm tra toàn vẹn + đóng gói phẳng cho Kaggle
│   ├── make_kaggle_zip.py                # zip gói đã đóng băng
│   ├── fix_checkpoint_names.py           # sửa tên lớp baked trong checkpoint
│   └── reval_per_class.py                # xuất lại bảng per-class (không train lại)
└── data/                                 # (gitignored) toàn bộ dữ liệu
    ├── URPC2020/                         # raw - bạn tự đặt vào (train/valid/test)
    ├── URPC2020_YOLO/                    # sinh ra: split 7:2:1, ảnh gốc
    ├── URPC2020_CLAHE/                   # sinh ra: ảnh đã tăng cường + data.yaml
    └── URPC2020ZJ_pack/                  # sinh ra: gói phẳng + manifest cho Kaggle
```

## Dataset

**URPC2020ZJ train set chính thức: 5.543 ảnh, 41.441 bounding box, 4 lớp.**

| | train | val | test | tổng |
|---|---|---|---|---|
| ảnh | 3.861 | 590 | 1.092 | 5.543 |
| box | 28.604 | 4.553 | 8.284 | 41.441 |

Tỉ lệ 7:2:1 theo thứ tự **train : test : val**, random shuffle seed=42. Split được đóng băng
trong `data/URPC2020ZJ_pack/split_random.csv` và `URPC2020_YOLO/split_paper_manifest.json`.

Tập test 2.000 ảnh của competition không có nhãn công khai, nên 5.543 ảnh này được tự chia
thành train/val/test — đây là cách làm chuẩn, không phải thiếu dữ liệu.

Thứ tự lớp đúng theo dataset là `0: holothurian, 1: echinus, 2: scallop, 3: starfish` — xác minh
bằng số box mỗi lớp `5537 / 22343 / 6720 / 6841`: class 1 chiếm 54% tổng box, trong URPC2020 chỉ
echinus (cầu gai) mới áp đảo như vậy. **Đừng đổi thứ tự này** — nó khớp chỉ số trong file nhãn.

Giới hạn của split (frame video bị chia ngẫu nhiên ở mức từng ảnh) được ghi trong
`data/URPC2020ZJ_pack/README_dataset.md`, cần nêu trong bài báo.

## Hướng dẫn cài đặt và chạy dự án

### Bước 1: Cài đặt môi trường

Khuyến nghị dùng môi trường Conda riêng để dễ tái lập trên máy khác.

1. Tạo môi trường:
```bash
conda env create -f environment.yml
conda activate yolov8-p2
```
2. Cài `torch` + `torchvision` theo CUDA của GPU (cài RIÊNG, không nằm trong requirements). Ví dụ cho CUDA 12.4 (đã test trên RTX 4060):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
Nếu GPU/CUDA khác, đổi `cu124` cho phù hợp (xem https://pytorch.org). Kiểm tra:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

(Hoặc không dùng conda thì: tạo venv rồi `pip install -r requirements.txt` và cài torch như trên.)

### Bước 2: Chuẩn bị dữ liệu

Chạy mọi lệnh từ thư mục gốc của repo.

1. **Đặt dataset:** copy/giải nén dataset URPC2020 vào `data/URPC2020` với cấu trúc:
   ```
   data/URPC2020/{train,valid,test}/{images,labels}
   ```

2. **Chia split 7:2:1 sang cấu trúc YOLO (`data/URPC2020_YOLO`):**
   ```bash
   python preprocessing_data/resplit_paper.py --source data/URPC2020 --output data/URPC2020_YOLO
   ```
   Script gom mẫu và dedup theo tên file. Tên file trong `valid/` và `test/` của bộ raw **trùng
   với `train/`**, nên 2.000 ảnh đó bị bỏ và tổng còn đúng 5.543 = train set chính thức của
   URPC2020ZJ. Nó ghi kèm `split_paper_manifest.json` (seed, source, danh sách stem từng split).

   > **Không chạy lại bước này nếu đã có checkpoint.** Split hiện tại đã đóng băng trong
   > `data/URPC2020ZJ_pack/split_random.csv`; chia lại sẽ làm mất khả năng đối chiếu với mọi
   > kết quả đã có. Muốn dựng lại đúng split cũ thì đọc CSV đó, đừng chạy `resplit_paper.py`.

3. **Tiền xử lý tăng cường ảnh** (Color Correction + CLAHE) → `data/URPC2020_CLAHE`:
   ```bash
   python preprocessing_data/clahe.py
   ```

4. **Tạo file cấu hình `data/URPC2020_CLAHE/data.yaml`:**
   ```bash
   python preprocessing_data/create_yaml.py
   ```

5. **Kiểm tra toàn vẹn + đóng gói cho Kaggle:**
   ```bash
   python tools/freeze_and_pack.py     # phải ra "TẤT CẢ KIỂM TRA ĐỀU ĐẠT"
   python tools/make_kaggle_zip.py     # -> data/URPC2020ZJ_pack.zip
   ```
   `freeze_and_pack.py` đối chiếu số ảnh, số box mỗi lớp, nhãn raw ↔ CLAHE, manifest, và có gate
   xác minh CLAHE thật sự được áp dụng. Bất kỳ dòng `FAIL` nào cũng phải dừng lại điều tra —
   đừng chạy tiếp. Gói giữ cả `images/` (gốc) và `images_clahe/`, nên đổi biến `IMG` trong
   notebook là chuyển được giữa thí nghiệm có và không có CLAHE trên cùng một dataset đã upload.

### Bước 3: Huấn luyện mô hình
File `yolov8n_p2.yaml` đã được tạo sẵn. File này định nghĩa lại kiến trúc Backbone và Head của YOLOv8n, bổ sung thêm nhánh P2 giúp model nhạy bén hơn với các đối tượng kích thước siêu nhỏ.
Chạy file `train.py` để bắt đầu quá trình đào tạo. Cấu hình đào tạo mặc định đang được đặt ở 100 epochs, batch size 16, ảnh đầu vào 960x960.
```bash
python train.py
```

Kết quả (weights và biểu đồ huấn luyện) sẽ được lưu tự động trong `runs/detect/full_p2_s_paper`
(tên run đặt ở `train.py`).

### Bước 4: Đánh giá — xuất bảng per-class

```bash
python tools/reval_per_class.py
```

Ultralytics lấy tên lớp từ **model**, không từ `data.yaml`
(`models/yolo/detect/val.py` → `self.names = model.names`). Nên nếu checkpoint có tên lớp sai
baked bên trong thì sửa `data.yaml` không đủ — phải override `model.model.names` trước khi gọi
`.val()`, hoặc chạy `tools/fix_checkpoint_names.py` để sinh ra một checkpoint có tên đúng.

Kết quả trên `split=test` với `best_p2s_urpc2020_fixednames.pt`:

| lớp | AP50 | AP50-95 |
|---|---|---|
| holothurian | 0,7263 | 0,3916 |
| echinus | 0,8928 | 0,4967 |
| scallop | 0,8056 | 0,5043 |
| starfish | 0,8665 | 0,5275 |
| **mAP** | **0,8228** | **0,4800** |

`holothurian` thấp nhất — khớp literature, và là phép kiểm tra chéo rằng thứ tự lớp đã đúng.

> `runs/detect/val_STALE_WRONGNAMES/` là kết quả cũ, đã render với **tên lớp sai**. Giữ lại để
> đối chiếu, **không dùng hình từ thư mục đó cho bài báo.**
