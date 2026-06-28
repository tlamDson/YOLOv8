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
│   ├── clahe.py                          # Gray World + CLAHE -> data/URPC2020_CLAHE
│   └── create_yaml.py                    # tạo data/URPC2020_CLAHE/data.yaml
└── data/                                 # (gitignored) toàn bộ dữ liệu
    ├── URPC2020/                         # raw - bạn tự đặt vào (train/valid/test)
    ├── URPC2020_YOLO/                    # sinh ra: cấu trúc chuẩn YOLO
    └── URPC2020_CLAHE/                   # sinh ra: ảnh đã tăng cường + data.yaml
```

Lưu ý thứ tự lớp đúng theo dataset là: `holothurian, echinus, scallop, starfish`.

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

2. **Chuẩn hoá sang cấu trúc YOLO (`data/URPC2020_YOLO`):**
   ```bash
   mkdir -p data/URPC2020_YOLO/images/{train,val,test} data/URPC2020_YOLO/labels/{train,val,test}
   cp data/URPC2020/train/images/* data/URPC2020_YOLO/images/train/
   cp data/URPC2020/train/labels/* data/URPC2020_YOLO/labels/train/
   cp data/URPC2020/valid/images/* data/URPC2020_YOLO/images/val/
   cp data/URPC2020/valid/labels/* data/URPC2020_YOLO/labels/val/
   cp data/URPC2020/test/images/*  data/URPC2020_YOLO/images/test/
   cp data/URPC2020/test/labels/*  data/URPC2020_YOLO/labels/test/
   ```

3. **Tiền xử lý tăng cường ảnh** (Color Correction + CLAHE) → `data/URPC2020_CLAHE`:
   ```bash
   python preprocessing_data/clahe.py
   ```

4. **Tạo file cấu hình `data/URPC2020_CLAHE/data.yaml`:**
   ```bash
   python preprocessing_data/create_yaml.py
   ```



### Bước 3: Huấn luyện mô hình
File `yolov8n_p2.yaml` đã được tạo sẵn. File này định nghĩa lại kiến trúc Backbone và Head của YOLOv8n, bổ sung thêm nhánh P2 giúp model nhạy bén hơn với các đối tượng kích thước siêu nhỏ.
Chạy file `train.py` để bắt đầu quá trình đào tạo. Cấu hình đào tạo mặc định đang được đặt ở 100 epochs, batch size 16, ảnh đầu vào 960x960.
```bash
python train.py
```

Kết quả (weights và biểu đồ huấn luyện) sẽ được lưu tự động trong thư mục `runs/detect/uav_model`.
