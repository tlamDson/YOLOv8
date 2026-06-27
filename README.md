# YOLOv8 with P2 Branch for URPC2020

Dự án này sử dụng kiến trúc mạng YOLOv8 đã được tinh chỉnh (thêm nhánh phát hiện P2 cho các vật thể có kích thước nhỏ) để nhận diện các sinh vật dưới nước trong tập dữ liệu URPC 2020. Dự án cũng đi kèm với các bước tiền xử lý dữ liệu mạnh mẽ bao gồm cân bằng màu sắc (Color Correction) và tăng cường độ tương phản (CLAHE) để cải thiện chất lượng ảnh dưới nước.

## Cấu trúc thư mục

- `URPC2020.zip`: File chứa tập dữ liệu gốc.
- `preprocessing_data/scripts.sh`: Script giải nén và chuyển đổi cấu trúc thư mục dữ liệu sang chuẩn YOLO (`URPC2020_YOLO`).
- `preprocessing_data/clahe.py`: Script áp dụng thuật toán Gray World (phiên bản giới hạn) và CLAHE để cải thiện chất lượng ảnh, sau đó lưu vào thư mục `URPC2020_CLAHE`.
- `preprocessing_data/create_yaml.py`: Tạo file cấu hình `data.yaml` định nghĩa các lớp nhãn (echinus, starfish, holothurian, scallop).
- `train.py`: File code chính dùng để huấn luyện mô hình.
- `requirements.txt`: Danh sách các thư viện cần thiết.

## Hướng dẫn cài đặt và chạy dự án

### Bước 1: Cài đặt các thư viện cần thiết
Đảm bảo bạn đã cài đặt Python. Cài đặt các thư viện phụ thuộc bằng lệnh:
```bash
pip install -r requirements.txt
```

### Bước 2: Chuẩn bị dữ liệu
1. **Giải nén và cấu trúc dữ liệu:**
   Đầu tiên, bạn cần chạy bash script để giải nén file `URPC2020.zip` và sắp xếp ảnh, nhãn vào các thư mục theo chuẩn của YOLO:
   ```bash
   cd preprocessing_data
   bash scripts.sh
   cd ..
   ```

2. **Tiền xử lý tăng cường ảnh:**
   Chạy script `clahe.py` để áp dụng cân bằng trắng (Color Correction) và thuật toán CLAHE lên các ảnh trong tập dữ liệu. Dữ liệu đầu ra sẽ nằm ở thư mục `URPC2020_CLAHE`:
   ```bash
   python preprocessing_data/clahe.py
   ```

3. **Tạo file cấu hình dữ liệu:**
   Chạy script để tạo file `data.yaml` nằm trong thư mục `URPC2020_CLAHE`:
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
