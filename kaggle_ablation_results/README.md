# Kết quả ablation — URPC2020

Toàn bộ checkpoint và số liệu của các thí nghiệm trên URPC2020ZJ (5.543 ảnh, 4 lớp).
Mỗi thư mục con là một cấu hình, gồm `best_*.pt`, `*_results.csv` (metric từng epoch),
`*_results.png`, `*_args.yaml` (config đầy đủ) và các đường cong P/R/F1/PR + confusion matrix.

## Cấu hình chung của mọi run

Giống hệt nhau, để so sánh công bằng — chỉ khác đúng biến đang được khảo sát:

```
epochs=100  batch=16  imgsz=960  optimizer=AdamW  seed=0  amp=True
pretrained=yolov8s.pt   split: 3861 train / 590 val / 1092 test (seed=42)
```

## Kết quả (tại best epoch, đo trên split val)

| Cấu hình | Tiền xử lý | Kiến trúc | Loss | mAP50 | mAP50-95 | P | R |
|---|---|---|---|---|---|---|---|
| `yolov8s/baseline` | ảnh gốc | yolov8s | CIoU | **0.8520** | **0.5000** | 0.8308 | **0.7913** |
| `yolov8s/baseline_wiou` | ảnh gốc | yolov8s | WIoUv3 | 0.8515 | 0.4970 | **0.8493** | 0.7698 |
| `yolov8s/p2` | ảnh gốc | yolov8s-P2 | CIoU | 0.8492 | 0.4990 | 0.8326 | 0.7778 |
| `yolov8s/clahe` | GrayWorld+CLAHE | yolov8s | CIoU | 0.8461 | 0.4931 | 0.8351 | 0.7662 |
| `yolov8s/clahe_p2` | GrayWorld+CLAHE | yolov8s-P2 | CIoU | 0.8392 | 0.4861 | 0.8211 | 0.7772 |

Baseline đo thêm trên split `test` (1.092 ảnh): mAP50 **0.8370**, mAP50-95 0.4928 — thấp hơn số
val 1,6 điểm, vì best epoch được chọn theo val nên số val có thiên vị lạc quan.

## Đọc bảng này cần biết ba điều

1. **Split có rò rỉ nặng.** Ảnh URPC2020 là frame trích từ video; split ngẫu nhiên ở mức từng ảnh
   khiến **90,0% ảnh val và 89,3% ảnh test có frame liền kề nằm trong train**
   (`tools/check_leak.py`). Mọi con số mAP ở đây đều bị thổi phồng như nhau — dùng để **so sánh
   tương đối giữa các cấu hình**, không phải hiệu năng thật trên dữ liệu mới.

2. **Mỗi cấu hình chỉ chạy một lần.** Chênh lệch dưới ~1 điểm mAP nằm trong biên độ nhiễu tự
   nhiên giữa hai lần train, không kết luận được là khác biệt có ý nghĩa.

3. **Kết quả 2×2 là kết quả âm.** CLAHE+P2 — chính là cấu hình theo paper — xếp cuối, thấp hơn
   baseline 1,3 điểm mAP50. Không thành phần nào (CLAHE, P2, hay kết hợp) cải thiện được so với
   baseline trên split này. Nhiều khả năng vì split rò rỉ đã đẩy baseline lên sát trần, không còn
   chỗ cho cải tiến phát huy.

WIoUv3 hoà với baseline về mAP cuối nhưng **hội tụ nhanh hơn hẳn** (epoch 10: 0.701 vs 0.577;
đạt đỉnh ở epoch 76 thay vì 89) và đánh đổi Precision cao hơn 1,9 điểm lấy Recall thấp hơn 2,1 điểm.

## Dùng checkpoint

```python
from ultralytics import YOLO

m = YOLO('kaggle_ablation_results/yolov8s/baseline/best_baseline_urpc2020zj.pt')
m.val(data='data/URPC2020_CLAHE/data.yaml', split='test', imgsz=960)
m.predict('anh_cua_ban.jpg', imgsz=960)
```

Thứ tự lớp trong checkpoint: `0: holothurian, 1: echinus, 2: scallop, 3: starfish`.
Các checkpoint dùng ảnh gốc (`baseline`, `baseline_wiou`, `p2`) nên **không** cần chạy CLAHE
trước khi predict; hai checkpoint còn lại được train trên ảnh đã qua Gray World + CLAHE
(`preprocessing_data/clahe.py`), muốn đúng phân phối train thì phải tiền xử lý ảnh đầu vào tương ứng.

`yolov8n/` và các thư mục rỗng (`clahe_p2_wiou`, `p2_ext50`) là chỗ dành sẵn cho các run chưa chạy xong.
