# Kết quả ablation — URPC2020

Toàn bộ checkpoint và số liệu của các thí nghiệm trên URPC2020ZJ (5.543 ảnh, 4 lớp).
Mỗi thư mục con là một cấu hình và có **cùng một bộ file, cùng quy ước tên** — mọi file đều mang
tiền tố là tên run (`<run>_...`), trừ checkpoint đặt là `best_<run>_urpc2020zj.pt`:

```
<run>_args.yaml                        config đầy đủ của lần train
<run>_results.csv                      metric từng epoch
<run>_results.png                      biểu đồ loss/metric
<run>_BoxP_curve.png  <run>_BoxR_curve.png
<run>_BoxF1_curve.png <run>_BoxPR_curve.png
<run>_confusion_matrix.png  <run>_confusion_matrix_normalized.png
best_<run>_urpc2020zj.pt               checkpoint best epoch
```

## Cấu hình chung của mọi run

Giống hệt nhau, để so sánh công bằng — chỉ khác đúng biến đang được khảo sát:

```
epochs=100  batch=16  imgsz=960  optimizer=AdamW  seed=0  amp=True
pretrained=yolov8s.pt   split: 3861 train / 590 val / 1092 test (seed=42)
```

`yolov8n/baseline` dùng `pretrained=yolov8n.pt`, mọi tham số còn lại y hệt.

## Kết quả (tại best epoch theo mAP50, đo trên split val)

| Cấu hình | Tiền xử lý | Kiến trúc | Loss | best ep | mAP50 | mAP50-95 | P | R |
|---|---|---|---|---|---|---|---|---|
| `yolov8s/baseline` | ảnh gốc | yolov8s | CIoU | 89 | **0.8520** | **0.5000** | 0.8308 | **0.7913** |
| `yolov8s/baseline_wiou` | ảnh gốc | yolov8s | WIoUv3 | 76 | 0.8515 | 0.4970 | **0.8493** | 0.7698 |
| `yolov8s/p2` | ảnh gốc | yolov8s-P2 | CIoU | 90 | 0.8492 | 0.4990 | 0.8326 | 0.7778 |
| `yolov8s/clahe` | GrayWorld+CLAHE | yolov8s | CIoU | 83 | 0.8461 | 0.4931 | 0.8351 | 0.7662 |
| `yolov8n/baseline` | ảnh gốc | yolov8n | CIoU | 87 | 0.8445 | 0.4895 | 0.8265 | 0.7734 |
| `yolov8s/clahe_p2` | GrayWorld+CLAHE | yolov8s-P2 | CIoU | 85 | 0.8392 | 0.4861 | 0.8211 | 0.7772 |
| `yolov8s/clahe_p2_wiou` | GrayWorld+CLAHE | yolov8s-P2 | WIoUv3 | 87 | 0.8391 | 0.4821 | 0.8221 | 0.7673 |

### Chi phí tính toán (đo trực tiếp từ checkpoint)

| Kiến trúc | Params | GFLOPs @640 | GFLOPs @960 |
|---|---|---|---|
| yolov8n | 3,01 M | 8,2 | 18,4 |
| yolov8s | 11,14 M | 28,7 | 64,5 |
| yolov8s-P2 | 10,98 M | 37,6 | **84,6** |

Nhánh P2 **giảm nhẹ số tham số** (−0,16 M, do neck được dựng lại) nhưng **tăng 31% FLOPs**, vì nó
thêm một đầu detect ở feature map độ phân giải P2/4. Đây là chi phí thật của P2: compute, không
phải params. Con số yolov8n (3,01 M / 8,2 GFLOPs @640) trùng khít với giá trị BSE-YOLO công bố,
xác nhận cách đo ở đây khớp quy ước trong literature.

Best epoch chọn theo **mAP50**. Lưu ý `best_*.pt` mà Ultralytics lưu lại chọn theo *fitness*
(`0.1·mAP50 + 0.9·mAP50-95`), nên với `baseline_wiou` và `clahe_p2` epoch trong bảng không trùng
epoch của checkpoint — muốn số khớp tuyệt đối thì phải val lại từ checkpoint.

Baseline đo thêm trên split `test` (1.092 ảnh): mAP50 **0.8370**, mAP50-95 0.4928 — thấp hơn số
val 1,6 điểm, vì best epoch được chọn theo val nên số val có thiên vị lạc quan.

## Đọc bảng này cần biết bốn điều

1. **Split có rò rỉ nặng.** Ảnh URPC2020 là frame trích từ video; split ngẫu nhiên ở mức từng ảnh
   khiến **90,0% ảnh val và 89,3% ảnh test có frame liền kề nằm trong train**
   (`tools/check_leak.py`). Mọi con số mAP ở đây đều bị thổi phồng như nhau — dùng để **so sánh
   tương đối giữa các cấu hình**, không phải hiệu năng thật trên dữ liệu mới.

2. **Mỗi cấu hình chỉ chạy một lần.** Chênh lệch dưới ~1 điểm mAP nằm trong biên độ nhiễu tự
   nhiên giữa hai lần train, không kết luận được là khác biệt có ý nghĩa.

3. **Toàn bộ ablation là kết quả âm.** Không cấu hình nào vượt baseline trần. `clahe_p2_wiou` —
   chính là cấu hình đầy đủ theo paper — xếp **cuối bảng**, thấp hơn baseline 1,3 điểm mAP50 và
   1,8 điểm mAP50-95. Không thành phần nào (CLAHE, P2, WIoU, hay bất kỳ tổ hợp nào) cải thiện
   được trên split này. Nhiều khả năng vì split rò rỉ đã đẩy baseline lên sát trần, không còn chỗ
   cho cải tiến phát huy.

4. **YOLOv8n baseline đánh bại cấu hình đề xuất.** `yolov8n/baseline` (0.8445) cao hơn cả
   `clahe_p2` (0.8392) lẫn `clahe_p2_wiou` (0.8391) — trong khi dùng **3,7× ít tham số
   (3,01 M vs 10,98 M) và 4,6× ít compute (18,4 vs 84,6 GFLOPs @960)**.
   Và nó còn **chưa hội tụ**: mAP50-95 vẫn đang tăng ở epoch 100 (`+0.0100` từ ep80→100),
   trong khi baseline yolov8s đã đạt đỉnh ở ep89 rồi đi ngang. Chạy đủ 200 epoch nhiều khả năng
   nó còn cao hơn nữa. Khoảng cách n↔s ở đây chỉ 0,75 điểm mAP50, trong khi trên COCO là 7–8
   điểm — dấu hiệu rõ rằng **dung lượng model không phải nút thắt trên bộ này**.

### WIoUv3 — hiệu ứng không tái lập

Đo trong hai bối cảnh, WIoUv3 **trung tính về mAP**:

| | mAP50 | mAP50-95 |
|---|---|---|
| `baseline` → `baseline_wiou` | −0.0005 | −0.0030 |
| `clahe_p2` → `clahe_p2_wiou` | −0.0001 | −0.0040 |

Nhận định "WIoU hội tụ nhanh hơn" từ bản README trước **không tái lập được**: trên nhánh baseline
nó nhanh hơn thật (mAP50 tại epoch 10: 0.701 vs 0.577), nhưng trên nhánh CLAHE+P2 thì **chậm hơn**
(0.622 vs 0.648). Với một seed mỗi cấu hình, chênh lệch ở epoch đầu gần như chắc chắn là nhiễu.

Đổi lại, đánh đổi P/R thì nhất quán ở cả hai nhánh: WIoUv3 nâng Precision và hạ Recall.

## Dùng checkpoint

```python
from ultralytics import YOLO

m = YOLO('kaggle_ablation_results/yolov8s/baseline/best_baseline_urpc2020zj.pt')
m.val(data='data/URPC2020_CLAHE/data.yaml', split='test', imgsz=960)
m.predict('anh_cua_ban.jpg', imgsz=960)
```

Thứ tự lớp trong checkpoint: `0: holothurian, 1: echinus, 2: scallop, 3: starfish`.
Các checkpoint dùng ảnh gốc (`baseline`, `baseline_wiou`, `p2`, `yolov8n/baseline`) nên **không**
cần chạy CLAHE trước khi predict; ba checkpoint còn lại (`clahe`, `clahe_p2`, `clahe_p2_wiou`)
được train trên ảnh đã qua Gray World + CLAHE (`preprocessing_data/clahe.py`), muốn đúng phân
phối train thì phải tiền xử lý ảnh đầu vào tương ứng.

## Còn thiếu

- **Số trên split `test` cho 6/7 run.** Bảng trên là val; chỉ baseline có số test. Bảng đưa vào
  bài báo phải dùng test — chạy `tools/reval_per_class.py` cho từng checkpoint.
- **`yolov8n/baseline` chạy lại 200 epoch.** Ở 100 epoch nó chưa hội tụ, nên đang bị thiệt trong
  so sánh n↔s.
- **Nhiều seed.** Với biên độ chênh lệch cỡ 0,1–1,3 điểm, một seed không đủ để khẳng định bất kỳ
  claim nào; cần ≥3 seed và báo mean±std.
- `yolov8s/p2_ext50` (train tiếp P2 lên 150 epoch) chưa có kết quả.
