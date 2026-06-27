# 1. Giải nén chính xác file URPC2020.zip
unzip ./URPC2020.zip -d ./

# 2. Tạo cấu trúc thư mục YOLO
mkdir -p ./URPC2020_YOLO/images/train ./URPC2020_YOLO/images/val ./URPC2020_YOLO/images/test
mkdir -p ./URPC2020_YOLO/labels/train ./URPC2020_YOLO/labels/val ./URPC2020_YOLO/labels/test

# 3. Di chuyển dữ liệu vào đúng vị trí mới
mv ./URPC2020/train/images/* ./URPC2020_YOLO/images/train/
mv ./URPC2020/train/labels/* ./URPC2020_YOLO/labels/train/

mv ./URPC2020/valid/images/* ./URPC2020_YOLO/images/val/
mv ./URPC2020/valid/labels/* ./URPC2020_YOLO/labels/val/

mv ./URPC2020/test/images/* ./URPC2020_YOLO/images/test/
mv ./URPC2020/test/labels/* ./URPC2020_YOLO/labels/test/