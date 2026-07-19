# 1. Giải nén URPC2020.zip (nếu chưa có)
# unzip ./URPC2020.zip -d ./

# 2. Re-split random 7:2:1 theo paper (seed=42)
python preprocessing_data/resplit_paper.py --source data/URPC2020 --output data/URPC2020_YOLO

# 3. CLAHE + Gray World (xóa output cũ trước khi ghi — tránh lẫn split)
python preprocessing_data/clahe.py

# 4. Tạo data.yaml
python preprocessing_data/create_yaml.py