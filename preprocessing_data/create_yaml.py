import yaml
import os

dataset_path = os.path.abspath("data/URPC2020_CLAHE")

# Thứ tự phải khớp chỉ số lớp trong file nhãn, xác minh bằng số box:
# 5537 / 22343 / 6720 / 6841 — class 1 chiếm 54% tổng box, trong URPC2020
# chỉ echinus (cầu gai) mới áp đảo như vậy.
class_names = [
    "holothurian",
    "echinus",
    "scallop",
    "starfish"
]

data = {
    "path": dataset_path,
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {i: name for i, name in enumerate(class_names)}
}

yaml_path = os.path.join(dataset_path, "data.yaml")

with open(yaml_path, "w") as f:
    yaml.dump(data, f, sort_keys=False)

print("Đã tạo:", yaml_path)