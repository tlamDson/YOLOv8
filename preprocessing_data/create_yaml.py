import yaml
import os

dataset_path = os.path.abspath("data/URPC2020_CLAHE")

class_names = [
    "echinus",
    "starfish",
    "holothurian",
    "scallop"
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