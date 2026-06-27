from ultralytics import YOLO

model = YOLO("yolov8n_p2.yaml")
model.train(
    data="data/URPC2020_CLAHE/data.yaml",
    imgsz=960,
    epochs=100,
    batch=16,
    name="uav_model"
)