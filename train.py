from ultralytics import YOLO
import time

START = time.time()

def on_train_epoch_end(trainer):
    e      = trainer.epoch + 1
    total  = trainer.epochs
    loss   = trainer.loss.item() if hasattr(trainer.loss, "item") else float(trainer.loss)
    lr     = trainer.optimizer.param_groups[0]["lr"]
    elapsed = (time.time() - START) / 60
    eta     = elapsed / e * (total - e) if e > 0 else 0

    print(
        f"\n{'─'*60}\n"
        f"  Epoch {e:>3}/{total}  |  loss={loss:.4f}  |  lr={lr:.2e}\n"
        f"  elapsed={elapsed:.1f}m  |  ETA={eta:.1f}m\n"
        f"{'─'*60}"
    )

def on_val_end(validator):
    # validator.metrics là dict từ DetectionValidator
    m = validator.metrics.results_dict if hasattr(validator.metrics, "results_dict") else {}
    map50   = m.get("metrics/mAP50(B)",     0)
    map5095 = m.get("metrics/mAP50-95(B)",  0)
    prec    = m.get("metrics/precision(B)",  0)
    rec     = m.get("metrics/recall(B)",     0)
    print(
        f"  [val] mAP50={map50:.4f} ({map50*100:.1f}%)  "
        f"mAP50-95={map5095:.4f}  "
        f"P={prec:.3f}  R={rec:.3f}\n"
    )

# yolov8s-p2: backbone khởi tạo từ pretrained yolov8s.pt (transfer learning)
model = YOLO("yolov8s_p2.yaml").load("yolov8s.pt")

model.add_callback("on_train_epoch_end", on_train_epoch_end)
model.add_callback("on_val_end", on_val_end)

model.train(
    data="data/URPC2020_CLAHE/data.yaml",
    imgsz=960,
    epochs=100,
    batch=4,  # paper=16; RTX 4060 8GB dùng batch=4-8; Mac 16GB unified memory (MPS) dùng batch=4
    optimizer="AdamW",
    device="mps",
    workers=4,
    amp=True,
    name="full_p2_s_paper",
    exist_ok=False,
    verbose=False,
)
