from ultralytics import YOLO

print("Loading YOLO model...")

model = YOLO("yolov8n.pt")

print("Starting Day 6 training...")

results = model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=2,
    name="f1_flags_day6_expanded"
)

print("Day 6 training completed!")