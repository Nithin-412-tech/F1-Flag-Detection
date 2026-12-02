
from ultralytics import YOLO

# Load a pre-trained YOLO model
model = YOLO("yolov8n.pt")

# Train the model using our F1 flag dataset
model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=2
)
