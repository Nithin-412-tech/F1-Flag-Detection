from ultralytics import YOLO

# Load the pretrained YOLO model
model = YOLO("yolov8n.pt")

# Train the four-class F1 flag detector
model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=2,
    name="f1_flags_4_classes"
)

from ultralytics import YOLO

# Load our trained four-class model
model = YOLO(
    r"C:\Users\baldu\runs\detect\f1_flags_4_classes\weights\best.pt"
)

# Test the model on an F1 image
results = model.predict(
    source="datasets/images/train/blue1.png",
    conf=0.25,
    save=True
)

# Display detected flag names and confidence
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(
            f"{result.names[class_id]}: {confidence:.2f}"
        )