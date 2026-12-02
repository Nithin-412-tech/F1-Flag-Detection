
from ultralytics import YOLO

# Load our custom-trained F1 flag model
model = YOLO(
    r"C:\Users\baldu\runs\detect\train-2\weights\best.pt"
)

# Detect yellow flags in three images
results = model(
    [
        "images/f1.jpg",
        "images/yellow2.jpg",
        "images/yellow3.jpg"
    ],
    conf=0.50
)

# Display detection results
for result in results:
    result.show()

print("Custom F1 flag detection completed!")
