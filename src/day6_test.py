from ultralytics import YOLO
from pathlib import Path

# Load the completed Day 6 model
model = YOLO(
    r"C:\Users\baldu\runs\detect\f1_flags_day6_expanded\weights\best.pt"
)

# Location of our 8 unseen test images
test_folder = Path("test_images") / "test_images"

print("Starting Day 6 testing...")

results = model.predict(
    source=str(test_folder),
    conf=0.25,
    save=True
)

# Display predictions
for result in results:
    print(f"\nImage: {Path(result.path).name}")

    if len(result.boxes) == 0:
        print("No flag detected")
        continue

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        flag_name = result.names[class_id]

        print(f"{flag_name}: {confidence:.2f}")

print("\nDay 6 testing completed!")