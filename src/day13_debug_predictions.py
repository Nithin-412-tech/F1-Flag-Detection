
from pathlib import Path
from ultralytics import YOLO

# Day 13 trained model
model_path = Path(
    r"C:\Users\baldu\runs\detect\f1_flags_day13_motogp_yellow\weights\best.pt"
)

# The 8 MotoGP images used for training
image_dir = Path("datasets/images/train")

# Output folder
output_dir = Path("results/day13_debug_predictions")
output_dir.mkdir(parents=True, exist_ok=True)

# Confidence thresholds to compare
thresholds = [0.25, 0.10, 0.05, 0.01]

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

images = sorted(image_dir.glob("motogp_yellow_*.jpg"))

if len(images) != 8:
    raise RuntimeError(f"Expected 8 images, found {len(images)}")

print("Loading Day 13 model...")
model = YOLO(str(model_path))

print("Model loaded successfully!")
print("Images found:", len(images))

for threshold in thresholds:

    print(f"\n========== CONFIDENCE {threshold} ==========")

    threshold_folder = output_dir / f"conf_{threshold}"
    threshold_folder.mkdir(parents=True, exist_ok=True)

    frames_with_detections = 0
    total_detections = 0

    for image_path in images:

        results = model.predict(
            source=str(image_path),
            conf=threshold,
            imgsz=640,
            verbose=False
        )

        result = results[0]
        boxes = result.boxes

        count = len(boxes) if boxes is not None else 0

        if count > 0:
            frames_with_detections += 1
            total_detections += count

        print(f"\nImage: {image_path.name}")
        print("Detections:", count)

        if boxes is not None:
            for box in boxes:
                class_id = int(box.cls[0].item())
                class_name = model.names[class_id]
                confidence = float(box.conf[0].item())

                print(
                    f"Class: {class_name}, "
                    f"Confidence: {confidence:.4f}"
                )

        # Save annotated prediction image
        preview = result.plot()
        save_path = threshold_folder / f"{image_path.stem}_prediction.jpg"

        from cv2 import imwrite
        imwrite(str(save_path), preview)

    print("\nThreshold summary:", threshold)
    print("Images checked:", len(images))
    print("Images with detections:", frames_with_detections)
    print("Total detections:", total_detections)
    print("Saved previews:", threshold_folder)

print("\nDay 13 confidence diagnostic completed!")
print("Results folder:", output_dir.resolve())
