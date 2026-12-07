
from pathlib import Path
import cv2
import csv
from ultralytics import YOLO

# Models
models = {
    "Day9": Path(
        r"C:\Users\baldu\runs\detect\f1_flags_day9_hard_negatives\weights\best.pt"
    ),
    "Day13": Path(
        r"C:\Users\baldu\runs\detect\f1_flags_day13_motogp_yellow\weights\best.pt"
    )
}

# Independent test videos
videos = {
    "Turkish_GP_Negative": Path("videos/f1_turkish_gp_2021.webm"),
    "Yellow_Flag_Positive": Path("videos/f1_yellow_flag.mp4")
}

# Settings
CONFIDENCE = 0.25
SECONDS_TO_TEST = 10
FRAME_STRIDE = 2
IMAGE_SIZE = 640

output_dir = Path("results/day13_comparison")
output_dir.mkdir(parents=True, exist_ok=True)

# Check all required files
for name, path in models.items():
    if not path.exists():
        raise FileNotFoundError(f"{name} model not found: {path}")

for name, path in videos.items():
    if not path.exists():
        raise FileNotFoundError(f"{name} video not found: {path}")

summary = []

for model_name, model_path in models.items():

    print(f"\nLoading {model_name} model...")
    model = YOLO(str(model_path))

    for video_name, video_path in videos.items():

        print(f"\nTesting {model_name} on {video_name}...")

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0 or width <= 0 or height <= 0:
            cap.release()
            raise RuntimeError(f"Invalid video properties: {video_path}")

        max_frames = min(
            int(fps * SECONDS_TO_TEST),
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        )

        output_path = output_dir / f"{model_name}_{video_name}.mp4"

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps / FRAME_STRIDE,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not create output: {output_path}")

        frame_index = 0
        frames_checked = 0
        frames_with_detections = 0
        total_detections = 0
        class_counts = {}

        while frame_index < max_frames:

            ret, frame = cap.read()

            if not ret:
                break

            if frame_index % FRAME_STRIDE == 0:

                results = model.predict(
                    source=frame,
                    conf=CONFIDENCE,
                    imgsz=IMAGE_SIZE,
                    verbose=False
                )

                result = results[0]
                boxes = result.boxes

                frames_checked += 1

                if boxes is not None and len(boxes) > 0:

                    frames_with_detections += 1
                    total_detections += len(boxes)

                    for box in boxes:
                        class_id = int(box.cls[0].item())
                        class_name = model.names[class_id]

                        class_counts[class_name] = (
                            class_counts.get(class_name, 0) + 1
                        )

                writer.write(result.plot())

            frame_index += 1

        cap.release()
        writer.release()

        row = {
            "Model": model_name,
            "Video": video_name,
            "Frames checked": frames_checked,
            "Frames with detections": frames_with_detections,
            "Total detections": total_detections,
            "Class counts": str(class_counts),
            "Output video": str(output_path)
        }

        summary.append(row)

        print("\nResults:", model_name)
        print("Frames checked:", frames_checked)
        print("Frames with detections:", frames_with_detections)
        print("Total detections:", total_detections)
        print("Class counts:", class_counts)
        print("Saved video:", output_path)

# Save CSV report
csv_path = output_dir / "day13_comparison.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    csv_writer = csv.DictWriter(file, fieldnames=summary[0].keys())
    csv_writer.writeheader()
    csv_writer.writerows(summary)

print("\nDay 13 comparison completed!")
print("Report saved to:", csv_path)
