
import cv2
from pathlib import Path
from ultralytics import YOLO

model_path = Path(
    r"C:\Users\baldu\runs\detect\f1_flags_day13_motogp_yellow\weights\best.pt"
)

video_path = Path("videos/motogp_austrian_gp_2020_flags.mp4")
output_path = Path("results/day13_motogp/Day13_MotoGP_preview.mp4")

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

if not video_path.exists():
    raise FileNotFoundError(f"Video not found: {video_path}")

output_path.parent.mkdir(parents=True, exist_ok=True)

model = YOLO(str(model_path))
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open MotoGP video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = cv2.VideoWriter(
    str(output_path),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video")

frame_count = 0
total_detections = 0

print("Testing Day 13 on MotoGP video...")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model.predict(
        source=frame,
        conf=0.25,
        imgsz=640,
        verbose=False
    )

    result = results[0]
    total_detections += len(result.boxes) if result.boxes is not None else 0

    writer.write(result.plot())
    frame_count += 1

    if frame_count % 150 == 0:
        print(f"Processed {frame_count} frames")

cap.release()
writer.release()

print("\nDay 13 preview completed!")
print("Frames processed:", frame_count)
print("Total detections:", total_detections)
print("Saved to:", output_path)
