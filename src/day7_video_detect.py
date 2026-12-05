
import cv2
from pathlib import Path
from ultralytics import YOLO

# ==========================================
# 1. Load our trained Day 6 YOLO model
# ==========================================

model_path = Path(
    r"C:\Users\baldu\runs\detect\f1_flags_day6_expanded\weights\best.pt"
)

if not model_path.exists():
    raise FileNotFoundError(f"Trained model not found: {model_path}")

model = YOLO(str(model_path))

print("Day 6 YOLO model loaded successfully!")


# ==========================================
# 2. Open the Yellow flag F1 video
# ==========================================

video_path = Path("videos/f1_yellow_flag.mp4")

if not video_path.exists():
    raise FileNotFoundError(f"Video not found: {video_path}")

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open the F1 video!")

print("Video opened:", video_path.name)


# ==========================================
# 3. Read video information
# ==========================================

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("\nVIDEO INFORMATION")
print("-----------------")
print("Width:", width)
print("Height:", height)
print("FPS:", round(fps, 2))
print("Total frames:", total_frames)


# ==========================================
# 4. Set the output video
# ==========================================

output_path = Path("videos/day7_yellow_flag_predictions.mp4")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(output_path),
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create the output video!")


# ==========================================
# 5. Process the first 10 seconds
# ==========================================

max_frames = min(total_frames, int(fps * 10))

frames_processed = 0
frames_with_flags = 0
total_detections = 0

print("\nStarting F1 video detection...")

while frames_processed < max_frames:

    ret, frame = cap.read()

    if not ret:
        break

    # Detect flags in the current frame
    result = model.predict(
        source=frame,
        conf=0.25,
        verbose=False
    )[0]

    # Count detections
    if len(result.boxes) > 0:
        frames_with_flags += 1
        total_detections += len(result.boxes)

    # Draw bounding boxes and class names
    annotated_frame = result.plot()

    # Save the processed frame
    writer.write(annotated_frame)

    frames_processed += 1

    if frames_processed % 25 == 0:
        print("Processed frames:", frames_processed)


# ==========================================
# 6. Release resources
# ==========================================

cap.release()
writer.release()

cv2.destroyAllWindows()


# ==========================================
# 7. Display final results
# ==========================================

print("\nVIDEO DETECTION COMPLETED!")
print("--------------------------")
print("Frames processed:", frames_processed)
print("Frames containing flag predictions:", frames_with_flags)
print("Total flag detections:", total_detections)
print("Output video saved:", output_path)
