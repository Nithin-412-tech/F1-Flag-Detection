
import cv2
from pathlib import Path
from ultralytics import YOLO

# ==========================================
# 1. Load the trained YOLO model
# ==========================================

model_path = Path(
    r"C:\Users\baldu\runs\detect\f1_flags_day6_expanded\weights\best.pt"
)

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

model = YOLO(str(model_path))

print("YOLO model loaded successfully!")


# ==========================================
# 2. Open the Yellow flag video
# ==========================================

video_path = Path("videos/f1_yellow_flag.mp4")

if not video_path.exists():
    raise FileNotFoundError(f"Video not found: {video_path}")

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open the video!")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    raise RuntimeError("Invalid video FPS!")

# Analyse the first 10 seconds
max_frames = min(total_frames, int(fps * 10))

print("\nVideo information")
print("-----------------")
print("FPS:", round(fps, 2))
print("Total video frames:", total_frames)
print("Frames to analyse:", max_frames)


# ==========================================
# 3. Define confidence thresholds
# ==========================================

thresholds = [0.25, 0.50, 0.75]

stats = {
    threshold: {
        "frames_with_flags": 0,
        "total_detections": 0,
        "classes": {}
    }
    for threshold in thresholds
}


# ==========================================
# 4. Analyse video frame by frame
# ==========================================

print("\nStarting threshold evaluation...")

frames_processed = 0

while frames_processed < max_frames:

    ret, frame = cap.read()

    if not ret:
        break

    # Get predictions from 5% confidence upward
    result = model.predict(
        source=frame,
        conf=0.05,
        verbose=False
    )[0]

    frame_has_prediction = {
        threshold: False for threshold in thresholds
    }

    # Examine each detected object
    for box in result.boxes:

        confidence = float(box.conf[0])
        class_id = int(box.cls[0])
        class_name = result.names[class_id]

        # Compare this prediction against each threshold
        for threshold in thresholds:

            if confidence >= threshold:

                stats[threshold]["total_detections"] += 1

                class_counts = stats[threshold]["classes"]
                class_counts[class_name] = (
                    class_counts.get(class_name, 0) + 1
                )

                frame_has_prediction[threshold] = True

    # Count frames that contain predictions
    for threshold in thresholds:

        if frame_has_prediction[threshold]:
            stats[threshold]["frames_with_flags"] += 1

    frames_processed += 1

    if frames_processed % 25 == 0:
        print("Processed frames:", frames_processed)


# ==========================================
# 5. Release video resources
# ==========================================

cap.release()


# ==========================================
# 6. Display comparison results
# ==========================================

print("\n================================")
print("DAY 8 CONFIDENCE COMPARISON")
print("================================")

print("Frames analysed:", frames_processed)

for threshold in thresholds:

    print(f"\nConfidence threshold: {threshold:.2f}")
    print("--------------------------------")

    print(
        "Frames with predictions:",
        stats[threshold]["frames_with_flags"]
    )

    print(
        "Total detections:",
        stats[threshold]["total_detections"]
    )

    print("Predictions by class:")

    if stats[threshold]["classes"]:

        for class_name, count in stats[threshold]["classes"].items():
            print(f"{class_name}: {count}")

    else:
        print("No flags detected")

print("\nDay 8 evaluation completed!")
