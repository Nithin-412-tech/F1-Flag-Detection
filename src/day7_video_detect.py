
import cv2
import csv
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from collections import deque

# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = Path(
    r"C:\Users\baldu\runs\detect\runs\day17_negative_experiment"
    r"\yolov8n_50negatives-2\weights\best.pt"
)

VIDEO_PATH = Path("videos/f1_yellow_flag.mp4")

OUTPUT_PATH = Path("videos/day20_yellow_flag_stable_v2.mp4")
CSV_PATH = Path("videos/day20_detection_events.csv")

CONFIDENCE = 0.25
IMAGE_SIZE = 640

# Temporal stability settings
WINDOW_FRAMES = 5
MIN_HITS = 3
MAX_MISSES = 2
IOU_THRESHOLD = 0.20

CLASS_NAMES = {
    0: "Yellow",
    1: "Red",
    2: "Green",
    3: "Blue"
}

CLASS_COLORS = {
    0: (0, 255, 255),
    1: (0, 0, 255),
    2: (0, 255, 0),
    3: (255, 0, 0)
}


# ==========================================
# 2. CHECK GPU
# ==========================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available!")

print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

model = YOLO(str(MODEL_PATH))

print("GPU-trained YOLO model loaded!")


# ==========================================
# 4. OPEN VIDEO
# ==========================================

if not VIDEO_PATH.exists():
    raise FileNotFoundError(VIDEO_PATH)

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Could not open video!")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25.0

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("\nVIDEO INFORMATION")
print("Resolution:", width, "x", height)
print("FPS:", fps)
print("Total frames:", total_frames)


# ==========================================
# 5. CREATE OUTPUT FILES
# ==========================================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

writer = cv2.VideoWriter(
    str(OUTPUT_PATH),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video!")


# ==========================================
# 6. TRACKING HELPERS
# ==========================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(
        0, box1[3] - box1[1]
    )

    area2 = max(0, box2[2] - box2[0]) * max(
        0, box2[3] - box2[1]
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def format_timestamp(frame_number):

    milliseconds = int(round(frame_number / fps * 1000))

    hours = milliseconds // 3600000
    minutes = (milliseconds % 3600000) // 60000
    seconds = (milliseconds % 60000) // 1000
    millis = milliseconds % 1000

    return (
        f"{hours:02}:{minutes:02}:"
        f"{seconds:02}.{millis:03}"
    )


tracks = []
next_track_id = 1

event_log = []

frames_processed = 0
frames_with_flags = 0
raw_detections = 0

print("\nSTARTING STABLE FLAG DETECTION...")


# ==========================================
# 7. PROCESS VIDEO
# ==========================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number = frames_processed

        # GPU inference
        result = model.predict(
            source=frame,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device=0,
            verbose=False
        )[0]

        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                cls = int(box.cls.item())
                confidence = float(box.conf.item())

                if cls not in CLASS_NAMES:
                    continue

                coordinates = box.xyxy[0].cpu().numpy()

                detections.append({
                    "class": cls,
                    "confidence": confidence,
                    "box": coordinates
                })

        raw_detections += len(detections)

        # ----------------------------------
        # Match current detections to tracks
        # ----------------------------------

        candidates = []

        for ti, track in enumerate(tracks):

            age = frame_number - track["last_seen"]

            if age > MAX_MISSES + 1:
                continue

            for di, detection in enumerate(detections):

                if track["class"] != detection["class"]:
                    continue

                overlap = calculate_iou(
                    track["box"],
                    detection["box"]
                )

                if overlap >= IOU_THRESHOLD:
                    candidates.append((overlap, ti, di))

        candidates.sort(reverse=True)

        matched_tracks = set()
        matched_detections = set()

        for overlap, ti, di in candidates:

            if ti in matched_tracks or di in matched_detections:
                continue

            track = tracks[ti]
            detection = detections[di]

            track["boxes"].append(detection["box"])
            track["confidences"].append(detection["confidence"])

            track["hit_frames"] = [
                f for f in track["hit_frames"]
                if frame_number - f < WINDOW_FRAMES
            ]

            track["hit_frames"].append(frame_number)

            # Update the latest bounding box
            track["box"] = detection["box"]
            track["last_seen"] = frame_number
            track["matched"] = True

            matched_tracks.add(ti)
            matched_detections.add(di)
        # ----------------------------------
        # Create tracks for new detections
        # ----------------------------------

        for di, detection in enumerate(detections):

            if di in matched_detections:
                continue

            tracks.append({
                "id": next_track_id,
                "class": detection["class"],
                "box": detection["box"],
                "boxes": deque(
                    [detection["box"]], maxlen=3
                ),
                "confidences": deque(
                    [detection["confidence"]], maxlen=5
                ),
                "hit_frames": [frame_number],
                "last_seen": frame_number,
                "matched": True,
                "logged": False
            })

            next_track_id += 1

        # ----------------------------------
        # Remove expired tracks
        # ----------------------------------

        tracks = [
            t for t in tracks
            if frame_number - t["last_seen"] <= MAX_MISSES
        ]

        # ----------------------------------
        # Draw stable detections
        # ----------------------------------

        frame_has_flags = False

        for track in tracks:

            track["hit_frames"] = [
                f for f in track["hit_frames"]
                if frame_number - f < WINDOW_FRAMES
            ]

            # Require 3 hits in 5 frames
            confirmed = (
                len(track["hit_frames"]) >= MIN_HITS
            )

            if not confirmed:
                continue

            frame_has_flags = True

            cls = track["class"]
            color = CLASS_COLORS[cls]
            name = CLASS_NAMES[cls]

            # Average recent bounding boxes
            smoothed_box = np.mean(
                np.stack(list(track["boxes"])),
                axis=0
            )

            x1, y1, x2, y2 = map(int, smoothed_box)

            confidence = float(np.mean(
                track["confidences"]
            ))

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                3
            )

            label = (
                f"{name} {confidence:.2f} "
                f"ID:{track['id']}"
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            # Log each confirmed track once
            if not track["logged"]:

                event_log.append({
                    "Track_ID": track["id"],
                    "Flag": name,
                    "Confidence": round(confidence, 3),
                    "Confirmation_Frame": frame_number,
                    "Timestamp": format_timestamp(frame_number),
                    "X1": x1,
                    "Y1": y1,
                    "X2": x2,
                    "Y2": y2
                })

                track["logged"] = True

        if frame_has_flags:
            frames_with_flags += 1

        writer.write(frame)

        frames_processed += 1

        if frames_processed % 100 == 0:
            print(
                f"Processed {frames_processed}/"
                f"{total_frames} frames"
            )

finally:

    cap.release()
    writer.release()
    cv2.destroyAllWindows()


# ==========================================
# 8. SAVE DETECTION LOG
# ==========================================

fields = [
    "Track_ID",
    "Flag",
    "Confidence",
    "Confirmation_Frame",
    "Timestamp",
    "X1",
    "Y1",
    "X2",
    "Y2"
]

with CSV_PATH.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    csv_writer = csv.DictWriter(file, fieldnames=fields)

    csv_writer.writeheader()
    csv_writer.writerows(event_log)


# ==========================================
# 9. FINAL RESULTS
# ==========================================

print("\n========== DAY 20 RESULTS ==========")

print("Frames processed:", frames_processed)
print("Raw detections:", raw_detections)
print("Frames with stable flags:", frames_with_flags)
print("Confirmed flag tracks:", len(event_log))

print("\nFLAG SUMMARY")

for name in CLASS_NAMES.values():

    count = sum(
        event["Flag"] == name
        for event in event_log
    )

    print(f"{name}: {count}")

print("\nOutput video:", OUTPUT_PATH)
print("Detection log:", CSV_PATH)

print("\nVIDEO DETECTION COMPLETED!")
