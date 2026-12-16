
import cv2
import csv
import math
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

VIDEO = Path("videos/f1_yellow_flag.mp4")
EVENT_LOG = Path("videos/day20_detection_events.csv")

OUTPUT = Path("day20_hard_negative_review")
OUTPUT.mkdir(exist_ok=True)

CONTACT_SHEET = OUTPUT / "red_false_detection_review.jpg"

if not VIDEO.exists():
    raise FileNotFoundError(f"Original video not found: {VIDEO}")

if not EVENT_LOG.exists():
    raise FileNotFoundError(f"Detection log not found: {EVENT_LOG}")


# ==========================================
# 2. READ RED DETECTION EVENTS
# ==========================================

def timestamp_to_seconds(value):
    hours, minutes, seconds = value.split(":")
    return (
        int(hours) * 3600
        + int(minutes) * 60
        + float(seconds)
    )


red_events = []

with EVENT_LOG.open(encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["Flag"].strip().lower() != "red":
            continue

        timestamp = timestamp_to_seconds(row["Timestamp"])

        # Skip the earlier event you considered acceptable.
        if timestamp >= 5.0:
            red_events.append(timestamp)

red_events = sorted(set(red_events))

if not red_events:
    raise RuntimeError("No Red detection events found after 5 seconds.")

print("Red events selected:", len(red_events))

for event in red_events:
    print(f"Red detection at {event:.3f} seconds")


# ==========================================
# 3. GROUP NEARBY EVENTS
# ==========================================

groups = []

for event in red_events:
    if not groups or event - groups[-1][-1] > 1.0:
        groups.append([event])
    else:
        groups[-1].append(event)


# ==========================================
# 4. OPEN ORIGINAL VIDEO
# ==========================================

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Could not open original video.")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    cap.release()
    raise RuntimeError("Invalid video FPS.")

print("\nFPS:", fps)
print("Total frames:", total_frames)


# ==========================================
# 5. CREATE FRAME EXTRACTION TIMES
# ==========================================

target_times = set()

for group in groups:
    start = max(0, group[0] - 0.5)
    end = group[-1] + 0.5

    count = int(round((end - start) / 0.25))

    for i in range(count + 1):
        target_times.add(round(start + i * 0.25, 3))

target_times = sorted(target_times)


# ==========================================
# 6. EXTRACT ORIGINAL FRAMES
# ==========================================

review_frames = []
saved = 0

for timestamp in target_times:

    frame_number = int(round(timestamp * fps))

    if frame_number >= total_frames:
        continue

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success, frame = cap.read()

    if not success:
        print("Could not read frame:", frame_number)
        continue

    actual_time = frame_number / fps

    filename = (
        f"red_event_{actual_time:08.3f}"
        .replace(".", "_") + ".jpg"
    )

    output_file = OUTPUT / filename

    if not cv2.imwrite(str(output_file), frame):
        print("Could not save:", filename)
        continue

    review_frames.append((filename, frame))
    saved += 1

    print(f"Saved: {filename}")


cap.release()


# ==========================================
# 7. CREATE CONTACT SHEET
# ==========================================

if not review_frames:
    raise RuntimeError("No review frames were extracted.")

columns = 3
thumb_width = 400
thumb_height = 290
label_height = 30

rows = math.ceil(len(review_frames) / columns)

sheet = cv2.imread(
    str(OUTPUT / review_frames[0][0])
)

sheet_height = rows * (thumb_height + label_height)
sheet_width = columns * thumb_width

contact_sheet = sheet.copy()

contact_sheet = cv2.resize(
    contact_sheet,
    (thumb_width, thumb_height)
)

contact_sheet = cv2.copyMakeBorder(
    contact_sheet,
    0,
    label_height,
    0,
    0,
    cv2.BORDER_CONSTANT,
    value=(30, 30, 30)
)

contact_sheet = cv2.resize(
    contact_sheet,
    (sheet_width, sheet_height)
)

contact_sheet[:] = 30

for index, (filename, frame) in enumerate(review_frames):

    row = index // columns
    col = index % columns

    x = col * thumb_width
    y = row * (thumb_height + label_height)

    thumb = cv2.resize(
        frame,
        (thumb_width, thumb_height)
    )

    contact_sheet[
        y:y + thumb_height,
        x:x + thumb_width
    ] = thumb

    cv2.putText(
        contact_sheet,
        filename,
        (x + 5, y + thumb_height + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1
    )

cv2.imwrite(str(CONTACT_SHEET), contact_sheet)


# ==========================================
# 8. FINAL SUMMARY
# ==========================================

print("\n========== EXTRACTION COMPLETED ==========")
print("Original video:", VIDEO)
print("Red events:", len(red_events))
print("Frames extracted:", saved)
print("Review folder:", OUTPUT)
print("Contact sheet:", CONTACT_SHEET)
print("\nNo dataset files were modified.")
