
import cv2
from pathlib import Path

video_path = Path("videos/motogp_austrian_gp_2020_flags.mp4")
output_dir = Path("motogp_flag_frames_06_20")

START_TIME = 6
END_TIME = 20
INTERVAL = 0.5

output_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise FileNotFoundError(f"Cannot open video: {video_path}")

saved_count = 0

time_points = [
    START_TIME + i * INTERVAL
    for i in range(int((END_TIME - START_TIME) / INTERVAL) + 1)
]

for timestamp in time_points:
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    ret, frame = cap.read()

    if not ret:
        print(f"Could not read frame at {timestamp:.1f} seconds")
        continue

    filename = output_dir / f"motogp_{timestamp:05.1f}s.jpg"
    cv2.imwrite(str(filename), frame)
    saved_count += 1

cap.release()

print("\nFrame extraction completed!")
print("Frames extracted:", saved_count)
print("Saved location:", output_dir.resolve())
