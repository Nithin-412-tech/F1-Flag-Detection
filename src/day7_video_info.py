import cv2
from pathlib import Path

# Find video files in the videos folder
video_folder = Path("videos")

video_files = [
    *video_folder.glob("*.webm"),
    *video_folder.glob("*.ogg"),
    *video_folder.glob("*.mp4")
]

if not video_files:
    raise FileNotFoundError("No video found inside the videos folder.")

# Select the first video
video_path = video_files[0]

print("Opening video:", video_path.name)

# Open the video
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open the video.")

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

duration = total_frames / fps if fps > 0 else 0

print("\nVIDEO INFORMATION")
print("------------------")
print("Width:", width)
print("Height:", height)
print("FPS:", fps)
print("Total frames:", total_frames)
print("Duration:", round(duration, 2), "seconds")

cap.release()