import cv2
from pathlib import Path

# Find the video inside the videos folder
video_folder = Path("videos")

video_files = (
    list(video_folder.glob("*.webm"))
    + list(video_folder.glob("*.ogg"))
    + list(video_folder.glob("*.mp4"))
)

if not video_files:
    raise FileNotFoundError("No video found!")

video_path = video_files[0]

# Open the video
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Cannot open video!")

# Get video FPS
fps = cap.get(cv2.CAP_PROP_FPS)

# Calculate playback speed
delay = max(1, int(1000 / fps)) if fps > 0 else 33

print("Playing:", video_path.name)
print("Press Q to stop the video.")

# Read and display video frames
while True:
    ret, frame = cap.read()

    if not ret:
        break

    cv2.imshow("F1 Video", frame)

    # Press Q to stop
    if cv2.waitKey(delay) & 0xFF == ord("q"):
        break

# Close the video
cap.release()
cv2.destroyAllWindows()

print("Video playback completed!")