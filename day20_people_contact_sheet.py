import cv2
import math
from pathlib import Path
import numpy as np

# Image folder
SOURCE = Path("day20_hard_negative_candidates/red_clothing_people")

# Output contact sheet
OUTPUT = Path("day20_people_contact_sheet.jpg")

columns = 3
thumb_width = 400
thumb_height = 260
label_height = 35

extensions = {".jpg", ".jpeg", ".png"}

files = sorted(
    p for p in SOURCE.iterdir()
    if p.is_file() and p.suffix.lower() in extensions
)

print("Images found:", len(files))

if not files:
    raise RuntimeError("No images found in the source folder!")

tiles = []

for path in files:
    image = cv2.imread(str(path))

    if image is None:
        print("Cannot read:", path.name)
        continue

    h, w = image.shape[:2]

    scale = min(thumb_width / w, thumb_height / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h))

    tile = np.zeros(
        (thumb_height + label_height, thumb_width, 3),
        dtype=np.uint8
    )

    x = (thumb_width - new_w) // 2
    y = (thumb_height - new_h) // 2

    tile[y:y + new_h, x:x + new_w] = resized

    cv2.putText(
        tile,
        path.name,
        (8, thumb_height + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )

    tiles.append(tile)

rows = math.ceil(len(tiles) / columns)

sheet = np.zeros(
    (rows * (thumb_height + label_height),
     columns * thumb_width, 3),
    dtype=np.uint8
)

for i, tile in enumerate(tiles):
    row = i // columns
    col = i % columns

    x = col * thumb_width
    y = row * (thumb_height + label_height)

    sheet[
        y:y + thumb_height + label_height,
        x:x + thumb_width
    ] = tile

cv2.imwrite(str(OUTPUT), sheet)

print("\nContact sheet created!")
print("Images displayed:", len(tiles))
print("Output:", OUTPUT.resolve())