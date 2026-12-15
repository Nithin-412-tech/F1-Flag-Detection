import cv2
import numpy as np
from pathlib import Path

ROOT = Path("day16_verified_negative_images")
OUTPUT = Path("day16_review")
OUTPUT.mkdir(exist_ok=True)

for folder in sorted(ROOT.iterdir()):
    if not folder.is_dir():
        continue

    files = sorted([
        p for p in folder.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    tiles = []

    for path in files:
        img = cv2.imread(str(path))

        if img is None:
            print("UNREADABLE:", path)
            continue

        thumb = cv2.resize(img, (320, 180))
        tile = np.zeros((220, 320, 3), dtype=np.uint8)
        tile[0:180] = thumb

        cv2.putText(
            tile, path.name[:38], (5, 205),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
            (255, 255, 255), 1
        )

        tiles.append(tile)

    if not tiles:
        continue

    columns = 2
    rows = (len(tiles) + columns - 1) // columns

    sheet = np.zeros(
        (rows * 220, columns * 320, 3),
        dtype=np.uint8
    )

    for i, tile in enumerate(tiles):
        x = (i % columns) * 320
        y = (i // columns) * 220
        sheet[y:y+220, x:x+320] = tile

    output_file = OUTPUT / f"{folder.name}_contact_sheet.jpg"
    cv2.imwrite(str(output_file), sheet)

    print(f"{folder.name}: {len(tiles)} readable images")

print("Contact sheets created in day16_review")