
from pathlib import Path
import cv2
import numpy as np
import math

# Five candidate folders
BASE_DIR = Path("day15_candidates")

CATEGORIES = [
    "green_grass",
    "green_track_borders",
    "blue_barriers",
    "red_yellow_cars",
    "sponsor_advertisements"
]

# Contact sheet settings
IMAGE_WIDTH = 320
IMAGE_HEIGHT = 190
CAPTION_HEIGHT = 35
COLUMNS = 2

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".webp"}

# Output location
OUTPUT_DIR = Path("results/day15_review")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_thumbnail(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path.name)
        return None

    height, width = image.shape[:2]

    scale = min(
        IMAGE_WIDTH / width,
        IMAGE_HEIGHT / height
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.full(
        (IMAGE_HEIGHT + CAPTION_HEIGHT, IMAGE_WIDTH, 3),
        45,
        dtype=np.uint8
    )

    x_offset = (IMAGE_WIDTH - new_width) // 2
    y_offset = (IMAGE_HEIGHT - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    filename = image_path.name

    if len(filename) > 42:
        filename = filename[:39] + "..."

    cv2.putText(
        canvas,
        filename,
        (8, IMAGE_HEIGHT + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return canvas


def create_contact_sheet(category):

    folder = BASE_DIR / category

    if not folder.exists():
        print(f"\nFolder missing: {folder}")
        return

    images = sorted([
        path for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_FORMATS
    ])

    print(f"\nCategory: {category}")
    print("Images found:", len(images))

    if not images:
        print("No images to review.")
        return

    rows = math.ceil(len(images) / COLUMNS)

    sheet = np.full(
        (
            rows * (IMAGE_HEIGHT + CAPTION_HEIGHT),
            COLUMNS * IMAGE_WIDTH,
            3
        ),
        35,
        dtype=np.uint8
    )

    for index, image_path in enumerate(images):

        thumbnail = create_thumbnail(image_path)

        if thumbnail is None:
            continue

        row = index // COLUMNS
        column = index % COLUMNS

        y = row * (IMAGE_HEIGHT + CAPTION_HEIGHT)
        x = column * IMAGE_WIDTH

        sheet[
            y:y + IMAGE_HEIGHT + CAPTION_HEIGHT,
            x:x + IMAGE_WIDTH
        ] = thumbnail

    output_path = OUTPUT_DIR / f"{category}_contact_sheet.jpg"

    if not cv2.imwrite(str(output_path), sheet):
        raise RuntimeError(f"Could not save: {output_path}")

    print("Contact sheet saved:", output_path)


# Main program
print("=" * 55)
print("DAY 15 - NEGATIVE IMAGE REVIEW")
print("=" * 55)

for category in CATEGORIES:
    create_contact_sheet(category)

print("\n" + "=" * 55)
print("DAY 15 CONTACT SHEETS COMPLETED")
print("Output folder:", OUTPUT_DIR.resolve())
print("=" * 55)
