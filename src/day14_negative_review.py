
from pathlib import Path
import cv2
import math

# Dataset folders
DATASET = Path("datasets")

SPLITS = {
    "train": {
        "images": DATASET / "images" / "train",
        "labels": DATASET / "labels" / "train"
    },
    "val": {
        "images": DATASET / "images" / "val",
        "labels": DATASET / "labels" / "val"
    }
}

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Contact sheet settings
TILE_WIDTH = 320
IMAGE_HEIGHT = 180
CAPTION_HEIGHT = 40
COLUMNS = 4
IMAGES_PER_SHEET = 20

# Output folder
OUTPUT_DIR = Path("results/day14_negative_review")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_negative_images(image_dir, label_dir):
    """
    Find images whose corresponding YOLO label files are empty.
    """

    negative_images = []
    missing_images = []
    unreadable_labels = []

    for label_path in sorted(label_dir.rglob("*.txt")):

        try:
            label_content = label_path.read_text(
                encoding="utf-8"
            ).strip()

        except OSError:
            unreadable_labels.append(label_path.name)
            continue

        # Empty YOLO labels represent negative images
        if label_content:
            continue

        # Find corresponding image
        matches = [
            image_path
            for image_path in image_dir.rglob("*")
            if image_path.is_file()
            and image_path.suffix.lower() in IMAGE_EXTENSIONS
            and image_path.stem == label_path.stem
        ]

        if not matches:
            missing_images.append(label_path.name)
            continue

        if len(matches) > 1:
            print(
                f"WARNING: Multiple images found for "
                f"{label_path.name}"
            )

        negative_images.append(matches[0])

    return negative_images, missing_images, unreadable_labels


def create_image_tile(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path.name)
        return None

    height, width = image.shape[:2]

    if width == 0 or height == 0:
        print("Invalid image:", image_path.name)
        return None

    # Resize while preserving aspect ratio
    scale = min(
        TILE_WIDTH / width,
        IMAGE_HEIGHT / height
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # Create tile background
    tile = 30
    canvas = (
        __import__("numpy").full(
            (IMAGE_HEIGHT + CAPTION_HEIGHT, TILE_WIDTH, 3),
            tile,
            dtype="uint8"
        )
    )

    # Center image inside tile
    x_offset = (TILE_WIDTH - new_width) // 2
    y_offset = (IMAGE_HEIGHT - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    # Add filename below image
    filename = image_path.name

    if len(filename) > 43:
        filename = filename[:40] + "..."

    cv2.putText(
        canvas,
        filename,
        (8, IMAGE_HEIGHT + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return canvas


def create_contact_sheets(images, split_name):

    if not images:
        print(f"No negative images found for {split_name}.")
        return 0

    sheet_count = 0

    for start in range(0, len(images), IMAGES_PER_SHEET):

        batch = images[start:start + IMAGES_PER_SHEET]

        rows = math.ceil(len(batch) / COLUMNS)

        sheet = __import__("numpy").full(
            (
                rows * (IMAGE_HEIGHT + CAPTION_HEIGHT),
                COLUMNS * TILE_WIDTH,
                3
            ),
            45,
            dtype="uint8"
        )

        for index, image_path in enumerate(batch):

            tile = create_image_tile(image_path)

            if tile is None:
                continue

            row = index // COLUMNS
            column = index % COLUMNS

            y = row * (IMAGE_HEIGHT + CAPTION_HEIGHT)
            x = column * TILE_WIDTH

            sheet[
                y:y + IMAGE_HEIGHT + CAPTION_HEIGHT,
                x:x + TILE_WIDTH
            ] = tile

        sheet_count += 1

        output_path = OUTPUT_DIR / (
            f"{split_name}_negatives_{sheet_count:02d}.jpg"
        )

        success = cv2.imwrite(str(output_path), sheet)

        if not success:
            raise RuntimeError(
                f"Could not save contact sheet: {output_path}"
            )

        print("Contact sheet saved:", output_path)

    return sheet_count


# ------------------------------------------------
# MAIN AUDIT
# ------------------------------------------------

print("=" * 55)
print("DAY 14 - NEGATIVE IMAGE REVIEW")
print("=" * 55)

for split_name, folders in SPLITS.items():

    image_dir = folders["images"]
    label_dir = folders["labels"]

    print(f"\n--- {split_name.upper()} NEGATIVE IMAGES ---")

    if not image_dir.exists() or not label_dir.exists():
        print("Dataset folder missing!")
        continue

    negative_images, missing_images, unreadable = (
        find_negative_images(image_dir, label_dir)
    )

    print("Negative images found:", len(negative_images))
    print("Labels without matching images:", len(missing_images))
    print("Unreadable label files:", len(unreadable))

    sheets_created = create_contact_sheets(
        negative_images,
        split_name
    )

    print("Contact sheets created:", sheets_created)

    if missing_images:
        print("Missing image examples:", missing_images[:10])

    if unreadable:
        print("Unreadable label examples:", unreadable[:10])


print("\n" + "=" * 55)
print("DAY 14 NEGATIVE REVIEW COMPLETED")
print("Output folder:", OUTPUT_DIR.resolve())
print("=" * 55)
