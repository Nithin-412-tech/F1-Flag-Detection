
import cv2
import math
import numpy as np
from pathlib import Path

ROOT = Path("datasets")
OUTPUT = Path("day22_red_annotation_review")

CLASS_ID = 1  # Red

THUMB_W = 480
THUMB_H = 300
LABEL_H = 35
COLUMNS = 3
PER_PAGE = 9


def inspect_split(split):

    image_dir = ROOT / "images" / split
    label_dir = ROOT / "labels" / split

    output_dir = OUTPUT / split
    output_dir.mkdir(parents=True, exist_ok=True)

    reviewed = []
    errors = []

    for label_path in sorted(label_dir.glob("*.txt")):

        image_path = next(
            (
                image_dir / f"{label_path.stem}{ext}"
                for ext in [".jpg", ".jpeg", ".png"]
                if (image_dir / f"{label_path.stem}{ext}").exists()
            ),
            None
        )

        if image_path is None:
            continue

        red_boxes = []

        for line_number, line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(), 1
        ):

            parts = line.split()

            if not parts:
                continue

            try:
                cls = int(float(parts[0]))

                if cls != CLASS_ID:
                    continue

                if len(parts) != 5:
                    raise ValueError("Expected five YOLO values")

                xc, yc, bw, bh = map(float, parts[1:])

                if not all(0 <= v <= 1 for v in [xc, yc, bw, bh]):
                    raise ValueError("Coordinates outside 0-1")

                red_boxes.append((xc, yc, bw, bh))

            except (ValueError, IndexError) as error:
                errors.append(
                    f"{label_path.name}, line {line_number}: {error}"
                )

        if not red_boxes:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            errors.append(f"Cannot read {image_path.name}")
            continue

        height, width = image.shape[:2]

        for index, (xc, yc, bw, bh) in enumerate(red_boxes, 1):

            x1 = max(0, int((xc - bw / 2) * width))
            y1 = max(0, int((yc - bh / 2) * height))
            x2 = min(width - 1, int((xc + bw / 2) * width))
            y2 = min(height - 1, int((yc + bh / 2) * height))

            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                (0, 255, 0), 3
            )

            cv2.putText(
                image, f"Red {index}",
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

        reviewed.append((image_path.name, image))

        cv2.imwrite(
            str(output_dir / image_path.name),
            image
        )

    # Create readable contact-sheet pages
    for page_start in range(0, len(reviewed), PER_PAGE):

        page = reviewed[page_start:page_start + PER_PAGE]

        rows = math.ceil(len(page) / COLUMNS)

        sheet = np.zeros(
            (rows * (THUMB_H + LABEL_H),
             COLUMNS * THUMB_W, 3),
            dtype=np.uint8
        )

        for index, (filename, image) in enumerate(page):

            row = index // COLUMNS
            col = index % COLUMNS

            x = col * THUMB_W
            y = row * (THUMB_H + LABEL_H)

            h, w = image.shape[:2]

            scale = min(THUMB_W / w, THUMB_H / h)

            nw = int(w * scale)
            nh = int(h * scale)

            resized = cv2.resize(image, (nw, nh))

            px = x + (THUMB_W - nw) // 2
            py = y + (THUMB_H - nh) // 2

            sheet[py:py + nh, px:px + nw] = resized

            cv2.putText(
                sheet,
                filename,
                (x + 8, y + THUMB_H + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1
            )

        page_number = page_start // PER_PAGE + 1

        output_file = output_dir / f"red_review_{page_number:02d}.jpg"

        cv2.imwrite(str(output_file), sheet)

        print("Created:", output_file)

    print(f"\n{split.upper()}:")
    print("Images with Red annotations:", len(reviewed))

    return errors


def main():

    OUTPUT.mkdir(exist_ok=True)

    errors = []

    for split in ["train", "val"]:
        errors.extend(inspect_split(split))

    print("\nANNOTATION REVIEW COMPLETED")
    print("Annotation errors:", len(errors))

    for error in errors:
        print(error)

    print("\nReview folder:", OUTPUT.resolve())
    print("Original dataset was not modified.")


if __name__ == "__main__":
    main()
