
import cv2
import shutil
import csv
from pathlib import Path

SOURCE = Path("day20_hard_negative_candidates/red_clothing_people")

IMAGE_DEST = Path("datasets/images/train")
LABEL_DEST = Path("datasets/labels/train")

REPORT = Path("day20_people_negative_import.csv")

# Selected photographs
SELECTED = [
    "person_01.jpg",
    "person_02.jpg",
    "person_04.jpg",
    "person_05.jpg",
    "person_06.jpg",
    "person_08.jpg",
    "person_09.jpg",
    "person_10.jpg",
    "person_12.jpg",
    "person_13.jpg",
    "person_14.jpg",
    "person_15.jpg",
]

def main():

    print("========== PEOPLE HARD NEGATIVES ==========")

    # Check all sources and destinations before copying.
    plan = []

    for index, filename in enumerate(SELECTED, start=1):

        source = SOURCE / filename

        if not source.exists():
            raise FileNotFoundError(source)

        image = cv2.imread(str(source))

        if image is None:
            raise ValueError(f"Unreadable image: {filename}")

        height, width = image.shape[:2]

        new_name = f"people_hn_{index:02d}.jpg"

        image_path = IMAGE_DEST / new_name
        label_path = LABEL_DEST / f"people_hn_{index:02d}.txt"

        if image_path.exists() or label_path.exists():
            raise FileExistsError(
                f"Destination already exists: {new_name}"
            )

        plan.append((
            filename,
            source,
            image_path,
            label_path,
            width,
            height
        ))

    print("Images verified:", len(plan))

    # Copy images and create empty labels.
    report = []

    for filename, source, image_path, label_path, width, height in plan:

        shutil.copy2(source, image_path)

        # Empty YOLO annotation = no target flag present.
        label_path.write_text("", encoding="utf-8")

        report.append([
            filename,
            image_path.name,
            label_path.name,
            width,
            height,
            "EMPTY_NEGATIVE"
        ])

        print("Added:", image_path.name)

    with REPORT.open("w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Original",
            "Training_image",
            "Training_label",
            "Width",
            "Height",
            "Annotation"
        ])

        writer.writerows(report)

    print("\n========== IMPORT COMPLETE ==========")
    print("Negative images added:", len(report))
    print("Empty labels created:", len(report))
    print("Training images only.")
    print("Validation unchanged.")
    print("Report:", REPORT)


if __name__ == "__main__":
    main()
