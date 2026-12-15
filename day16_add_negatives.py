import cv2
import csv
import shutil
from pathlib import Path

SOURCE = Path("day16_verified_negative_images")
DATASET = Path("datasets")

CATEGORIES = [
    "blue_barriers",
    "green_grass",
    "green_track_borders",
    "red_yellow_cars",
    "sponsor_advertisements",
]

EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Change to True only after checking all 50 original images
# and confirming that none contains a yellow, red, green or blue flag.
CONFIRM_NO_FLAGS = True

def main():
    plan = []

    # Preflight: verify all source files and destinations.
    for category in CATEGORIES:
        folder = SOURCE / category

        if not folder.is_dir():
            raise FileNotFoundError(f"Missing folder: {folder}")

        files = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )

        if len(files) != 10:
            raise ValueError(
                f"{category}: expected 10 images, found {len(files)}"
            )

        for index, src in enumerate(files):
            image = cv2.imread(str(src))

            if image is None:
                raise ValueError(f"Unreadable image: {src}")

            split = "train" if index < 8 else "val"
            filename = f"neg_{category}_{index + 1:02d}{src.suffix.lower()}"

            image_dest = DATASET / "images" / split / filename
            label_dest = (
                DATASET / "labels" / split /
                f"{Path(filename).stem}.txt"
            )

            if image_dest.exists() or label_dest.exists():
                raise FileExistsError(
                    f"Destination already exists: {filename}"
                )

            plan.append((category, src, image_dest, label_dest, split))

    print(f"\nImages ready: {len(plan)}")
    print("Training:", sum(p[4] == "train" for p in plan))
    print("Validation:", sum(p[4] == "val" for p in plan))

    if not CONFIRM_NO_FLAGS:
        print("\nIMPORT CANCELLED: visual confirmation is required.")
        print("Check every original image for all four flag classes.")
        print("Then set CONFIRM_NO_FLAGS = True and run again.")
        return

    # Import images and create empty YOLO annotations.
    report = []

    for category, src, image_dest, label_dest, split in plan:
        shutil.copy2(src, image_dest)
        label_dest.write_text("", encoding="utf-8")

        report.append([
            category,
            src.name,
            split,
            image_dest.name,
            label_dest.name,
            "EMPTY_NEGATIVE_LABEL"
        ])

    # Save import report.
    report_path = Path("day16_negative_import_report.csv")

    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Category", "Source", "Split",
            "Image", "Label", "Annotation"
        ])
        writer.writerows(report)

    print("\n========== IMPORT COMPLETE ==========")
    print("Negative images imported:", len(report))
    print("Training images:", sum(r[2] == "train" for r in report))
    print("Validation images:", sum(r[2] == "val" for r in report))
    print("Report:", report_path)

if __name__ == "__main__":
    main()