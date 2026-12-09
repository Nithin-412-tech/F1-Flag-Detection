
from pathlib import Path
import csv

# Dataset folders
BASE = Path("datasets")

SPLITS = {
    "train": {
        "images": BASE / "images" / "train",
        "labels": BASE / "labels" / "train"
    },
    "val": {
        "images": BASE / "images" / "val",
        "labels": BASE / "labels" / "val"
    }
}

CLASS_NAMES = {
    0: "Yellow",
    1: "Red",
    2: "Green",
    3: "Blue"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

report = []

print("=" * 55)
print("DAY 14 - DATASET QUALITY AUDIT")
print("=" * 55)

for split, folders in SPLITS.items():

    image_dir = folders["images"]
    label_dir = folders["labels"]

    images = [
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    labels = list(label_dir.rglob("*.txt"))

    image_map = {p.stem: p for p in images}
    label_map = {p.stem: p for p in labels}

    class_counts = {name: 0 for name in CLASS_NAMES.values()}
    empty_labels = 0
    invalid_lines = []
    missing_labels = []
    missing_images = []
    boxes_checked = 0

    print(f"\n--- {split.upper()} DATASET ---")
    print("Images:", len(images))
    print("Label files:", len(labels))

    for stem, image_path in image_map.items():
        if stem not in label_map:
            missing_labels.append(image_path.name)

    for stem, label_path in label_map.items():
        if stem not in image_map:
            missing_images.append(label_path.name)

    for label_path in labels:

        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        valid_content = [line.strip() for line in lines if line.strip()]

        if not valid_content:
            empty_labels += 1
            continue

        for line_number, line in enumerate(valid_content, start=1):

            values = line.split()

            try:
                if len(values) != 5:
                    raise ValueError("Expected 5 YOLO values")

                class_value = float(values[0])

                if not class_value.is_integer():
                    raise ValueError("Class ID must be an integer")

                class_id = int(class_value)

                if class_id not in CLASS_NAMES:
                    raise ValueError("Unknown class ID")

                x, y, w, h = map(float, values[1:])

                if not all(0 <= v <= 1 for v in [x, y, w, h]):
                    raise ValueError("Coordinates outside 0-1")

                if w <= 0 or h <= 0:
                    raise ValueError("Invalid box dimensions")

                if (x - w / 2 < 0 or x + w / 2 > 1
                        or y - h / 2 < 0 or y + h / 2 > 1):
                    raise ValueError("Bounding box outside image")

                class_counts[CLASS_NAMES[class_id]] += 1
                boxes_checked += 1

            except ValueError as error:
                invalid_lines.append(
                    f"{label_path.name}, line {line_number}: {error}"
                )

    for class_name, count in class_counts.items():
        print(f"{class_name} boxes: {count}")

    print("Empty negative labels:", empty_labels)
    print("Valid boxes:", boxes_checked)
    print("Images missing labels:", len(missing_labels))
    print("Labels missing images:", len(missing_images))
    print("Invalid annotation lines:", len(invalid_lines))

    for name in CLASS_NAMES.values():
        report.append({
            "Split": split,
            "Category": name,
            "Count": class_counts[name]
        })

    report.append({
        "Split": split,
        "Category": "Empty negative labels",
        "Count": empty_labels
    })

    report.append({
        "Split": split,
        "Category": "Images missing labels",
        "Count": len(missing_labels)
    })

    report.append({
        "Split": split,
        "Category": "Labels missing images",
        "Count": len(missing_images)
    })

    report.append({
        "Split": split,
        "Category": "Invalid annotation lines",
        "Count": len(invalid_lines)
    })

    if missing_labels:
        print("\nMissing label examples:", missing_labels[:10])

    if missing_images:
        print("\nMissing image examples:", missing_images[:10])

    if invalid_lines:
        print("\nInvalid annotation examples:", invalid_lines[:10])

# Save audit report
output_dir = Path("results/day14_dataset_audit")
output_dir.mkdir(parents=True, exist_ok=True)

report_path = output_dir / "dataset_audit.csv"

with open(report_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["Split", "Category", "Count"]
    )
    writer.writeheader()
    writer.writerows(report)

print("\n" + "=" * 55)
print("DAY 14 DATASET AUDIT COMPLETED")
print("Report:", report_path)
print("=" * 55)
