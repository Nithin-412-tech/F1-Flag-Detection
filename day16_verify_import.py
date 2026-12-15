from pathlib import Path
import cv2
import csv

ROOT = Path("datasets")
REPORT = Path("day16_negative_import_report.csv")

errors = []

with REPORT.open("r", encoding="utf-8-sig", newline="") as f:
    imported = list(csv.DictReader(f))

print("\n========== DAY 16 FINAL VERIFICATION ==========")

print("Imported records:", len(imported))

for split, expected_original in [("train", 189), ("val", 34)]:

    image_dir = ROOT / "images" / split
    label_dir = ROOT / "labels" / split

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    records = [r for r in imported if r["Split"] == split]
    imported_names = {r["Image"] for r in records}

    original_count = len(images) - len(imported_names)
    missing = []
    unreadable = []
    nonempty = []

    for image in images:
        label = label_dir / f"{image.stem}.txt"

        if not label.exists():
            missing.append(image.name)

        if cv2.imread(str(image)) is None:
            unreadable.append(image.name)

    for name in imported_names:
        label = label_dir / f"{Path(name).stem}.txt"

        if not label.exists() or label.stat().st_size != 0:
            nonempty.append(name)

    print(f"\n{split.upper()}")
    print("Existing images:", original_count)
    print("New negative images:", len(imported_names))
    print("Total images:", len(images))
    print("Missing labels:", len(missing))
    print("Invalid negative labels:", len(nonempty))
    print("Unreadable images:", len(unreadable))

    if original_count != expected_original:
        errors.append("Original image count mismatch")

    if len(imported_names) != (40 if split == "train" else 10):
        errors.append("Negative import count mismatch")

    if missing or nonempty or unreadable:
        errors.append(f"{split} integrity check failed")

print("\n========== FINAL RESULT ==========")

if errors:
    print("VERIFICATION FAILED:")
    for error in errors:
        print(error)
else:
    print("ALL CHECKS PASSED!")
    print("Original images preserved: 223")
    print("New negative images: 50")
    print("Final dataset images: 273")