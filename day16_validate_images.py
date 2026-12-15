import cv2
import csv
from pathlib import Path

ROOT = Path("day16_verified_negative_images")
REPORT = Path("day16_validation_report.csv")

MIN_WIDTH = 640
MIN_HEIGHT = 360

extensions = {".jpg", ".jpeg", ".png"}

results = []
total = 0

print("\n========== DAY 16 IMAGE VALIDATION ==========\n")

for folder in sorted(ROOT.iterdir()):
    if not folder.is_dir():
        continue

    print(f"\nChecking: {folder.name}")

    files = [
        p for p in folder.iterdir()
        if p.suffix.lower() in extensions
    ]

    readable = 0

    for path in sorted(files):
        total += 1
        img = cv2.imread(str(path))

        if img is None:
            status = "CORRUPTED"
            width = height = 0
            print(f"ERROR: {path.name} - Cannot read")
        else:
            height, width = img.shape[:2]
            readable += 1

            if width < MIN_WIDTH or height < MIN_HEIGHT:
                status = "LOW_RESOLUTION"
                print(f"WARNING: {path.name} - {width}x{height}")
            else:
                status = "OK"
                print(f"OK: {path.name} - {width}x{height}")

        results.append([
            folder.name,
            path.name,
            width,
            height,
            status
        ])

    print(f"Readable: {readable}/{len(files)}")

with open(REPORT, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Category", "Filename", "Width",
        "Height", "Status"
    ])
    writer.writerows(results)

print("\n========== SUMMARY ==========")
print(f"Total images: {total}")
print(f"Readable: {sum(r[4] != 'CORRUPTED' for r in results)}")
print(f"Corrupted: {sum(r[4] == 'CORRUPTED' for r in results)}")
print(f"Low resolution: {sum(r[4] == 'LOW_RESOLUTION' for r in results)}")
print(f"Report saved: {REPORT}")
