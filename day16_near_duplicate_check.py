import cv2
import numpy as np
import csv
from pathlib import Path
from itertools import combinations

ROOT = Path("day16_verified_negative_images")
REPORT = Path("day16_near_duplicate_candidates.csv")

EXTENSIONS = {".jpg", ".jpeg", ".png"}
THRESHOLD = 8

def calculate_phash(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    resized = cv2.resize(image, (32, 32))
    dct = cv2.dct(np.float32(resized))

    low_frequency = dct[:8, :8]
    median = np.median(low_frequency.flatten()[1:])

    return low_frequency > median


files = sorted([
    path for path in ROOT.rglob("*")
    if path.is_file() and path.suffix.lower() in EXTENSIONS
])

hashes = {}

print("\nCalculating perceptual hashes...")

for path in files:
    phash = calculate_phash(path)

    if phash is not None:
        hashes[path] = phash

print(f"Images processed: {len(hashes)}")

candidates = []

print("\nChecking similar image pairs...\n")

for file1, file2 in combinations(hashes.keys(), 2):
    distance = np.count_nonzero(hashes[file1] != hashes[file2])

    if distance <= THRESHOLD:
        category = (
            "STRONG MATCH" if distance <= 5
            else "REVIEW"
        )

        candidates.append([
            str(file1),
            str(file2),
            distance,
            category
        ])

        print(f"{category}:")
        print(f"  {file1.name}")
        print(f"  {file2.name}")
        print(f"  Distance: {distance}\n")

with open(REPORT, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Image 1",
        "Image 2",
        "Hash Distance",
        "Result"
    ])
    writer.writerows(candidates)

print("========== SUMMARY ==========")
print(f"Images processed: {len(hashes)}")
print(f"Possible similar pairs: {len(candidates)}")
print(f"Report saved: {REPORT}")

if not candidates:
    print("No near-duplicate candidates found.")
else:
    print("Review the reported pairs manually.")