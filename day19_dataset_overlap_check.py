import cv2
import csv
import hashlib
import numpy as np
from pathlib import Path
from itertools import combinations

ROOT = Path("datasets")
REPORT = Path("day19_dataset_overlap_report.csv")

EXTENSIONS = {".jpg", ".jpeg", ".png"}
PHASH_THRESHOLD = 8


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def perceptual_hash(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    resized = cv2.resize(image, (32, 32))
    dct = cv2.dct(np.float32(resized))

    low = dct[:8, :8]
    median = np.median(low.flatten()[1:])

    return low > median


def main():

    images = []

    for split in ["train", "val"]:
        folder = ROOT / "images" / split

        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                images.append({
                    "path": path,
                    "split": split,
                    "sha": sha256(path),
                    "phash": perceptual_hash(path)
                })

    print(f"\nImages inspected: {len(images)}")

    exact_pairs = []
    near_pairs = []

    # Exact duplicate checking
    for first, second in combinations(images, 2):

        if first["sha"] == second["sha"]:
            exact_pairs.append((
                first, second, 0
            ))

    # Visual similarity checking
    for first, second in combinations(images, 2):

        if first["phash"] is None or second["phash"] is None:
            continue

        distance = int(np.count_nonzero(
            first["phash"] != second["phash"]
        ))

        if 0 < distance <= PHASH_THRESHOLD:
            near_pairs.append((
                first, second, distance
            ))

    rows = []

    for first, second, distance in exact_pairs:
        rows.append([
            "EXACT_DUPLICATE",
            first["split"],
            str(first["path"]),
            second["split"],
            str(second["path"]),
            distance
        ])

    for first, second, distance in near_pairs:
        rows.append([
            "VISUAL_REVIEW",
            first["split"],
            str(first["path"]),
            second["split"],
            str(second["path"]),
            distance
        ])

    with REPORT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Match_Type",
            "Split_1",
            "Image_1",
            "Split_2",
            "Image_2",
            "Hash_Distance"
        ])

        writer.writerows(rows)

    print("\n========== OVERLAP AUDIT ==========")
    print("Exact duplicate pairs:", len(exact_pairs))
    print("Similar-image candidates:", len(near_pairs))

    cross_split_exact = sum(
        a["split"] != b["split"]
        for a, b, _ in exact_pairs
    )

    cross_split_near = sum(
        a["split"] != b["split"]
        for a, b, _ in near_pairs
    )

    print("Exact duplicates across train/val:", cross_split_exact)
    print("Similar candidates across train/val:", cross_split_near)

    print("\nReport saved:", REPORT)

    if not exact_pairs and not near_pairs:
        print("No duplicate candidates found.")

    else:
        print("\nReview the reported image pairs manually.")
        print("No images were deleted or modified.")


if __name__ == "__main__":
    main()