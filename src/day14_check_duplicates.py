
from pathlib import Path
import cv2
import numpy as np
import hashlib

TRAIN_DIR = Path("datasets/images/train")
VAL_DIR = Path("datasets/images/val")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
PHASH_THRESHOLD = 6


def get_images(folder):
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def exact_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def perceptual_hash(path):
    image = cv2.imread(str(path))

    if image is None:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32))

    dct = cv2.dct(np.float32(resized))
    low_frequency = dct[:8, :8]

    median = np.median(low_frequency.flatten()[1:])
    bits = low_frequency > median

    value = 0

    for bit in bits.flatten():
        value = (value << 1) | int(bit)

    return value


def hamming_distance(hash1, hash2):
    return (hash1 ^ hash2).bit_count()


train_images = get_images(TRAIN_DIR)
val_images = get_images(VAL_DIR)

print("=" * 60)
print("DAY 14 - TRAIN / VALIDATION DUPLICATE CHECK")
print("=" * 60)

print("Training images:", len(train_images))
print("Validation images:", len(val_images))

# Calculate hashes
train_records = []
val_records = []

for path in train_images:
    image_hash = perceptual_hash(path)

    if image_hash is not None:
        train_records.append({
            "path": path,
            "exact": exact_hash(path),
            "perceptual": image_hash
        })

for path in val_images:
    image_hash = perceptual_hash(path)

    if image_hash is not None:
        val_records.append({
            "path": path,
            "exact": exact_hash(path),
            "perceptual": image_hash
        })

# Compare training and validation
exact_duplicates = []
similar_pairs = []

for train_item in train_records:
    for val_item in val_records:

        distance = hamming_distance(
            train_item["perceptual"],
            val_item["perceptual"]
        )

        if train_item["exact"] == val_item["exact"]:
            exact_duplicates.append(
                (train_item["path"], val_item["path"])
            )

        elif distance <= PHASH_THRESHOLD:
            similar_pairs.append(
                (
                    train_item["path"],
                    val_item["path"],
                    distance
                )
            )

print("\nEXACT DUPLICATES:", len(exact_duplicates))

for train_path, val_path in exact_duplicates:
    print("TRAIN:", train_path)
    print("VAL:  ", val_path)
    print()

print("\nPOSSIBLE VISUAL DUPLICATES:", len(similar_pairs))

for train_path, val_path, distance in similar_pairs:
    print(f"Distance: {distance}")
    print("TRAIN:", train_path)
    print("VAL:  ", val_path)
    print()

if not exact_duplicates and not similar_pairs:
    print("No cross-split duplicate candidates found.")

print("\nDuplicate check completed!")
