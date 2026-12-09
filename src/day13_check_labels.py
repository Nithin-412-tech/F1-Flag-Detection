
import cv2
from pathlib import Path

# Dataset folders
image_dir = Path("datasets/images/train")
label_dir = Path("datasets/labels/train")

# Output folder
output_dir = Path("results/day13_label_check")
output_dir.mkdir(parents=True, exist_ok=True)

timestamps = [
    "0060", "0080", "0100", "0120",
    "0140", "0160", "0180", "0200"
]

print("Checking MotoGP YOLO annotations...\n")

checked = 0

for timestamp in timestamps:

    name = f"motogp_yellow_{timestamp}"

    # Find image with JPG, JPEG or PNG extension
    image_path = next(
        (
            image_dir / f"{name}{ext}"
            for ext in [".jpg", ".jpeg", ".png"]
            if (image_dir / f"{name}{ext}").exists()
        ),
        None
    )

    label_path = label_dir / f"{name}.txt"

    if image_path is None:
        print(f"Image missing: {name}")
        continue

    if not label_path.exists():
        print(f"Label missing: {name}")
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not load image: {name}")
        continue

    height, width = image.shape[:2]

    print(f"\nChecking: {name}")
    print(f"Image size: {width} x {height}")

    with open(label_path, "r") as file:
        lines = file.readlines()

    if not lines:
        print("WARNING: Empty label file")

    for line in lines:

        values = line.strip().split()

        if len(values) != 5:
            print("WARNING: Invalid YOLO annotation:", line.strip())
            continue

        class_id, xc, yc, bw, bh = map(float, values)

        if class_id != 0:
            print("WARNING: Unexpected class ID:", class_id)

        # Convert normalized YOLO coordinates to pixels
        x1 = int((xc - bw / 2) * width)
        y1 = int((yc - bh / 2) * height)
        x2 = int((xc + bw / 2) * width)
        y2 = int((yc + bh / 2) * height)

        # Keep coordinates within the image
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:
            print("WARNING: Invalid bounding box")
            continue

        # Draw bounding box
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            "Yellow Flag",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        print(f"Class: {int(class_id)} | Box: ({x1}, {y1}, {x2}, {y2})")

    # Save annotated preview
    output_path = output_dir / f"{name}_check.jpg"
    cv2.imwrite(str(output_path), image)

    checked += 1
    print("Preview saved:", output_path)

print("\nAnnotation inspection completed!")
print("Images checked:", checked)
print("Preview folder:", output_dir.resolve())
