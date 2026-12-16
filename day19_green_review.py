import cv2
import csv
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# Paths
MODEL_PATH = Path(
    r"C:\Users\baldu\runs\detect\runs\day17_negative_experiment"
    r"\yolov8n_50negatives-2\weights\best.pt"
)

IMAGE_DIR = Path("datasets/images/val")
LABEL_DIR = Path("datasets/labels/val")

IMAGE_NAMES = [
    "green10.png",
    "green9.png",
    "green_extra3.jpg",
    "green_extra_23.jpg",
    "green_extra_24.jpg",
]

CLASS_NAMES = {
    0: "Yellow",
    1: "Red",
    2: "Green",
    3: "Blue"
}

COLORS = {
    0: (0, 255, 255),
    1: (0, 0, 255),
    2: (0, 255, 0),
    3: (255, 0, 0)
}


def read_annotations(label_path):
    annotations = []

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    for line in label_path.read_text().splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        cls, x, y, w, h = map(float, parts)

        annotations.append({
            "class": int(cls),
            "x": x,
            "y": y,
            "w": w,
            "h": h
        })

    return annotations


def fit_image(image, width=640, height=340):
    h, w = image.shape[:2]

    scale = min(width / w, height / h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h))

    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    x_offset = (width - new_w) // 2
    y_offset = (height - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    return canvas, scale, x_offset, y_offset


def draw_box(image, box, color, label):
    x1, y1, x2, y2 = map(int, box)

    cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)

    cv2.putText(
        image,
        label,
        (x1, max(y1 - 8, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    print("Loading GPU model...")
    model = YOLO(str(MODEL_PATH))

    output = np.full(
        (len(IMAGE_NAMES) * 395, 1280, 3),
        35,
        dtype=np.uint8
    )

    summary = []

    for index, name in enumerate(IMAGE_NAMES):

        image_path = IMAGE_DIR / name
        label_path = LABEL_DIR / f"{Path(name).stem}.txt"

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        height, width = image.shape[:2]

        ground_truth = read_annotations(label_path)

        results = model.predict(
            source=image,
            imgsz=640,
            conf=0.25,
            device=0,
            verbose=False
        )

        prediction = results[0]

        gt_panel, scale, ox, oy = fit_image(image)
        pred_panel, _, _, _ = fit_image(image)

        # Draw actual annotations.
        for item in ground_truth:

            cls = item["class"]

            x = item["x"] * width
            y = item["y"] * height
            w = item["w"] * width
            h = item["h"] * height

            box = (
                ox + (x - w / 2) * scale,
                oy + (y - h / 2) * scale,
                ox + (x + w / 2) * scale,
                oy + (y + h / 2) * scale
            )

            draw_box(
                gt_panel,
                box,
                COLORS.get(cls, (255, 255, 255)),
                f"GT: {CLASS_NAMES.get(cls, str(cls))}"
            )

        # Draw model predictions.
        green_predictions = 0

        all_predictions = (
            prediction.boxes
            if prediction.boxes is not None
            else []
        )

        for box_data in all_predictions:

            cls = int(box_data.cls.item())
            confidence = float(box_data.conf.item())

            x1, y1, x2, y2 = box_data.xyxy[0].tolist()

            box = (
                ox + x1 * scale,
                oy + y1 * scale,
                ox + x2 * scale,
                oy + y2 * scale
            )

            class_name = CLASS_NAMES.get(cls, str(cls))

            if cls == 2:
                green_predictions += 1

            draw_box(
                pred_panel,
                box,
                COLORS.get(cls, (255, 255, 255)),
                f"{class_name} {confidence:.2f}"
            )

        green_gt = sum(
            item["class"] == 2 for item in ground_truth
        )

        y_start = index * 395

        cv2.putText(
            output,
            name,
            (10, y_start + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        output[
            y_start + 40:y_start + 380,
            0:640
        ] = gt_panel

        output[
            y_start + 40:y_start + 380,
            640:1280
        ] = pred_panel

        cv2.putText(
            output,
            "GROUND TRUTH",
            (10, y_start + 375),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.putText(
            output,
            "GPU PREDICTIONS",
            (650, y_start + 375),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        summary.append([
            name,
            green_gt,
            green_predictions,
            len(all_predictions)
        ])

        print(
            f"{name}: GT Green={green_gt}, "
            f"Predicted Green={green_predictions}, "
            f"All predictions={len(all_predictions)}"
        )

    cv2.imwrite("day19_green_review.jpg", output)

    with open(
        "day19_green_review_summary.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Image",
            "Ground Truth Green",
            "Predicted Green",
            "All Predictions"
        ])

        writer.writerows(summary)

    print("\nGREEN REVIEW COMPLETED")
    print("Contact sheet: day19_green_review.jpg")
    print("Summary: day19_green_review_summary.csv")


if __name__ == "__main__":
    main()