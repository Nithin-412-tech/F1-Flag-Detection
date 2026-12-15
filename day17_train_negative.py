from pathlib import Path
import csv
import yaml
import cv2
from ultralytics import YOLO

DATA = Path("data.yaml")
MODEL = Path("yolov8n.pt")
REPORT = Path("day16_negative_import_report.csv")

CONFIRMED_FLAG_FREE = True

def verify_dataset():

    config = yaml.safe_load(DATA.read_text(encoding="utf-8"))

    root = Path(config.get("path", "."))
    if not root.is_absolute():
        root = DATA.resolve().parent / root

    with REPORT.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))

    imported = {"train": set(), "val": set()}

    for row in records:
        split = row["Split"]
        imported[split].add(row["Image"])

    if len(records) != 50:
        raise ValueError("Import report must contain 50 records")

    expected = {
        "train": (189, 40, 229),
        "val": (34, 10, 44)
    }

    print("\n========== DATASET VERIFICATION ==========")

    for split, (original, negative, total) in expected.items():

        image_dir = root / config[split]
        label_dir = root / "labels" / split

        images = [
            p for p in image_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]

        image_names = {p.name for p in images}
        new_names = imported[split]

        if not new_names.issubset(image_names):
            raise ValueError(f"{split}: imported images missing")

        missing_labels = []
        invalid_negative_labels = []
        unreadable = []

        for image in images:
            label = label_dir / f"{image.stem}.txt"

            if not label.exists():
                missing_labels.append(image.name)

            if image.name in new_names:
                if label.exists() and label.stat().st_size != 0:
                    invalid_negative_labels.append(image.name)

            if cv2.imread(str(image)) is None:
                unreadable.append(image.name)

        original_count = len(images) - len(new_names)

        print(f"\n{split.upper()}")
        print("Original:", original_count)
        print("New negatives:", len(new_names))
        print("Total:", len(images))
        print("Missing labels:", len(missing_labels))
        print("Invalid negative labels:", len(invalid_negative_labels))
        print("Unreadable:", len(unreadable))

        if (
            original_count != original
            or len(new_names) != negative
            or len(images) != total
            or missing_labels
            or invalid_negative_labels
            or unreadable
        ):
            raise ValueError(f"{split}: verification failed")

    print("\nALL DATASET CHECKS PASSED!")
    print("Original images preserved: 223")
    print("New negative images: 50")
    print("Total images: 273")


def main():
    verify_dataset()

    if not CONFIRMED_FLAG_FREE:
        print("\nTraining not started.")
        print("Full-resolution flag inspection is still required.")
        return

    model = YOLO(str(MODEL))

    model.train(
        data=str(DATA),
        epochs=40,
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        patience=10,
        project="runs/day17_negative_experiment",
        name="yolov8n_50negatives",
        exist_ok=False,
        save=True,
        save_period=10,
        plots=True,
        cache=False,
        seed=42
    )


if __name__ == "__main__":
    main()