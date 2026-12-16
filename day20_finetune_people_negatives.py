from pathlib import Path
import yaml
import cv2
import torch
from ultralytics import YOLO

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA = Path("data.yaml")

MODEL = Path(
    r"C:\Users\baldu\runs\detect\runs\day17_negative_experiment"
    r"\yolov8n_50negatives-2\weights\best.pt"
)

SOURCE = Path(
    "day20_hard_negative_candidates/red_clothing_people"
)

EXPECTED_NEGATIVES = 12

# ==========================================
# 2. CHECK FILES AND GPU
# ==========================================

if not DATA.exists():
    raise FileNotFoundError(DATA)

if not MODEL.exists():
    raise FileNotFoundError(MODEL)

if not torch.cuda.is_available():
    raise RuntimeError("RTX 4060 CUDA is unavailable!")

print("GPU:", torch.cuda.get_device_name(0))

# ==========================================
# 3. VERIFY DATASET
# ==========================================

config = yaml.safe_load(DATA.read_text(encoding="utf-8"))

dataset_root = Path(config.get("path", DATA.resolve().parent))

if not dataset_root.is_absolute():
    dataset_root = (DATA.resolve().parent / dataset_root).resolve()

train_dir = dataset_root / config["train"]
val_dir = dataset_root / config["val"]

if not train_dir.is_absolute():
    train_dir = dataset_root / config["train"]

if not val_dir.is_absolute():
    val_dir = dataset_root / config["val"]

label_dir = dataset_root / "labels" / "train"

extensions = {".jpg", ".jpeg", ".png"}

train_images = [
    p for p in train_dir.iterdir()
    if p.suffix.lower() in extensions
]

val_images = [
    p for p in val_dir.iterdir()
    if p.suffix.lower() in extensions
]

people_images = [
    p for p in train_images
    if p.name.startswith("people_hn_")
]

print("\nDATASET CHECK")
print("Training images:", len(train_images))
print("Validation images:", len(val_images))
print("People negatives:", len(people_images))

if len(people_images) != EXPECTED_NEGATIVES:
    raise ValueError("Expected exactly 12 people negative images!")

if len(train_images) != 241 or len(val_images) != 44:
    raise ValueError("Unexpected dataset counts. Check dataset first.")

for image_path in people_images:

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Unreadable image: {image_path}")

    label_path = label_dir / f"{image_path.stem}.txt"

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    if label_path.stat().st_size != 0:
        raise ValueError(
            f"Negative label is not empty: {label_path}"
        )

print("\nDataset integrity checks passed.")

# ==========================================
# 4. LOAD EXISTING GPU MODEL
# ==========================================

print("\nLoading previous GPU-trained checkpoint...")

model = YOLO(str(MODEL))

# ==========================================
# 5. FINE-TUNE ON RTX 4060
# ==========================================

print("\nSTARTING DAY 20 FINE-TUNING")

results = model.train(
    data=str(DATA.resolve()),

    epochs=20,
    imgsz=640,
    batch=8,

    device=0,
    workers=0,

    optimizer="AdamW",
    lr0=0.0005,
    lrf=0.01,

    patience=8,
    warmup_epochs=2,

    close_mosaic=5,
    cache=False,

    project="runs/day20_people_hard_negative",
    name="yolov8n_people_hn_v1",

    exist_ok=False,
    save=True,
    save_period=5,
    plots=True,
    val=True,
    seed=42
)

print("\nDAY 20 TRAINING COMPLETED")
print("Results:", results.save_dir)
print("Previous checkpoint remains unchanged.")