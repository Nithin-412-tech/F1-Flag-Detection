
from pathlib import Path
import yaml
import torch
from ultralytics import YOLO

# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL = Path(
    r"C:\Users\baldu\runs\detect\runs\day17_negative_experiment"
    r"\yolov8n_50negatives-2\weights\best.pt"
)

DATA = Path("data_day21_blue_barrier.yaml")

NEW_NEGATIVE = Path(
    "datasets/images/train/blue_barrier_hn_01.jpg"
)

NEW_LABEL = Path(
    "datasets/labels/train/blue_barrier_hn_01.txt"
)

TRAIN_LIST = Path("datasets/day21_train_blue_barrier.txt")

# ==========================================
# 2. SAFETY CHECKS
# ==========================================

for path in [MODEL, DATA, NEW_NEGATIVE, NEW_LABEL, TRAIN_LIST]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU not available!")

print("GPU:", torch.cuda.get_device_name(0))

if NEW_LABEL.stat().st_size != 0:
    raise ValueError("Blue barrier label must be empty!")

train_files = [
    line.strip()
    for line in TRAIN_LIST.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

if len(train_files) != 235:
    raise ValueError(
        f"Expected 235 training images, found {len(train_files)}"
    )
# Add this directly below
blue_barrier_files = [
    p for p in train_files
    if "blue_barrier_hn_" in p.lower()
]

if len(blue_barrier_files) != 6:
    raise ValueError("Expected exactly 6 Blue barrier negatives!")
if any("people_hn_" in p.lower() for p in train_files):
    raise ValueError("People negatives must be excluded!")

if not any("blue_barrier_hn_01.jpg" in p for p in train_files):
    raise ValueError("New Blue barrier is missing from training list!")

config = yaml.safe_load(DATA.read_text(encoding="utf-8"))

assert config["names"] == {
    0: "Yellow",
    1: "Red",
    2: "Green",
    3: "Blue"
}, "Class mapping mismatch!"

print("\nAll dataset checks passed.")
print("Training images:", len(train_files))
print("People negatives excluded: 12")
print("Blue barrier negative: included")

# ==========================================
# 3. LOAD DAY 17 BASELINE MODEL
# ==========================================

print("\nLoading Day 17 baseline model...")

model = YOLO(str(MODEL))

# ==========================================
# 4. CONTROLLED GPU FINE-TUNING
# ==========================================

print("\nSTARTING DAY 21 GPU TRAINING")

results = model.train(
    data=str(DATA.resolve()),

    epochs=15,
    imgsz=640,
    batch=8,

    device=0,
    workers=0,

    optimizer="AdamW",
    lr0=0.0001,
    lrf=0.01,

    warmup_epochs=1,
    patience=5,
    close_mosaic=3,

    cache=False,
    plots=True,
    val=True,
    save=True,
    save_period=5,
    seed=42,

    project="runs/day21_blue_barrier",
    name="day17_blue_barrier_v1",
    exist_ok=False
)

print("\nDAY 21 TRAINING COMPLETED")
print("Results:", results.save_dir)
print("Day 17 baseline remains unchanged.")
