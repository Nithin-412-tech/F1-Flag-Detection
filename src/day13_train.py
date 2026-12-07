from pathlib import Path
from ultralytics import YOLO

# Use Day 9 as the baseline model
model_path = Path(
    r"C:\Users\baldu\runs\detect\f1_flags_day9_hard_negatives\weights\best.pt"
)

# Check required files
if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

if not Path("data.yaml").exists():
    raise FileNotFoundError("data.yaml not found")

print("Loading Day 9 baseline model...")
model = YOLO(str(model_path))

print("Starting Day 13 training...")

results = model.train(
    data="data.yaml",
    epochs=30,
    imgsz=640,
    batch=2,
    workers=0,
    patience=8,
    device="cpu",
    name="f1_flags_day13_motogp_yellow"
)

print("Day 13 training completed!")