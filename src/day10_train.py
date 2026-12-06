from pathlib import Path
from ultralytics import YOLO

# Load the best model from Day 9
model_path = Path(
    r"C:\Users\baldu\runs\detect\f1_flags_day9_hard_negatives\weights\best.pt"
)

# Check required files
if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

if not Path("data.yaml").exists():
    raise FileNotFoundError("data.yaml not found in project folder")

print("Loading Day 9 model...")
model = YOLO(str(model_path))

print("Starting Day 10 training...")

results = model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=2,
    workers=0,
    name="f1_flags_day10_targeted_hard_negatives"
)

print("Day 10 training completed!")