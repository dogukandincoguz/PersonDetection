"""
Selects 100 random images from the validation set,
runs inference using the model, and saves the results.
"""
import random
import shutil
from pathlib import Path
from ultralytics import YOLO

random.seed(42)

BASE      = Path(__file__).parent
VAL_IMGS  = BASE / "dataset" / "visdrone_yolo_small" / "valid" / "images"
WEIGHTS   = BASE / "runs" / "visdrone_small_v2" / "weights" / "best.pt"
OUT_DIR   = BASE / "runs" / "inference_100"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Select 100 random images
all_imgs = list(VAL_IMGS.glob("*.jpg")) + list(VAL_IMGS.glob("*.png"))
selected = random.sample(all_imgs, min(100, len(all_imgs)))

# Copy to temporary folder
tmp_dir = BASE / "runs" / "_tmp_inference"
if tmp_dir.exists():
    shutil.rmtree(tmp_dir)
tmp_dir.mkdir()
for img in selected:
    shutil.copy2(img, tmp_dir / img.name)

print(f"[OK] {len(selected)} images selected")

# Run model
model = YOLO(str(WEIGHTS))
results = model.predict(
    source      = str(tmp_dir),
    imgsz       = 640,
    conf        = 0.25,       # confidence threshold
    iou         = 0.45,       # NMS threshold
    device      = 0,
    save        = True,       # save drawn bounding boxes
    save_txt    = False,
    project     = str(BASE / "runs"),
    name        = "inference_100",
    exist_ok    = True,
    line_width  = 2,
)

# Clean up temporary folder
shutil.rmtree(tmp_dir)

print(f"\n[OK] Inference completed!")
print(f"Results: {BASE / 'runs' / 'inference_100'}")
print(f"Total: {len(selected)} images")

