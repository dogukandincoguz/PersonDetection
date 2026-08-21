"""
Creates a small subset from the visdrone_yolo dataset by random sampling.
Train: 1000, Valid: 250, Test: 250
"""

from pathlib import Path
import shutil
import random

random.seed(42)  # For reproducibility

BASE_DIR = Path(__file__).parent
SRC_ROOT = BASE_DIR / "dataset" / "visdrone_yolo"
DST_ROOT = BASE_DIR / "dataset" / "visdrone_yolo_small"

LIMITS = {
    "train": 1000,
    "valid": 250,
    "test":  250,
}

for split, limit in LIMITS.items():
    src_img_dir = SRC_ROOT / split / "images"
    src_lbl_dir = SRC_ROOT / split / "labels"
    dst_img_dir = DST_ROOT / split / "images"
    dst_lbl_dir = DST_ROOT / split / "labels"

    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    if not src_img_dir.exists():
        continue

    # List image files
    all_images = [f for f in src_img_dir.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png')]

    # Sample randomly if exceeds limit, otherwise take all
    sampled = random.sample(all_images, min(limit, len(all_images)))

    copied = 0
    skipped = 0
    for img_path in sampled:
        lbl_file = img_path.stem + ".txt"
        src_lbl = src_lbl_dir / lbl_file

        if not src_lbl.exists():
            skipped += 1
            continue

        shutil.copy2(img_path, dst_img_dir / img_path.name)
        shutil.copy2(src_lbl, dst_lbl_dir / lbl_file)
        copied += 1

    print(f"[{split:5s}] {copied} images copied, {skipped} skipped")

# Create data.yaml
yaml_content = f"""path: {DST_ROOT.as_posix()}
train: train/images
val: valid/images
test: test/images

names:
  0: person
"""
yaml_path = DST_ROOT / "data.yaml"
with open(yaml_path, "w") as f:
    f.write(yaml_content)

print(f"\n[OK] Subset created: {DST_ROOT}")
print(f"[OK] data.yaml: {yaml_path}")

