"""
Converts VisDrone annotation format to YOLO format.

VisDrone format: bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion
YOLO format:     class_id x_center y_center width height (normalized 0-1)

VisDrone categories:
    0: ignored regions
    1: pedestrian
    2: people
    3: bicycle
    4: car
    5: van
    6: truck
    7: tricycle
    8: awning-tricycle
    9: bus
    10: motor
    11: others

We only extract human classes (pedestrian=1, people=2) and merge them into a single class (0 = person).
"""

import os
from pathlib import Path
from PIL import Image
import shutil

# --- Configuration ---
BASE_DIR = Path(__file__).parent
DATASET_ROOT = BASE_DIR / "dataset"
SPLITS = [
    "VisDrone2019-DET-train/VisDrone2019-DET-train",
    "VisDrone2019-DET-val/VisDrone2019-DET-val",
    "VisDrone2019-DET-test-dev/VisDrone2019-DET-test-dev",
]

# Only human categories (pedestrian=1, people=2)
PERSON_CATEGORIES = {1, 2}

# Output directory
OUTPUT_ROOT = BASE_DIR / "dataset" / "visdrone_yolo"

def convert_visdrone_to_yolo(ann_path, img_path, out_label_dir, out_image_dir):
    """Converts VisDrone annotations to YOLO format for a single split."""
    out_label_dir.mkdir(parents=True, exist_ok=True)
    out_image_dir.mkdir(parents=True, exist_ok=True)

    ann_files = [f for f in os.listdir(ann_path) if f.endswith('.txt')]
    converted = 0
    skipped = 0

    for ann_file in ann_files:
        # Find corresponding image
        img_name = os.path.splitext(ann_file)[0]
        img_file = None
        for ext in ['.jpg', '.jpeg', '.png']:
            candidate = img_path / (img_name + ext)
            if candidate.exists():
                img_file = candidate
                break

        if img_file is None:
            skipped += 1
            continue

        # Get image dimensions
        img = Image.open(img_file)
        img_w, img_h = img.size

        # Read and convert annotation file
        yolo_lines = []
        with open(ann_path / ann_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(',')
                if len(parts) < 8:
                    continue

                bbox_left = int(parts[0])
                bbox_top = int(parts[1])
                bbox_width = int(parts[2])
                bbox_height = int(parts[3])
                # parts[4] = score (0 = ignore, 1 = consider)
                category = int(parts[5])

                # Keep only human classes
                if category not in PERSON_CATEGORIES:
                    continue

                # Skip rows where score=0 (ignored regions)
                score = int(parts[4])
                if score == 0:
                    continue

                # Convert to YOLO format (normalized)
                x_center = (bbox_left + bbox_width / 2) / img_w
                y_center = (bbox_top + bbox_height / 2) / img_h
                w_norm = bbox_width / img_w
                h_norm = bbox_height / img_h

                # Boundary checks
                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                w_norm = max(0, min(1, w_norm))
                h_norm = max(0, min(1, h_norm))

                # class_id = 0 (person)
                yolo_lines.append(f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")

        # Save only if there's at least 1 person in the image
        if yolo_lines:
            # Write label file
            out_label_file = out_label_dir / ann_file
            with open(out_label_file, 'w') as f:
                f.write('\n'.join(yolo_lines))

            # Copy image (copying instead of symlink for cross-platform compatibility)
            shutil.copy2(img_file, out_image_dir / img_file.name)
            converted += 1

    return converted, skipped

# --- Main Execution ---
if __name__ == '__main__':
    total_converted = 0
    total_skipped = 0

    for split in SPLITS:
        split_path = DATASET_ROOT / split
        ann_path = split_path / "annotations"
        img_path = split_path / "images"

        if not ann_path.exists():
            print(f"[SKIP] {split} - annotations folder not found")
            continue

        # Determine split name (train/val/test)
        if "train" in split.lower():
            split_name = "train"
        elif "val" in split.lower():
            split_name = "valid"
        else:
            split_name = "test"

        out_label_dir = OUTPUT_ROOT / split_name / "labels"
        out_image_dir = OUTPUT_ROOT / split_name / "images"

        print(f"[CONVERT] {split_name}...")
        converted, skipped = convert_visdrone_to_yolo(ann_path, img_path, out_label_dir, out_image_dir)
        print(f"  -> {converted} images converted, {skipped} skipped")
        total_converted += converted
        total_skipped += skipped

    # Create YAML file
    yaml_content = f"""path: {OUTPUT_ROOT.as_posix()}
train: train/images
val: valid/images
test: test/images

names:
  0: person
"""
    yaml_path = OUTPUT_ROOT / "data.yaml"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"\n[OK] Total {total_converted} images converted.")
    print(f"[OK] YAML file: {yaml_path}")
    print(f"[OK] Output directory: {OUTPUT_ROOT}")

