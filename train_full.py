"""
Full capacity training script for YOLOv8 on VisDrone dataset.
Increases resolution to 1280x1280 for small object detection.
"""
from pathlib import Path
from ultralytics import YOLO

def main():
    BASE    = Path(__file__).parent
    DATASET = BASE / "dataset" / "visdrone_yolo"  # Using the FULL dataset this time
    RUNS    = BASE / "runs"

    # Dynamically recreate yaml to prevent any Turkish character ('ğ') path issues
    yaml_content = f"""train: {(DATASET / "train" / "images").as_posix()}
val: {(DATASET / "valid" / "images").as_posix()}
test: {(DATASET / "test"  / "images").as_posix()}

names:
  0: person
"""
    yaml_path = DATASET / "data_auto_full.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"[OK] YAML dynamically created: {yaml_path}")

    # Start fresh from COCO weights to avoid data leakage
    model = YOLO("yolov8m.pt")
    
    print("\n[INFO] Starting full capacity training (5684 images) at 1280x1280...")
    model.train(
        data        = str(yaml_path),
        epochs      = 100,          # Increased to 100 epochs for better convergence with heavy augmentations
        imgsz       = 1280,         # CRITICAL: High resolution for small objects
        batch       = 4,            # Reduced to 4 to strictly prevent spilling into shared system memory
        device      = 0,
        project     = str(RUNS),
        name        = "visdrone_full_1280",
        exist_ok    = True,
        workers     = 4,
        # --- Augmentations ---
        mosaic      = 1.0,
        close_mosaic= 10,
        scale       = 0.9,
        translate   = 0.2,
        fliplr      = 0.5,
        hsv_h       = 0.015,
        hsv_s       = 0.7,
        hsv_v       = 0.4,
        erasing     = 0.4,
        copy_paste  = 0.1,
    )

    print("\n[OK] Training completed!")
    print(f"Results: {RUNS / 'visdrone_full_1280'}")

if __name__ == "__main__":
    main()
