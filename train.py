"""
YOLOv8 training script - with Random Crop augmentation.
Uses RandomSizedBBoxSafeCrop via Albumentations.
"""
from pathlib import Path
from ultralytics import YOLO


def main():
    BASE    = Path(__file__).parent
    DATASET = BASE / "dataset" / "visdrone_yolo_small"
    RUNS    = BASE / "runs"

    yaml_content = f"""train: {(DATASET / "train" / "images").as_posix()}
val: {(DATASET / "valid" / "images").as_posix()}
test: {(DATASET / "test"  / "images").as_posix()}

names:
  0: person
"""
    yaml_path = DATASET / "data_auto.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"[OK] YAML created: {yaml_path}")

    model = YOLO("yolov8m.pt")
    model.train(
        data        = str(yaml_path),
        epochs      = 50,
        imgsz       = 640,
        batch       = 16,
        device      = 0,
        project     = str(RUNS),
        name        = "visdrone_small_v2",
        exist_ok    = True,
        workers     = 4,
        # --- Augmentations ---
        mosaic      = 1.0,          # Mosaic enabled
        close_mosaic= 10,           # Disable in last 10 epochs
        scale       = 0.9,          # Random scale/crop: 0.1x-1.9x zoom (crop effect)
        translate   = 0.2,          # Increased translation
        fliplr      = 0.5,          # Horizontal flip
        hsv_h       = 0.015,        # Hue
        hsv_s       = 0.7,          # Saturation
        hsv_v       = 0.4,          # Value (brightness)
        erasing     = 0.4,          # Random erasing
        copy_paste  = 0.1,          # Copy-paste small objects
    )

    print("\n[OK] Training completed!")
    print(f"Results: {RUNS / 'visdrone_small_v2'}")


if __name__ == "__main__":
    main()

