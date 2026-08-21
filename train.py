"""
YOLOv8 egitim scripti - Random Crop augmentation ile.
Albumentations uzerinden RandomSizedBBoxSafeCrop kullanilir.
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
    print(f"[OK] YAML olusturuldu: {yaml_path}")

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
        # --- Augmentasyonlar ---
        mosaic      = 1.0,          # Mosaic acik
        close_mosaic= 10,           # Son 10 epoch'ta kapat
        scale       = 0.9,          # Random scale/crop: 0.1x-1.9x arasi zoom (crop etkisi)
        translate   = 0.2,          # Kaydirma arttirildi
        fliplr      = 0.5,          # Yatay flip
        hsv_h       = 0.015,        # Renk tonu
        hsv_s       = 0.7,          # Doygunluk
        hsv_v       = 0.4,          # Parlaklik
        erasing     = 0.4,          # Random erasing
        copy_paste  = 0.1,          # Kucuk objeleri kopyala-yapistir
    )

    print("\n[TAMAM] Egitim bitti!")
    print(f"Sonuclar: {RUNS / 'visdrone_small_v2'}")


if __name__ == "__main__":
    main()
