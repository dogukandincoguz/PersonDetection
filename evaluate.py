"""
Egitilen YOLOv8 modelini validation ve test setlerinde degerlendirir.
mAP50, mAP50-95, Precision, Recall metriklerini raporlar.
"""
from pathlib import Path
from ultralytics import YOLO


def evaluate():
    BASE      = Path(__file__).parent
    DATASET   = BASE / "dataset" / "visdrone_yolo_small"
    WEIGHTS   = BASE / "runs" / "visdrone_small" / "weights" / "best.pt"

    # Yaml path'i yeniden olustur
    yaml_content = f"""train: {(DATASET / "train" / "images").as_posix()}
val: {(DATASET / "valid" / "images").as_posix()}
test: {(DATASET / "test"  / "images").as_posix()}

names:
  0: person
"""
    yaml_path = DATASET / "data_auto.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")

    model = YOLO(str(WEIGHTS))
    print(f"\n[MODEL] {WEIGHTS.name} yuklendi")
    print("=" * 55)

    # --- VALIDATION ---
    print("\n[1/2] VALIDATION seti degerlendiriliyor...")
    val_results = model.val(
        data    = str(yaml_path),
        split   = "val",
        imgsz   = 640,
        batch   = 16,
        device  = 0,
        project = str(BASE / "runs"),
        name    = "eval_val",
        exist_ok= True,
    )

    print("\n--- VALIDATION SONUCLARI ---")
    print(f"  mAP@50      : {val_results.box.map50:.4f}")
    print(f"  mAP@50-95   : {val_results.box.map:.4f}")
    print(f"  Precision   : {val_results.box.mp:.4f}")
    print(f"  Recall      : {val_results.box.mr:.4f}")

    # --- TEST ---
    print("\n[2/2] TEST seti degerlendiriliyor...")
    test_results = model.val(
        data    = str(yaml_path),
        split   = "test",
        imgsz   = 640,
        batch   = 16,
        device  = 0,
        project = str(BASE / "runs"),
        name    = "eval_test",
        exist_ok= True,
    )

    print("\n--- TEST SONUCLARI ---")
    print(f"  mAP@50      : {test_results.box.map50:.4f}")
    print(f"  mAP@50-95   : {test_results.box.map:.4f}")
    print(f"  Precision   : {test_results.box.mp:.4f}")
    print(f"  Recall      : {test_results.box.mr:.4f}")

    print("\n" + "=" * 55)
    print("Sonuc goruntuleri:")
    print(f"  Validation : {BASE / 'runs' / 'eval_val'}")
    print(f"  Test       : {BASE / 'runs' / 'eval_test'}")


if __name__ == "__main__":
    evaluate()
