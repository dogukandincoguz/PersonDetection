"""
Validation setinden 100 rastgele fotograf alir,
modeli calistirir ve sonuclari kaydeder.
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

# 100 rastgele fotograf sec
all_imgs = list(VAL_IMGS.glob("*.jpg")) + list(VAL_IMGS.glob("*.png"))
selected = random.sample(all_imgs, min(100, len(all_imgs)))

# Gecici klasore kopyala
tmp_dir = BASE / "runs" / "_tmp_inference"
if tmp_dir.exists():
    shutil.rmtree(tmp_dir)
tmp_dir.mkdir()
for img in selected:
    shutil.copy2(img, tmp_dir / img.name)

print(f"[OK] {len(selected)} fotograf secildi")

# Modeli calistir
model = YOLO(str(WEIGHTS))
results = model.predict(
    source      = str(tmp_dir),
    imgsz       = 640,
    conf        = 0.25,       # guven esigi
    iou         = 0.45,       # NMS esigi
    device      = 0,
    save        = True,       # kutu cizimleri kaydet
    save_txt    = False,
    project     = str(BASE / "runs"),
    name        = "inference_100",
    exist_ok    = True,
    line_width  = 2,
)

# Gecici klasoru temizle
shutil.rmtree(tmp_dir)

print(f"\n[TAMAM] Inference tamamlandi!")
print(f"Sonuclar: {BASE / 'runs' / 'inference_100'}")
print(f"Toplam: {len(selected)} fotograf")
