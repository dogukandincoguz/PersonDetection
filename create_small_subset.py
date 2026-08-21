"""
visdrone_yolo veri setinden rastgele örnekleme yaparak küçük bir subset oluşturur.
Train: 1000, Valid: 250, Test: 250
"""

import os
import shutil
import random

random.seed(42)  # Tekrar üretilebilirlik için

SRC_ROOT = r"C:\Users\doğukan\Desktop\task\dataset\visdrone_yolo"
DST_ROOT = r"C:\Users\doğukan\Desktop\task\dataset\visdrone_yolo_small"

LIMITS = {
    "train": 1000,
    "valid": 250,
    "test":  250,
}

for split, limit in LIMITS.items():
    src_img_dir = os.path.join(SRC_ROOT, split, "images")
    src_lbl_dir = os.path.join(SRC_ROOT, split, "labels")
    dst_img_dir = os.path.join(DST_ROOT, split, "images")
    dst_lbl_dir = os.path.join(DST_ROOT, split, "labels")

    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_lbl_dir, exist_ok=True)

    # Resim dosyalarını listele
    all_images = [f for f in os.listdir(src_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    # Limitten fazlaysa rastgele örnekle, azsa hepsini al
    sampled = random.sample(all_images, min(limit, len(all_images)))

    copied = 0
    skipped = 0
    for img_file in sampled:
        stem = os.path.splitext(img_file)[0]
        lbl_file = stem + ".txt"
        src_img = os.path.join(src_img_dir, img_file)
        src_lbl = os.path.join(src_lbl_dir, lbl_file)

        if not os.path.exists(src_lbl):
            skipped += 1
            continue

        shutil.copy2(src_img, os.path.join(dst_img_dir, img_file))
        shutil.copy2(src_lbl, os.path.join(dst_lbl_dir, lbl_file))
        copied += 1

    print(f"[{split:5s}] {copied} resim kopyalandi, {skipped} atlandi")

# data.yaml oluştur
yaml_content = f"""path: {DST_ROOT}
train: train/images
val: valid/images
test: test/images

names:
  0: person
"""
yaml_path = os.path.join(DST_ROOT, "data.yaml")
with open(yaml_path, "w") as f:
    f.write(yaml_content)

print(f"\n[TAMAM] Subset olusturuldu: {DST_ROOT}")
print(f"[TAMAM] data.yaml: {yaml_path}")
