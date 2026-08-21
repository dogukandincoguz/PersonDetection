"""
VisDrone annotation formatını YOLO formatına dönüştürür.

VisDrone formatı: bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion
YOLO formatı:    class_id x_center y_center width height (normalize 0-1)

VisDrone kategorileri:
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

Biz sadece insanları (pedestrian=1, people=2) alıyoruz ve hepsini tek bir sınıf (0 = person) yapıyoruz.
"""

import os
from PIL import Image

# --- Ayarlar ---
DATASET_ROOT = r"C:\Users\doğukan\Desktop\task\dataset"
SPLITS = [
    "VisDrone2019-DET-train/VisDrone2019-DET-train",
    "VisDrone2019-DET-val/VisDrone2019-DET-val",
    "VisDrone2019-DET-test-dev/VisDrone2019-DET-test-dev",
]

# Sadece insan sınıfları (pedestrian=1, people=2)
PERSON_CATEGORIES = {1, 2}

# Çıktı klasörü
OUTPUT_ROOT = r"C:\Users\doğukan\Desktop\task\dataset\visdrone_yolo"

def convert_visdrone_to_yolo(ann_path, img_path, out_label_dir, out_image_dir):
    """Tek bir split için VisDrone annotationlarını YOLO formatına çevirir."""
    os.makedirs(out_label_dir, exist_ok=True)
    os.makedirs(out_image_dir, exist_ok=True)

    ann_files = [f for f in os.listdir(ann_path) if f.endswith('.txt')]
    converted = 0
    skipped = 0

    for ann_file in ann_files:
        # Karşılık gelen resmi bul
        img_name = os.path.splitext(ann_file)[0]
        img_file = None
        for ext in ['.jpg', '.jpeg', '.png']:
            candidate = os.path.join(img_path, img_name + ext)
            if os.path.exists(candidate):
                img_file = candidate
                break

        if img_file is None:
            skipped += 1
            continue

        # Resmin boyutlarını al
        img = Image.open(img_file)
        img_w, img_h = img.size

        # Annotation dosyasını oku ve dönüştür
        yolo_lines = []
        with open(os.path.join(ann_path, ann_file), 'r') as f:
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

                # Sadece insan sınıflarını al
                if category not in PERSON_CATEGORIES:
                    continue

                # score=0 olan satırları atla (ignored regions)
                score = int(parts[4])
                if score == 0:
                    continue

                # YOLO formatına çevir (normalize)
                x_center = (bbox_left + bbox_width / 2) / img_w
                y_center = (bbox_top + bbox_height / 2) / img_h
                w_norm = bbox_width / img_w
                h_norm = bbox_height / img_h

                # Sınır kontrolü
                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                w_norm = max(0, min(1, w_norm))
                h_norm = max(0, min(1, h_norm))

                # class_id = 0 (person)
                yolo_lines.append(f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")

        # Sadece en az 1 insan olan resimleri kaydet
        if yolo_lines:
            # Label dosyasını yaz
            out_label_file = os.path.join(out_label_dir, ann_file)
            with open(out_label_file, 'w') as f:
                f.write('\n'.join(yolo_lines))

            # Resmi kopyala (sembolik link yerine kopyalama - Roboflow için)
            import shutil
            shutil.copy2(img_file, os.path.join(out_image_dir, os.path.basename(img_file)))
            converted += 1

    return converted, skipped

# --- Ana Çalıştırma ---
if __name__ == '__main__':
    total_converted = 0
    total_skipped = 0

    for split in SPLITS:
        split_path = os.path.join(DATASET_ROOT, split)
        ann_path = os.path.join(split_path, "annotations")
        img_path = os.path.join(split_path, "images")

        if not os.path.exists(ann_path):
            print(f"[ATLA] {split} - annotations klasoru bulunamadi")
            continue

        # Split adını belirle (train/val/test)
        if "train" in split.lower():
            split_name = "train"
        elif "val" in split.lower():
            split_name = "valid"
        else:
            split_name = "test"

        out_label_dir = os.path.join(OUTPUT_ROOT, split_name, "labels")
        out_image_dir = os.path.join(OUTPUT_ROOT, split_name, "images")

        print(f"[DÖNÜŞTÜR] {split_name}...")
        converted, skipped = convert_visdrone_to_yolo(ann_path, img_path, out_label_dir, out_image_dir)
        print(f"  -> {converted} resim donusturuldu, {skipped} atlandi")
        total_converted += converted
        total_skipped += skipped

    # YAML dosyasını oluştur
    yaml_content = f"""path: {OUTPUT_ROOT}
train: train/images
val: valid/images
test: test/images

names:
  0: person
"""
    yaml_path = os.path.join(OUTPUT_ROOT, "data.yaml")
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"\n[TAMAM] Toplam {total_converted} resim donusturuldu.")
    print(f"[TAMAM] YAML dosyasi: {yaml_path}")
    print(f"[TAMAM] Cikti klasoru: {OUTPUT_ROOT}")
    print(f"\nSimdi '{OUTPUT_ROOT}' icindeki train/valid/test klasorlerini Roboflow'a yukleyebilirsin.")
    print("Her klasordeki 'images' ve 'labels' alt klasorlerini birlikte surukle-birak yap.")
