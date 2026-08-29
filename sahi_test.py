"""
SAHI (Slicing Aided Hyper Inference) Integration Script
Compares standard YOLO inference vs SAHI inference on a high-res image.
"""
from pathlib import Path
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction, get_prediction
from sahi.utils.cv import read_image
import shutil
import os

def main():
    BASE    = Path(__file__).parent
    # We will use the model that is currently training
    WEIGHTS = BASE / "runs" / "visdrone_full_1280" / "weights" / "best.pt"
    
    import random
    
    # Select 15 random test images
    TEST_DIR = BASE / "dataset" / "visdrone_yolo" / "test" / "images"
    all_test_images = list(TEST_DIR.glob("*.jpg"))
    
    if not all_test_images:
        print("[ERROR] No test images found.")
        return
        
    # Pick exactly 15 random images (or fewer if dataset is smaller)
    random.seed(42) # Sabit rastgelelik (her çalıştırmada aynı güzel görselleri seçmesi için)
    num_images = min(15, len(all_test_images))
    test_images = random.sample(all_test_images, num_images)
    
    OUT_DIR    = BASE / "runs" / "sahi_comparison"
    
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not WEIGHTS.exists():
        print(f"[WARNING] Weights not found at {WEIGHTS}")
        return

    print(f"\n[INFO] Loading model: {WEIGHTS.name}")
    
    # 1. Initialize SAHI Model Wrapper
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="yolov8",
        model_path=str(WEIGHTS),
        confidence_threshold=0.25,
        device="cuda:0", # Use GPU
    )

    print(f"\n[INFO] Starting SAHI Comparison on {num_images} images...\n")
    
    for i, img_path in enumerate(test_images, 1):
        image_str = str(img_path)
        img_name = img_path.stem
        print(f"[{i}/{num_images}] Processing {img_path.name}...")
        
        # 2. Standard YOLO Inference
        standard_result = get_prediction(image_str, detection_model)
        standard_result.export_visuals(
            export_dir=str(OUT_DIR), 
            file_name=f"{img_name}_standard", 
            hide_labels=True, 
            hide_conf=True, 
            rect_th=2
        )

        # 3. SAHI Inference
        sahi_result = get_sliced_prediction(
            image_str,
            detection_model,
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            verbose=0 # Gereksiz logları kapatmak için
        )
        sahi_result.export_visuals(
            export_dir=str(OUT_DIR), 
            file_name=f"{img_name}_sahi", 
            hide_labels=True, 
            hide_conf=True, 
            rect_th=2
        )

    print(f"\n[OK] Comparison complete for {num_images} images!")
    print(f"Check results at: {OUT_DIR}")

if __name__ == "__main__":
    main()
