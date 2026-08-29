# Small Object Detection with YOLOv8 & SAHI

This project focuses on the problem of **small object detection**, specifically targeting images captured by wide-angle devices such as security cameras and drones (UAVs). People in the distance often appear as only a few pixels in size on the screen, which significantly degrades the performance of classical object detection algorithms.

To overcome these challenges, this project leverages data automation, high-resolution processing (1280x1280), advanced augmentation techniques, and Slicing Aided Hyper Inference (SAHI).

## 🚀 Project Phases & Approach

### Phase 1: Prototyping & Automation
- **Format Conversion:** The complex annotation format of the official VisDrone dataset was completely automated and converted to the YOLO format using a custom Python script.
- **Data Subsetting:** To prove the pipeline works end-to-end, a small subset of 1000 images was created for fast prototyping.
- **Advanced Augmentations:** Aggressive augmentations (Random Crop, Translate, Copy-Paste, Random Erasing) were implemented to force the model to learn tiny pixel patterns.

### Phase 2: Full Capacity Training & SAHI (Current)
- **High-Resolution Training (1280x1280):** The model was trained from scratch (to prevent data leakage) on the **full dataset** (5684 Train, 1267 Test) at 1280x1280 resolution. This massive resolution leap drastically improved the Recall on small objects, achieving **mAP@50: 75.46%**.
- **SAHI Integration:** Integrated Slicing Aided Hyper Inference (SAHI). Instead of shrinking 4K images and losing detail, SAHI slices the image into 640x640 overlapping blocks, predicting each block individually. This prevents small objects from disappearing during downsampling.
- **Video Inference & Real-Time Viability:** Tested the 1280x1280 model on a 4K 30-second drone video. The model achieved a pure inference time of **10ms per frame** and an end-to-end processing speed of **12.5 FPS**, proving its viability for edge-device security systems.

## 📂 File Structure & Functionality

| File | Description |
|---|---|
| `pyproject.toml` & `uv.lock` | Modern, cross-platform dependency management configuration via `uv`. |
| `rapor_task2.tex` / `notlar.tex` | Detailed LaTeX documents reporting all architectures, metrics, and engineering decisions. |
| `convert_visdrone.py` | Converts the VisDrone annotation format into the normalized YOLO format. |
| `train_full.py` | Main training script utilizing the full dataset (5700+ images) at 1280x1280 resolution with heavy augmentations. |
| `evaluate.py` | Measures the performance (mAP, Recall) of the trained model on both Test and Validation sets. |
| `sahi_test.py` | Compares standard YOLO inference against SAHI inference side-by-side on 15 random high-res test images. |
| `video_inference.py` | Runs the model on a 4K drone video, outputting the processed video and calculating average FPS. |

## 🛠️ Usage (Execution Order)

With the virtual environment active (dependencies installed via `uv sync`), you can run the scripts in the following order:

```bash
# 1. Convert VisDrone data to YOLO format
python convert_visdrone.py

# 2. Train the model on the full dataset at 1280x1280 (Takes ~5 hours on RTX 5080)
python train_full.py

# 3. Evaluate the results on the Test and Validation sets (at 1280x1280)
python evaluate.py

# 4. Generate side-by-side SAHI vs Standard Inference visuals
python sahi_test.py

# 5. Run video inference to calculate FPS (Requires test_video.mp4 in root)
python video_inference.py
```

*Note: Datasets, model weights (.pt), large videos, and virtual environment files have been added to `.gitignore` due to size limits.*
