# Small Object Detection with YOLOv8

This project focuses on the problem of **small object detection**, specifically targeting images captured by wide-angle devices such as security cameras and drones (UAVs). People in the distance often appear as only a few pixels in size on the screen, which significantly degrades the performance of classical object detection algorithms.

To overcome these challenges, this project leverages data automation, advanced augmentation techniques, and fine-tuning.

## 🚀 Project Steps & Approach

1. **Automation Over Manual Annotation:** 
   A single drone frame can contain between 50 to 100 very small people. Recognizing that manually annotating these would be unsustainable from an engineering perspective, the professionally annotated **VisDrone** dataset was chosen instead.
2. **Format Conversion:** 
   The complex annotation format of VisDrone was completely automated and converted to the YOLO format using a custom Python script (`convert_visdrone.py`). Only the `person` and `pedestrian` classes were targeted.
3. **Data Subsetting (Prototyping):** 
   To reduce training time and prove that the pipeline works end-to-end, a small subset consisting of 1000 training images was created (`create_small_subset.py`).
4. **Advanced Augmentations:** 
   To help the model learn to identify people represented by only a few pixels, aggressive augmentations such as **Random Crop (Scale 0.9)**, **Translate (0.2)**, **Copy-Paste**, and **Random Erasing** were implemented in `train.py`.
5. **Training and Evaluation:** 
   The `YOLOv8m` model was fine-tuned on an NVIDIA RTX 5080 using the CUDA 13.2 backend, and its performance metrics (mAP, Precision, Recall) were evaluated.

## 📂 File Structure & Functionality

| File | Description |
|---|---|
| `notlar.tex` | A detailed LaTeX document reporting on the YOLO architecture, small object detection challenges (SAHI), augmentations, and all experimental runs. |
| `convert_visdrone.py` | Script that converts the VisDrone annotation format into the normalized YOLO format (`class x_center y_center w h`). |
| `create_small_subset.py` | Script that creates a fast prototyping set by randomly selecting 1000 train, 250 test, and 250 validation images from the massive dataset. |
| `train.py` | Main script that trains the YOLOv8m model using dynamic augmentations (Random Crop, etc.). Includes Windows-specific precautions for multiprocessing. |
| `evaluate.py` | Script that measures the performance of the trained model (`best.pt`) on the Test and Validation sets and extracts mAP scores. |
| `inference_100.py` | Script that selects 100 previously unseen images from the validation set, runs them through the model, and saves the results with bounding boxes drawn. |
| `gpu_monitor.py` | A small utility script to monitor GPU usage (VRAM and Utilization) live from the terminal during PyTorch training. |

## 🛠️ Usage (Execution Order)

With the virtual environment active, you can run the scripts in the following order:

```bash
# 1. Convert VisDrone data to YOLO format
python convert_visdrone.py

# 2. Create a small subset for fast training
python create_small_subset.py

# 3. Train the model (with Random Crop augmentation)
python train.py

# 4. Evaluate the results after training is complete
python evaluate.py

# 5. Run inference to get visual results
python inference_100.py
```

*Note: Datasets, model weights (.pt), and virtual environment files (yolo_env) have been added to `.gitignore` due to size limits.*
