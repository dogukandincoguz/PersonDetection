"""
Runs YOLOv8 inference on a given video file.
Reports the average FPS (Inference speed) as requested in Goal 3.
"""
from pathlib import Path
from ultralytics import YOLO
import time
import cv2

def main():
    BASE    = Path(__file__).parent
    # The model we are currently training
    WEIGHTS = BASE / "runs" / "visdrone_full_1280" / "weights" / "best.pt"
    
    # Target video file (Change this to your actual video file)
    VIDEO_PATH = BASE / "test_video.mp4"
    
    OUT_DIR = BASE / "runs" / "video_inference"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not VIDEO_PATH.exists():
        print(f"[ERROR] Video not found at {VIDEO_PATH}")
        print("Please place a 30-second CCTV/Drone video named 'test_video.mp4' in the project folder.")
        return

    if not WEIGHTS.exists():
        print(f"[WARNING] Weights not found at {WEIGHTS}")
        print("Please wait for the training to finish.")
        return

    print(f"\n[INFO] Loading model: {WEIGHTS.name}")
    model = YOLO(str(WEIGHTS))

    print(f"\n[INFO] Starting video inference on {VIDEO_PATH.name}...")
    
    # Track time for FPS calculation
    start_time = time.time()
    
    # Run prediction
    # save=True will automatically output an annotated .avi/.mp4 in the project folder
    results = model.predict(
        source      = str(VIDEO_PATH),
        imgsz       = 1280,
        conf        = 0.25,
        device      = 0,
        save        = True,
        show_labels = False,   # Hides 'person' text
        show_conf   = False,   # Hides confidence values
        project     = str(BASE / "runs"),
        name        = "video_inference",
        exist_ok    = True
    )
    
    end_time = time.time()
    
    # Total frames processed
    total_frames = 0
    for r in results:
        total_frames += 1
        
    total_time = end_time - start_time
    avg_fps = total_frames / total_time if total_time > 0 else 0
    
    print("\n" + "=" * 50)
    print("  VIDEO INFERENCE RESULTS (Goal 3)")
    print("=" * 50)
    print(f"Total Frames : {total_frames}")
    print(f"Total Time   : {total_time:.2f} seconds")
    print(f"Average FPS  : {avg_fps:.2f} FPS")
    print(f"Output Video : {OUT_DIR}")
    print("=" * 50)

if __name__ == "__main__":
    main()
