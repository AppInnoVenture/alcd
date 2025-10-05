import sys
import torch
from pathlib import Path
import os
import shutil

YOLO_DIR = Path("C:/Users/Ganesh/Desktop/yolov5")  
MODEL_PATH = "best.pt"
SOURCE_DIR = "multi_scale_tiles"  
RESULT_DIR = "yolo_predictions"
RUN_NAME = "crater"
IMG_SIZE = 512
CONF_THRESH = 0.25

sys.path.insert(0, str(YOLO_DIR))  
from detect import run as yolo_detect  



print(" Running YOLOv5 inference locally...")
yolo_detect(
    weights=MODEL_PATH,
    source=SOURCE_DIR,
    imgsz=(IMG_SIZE, IMG_SIZE),
    conf_thres=CONF_THRESH,
    iou_thres=0.45,
    max_det=1000,
    save_txt=True,
    save_conf=True,
    save=False,  # True = save annotated images
    project=RESULT_DIR,
    name=RUN_NAME,
    exist_ok=True
)
print("✅ Inference complete.")


print("️ Filtering craterless images...")

labels_dir = os.path.join(RESULT_DIR, RUN_NAME, "labels")
tile_base_dir = SOURCE_DIR

removed = 0
checked = 0

for root, _, files in os.walk(tile_base_dir):
    for fname in files:
        if not fname.endswith(".png"):
            continue

        image_path = os.path.join(root, fname)
        label_path = os.path.join(labels_dir, fname.replace(".png", ".txt"))

        checked += 1
        if not os.path.exists(label_path) or os.path.getsize(label_path) == 0:
            os.remove(image_path)
            removed += 1
print(f"\n Checked: {checked} images")
print(f"️ Removed: {removed} craterless images")
print(" Dataset cleaned and ready.")
