import os
import cv2
import numpy as np

base_dir = "multi_scale_tiles"  


black_pixel_threshold = 10
intensity_threshold = 10    

total_removed = 0

for folder_name in os.listdir(base_dir):
    folder_path = os.path.join(base_dir, folder_name)
    if not os.path.isdir(folder_path):
        continue

    removed = 0
    total = 0

    for fname in os.listdir(folder_path):
        if not fname.endswith(".png"):
            continue

        fpath = os.path.join(folder_path, fname)
        img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        total_pixels = img.size
        black_pixels = np.sum(img < intensity_threshold)
        black_ratio = (black_pixels / total_pixels) * 100

        if black_ratio > black_pixel_threshold:
            os.remove(fpath)
            removed += 1

    total_removed += removed
    print(f"️  Removed {removed} black/empty images from '{folder_name}'")

print(f"\n Cleanup complete. Total images removed: {total_removed}")
