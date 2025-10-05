import os
import cv2
import numpy as np
import time
import platform
import psutil

image_dir = "./flat_tiles"
label_dir = "./yolo_predictions/crater/labels"
mask_output_dir = "masks"
img_size = 512

os.makedirs(mask_output_dir, exist_ok=True)

start_time = time.time()
processed = 0
created = 0
empty = 0
skipped = 0
error_files = []

for fname in os.listdir(image_dir):
    if not fname.endswith(".png"):
        continue

    processed += 1
    base = os.path.splitext(fname)[0]
    label_path = os.path.join(label_dir, base + ".txt")
    img_path = os.path.join(image_dir, fname)
    mask = np.zeros((img_size, img_size), dtype=np.uint8)

    try:
        crater_found = False
        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    x_center, y_center, width, height = map(float, parts[1:5])

                    cx = int(x_center * img_size)
                    cy = int(y_center * img_size)
                    w = int(width * img_size / 2)
                    h = int(height * img_size / 2)

                    cv2.ellipse(mask, (cx, cy), (w, h), 0, 0, 360, 255, -1)
                    crater_found = True

        if crater_found:
            created += 1
            cv2.imwrite(os.path.join(mask_output_dir, base + ".png"), mask)
        else:
            empty += 1

    except Exception as e:
        skipped += 1
        print("error   ==   ",e)
        error_files.append(fname)

end_time = time.time()
total_time = end_time - start_time
cpu_count = psutil.cpu_count(logical=True)
cpu_percent = psutil.cpu_percent(interval=1)
memory = psutil.virtual_memory()

print("\nSUMMARY REPORT")
print(f"️  Total images processed : {processed}")
print(f" Masks created           : {created}")
print(f" Empty masks (no crater) : {empty}")
print(f" Skipped due to errors   : {skipped}")
if skipped > 0:
    print(" Problematic files       :", error_files)

print("\n Processing time          :", round(total_time, 2), "seconds")
print(f" CPU Cores                : {cpu_count}")
print(f" CPU Usage (%)            : {cpu_percent}%")
print(f" RAM Used (%)             : {memory.percent}%")
print(f"️  Platform                : {platform.system()} {platform.release()}")

print("\n All crater masks created and saved to:", mask_output_dir)
