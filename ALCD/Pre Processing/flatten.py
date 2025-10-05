import os
import shutil

base_dir = "multi_scale_tiles"
flat_dir = "flat_tiles"
os.makedirs(flat_dir, exist_ok=True)

for root, _, files in os.walk(base_dir):
    for file in files:
        if file.endswith((".png", ".jpg", ".jpeg")):
            src = os.path.join(root, file)
            dst = os.path.join(flat_dir, file)
            shutil.copy2(src, dst)

print("✅ All tile images copied to:", flat_dir)
