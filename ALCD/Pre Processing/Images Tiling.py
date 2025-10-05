from PIL import Image
import numpy as np
import os
import cv2

Image.MAX_IMAGE_PIXELS = None

pil_img = Image.open("normalized_image.png").convert("L")
img = np.array(pil_img)  

H, W = img.shape
print(f"Image size: {W}x{H}")

tile_sizes = [2048, 1024, 512]
resize_to = 512
base_out_dir = "multi_scale_tiles"
os.makedirs(base_out_dir, exist_ok=True)

total_count = 0

for tile_size in tile_sizes:
    out_dir = os.path.join(base_out_dir, f"{tile_size}_tiles")
    os.makedirs(out_dir, exist_ok=True)

    count = 0
    step = tile_size // 2

    for y in range(0, H - tile_size + 1, step):
        for x in range(0, W - tile_size + 1, step):
            tile = img[y:y+tile_size, x:x+tile_size]
            tile_resized = cv2.resize(tile, (resize_to, resize_to))
            cv2.imwrite(os.path.join(out_dir, f"tile_{count}.png"), tile_resized)
            count += 1
            total_count += 1

    print(f"✅ {tile_size}x{tile_size} → {count} tiles saved in '{out_dir}'")

print(f"\n✅ Total tiles across all scales: {total_count}")
