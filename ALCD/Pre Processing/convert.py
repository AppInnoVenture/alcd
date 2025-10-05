import rasterio
from PIL import Image
import numpy as np

with rasterio.open("ch2_tmc_ndn_20250201T0935352738_d_oth_d18.tif") as src:
    img = src.read(1)  


img = np.clip((img - img.min()) / (img.max() - img.min()) * 255, 0, 255).astype(np.uint8)


Image.fromarray(img).save("normalized_image.png")
print(" Saved normalized image.")
