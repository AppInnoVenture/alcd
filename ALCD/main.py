import os
import time
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
import gradio as gr

from model import UNetResNet18  # your model class

# ---------------- SETTINGS ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "./best.pth"       # trained checkpoint
THRESHOLD = 0.5            # probability threshold

# ---------------- LOAD CHECKPOINT ----------------
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint

model = UNetResNet18(pretrained=False)
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

# ---------------- IMAGE TRANSFORM ----------------
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std  = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
])

# ---------------- PREDICTION FUNCTION ----------------
def predict(image, progress=gr.Progress()):
    """Run crater segmentation and return 3-panel outputs."""
    image = image.convert("RGB")
    progress(0, desc="Preprocessing image...")
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    progress(0.4, desc="Predicting crater regions...")
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
        # Threshold to get only predicted crater regions
        mask = (probs > THRESHOLD).astype(np.uint8)  # 1 for crater, 0 otherwise

    progress(0.7, desc="Drawing segmentation masks...")
    # Only use binary mask for contours
    mask_uint8 = (mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_cv = np.array(image.resize((512, 512)), dtype=np.uint8)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)
    # Draw red contours only on the predicted regions
    cv2.drawContours(img_cv, contours, -1, (0, 0, 255), 2)
    bordered_img = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

    progress(0.9, desc="Generating confidence heatmap...")
    plt.figure(figsize=(5, 5))
    plt.imshow(probs, cmap="jet")
    plt.axis("off")
    plt.colorbar(label="Confidence")
    plt.tight_layout()
    heatmap_path = "temp_heatmap.png"
    plt.savefig(heatmap_path, bbox_inches="tight")
    plt.close()
    heatmap_img = Image.open(heatmap_path)

    progress(1, desc="Done ✅ Crater segmentation complete!")
    return image, heatmap_img, Image.fromarray(bordered_img)
# ------- GRADIO UI ----------------
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Lunar Image"),
    outputs=[
        gr.Image(type="pil", label="Original Image"),
        gr.Image(type="pil", label="Confidence Heatmap"),
        gr.Image(type="pil", label="Craters with Borders"),
    ],
    title="Lunar Crater Segmentation",
    description="Upload a lunar image. The model will predict crater locations and display: "
                "1) Original image, 2) Confidence heatmap, 3) Craters with red borders."
)

demo.launch()
