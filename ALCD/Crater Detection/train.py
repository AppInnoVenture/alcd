%%writefile /kaggle/working/train.py
import os
import csv
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt

from dataset import CraterDataset
from model import UNetResNet18
from metrics import dice_score, iou_score, f1_score_pytorch


# -------------------- Loss --------------------
class BCEDiceLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = torch.nn.BCEWithLogitsLoss()

    def forward(self, inputs, targets):
        bce_loss = self.bce(inputs, targets)
        probs = torch.sigmoid(inputs)
        smooth = 1.0
        intersection = (probs * targets).sum()
        dice_loss = 1 - ((2. * intersection + smooth) /
                         (probs.sum() + targets.sum() + smooth))
        return bce_loss + dice_loss


# -------------------- CSV Save --------------------
def save_metrics_to_csv(metrics_list, filename, header=None):
    with open(filename, mode='w', newline='') as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(header)
        writer.writerows(metrics_list)


# -------------------- Train Loop --------------------
def train_fn(model, loader, optimizer, criterion, device, scaler):
    model.train()
    epoch_loss, epoch_dice, epoch_iou, epoch_f1, epoch_prec, epoch_rec = 0, 0, 0, 0, 0, 0
    for imgs, masks, _ in loader:
        imgs, masks = imgs.to(device), masks.to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda"):  # mixed precision
            logits = model(imgs)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item()
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            epoch_dice += dice_score(probs, masks).item()
            epoch_iou += iou_score(probs, masks).item()
            f1, prec, rec = f1_score_pytorch(probs, masks)
            epoch_f1 += f1; epoch_prec += prec; epoch_rec += rec

    n = len(loader)
    return (epoch_loss/n, epoch_dice/n, epoch_iou/n, epoch_f1/n, epoch_prec/n, epoch_rec/n)


def validate_fn(model, loader, criterion, device):
    model.eval()
    epoch_loss, epoch_dice, epoch_iou, epoch_f1, epoch_prec, epoch_rec = 0, 0, 0, 0, 0, 0
    with torch.no_grad():
        for imgs, masks, _ in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            logits = model(imgs)
            loss = criterion(logits, masks)
            epoch_loss += loss.item()
            probs = torch.sigmoid(logits)
            epoch_dice += dice_score(probs, masks).item()
            epoch_iou += iou_score(probs, masks).item()
            f1, prec, rec = f1_score_pytorch(probs, masks)
            epoch_f1 += f1; epoch_prec += prec; epoch_rec += rec

    n = len(loader)
    return (epoch_loss/n, epoch_dice/n, epoch_iou/n, epoch_f1/n, epoch_prec/n, epoch_rec/n)


# -------------------- Single Training --------------------
def run_training(image_dir, mask_dir, num_epochs=50, batch_size=64, resume=True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load dataset
    full_dataset = CraterDataset(image_dir, mask_dir, augment=True)
    val_size = int(0.2 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True, prefetch_factor=2, persistent_workers=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=True, prefetch_factor=2, persistent_workers=True
    )

    model = UNetResNet18(pretrained=True).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    criterion = BCEDiceLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    scaler = torch.amp.GradScaler("cuda")

    output_dir = "/kaggle/working/output"
    checkpoints_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)

    train_log, val_log = [], []
    best_val_dice = 0.0
    start_epoch = 1

    latest_ckpt = os.path.join(checkpoints_dir, "latest.pth")
    best_ckpt = os.path.join("./", "best.pth")

    # ---------------- Resume Logic ----------------
    # ---------------- Resume Logic ----------------
        # ---------------- Resume Logic ----------------
    if resume:
        if os.path.exists(best_ckpt):
            print(f"Resuming training from: {best_ckpt}")
            checkpoint = torch.load(best_ckpt, map_location=device)

            if "model" in checkpoint:  # full checkpoint
                model.load_state_dict(checkpoint["model"])
                optimizer.load_state_dict(checkpoint.get("optimizer", optimizer.state_dict()))
                if "scheduler" in checkpoint:
                    scheduler.load_state_dict(checkpoint["scheduler"])
                train_log = checkpoint.get("train_log", [])
                val_log = checkpoint.get("val_log", [])
                best_val_dice = checkpoint.get("best_val_dice", 0.0)
                start_epoch = checkpoint.get("epoch", 0) + 1
                print(f"➡️ Resumed full checkpoint at epoch {start_epoch}, best dice={best_val_dice:.4f}")
            else:  # raw weights only
                model.load_state_dict(checkpoint)
                print("➡️ Loaded raw weights only (no optimizer/scheduler state).")



    # ---------------- Training Loop ----------------
    for epoch in range(start_epoch, num_epochs+1):
        tloss, tdice, tiou, tf1, tprec, trec = train_fn(model, train_loader, optimizer, criterion, device, scaler)
        vloss, vdice, viou, vf1, vprec, vrec = validate_fn(model, val_loader, criterion, device)
        train_log.append([tloss, tdice, tiou, tf1, tprec, trec])
        val_log.append([vloss, vdice, viou, vf1, vprec, vrec])

        scheduler.step()

        print(
            f"Epoch {epoch:03d}/{num_epochs} | "
            f"Train: Loss={tloss:.4f} Dice={tdice:.4f} IoU={tiou:.4f} || "
            f"Val: Loss={vloss:.4f} Dice={vdice:.4f} IoU={viou:.4f}"
        )

        # Save best model (weights only)
        if vdice > best_val_dice:
            best_val_dice = vdice
            torch.save(model.state_dict(), best_ckpt)
            print(f"🌟 New BEST model saved (Dice={best_val_dice:.4f})")

        # Save latest checkpoint (full)
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "train_log": train_log,
            "val_log": val_log,
            "best_val_dice": best_val_dice
        }, latest_ckpt)

        # Save metrics CSV
        metrics_header = ['loss', 'dice', 'iou', 'f1', 'precision', 'recall']
        save_metrics_to_csv(train_log, os.path.join(output_dir, "train_metrics.csv"), header=metrics_header)
        save_metrics_to_csv(val_log, os.path.join(output_dir, "val_metrics.csv"), header=metrics_header)

    # ---------------- Plot Dice Curve ----------------
    plt.figure(figsize=(10, 6))
    plt.plot([row[1] for row in train_log], label="Train Dice", linewidth=2)
    plt.plot([row[1] for row in val_log], label="Val Dice", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Dice Score")
    plt.title(f"Dice Score")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(os.path.join(output_dir, "dice_curve.png"), dpi=300, bbox_inches='tight')
    plt.close()

    print("\nTraining Finished.")


if __name__ == "__main__":
    run_training(
        image_dir="/kaggle/working/images",
        mask_dir="/kaggle/working/masks",
        num_epochs=100,  # Adjust here
        batch_size=100,   # bigger batch for faster training
        resume=True
    )
