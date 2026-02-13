import os
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from scipy.ndimage import distance_transform_edt

from amos_per_organ_dataset import AMOSPerOrganDataset
from unet import UNet

# ======================
# CONFIG
# ======================
DATA_ROOT = r"C:\Users\gmh\Desktop\new model\dataset_2d"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ORGAN_ID = 3
BATCH_SIZE = 8
EPOCHS = 30
LR = 1e-3

MODEL_SAVE_PATH = f"best_unet_organ{ORGAN_ID}.pth"
CSV_PATH = f"organ_{ORGAN_ID}_dice.csv"

# ======================
# DATA
# ======================
train_ds = AMOSPerOrganDataset(root_dir=DATA_ROOT, split="train", organ=ORGAN_ID)
val_ds   = AMOSPerOrganDataset(root_dir=DATA_ROOT, split="val", organ=ORGAN_ID)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

# ======================
# MODEL
# ======================
model = UNet().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ======================
# LOSS FUNCTIONS
# ======================
bce_loss = nn.BCEWithLogitsLoss(reduction='none')  # we will apply boundary weights manually

def dice_score(pred, target, eps=1e-6):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    return (2. * intersection + eps) / (pred.sum() + target.sum() + eps)

def boundary_weights(mask, alpha=5.0):
    """
    Compute boundary-aware weights using distance transform.
    mask: tensor (B,1,H,W)
    Returns: tensor (B,1,H,W) of weights
    """
    weights = []
    mask_np = mask.cpu().numpy()
    for m in mask_np:
        m = m.squeeze()
        dt = distance_transform_edt(m) + distance_transform_edt(1 - m)
        w = 1.0 + alpha * np.exp(-dt**2 / 4.0)
        weights.append(torch.tensor(w, dtype=torch.float32))
    weights = torch.stack(weights, dim=0).unsqueeze(1).to(mask.device)
    return weights

def boundary_bce_dice_loss(pred, target):
    weights = boundary_weights(target)
    bce = bce_loss(pred, target) * weights
    bce = bce.mean()
    dice = 1 - dice_score(pred, target)
    return bce + dice

# ======================
# TRAIN LOOP
# ======================
best_val_dice = 0.0

with open(CSV_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Epoch", "Train_Loss", "Val_Dice"])

for epoch in range(1, EPOCHS + 1):
    # ---- Train ----
    model.train()
    train_loss = 0.0
    for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} - Train"):
        imgs = imgs.to(DEVICE)
        masks = masks.to(DEVICE)

        pred = model(imgs)
        loss = boundary_bce_dice_loss(pred, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ---- Validate ----
    model.eval()
    val_dices = []
    with torch.no_grad():
        for imgs, masks in tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} - Val"):
            imgs = imgs.to(DEVICE)
            masks = masks.to(DEVICE)

            pred = model(imgs)
            val_dices.append(dice_score(pred, masks).item())

    mean_val_dice = np.mean(val_dices)
    print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Val Dice: {mean_val_dice:.4f}")

    # ---- Save best ----
    if mean_val_dice > best_val_dice:
        best_val_dice = mean_val_dice
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print("✅ Saved best model")

    # ---- Log to CSV ----
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([epoch, train_loss, mean_val_dice])

print("\n🎉 Training finished")
print(f"Best Val Dice for Organ {ORGAN_ID}: {best_val_dice:.4f}")
