import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from amos_dataset import AMOSDataset
from unet import UNet

# ======================
# CONFIG
# ======================
DATA_ROOT = r"C:\Users\gmh\Desktop\new model\dataset new"
BATCH_SIZE = 16
EPOCHS = 30
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_ORGANS = 15

# ======================
# DATA
# ======================
train_ds = AMOSDataset(DATA_ROOT, split="train")
val_ds   = AMOSDataset(DATA_ROOT, split="val")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

# ======================
# MODEL
# ======================
model = UNet().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.BCELoss()  # if using multi-class one-hot, consider nn.BCEWithLogitsLoss()

# ======================
# HELPER FUNCTIONS
# ======================
def dice_score(pred, target, eps=1e-6):
    pred = (pred > 0.5).float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return (2 * inter + eps) / (union + eps)

def organ_wise_dice(pred, target, num_organs):
    dices = []
    pred = (pred > 0.5).float()
    for i in range(num_organs):
        pred_i = pred[:, i, :, :]
        target_i = (target == i).float()
        dices.append(dice_score(pred_i, target_i).item())
    return dices

# ======================
# CSV SETUP
# ======================
epoch_csv = "organ_dice_scores.csv"
best_csv = "best_organ_dice.csv"

# Create epoch-wise CSV
with open(epoch_csv, mode="w", newline="") as f:
    writer = csv.writer(f)
    header = ["Epoch", "Mean_Dice"] + [f"Organ_{i+1}" for i in range(NUM_ORGANS)]
    writer.writerow(header)

# Create best organ CSV
with open(best_csv, mode="w", newline="") as f:
    writer = csv.writer(f)
    header = [f"Organ_{i+1}" for i in range(NUM_ORGANS)] + ["Mean_Dice"]
    writer.writerow(header)

# ======================
# TRAIN LOOP
# ======================
best_val_dice = 0.0
best_organ_dice = [0.0] * NUM_ORGANS

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0

    for img, mask in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
        img = img.to(DEVICE)
        mask = mask.to(DEVICE)

        pred = model(img)
        loss = criterion(pred, mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ======================
    # VALIDATION
    # ======================
    model.eval()
    organ_dice_accum = [0.0] * NUM_ORGANS

    with torch.no_grad():
        for img, mask in val_loader:
            img = img.to(DEVICE)
            mask = mask.to(DEVICE)

            pred = model(img)
            organ_dices = organ_wise_dice(pred, mask, NUM_ORGANS)
            organ_dice_accum = [a + b for a, b in zip(organ_dice_accum, organ_dices)]

    mean_organ_dice = [x / len(val_loader) for x in organ_dice_accum]
    mean_dice = np.mean(mean_organ_dice)

    print(f"Epoch {epoch} | Loss: {train_loss:.4f} | Mean Val Dice: {mean_dice:.4f}")
    print("Organ-wise Dice:", [f"{d:.4f}" for d in mean_organ_dice])

    # ======================
    # SAVE BEST MODEL
    # ======================
    if mean_dice > best_val_dice:
        best_val_dice = mean_dice
        best_organ_dice = mean_organ_dice
        torch.save(model.state_dict(), "best_unet_haar.pth")
        print("✅ Saved best model")

        # Save best organ dice to CSV
        with open(best_csv, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(best_organ_dice + [best_val_dice])

    # ======================
    # SAVE TO CSV
    # ======================
    with open(epoch_csv, mode="a", newline="") as f:
        writer = csv.writer(f)
        row = [epoch, mean_dice] + mean_organ_dice
        writer.writerow(row)

print("\n🎉 Training finished")
print("Best Mean Val Dice:", best_val_dice)
print("Best Organ-wise Dice:", [f"{d:.4f}" for d in best_organ_dice])
