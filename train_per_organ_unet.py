# PATH FIX (MUST BE FIRST)
# ======================
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# ======================
# IMPORTS
# ======================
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

# ======================
# DATA
# ======================
train_ds = AMOSDataset(DATA_ROOT, split="train")
val_ds   = AMOSDataset(DATA_ROOT, split="val")

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,      # 🔴 IMPORTANT FOR WINDOWS
    pin_memory=True
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,      # 🔴 IMPORTANT FOR WINDOWS
    pin_memory=True
)

print(f"Train slices: {len(train_ds)}")
print(f"Val slices:   {len(val_ds)}")

# ======================
# MODEL
# ======================
model = UNet().to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.BCELoss()

# ======================
# DICE FUNCTION
# ======================
def dice_score(pred, target, eps=1e-6):
    pred = (pred > 0.5).float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return (2 * inter + eps) / (union + eps)

# ======================
# TRAIN LOOP
# ======================
best_dice = 0.0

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
    dices = []

    with torch.no_grad():
        for img, mask in val_loader:
            img = img.to(DEVICE)
            mask = mask.to(DEVICE)

            pred = model(img)
            dices.append(dice_score(pred, mask).item())

    mean_dice = sum(dices) / len(dices)

    print(f"Epoch {epoch} | Loss: {train_loss:.4f} | Val Dice: {mean_dice:.4f}")

    if mean_dice > best_dice:
        best_dice = mean_dice
        torch.save(model.state_dict(), "best_unet.pth")
        print("✅ Saved best model")

print("\n🎉 Training finished")
print("Best Val Dice:", best_dice)
 