import os
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from unet import UNet
from darembergdiff_model import DarembergDiff
from amos_per_organ_dataset import AMOSPerOrganDataset  # <- your fixed dataset

# =========================
# CONFIG
# =========================
ORGAN_ID = 3
DATA_ROOT = r"C:\Users\gmh\Desktop\new model\dataset_2d"
BATCH_SIZE = 8
EPOCHS = 30
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# DATASET & DATALOADER
# =========================
train_dataset = AMOSPerOrganDataset(root_dir=DATA_ROOT, split='train', organ=ORGAN_ID)
val_dataset   = AMOSPerOrganDataset(root_dir=DATA_ROOT, split='val', organ=ORGAN_ID)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# =========================
# MODEL
# =========================
model = DarembergDiff(in_channels=2, base_ch=64, time_dim=256)  # 2 channels: image + mask
model = model.to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.MSELoss()  # diffusion predicts noise residual

# AMP Scaler
scaler = torch.amp.GradScaler()

# =========================
# TRAIN LOOP
# =========================
for epoch in range(1, EPOCHS + 1):
    model.train()
    loop = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
    total_loss = 0.0

    for imgs, masks in loop:
        imgs = imgs.to(DEVICE)        # [B,1,H,W]
        masks = masks.to(DEVICE)      # [B,1,H,W]

        # Condition = mask, input = image
        x_in = imgs
        cond = masks

        t = torch.randint(0, 1000, (imgs.size(0),), device=DEVICE).float()  # random timestep

        optimizer.zero_grad()
        with torch.amp.autocast(device_type=DEVICE):
            pred_noise = model(x_in, t, cond)
            # Target: simple example, residual between input and mask
            target = cond - x_in
            loss = criterion(pred_noise, target)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch} | Avg Loss: {avg_loss:.6f}")

    # =========================
    # OPTIONAL: save checkpoint every epoch
    # =========================
    os.makedirs("diffusion_checkpoints", exist_ok=True)
    torch.save(model.state_dict(), f"diffusion_checkpoints/darembergdiff_organ{ORGAN_ID}.pth")

print("Training complete!")
