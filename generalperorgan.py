# train_all_organs_unet_resume_epoch.py
import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from amos_per_organ_dataset import AMOSPerOrganDataset
from unet import UNet  # your UNet implementation

# ======================
# CONFIG
# ======================
DATA_ROOT = r"C:\Users\gmh\Desktop\new model\dataset_2d"
BATCH_SIZE = 16
EPOCHS = 30
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_ORGANS = 15
NUM_WORKERS = 4
LOG_FILE = "best_dice_per_organ.csv"
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ======================
# DICE FUNCTION
# ======================
def dice_score(pred, target, eps=1e-6):
    pred = (pred > 0.5).float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return (2 * inter + eps) / (union + eps)

# ======================
# TRAIN PER ORGAN LOOP
# ======================
if __name__ == "__main__":

    # Ensure CSV exists
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Organ", "Best_Val_Dice"])

    for organ_id in range(1, NUM_ORGANS + 1):
        print(f"\n==================== TRAINING ORGAN {organ_id} ====================")

        # Dataset & loaders
        train_ds = AMOSPerOrganDataset(DATA_ROOT, split="train", organ=organ_id)
        val_ds   = AMOSPerOrganDataset(DATA_ROOT, split="val", organ=organ_id)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=NUM_WORKERS, pin_memory=True)
        val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                                  num_workers=NUM_WORKERS, pin_memory=True)

        print(f"Train slices: {len(train_ds)} | Val slices: {len(val_ds)}")

        # Model, optimizer, loss
        model = UNet().to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        criterion = nn.BCELoss()
        best_dice = 0.0
        start_epoch = 1

        # ----------------------
        # Check for existing checkpoint
        # ----------------------
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"organ{organ_id}_latest.pth")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            model.load_state_dict(ckpt['model_state'])
            optimizer.load_state_dict(ckpt['optimizer_state'])
            best_dice = ckpt['best_dice']
            start_epoch = ckpt['epoch'] + 1
            print(f"🔄 Resuming Organ {organ_id} from Epoch {start_epoch}")

        # ----------------------
        # Epoch loop
        # ----------------------
        for epoch in range(start_epoch, EPOCHS + 1):
            model.train()
            train_loss = 0.0

            for img, mask in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
                img, mask = img.to(DEVICE), mask.to(DEVICE)
                pred = model(img)
                loss = criterion(pred, mask)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)

            # Validation
            model.eval()
            dices = []
            with torch.no_grad():
                for img, mask in val_loader:
                    img, mask = img.to(DEVICE), mask.to(DEVICE)
                    pred = model(img)
                    dices.append(dice_score(pred, mask).item())
            mean_dice = sum(dices) / len(dices)
            print(f"Epoch {epoch} | Loss: {train_loss:.4f} | Val Dice: {mean_dice:.4f}")

            # Save best model
            if mean_dice > best_dice:
                best_dice = mean_dice
                best_path = f"best_unet_organ{organ_id}.pth"
                torch.save(model.state_dict(), best_path)
                print(f"✅ Saved best model for organ {organ_id}")

            # Save epoch checkpoint
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'best_dice': best_dice
            }, ckpt_path)

        # Log best Dice
        with open(LOG_FILE, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([organ_id, best_dice])

        print(f"🎉 Finished Organ {organ_id} | Best Val Dice: {best_dice:.4f}")

        # Remove latest checkpoint after finishing organ
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
