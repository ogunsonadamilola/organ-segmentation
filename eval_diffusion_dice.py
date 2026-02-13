import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from unet import UNet
from darembergdiff_model import DarembergDiff
from amos_per_organ_dataset import AMOSPerOrganDataset

# ======================
# CONFIG
# ======================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = r"C:\Users\gmh\Desktop\new model\dataset_2d"
ORGAN_ID = 3
BATCH_SIZE = 8

UNET_PATH = f"best_unet_organ{ORGAN_ID}.pth"
DIFF_PATH = f"diffusion_checkpoints/darembergdiff_organ{ORGAN_ID}.pth"

BOOST_FACTOR = 0.2    # Strength of refinement
NUM_DIFF_STEPS = 3   # Multi-step diffusion refinement

# ======================
# Dice Function
# ======================
def dice_score(pred, target, eps=1e-6):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    return (2. * intersection + eps) / (pred.sum() + target.sum() + eps)

# ======================
# Dataset
# ======================
val_dataset = AMOSPerOrganDataset(
    root_dir=DATA_ROOT,
    split="val",
    organ=ORGAN_ID
)

val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ======================
# Load Models
# ======================
print("Loading models...")

unet = UNet().to(DEVICE)
unet.load_state_dict(torch.load(UNET_PATH, map_location=DEVICE))
unet.eval()

diff = DarembergDiff(in_channels=2, base_ch=64, time_dim=256).to(DEVICE)
diff.load_state_dict(torch.load(DIFF_PATH, map_location=DEVICE))
diff.eval()

print("Models loaded successfully.\n")

# ======================
# Evaluation
# ======================
coarse_dice_list = []
refined_dice_list = []

with torch.no_grad():
    for imgs, masks in tqdm(val_loader):

        imgs = imgs.to(DEVICE)
        masks = masks.to(DEVICE)

        # ----------------------
        # Coarse Prediction
        # ----------------------
        coarse_logits = unet(imgs)
        coarse_probs = torch.sigmoid(coarse_logits)

        # ----------------------
        # Multi-step Diffusion Refinement
        # ----------------------
        refined = coarse_probs.clone()
        for step in range(NUM_DIFF_STEPS):
            t = torch.zeros(imgs.size(0), device=DEVICE)  # single step
            pred_noise = diff(refined, t, imgs)
            refined = refined - (BOOST_FACTOR / NUM_DIFF_STEPS) * pred_noise
            refined = torch.clamp(refined, 0, 1)

        # ----------------------
        # Dice Scores
        # ----------------------
        for i in range(imgs.size(0)):
            coarse_dice = dice_score(coarse_probs[i], masks[i])
            refined_dice = dice_score(refined[i], masks[i])

            coarse_dice_list.append(coarse_dice.item())
            refined_dice_list.append(refined_dice.item())

# ======================
# REPORT
# ======================
mean_coarse = np.mean(coarse_dice_list)
mean_refined = np.mean(refined_dice_list)

print(f"\nOrgan {ORGAN_ID} RESULTS (Multi-Step Hybrid Boost)")
print(f"Coarse Dice   : {mean_coarse:.4f}")
print(f"Refined Dice  : {mean_refined:.4f}")
print(f"Improvement   : {mean_refined - mean_coarse:.4f}")
print("="*30)
