import os
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm

from unet import UNet
from darembergdiff_model import DarembergDiff
from amos_per_organ_dataset import AMOSPerOrganDataset

# ======================
# CONFIG
# ======================
DATA_ROOT = r"C:\Users\gmh\Desktop\new model\dataset_2d"
OUTPUT_ROOT = r"C:\Users\gmh\Desktop\new model\refined_masks_boosted"
ORGAN_ID = 3
BATCH_SIZE = 4
T = 1000            # diffusion steps during training
STEPS = 100         # increased DDIM steps
RES_SCALE = 0.05    # larger safe residual scale
MAX_UPDATE = 0.1    # larger clip per pixel
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_ROOT, exist_ok=True)

# ======================
# DATA
# ======================
val_ds = AMOSPerOrganDataset(DATA_ROOT, split="val", organ=ORGAN_ID)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# ======================
# LOAD MODELS
# ======================
unet = UNet().to(DEVICE)
unet.load_state_dict(torch.load(f"best_unet_organ{ORGAN_ID}.pth", map_location=DEVICE))
unet.eval()

diff = DarembergDiff(in_channels=3).to(DEVICE)
diff.load_state_dict(torch.load(f"diffusion_checkpoints/darembergdiff_organ{ORGAN_ID}.pth", map_location=DEVICE))
diff.eval()

# ======================
# DIFFUSION SCHEDULE
# ======================
betas = torch.linspace(1e-4, 0.02, T).to(DEVICE)
alphas = 1. - betas
alphas_bar = torch.cumprod(alphas, dim=0)

# ======================
# HELPER FUNCTIONS
# ======================
def dice_score(pred, target, eps=1e-6):
    pred = (pred > 0.5).float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return (2 * inter + eps) / (union + eps)

# Optional Dice-aware residual normalization
def normalize_residual(residual):
    return residual - residual.mean(dim=(2,3), keepdim=True)

# ======================
# REFINEMENT LOOP
# ======================
coarse_dice_list = []
refined_dice_list = []

with torch.no_grad():
    idx = 0
    for img, gt_mask in tqdm(val_loader, desc="Refining masks boosted"):
        img = img.to(DEVICE)
        gt_mask = gt_mask.to(DEVICE)

        # ----------------------
        # Coarse mask
        # ----------------------
        coarse = torch.sigmoid(unet(img))
        coarse_dice = dice_score(coarse, gt_mask)
        coarse_dice_list.append(coarse_dice.item())

        # ----------------------
        # Initialize residual
        # ----------------------
        residual = torch.zeros_like(coarse)

        # ----------------------
        # DDIM-style refinement with safe updates
        # ----------------------
        timesteps = torch.linspace(T-1, 0, STEPS).long().to(DEVICE)
        for t in timesteps:
            t_batch = torch.full((img.size(0),), t, device=DEVICE)

            # Condition: image + coarse mask (can add edges here if desired)
            cond = torch.cat([img, coarse], dim=1)

            # Predict residual correction
            pred_noise = diff(residual, t_batch, cond)

            alpha_bar = alphas_bar[t]
            x0_est = (residual - torch.sqrt(1 - alpha_bar) * pred_noise) / torch.sqrt(alpha_bar)

            # Safe residual update
            update = torch.clamp(x0_est - residual, -MAX_UPDATE, MAX_UPDATE)
            residual = residual + RES_SCALE * update
            residual = torch.clamp(residual, -1.0, 1.0)

            # Optional normalization
            residual = normalize_residual(residual)

        # ----------------------
        # Refined mask
        # ----------------------
        refined = coarse + residual
        refined = torch.clamp(refined, 0, 1)

        # Dice refined
        refined_dice = dice_score(refined, gt_mask)
        refined_dice_list.append(refined_dice.item())

        # ----------------------
        # Save masks
        # ----------------------
        for b in range(refined.size(0)):
            out = (refined[b, 0].cpu().numpy() * 255).astype(np.uint8)
            fname = val_ds.files[idx]
            Image.fromarray(out).save(os.path.join(OUTPUT_ROOT, fname))
            idx += 1

# ======================
# REPORT
# ======================
mean_coarse = np.mean(coarse_dice_list)
mean_refined = np.mean(refined_dice_list)
print(f"\nOrgan {ORGAN_ID} RESULTS (Boosted)")
print(f"Coarse Dice   : {mean_coarse:.4f}")
print(f"Refined Dice  : {mean_refined:.4f}")
print(f"Improvement   : {mean_refined - mean_coarse:.4f}")
print("="*30)
