# coarse_mask_generation.py
import os
import torch
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np
from unet import UNet
from amos_per_organ_dataset import AMOSPerOrganDataset

# ======================
# CONFIG
# ======================
DATA_ROOT = r"C:\Users\gmh\Desktop\new model\dataset_2d"
OUTPUT_ROOT = r"C:\Users\gmh\Desktop\new model\coarse_masks"
NUM_ORGANS = 15
BATCH_SIZE = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_ROOT, exist_ok=True)

# ======================
# Loop over organs
# ======================
for organ in range(1, NUM_ORGANS + 1):
    print(f"\n=== Generating coarse masks for Organ {organ} ===")
    
    # Load dataset
    val_ds = AMOSPerOrganDataset(DATA_ROOT, split="val", organ=organ)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    # Load corresponding UNet
    unet = UNet().to(DEVICE)
    ckpt_path = f"best_unet_organ{organ}.pth"
    if not os.path.exists(ckpt_path):
        print(f"⚠️  Checkpoint not found for Organ {organ}, skipping...")
        continue

    unet.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    unet.eval()
    
    # Create folder for this organ
    organ_out_dir = os.path.join(OUTPUT_ROOT, f"organ_{organ}")
    os.makedirs(organ_out_dir, exist_ok=True)
    
    # Loop over slices
    with torch.no_grad():
        global_idx = 0  # tracks absolute slice index
        for img, _ in val_loader:
            img = img.to(DEVICE)
            pred = torch.sigmoid(unet(img))  # (B,1,H,W)

            for i in range(pred.size(0)):
                mask_np = (pred[i, 0].cpu().numpy() * 255).astype(np.uint8)

                # ✅ USE ORIGINAL FILENAME
                filename = val_ds.files[global_idx]
                out_path = os.path.join(organ_out_dir, filename)

                Image.fromarray(mask_np).save(out_path)
                global_idx += 1
    
    print(f"✅ Coarse masks saved for Organ {organ} in {organ_out_dir}")
