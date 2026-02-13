# amos_per_organ_dataset_clean.py
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

class AMOSPerOrganDataset(Dataset):
    """
    PyTorch Dataset for 2D slices of a specific organ.
    Folder structure expected:
        dataset_2d/
            train/organ_1/images
            train/organ_1/masks
            val/organ_1/images
            val/organ_1/masks
    """
    def __init__(self, root_dir, split="train", organ=1, transform=None):
        self.img_dir = os.path.join(root_dir, split, f"organ_{organ}", "images")
        self.mask_dir = os.path.join(root_dir, split, f"organ_{organ}", "masks")
        self.transform = transform

        if not os.path.exists(self.img_dir):
            raise FileNotFoundError(f"Image folder not found: {self.img_dir}")
        if not os.path.exists(self.mask_dir):
            raise FileNotFoundError(f"Mask folder not found: {self.mask_dir}")

        # list all files
        self.files = sorted([f for f in os.listdir(self.img_dir) if f.endswith(".png")])
        print(f"Loaded {len(self.files)} slices for split '{split}', organ {organ}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        f = self.files[idx]
        img_path = os.path.join(self.img_dir, f)
        mask_path = os.path.join(self.mask_dir, f)

        img = np.array(Image.open(img_path), dtype=np.float32) / 255.0
        mask = np.array(Image.open(mask_path), dtype=np.uint8)

        # Binarize mask
        mask = (mask > 0).astype(np.float32)

        # Add channel dimension
        img = torch.from_numpy(img).unsqueeze(0)
        mask = torch.from_numpy(mask).unsqueeze(0)

        if self.transform:
            img, mask = self.transform(img, mask)

        return img, mask

# =========================
# Quick test
# =========================
if __name__ == "__main__":
    from torch.utils.data import DataLoader

    DATA_ROOT = r"C:\Users\gmh\Desktop\new model\dataset_2d"
    ORGAN = 1  # Start with liver
    BATCH_SIZE = 16

    train_ds = AMOSPerOrganDataset(DATA_ROOT, split="train", organ=ORGAN)
    val_ds   = AMOSPerOrganDataset(DATA_ROOT, split="val", organ=ORGAN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Train slices: {len(train_ds)}")
    print(f"Val slices:   {len(val_ds)}")

    # Peek at one batch
    imgs, masks = next(iter(train_loader))
    print("Image shape:", imgs.shape)
    print("Mask shape:", masks.shape)
    print("Unique mask values:", torch.unique(masks))
