import os
import nibabel as nib
import numpy as np
import cv2
from tqdm import tqdm
import random

# =========================
# PATHS (EDIT ONLY THIS)
# =========================
BASE = r"C:\Users\gmh\Desktop\new model\amos22"
OUT  = r"C:\Users\gmh\Desktop\new model\dataset new"

SPLITS = {
    "train": ("imagesTr", "labelsTr"),
    "val":   ("imagesVa", "labelsVa"),
    "test":  ("imagesTs", "labelsTs"),
}

IMG_SIZE = 128   # resize to 128x128
MAX_SLICES_PER_SPLIT = None  # set None to process all slices, or an int for subset

# =========================
# CREATE OUTPUT FOLDERS
# =========================
for split in SPLITS:
    os.makedirs(os.path.join(OUT, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUT, split, "masks"), exist_ok=True)

# =========================
# SLICE EXTRACTION
# =========================
for split, (img_dir, lbl_dir) in SPLITS.items():
    img_path = os.path.join(BASE, img_dir)
    lbl_path = os.path.join(BASE, lbl_dir)

    files = sorted([f for f in os.listdir(img_path) if f.endswith(".nii.gz")])
    print(f"\nProcessing {split}: {len(files)} volumes")

    slice_counter = 0
    for fname in tqdm(files):
        img_nii = nib.load(os.path.join(img_path, fname)).get_fdata()
        lbl_nii = nib.load(os.path.join(lbl_path, fname)).get_fdata()

        assert img_nii.shape == lbl_nii.shape, "Image/Label shape mismatch"

        for z in range(img_nii.shape[2]):
            img = img_nii[:, :, z]
            mask = lbl_nii[:, :, z]

            # Skip empty slices
            if mask.max() == 0:
                continue

            # CT windowing
            img = np.clip(img, -100, 400)
            img = (img + 100) / 500.0
            img = (img * 255).astype(np.uint8)

            # Resize
            img  = cv2.resize(img,  (IMG_SIZE, IMG_SIZE))
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

            # Scale mask safely (mask.max() > 0 guaranteed)
            mask = (mask / mask.max() * 255).astype(np.uint8)

            base_name = fname.replace(".nii.gz", "")
            out_name = f"{base_name}_z{z:03d}.png"

            cv2.imwrite(os.path.join(OUT, split, "images", out_name), img)
            cv2.imwrite(os.path.join(OUT, split, "masks",  out_name), mask)

            slice_counter += 1
            # Stop early if using subset
            if MAX_SLICES_PER_SPLIT is not None and slice_counter >= MAX_SLICES_PER_SPLIT:
                break
        if MAX_SLICES_PER_SPLIT is not None and slice_counter >= MAX_SLICES_PER_SPLIT:
            break

    print(f"✅ {split} slices saved: {slice_counter}")

print("\n🎉 DONE: 2D dataset created successfully")
