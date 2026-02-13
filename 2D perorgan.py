# =========================
# 2D Dataset Extraction per Organ
# =========================
import os
import nibabel as nib
import numpy as np
import cv2
from tqdm import tqdm
from collections import defaultdict

# =========================
# PATHS
# =========================
BASE = r"C:\Users\gmh\Desktop\new model\amos22"  # input NIfTI
OUT  = r"C:\Users\gmh\Desktop\new model\dataset_2d"
SPLITS = {
    "train": ("imagesTr", "labelsTr"),
    "val":   ("imagesVa", "labelsVa"),
    "test":  ("imagesTs", "labelsTs"),
}
IMG_SIZE = 128  # output 128x128

# =========================
# CREATE OUTPUT FOLDERS
# =========================
for split in SPLITS:
    for organ in range(1, 16):
        os.makedirs(os.path.join(OUT, split, f"organ_{organ}", "images"), exist_ok=True)
        os.makedirs(os.path.join(OUT, split, f"organ_{organ}", "masks"), exist_ok=True)

# =========================
# SLICE EXTRACTION
# =========================
for split, (img_dir, lbl_dir) in SPLITS.items():
    img_path = os.path.join(BASE, img_dir)
    lbl_path = os.path.join(BASE, lbl_dir)

    files = sorted([f for f in os.listdir(img_path) if f.endswith(".nii.gz")])
    print(f"\nProcessing {split}: {len(files)} volumes")

    organ_count = defaultdict(int)  # keep track of slices per organ

    for fname in tqdm(files):
        img_nii = nib.load(os.path.join(img_path, fname)).get_fdata()
        lbl_nii = nib.load(os.path.join(lbl_path, fname)).get_fdata()

        assert img_nii.shape == lbl_nii.shape, f"Shape mismatch: {fname}"

        for z in range(img_nii.shape[2]):
            img = img_nii[:, :, z]
            mask = lbl_nii[:, :, z]

            if mask.max() == 0:
                continue  # skip slices with no organ

            # ====================
            # IMAGE PREPROCESSING
            # ====================
            img = np.clip(img, -100, 400)
            img = (img + 100) / 500.0
            img = (img * 255).astype(np.uint8)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            # ====================
            # MASK PREPROCESSING
            # ====================
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
            mask = mask.astype(np.uint8)  # keep original labels

            # Save slices **per organ**
            for organ in range(1, 16):
                organ_mask = (mask == organ).astype(np.uint8) * 255
                if organ_mask.max() == 0:
                    continue  # skip if organ not in this slice

                base_name = fname.replace(".nii.gz", "")
                out_name = f"{base_name}_z{z:03d}.png"

                img_out_dir  = os.path.join(OUT, split, f"organ_{organ}", "images")
                mask_out_dir = os.path.join(OUT, split, f"organ_{organ}", "masks")

                cv2.imwrite(os.path.join(img_out_dir, out_name), img)
                cv2.imwrite(os.path.join(mask_out_dir, out_name), organ_mask)

                organ_count[organ] += 1

    print(f"\nSlice counts for {split}:")
    for organ in range(1, 16):
        print(f"Organ {organ}: {organ_count[organ]} slices")

print("\n✅ DONE: 2D dataset per organ created successfully")
