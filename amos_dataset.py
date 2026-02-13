import os
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np


class AMOSDataset(Dataset):
    def __init__(self, root_dir, split="train"):
        """
        root_dir/
            train/images/*.png
            train/masks/*.png
            val/images/*.png
            val/masks/*.png
            test/images/*.png
            test/masks/*.png
        """
        assert split in ["train", "val", "test"]

        self.img_dir = os.path.join(root_dir, split, "images")
        self.mask_dir = os.path.join(root_dir, split, "masks")

        self.images = sorted(os.listdir(self.img_dir))
        self.masks  = sorted(os.listdir(self.mask_dir))

        assert len(self.images) == len(self.masks), "Image/mask count mismatch"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path  = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        img  = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        img  = img.astype(np.float32) / 255.0
        mask = (mask > 0).astype(np.float32)

        img  = torch.tensor(img).unsqueeze(0)
        mask = torch.tensor(mask).unsqueeze(0)

        return img, mask
