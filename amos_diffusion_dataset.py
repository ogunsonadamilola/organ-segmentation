import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class AMOSDiffusionDataset(Dataset):
    def __init__(self, image_dir, gt_dir, coarse_dir):
        self.image_dir = image_dir
        self.gt_dir = gt_dir
        self.coarse_dir = coarse_dir

        self.files = sorted(os.listdir(image_dir))

        self.to_tensor = T.ToTensor()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]

        # Paths
        img_path = os.path.join(self.image_dir, fname)
        gt_path = os.path.join(self.gt_dir, fname)
        coarse_path = os.path.join(self.coarse_dir, fname)

        # Load images
        img = Image.open(img_path).convert("L")
        gt = Image.open(gt_path).convert("L")
        coarse = Image.open(coarse_path).convert("L")

        # To tensor [0,1]
        img = self.to_tensor(img)
        gt = self.to_tensor(gt)
        coarse = self.to_tensor(coarse)

        # Binarize masks
        gt = (gt > 0.5).float()
        coarse = (coarse > 0.5).float()

        return img, coarse, gt
