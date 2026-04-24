# ===============================
# 2_dataset.py
# ===============================

from torch.utils.data import Dataset
from PIL import Image
import torch


class SeverityDataset(Dataset):
    def __init__(self, list_path, transform=None):
        self.items = []
        self.transform = transform

        self.img_paths = []  # 保存图片路径
        self.scores = []

        with open(list_path, "r") as f:
            for line in f:
                img_path, score = line.strip().split()
                score = float(score)

                self.items.append((img_path, score))
                self.img_paths.append(img_path)
                self.scores.append(score)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, score = self.items[idx]
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, score
