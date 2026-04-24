# dataset.py
import os
from torch.utils.data import Dataset
from PIL import Image

class DiseaseDataset(Dataset):
    """
    根据 fewshot_train_list.txt / val_list.txt 加载数据。
    每行格式： 'images/25_14023.jpg 25'
    """

    def __init__(self, root_dir, list_file, transform=None):
        self.root = root_dir
        self.transform = transform
        self.samples = []

        with open(list_file, "r", encoding="utf-8") as f:
            for line in f:
                path, label = line.strip().split()
                path = path.replace("\\", "/")
                self.samples.append((path, int(label)))

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        img_full_path = os.path.join(self.root, img_path.split("/")[-1])
        img = Image.open(img_full_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, label

    def __len__(self):
        return len(self.samples)
