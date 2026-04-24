import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import timm
from tqdm import tqdm

# ===============================
# 1. Dataset（读取 txt 列表）
# ===============================
class DiseaseDataset(Dataset):
    def __init__(self, root_dir, list_file, transform=None):
        self.root = root_dir
        self.transform = transform

        self.samples = []
        with open(list_file, "r", encoding="utf-8") as f:
            for line in f:
                path, label = line.strip().split()
                # Windows 路径兼容：把 \ 改成 /
                path = path.replace("\\", "/")
                self.samples.append((path, int(label)))

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(os.path.join(self.root, img_path.split("/")[-1])).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, label

    def __len__(self):
        return len(self.samples)


# ===============================
# 2. 定义模型 ConvNeXt-Tiny
# ===============================
def build_model():
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=61)
    return model

# ===============================
# 3. 主训练程序（快速测试版）
# ===============================
def train_quick():
    # TODO：把你的路径写到这里 ↓↓↓
    train_root = r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_trainingset\images"

    val_root  =  r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_validationset\images"

    train_list = r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_trainingset\train_list.txt"
    val_list  =  r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_validationset\ttest_list.txt"

    # transforms
    train_tf = transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Datasets 和 Dataloaders
    train_set = DiseaseDataset(train_root, train_list, train_tf)
    val_set = DiseaseDataset(val_root, val_list, val_tf)

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False, num_workers=4)

    # 模型与优化器
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=3e-4)

    epochs = 20  # <<< 这是快速测试关键：仅训练5个epoch

    best_acc = 0

    print("\n=======================")
    print(" 🚀 开始测试训练（20 epoch）")
    print("=======================\n")

    # ========================
    # 训练循环
    # ========================
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            _, preds = outputs.max(1)
            total += labels.size(0)
            correct += preds.eq(labels).sum().item()

            pbar.set_postfix(loss=loss.item(), acc=correct / total)

        # =======================
        # 验证
        # =======================
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                _, preds = out.max(1)
                val_correct += preds.eq(labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total
        print(f"Val Acc: {val_acc:.4f}")

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model_quick_test.pth")
            print("  🔥 保存新的最优模型 best_model_quick_test.pth")

    print("\n=====================")
    print(" 🎉 快速测试训练完成！")
    print(f" 最佳验证集准确率：{best_acc:.4f}")
    print("=====================\n")


if __name__ == "__main__":
    train_quick()
