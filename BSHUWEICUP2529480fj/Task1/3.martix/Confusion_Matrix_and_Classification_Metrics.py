import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
from tqdm import tqdm
import timm

# ====== 你的数据集类（保持不变）======
from Task1.学习模型本身.Task1 import DiseaseDataset

# ====== 路径 ======
val_root = r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_validationset\images"
val_list = r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_validationset\ttest_list.txt"
model_path = r"C:\Users\lenovo\Desktop\题目\pythonProject1\best_model_quick_test.pth"

# ====== 数据集 ======
from torchvision import transforms

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

val_dataset = DiseaseDataset(val_root, val_list, val_tf)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

# ====== 模型加载 ======
device = "cuda" if torch.cuda.is_available() else "cpu"
model = timm.create_model("convnext_tiny", pretrained=False, num_classes=61)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# ====== 获取预测 ======
all_preds = []
all_labels = []

with torch.no_grad():
    for imgs, labels in tqdm(val_loader, desc="Evaluating"):
        imgs = imgs.to(device)
        labels = labels.to(device)
        outputs = model(imgs)
        _, preds = outputs.max(1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# ====== 混淆矩阵 ======
cm = confusion_matrix(all_labels, all_preds)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(18, 14))
sns.heatmap(cm_norm,
            annot=False,
            cmap="Blues",
            cbar=True,
            square=True)

plt.title("Confusion Matrix (Normalized)", fontsize=20)
plt.xlabel("Predicted Label", fontsize=16)
plt.ylabel("True Label", fontsize=16)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

# ====== 分类指标 ======
report = classification_report(all_labels, all_preds, digits=4)
print(report)

with open("classification_report.txt", "w") as f:
    f.write(report)


