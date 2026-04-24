import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix
from torchvision import transforms
from torch.utils.data import DataLoader
from dataset import DiseaseDataset
from model_teacher import load_teacher_model


# ==========================================
# Step 1 — 生成 Task1 混淆矩阵并保存为 npy
# ==========================================

VAL_ROOT = r"E:\A我的文件\竞赛\数模\AgriculturalDisease_validationset\images"
VAL_LIST = r"C:\Users\lenovo\Desktop\题目\pythonProject1\ttest_list.txt"
MODEL_PATH_TASK1 = r"C:\Users\lenovo\Desktop\题目\pythonProject1\best_model_quick_test.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"

# 验证集预处理
val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# 加载 Task1 模型
model_task1 = load_teacher_model(MODEL_PATH_TASK1).to(device)
model_task1.eval()

# 验证集
val_set = DiseaseDataset(VAL_ROOT, VAL_LIST, val_tf)
val_loader = DataLoader(val_set, batch_size=32, shuffle=False)


# 计算 Task1 preds / labels
labels_task1 = []
preds_task1 = []

with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(device)
        outputs = model_task1(imgs)
        preds = outputs.argmax(dim=1).cpu().numpy()
        preds_task1.extend(preds)
        labels_task1.extend(labels.numpy())

labels_task1 = np.array(labels_task1)
preds_task1 = np.array(preds_task1)

# 混淆矩阵
cm1 = confusion_matrix(labels_task1, preds_task1)
cm1_norm = cm1 / cm1.sum(axis=1, keepdims=True)

np.save("task1_cm.npy", cm1)
np.save("task1_cm_norm.npy", cm1_norm)

print("已保存 Task1 混淆矩阵：task1_cm.npy, task1_cm_norm.npy")


# ==========================================
# Step 2 — 读取 Task2 混淆矩阵
# ==========================================

labels_task2 = np.load("task2_labels.npy")
preds_task2 = np.load("task2_preds.npy")

cm2 = confusion_matrix(labels_task2, preds_task2)
cm2_norm = cm2 / cm2.sum(axis=1, keepdims=True)

np.save("task2_cm.npy", cm2)
np.save("task2_cm_norm.npy", cm2_norm)

print("已加载 Task2 混淆矩阵：task2_cm.npy, task2_cm_norm.npy")


# ==========================================
# Step 3 — 差值矩阵 ΔCM = CM1 - CM2
# ==========================================

delta_cm = cm1_norm - cm2_norm
np.save("delta_confusion_matrix.npy", delta_cm)

from matplotlib.colors import LinearSegmentedColormap

# 自定义配色（负值 = 深橙，0 = 白色，正值 = 深绿）
colors = ["#d55e00", "white", "#009e73"]
custom_cmap = LinearSegmentedColormap.from_list("custom", colors)

plt.figure(figsize=(14, 12))
sns.heatmap(delta_cm, cmap=custom_cmap, center=0,
            xticklabels=range(61), yticklabels=range(61))

plt.title("Difference Confusion Matrix (Task1 - Task2)", fontsize=18)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.savefig("delta_confusion_matrix.png", dpi=300)
plt.show()


print("✔ 差值混淆矩阵已完成：delta_confusion_matrix.png")
