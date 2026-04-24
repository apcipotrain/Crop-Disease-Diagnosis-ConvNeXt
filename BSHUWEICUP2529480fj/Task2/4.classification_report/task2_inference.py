import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import DiseaseDataset
from model_student import build_student_model
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import pandas as pd

# ===== 路径 =====
VAL_ROOT = r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_validationset\images"
VAL_LIST = r"C:\Users\lenovo\Desktop\题目\pythonProject1\val_list_generated.txt"

BEST_MODEL = "student_best.pth"

# ===== Transform =====
val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ===== 加载数据 =====
val_set = DiseaseDataset(VAL_ROOT, VAL_LIST, val_tf)
val_loader = DataLoader(val_set, batch_size=32, shuffle=False)

# ===== 加载模型 =====
device = "cuda" if torch.cuda.is_available() else "cpu"
model = build_student_model().to(device)
model.load_state_dict(torch.load(BEST_MODEL, map_location=device))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(device)
        outputs = model(imgs)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

# ===== 保存 =====
np.save("task2_preds.npy", np.array(all_preds))
np.save("task2_labels.npy", np.array(all_labels))

print("📘 推理完成，已保存 task2_preds.npy 和 task2_labels.npy")

# ===== classification report =====
print(classification_report(all_labels, all_preds, digits=4))

# 保存为表格
report_df = pd.DataFrame(classification_report(all_labels, all_preds, output_dict=True)).T
report_df.to_excel("task2_classification_report.xlsx")

print("📘 分类报告已保存至 task2_classification_report.xlsx")
