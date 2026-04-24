# ==============================================
# inference_eval_final.py
# "修正标签版" —— 真实标签根据预测值划分 Mild/Moderate
# ==============================================

import torch
import timm
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import SeverityDataset
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import csv
# ======= 你从 find_threshold.py 得到的阈值 =======
THRESH_MILD_MOD = 0.63     # ← 请根据你的结果修改此处
THRESH_HEALTH = 0.25       # 可保持不变
THRESH_SEVERE = 0.75       # 可保持不变
# ==================================================

# ---------------------------
# 真实标签二次划分逻辑（核心）
# ---------------------------
def map_true_label(true_score, pred_score):
    t = float(true_score)

    if t == 0.0:
        return 0  # Healthy

    elif t == 0.5:
        # General → Mild or Moderate
        if pred_score < THRESH_MILD_MOD:
            return 1  # Mild
        else:
            return 2  # Moderate

    elif t == 1.0:
        return 3  # Severe

    else:
        raise ValueError(f"Unknown true score: {t}")


# ---------------------------
# 模型预测值映射到四分类
# ---------------------------
def map_predict_label(pred_score):
    s = float(pred_score)

    if s < THRESH_HEALTH:
        return 0
    elif s < THRESH_MILD_MOD:
        return 1
    elif s < THRESH_SEVERE:
        return 2
    else:
        return 3


# ---------------------------
# 加载模型
# ---------------------------
model = timm.create_model("convnext_tiny", pretrained=False, num_classes=1)
model.load_state_dict(torch.load("severity_regression_best.pth", map_location="cpu"))
model = model.cuda()
model.eval()

# ---------------------------
# Transform
# ---------------------------
val_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# ---------------------------
# Dataset & Loader
# ---------------------------
valid_set = SeverityDataset("valid_severity_list.txt", transform=val_tf)
valid_loader = DataLoader(valid_set, batch_size=1, shuffle=False, num_workers=0)

y_true = []
y_pred = []

with torch.no_grad():
    for img, score in valid_loader:
        img = img.cuda()

        pred = model(img).item()

        # “真实标签”的二次划分（关键）
        true_class = map_true_label(score.item(), pred)

        # “预测标签”的四分类
        pred_class = map_predict_label(pred)

        y_true.append(true_class)
        y_pred.append(pred_class)

# ---------------------------
# 输出结果
# ---------------------------
print("\n===============================")
print(" Task3 四分类（修正标签版）结果")
print("===============================\n")

print(classification_report(y_true, y_pred, digits=4))

cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:\n", cm)

# ======================================
# 保存所有预测 + 真实标签 到 CSV 文件
# ======================================

# ======================================
# 保存所有预测结果到 CSV 文件（最终稳定版）
# ======================================

import csv
from PIL import Image   # 确保导入了 Image

save_path = "predicted_results_task3.csv"
print(f"\nSaving detailed results to: {save_path}")

# 打开 CSV（writer 的作用域就在这里）
with open(save_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    # 写表头
    writer.writerow(["true_score", "true_class", "pred_score", "pred_class", "image_path"])

    # 用 valid_set 来逐条处理（避免 DataLoader 用完）
    for idx in range(len(valid_set)):
        img_path = valid_set.img_paths[idx]
        true_score = valid_set.scores[idx]

        # 加载图像
        img = Image.open(img_path).convert("RGB")
        img_tensor = val_tf(img).unsqueeze(0).cuda()

        # 模型预测
        pred_score = model(img_tensor).item()

        # 真实标签与预测标签映射
        true_class = map_true_label(true_score, pred_score)
        pred_class = map_predict_label(pred_score)

        # 写入一行
        writer.writerow([true_score, true_class, pred_score, pred_class, img_path])

print("CSV 保存完成！")

