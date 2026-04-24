import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# ======================
# 读取 Task1 数据
# ======================
task1 = pd.read_excel("training_curve_task1.xlsx")

# 自动识别列名是否存在
has_task1_val = ("val_acc" in task1.columns) or ("val_loss" in task1.columns)

# ======================
# 读取 Task2 数据（CSV）
# ======================
task2 = pd.read_csv("task2_metrics.csv")

plt.figure(figsize=(12, 10))

# ======== 图 1：Loss 对比 ========
plt.subplot(2, 1, 1)
plt.plot(task1["epoch"], task1["train_loss"], label="Task1 Train Loss", linewidth=2)

plt.plot(task2["epoch"], task2["train_loss"], label="Task2 Train Loss", linewidth=2)

# 只有 Task2 有 val_loss
if "val_loss" in task2.columns:
    plt.plot(task2["epoch"], task2["val_loss"], '--', label="Task2 Val Loss", linewidth=2)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Task1 vs Task2 - Training Loss Curve")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)


# ======== 图 2：Accuracy 对比 ========
plt.subplot(2, 1, 2)
plt.plot(task1["epoch"], task1["train_acc"], label="Task1 Train Accuracy", linewidth=2)

# 若 Task1 有 val_acc，则画出来
if has_task1_val:
    plt.plot(task1["epoch"], task1["val_acc"], '--', label="Task1 Val Accuracy", linewidth=2)

plt.plot(task2["epoch"], task2["train_acc"], label="Task2 Train Accuracy", linewidth=2)

if "val_acc" in task2.columns:
    plt.plot(task2["epoch"], task2["val_acc"], '--', label="Task2 Val Accuracy", linewidth=2)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Task1 vs Task2 - Accuracy Curve")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)

# 保存图片
plt.tight_layout()
plt.savefig("compare_training_task1_task2.png", dpi=300)
plt.show()
