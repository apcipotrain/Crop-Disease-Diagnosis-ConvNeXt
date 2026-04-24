import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ===============================
# 读取 Task1（txt）
# ===============================
task1_f1 = {}
with open("classification_report.txt", "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 4 and parts[0].isdigit():
            cls = int(parts[0])
            f1 = float(parts[3])
            task1_f1[cls] = f1

print("Task1 类别数：", len(task1_f1))


# ===============================
# 读取 Task2（Excel）
# ===============================
df2 = pd.read_excel("task2_classification_report.xlsx")

task2_f1 = {}
for idx, row in df2.iterrows():

    # —— 跳过 accuracy 行（它的 index 会是字符串或非整数）——
    try:
        cls = int(idx)           # 类别编号来自 index
        f1 = float(row["f1-score"])
        task2_f1[cls] = f1
    except:
        continue

print("Task2 类别数：", len(task2_f1))


# ===============================
# 共同类别（两边都有）
# ===============================
common_classes = sorted(set(task1_f1.keys()) & set(task2_f1.keys()))
print("共同类别数量：", len(common_classes))  # 必须是 60


# ===============================
# 构建对齐的 F1-score 向量
# ===============================
task1_vec = np.array([task1_f1[c] for c in common_classes])
task2_vec = np.array([task2_f1[c] for c in common_classes])

delta_f1 = task1_vec - task2_vec


# ===============================
# 图 1：F1 差值曲线
# ===============================
plt.figure(figsize=(10,5))

# 背景红色（ΔF1 > 0）
plt.axhspan(0, max(delta_f1)+0.05, facecolor='lightcoral', alpha=0.3)

# 背景绿色（ΔF1 < 0）
plt.axhspan(min(delta_f1)-0.05, 0, facecolor='lightgreen', alpha=0.3)

plt.plot(common_classes, delta_f1, marker="o", color="#0D7E9C", linewidth=2)
plt.axhline(0, color="red", linestyle="--")

plt.title("F1-score Difference Curve (Task1 - Task2)", fontsize=16)
plt.xlabel("Class Index")
plt.ylabel("ΔF1")
plt.grid(True, linestyle="--", alpha=0.4)

plt.savefig("f1_difference_curve_redgreen.png", dpi=300)
plt.show()
