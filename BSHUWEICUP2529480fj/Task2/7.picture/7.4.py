import matplotlib.pyplot as plt
import numpy as np

# =============================
# 原始数据
# =============================

labels = [ "Weighted Avg F1", "Macro Avg F1", "Accuracy","Samples","Epoch"]
task1_values = np.array([0.8313,0.7602,0.8345,32768,20])
task2_values = np.array([0.6572,0.5808,0.6576, 592, 70])

# 你的指定比例尺
scales = np.array([2, 2, 2, 40000, 100])

# =============================
# 数据归一化到 [-1, 1]
# =============================
task1_norm = -(task1_values / scales)
task2_norm = +(task2_values / scales)

y = np.arange(len(labels))

# 行配色
colors = ["#708D8F", "#798768", "#C78B47", "#D1AE45", "#BC664C"]

# =============================
# 绘图（优化）
# =============================
plt.figure(figsize=(12, 6))   # 更宽更扁

bar_height = 0.5              # 更细的条形

for i in range(len(labels)):
    plt.barh(y[i], task1_norm[i], height=bar_height,
             color=colors[i], edgecolor="black")
    plt.barh(y[i], task2_norm[i], height=bar_height,
             color=colors[i], edgecolor="black")

# 分割线（中心轴）
plt.axvline(0, color="black", linewidth=1)

# 坐标标签
plt.yticks(y, labels, fontsize=12)

# 取消 X 刻度
plt.xticks([])

plt.title("Task1 vs Task2 Comparison (Diverging Bar Chart)", fontsize=15)

# 数值标注（靠两端）
for i in range(len(labels)):
    plt.text(task1_norm[i] - 0.02, y[i],
             f"{task1_values[i]}",
             va='center', ha='right', fontsize=10)

    plt.text(task2_norm[i] + 0.02, y[i],
             f"{task2_values[i]}",
             va='center', ha='left', fontsize=10)

# 左边留更大空间
plt.subplots_adjust(left=0.4)

plt.tight_layout()
plt.savefig("task1_task2_diverging_bar.png", dpi=300)
plt.show()
