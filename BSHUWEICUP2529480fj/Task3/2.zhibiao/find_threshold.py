# ===============================
# find_threshold.py
# 计算 General 类预测结果的中位数
# ===============================

import pandas as pd
import numpy as np

df = pd.read_csv("pred_scores.csv")

# General 的标签 = 0.5
general_df = df[df["true_label"] == 0.5]

# 获取预测值
scores = general_df["pred_score"].values

# 中位数阈值
median_threshold = float(np.median(scores))

print("自动推荐的 Mild/Moderate 分界阈值：", median_threshold)
