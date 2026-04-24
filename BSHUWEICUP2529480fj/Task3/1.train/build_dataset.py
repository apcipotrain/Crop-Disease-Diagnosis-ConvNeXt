# ===============================
# 1_build_dataset.py
# ===============================

import os
import re

# 用户提供的最新分类表
healthy_ids = [0, 6, 9, 17, 24, 27, 30, 33, 38, 41]
mild_ids = [
    1,4,7,10,12,14,18,20,22,
    25,28,31,34,36,39,42,44,46,48,50,52,54,56,58
]
severe_ids = [
    2,3,5,8,11,13,15,16,19,21,23,
    26,29,32,35,37,40,43,45,47,49,51,53,55,57,59,60
]

# 对应的序回归分数
severity_map = {}

for i in healthy_ids:
    severity_map[i] = 0.0
for i in mild_ids:
    severity_map[i] = 0.5
for i in severe_ids:
    severity_map[i] = 1.0

# === 提取类别号 ===
def extract_label_from_name(filename):
    name = os.path.splitext(filename)[0]
    match = re.match(r"(\d+)[-_]", name)
    if match:
        return int(match.group(1))
    return None

# === 生成 list 文件 ===
def build_list(image_root, save_path):
    files = os.listdir(image_root)
    with open(save_path, "w") as f:
        for name in files:
            label = extract_label_from_name(name)
            if label is None:
                continue
            if label not in severity_map:
                continue
            score = severity_map[label]
            full_path = os.path.join(image_root, name)
            f.write(f"{full_path} {score}\n")
    print(f"[OK] Saved list: {save_path}")

# === 用户路径 ===
train_root = r"E:\A我的文件\竞赛\数模\AgriculturalDisease_trainingset\images"
valid_root = r"E:\A我的文件\竞赛\数模\AgriculturalDisease_validationset\images"

build_list(train_root, "train_severity_list.txt")
build_list(valid_root, "valid_severity_list.txt")
