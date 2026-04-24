import os
import random
from collections import defaultdict

# === 配置路径 ===
train_list_path = r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_trainingset\train_list.txt"
output_fewshot_list = r"./fewshot_train_list.txt"

MAX_PER_CLASS = 10  # 每类最多抽取10张

# 读取 train_list
with open(train_list_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

# class_to_items: {类别id: [(图片路径, 类别id), ...]}
class_to_items = defaultdict(list)

for line in lines:
    path, label = line.strip().split()
    label = int(label)
    class_to_items[label].append((path, label))

print("原始类别数量 =", len(class_to_items))

# === 抽样 ===
fewshot_items = []

for cls in range(61):  # 类别 0~60
    items = class_to_items.get(cls, [])
    count = len(items)

    if count == 0:
        print(f"[警告] 类别 {cls} 在训练集中没有样本！")
        continue

    # 若少于10张 -> 全部保留
    if count <= MAX_PER_CLASS:
        selected = items
    else:
        selected = random.sample(items, MAX_PER_CLASS)

    fewshot_items.extend(selected)
    print(f"类别 {cls}: 原始 {count} 张 -> 取样 {len(selected)} 张")

print("\nTask2 训练集总数 =", len(fewshot_items))

# === 写入输出文件 ===
with open(output_fewshot_list, "w", encoding="utf-8") as f:
    for path, label in fewshot_items:
        f.write(f"{path} {label}\n")

print(f"\n已生成 Task2 训练文件: {output_fewshot_list}")
