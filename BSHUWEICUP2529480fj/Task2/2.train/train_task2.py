# train_task2.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import transforms

from dataset import DiseaseDataset
from model_student import build_student_model
from model_teacher import load_teacher_model
from distill_loss import distillation_loss
from utils_logger import MetricLogger
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


# ================================
# ① 配置路径
# ================================
TRAIN_ROOT = r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_trainingset\images"

VAL_ROOT = r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_validationset\images"

FEWSHOT_LIST = r"C:\Users\lenovo\Desktop\题目\pythonProject1\fewshot_train_list.txt"

VAL_LIST = r"C:\Users\lenovo\Desktop\题目\pythonProject1\val_list_generated.txt"

TEACHER_PATH = r"C:\Users\lenovo\Desktop\题目\pythonProject1\best_model_quick_test.pth"

# ================================
# ② 数据增强
# ================================
train_tf = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# ================================
# ③ 加载数据
# ================================
train_set = DiseaseDataset(TRAIN_ROOT, FEWSHOT_LIST, train_tf)
val_set   = DiseaseDataset(VAL_ROOT, VAL_LIST, val_tf)

train_loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=4)
val_loader   = DataLoader(val_set, batch_size=32, shuffle=False, num_workers=4)


# ================================
# ④ 初始化模型
# ================================
device = "cuda" if torch.cuda.is_available() else "cpu"

student  = build_student_model().to(device)
teacher  = load_teacher_model(TEACHER_PATH).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(student.parameters(), lr=3e-4)

logger = MetricLogger()


# ================================
# ⑤ 训练阶段一（冻结骨干）
# ================================
def freeze_backbone():
    for name, param in student.named_parameters():
        if not name.startswith("fc"):
            param.requires_grad = False

def unfreeze_high_layers():
    """
    解冻 layer3 和 layer4（高级语义特征）
    """
    for name, param in student.named_parameters():
        if any(x in name for x in ["layer3", "layer4", "fc"]):
            param.requires_grad = True


# ================================
# ⑥ 训练函数（通用）
# ================================
def train_one_epoch(epoch, total_epochs):
    student.train()

    running_loss = 0
    correct, total = 0, 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{total_epochs}")

    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()

        s_logits = student(imgs)
        with torch.no_grad():
            t_logits = teacher(imgs)

        loss = distillation_loss(s_logits, t_logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        _, preds = s_logits.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()

        pbar.set_postfix(loss=loss.item(), acc=correct/total)

    return running_loss / len(train_set), correct / total


def validate():
    student.eval()
    running_loss = 0
    correct, total = 0, 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            logits = student(imgs)
            loss = criterion(logits, labels)

            running_loss += loss.item() * imgs.size(0)
            _, preds = logits.max(1)

            total += labels.size(0)
            correct += preds.eq(labels).sum().item()

    return running_loss / len(val_set), correct / total


# ================================
# ⑦ 主训练流程
# ================================
def train_task2():
    best_acc = 0

    print("\n======= 🌱 阶段一：冻结 backbone 训练 FC =======")
    freeze_backbone()

    for epoch in range(1, 21):
        train_loss, train_acc = train_one_epoch(epoch, 20)
        val_loss, val_acc = validate()

        logger.add(epoch, train_loss, train_acc, val_loss, val_acc)

        print(f"Epoch {epoch}  | TrainAcc={train_acc:.4f}  ValAcc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(student.state_dict(), "student_best.pth")
            print("🔥 保存新的最优模型：student_best.pth")


    print("\n======= 🌿 阶段二：解冻 layer3、layer4 进行微调 =======")
    unfreeze_high_layers()

    for epoch in range(21, 56):
        train_loss, train_acc = train_one_epoch(epoch, 55)
        val_loss, val_acc = validate()

        logger.add(epoch, train_loss, train_acc, val_loss, val_acc)

        print(f"Epoch {epoch}  | TrainAcc={train_acc:.4f}  ValAcc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(student.state_dict(), "student_best.pth")
            print("🔥 保存新的最优模型：student_best.pth")

    logger.save()


if __name__ == "__main__":
    train_task2()

"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import transforms
import pandas as pd
import os

from dataset import DiseaseDataset
from model_student import build_student_model
from model_teacher import load_teacher_model
from distill_loss import distillation_loss
from utils_logger import MetricLogger

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


# ================================
# ① 配置路径（完全沿用你的原版）
# ================================
TRAIN_ROOT = r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_trainingset\images"
VAL_ROOT   = r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_validationset\images"

FEWSHOT_LIST = r"C:\Users\lenovo\Desktop\题目\pythonProject1\fewshot_train_list.txt"
VAL_LIST     = r"C:\Users\lenovo\Desktop\题目\pythonProject1\val_list_generated.txt"

TEACHER_PATH = r"C:\Users\lenovo\Desktop\题目\pythonProject1\best_model_quick_test.pth"



# ================================
# ② 数据增强
# ================================
train_tf = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# ================================
# ③ 数据加载
# ================================
train_set = DiseaseDataset(TRAIN_ROOT, FEWSHOT_LIST, train_tf)
val_set   = DiseaseDataset(VAL_ROOT, VAL_LIST, val_tf)

train_loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=4)
val_loader   = DataLoader(val_set, batch_size=32, shuffle=False, num_workers=4)


# ================================
# ④ 加载模型（只加载一次）
# ================================
device = "cuda" if torch.cuda.is_available() else "cpu"

student = build_student_model().to(device)
teacher = load_teacher_model(TEACHER_PATH).to(device)

print("🔄 加载 student_best.pth 作为继续训练起点...")
student.load_state_dict(torch.load("student_best.pth", map_location=device))

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(student.parameters(), lr=1e-4)  # 微调时减小lr

logger = MetricLogger()


# ================================
# ⑤ 读取历史日志
# ================================
if os.path.exists("task2_metrics.csv"):
    old = pd.read_csv("task2_metrics.csv")
    if len(old) > 0:
        last_epoch = int(old["epoch"].max())
        best_acc = float(old["val_acc"].max())
        print(f"📘 已找到历史日志：最后 epoch = {last_epoch}, best_acc={best_acc:.4f}")
    else:
        last_epoch, best_acc = 0, 0
else:
    last_epoch, best_acc = 0, 0



# ================================
# ⑥ 训练函数
# ================================
def train_one_epoch(epoch, total_epochs):
    student.train()

    running_loss = 0
    correct, total = 0, 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{total_epochs}")

    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()

        s_logits = student(imgs)
        with torch.no_grad():
            t_logits = teacher(imgs)

        loss = distillation_loss(s_logits, t_logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        _, preds = s_logits.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()

        pbar.set_postfix(loss=loss.item(), acc=correct / total)

    return running_loss / len(train_set), correct / total


def validate():
    student.eval()
    running_loss = 0
    correct, total = 0, 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            logits = student(imgs)
            loss = criterion(logits, labels)

            running_loss += loss.item() * imgs.size(0)
            _, preds = logits.max(1)
            total += labels.size(0)
            correct += preds.eq(labels).sum().item()

    return running_loss / len(val_set), correct / total



# ================================
# ⑦ 从 epoch=last_epoch+1 开始继续训练
# ================================
def continue_training(extra_epochs=15):
    global best_acc

    start = last_epoch + 1
    end = last_epoch + extra_epochs

    print(f"\n======= 🚀 从 Epoch {start} 继续训练到 Epoch {end} =======")

    for epoch in range(start, end + 1):

        train_loss, train_acc = train_one_epoch(epoch, end)
        val_loss, val_acc = validate()

        logger.add(epoch, train_loss, train_acc, val_loss, val_acc)

        print(f"Epoch {epoch} | TrainAcc={train_acc:.4f}  ValAcc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(student.state_dict(), "student_best.pth")
            print(f"🔥 保存新的最优模型 student_best.pth (ValAcc={best_acc:.4f})")

    logger.save()



# ================================
# ⑧ 入口
# ================================
if __name__ == "__main__":
    continue_training(extra_epochs=15)

"""