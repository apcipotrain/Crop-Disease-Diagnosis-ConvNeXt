import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Microsoft YaHei' # 或 'SimHei'
# 读取你的记录文件
df = pd.read_csv("task2_metrics.csv")

# 提取四条曲线
epochs = df["epoch"]
train_loss = df["train_loss"]
train_acc = df["train_acc"]
val_loss = df["val_loss"]
val_acc = df["val_acc"]

# ==========================
# 图 1：Loss 曲线
# ==========================
plt.figure(figsize=(10,6))
plt.plot(epochs, train_loss, label="Train Loss", marker="o")
plt.plot(epochs, val_loss, label="Val Loss", marker="o")

plt.title("Task2 训练与验证 Loss 曲线")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()
plt.savefig("task2_loss_curve.png", dpi=300)
plt.show()


# ==========================
# 图 2：Accuracy 曲线
# ==========================
plt.figure(figsize=(10,6))
plt.plot(epochs, train_acc, label="Train Accuracy", marker="o", color="#708D8F")
plt.plot(epochs, val_acc, label="Val Accuracy", marker="o", color="#B18B62")

plt.title("Task2 训练与验证 Accuracy 曲线")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(True)
plt.legend()
plt.savefig("task2_accuracy_curve.png", dpi=300)
plt.show()
