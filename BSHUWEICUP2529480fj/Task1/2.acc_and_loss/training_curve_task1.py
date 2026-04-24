import pandas as pd
import matplotlib.pyplot as plt

# ==== 读取你的 excel ====
df = pd.read_excel(r"C:\Users\lenovo\Desktop\题目\pythonProject1\训练曲线.xlsx")

epochs = df['epoch']
train_acc = df['acc']
val_acc = df['val_acc']
train_loss = df['loss']

# ==== 绘图 ====
plt.figure(figsize=(10,6))

# train_acc（橙色）
plt.plot(epochs, train_acc, color='orange', linewidth=2.2, label='Train Accuracy')

# val_acc（红色）
plt.plot(epochs, val_acc, color='red', linewidth=2.2, label='Validation Accuracy')

# train_loss（紫色）
plt.plot(epochs, train_loss, color='purple', linewidth=2.2, label='Train Loss')

# 细节优化
plt.title("Training Curve of Task 1", fontsize=16)
plt.xlabel("Epoch", fontsize=13)
plt.ylabel("Value", fontsize=13)
plt.grid(True, linestyle='--', alpha=0.5)

plt.legend(fontsize=12)
plt.tight_layout()

# ==== 保存图像 ====
plt.savefig("training_curve_task1.png", dpi=300)

plt.show()
