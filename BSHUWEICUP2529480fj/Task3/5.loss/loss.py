import matplotlib.pyplot as plt

# ============================================
# 训练日志数据（从你的输出中提取好的）
# ============================================
epochs = list(range(1, 16))

train_loss = [
    0.0493, 0.0324, 0.0285, 0.0267, 0.0254,
    0.0237, 0.0229, 0.0220, 0.0213, 0.0202,
    0.0196, 0.0190, 0.0184, 0.0175, 0.0168
]

valid_loss = [
    0.0364, 0.0315, 0.0313, 0.0303, 0.0308,
    0.0280, 0.0285, 0.0310, 0.0267, 0.0256,
    0.0262, 0.0264, 0.0296, 0.0272, 0.0262
]

# ============================================
# 绘图
# ============================================
plt.figure(figsize=(8,5))

plt.plot(epochs, train_loss, marker="o", linewidth=2, label="Train Loss")
plt.plot(epochs, valid_loss, marker="s", linewidth=2, label="Validation Loss")

# 标记最低点
min_val = min(valid_loss)
min_epoch = valid_loss.index(min_val) + 1

plt.scatter(min_epoch, min_val, color="red", s=60, zorder=10)
plt.text(min_epoch, min_val + 0.001,
         f"Min Valid Loss = {min_val:.4f}\n(Epoch {min_epoch})",
         color="red")

plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Loss", fontsize=12)
plt.title("Training and Validation Loss Curve for Task 3 Severity Regression", fontsize=14)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

# 保存论文版高清图
plt.savefig("task3_loss_curve.png", dpi=300)

plt.show()
