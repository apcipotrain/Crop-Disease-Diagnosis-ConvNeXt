# utils_logger.py
import csv

class MetricLogger:
    """
    保存训练过程的 loss, acc, val_loss, val_acc
    最终生成 CSV 文件用于画曲线
    """
    def __init__(self, save_path="task2_metrics.csv"):
        self.save_path = save_path
        self.data = []

    def add(self, epoch, train_loss, train_acc, val_loss, val_acc):
        self.data.append([epoch, train_loss, train_acc, val_loss, val_acc])

    def save(self):
        with open(self.save_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
            writer.writerows(self.data)
        print(f"📁 已保存训练日志到：{self.save_path}")
