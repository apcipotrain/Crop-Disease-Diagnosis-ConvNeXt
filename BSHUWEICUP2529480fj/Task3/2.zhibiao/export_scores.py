# ===============================
# export_scores.py
# 导出所有验证集的真实严重度 + 模型预测值
# ===============================

import torch
import csv
import timm
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import SeverityDataset

# 加载模型
model = timm.create_model("convnext_tiny", pretrained=False, num_classes=1)
model.load_state_dict(torch.load("severity_regression_best.pth", map_location="cpu"))
model = model.cuda()
model.eval()

# Transform
val_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# Dataset
valid_set = SeverityDataset("valid_severity_list.txt", transform=val_tf)
valid_loader = DataLoader(valid_set, batch_size=1, shuffle=False, num_workers=0)

# 导出 CSV
with open("pred_scores.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["true_label", "pred_score", "image_path"])

    with torch.no_grad():
        for img, score in valid_loader:
            img = img.cuda()
            pred = model(img).item()
            writer.writerow([score.item(), pred, ""])
