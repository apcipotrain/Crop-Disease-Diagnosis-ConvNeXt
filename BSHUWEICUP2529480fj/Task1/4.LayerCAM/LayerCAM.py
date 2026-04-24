import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
import os
import random
from tqdm import tqdm
import timm

# ==========================
# 路径配置
# ==========================
model_path = r"C:\Users\lenovo\Desktop\题目\pythonProject1\best_model_quick_test.pth"

val_root = r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_validationset\images"
val_list = r"E:\A我的文件\竞赛\数模\2025年第十一届数维杯大学生数学建模挑战赛（秋季赛）赛题\2025_“ShuWei Cup”B_Problem\AgriculturalDisease_validationset\ttest_list.txt"

save_dir = "layercam_results"
os.makedirs(save_dir, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================
# 加载 ConvNeXt 模型
# ==========================
model = timm.create_model("convnext_tiny", pretrained=False, num_classes=61)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# ==========================
# 图像预处理
# ==========================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ==========================
# LayerCAM 钩子
# ==========================
activations = {}
gradients = {}

target_layer_name = "stages.3.blocks.2"   # ConvNeXt 最后一组 block 之一（稳定有效）
layer = dict(model.named_modules())[target_layer_name]

def forward_hook(module, inp, out):
    activations["value"] = out

def backward_hook(module, grad_in, grad_out):
    gradients["value"] = grad_out[0]

layer.register_forward_hook(forward_hook)
layer.register_full_backward_hook(backward_hook)

# ==========================
# LayerCAM 核心函数
# ==========================
def generate_layercam(img_path, save_prefix):
    img = Image.open(img_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    # forward
    out = model(tensor)
    pred = out.argmax()

    # backward
    model.zero_grad()
    out[0, pred].backward()

    A = activations["value"]          # [1, C, H, W]
    dA = gradients["value"]           # [1, C, H, W]

    A = A[0]
    dA = dA[0]

    # ---- LayerCAM: 正梯度 + 激活 ----
    positive_grad = F.relu(dA)
    weights = positive_grad * A       # 元素乘

    cam = weights.sum(dim=0)
    cam = F.relu(cam)

    cam = cam.detach().cpu().numpy()
    cam -= cam.min()
    cam /= cam.max() + 1e-8

    cam = cv2.resize(np.uint8(cam * 255), (224,224))
    heatmap = cv2.applyColorMap(cam, cv2.COLORMAP_JET)

    # 保存图像
    img_resized = img.resize((224,224))
    img_cv = cv2.cvtColor(np.array(img_resized), cv2.COLOR_RGB2BGR)

    cv2.imwrite(save_prefix + "_heatmap.jpg", heatmap)
    cv2.imwrite(save_prefix + "_original.jpg", img_cv)

    overlay = heatmap * 0.45 + img_cv * 0.55
    cv2.imwrite(save_prefix + "_overlay.jpg", overlay)

# ==========================
# 获取验证集预测结果
# ==========================
lines = open(val_list).readlines()

all_preds, all_labels, all_paths = [], [], []

print("\n🔍 计算验证集预测...\n")
for line in tqdm(lines):
    img_name, label = line.strip().split()
    label = int(label)

    path = os.path.join(val_root, os.path.basename(img_name))
    img_tensor = transform(Image.open(path).convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(img_tensor).argmax().item()

    all_preds.append(pred)
    all_labels.append(label)
    all_paths.append(path)

# 划分正确/错误样本
correct = [(p,l) for p,l in zip(all_paths, all_labels) if all_preds[all_paths.index(p)] == l]
wrong   = [(p,l,all_preds[all_paths.index(p)]) for p,l in zip(all_paths, all_labels) if all_preds[all_paths.index(p)] != l]

correct_sel = random.sample(correct, 10)
wrong_sel   = random.sample(wrong, 10)

print("\n🔥 生成 LayerCAM 图...\n")

# 正确样本
for idx, (path, label) in enumerate(correct_sel):
    generate_layercam(path, os.path.join(save_dir, f"correct_{idx}_label{label}"))

# 错误样本
for idx, (path, true_label, pred_label) in enumerate(wrong_sel):
    generate_layercam(path, os.path.join(save_dir, f"wrong_{idx}_true{true_label}_pred{pred_label}"))

print("\n🎉 LayerCAM 已生成！查看 layercam_results 文件夹。\n")
