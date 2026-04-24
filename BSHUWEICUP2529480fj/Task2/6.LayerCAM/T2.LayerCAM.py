import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
import os
import random
from tqdm import tqdm

from model_student import build_student_model

# ======================================================
# 1) 你新的验证集路径（确保 OpenCV 100% 可读）
# ======================================================
VAL_ROOT = r"E:\A我的文件\竞赛\数模\AgriculturalDisease_validationset"
VAL_LIST = r"C:\Users\lenovo\Desktop\题目\pythonProject1\val_list_generated.txt"

MODEL_PATH = r"C:\Users\lenovo\Desktop\题目\pythonProject1\student_best.pth"

SAVE_DIR = "T2_layercam_results"
os.makedirs(SAVE_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ======================================================
# 2) 加载 Student（ResNet18）
# ======================================================
model = build_student_model().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# ======================================================
# 3) 图像预处理
# ======================================================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ======================================================
# 4) LayerCAM 钩子（ResNet18 → layer4[-1]）
# ======================================================
activations = {}
gradients = {}

target_layer = model.layer4[-1]

def forward_hook(module, inp, out):
    activations["value"] = out

def backward_hook(module, grad_in, grad_out):
    gradients["value"] = grad_out[0]

target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

# ======================================================
# 5) LayerCAM 核心函数
# ======================================================
def generate_layercam(img_path, save_prefix):

    # ---- Debug 输出实际路径（你真想看的：）
    print(">>> 正在加载：", img_path)
    assert os.path.exists(img_path), f"路径不存在：{img_path}"

    img_pil = Image.open(img_path).convert("RGB")
    tensor = transform(img_pil).unsqueeze(0).to(device)

    # forward
    out = model(tensor)
    pred = out.argmax()

    # backward
    model.zero_grad()
    out[0, pred].backward()

    # feature map + gradient
    A = activations["value"][0]     # [C,H,W]
    dA = gradients["value"][0]      # [C,H,W]

    cam = F.relu(dA * A).sum(dim=0).detach().cpu().numpy()
    cam -= cam.min()
    cam /= cam.max() + 1e-8

    cam = np.uint8(cam * 255)
    cam = cv2.resize(cam, (224,224))

    heatmap = cv2.applyColorMap(cam, cv2.COLORMAP_JET)

    # overlay
    img_cv = cv2.cvtColor(np.array(img_pil.resize((224,224))), cv2.COLOR_RGB2BGR)
    overlay = (0.45 * heatmap + 0.55 * img_cv).astype(np.uint8)

    # 保存
    cv2.imwrite(save_prefix + "_heatmap.jpg", heatmap)
    cv2.imwrite(save_prefix + "_overlay.jpg", overlay)

# ======================================================
# 6) 读取预测结果 npy 文件
# ======================================================
labels = np.load("task2_labels.npy")
preds  = np.load("task2_preds.npy")

val_lines = open(VAL_LIST).read().splitlines()

all_paths = []
for line in val_lines:
    img_rel, _ = line.split()
    full_path = os.path.join(VAL_ROOT, img_rel)
    all_paths.append(full_path)

# 正确/错误案例
correct_idx = np.where(labels == preds)[0][:2]
wrong_idx   = np.where(labels != preds)[0][:2]

# ======================================================
# 7) 生成 LayerCAM 图片
# ======================================================
for i, idx in enumerate(correct_idx):
    generate_layercam(all_paths[idx], f"{SAVE_DIR}/correct_{i}")

for i, idx in enumerate(wrong_idx):
    generate_layercam(all_paths[idx], f"{SAVE_DIR}/wrong_{i}")

print("\n🎉 可解释性 LayerCAM 图已保存到 T2_layercam_results 文件夹\n")
