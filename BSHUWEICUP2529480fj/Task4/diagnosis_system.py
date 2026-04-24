import os
import argparse
import json
from datetime import datetime

import torch
import timm
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms
from docx import Document
from docx.shared import Inches

# ===============================================================
# 配置区域（模型路径 & 阈值）
# ===============================================================

TASK1_MODEL = "best_model_quick_test.pth"
TASK3_MODEL = "severity_regression_best.pth"
ID2NAME_JSON = "id2name.json"

TH1 = 0.25
TH2 = 0.63
TH3 = 0.75

# ===============================================================
# 加载英文映射
# ===============================================================
with open(ID2NAME_JSON, "r", encoding="utf-8") as f:
    ID2NAME = json.load(f)

# ===============================================================
# 图像预处理
# ===============================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

device = "cuda" if torch.cuda.is_available() else "cpu"

# ===============================================================
# 加载 Task1 分类模型
# ===============================================================
task1_model = timm.create_model("convnext_tiny", pretrained=False, num_classes=61)
task1_model.load_state_dict(torch.load(TASK1_MODEL, map_location="cpu"))
task1_model.to(device).eval()

# ===============================================================
# 加载 Task3 回归模型
# ===============================================================
task3_model = timm.create_model("convnext_tiny", pretrained=False, num_classes=1)
task3_model.load_state_dict(torch.load(TASK3_MODEL, map_location="cpu"))
task3_model.to(device).eval()

# ===============================================================
# 严重度评级
# ===============================================================
def severity_label(score):
    if score < TH1:
        return "Healthy"
    elif score < TH2:
        return "Mild"
    elif score < TH3:
        return "Moderate"
    else:
        return "Severe"

# ===============================================================
# LayerCAM：生成4张（stage0~stage3）
# ===============================================================
def generate_layercam_stages(img_path, save_prefix):
    img = Image.open(img_path).convert("RGB")
    img_np = np.array(img)

    x = transform(img).unsqueeze(0).to(device)
    x.requires_grad = True

    cam_paths = []

    for stage_id in range(4):
        layer = task3_model.stages[stage_id]

        activations = {}
        gradients = {}

        def forward_hook(m, inp, out):
            activations["feat"] = out

        def backward_hook(m, grad_in, grad_out):
            gradients["feat"] = grad_out[0]

        h1 = layer.register_forward_hook(forward_hook)
        h2 = layer.register_backward_hook(backward_hook)

        pred = task3_model(x)
        pred.backward(retain_graph=True)

        feat = activations["feat"].squeeze(0)
        grad = gradients["feat"].squeeze(0)

        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = (weights * feat).sum(0).cpu().detach().numpy()
        cam = np.maximum(cam, 0)
        cam = cam / (cam.max() + 1e-8)

        cam = cv2.resize(cam, (img_np.shape[1], img_np.shape[0]))
        heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        out = (0.5 * heatmap + 0.5 * img_np).astype(np.uint8)

        cam_path = f"{save_prefix}_stage{stage_id}.jpg"
        cv2.imwrite(cam_path, out)
        cam_paths.append(cam_path)

        h1.remove()
        h2.remove()

    return cam_paths

# ===============================================================
# 核心诊断流程
# ===============================================================
def diagnose(img_path):

    base = os.path.splitext(os.path.basename(img_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    # 新建独立结果目录
    result_dir = f"result_{base}"
    os.makedirs(result_dir, exist_ok=True)

    # 文件路径在独立目录下生成
    txt_path = f"{result_dir}/report_{timestamp}.txt"
    docx_path = f"{result_dir}/report_{timestamp}.docx"
    cam_prefix = f"{result_dir}/{base}"

    # ------------------------
    # 读取图像
    # ------------------------
    img = Image.open(img_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    # ------------------------
    # Task1: 分类
    # ------------------------
    logits = task1_model(x)
    probs = torch.softmax(logits, dim=1)
    cls_id = probs.argmax().item()
    cls_conf = float(probs[0, cls_id])
    disease_name = ID2NAME[str(cls_id)]

    # 提取作物名称（Disease Type 的第一个词）
    crop_type = disease_name.split()[0]

    # ------------------------
    # Task3: 严重度
    # ------------------------
    sev_score = float(task3_model(x).item())
    sev_label = severity_label(sev_score)

    # ------------------------
    # 可解释性：4 个 Stage CAM
    # ------------------------
    cam_paths = generate_layercam_stages(img_path, cam_prefix)

    # ------------------------
    # TXT 报告
    # ------------------------
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Diagnosis Report\n")
        f.write("--------------------\n")
        f.write(f"Crop Type: {crop_type}\n")
        f.write(f"Disease Type: {disease_name}\n")
        f.write(f"Severity Score: {sev_score:.3f}\n")
        f.write(f"Severity Level: {sev_label}\n")
        f.write(f"Confidence: {cls_conf*100:.2f}%\n\n")
        f.write("Conclusion\n")
        f.write(f"The leaf exhibits visual symptoms consistent with {sev_label} disease severity.\n\n")
        f.write("LayerCAM Interpretation:\n")
        for p in cam_paths:
            f.write(f"{p}\n")

    # ------------------------
    # Word 报告
    # ------------------------
    doc = Document()
    doc.add_heading("Diagnosis Report", level=1)
    doc.add_paragraph(f"Crop Type: {crop_type}")
    doc.add_paragraph(f"Disease Type: {disease_name}")
    doc.add_paragraph(f"Severity Score: {sev_score:.3f}")
    doc.add_paragraph(f"Severity Level: {sev_label}")
    doc.add_paragraph(f"Confidence: {cls_conf*100:.2f}%")

    doc.add_heading("Conclusion", level=2)
    doc.add_paragraph(
        f"The leaf exhibits visual symptoms consistent with {sev_label} disease severity."
    )

    doc.add_heading("LayerCAM Interpretation:", level=2)
    for p in cam_paths:
        doc.add_picture(p, width=Inches(5.0))

    doc.save(docx_path)

    print("TXT saved:", txt_path)
    print("DOCX saved:", docx_path)
    print("Saved CAMs:", cam_paths)

    return txt_path, docx_path, cam_paths

# ===============================================================
# CLI
# ===============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img", type=str, required=True, help="Image path")
    args = parser.parse_args()
    diagnose(args.img)
