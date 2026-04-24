import torch
import torch.nn.functional as F
import timm
import numpy as np
import cv2
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
import pandas as pd
import random
import os

# =========================================================
# 加载模型
# =========================================================
model = timm.create_model("convnext_tiny", pretrained=False, num_classes=1)
model.load_state_dict(torch.load("severity_regression_best.pth", map_location="cpu"))
model.cuda()
model.eval()

# ConvNeXt 四个 Stage
target_layers = [
    model.stages[0],  # Stage 1
    model.stages[1],  # Stage 2
    model.stages[2],  # Stage 3
    model.stages[3],  # Stage 4
]

# =========================================================
# 注册 Hook（保存 activations & gradients）
# =========================================================
activations = {}
grads = {}

def save_activation(name):
    def hook(module, input, output):
        activations[name] = output.detach()
    return hook

def save_gradient(name):
    def hook(module, grad_input, grad_output):
        grads[name] = grad_output[0].detach()
    return hook

for i, layer in enumerate(target_layers):
    layer.register_forward_hook(save_activation(f"stage{i}"))
    layer.register_backward_hook(save_gradient(f"stage{i}"))

# =========================================================
# Transform
# =========================================================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# =========================================================
# 生成 LayerCAM
# =========================================================
def generate_layercam(activation, gradient):
    """
    LayerCAM: ReLU(gradient * activation)
    """
    grad = gradient.mean(dim=(2,3), keepdim=True)   # GAP over spatial dims
    cam = F.relu(activation * grad)                 # Element-wise
    cam = cam.sum(dim=1).squeeze().cpu().numpy()   # sum channels
    cam = np.maximum(cam, 0)

    cam -= cam.min()
    cam /= (cam.max() + 1e-6)
    return cam

def overlay_heatmap(img, cam):
    cam = cv2.resize(cam, (img.shape[1], img.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = 0.45 * heatmap + 0.55 * img
    return np.uint8(overlay)

# =========================================================
# 处理单张图片
# =========================================================
def run_layercam(image_path):
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).cuda()

    # 前向
    pred = model(img_tensor)
    loss = pred[0]     # 对回归值求梯度即可
    model.zero_grad()
    loss.backward()

    img_np = np.array(img)

    cam_results = {}

    # 针对每个 Stage 生成 CAM
    for i in range(4):
        act = activations[f"stage{i}"]
        grad = grads[f"stage{i}"]

        cam = generate_layercam(act, grad)
        overlay = overlay_heatmap(img_np, cam)
        cam_results[f"stage{i}"] = overlay

    return cam_results

# =========================================================
# 选择图像生成 LayerCAM（每类 2 张）
# =========================================================
df = pd.read_csv("predicted_results_task3.csv")

output_dir = "layercam_results"
os.makedirs(output_dir, exist_ok=True)

# 四类分别抽样 2 张
for cls in [0,1,2,3]:
    sample_df = df[df["true_class"] == cls].sample(2, random_state=42)

    for idx, row in sample_df.iterrows():
        img_path = row["image_path"]
        pred_score = row["pred_score"]

        cams = run_layercam(img_path)

        # 保存四个 stage 的 CAM
        for i in range(4):
            save_path = os.path.join(
                output_dir,
                f"class{cls}_score{pred_score:.2f}_stage{i}.png"
            )
            cv2.imwrite(save_path, cams[f"stage{i}"])

print("LayerCAM (4 stages) 完成！结果已保存到 layercam_results/")
