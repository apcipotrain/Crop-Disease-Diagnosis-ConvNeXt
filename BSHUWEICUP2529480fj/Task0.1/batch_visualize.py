import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import timm
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as transforms


# ===============================
# 1. 模型构建
# ===============================
def build_model(num_classes=2):
    model = timm.create_model("efficientnet_b0", pretrained=False)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


# ===============================
# 2. transform
# ===============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# ===============================
# 3. Grad-CAM
# ===============================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self.forward_hook)
        target_layer.register_full_backward_hook(self.backward_hook)

    def forward_hook(self, module, input, output):
        self.activations = output

    def backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_cam(self, input_tensor, class_idx=None):
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        output[:, class_idx].backward()

        gradients = self.gradients[0]
        activations = self.activations[0]

        weights = gradients.mean(dim=[1, 2])
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32).to(activations.device)

        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = cam.detach().cpu().numpy()
        cam = np.maximum(cam, 0)
        cam = cam / cam.max()

        return cam


# ===============================
# 4. 可视化 Grad-CAM
# ===============================
def show_grad_cam(img, cam, save_path):
    img = np.array(img.resize((224, 224)))
    cam = cv2.resize(cam, (224, 224))

    heatmap = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    result = (heatmap * 0.4 + img * 0.6).astype(np.uint8)

    plt.figure(figsize=(6, 4))
    plt.imshow(result)
    plt.axis("off")
    plt.title("Grad-CAM")

    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


# ===============================
# 5. 特征图可视化
# ===============================
def save_feature_maps(model, img_tensor, save_dir):
    first_conv = dict(model.named_modules())['conv_stem']

    with torch.no_grad():
        fmap = first_conv(img_tensor).squeeze(0).cpu()

    plt.figure(figsize=(12, 8))
    for i in range(8):
        plt.subplot(2, 4, i + 1)
        plt.imshow(fmap[i], cmap="gray")
        plt.title(f"Channel {i}")
        plt.axis("off")

    plt.savefig(os.path.join(save_dir, "feature_maps.jpg"), bbox_inches="tight")
    plt.close()


# ===============================
# 6. 主流程：批量处理 test 文件
# ===============================
def run_batch(model_path, test_folder):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    test_files = [f for f in os.listdir(test_folder)
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    preds = []
    labels = []

    for file in test_files:
        img_path = os.path.join(test_folder, file)
        img = Image.open(img_path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)

        # ---- 预测 ----
        with torch.no_grad():
            out = model(img_tensor)
            prob = F.softmax(out, dim=1)[0]

        preds.append(prob.cpu().numpy())
        labels.append(file)

        # ---- Grad-CAM ----
        target_layer = dict(model.named_modules())["blocks.6"]
        cam_gen = GradCAM(model, target_layer)
        cam = cam_gen.generate_cam(img_tensor)

        save_cam_path = os.path.join(test_folder, f"{file}_gradcam.jpg")
        show_grad_cam(img, cam, save_cam_path)

        # ---- 特征图 ----
        fmap_dir = os.path.splitext(img_path)[0] + "_fmap"
        os.makedirs(fmap_dir, exist_ok=True)
        save_feature_maps(model, img_tensor, fmap_dir)

        print(f"已处理：{file}")

    # =====================
    # 生成概率柱状图
    # =====================
    preds = np.array(preds)
    healthy_p = preds[:, 0]
    blackspot_p = preds[:, 1]

    x = np.arange(len(labels))

    plt.figure(figsize=(10, 5))
    plt.bar(x - 0.15, healthy_p, width=0.3, label="Healthy")
    plt.bar(x + 0.15, blackspot_p, width=0.3, label="BlackSpot")

    plt.xticks(x, labels, rotation=45)
    plt.ylabel("Probability")
    plt.legend()
    plt.title("Prediction Comparison (Healthy vs BlackSpot)")

    plt.tight_layout()
    plt.savefig(os.path.join(test_folder, "probability_compare.jpg"))
    plt.close()

    print("\n📊 概率柱状图已保存！")


# ===============================
# 7. 运行
# ===============================
if __name__ == "__main__":
    model_path = "apple_blackspot_epoch8.pth"
    test_folder = r"C:\Users\lenovo\Desktop\题目\pythonProject1\test"

    run_batch(model_path, test_folder)
