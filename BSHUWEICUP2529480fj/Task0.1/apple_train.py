import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
import timm

def build_model():
    model = timm.create_model("efficientnet_b0", pretrained=False)
    model.classifier = nn.Linear(model.classifier.in_features, 2)
    return model

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def predict(img_path, model_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    img = Image.open(img_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(img)
        prob = nn.Softmax(dim=1)(out)[0]

    print("\n预测结果：")
    print(f"Healthy prob = {prob[0].item():.4f}")
    print(f"BlackSpot prob = {prob[1].item():.4f}")

# 使用示例
predict(
    r"C:\Users\lenovo\Desktop\题目\pythonProject1\weak\2-12345.jpg",
    "apple_blackspot_epoch10.pth"
)
