import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import timm
from tqdm import tqdm
from dataset import SeverityDataset

# =====================
# 加载 Task1 模型权重
# =====================
task1_model_path = r"C:\Users\lenovo\Desktop\题目\pythonProject1\best_model_quick_test.pth"

model = timm.create_model("convnext_tiny", pretrained=False, num_classes=1)

state = torch.load(task1_model_path, map_location="cpu")
new_state = {k: v for k, v in state.items() if "head.fc" not in k}
model.load_state_dict(new_state, strict=False)


def main():
    # =====================
    # transforms
    # =====================
    train_tf = transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # =====================
    # Dataset / Loader
    # =====================
    train_set = SeverityDataset("train_severity_list.txt", transform=train_tf)
    val_set   = SeverityDataset("valid_severity_list.txt",  transform=val_tf)

    # Windows 必须 num_workers=0
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_set, batch_size=32, shuffle=False, num_workers=0)

    # =====================
    # Train config
    # =====================
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)

    epochs = 15
    best_val_loss = 9999

    print("\n=======================")
    print(" 🚀 开始 Task3 严重度序回归训练")
    print("=======================\n")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for imgs, scores in pbar:
            imgs, scores = imgs.to(device), scores.to(device)

            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, scores)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)

            pbar.set_postfix(loss=loss.item())

        train_loss /= len(train_set)

        # 验证
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for imgs, scores in val_loader:
                imgs, scores = imgs.to(device), scores.to(device)
                out = model(imgs)
                loss = criterion(out, scores)
                val_loss += loss.item() * imgs.size(0)

        val_loss /= len(val_set)

        print(f"Epoch {epoch}: Train={train_loss:.4f} | Valid={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "severity_regression_best.pth")
            print("  🔥 保存新的最优模型 severity_regression_best.pth")

    print("\n=====================")
    print(f" 🎉 Task3 序回归训练完成！ 最佳验证 Loss：{best_val_loss:.4f}")
    print("=====================\n")


# =====================
# Windows 必须执行这一行
# =====================
if __name__ == "__main__":
    main()
