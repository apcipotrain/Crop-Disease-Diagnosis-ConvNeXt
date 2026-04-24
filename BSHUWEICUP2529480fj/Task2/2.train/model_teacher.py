# model_teacher.py
import timm
import torch


def load_teacher_model(teacher_path):
    """
    Teacher 模型：ConvNeXt-Tiny
    用于知识蒸馏。整个训练过程中保持冻结。
    """
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=61)
    state = torch.load(teacher_path, map_location="cpu")
    model.load_state_dict(state)

    for p in model.parameters():
        p.requires_grad = False  # 冻结 teacher

    model.eval()
    return model
