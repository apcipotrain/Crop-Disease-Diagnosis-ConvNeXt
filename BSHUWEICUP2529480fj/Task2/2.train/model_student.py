# model_student.py
import timm
import torch.nn as nn

def build_student_model():
    """
    Student 模型：ResNet18 (11.7M 参数)
    修改最后一层用于 61 分类
    """
    model = timm.create_model("resnet18", pretrained=False)
    model.fc = nn.Linear(512, 61)  # 替换分类层
    return model
