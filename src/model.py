"""
RoadGuard 模型定义
基于 ResNet 迁移学习的路面分类模型
支持摩擦等级(6类)和路面材质(4类)两个任务
"""
import torch
import torch.nn as nn
from torchvision import models
from config import MODEL_NAME, NUM_EPOCHS


class RoadClassifier(nn.Module):
    """
    路面分类器
    - 基于预训练 ResNet 提取特征
    - 替换最后的全连接层适配分类任务
    - 支持摩擦等级和路面材质两个任务
    """

    def __init__(self, num_classes, model_name="resnet18", pretrained=True):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes

        # 加载预训练模型
        if model_name == "resnet18":
            backbone = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT if pretrained else None
            )
            feat_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
        elif model_name == "resnet34":
            backbone = models.resnet34(
                weights=models.ResNet34_Weights.DEFAULT if pretrained else None
            )
            feat_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
        elif model_name == "resnet50":
            backbone = models.resnet50(
                weights=models.ResNet50_Weights.DEFAULT if pretrained else None
            )
            feat_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
        elif model_name == "efficientnet_b0":
            backbone = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            )
            feat_dim = backbone.classifier[1].in_features
            backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"不支持的模型: {model_name}")

        self.backbone = backbone
        self.feature_dim = feat_dim

        # 分类头：特征 → Dropout → 全连接 → 输出
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        features = self.backbone(x)
        if features.dim() > 2:
            features = features.flatten(1)
        out = self.classifier(features)
        return out

    def freeze_backbone(self):
        """冻结 backbone 参数 (仅训练分类头)"""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """解冻 backbone 参数 (微调全部参数)"""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_param_groups(self, lr_backbone=1e-4, lr_head=1e-3):
        """获取不同学习率的参数组"""
        backbone_params = list(self.backbone.parameters())
        head_params = list(self.classifier.parameters())
        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ]


def build_model(task="friction", model_name=None, pretrained=True):
    """
    构建模型的便捷函数
    Args:
        task: "friction" (6类) 或 "material" (4类)
        model_name: 模型架构名
        pretrained: 是否使用 ImageNet 预训练权重
    """
    from config import FRICTION_CLASSES, MATERIAL_CLASSES

    if model_name is None:
        model_name = MODEL_NAME

    if task == "friction":
        num_classes = len(FRICTION_CLASSES)
    elif task == "material":
        num_classes = len(MATERIAL_CLASSES)
    else:
        raise ValueError(f"Unknown task: {task}")

    model = RoadClassifier(
        num_classes=num_classes,
        model_name=model_name,
        pretrained=pretrained,
    )

    print(f"[{task}] 模型: {model_name}, 类别数: {num_classes}, "
          f"特征维度: {model.feature_dim}")
    return model


if __name__ == "__main__":
    # 测试模型构建
    for task in ["friction", "material"]:
        model = build_model(task)
        # 测试前向传播
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        print(f"  Input: {x.shape} → Output: {out.shape}")
        # 参数统计
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  参数: {total:,} total, {trainable:,} trainable")
        del model
