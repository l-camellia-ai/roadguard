"""
RoadGuard 单图预测
加载训练好的两个模型，同时预测摩擦等级和路面材质
"""
import os
import sys
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CHECKPOINT_DIR, DEVICE, IMG_SIZE,
    FRICTION_CLASSES, MATERIAL_CLASSES, FRICTION_IDX2LABEL, MATERIAL_IDX2LABEL
)
from src.model import build_model

# 预处理
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# 中文名称映射
FRICTION_CN = {
    "dry": "干燥", "wet": "湿润", "water": "积水",
    "fresh_snow": "新雪", "melted_snow": "融雪", "ice": "结冰"
}
MATERIAL_CN = {
    "asphalt": "沥青", "concrete": "混凝土", "mud": "泥地", "gravel": "碎石"
}

# 安全等级映射
SAFETY_LEVEL = {
    "dry": "安全", "wet": "注意", "water": "危险",
    "fresh_snow": "危险", "melted_snow": "危险", "ice": "极度危险"
}
SAFETY_COLOR = {
    "安全": "#22c55e", "注意": "#eab308",
    "危险": "#f97316", "极度危险": "#ef4444"
}


class RoadPredictor:
    """路面状况预测器 - 同时运行摩擦等级和材质分类"""

    def __init__(self, friction_model_path=None, material_model_path=None):
        self.device = DEVICE

        # 加载摩擦等级模型
        self.friction_model = build_model(task="friction").to(self.device)
        if friction_model_path is None:
            friction_model_path = os.path.join(CHECKPOINT_DIR, "best_friction.pth")
        if os.path.exists(friction_model_path):
            self.friction_model.load_state_dict(
                torch.load(friction_model_path, map_location=self.device)
            )
            print(f"[摩擦等级] 模型加载成功: {friction_model_path}")
        else:
            print(f"[WARNING] 摩擦等级模型不存在: {friction_model_path}")

        self.friction_model.eval()

        # 加载材质模型
        self.material_model = build_model(task="material").to(self.device)
        if material_model_path is None:
            material_model_path = os.path.join(CHECKPOINT_DIR, "best_material.pth")
        if os.path.exists(material_model_path):
            self.material_model.load_state_dict(
                torch.load(material_model_path, map_location=self.device)
            )
            print(f"[材质] 模型加载成功: {material_model_path}")
        else:
            print(f"[WARNING] 材质模型不存在: {material_model_path}")

        self.material_model.eval()

    @torch.no_grad()
    def predict(self, image_path):
        """
        预测单张图片
        Returns: dict 包含摩擦等级、材质、置信度、安全等级等
        """
        # 加载图片
        image = Image.open(image_path).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(self.device)

        # 摩擦等级预测
        friction_logits = self.friction_model(input_tensor)
        friction_probs = torch.softmax(friction_logits, dim=1)[0]
        friction_pred = friction_probs.argmax().item()
        friction_conf = friction_probs[friction_pred].item()
        friction_name = FRICTION_IDX2LABEL[friction_pred]

        # 材质预测
        material_logits = self.material_model(input_tensor)
        material_probs = torch.softmax(material_logits, dim=1)[0]
        material_pred = material_probs.argmax().item()
        material_conf = material_probs[material_pred].item()
        material_name = MATERIAL_IDX2LABEL[material_pred]

        # 构建结果
        result = {
            "friction": {
                "name": friction_name,
                "name_cn": FRICTION_CN.get(friction_name, friction_name),
                "confidence": round(friction_conf * 100, 2),
                "all_probs": {
                    FRICTION_CLASSES[i]: round(friction_probs[i].item() * 100, 2)
                    for i in range(len(FRICTION_CLASSES))
                },
            },
            "material": {
                "name": material_name,
                "name_cn": MATERIAL_CN.get(material_name, material_name),
                "confidence": round(material_conf * 100, 2),
                "all_probs": {
                    MATERIAL_CLASSES[i]: round(material_probs[i].item() * 100, 2)
                    for i in range(len(MATERIAL_CLASSES))
                },
            },
            "safety": {
                "level": SAFETY_LEVEL.get(friction_name, "未知"),
                "color": SAFETY_COLOR.get(SAFETY_LEVEL.get(friction_name, ""), "#888"),
            },
        }
        return result


def predict_single(image_path):
    """便捷函数：预测单张图片并打印结果"""
    predictor = RoadPredictor()
    result = predictor.predict(image_path)

    print(f"\n{'='*40}")
    print(f"  路面检测结果")
    print(f"{'='*40}")
    print(f"  图片: {image_path}")
    print(f"  摩擦等级: {result['friction']['name_cn']} "
          f"({result['friction']['confidence']}%)")
    print(f"  路面材质: {result['material']['name_cn']} "
          f"({result['material']['confidence']}%)")
    print(f"  安全等级: {result['safety']['level']}")
    print(f"{'='*40}")

    print(f"\n  摩擦等级概率分布:")
    for name, prob in sorted(result['friction']['all_probs'].items(),
                              key=lambda x: -x[1]):
        bar = "█" * int(prob / 5)
        print(f"    {FRICTION_CN.get(name, name):>6}: {prob:5.1f}% {bar}")

    print(f"\n  材质概率分布:")
    for name, prob in sorted(result['material']['all_probs'].items(),
                              key=lambda x: -x[1]):
        bar = "█" * int(prob / 5)
        print(f"    {MATERIAL_CN.get(name, name):>6}: {prob:5.1f}% {bar}")

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="图片路径")
    args = parser.parse_args()
    predict_single(args.image)
