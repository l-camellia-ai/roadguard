"""
RoadGuard 评估脚本
在测试集上评估模型性能，输出混淆矩阵和分类报告
"""
import os
import sys
import torch
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CHECKPOINT_DIR, DEVICE, FRICTION_CLASSES, MATERIAL_CLASSES
)
from src.dataset import create_dataloaders
from src.model import build_model


def evaluate(task="friction"):
    """在测试集上评估模型"""
    print(f"\n{'='*60}")
    print(f"  RoadGuard 评估 - {task} 任务")
    print(f"{'='*60}")

    # 选择类别名
    if task == "friction":
        class_names = FRICTION_CLASSES
    else:
        class_names = MATERIAL_CLASSES

    # 加载数据
    _, _, test_loader = create_dataloaders(task=task)
    if len(test_loader) == 0:
        print("[ERROR] 测试数据为空!")
        return

    # 加载模型
    model = build_model(task=task).to(DEVICE)
    model_path = os.path.join(CHECKPOINT_DIR, f"best_{task}.pth")
    if not os.path.exists(model_path):
        print(f"[ERROR] 模型文件不存在: {model_path}")
        print("  请先运行训练: python -m src.train")
        return

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    print(f"加载模型: {model_path}")

    # 推理
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images = images.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 计算指标
    accuracy = accuracy_score(all_labels, all_preds) * 100
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        digits=4
    )
    cm = confusion_matrix(all_labels, all_preds)

    print(f"\n总体准确率: {accuracy:.2f}%")
    print(f"\n分类报告:")
    print(report)
    print(f"\n混淆矩阵:")
    print(cm)

    # 保存报告
    report_path = os.path.join(CHECKPOINT_DIR, f"report_{task}.txt")
    with open(report_path, "w") as f:
        f.write(f"Task: {task}\n")
        f.write(f"Accuracy: {accuracy:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write(f"\nConfusion Matrix:\n")
        np.savetxt(f, cm, fmt="%d")

    print(f"\n报告保存至: {report_path}")
    return accuracy


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["friction", "material", "both"],
                        default="both")
    args = parser.parse_args()

    if args.task == "both":
        evaluate("friction")
        evaluate("material")
    else:
        evaluate(args.task)
