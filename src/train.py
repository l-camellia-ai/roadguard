"""
RoadGuard 训练脚本
支持分层训练策略：
  Phase 1: 冻结backbone, 训练分类头 (快速收敛)
  Phase 2: 解冻backbone, 全网络微调 (精调)
"""
import os
import sys
import time
import json
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CHECKPOINT_DIR, DEVICE, NUM_EPOCHS, LEARNING_RATE,
    EARLY_STOP_PATIENCE, MODEL_NAME
)
from src.dataset import create_dataloaders
from src.model import build_model


def train_one_epoch(model, loader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="  Train", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100.*correct/total:.1f}%")

    return total_loss / total, 100. * correct / total


def validate(model, loader, criterion, device):
    """验证集评估"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  Val", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100. * correct / total


def train(task="friction"):
    """
    完整训练流程:
      Phase 1 (前10 epochs): 冻结backbone, 大学习率训练分类头
      Phase 2 (后20 epochs): 解冻backbone, 小学习率微调全部参数
    """
    print(f"\n{'='*60}")
    print(f"  RoadGuard 训练 - {task} 任务")
    print(f"  设备: {DEVICE}")
    print(f"{'='*60}")

    # 加载数据
    train_loader, val_loader, _ = create_dataloaders(task=task)
    if len(train_loader) == 0:
        print("[ERROR] 训练数据为空！请检查 data/train/ 目录")
        print("  请从天池下载数据集并解压到 data/train/ 目录")
        print("  下载地址: https://tianchi.aliyun.com/dataset/137537")
        return None

    # 构建模型
    model = build_model(task=task).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # 保存路径
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    best_model_path = os.path.join(CHECKPOINT_DIR, f"best_{task}.pth")
    history_path = os.path.join(CHECKPOINT_DIR, f"history_{task}.json")

    # ============ Phase 1: 训练分类头 ============
    print(f"\n--- Phase 1: 冻结backbone, 训练分类头 (10 epochs) ---")
    model.freeze_backbone()
    optimizer = Adam(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    phase1_epochs = 10
    best_val_acc = 0
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(phase1_epochs):
        print(f"\n[Phase1 Epoch {epoch+1}/{phase1_epochs}]")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

        print(f"  Train: loss={train_loss:.4f}, acc={train_acc:.2f}%")
        print(f"  Val:   loss={val_loss:.4f}, acc={val_acc:.2f}%")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  ★ 保存最佳模型 (val_acc={val_acc:.2f}%)")
        else:
            patience_counter += 1

    # ============ Phase 2: 全网络微调 ============
    print(f"\n--- Phase 2: 解冻backbone, 全网络微调 ({NUM_EPOCHS - phase1_epochs} epochs) ---")
    model.unfreeze_backbone()

    # 使用分层学习率
    param_groups = model.get_param_groups(
        lr_backbone=LEARNING_RATE * 0.1,  # backbone 用小学习率
        lr_head=LEARNING_RATE * 0.5        # 分类头用中等学习率
    )
    optimizer = Adam(param_groups, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - phase1_epochs)

    for epoch in range(phase1_epochs, NUM_EPOCHS):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\n[Phase2 Epoch {epoch+1}/{NUM_EPOCHS}] lr={current_lr:.6f}")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        print(f"  Train: loss={train_loss:.4f}, acc={train_acc:.2f}%")
        print(f"  Val:   loss={val_loss:.4f}, acc={val_acc:.2f}%")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  ★ 保存最佳模型 (val_acc={val_acc:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\n  早停! {EARLY_STOP_PATIENCE} epochs 无提升")
                break

    # 保存训练历史
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n训练完成! 最佳验证准确率: {best_val_acc:.2f}%")
    print(f"模型保存至: {best_model_path}")
    print(f"训练历史: {history_path}")

    return model


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RoadGuard Training")
    parser.add_argument("--task", choices=["friction", "material", "both"],
                        default="both", help="训练任务")
    args = parser.parse_args()

    if args.task == "both":
        train("friction")
        train("material")
    else:
        train(args.task)
