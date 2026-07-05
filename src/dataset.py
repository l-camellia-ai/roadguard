"""
RoadGuard 数据集加载与预处理
支持从原始天池数据集目录自动解析摩擦等级和材质标签
"""
import os
import random
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from collections import Counter
from config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR, IMG_SIZE, BATCH_SIZE,
    NUM_WORKERS, FRICTION_LABEL2IDX, MATERIAL_LABEL2IDX, parse_class_name
)


class RoadSurfaceDataset(Dataset):
    """路面图像数据集 - 支持多标签(摩擦等级 + 材质)"""

    def __init__(self, root_dir, task="friction", transform=None):
        """
        Args:
            root_dir: 数据集根目录 (如 data/train/)
            task: "friction" 或 "material"
            transform: 图像变换
        """
        self.task = task
        self.transform = transform
        self.samples = []  # [(image_path, label), ...]
        self.class_counts = Counter()

        # label2idx 映射
        if task == "friction":
            self.label2idx = FRICTION_LABEL2IDX
        elif task == "material":
            self.label2idx = MATERIAL_LABEL2IDX
        else:
            raise ValueError(f"Unknown task: {task}")

        self._load_data(root_dir)

    def _load_data(self, root_dir):
        """扫描目录，解析每个子目录的类别"""
        if not os.path.exists(root_dir):
            print(f"[WARNING] 目录不存在: {root_dir}")
            return

        for dir_name in sorted(os.listdir(root_dir)):
            dir_path = os.path.join(root_dir, dir_name)
            if not os.path.isdir(dir_path):
                continue

            # 从目录名解析标签
            friction, material = parse_class_name(dir_name)

            # 根据任务选择标签
            if self.task == "friction":
                label_name = friction
            else:  # material
                label_name = material

            # 跳过没有对应标签的目录
            if label_name is None:
                print(f"[SKIP] {dir_name}: 无 {self.task} 标签")
                continue
            if label_name not in self.label2idx:
                print(f"[SKIP] {dir_name}: 未知类别 {label_name}")
                continue

            label_idx = self.label2idx[label_name]

            # 收集图片
            img_count = 0
            for fname in os.listdir(dir_path):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    img_path = os.path.join(dir_path, fname)
                    self.samples.append((img_path, label_idx))
                    img_count += 1

            self.class_counts[label_name] += img_count

        print(f"[{self.task}] 加载 {len(self.samples)} 张图片, "
              f"{len(self.class_counts)} 个类别")
        for cls, cnt in sorted(self.class_counts.items()):
            print(f"  {cls}: {cnt}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def get_transforms(phase="train"):
    """数据增强和预处理"""
    if phase == "train":
        return transforms.Compose([
            transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
            transforms.RandomCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])


def get_weighted_sampler(dataset):
    """加权采样器 - 处理类别不平衡"""
    labels = [s[1] for s in dataset.samples]
    class_counts = Counter(labels)
    total = len(labels)
    weights = [total / class_counts[l] for l in labels]
    return WeightedRandomSampler(weights, num_samples=total, replacement=True)


def create_dataloaders(task="friction", use_sampler=True):
    """创建训练/验证/测试 DataLoader"""
    train_ds = RoadSurfaceDataset(TRAIN_DIR, task=task, transform=get_transforms("train"))
    val_ds = RoadSurfaceDataset(VAL_DIR, task=task, transform=get_transforms("val"))
    test_ds = RoadSurfaceDataset(TEST_DIR, task=task, transform=get_transforms("test"))

    # 训练集使用加权采样处理不平衡
    train_sampler = get_weighted_sampler(train_ds) if use_sampler and len(train_ds) > 0 else None

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=(train_sampler is None),
        sampler=train_sampler, num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # 测试数据加载
    for task in ["friction", "material"]:
        print(f"\n{'='*50}")
        print(f"测试 {task} 任务数据加载")
        print(f"{'='*50}")
        train_loader, val_loader, test_loader = create_dataloaders(task=task)
        print(f"Train batches: {len(train_loader)}, Val: {len(val_loader)}, Test: {len(test_loader)}")
