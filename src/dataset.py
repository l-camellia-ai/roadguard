"""
RoadGuard 数据集加载与预处理
支持三种目录结构：
  1. 按类别子目录: data/train/dry-asphalt-smooth/img.jpg
  2. 子目录嵌套: data/val/vali_20k/xxx-dry-asphalt-smooth.jpg (扁平)
  3. 直接扁平: data/val/xxx-dry-asphalt-smooth.jpg
"""
import os
import sys

# 确保项目根目录在 sys.path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from collections import Counter
from config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR, IMG_SIZE, BATCH_SIZE,
    NUM_WORKERS, FRICTION_LABEL2IDX, MATERIAL_LABEL2IDX, parse_class_name
)


def extract_class_from_filename(filename):
    """从文件名解析类别: '20220125-dry-asphalt-smooth.jpg' → 'dry-asphalt-smooth'"""
    name = os.path.splitext(filename)[0]
    parts = name.split("-")
    class_parts = [p for p in parts if not p.isdigit()]
    return "-".join(class_parts) if class_parts else None


def scan_images(root_dir):
    """
    扫描目录，返回 [(image_path, class_name), ...]
    自动处理各种目录结构
    """
    results = []

    for dir_name in sorted(os.listdir(root_dir)):
        dir_path = os.path.join(root_dir, dir_name)
        if not os.path.isdir(dir_path):
            continue

        # 检查目录里直接有没有图片
        img_files = [f for f in os.listdir(dir_path)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

        if len(img_files) > 0:
            # 先尝试从目录名解析类别
            friction, material = parse_class_name(dir_name)
            if friction is not None or material is not None:
                # 结构1: 目录名就是类别
                for fname in img_files:
                    results.append((os.path.join(dir_path, fname), dir_name))
            else:
                # 结构2/3: 目录名不是类别，从文件名解析
                for fname in img_files:
                    cls = extract_class_from_filename(fname)
                    if cls:
                        results.append((os.path.join(dir_path, fname), cls))
        else:
            # 目录里没有直接的图片，检查子目录
            for sub_name in sorted(os.listdir(dir_path)):
                sub_path = os.path.join(dir_path, sub_name)
                if not os.path.isdir(sub_path):
                    continue
                sub_imgs = [f for f in os.listdir(sub_path)
                            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                if len(sub_imgs) == 0:
                    continue

                # 先尝试从子目录名解析
                friction, material = parse_class_name(sub_name)
                if friction is not None or material is not None:
                    for fname in sub_imgs:
                        results.append((os.path.join(sub_path, fname), sub_name))
                else:
                    # 从文件名解析
                    for fname in sub_imgs:
                        cls = extract_class_from_filename(fname)
                        if cls:
                            results.append((os.path.join(sub_path, fname), cls))

    return results


class RoadSurfaceDataset(Dataset):
    """路面图像数据集"""

    def __init__(self, root_dir, task="friction", transform=None):
        self.task = task
        self.transform = transform
        self.samples = []  # [(image_path, label_idx), ...]
        self.class_counts = Counter()

        if task == "friction":
            self.label2idx = FRICTION_LABEL2IDX
        else:
            self.label2idx = MATERIAL_LABEL2IDX

        self._load(root_dir)

    def _load(self, root_dir):
        if not os.path.exists(root_dir):
            print(f"[WARNING] 目录不存在: {root_dir}")
            return

        raw = scan_images(root_dir)
        skipped = 0

        for img_path, class_name in raw:
            friction, material = parse_class_name(class_name)
            label_name = friction if self.task == "friction" else material

            if label_name is None or label_name not in self.label2idx:
                skipped += 1
                continue

            label_idx = self.label2idx[label_name]
            self.samples.append((img_path, label_idx))
            self.class_counts[label_name] += 1

        if skipped > 0:
            print(f"[{self.task}] 跳过 {skipped} 张无标签图片")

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
    labels = [s[1] for s in dataset.samples]
    class_counts = Counter(labels)
    total = len(labels)
    weights = [total / class_counts[l] for l in labels]
    return WeightedRandomSampler(weights, num_samples=total, replacement=True)


def create_dataloaders(task="friction", use_sampler=True):
    train_ds = RoadSurfaceDataset(TRAIN_DIR, task=task, transform=get_transforms("train"))
    val_ds = RoadSurfaceDataset(VAL_DIR, task=task, transform=get_transforms("val"))
    test_ds = RoadSurfaceDataset(TEST_DIR, task=task, transform=get_transforms("test"))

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
    for task in ["friction", "material"]:
        print(f"\n{'='*50}")
        print(f"测试 {task} 任务数据加载")
        print(f"{'='*50}")
        train_loader, val_loader, test_loader = create_dataloaders(task=task)
        print(f"Train batches: {len(train_loader)}, Val: {len(val_loader)}, Test: {len(test_loader)}")
