"""
RoadGuard 数据准备脚本
从天池下载的原始数据 → 整理到 data/train/ data/val/ data/test/
"""
import os
import sys
import shutil
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BASE_DIR, DATA_DIR


def unzip_if_needed(zip_path, extract_dir):
    """如果还没解压，就解压"""
    if os.path.exists(extract_dir) and len(os.listdir(extract_dir)) > 0:
        print(f"  已存在，跳过: {extract_dir}")
        return
    if not os.path.exists(zip_path):
        print(f"  [ERROR] 文件不存在: {zip_path}")
        return False
    print(f"  解压中: {zip_path} → {extract_dir}")
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(extract_dir)
    print(f"  解压完成")
    return True


def find_image_dir(base_path):
    """在解压目录中找到包含图片的子目录"""
    # 有时解压后会多一层目录
    entries = os.listdir(base_path)
    # 如果直接有图片子目录（如 dry-asphalt-smooth/）
    for e in entries:
        full = os.path.join(base_path, e)
        if os.path.isdir(full):
            # 检查子目录里是否有图片
            sub = os.listdir(full)
            has_images = any(s.lower().endswith(('.jpg','.jpeg','.png','.bmp')) for s in sub[:5])
            if has_images:
                return base_path
            # 再往下找一层
            for s in sub:
                sub_full = os.path.join(full, s)
                if os.path.isdir(sub_full):
                    sub_entries = os.listdir(sub_full)
                    has_img = any(x.lower().endswith(('.jpg','.jpeg','.png','.bmp')) for x in sub_entries[:5])
                    if has_img:
                        return full
    return base_path


def organize_data():
    """
    整理数据到标准目录结构:
    data/train/class_name/image.jpg
    data/val/image.jpg (或 class_name/image.jpg)
    data/test/image.jpg (或 class_name/image.jpg)
    """
    print("=" * 50)
    print("  RoadGuard 数据准备")
    print("=" * 50)
    print()
    print("请先手动下载数据集:")
    print("  1. 访问 https://tianchi.aliyun.com/dataset/137537")
    print("  2. 下载以下文件到 data/ 目录:")
    print("     - train-part2.zip (4.7GB)")
    print("     - vali_20k.zip (286MB)")
    print("     - test_50k.zip (710MB)")
    print()

    # 尝试解压
    for zip_name, target in [
        ("train-part2.zip", "data/train_raw"),
        ("vali_20k.zip", "data/val_raw"),
        ("test_50k.zip", "data/test_raw"),
    ]:
        zip_path = os.path.join(DATA_DIR, zip_name)
        extract_path = os.path.join(BASE_DIR, target)
        unzip_if_needed(zip_path, extract_path)

    # 整理训练集 (按类别子目录)
    train_raw = os.path.join(BASE_DIR, "data/train_raw")
    train_dst = os.path.join(DATA_DIR, "train")
    if os.path.exists(train_raw):
        src = find_image_dir(train_raw)
        print(f"\n整理训练集: {src} → {train_dst}")
        for cls_dir in os.listdir(src):
            cls_path = os.path.join(src, cls_dir)
            if not os.path.isdir(cls_path):
                continue
            dst_cls = os.path.join(train_dst, cls_dir)
            if not os.path.exists(dst_cls):
                os.makedirs(dst_cls, exist_ok=True)
                # 复制图片
                count = 0
                for f in os.listdir(cls_path):
                    if f.lower().endswith(('.jpg','.jpeg','.png','.bmp')):
                        shutil.copy2(os.path.join(cls_path, f), os.path.join(dst_cls, f))
                        count += 1
                print(f"  {cls_dir}: {count} 张")
            else:
                print(f"  {cls_dir}: 已存在，跳过")

    # 整理验证集和测试集 (可能需要按类别组织)
    for raw_name, dst_name in [("val_raw", "val"), ("test_raw", "test")]:
        raw_path = os.path.join(BASE_DIR, f"data/{raw_name}")
        dst_path = os.path.join(DATA_DIR, dst_name)
        if os.path.exists(raw_path):
            src = find_image_dir(raw_path)
            print(f"\n整理{dst_name}集: {src} → {dst_path}")
            # 检查是否有类别子目录
            entries = os.listdir(src)
            has_dirs = any(os.path.isdir(os.path.join(src, e)) for e in entries)
            if has_dirs:
                for cls_dir in entries:
                    cls_path = os.path.join(src, cls_dir)
                    if not os.path.isdir(cls_path):
                        continue
                    dst_cls = os.path.join(dst_path, cls_dir)
                    os.makedirs(dst_cls, exist_ok=True)
                    count = 0
                    for f in os.listdir(cls_path):
                        if f.lower().endswith(('.jpg','.jpeg','.png','.bmp')):
                            if not os.path.exists(os.path.join(dst_cls, f)):
                                shutil.copy2(os.path.join(cls_path, f), os.path.join(dst_cls, f))
                            count += 1
                    print(f"  {cls_dir}: {count} 张")
            else:
                # 直接复制
                count = 0
                for f in entries:
                    if f.lower().endswith(('.jpg','.jpeg','.png','.bmp')):
                        if not os.path.exists(os.path.join(dst_path, f)):
                            shutil.copy2(os.path.join(src, f), os.path.join(dst_path, f))
                        count += 1
                print(f"  {count} 张图片")

    # 统计
    print(f"\n{'='*50}")
    print("数据整理完成! 统计:")
    for split in ["train", "val", "test"]:
        split_path = os.path.join(DATA_DIR, split)
        if not os.path.exists(split_path):
            print(f"  {split}: 不存在")
            continue
        total = 0
        classes = 0
        for d in os.listdir(split_path):
            dp = os.path.join(split_path, d)
            if os.path.isdir(dp):
                classes += 1
                total += len([f for f in os.listdir(dp)
                             if f.lower().endswith(('.jpg','.jpeg','.png','.bmp'))])
        print(f"  {split}: {total} 张, {classes} 个类别目录")


if __name__ == "__main__":
    organize_data()
