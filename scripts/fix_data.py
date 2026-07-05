"""
修复数据结构：
1. 验证集/测试集：从文件名解析类别，按类别分子目录
2. 训练集目录名统一用连字符(-)
"""
import os
import re
import shutil

BASE = "/mnt/f/hermes-projects/roadguard/data"

# 有效的类别关键词
FRICTION_KEYWORDS = ["dry", "wet", "water", "fresh_snow", "melted_snow", "ice"]
MATERIAL_KEYWORDS = ["asphalt", "concrete", "mud", "gravel"]
UNEVENNESS_KEYWORDS = ["smooth", "slight", "severe"]


def extract_class_from_filename(filename):
    """
    从文件名中提取类别
    例: 202201252343338-dry-asphalt-smooth.jpg → dry-asphalt-smooth
    """
    name = os.path.splitext(filename)[0]  # 去掉扩展名
    
    # 找到最后一个时间戳后的部分 (时间戳是纯数字)
    parts = name.split("-")
    # 跳过前面的数字时间戳部分
    class_parts = []
    for p in parts:
        if p.isdigit():
            continue
        class_parts.append(p)
    
    if class_parts:
        return "-".join(class_parts)
    return None


def reorganize_flat_dir(flat_dir, target_dir):
    """
    将扁平目录的图片按文件名中的类别组织到子目录
    """
    if not os.path.exists(flat_dir):
        print(f"  目录不存在: {flat_dir}")
        return
    
    files = [f for f in os.listdir(flat_dir) 
             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    print(f"  扫描到 {len(files)} 张图片")
    
    class_counts = {}
    for fname in files:
        class_name = extract_class_from_filename(fname)
        if class_name is None:
            print(f"  [SKIP] 无法解析类别: {fname}")
            continue
        
        # 创建类别目录
        cls_dir = os.path.join(target_dir, class_name)
        os.makedirs(cls_dir, exist_ok=True)
        
        # 复制文件
        src = os.path.join(flat_dir, fname)
        dst = os.path.join(cls_dir, fname)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    print(f"  整理完成，{len(class_counts)} 个类别:")
    for cls, cnt in sorted(class_counts.items()):
        print(f"    {cls}: {cnt}")


def rename_underscore_dirs():
    """将训练集目录名中的下划线改为连字符（统一格式）"""
    train_dir = os.path.join(BASE, "train")
    if not os.path.exists(train_dir):
        return
    
    for d in os.listdir(train_dir):
        if "_" in d:
            old_path = os.path.join(train_dir, d)
            new_name = d.replace("_", "-")
            new_path = os.path.join(train_dir, new_name)
            if os.path.isdir(old_path) and not os.path.exists(new_path):
                os.rename(old_path, new_path)
                print(f"  重命名: {d} → {new_name}")


if __name__ == "__main__":
    print("=" * 50)
    print("  修复数据结构")
    print("=" * 50)
    
    # 1. 重命名训练集目录
    print("\n[1] 统一训练集目录名格式...")
    rename_underscore_dirs()
    
    # 2. 整理验证集
    print("\n[2] 整理验证集...")
    val_flat = os.path.join(BASE, "val", "vali_20k")
    val_target = os.path.join(BASE, "val")
    reorganize_flat_dir(val_flat, val_target)
    
    # 3. 整理测试集
    print("\n[3] 整理测试集...")
    test_flat = os.path.join(BASE, "test", "test_50k")
    test_target = os.path.join(BASE, "test")
    reorganize_flat_dir(test_flat, test_target)
    
    # 4. 统计
    print("\n" + "=" * 50)
    print("  最终数据统计")
    print("=" * 50)
    for split in ["train", "val", "test"]:
        split_path = os.path.join(BASE, split)
        if not os.path.exists(split_path):
            print(f"  {split}: 不存在")
            continue
        total = 0
        classes = 0
        for d in sorted(os.listdir(split_path)):
            dp = os.path.join(split_path, d)
            if os.path.isdir(dp):
                cnt = len([f for f in os.listdir(dp) 
                          if f.lower().endswith(('.jpg','.jpeg','.png','.bmp'))])
                if cnt > 0:
                    classes += 1
                    total += cnt
                    print(f"  {split}/{d}: {cnt}")
        print(f"  {split} 合计: {total} 张, {classes} 类")
