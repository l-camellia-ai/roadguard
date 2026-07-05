"""
RoadGuard 配置文件
"""
import os

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
UPLOAD_DIR = os.path.join(BASE_DIR, "web", "static", "uploads")

# ==================== 数据集配置 ====================
# 原始数据集解压后的目录名 → 类别标签
# 训练集目录结构: 每个子目录名 = 组合类别名 (如 "dry-asphalt-smooth")
# 我们从组合类别中提取摩擦等级和路面材质两个维度

# 摩擦等级 (6类)
FRICTION_CLASSES = ["dry", "wet", "water", "fresh_snow", "melted_snow", "ice"]
FRICTION_LABEL2IDX = {cls: idx for idx, cls in enumerate(FRICTION_CLASSES)}
FRICTION_IDX2LABEL = {idx: cls for cls, idx in FRICTION_LABEL2IDX.items()}

# 路面材质 (4类)
MATERIAL_CLASSES = ["asphalt", "concrete", "mud", "gravel"]
MATERIAL_LABEL2IDX = {cls: idx for idx, cls in enumerate(MATERIAL_CLASSES)}
MATERIAL_IDX2LABEL = {idx: cls for cls, idx in MATERIAL_LABEL2IDX.items()}

# 原始目录名 → 摩擦等级/材质的映射规则
def parse_class_name(dir_name):
    """
    从目录名解析出摩擦等级和材质
    例: "dry-asphalt-smooth" → friction="dry", material="asphalt"
    例: "fresh_snow" → friction="fresh_snow", material=None
    """
    name = dir_name.lower().strip()
    
    # 解析摩擦等级
    friction = None
    for f in FRICTION_CLASSES:
        if name.startswith(f):
            friction = f
            break
    
    # 解析材质
    material = None
    for m in MATERIAL_CLASSES:
        if m in name:
            material = m
            break
    
    return friction, material

# ==================== 图像配置 ====================
IMG_SIZE = 224          # 输入图像尺寸
IMG_CHANNELS = 3        # RGB

# ==================== 训练配置 ====================
BATCH_SIZE = 32
NUM_WORKERS = 4
LEARNING_RATE = 1e-3
NUM_EPOCHS = 30
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 7  # 早停耐心值

# 预训练模型
MODEL_NAME = "resnet18"  # 可选: resnet18, resnet34, resnet50, efficientnet_b0

# 设备
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==================== Flask 配置 ====================
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = True
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB 上传限制
