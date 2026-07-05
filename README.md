# RoadGuard - 智能路面检测系统

基于深度学习的路面状况自动识别系统，可同时检测路面摩擦等级和材质类型。

## 项目简介

本项目使用清华大学 RSCD（Road Surface Classification Dataset）数据集，构建了两个基于 ResNet 迁移学习的图像分类模型，分别识别：

1. **摩擦等级**（6类）：干燥、湿润、积水、新雪、融雪、结冰
2. **路面材质**（4类）：沥青、混凝土、泥地、碎石

通过分层预测策略，系统能够同时输出路面的摩擦状况和材质信息，并给出综合安全等级评估。

## 使用场景

- **自动驾驶辅助**：实时检测前方路面状况，辅助驾驶决策
- **路况信息采集**：批量分析路面照片，生成路况报告
- **驾驶安全预警**：识别结冰/积水等危险路面，提前发出警告

## 技术架构

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│  用户上传图片  │───→│  Flask Web服务 │───→│  双模型推理   │
│  (浏览器)     │    │  (后端处理)    │    │  (ResNet18)  │
└─────────────┘    └──────────────┘    └──────┬───────┘
                                              │
                              ┌────────────────┼────────────────┐
                              ▼                ▼                ▼
                      ┌──────────────┐ ┌──────────────┐ ┌──────────┐
                      │  摩擦等级模型  │ │  材质分类模型  │ │  安全评估 │
                      │  (6类)        │ │  (4类)        │ │  (规则)  │
                      └──────────────┘ └──────────────┘ └──────────┘
```

## 项目结构

```
roadguard/
├── config.py              # 配置文件
├── requirements.txt       # Python 依赖
├── README.md
├── src/
│   ├── dataset.py         # 数据加载与预处理
│   ├── model.py           # ResNet 分类模型
│   ├── train.py           # 训练脚本 (分阶段训练)
│   ├── evaluate.py        # 评估脚本 (混淆矩阵/分类报告)
│   └── predict.py         # 单图预测工具
├── web/
│   ├── app.py             # Flask Web 应用
│   └── templates/
│       └── index.html     # Web 界面
├── scripts/
│   └── prepare_data.py    # 数据准备脚本
├── data/                  # 数据集目录
├── checkpoints/           # 模型权重
└── docs/
    └── report.md          # 项目报告
```

## 快速开始

### 1. 环境准备

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据准备

1. 访问 [天池数据集](https://tianchi.aliyun.com/dataset/137537)
2. 下载三个文件到 `data/` 目录：
   - `train-part2.zip` (4.7GB)
   - `vali_20k.zip` (286MB)
   - `test_50k.zip` (710MB)
3. 运行数据准备脚本：

```bash
python scripts/prepare_data.py
```

### 3. 训练模型

```bash
# 同时训练摩擦等级和材质两个模型
python -m src.train

# 单独训练
python -m src.train --task friction
python -m src.train --task material
```

### 4. 评估模型

```bash
python -m src.evaluate
```

### 5. 启动 Web 服务

```bash
python web/app.py
# 浏览器打开 http://localhost:5000
```

### 6. 命令行预测

```bash
python -m src.predict path/to/road_image.jpg
```

## 模型说明

- **架构**：ResNet18 + 自定义分类头
- **预训练**：ImageNet 预训练权重（迁移学习）
- **训练策略**：
  - Phase 1（10 epochs）：冻结 backbone，训练分类头
  - Phase 2（20 epochs）：解冻 backbone，全网络微调
- **优化手段**：加权采样处理类别不平衡、数据增强、Cosine LR 调度

## 数据集

[RSCD: Road Surface Classification Dataset](https://tianchi.aliyun.com/dataset/137537)
- 来源：清华大学
- 规模：约 100 万张路面图像
- 采集：2022年1-7月，北京市约 600 公里道路
- 许可证：CC BY-NC-SA 4.0

## 引用

```bibtex
@article{zhao2022rscd,
  title={A road surface image dataset with detailed annotations for driving assistance applications},
  author={Zhao, Tong and Wei, Yintao},
  journal={Data in Brief},
  year={2022},
  doi={10.1016/j.dib.2022.108483}
}
```
