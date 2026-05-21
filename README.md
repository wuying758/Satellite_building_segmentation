# 🛰️ Satellite Building Segmentation

基于 PyTorch 的**卫星图像建筑物语义分割**深度学习项目。
支持 **U-Net**、**DeepLabV3+**、**U-Net++** 三种主流分割架构，适用于从卫星遥感图像中识别和提取建筑物轮廓。

---

## 📋 目录

- [项目简介](#-项目简介)
- [项目结构](#-项目结构)
- [数据集](#-数据集)
- [模型架构](#-模型架构)
- [快速开始](#-快速开始)
- [训练](#-训练)
- [评估与可视化](#-评估与可视化)
- [实验结果](#-实验结果)
- [依赖环境](#-依赖环境)
- [许可证](#-许可证)

---

## 📖 项目简介

本项目实现了基于深度学习的卫星图像建筑物语义分割。利用 WHU Building Dataset 等遥感数据集，训练模型自动识别并分割卫星图像中的建筑物区域。

**核心功能：**

- ✅ 支持 `.tif` / `.png` / `.jpg` 格式的卫星图像读取
- ✅ 三种可选模型架构：**U-Net** / **DeepLabV3+** / **U-Net++**
- ✅ 混合精度训练（AMP）+ 断点续训
- ✅ 增量式评估指标统计，避免大测试集 OOM
- ✅ 丰富的可视化输出（预测对比图等）

> **示例效果：U-Net++ 模型在测试集上达到 IoU 0.6124，Dice 0.7596**

---

## 📁 项目结构

```
.
├── satellite_seg/              # 核心包
│   ├── __init__.py             # 包入口，版本号
│   ├── data/                   # 数据加载模块
│   │   ├── __init__.py
│   │   └── dataset.py          # Dataset / DataLoader / 数据增强
│   ├── models/                 # 模型定义模块
│   │   ├── __init__.py
│   │   └── model.py            # U-Net / DeepLabV3+ / U-Net++ / 模型工厂
│   ├── losses/                 # 损失函数模块
│   │   ├── __init__.py
│   │   └── loss.py             # DiceLoss / BCEDiceLoss
│   ├── metrics/                # 评估指标模块
│   │   ├── __init__.py
│   │   └── metric.py           # IoU / Dice / MetricsTracker
│   ├── trainer/                # 训练逻辑模块
│   │   ├── __init__.py
│   │   └── train.py            # train_one_epoch / validate
│   └── evaluation/             # 评估与可视化模块
│       ├── __init__.py
│       └── eval.py             # evaluate_model / visualize_predictions
├── scripts/                    # 运行脚本
│   ├── __init__.py
│   ├── train.py                # 训练主脚本
│   ├── eval.py                 # 评估与可视化脚本
│   └── visualize_data.py       # 数据集预览脚本
├── pic/                        # README 插图
│   ├── dataset_samples.png     # 数据集样本展示
│   ├── comparison.png          # 预测对比图
│   └── predictions.png         # 预测热力图
├── results/                    # 评估输出目录
│   └── metrics.txt             # 评估指标结果
├── README.md                   # 项目文档
├── LICENSE                     # MIT 开源许可证
└── .gitignore                  # Git 忽略规则
```

---

## 🗺️ 数据集

### 数据集结构

使用 **WHU Building Dataset** 或类似结构的遥感数据集。数据按以下结构组织：

```
dataset/
└── 1. The cropped image data and raster labels/
    ├── train/                  # 正样本（含建筑）
    │   ├── image/              # 卫星图像 (.tif)
    │   └── label/              # 建筑标注 mask (.tif)
    ├── train_no/               # 负样本（无建筑）
    │   ├── image/
    │   └── label/
    ├── test/                   # 测试正样本
    │   ├── image/
    │   └── label/
    └── test_no/                # 测试负样本
        ├── image/
        └── label/
```

### 数据集样本预览

下面展示了数据集中卫星图像、标注叠加与原标注 mask 的对比：

![数据集样本](pic/dataset_samples.png)

*图：第一列为原始卫星图像，第二列为红色标注的建筑物叠加图，第三列为建筑二值 mask*

---

## 🧠 模型架构

| 模型 | 描述 | 输出格式 | 参数量 (ResNet50) |
|------|------|----------|-------------------:|
| **SimpleUNet** | 经典 U-Net，4 层下采样 + 跳跃连接 | Tensor (B,1,H,W) | ~31M |
| **DeepLabV3+** | 预训练 DeepLabV3+，ASPP 模块 | Dict {'out': ...} | ~40M |
| **U-Net++** | 密集跳跃连接，精细边界分割 | Tensor (B,1,H,W) | ~26M |

### 数据增强

训练时使用 `albumentations` 进行如下数据增强：

- 🔄 随机 90° 旋转 / 水平翻转 / 垂直翻转
- 🔍 随机位移、缩放、旋转（ShiftScaleRotate）
- ☀️ 随机亮度 / 对比度调整
- 🎨 色调 / 饱和度 / 明度微调
- 📐 ImageNet 归一化（mean/std）

---

## 🚀 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/wuying758/Satellite_building_segmentation.git
cd Satellite_building_segmentation
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 准备数据集

将 WHU Building Dataset 按上述结构放置于 `dataset/` 目录下。

### 4. 预览数据集

```bash
python scripts/visualize_data.py
```

---

## 🏋️ 训练

### U-Net++ 训练（推荐）

```bash
python scripts/train.py --model unetplusplus --epochs 50 --batch_size 8 --num_workers 0
```

### U-Net 从头训练

```bash
python scripts/train.py --model unet --epochs 50 --batch_size 8 --num_workers 0
```

### DeepLabV3+ 训练

```bash
python scripts/train.py --model deeplabv3 --epochs 50 --batch_size 4 --num_workers 0
```

**训练参数说明：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `unetplusplus` | 模型架构 (unet/deeplabv3/unetplusplus) |
| `--epochs` | `50` | 训练轮数 |
| `--batch_size` | `8` | 批次大小 |
| `--lr` | `1e-4` | 学习率 |
| `--num_workers` | `4` | 数据加载线程数 |
| `--save_dir` | `./checkpoints` | 模型保存目录 |

训练过程会自动：
- 保存每个 epoch 的临时 checkpoint（断点续训）
- 追踪并保存验证集 IoU 最优模型
- 训练结束后在测试集上最终评估

---

## 📊 评估与可视化

### 评估测试集

```bash
python scripts/eval.py --model unetplusplus --checkpoint ./checkpoints/best_unetplusplus.pth
```

### 预测可视化

评估脚本会自动生成以下可视化图：

**预测对比图**（原图 / Ground Truth / 预测概率热力图）：

![预测结果](pic/predictions.png)

*图：从左到右依次为原始卫星图像、Ground Truth 建筑标注、模型预测概率（热力图，越亮表示建筑概率越高）*

**二值对比图**（原图 / GT Mask / 二值化预测）：

![对比结果](pic/comparison.png)

*图：从左到右依次为原始卫星图像、Ground Truth 二值 mask、预测二值 mask*

---

## 📈 实验结果

使用 U-Net++ (ResNet50) 在测试集上的评估结果：

| 指标 | 数值 |
|------|------|
| **IoU** | 0.6124 |
| **Dice** | 0.7596 |
| **Precision** | 0.8426 |
| **Recall** | 0.6915 |
| **Accuracy** | 0.9945 |
| **F1 Score** | 0.7596 |

*注：精确率较高（84.26%）表明误检较少；召回率 69.15% 表明存在部分漏检，可通过更多迭代或数据增强进一步改善。*

---

## 📦 依赖环境

- Python 3.8+
- PyTorch 2.0+
- albumentations
- segmentation-models-pytorch
- opencv-python
- matplotlib
- tqdm
- PIL (pillow)

或直接安装：

```bash
pip install torch torchvision albumentations segmentation-models-pytorch opencv-python matplotlib tqdm pillow numpy
```

---

## 📄 许可证

本项目基于 **MIT License** 开源。详见 [LICENSE](LICENSE) 文件。

---

## 🙏 致谢

- [WHU Building Dataset](http://gpcv.whu.edu.cn/data/) - 武汉大学遥感数据集
- [segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch) - 预训练分割模型库
- [albumentations](https://github.com/albumentations-team/albumentations) - 图像增强库

---

<div align="center">
    <sub>If you find this project useful, please consider giving it a ⭐ Star!</sub>
</div>
