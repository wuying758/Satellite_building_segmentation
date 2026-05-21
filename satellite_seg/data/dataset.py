"""
卫星图像建筑物语义分割数据集加载模块
支持 .tif 格式读取、数据增强、训练/验证/测试划分
"""

import os
import glob
import random
from typing import Tuple, List, Optional

import numpy as np
import cv2
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2


# ----------------------------------------------------------------------------
# 1. 路径配置与常量
# ----------------------------------------------------------------------------

# 数据集根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(BASE_DIR, "dataset", "1. The cropped image data and raster labels")

# 子目录定义
TRAIN_DIR = os.path.join(DATA_ROOT, "train")
TRAIN_NO_DIR = os.path.join(DATA_ROOT, "train_no")
TEST_DIR = os.path.join(DATA_ROOT, "test")
TEST_NO_DIR = os.path.join(DATA_ROOT, "test_no")

# 图像和标注的子文件夹名
IMAGE_SUBDIR = "image"
LABEL_SUBDIR = "label"


# ----------------------------------------------------------------------------
# 2. 工具函数
# ----------------------------------------------------------------------------

def find_image_label_pairs(root_dir: str) -> List[Tuple[str, str]]:
    """
    扫描目录下的 image/ 和 label/ 子目录，返回 (image_path, label_path) 配对列表

    参数:
        root_dir: 数据子目录路径，如 train/ 或 test/

    返回:
        List[(img_path, lbl_path)]: 配对列表
    """
    image_dir = os.path.join(root_dir, IMAGE_SUBDIR)
    label_dir = os.path.join(root_dir, LABEL_SUBDIR)

    # 获取所有图片文件（支持 .tif, .tiff, .png, .jpg）
    image_extensions = ('*.tif', '*.tiff', '*.png', '*.jpg', '*.jpeg')
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(image_dir, ext)))

    # 按文件名排序，确保顺序一致
    image_paths = sorted(image_paths)

    pairs = []
    for img_path in image_paths:
        basename = os.path.basename(img_path)
        name_without_ext = os.path.splitext(basename)[0]

        # 尝试不同扩展名找到对应的标注文件
        label_extensions = ['.tif', '.tiff', '.png', '.jpg']
        lbl_path = None
        for lext in label_extensions:
            temp_path = os.path.join(label_dir, name_without_ext + lext)
            if os.path.exists(temp_path):
                lbl_path = temp_path
                break

        if lbl_path is not None:
            pairs.append((img_path, lbl_path))

    print(f"[Dataset] Scanning '{root_dir}': Found {len(pairs)} valid pairs.")
    return pairs


def read_image(path: str) -> np.ndarray:
    """
    读取图像文件，统一返回 RGB 格式 numpy 数组 (H, W, 3)

    优先使用 OpenCV 读取 .tif，失败时回退到 PIL

    参数:
        path: 图像文件路径

    返回:
        np.ndarray: RGB 图像，值域 [0, 255]，uint8
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)

    if img is None:
        img = np.array(Image.open(path).convert('RGB'))
        print(f"[Warning] OpenCV failed to read '{path}', using PIL instead.")
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return img


def read_label(path: str) -> np.ndarray:
    """
    读取标注 mask，返回单通道 numpy 数组 (H, W)

    建筑物标注像素值：非零表示建筑，零表示背景
    统一二值化为 0/1

    参数:
        path: 标注文件路径

    返回:
        np.ndarray: 单通道 mask，值域 {0, 1}，uint8
    """
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        mask = np.array(Image.open(path).convert('L'))

    mask = (mask > 0).astype(np.uint8)

    return mask


# ----------------------------------------------------------------------------
# 3. 数据增强定义
# ----------------------------------------------------------------------------

def get_train_augmentation() -> A.Compose:
    """
    训练集数据增强配置

    包含：翻转、旋转、缩放、亮度对比度调整、归一化

    返回:
        albumentations.Compose: 增强流水线
    """
    transform = A.Compose([
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=15,
            p=0.5
        ),
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.3
        ),
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=10,
            p=0.3
        ),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()

    ], additional_targets={'mask': 'mask'})

    return transform


def get_val_augmentation() -> A.Compose:
    """
    验证/测试集数据增强配置（仅归一化，不做空间变换）

    返回:
        albumentations.Compose: 最小化增强流水线
    """
    transform = A.Compose([
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ], additional_targets={'mask': 'mask'})

    return transform


# ----------------------------------------------------------------------------
# 4. PyTorch Dataset 类
# ----------------------------------------------------------------------------

class BuildingSegmentationDataset(Dataset):
    """
    建筑物语义分割数据集

    功能：
        - 读取 .tif/.png/.jpg 格式的卫星图像
        - 读取对应的二值分割标注
        - 应用数据增强（训练时）
        - 返回 (image_tensor, mask_tensor) 对

    参数:
        image_label_pairs: List[(img_path, lbl_path)] 配对列表
        transform: albumentations 增强流水线
    """

    def __init__(self, image_label_pairs: List[Tuple[str, str]], transform: Optional[A.Compose] = None):
        super().__init__()
        self.pairs = image_label_pairs
        self.transform = transform

    def __len__(self) -> int:
        """返回数据集样本总数"""
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取单个样本

        参数:
            idx: 样本索引

        返回:
            image: torch.Tensor, shape (3, H, W), dtype float32
            mask:  torch.Tensor, shape (1, H, W), dtype float32 (值域 {0, 1})
        """
        img_path, lbl_path = self.pairs[idx]

        image = read_image(img_path)
        mask = read_label(lbl_path)

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        else:
            to_tensor = __import__('torchvision.transforms', fromlist=['ToTensor']).ToTensor()
            image = to_tensor(image)
            mask = torch.from_numpy(mask).float()

        mask = mask.unsqueeze(0)

        return image, mask


# ----------------------------------------------------------------------------
# 5. 数据集构建与划分工具函数
# ----------------------------------------------------------------------------

def build_datasets(split_ratio: float = 0.2, seed: int = 42) -> Tuple[BuildingSegmentationDataset, BuildingSegmentationDataset, BuildingSegmentationDataset]:
    """
    构建训练、验证、测试数据集

    功能：
        1. 合并 train + train_no 为完整训练数据
        2. 从完整训练数据中按 split_ratio 划分出验证集
        3. 合并 test + test_no 为测试集

    参数:
        split_ratio: 训练集中划分出验证集的比例，默认 0.2（20%）
        seed: 随机种子，保证可复现

    返回:
        train_dataset: 训练集
        val_dataset:   验证集
        test_dataset:  测试集
    """
    train_pairs = []
    train_pairs.extend(find_image_label_pairs(TRAIN_DIR))
    train_pairs.extend(find_image_label_pairs(TRAIN_NO_DIR))

    test_pairs = []
    test_pairs.extend(find_image_label_pairs(TEST_DIR))
    test_pairs.extend(find_image_label_pairs(TEST_NO_DIR))

    print(f"[Dataset] Total training pairs: {len(train_pairs)}")
    print(f"[Dataset] Total test pairs: {len(test_pairs)}")

    random.seed(seed)
    random.shuffle(train_pairs)

    split_idx = int(len(train_pairs) * (1 - split_ratio))
    train_split = train_pairs[:split_idx]
    val_split = train_pairs[split_idx:]

    print(f"[Dataset] After split: Train={len(train_split)}, Val={len(val_split)}")

    train_dataset = BuildingSegmentationDataset(train_split, transform=get_train_augmentation())
    val_dataset = BuildingSegmentationDataset(val_split, transform=get_val_augmentation())
    test_dataset = BuildingSegmentationDataset(test_pairs, transform=get_val_augmentation())

    return train_dataset, val_dataset, test_dataset


def get_dataloaders(batch_size: int = 8, num_workers: int = 4, split_ratio: float = 0.2) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    构建 PyTorch DataLoader

    参数:
        batch_size: 批次大小
        num_workers: 数据加载线程数
        split_ratio: 验证集比例

    返回:
        train_loader, val_loader, test_loader
    """
    train_dataset, val_dataset, test_dataset = build_datasets(split_ratio=split_ratio)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader