"""
数据集可视化脚本
读取每个数据集（train, val, test）的一个样本并显示
"""

import os
import glob
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def read_image(path):
    """读取图像并转为 RGB"""
    img = Image.open(path).convert('RGB')
    return np.array(img)


def read_mask(path):
    """读取 mask 并转为灰度"""
    mask = Image.open(path).convert('L')
    return np.array(mask)


def find_sample(data_dir, idx=0):
    """从数据目录中找到第 idx 个样本"""
    image_dir = os.path.join(data_dir, "image")
    label_dir = os.path.join(data_dir, "label")
    
    # 获取所有图像
    image_files = sorted(glob.glob(os.path.join(image_dir, "*.tif")))
    
    if idx >= len(image_files):
        idx = 0
    
    img_path = image_files[idx]
    basename = os.path.basename(img_path)
    name_without_ext = os.path.splitext(basename)[0]
    
    # 找到对应的 mask
    mask_extensions = ['.tif', '.tiff', '.png', '.jpg']
    mask_path = None
    for ext in mask_extensions:
        temp = os.path.join(label_dir, name_without_ext + ext)
        if os.path.exists(temp):
            mask_path = temp
            break
    
    return img_path, mask_path, basename


def main():
    # 数据集根目录
    data_root = r"D:\satelite\Satellite dataset Ⅱ (East Asia)\1. The cropped image data and raster labels"
    
    # 定义三个数据集
    datasets = {
        'Train': os.path.join(data_root, "train"),
        'Val': os.path.join(data_root, "test"),  # 这里用test作为val的示例
        'Test': os.path.join(data_root, "test")
    }
    
    # 创建大图
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    fig.suptitle('WHU Building Dataset Samples', fontsize=16, y=0.995)
    
    for row_idx, (dataset_name, dataset_dir) in enumerate(datasets.items()):
        print(f"\n[{dataset_name}] Reading from: {dataset_dir}")
        
        # 读取样本
        img_path, mask_path, basename = find_sample(dataset_dir, idx=0)
        print(f"  Image: {basename}")
        print(f"  Mask:  {os.path.basename(mask_path) if mask_path else 'NOT FOUND'}")
        
        # 读取数据
        image = read_image(img_path)
        print(f"  Image shape: {image.shape}, dtype: {image.dtype}")
        
        # 显示原图
        axes[row_idx, 0].imshow(image)
        axes[row_idx, 0].set_title(f'{dataset_name}\nSatellite Image', fontsize=10)
        axes[row_idx, 0].axis('off')
        
        if mask_path:
            mask = read_mask(mask_path)
            print(f"  Mask shape: {mask.shape}, dtype: {mask.dtype}")
            print(f"  Mask unique values: {np.unique(mask)}")
            
            # 显示原图+mask叠加
            overlay = image.copy()
            overlay[mask > 0] = [255, 0, 0]  # 建筑物标红
            
            axes[row_idx, 1].imshow(overlay)
            axes[row_idx, 1].set_title('Image + Building Overlay', fontsize=10)
            axes[row_idx, 1].axis('off')
            
            # 显示 mask
            axes[row_idx, 2].imshow(mask, cmap='gray')
            axes[row_idx, 2].set_title('Building Mask', fontsize=10)
            axes[row_idx, 2].axis('off')
    
    plt.tight_layout()
    
    # 保存
    save_path = 'dataset_samples.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n{'='*50}")
    print(f"Visualization saved to: {save_path}")
    print(f"{'='*50}")
    
    # 显示
    plt.show()


if __name__ == "__main__":
    main()