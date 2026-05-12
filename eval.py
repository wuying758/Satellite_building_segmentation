"""
建筑物语义分割评估与可视化脚本

功能：
    - 加载训练好的模型
    - 对测试集进行评估
    - 生成可视化对比图（原图、Ground Truth、Prediction）
    - 计算详细的性能指标

使用方法：
    python eval.py --model unetplusplus --checkpoint ./checkpoints/best_unetplusplus.pth
    python eval.py --model unet --checkpoint ./checkpoints/best_unet.pth
    python eval.py --model deeplabv3 --checkpoint ./checkpoints/best_deeplabv3.pth
"""

import os
import argparse
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.amp import autocast

import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from dataset import get_dataloaders, BuildingSegmentationDataset, get_val_augmentation
from model import get_model
from utils import MetricsTracker


# ----------------------------------------------------------------------------
# 1. 模型评估（使用增量统计，避免大测试集 OOM）
# ----------------------------------------------------------------------------

def evaluate_model(model: nn.Module, dataloader: torch.utils.data.DataLoader, device: torch.device) -> dict:
    """
    在数据集上评估模型性能（使用 MetricsTracker 增量统计，避免 OOM）
    
    参数:
        model: 训练好的模型
        dataloader: 数据加载器
        device: 计算设备 (cuda/cpu)
    
    返回:
        metrics: 综合评估指标
    """
    model.eval()
    
    tracker = MetricsTracker()
    
    print("[Eval] Running evaluation...")
    with torch.no_grad():
        for i, (images, masks) in enumerate(dataloader):
            images = images.to(device)
            masks = masks.to(device)
            
            with autocast(device_type='cuda'):
                outputs = model(images)
                
                if isinstance(outputs, dict):
                    outputs = outputs['out']
            
            # 二值化并统计
            pred_binary = (torch.sigmoid(outputs) > 0.5).float()
            tracker.update(pred_binary, masks)
            
            # 打印进度
            if (i + 1) % 10 == 0:
                print(f"  Batch [{i+1}/{len(dataloader)}]")
    
    # 计算最终指标
    metrics = tracker.get_metrics()
    
    return metrics


# ----------------------------------------------------------------------------
# 2. 可视化
# ----------------------------------------------------------------------------

def visualize_predictions(model: nn.Module, 
                          dataset: BuildingSegmentationDataset, 
                          device: torch.device,
                          num_samples: int = 5,
                          save_dir: str = './results') -> None:
    """
    可视化模型预测结果
    
    生成对比图（原图 / Ground Truth / Prediction）
    
    参数:
        model: 训练好的模型
        dataset: 数据集
        device: 计算设备
        num_samples: 可视化样本数
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    
    # 随机选择样本
    indices = np.random.choice(len(dataset), size=min(num_samples, len(dataset)), replace=False)
    
    fig = plt.figure(figsize=(15, 3 * num_samples))
    gs = GridSpec(num_samples, 3, figure=fig)
    
    for i, idx in enumerate(indices):
        image, mask = dataset[idx]
        
        # 添加 batch 维度并移到 GPU
        image_batch = image.unsqueeze(0).to(device)
        
        with torch.no_grad():
            with autocast(device_type='cuda'):
                output = model(image_batch)
                if isinstance(output, dict):
                    output = output['out']
                
                pred = torch.sigmoid(output)
        
        # 转为 CPU numpy
        image_np = image.permute(1, 2, 0).cpu().numpy()
        mask_np = mask.squeeze().cpu().numpy()
        pred_np = pred.squeeze().cpu().numpy()
        
        # 反归一化图像（近似）
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_np = image_np * std + mean
        image_np = np.clip(image_np, 0, 1)
        
        # 绘制
        ax1 = fig.add_subplot(gs[i, 0])
        ax1.imshow(image_np)
        ax1.set_title('Image' if i == 0 else '')
        ax1.axis('off')
        
        ax2 = fig.add_subplot(gs[i, 1])
        ax2.imshow(mask_np, cmap='gray')
        ax2.set_title('Ground Truth' if i == 0 else '')
        ax2.axis('off')
        
        ax3 = fig.add_subplot(gs[i, 2])
        ax3.imshow(pred_np, cmap='jet', vmin=0, vmax=1)
        ax3.set_title('Prediction' if i == 0 else '')
        ax3.axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'predictions.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[Eval] Visualizations saved to {save_path}")
    
    # 另外保存单独的对比图
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i, idx in enumerate(indices):
        image, mask = dataset[idx]
        image_batch = image.unsqueeze(0).to(device)
        
        with torch.no_grad():
            with autocast(device_type='cuda'):
                output = model(image_batch)
                if isinstance(output, dict):
                    output = output['out']
                pred = torch.sigmoid(output)
        
        image_np = image.permute(1, 2, 0).cpu().numpy()
        mask_np = mask.squeeze().cpu().numpy()
        pred_np = pred.squeeze().cpu().numpy()
        
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_np = image_np * std + mean
        image_np = np.clip(image_np, 0, 1)
        
        axes[i, 0].imshow(image_np)
        axes[i, 0].set_title('Satellite Image')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(mask_np, cmap='gray')
        axes[i, 1].set_title('Building Mask (GT)')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(pred_np > 0.5, cmap='gray')
        axes[i, 2].set_title('Building Prediction')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'comparison.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"[Eval] Comparison saved to {save_path}")


# ----------------------------------------------------------------------------
# 3. 主函数
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Building Segmentation Evaluation')
    parser.add_argument('--model', type=str, default='unetplusplus',
                        choices=['unet', 'deeplabv3', 'unetplusplus'],
                        help='Model architecture (default: unetplusplus)')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--num_viz', type=int, default=5,
                        help='Number of samples to visualize')
    parser.add_argument('--save_dir', type=str, default='./results',
                        help='Directory to save results')
    
    args = parser.parse_args()
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载模型
    print(f"\n[1] Loading model: {args.model}...")
    model = get_model(args.model, pretrained=False)
    
    # 加载权重
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"  Loaded from: {args.checkpoint}")
    print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"  Best IoU: {checkpoint.get('best_iou', 'unknown')}")
    
    # 数据加载
    print("\n[2] Loading test dataset...")
    _, _, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # 评估
    print("\n[3] Evaluating on test set...")
    metrics = evaluate_model(model, test_loader, device)
    
    # 打印结果
    print(f"\n{'='*60}")
    print("Evaluation Results:")
    print(f"{'='*60}")
    print(f"  IoU:        {metrics['iou']:.4f}")
    print(f"  Dice:       {metrics['dice']:.4f}")
    print(f"  Precision:  {metrics['precision']:.4f}")
    print(f"  Recall:     {metrics['recall']:.4f}")
    print(f"  Accuracy:   {metrics['accuracy']:.4f}")
    print(f"  F1 Score:   {metrics['f1']:.4f}")
    print(f"{'='*60}")
    
    # 可视化
    print("\n[4] Generating visualizations...")
    # 获取测试集用于可视化
    from dataset import find_image_label_pairs, DATA_ROOT, TEST_DIR, TEST_NO_DIR
    test_pairs = []
    test_pairs.extend(find_image_label_pairs(TEST_DIR))
    test_pairs.extend(find_image_label_pairs(TEST_NO_DIR))
    test_dataset = BuildingSegmentationDataset(test_pairs, transform=get_val_augmentation())
    
    visualize_predictions(model, test_dataset, device, args.num_viz, args.save_dir)
    
    # 保存指标到文件
    metrics_path = os.path.join(args.save_dir, 'metrics.txt')
    with open(metrics_path, 'w') as f:
        f.write(f"Model: {args.model}\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"\n")
        f.write(f"IoU:        {metrics['iou']:.4f}\n")
        f.write(f"Dice:       {metrics['dice']:.4f}\n")
        f.write(f"Precision:  {metrics['precision']:.4f}\n")
        f.write(f"Recall:     {metrics['recall']:.4f}\n")
        f.write(f"Accuracy:   {metrics['accuracy']:.4f}\n")
        f.write(f"F1 Score:   {metrics['f1']:.4f}\n")
    
    print(f"\n[5] Metrics saved to {metrics_path}")
    print("Done!")


if __name__ == "__main__":
    main()