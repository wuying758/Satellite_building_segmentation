"""
建筑物语义分割训练脚本

功能：
    - 加载数据集和模型
    - 训练循环（训练 + 验证）
    - 自动保存最优模型
    - 记录训练日志

使用方法：
    python train.py --model unetplusplus --epochs 50 --batch_size 8
    python train.py --model unet --epochs 50 --batch_size 8
    python train.py --model deeplabv3 --epochs 50 --batch_size 4
"""

import os
import glob
import argparse
import time
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler

import numpy as np
from tqdm import tqdm

from dataset import get_dataloaders
from model import get_model
from utils import BCEDiceLoss, calculate_iou, MetricsTracker


# ----------------------------------------------------------------------------
# 1. 训练函数
# ----------------------------------------------------------------------------

def train_one_epoch(model: nn.Module, 
                    dataloader: torch.utils.data.DataLoader,
                    criterion: nn.Module,
                    optimizer: optim.Optimizer,
                    device: torch.device,
                    scaler: GradScaler) -> Tuple[float, float]:
    """
    训练一个 epoch（带 tqdm 进度条）
    
    返回:
        avg_loss, avg_iou
    """
    model.train()
    
    total_loss = 0.0
    total_iou = 0.0
    num_batches = 0
    
    # 使用 tqdm 包装 dataloader
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc='Training')
    
    for batch_idx, (images, masks) in pbar:
        # 数据移至 GPU
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        
        # 梯度清零
        optimizer.zero_grad()
        
        # 混合精度前向传播
        with autocast(device_type='cuda'):
            outputs = model(images)
            
            # 处理 DeepLabV3+ 的输出格式
            if isinstance(outputs, dict):
                outputs = outputs['out']
            
            loss = criterion(outputs, masks)
        
        # 反向传播
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # 计算指标
        total_loss += loss.item()
        total_iou += calculate_iou(outputs.detach(), masks)
        num_batches += 1
        
        # 更新进度条显示
        avg_loss = total_loss / num_batches
        avg_iou = total_iou / num_batches
        pbar.set_postfix({
            'Loss': f'{avg_loss:.4f}',
            'IoU': f'{avg_iou:.4f}'
        })
    
    # 关闭进度条
    pbar.close()
    
    avg_loss = total_loss / num_batches
    avg_iou = total_iou / num_batches
    
    return avg_loss, avg_iou


# ----------------------------------------------------------------------------
# 4. 验证函数
# ----------------------------------------------------------------------------

@torch.no_grad()
def validate(model: nn.Module,
             dataloader: torch.utils.data.DataLoader,
             criterion: nn.Module,
             device: torch.device) -> Tuple[float, float, dict]:
    """
    验证集评估（解决显存溢出问题）
    """
    model.eval()
    
    total_loss = 0.0
    total_iou = 0.0
    num_batches = 0
    
    # 使用 MetricsTracker 增量统计，避免大验证集 OOM
    tracker = MetricsTracker()
    
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc='Validating')

    for batch_idx, (images, masks) in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        
        # 混合精度推理
        with autocast(device_type='cuda'):
            outputs = model(images)
            
            if isinstance(outputs, dict):
                outputs = outputs['out']
            
            loss = criterion(outputs, masks)
        
        # 累加 Loss 和 单张图的均值 IoU
        total_loss += loss.item()
        total_iou += calculate_iou(outputs, masks)
        num_batches += 1
        
        # 二值化并增量统计 TP/FP/FN/TN
        pred_binary = (torch.sigmoid(outputs) > 0.5).float()
        tracker.update(pred_binary, masks)
    
    # 计算平均 Loss 和 IoU
    avg_loss = total_loss / num_batches
    avg_iou = total_iou / num_batches
    
    # 通过 MetricsTracker 计算最终指标
    metrics = tracker.get_metrics()
    
    return avg_loss, avg_iou, metrics
# ----------------------------------------------------------------------------
# 5. 主训练逻辑
# ----------------------------------------------------------------------------

def main():
    # 命令行参数
    parser = argparse.ArgumentParser(description='Building Segmentation Training')
    parser.add_argument('--model', type=str, default='unetplusplus',
                        choices=['unet', 'deeplabv3', 'unetplusplus'],
                        help='Model architecture (default: unetplusplus)')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=8, help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='模型保存目录')
    
    args = parser.parse_args()
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 数据加载
    print("\n[1] Loading datasets...")
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # 模型
    print(f"\n[2] Building model: {args.model}...")
    model = get_model(args.model, pretrained=True)
    model = model.to(device)
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # 损失函数
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    
    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    
    # 混合精度训练
    scaler = GradScaler()
    
    # 断点续训：尝试加载最新的 checkpoint
    start_epoch = 0
    checkpoint_pattern = f'tmp_checkpoint_epoch_*_bs_{args.batch_size}_{args.model}.pth'
    checkpoint_files = sorted(
        glob.glob(os.path.join(args.save_dir, checkpoint_pattern)),
        key=os.path.getmtime
    )
    
    if checkpoint_files:
        latest_checkpoint = checkpoint_files[-1]
        print(f"\n[2.5] Resuming from checkpoint: {latest_checkpoint}")
        ckpt = torch.load(latest_checkpoint, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt.get('epoch', 0)  # 从下一个 epoch 开始
        scheduler.step(start_epoch)  # 调整学习率
        print(f"     Loaded epoch {ckpt['epoch']}, continuing from epoch {start_epoch+1}")
    else:
        start_epoch = 0

    # 训练循环
    print(f"\n[3] Starting training for {args.epochs} epochs (from epoch {start_epoch})...")
    best_iou = 0.0
    
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch [{epoch+1}/{args.epochs}]")
        print(f"{'='*60}")
        
        # 训练
        start_time = time.time()
        train_loss, train_iou = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        train_time = time.time() - start_time
        
        save_path = os.path.join(args.save_dir, f'tmp_checkpoint_epoch_{epoch+1}_bs_{args.batch_size}_{args.model}.pth')
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_iou': best_iou,
            'args': vars(args)
        }, save_path)
        if os.path.exists(os.path.join(args.save_dir, f'tmp_checkpoint_epoch_{epoch}_bs_{args.batch_size}_{args.model}.pth')):
            os.remove(os.path.join(args.save_dir, f'tmp_checkpoint_epoch_{epoch}_bs_{args.batch_size}_{args.model}.pth'))
        print(f"  >>> Temporary checkpoint saved: {save_path}")

        # 验证
        val_loss, val_iou, val_metrics = validate(
            model, val_loader, criterion, device
        )
        
        # 学习率调整
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # 打印结果
        print(f"\n  Train Loss: {train_loss:.4f} | Train IoU: {train_iou:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val IoU:   {val_iou:.4f}")
        print(f"  Val Dice:   {val_metrics['dice']:.4f} | Precision: {val_metrics['precision']:.4f} | Recall: {val_metrics['recall']:.4f}")
        print(f"  LR: {current_lr:.6f} | Time: {train_time:.1f}s")
        
        # 保存最优模型
        if val_iou > best_iou:
            best_iou = val_iou
            best_save_path = os.path.join(args.save_dir, f'best_{args.model}.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_iou': best_iou,
                'args': vars(args)
            }, best_save_path)
            print(f"  >>> Best model saved! IoU: {best_iou:.4f}")

    # 测试集评估
    print(f"\n[4] Final evaluation on test set...")
    best_save_path = os.path.join(args.save_dir, f'best_{args.model}.pth')
    if os.path.exists(best_save_path):
        checkpoint = torch.load(best_save_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Loaded best model from epoch {checkpoint['epoch']} with Val IoU: {checkpoint['best_iou']:.4f}")
    else:
        print(f"  No best model found, using last epoch's model for testing.")

    test_loss, test_iou, test_metrics = validate(model, test_loader, criterion, device)
    print(f"  Test Loss: {test_loss:.4f} | Test IoU: {test_iou:.4f}")
    print(f"  Test Dice: {test_metrics['dice']:.4f} | Precision: {test_metrics['precision']:.4f} | Recall: {test_metrics['recall']:.4f}")
    
    print(f"\n{'='*60}")
    print(f"Training completed! Best Val IoU: {best_iou:.4f}")
    print(f"{'='*60}")
    

if __name__ == "__main__":
    main()