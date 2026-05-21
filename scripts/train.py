"""
建筑物语义分割训练脚本

使用方法：
    python scripts/train.py --model unetplusplus --epochs 50 --batch_size 8
    python scripts/train.py --model unet --epochs 50 --batch_size 8
    python scripts/train.py --model deeplabv3 --epochs 50 --batch_size 4
"""

import os
import glob
import argparse
import time

import torch
import torch.optim as optim
from torch.amp import GradScaler

from satellite_seg.data import get_dataloaders
from satellite_seg.models import get_model
from satellite_seg.losses import BCEDiceLoss
from satellite_seg.trainer import train_one_epoch, validate


def main():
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

    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("\n[1] Loading datasets...")
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    print(f"\n[2] Building model: {args.model}...")
    model = get_model(args.model, pretrained=True)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    scaler = GradScaler()

    # 断点续训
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
        start_epoch = ckpt.get('epoch', 0)
        scheduler.step(start_epoch)
        print(f"     Loaded epoch {ckpt['epoch']}, continuing from epoch {start_epoch+1}")

    print(f"\n[3] Starting training for {args.epochs} epochs (from epoch {start_epoch})...")
    best_iou = 0.0

    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch [{epoch+1}/{args.epochs}]")
        print(f"{'='*60}")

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

        val_loss, val_iou, val_metrics = validate(
            model, val_loader, criterion, device
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        print(f"\n  Train Loss: {train_loss:.4f} | Train IoU: {train_iou:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val IoU:   {val_iou:.4f}")
        print(f"  Val Dice:   {val_metrics['dice']:.4f} | Precision: {val_metrics['precision']:.4f} | Recall: {val_metrics['recall']:.4f}")
        print(f"  LR: {current_lr:.6f} | Time: {train_time:.1f}s")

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