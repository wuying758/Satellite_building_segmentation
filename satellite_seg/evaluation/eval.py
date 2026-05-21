"""
评估与可视化模块
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import torch
import torch.nn as nn
from torch.amp import autocast

from satellite_seg.metrics import MetricsTracker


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

            pred_binary = (torch.sigmoid(outputs) > 0.5).float()
            tracker.update(pred_binary, masks)

            if (i + 1) % 10 == 0:
                print(f"  Batch [{i+1}/{len(dataloader)}]")

    metrics = tracker.get_metrics()

    return metrics


def visualize_predictions(model: nn.Module,
                          dataset,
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

    indices = np.random.choice(len(dataset), size=min(num_samples, len(dataset)), replace=False)

    fig = plt.figure(figsize=(15, 3 * num_samples))
    gs = GridSpec(num_samples, 3, figure=fig)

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