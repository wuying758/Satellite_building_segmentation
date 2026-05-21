"""
训练与验证逻辑模块
"""

import time
from typing import Tuple

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler

from tqdm import tqdm

from satellite_seg.metrics import calculate_iou, MetricsTracker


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

    tracker = MetricsTracker()

    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc='Validating')

    for batch_idx, (images, masks) in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with autocast(device_type='cuda'):
            outputs = model(images)

            if isinstance(outputs, dict):
                outputs = outputs['out']

            loss = criterion(outputs, masks)

        total_loss += loss.item()
        total_iou += calculate_iou(outputs, masks)
        num_batches += 1

        pred_binary = (torch.sigmoid(outputs) > 0.5).float()
        tracker.update(pred_binary, masks)

    pbar.close()

    avg_loss = total_loss / num_batches
    avg_iou = total_iou / num_batches
    metrics = tracker.get_metrics()

    return avg_loss, avg_iou, metrics


def train_one_epoch(model: nn.Module,
                    dataloader: torch.utils.data.DataLoader,
                    criterion: nn.Module,
                    optimizer: torch.optim.Optimizer,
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

    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc='Training')

    for batch_idx, (images, masks) in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad()

        with autocast(device_type='cuda'):
            outputs = model(images)

            if isinstance(outputs, dict):
                outputs = outputs['out']

            loss = criterion(outputs, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_iou += calculate_iou(outputs.detach(), masks)
        num_batches += 1

        avg_loss = total_loss / num_batches
        avg_iou = total_iou / num_batches
        pbar.set_postfix({
            'Loss': f'{avg_loss:.4f}',
            'IoU': f'{avg_iou:.4f}'
        })

    pbar.close()

    avg_loss = total_loss / num_batches
    avg_iou = total_iou / num_batches

    return avg_loss, avg_iou