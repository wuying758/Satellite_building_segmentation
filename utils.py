"""
公共工具模块：损失函数、评估指标、增量统计工具

功能：
    - 损失函数（DiceLoss, BCEDiceLoss）
    - 评估指标（IoU, Dice, Precision, Recall, Accuracy, F1）
    - MetricsTracker：大测试集安全的增量统计类
"""

import torch
import torch.nn as nn


# ----------------------------------------------------------------------------
# 1. 损失函数
# ----------------------------------------------------------------------------

class DiceLoss(nn.Module):
    """
    Dice Loss - 衡量分割重叠度
    
    公式：
        Dice = 2 * |A ∩ B| / (|A| + |B|)
        Loss = 1 - Dice
    
    对类别不平衡更鲁棒
    """
    
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        参数:
            inputs: 网络输出 (B, 1, H, W) - 未 sigmoid 的 logits
            targets: 标注 mask (B, 1, H, W) - 0/1
        
        返回:
            loss: scalar
        """
        # sigmoid 将 logits 转为概率
        inputs = torch.sigmoid(inputs)
        
        # 展平
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        # 计算 Dice
        intersection = (inputs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)
        
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """
    BCE + Dice 组合损失
    
    BCE 关注像素级分类准确性
    Dice 关注区域重叠度
    
    组合使用可平衡边界精度和区域完整性
    """
    
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(inputs, targets.float())
        dice_loss = self.dice(inputs, targets)
        
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


# ----------------------------------------------------------------------------
# 2. 评估指标
# ----------------------------------------------------------------------------

def calculate_iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """
    计算 IoU (Intersection over Union)
    
    参数:
        pred: 预测概率图 (B, 1, H, W)
        target: 标注 mask (B, 1, H, W)
        threshold: 二值化阈值
    
    返回:
        iou: float
    """
    # 二值化
    pred = (torch.sigmoid(pred) > threshold).float()
    target = target.float()
    
    # 计算交集和并集
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    
    # 避免除零
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    
    return (intersection / union).item()


def compute_metrics_from_confusion(tp: float, fp: float, fn: float, tn: float) -> dict:
    """
    从混淆矩阵的四个基础值计算所有分割指标
    
    参数:
        tp: 真正例
        fp: 假正例
        fn: 假负例
        tn: 真负例
    
    返回:
        dict: {iou, dice, precision, recall, accuracy, f1}
    """
    eps = 1e-8  # 防止除零
    
    iou = tp / (tp + fp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    
    return {
        'iou': iou,
        'dice': dice,
        'precision': precision,
        'recall': recall,
        'accuracy': accuracy,
        'f1': f1
    }


# ----------------------------------------------------------------------------
# 3. 增量统计工具（避免大测试集 OOM）
# ----------------------------------------------------------------------------

class MetricsTracker:
    """
    增量混淆矩阵统计器
    
    逐 batch 累加 TP/FP/FN/TN，无需将全部预测结果存入内存，
    适合大型验证集/测试集的评估。
    
    使用方法:
        tracker = MetricsTracker()
        for batch in dataloader:
            pred_binary = (torch.sigmoid(outputs) > 0.5).float()
            tracker.update(pred_binary, masks)
        metrics = tracker.get_metrics()
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """重置所有统计值"""
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0
    
    def update(self, pred_binary: torch.Tensor, target: torch.Tensor):
        """
        累加一个 batch 的统计值
        
        参数:
            pred_binary: 二值化预测 (B, 1, H, W)，值域 {0, 1}
            target: 标注 mask (B, 1, H, W)，值域 {0, 1}
        """
        pred_binary = pred_binary.float()
        target = target.float()
        
        self.tp += (pred_binary * target).sum().item()
        self.fp += (pred_binary * (1 - target)).sum().item()
        self.fn += ((1 - pred_binary) * target).sum().item()
        self.tn += ((1 - pred_binary) * (1 - target)).sum().item()
    
    def get_metrics(self) -> dict:
        """
        计算当前累加结果的所有指标
        
        返回:
            dict: {iou, dice, precision, recall, accuracy, f1}
        """
        return compute_metrics_from_confusion(self.tp, self.fp, self.fn, self.tn)
    
    def get_iou(self) -> float:
        """仅计算 IoU"""
        eps = 1e-8
        return self.tp / (self.tp + self.fp + self.fn + eps)