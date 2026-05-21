"""
评估指标模块：IoU, Dice, Precision, Recall, Accuracy, F1
以及大测试集安全的增量统计工具 MetricsTracker
"""

import torch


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
    pred = (torch.sigmoid(pred) > threshold).float()
    target = target.float()

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection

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
    eps = 1e-8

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