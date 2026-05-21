"""
损失函数模块：DiceLoss 和 BCEDiceLoss
"""

import torch
import torch.nn as nn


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
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)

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