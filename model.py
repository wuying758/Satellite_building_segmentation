"""
建筑物语义分割模型
支持两种架构：SimpleUNet (从头训练) 和 DeepLabV3+ (预训练)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ----------------------------------------------------------------------------
# 1. 基础组件
# ----------------------------------------------------------------------------

class DoubleConv(nn.Module):
    """
    双重卷积块: Conv -> BN -> ReLU -> Conv -> BN -> ReLU
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


# ----------------------------------------------------------------------------
# 2. SimpleUNet - 经典UNet，适合从头训练
# ----------------------------------------------------------------------------

class SimpleUNet(nn.Module):
    """
    经典 UNet 架构
    
    Encoder: 4次下采样
    Decoder: 4次上采样，带跳跃连接
    """
    
    def __init__(self, in_channels: int = 3, out_channels: int = 1):
        super().__init__()
        
        # Encoder
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        
        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)
        
        # Decoder
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        
        self.out = nn.Conv2d(64, out_channels, 1)
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool4(e4))
        
        # Decoder with skip connections
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        
        return self.out(d1)


# ----------------------------------------------------------------------------
# 3. DeepLabV3+ - 使用预训练权重
# ----------------------------------------------------------------------------

def get_deeplabv3_model(pretrained: bool = True) -> nn.Module:
    """
    获取 DeepLabV3+ with ResNet50
    修改分类头为1类(建筑物)
    """
    from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
    
    weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
    model = deeplabv3_resnet50(weights=weights)
    
    # DeepLabV3 的分类器结构:
    # classifier = Sequential(
    #     Conv2d(2048, 512, 1),  # 第0层，输入通道2048
    #     BatchNorm2d(512),       # 第1层
    #     ReLU(),                 # 第2层
    #     Dropout(0.5),           # 第3层
    #     Conv2d(512, num_classes, 1)  # 第4层，输入512，输出num_classes
    # )
    
    # 修改分类器最后一层为二分类
    # 输入通道256(current classifier) -> 查看实际结构
    # 先打印实际结构确保修改正确
    in_channels = model.classifier[-1].in_channels
    model.classifier[-1] = nn.Conv2d(in_channels, 1, kernel_size=1)
    
    # 修改辅助分类器
    if hasattr(model, 'aux_classifier') and model.aux_classifier is not None:
        aux_in_channels = model.aux_classifier[-1].in_channels
        model.aux_classifier[-1] = nn.Conv2d(aux_in_channels, 1, kernel_size=1)
    
    return model


# ----------------------------------------------------------------------------
# 4. 模型工厂
# ----------------------------------------------------------------------------

def get_model(model_name: str = 'unet', pretrained: bool = True) -> nn.Module:
    """
    获取建筑物分割模型
    
    Args:
        model_name: 'unet' 或 'deeplabv3'
        pretrained: 是否使用预训练权重
    
    Returns:
        model: PyTorch 模型
    """
    if model_name == 'unet':
        return SimpleUNet(in_channels=3, out_channels=1)
    elif model_name == 'deeplabv3':
        return get_deeplabv3_model(pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ----------------------------------------------------------------------------
# 5. 测试
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    print("Testing models...")
    
    # Test SimpleUNet
    print("\n[1] Testing SimpleUNet...")
    model = SimpleUNet(in_channels=3, out_channels=1)
    x = torch.randn(2, 3, 512, 512)
    y = model(x)
    print(f"    Input:  {x.shape}")
    print(f"    Output: {y.shape}")
    
    # Test DeepLabV3+
    print("\n[2] Testing DeepLabV3+...")
    model = get_deeplabv3_model(pretrained=False)
    y = model(x)['out']
    print(f"    Input:  {x.shape}")
    print(f"    Output: {y.shape}")
    
    print("\nDone!")