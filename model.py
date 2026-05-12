"""
建筑物语义分割模型
支持三种架构：SimpleUNet (从头训练)、DeepLabV3+ (预训练)、U-Net++ (smp 预训练)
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
# 4. U-Net++ (smp) - 密集跳跃连接，适合精细边界分割
# ----------------------------------------------------------------------------

def get_unetplusplus_model(encoder_name: str = 'resnet50',
                           pretrained: bool = True) -> nn.Module:
    """
    获取 U-Net++ 模型（基于 segmentation_models.pytorch）
    
    参数:
        encoder_name: 编码器名称，支持 'resnet34', 'resnet50',
                      'efficientnet-b3', 'efficientnet-b4' 等
        pretrained: 是否使用 ImageNet 预训练编码器
    
    返回:
        model: smp UnetPlusPlus 模型
    
    特点:
        - 密集跳跃连接（nested skip pathways），对建筑物边界分割效果优于普通 UNet
        - 输出为 (B, 1, H, W) logits，与 SimpleUNet 格式一致
        - 支持数十种 encoder，可灵活切换
    """
    import segmentation_models_pytorch as smp
    
    model = smp.UnetPlusPlus(
        encoder_name=encoder_name,
        encoder_weights='imagenet' if pretrained else None,
        in_channels=3,
        classes=1,
    )
    
    return model


# ----------------------------------------------------------------------------
# 5. 模型工厂
# ----------------------------------------------------------------------------

# 支持的模型名称与配置映射
MODEL_REGISTRY = {
    'unet': {
        'builder': lambda pretrained: SimpleUNet(in_channels=3, out_channels=1),
        'description': 'SimpleUNet (从头训练，无预训练)',
        'output_format': 'tensor',  # 直接输出 (B, 1, H, W) logits
    },
    'deeplabv3': {
        'builder': lambda pretrained: get_deeplabv3_model(pretrained=pretrained),
        'description': 'DeepLabV3+ with ResNet50 (COCO 预训练)',
        'output_format': 'dict',  # 输出 dict，需取 ['out']
    },
    'unetplusplus': {
        'builder': lambda pretrained: get_unetplusplus_model(encoder_name='resnet50', pretrained=pretrained),
        'description': 'U-Net++ with ResNet50 (ImageNet 预训练)',
        'output_format': 'tensor',  # 直接输出 (B, 1, H, W) logits
    },
}


def get_model(model_name: str = 'unet', pretrained: bool = True) -> nn.Module:
    """
    获取建筑物分割模型
    
    Args:
        model_name: 模型名称，支持 'unet', 'deeplabv3', 'unetplusplus'
        pretrained: 是否使用预训练权重
    
    Returns:
        model: PyTorch 模型
    """
    if model_name not in MODEL_REGISTRY:
        available = ', '.join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model: {model_name}. Available: {available}")
    
    return MODEL_REGISTRY[model_name]['builder'](pretrained)


def get_model_output_format(model_name: str) -> str:
    """
    获取模型的输出格式
    
    Args:
        model_name: 模型名称
    
    Returns:
        'tensor' 或 'dict'
    """
    if model_name not in MODEL_REGISTRY:
        available = ', '.join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model: {model_name}. Available: {available}")
    
    return MODEL_REGISTRY[model_name]['output_format']


# ----------------------------------------------------------------------------
# 6. 测试
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    print("Testing models...")
    
    x = torch.randn(2, 3, 512, 512)
    
    # Test SimpleUNet
    print("\n[1] Testing SimpleUNet...")
    model = SimpleUNet(in_channels=3, out_channels=1)
    y = model(x)
    print(f"    Input:  {x.shape}")
    print(f"    Output: {y.shape}")
    print(f"    Params: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test DeepLabV3+
    print("\n[2] Testing DeepLabV3+...")
    model = get_deeplabv3_model(pretrained=False)
    y = model(x)['out']
    print(f"    Input:  {x.shape}")
    print(f"    Output: {y.shape}")
    print(f"    Params: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test U-Net++ (smp)
    print("\n[3] Testing U-Net++ (ResNet50, smp)...")
    model = get_unetplusplus_model(encoder_name='resnet50', pretrained=False)
    y = model(x)
    print(f"    Input:  {x.shape}")
    print(f"    Output: {y.shape}")
    print(f"    Params: {sum(p.numel() for p in model.parameters()):,}")
    
    # 打印模型注册表
    print("\n[4] Model Registry:")
    for name, config in MODEL_REGISTRY.items():
        print(f"    {name}: {config['description']} (output: {config['output_format']})")
    
    print("\nDone!")
