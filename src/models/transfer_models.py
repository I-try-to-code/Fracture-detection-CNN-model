"""
Transfer Learning Architectures for Fracture Detection: ResNet-50 and EfficientNet-B0
"""
import torch
import torch.nn as nn
from torchvision.models import (
    resnet50, ResNet50_Weights,
    efficientnet_b0, EfficientNet_B0_Weights
)

class ResNet50FractureModel(nn.Module):
    """
    ResNet-50 with Pretrained ImageNet Weights and Custom Binary Head.
    
    Architecture features:
    - 50 Deep Convolutional Layers with Residual Skip Connections.
    - Final feature map dimension: [B, 2048, 7, 7] (target layer: layer4 for Grad-CAM).
    - Classifier head: Dropout(0.3) -> Linear(2048 -> 1).
    """
    def __init__(self, pretrained=True, freeze_backbone=False, dropout_rate=0.3):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = resnet50(weights=weights)
        
        if freeze_backbone:
            print("Freezing ResNet-50 backbone weights (Feature Extractor mode)...")
            for param in self.backbone.parameters():
                param.requires_grad = False
                
        # Replace the 1000-class ImageNet fully-connected layer with our binary head
        in_features = self.backbone.fc.in_features # 2048
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 1)
        )
        
    def forward_features(self, x):
        """Extracts spatial feature maps from layer4 for Grad-CAM visualization."""
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        return x
        
    def forward(self, x):
        return self.backbone(x)

class EfficientNetB0FractureModel(nn.Module):
    """
    EfficientNet-B0 with Pretrained ImageNet Weights and Custom Binary Head.
    
    Architecture features:
    - Compound Scaling with Inverted Residual Blocks (MBConv) and Squeeze-and-Excitation.
    - Final feature map dimension: [B, 1280, 7, 7] (target layer: features[8] for Grad-CAM).
    - Lightweight (~5.3M parameters vs 25.6M in ResNet-50).
    - Classifier head: Dropout(0.3) -> Linear(1280 -> 1).
    """
    def __init__(self, pretrained=True, freeze_backbone=False, dropout_rate=0.3):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)
        
        if freeze_backbone:
            print("Freezing EfficientNet-B0 backbone weights (Feature Extractor mode)...")
            for param in self.backbone.parameters():
                param.requires_grad = False
                
        # Replace the 1000-class classifier head with our binary head
        in_features = self.backbone.classifier[1].in_features # 1280
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 1)
        )
        
    def forward_features(self, x):
        """Extracts spatial feature maps from the final MBConv block for Grad-CAM."""
        return self.backbone.features(x)
        
    def forward(self, x):
        return self.backbone(x)

def get_transfer_model(architecture="resnet50", pretrained=True, freeze_backbone=False, dropout=0.3):
    arch_lower = architecture.lower()
    if "resnet" in arch_lower:
        return ResNet50FractureModel(pretrained=pretrained, freeze_backbone=freeze_backbone, dropout_rate=dropout)
    elif "efficientnet" in arch_lower:
        return EfficientNetB0FractureModel(pretrained=pretrained, freeze_backbone=freeze_backbone, dropout_rate=dropout)
    else:
        raise ValueError(f"Unsupported transfer learning architecture: {architecture}")

if __name__ == "__main__":
    print("Testing Transfer Learning Models...")
    
    # 1. Test ResNet-50
    resnet = get_transfer_model("resnet50", pretrained=False)
    resnet_params = sum(p.numel() for p in resnet.parameters())
    print(f"ResNet-50 Parameters: {resnet_params:,}")
    
    dummy_x = torch.randn(2, 3, 224, 224)
    out_res = resnet(dummy_x)
    print(f"ResNet-50 Forward Pass Shape: {out_res.shape} (Expected: [2, 1])")
    
    # 2. Test EfficientNet-B0
    effnet = get_transfer_model("efficientnet_b0", pretrained=False)
    effnet_params = sum(p.numel() for p in effnet.parameters())
    print(f"\nEfficientNet-B0 Parameters: {effnet_params:,}")
    out_eff = effnet(dummy_x)
    print(f"EfficientNet-B0 Forward Pass Shape: {out_eff.shape} (Expected: [2, 1])")
    
    print(f"\nParameter Reduction: EfficientNet is {(1 - effnet_params/resnet_params)*100:.1f}% smaller than ResNet-50!")
