"""
Custom 4-Stage Convolutional Neural Network (Baseline Model from First Principles)
"""
import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    """
    Standard Conv-BN-ReLU-Pool block.
    - Conv2d: Learns spatial feature filters.
    - BatchNorm2d: Normalizes activations to stabilize and accelerate convergence.
    - ReLU: Introduces non-linearity (max(0, x)).
    - MaxPool2d: Downsamples spatial dimensions by 2x, increasing receptive field.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
    def forward(self, x):
        return self.block(x)

class BaselineFractureCNN(nn.Module):
    """
    4-Stage Baseline CNN for Binary Fracture Classification.
    
    Architecture:
    Input: [B, 3, 224, 224]
      Stage 1: ConvBlock(3   -> 32)  -> Output: [B, 32,  112, 112]
      Stage 2: ConvBlock(32  -> 64)  -> Output: [B, 64,   56,  56]
      Stage 3: ConvBlock(64  -> 128) -> Output: [B, 128,  28,  28]
      Stage 4: ConvBlock(128 -> 256) -> Output: [B, 256,  14,  14] (Grad-CAM target layer)
      Global Pooling: AdaptiveAvgPool2d((1, 1)) -> Output: [B, 256, 1, 1]
      Head: Dropout(0.3) -> Linear(256 -> 1)   -> Output: [B, 1] (Raw Logit)
    """
    def __init__(self, in_channels=3, num_classes=1, dropout_rate=0.3):
        super().__init__()
        
        # Feature Extractor Stages
        self.stage1 = ConvBlock(in_channels, 32)
        self.stage2 = ConvBlock(32, 64)
        self.stage3 = ConvBlock(64, 128)
        self.stage4 = ConvBlock(128, 256)
        
        # Global Average Pooling (Resolution agnostic, 0 learned params)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Binary Classifier Head
        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(256, num_classes)
        
    def forward_features(self, x):
        """Extracts spatial feature maps up to the final convolutional stage."""
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x
        
    def forward(self, x):
        # 1. Feature extraction
        features = self.forward_features(x) # [B, 256, 14, 14]
        
        # 2. Global spatial collapse
        pooled = self.global_pool(features) # [B, 256, 1, 1]
        pooled = torch.flatten(pooled, 1)   # [B, 256]
        
        # 3. Regularization & Projection to Logit
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)    # [B, 1]
        return logits

def get_baseline_cnn():
    return BaselineFractureCNN()

if __name__ == "__main__":
    model = get_baseline_cnn()
    print("Baseline Fracture CNN Architecture:")
    print(model)
    
    # Calculate parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    
    # Test forward pass with dummy tensor
    dummy_input = torch.randn(4, 3, 224, 224)
    out_logits = model(dummy_input)
    print(f"\nForward pass successful!")
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {out_logits.shape} (Expected: [4, 1])")
