import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d
from transformers import SwinModel, SwinConfig
import timm 
from torchvision.models import efficientnet_v2_s , ConvNeXt

# 1. Dynamic Convolution 
class DynamicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        attn = self.attention(x)  # (B, C, 1, 1)
        dynamic_weight = self.weight * attn
        return F.conv2d(x, dynamic_weight, padding=self.kernel_size//2)

# 2. Squeeze-and-Excitation (SE) Block 
class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.ReLU(),
            nn.Linear(channel // reduction, channel),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

# 3. Hybrid Backbone 
class HybridBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        # CNN Backbone (EfficientNet)
        self.cnn = efficientnet_v2_s(pretrained=True).features
        
        # Swin Transformer Backbone (Modified Configuration)
        config = SwinConfig(
            image_size=224,
            patch_size=4,
            embed_dim=2048,  # Increased from 128 to better match CNN
            depths=[2, 2, 6, 2],  # Reduced depth for memory efficiency
            num_heads=[4, 8, 16, 32],
            num_channels=3,
            window_size=7
        )
        self.swin = SwinModel(config)
        
        # Channel adjustment layers
        self.cnn_channel_adjust = nn.Conv2d(1280, 512, 1)  # EfficientNet output
        self.swin_channel_adjust = nn.Conv2d(2048, 512, 1)   # Swin output now matches embed_dim
        
        # Feature fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(512 + 512, 512, 3, padding=1),  # Simpler than DynamicConv for stability
            nn.GroupNorm(32, 512),
            nn.ReLU()
        )
        
        # Adaptive pooling
        self.adaptive_pool = nn.AdaptiveAvgPool2d((20, 20))  # Fixed output size

    def forward(self, x):
        # CNN Features
        cnn_features = self.cnn(x)
        cnn_features = self.cnn_channel_adjust(cnn_features)
        
        # Swin Features
        swin_output = self.swin(x)
        swin_features = swin_output.last_hidden_state
        
        # Reshape Swin output to spatial dimensions
        b, n, c = swin_features.shape
        h = w = int(n ** 0.5)
        swin_features = swin_features.permute(0, 2, 1).view(b, c, h, w)
        swin_features = self.swin_channel_adjust(swin_features)
        
        # Ensure both features have same spatial dimensions
        if cnn_features.shape[-2:] != swin_features.shape[-2:]:
            swin_features = F.interpolate(swin_features, 
                                        size=cnn_features.shape[-2:],
                                        mode='bilinear',
                                        align_corners=False)
        
        # Final fusion
        combined = torch.cat([cnn_features, swin_features], dim=1)
        fused_features = self.fusion(combined)
        return self.adaptive_pool(fused_features)  # Fixed output size


# 4. Tracking Head (FairMOT-style) 
class TrackingHead(nn.Module):
    def __init__(self, feat_dim=2048, reid_dim=128):
        super().__init__()
        self.reid_conv = nn.Conv2d(feat_dim, reid_dim, 1)
        self.bbox_conv = nn.Conv2d(feat_dim, 4, 1)
        self.id_classifier = nn.Linear(reid_dim, 1000)  # Assume 1000 IDs max

    def forward(self, x):
        reid_feats = self.reid_conv(x)  # (B, 128, H, W)
        bbox_preds = self.bbox_conv(x)   # (B, 4, H, W)
        return reid_feats, bbox_preds

# 5. Full HybridDet 2.0 Model 
class HybridDet2(nn.Module):
    def __init__(self, num_classes=20, tracking=True):
        super().__init__()
        self.backbone = HybridBackbone()
        self.num_classes = num_classes
        self.tracking = tracking
        
        # Detection head
        self.det_head = nn.Sequential(
            nn.Conv2d(512, 2048, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(2048, num_classes + 4, 1)
        )
        
        # Tracking head
        if tracking:
            self.track_head = nn.Sequential(
                nn.Conv2d(512, 128, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(128, 128, 1)
            )

    def forward(self, x):
        features = self.backbone(x)
        
        # Detection outputs
        det_output = self.det_head(features)
        b, c, h, w = det_output.shape
        det_output = det_output.view(b, self.num_classes + 4, h * w).permute(0, 2, 1)
        
        # Tracking outputs
        if self.tracking:
            track_output = self.track_head(features)
            return det_output, track_output
        
        return det_output