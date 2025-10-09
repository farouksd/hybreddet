import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d
from transformers import SwinModel, SwinConfig
import timm 
from torchvision.models import efficientnet_v2_s

# ========== IMPROVED DYNAMIC CONV ==========
class DynamicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        
        # Original weight initialization
        # self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        
        # Improved: Xavier initialization with gain calculation
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        nn.init.xavier_uniform_(self.weight, gain=nn.init.calculate_gain('relu'))
        
        # Original attention
        # self.attention = nn.Sequential(
        #     nn.AdaptiveAvgPool2d(1),
        #     nn.Conv2d(in_channels, out_channels, 1),
        #     nn.Sigmoid()
        # )
        
        # Improved attention with multi-head mechanism
        self.num_heads = 4
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels * self.num_heads, 1),
            nn.Sigmoid(),
            nn.Unflatten(1, (self.num_heads, out_channels))
        )

    def forward(self, x):
        # Original forward
        # attn = self.attention(x)  # (B, C, 1, 1)
        # dynamic_weight = self.weight * attn
        # return F.conv2d(x, dynamic_weight, padding=self.kernel_size//2)
        
        # Improved multi-head attention
        attn = self.attention(x)  # (B, num_heads, C, 1, 1)
        dynamic_weights = self.weight.unsqueeze(0) * attn.unsqueeze(2)  # (B, num_heads, C, Cin, K, K)
        dynamic_weights = dynamic_weights.mean(dim=1)  # Average over heads
        return F.conv2d(x, dynamic_weights, padding=self.kernel_size//2)

# ========== IMPROVED SE BLOCK ==========
class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # Original FC layers
        # self.fc = nn.Sequential(
        #     nn.Linear(channel, channel // reduction),
        #     nn.ReLU(),
        #     nn.Linear(channel // reduction, channel),
        #     nn.Sigmoid()
        # )
        
        # Improved with LayerNorm and GELU
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.LayerNorm(channel // reduction),
            nn.GELU(),
            nn.Linear(channel // reduction, channel),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

# ========== HYBRID BACKBONE WITH IMPROVEMENTS ==========
class HybridBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Original CNN Backbone (EfficientNet)
        # self.cnn = efficientnet_v2_s(pretrained=True).features
        
        # Improved CNN Backbone (ConvNeXt with feature pyramid)
        self.cnn = timm.create_model('convnext_tiny', pretrained=True, features_only=True)
        # Use Swin-Tinya
        config = SwinConfig(
            image_size=224,
            patch_size=4,
            embed_dim=96,
            depths=[2, 2, 6, 2],
            num_heads=[3, 6, 12, 24],
            num_channels=3,
            window_size=7,
            use_checkpoint=True
        )
        self.swin = SwinModel(config)
        self.cnn_channel_adjust = nn.Conv2d(192, 64, 1)  # Last ConvNeXt-Tiny feat
        self.swin_channel_adjust = nn.Conv2d(96, 64, 1)
        self.fusion = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU()
        )
    def forward(self, x):
        cnn_feat = self.cnn(x)[-1]
        cnn_feat = self.cnn_channel_adjust(cnn_feat)
        swin_feat = self.swin(x).last_hidden_state
        b, n, c = swin_feat.shape
        h = w = int(n ** 0.5)
        swin_feat = swin_feat.permute(0, 2, 1).view(b, c, h, w)
        swin_feat = self.swin_channel_adjust(swin_feat)
        if cnn_feat.shape[-2:] != swin_feat.shape[-2:]:
            swin_feat = F.interpolate(swin_feat, size=cnn_feat.shape[-2:], mode='bilinear')
        fused = self.fusion(torch.cat([cnn_feat, swin_feat], dim=1))
        return fused

# ========== IMPROVED TRACKING HEAD ==========
class TrackingHead(nn.Module):
    def __init__(self, feat_dim=2048, reid_dim=128):
        super().__init__()
        
        # Original reid and bbox convs
        # self.reid_conv = nn.Conv2d(feat_dim, reid_dim, 1)
        # self.bbox_conv = nn.Conv2d(feat_dim, 4, 1)
        
        # Improved with transformer-based tracking
        self.reid_proj = nn.Sequential(
            nn.Conv2d(feat_dim, reid_dim * 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(reid_dim * 2, reid_dim, 1)
        )
        
        self.bbox_proj = nn.Sequential(
            nn.Conv2d(feat_dim, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 4, 1)
        )
        
        # Original ID classifier
        # self.id_classifier = nn.Linear(reid_dim, 1000)
        
        # Improved memory-augmented classifier
        self.memory_size = 1000
        self.memory_bank = nn.Parameter(torch.randn(self.memory_size, reid_dim))
        self.memory_norm = nn.LayerNorm(reid_dim)
        
        # Temporal attention
        self.temporal_attn = nn.MultiheadAttention(reid_dim, num_heads=4, batch_first=True)

    def forward(self, x, prev_features=None):
        # Original forward
        # reid_feats = self.reid_conv(x)  # (B, 128, H, W)
        # bbox_preds = self.bbox_conv(x)   # (B, 4, H, W)
        # return reid_feats, bbox_preds
        
        # Improved forward
        b, _, h, w = x.shape
        
        # REID features
        reid_feats = self.reid_proj(x)  # (B, D, H, W)
        reid_feats = reid_feats.permute(0, 2, 3, 1).reshape(b, h*w, -1)  # (B, N, D)
        
        # Temporal attention if previous features available
        if prev_features is not None:
            reid_feats, _ = self.temporal_attn(
                reid_feats,
                prev_features,
                prev_features
            )
        
        # Memory matching
        memory = self.memory_norm(self.memory_bank)
        similarity = torch.einsum('bnd,md->bnm', reid_feats, memory)  # (B, N, M)
        
        # Bbox predictions
        bbox_preds = self.bbox_proj(x)  # (B, 4, H, W)
        
        return reid_feats.reshape(b, h, w, -1).permute(0, 3, 1, 2), bbox_preds, similarity

# ========== FULL HYBRIDDET MODEL WITH IMPROVEMENTS ==========
class HybridDet3(nn.Module):
    def __init__(self, num_classes=20, tracking=True):
        super().__init__()
        self.backbone = HybridBackbone()
        self.num_classes = num_classes
        self.tracking = tracking
        
        # Original detection head
        # self.det_head = nn.Sequential(
        #     nn.Conv2d(512, 2048, 3, padding=1),
        #     nn.ReLU(),
        #     nn.Conv2d(2048, num_classes + 4, 1)
        # )
        
        # Improved DETR-style detection head
        self.det_head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.GroupNorm(16, 256),
            nn.GELU(),
            nn.Conv2d(256, num_classes + 4, 1)
        )
        
        # Tracking head
        if tracking:
            # Original tracking head
            # self.track_head = nn.Sequential(
            #     nn.Conv2d(512, 128, 3, padding=1),
            #     nn.ReLU(),
            #     nn.Conv2d(128, 128, 1)
            # )
            
            # Improved tracking head
            self.track_head = TrackingHead(feat_dim=256, reid_dim=128)

    def forward(self, x, prev_track_features=None):
        features = self.backbone(x)
        
        # Original detection output processing
        # det_output = self.det_head(features)
        # b, c, h, w = det_output.shape
        # det_output = det_output.view(b, self.num_classes + 4, h * w).permute(0, 2, 1)
        
        # Improved detection output
        det_output = self.det_head(features)
        b, c, h, w = det_output.shape
        det_output = {
            'class_logits': det_output[:, :self.num_classes, :, :],
            'bbox_preds': det_output[:, self.num_classes:, :, :].sigmoid()
        }
        
        # Tracking outputs
        if self.tracking:
            # Original tracking output
            # track_output = self.track_head(features)
            # return det_output, track_output
            
            # Improved tracking output
            reid_feats, bbox_preds, similarity = self.track_head(features, prev_track_features)
            return {
                'detections': det_output,
                'reid_features': reid_feats,
                'track_bboxes': bbox_preds,
                'memory_similarity': similarity
            }
        
        return {'detections': det_output}