import timm
import torch
import torch.nn as nn


class SwinFusion(nn.Module):
    def __init__(self, n_meta: int, n_classes: int = 7, pretrained: bool = False):
        super().__init__()
        self.backbone = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=pretrained,
            num_classes=0,
        )
        feat_dim = self.backbone.num_features
        self.meta = nn.Sequential(
            nn.Linear(n_meta, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.head = nn.Sequential(
            nn.Linear(feat_dim + 64, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        img_feat = self.backbone(x)
        meta_feat = self.meta(m)
        fused = torch.cat([img_feat, meta_feat], dim=1)
        return self.head(fused)
