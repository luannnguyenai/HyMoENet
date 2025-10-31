import torch
import torch.nn as nn
import torch.nn.init as init
import torchvision


class SwinV2Tiny(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True, dropout_rate: float = 0.3):
        super(SwinV2Tiny, self).__init__()
        pretrained_swin_transformer_tiny_weights = (
            torchvision.models.Swin_V2_T_Weights.DEFAULT if pretrained else None
        )
        pretrained_swin_transformer_tiny = torchvision.models.swin_v2_t(
            weights=pretrained_swin_transformer_tiny_weights
        )
        self.backbone = pretrained_swin_transformer_tiny
        self.feat_dim = self.backbone.head.in_features
        self.backbone.head = nn.Identity()
        self.classifier = nn.Sequential(
            nn.Linear(self.feat_dim, 128),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout_rate),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.Dropout(dropout_rate),
            nn.GELU(),
            nn.Linear(64, num_classes)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.classifier:
            if isinstance(m, nn.Linear):
                init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        return x
