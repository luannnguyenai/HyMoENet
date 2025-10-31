import torch
import torch.nn as nn
import torch.nn.init as init
from models.moe import Expert, SparseMoE
from torchvision import models


class HyMoENet(nn.Module):
    def __init__(self, hidden_dim: int, num_classes: int, num_experts: int = 4, top_k: int = 2, beta: float = 0.01, encoder=None, backbone_skip=None):
        super(HyMoENet, self).__init__()
        if encoder is not None:
            self.backbone = encoder
        else:
            self.backbone = models.resnet50(
                weights=models.ResNet50_Weights.IMAGENET1K_V1)
            self.backbone.fc = nn.Identity()
        if backbone_skip is not None:
            self.skip = backbone_skip
        else:
            self.skip = models.resnet50(
                weights=models.ResNet50_Weights.IMAGENET1K_V1)
            self.skip.fc = nn.Identity()
        feat_dim = 2048
        self.experts = nn.ModuleList(
            [Expert(feat_dim, hidden_dim) for _ in range(num_experts)])
        self.moe = SparseMoE(n_embed=feat_dim,
                             experts=self.experts,
                             top_k=top_k,
                             hidden_dim=hidden_dim,
                             beta=beta)
        self.skip_proj_1 = nn.Sequential(
            nn.Linear(768, feat_dim),
        )
        self.skip_proj_2 = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU()
        )
        self.encoder_proj = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.GELU()
        )
        self.alpha_param = nn.Parameter(torch.tensor(0.5))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes)
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        skip_features = self.skip(x)
        skip_features = torch.flatten(skip_features, 1)
        skip_proj_1 = self.skip_proj_1(skip_features)
        skip_proj_2 = self.skip_proj_2(skip_proj_1)
        features = self.backbone(x)
        features = torch.flatten(features, 1)
        features = self.encoder_proj(features)
        combined = features + skip_proj_1
        hidden = self.moe(combined)
        concat = torch.cat((hidden, skip_proj_2), dim=1)
        output = self.classifier(concat)
        return output

    def get_auxiliary_loss(self):
        return self.moe.auxiliary_loss
