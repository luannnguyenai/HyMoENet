import torch
import torch.nn as nn
import torch.nn.init as init
from torchvision import models


class ResNet152Classifier(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True):
        super(ResNet152Classifier, self).__init__()
        weights = models.ResNet152_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet152(weights=weights)
        feat_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.classifier:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.backbone(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
