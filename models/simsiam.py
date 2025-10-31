import torch
import torch.nn as nn
import torch.nn.functional as F


def MLPProjection(in_dim, hidden=2048, out=2048):
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.BatchNorm1d(hidden),
        nn.GELU(),
        nn.Linear(hidden, out),
        nn.BatchNorm1d(out)
    )


def MLPPredictor(in_dim=2048, hidden=512, out=2048):
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.BatchNorm1d(hidden),
        nn.GELU(),
        nn.Linear(hidden, out)
    )


class SimSiam(nn.Module):
    def __init__(self, base_encoder):
        super().__init__()
        self.encoder = base_encoder
        prev_dim = base_encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.projector = MLPProjection(prev_dim)
        self.predictor = MLPPredictor()

    def forward(self, x1, x2):
        z1 = self.projector(self.encoder(x1))
        z2 = self.projector(self.encoder(x2))
        p1 = self.predictor(z1)
        p2 = self.predictor(z2)
        return p1, z1.detach(), p2, z2.detach()
