import torch
import torch.nn as nn

class BEVEncoder(nn.Module):
    def __init__(self, in_channels=1, feat_channels=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),

            nn.Conv2d(16, feat_channels, 3, padding=1),
            nn.BatchNorm2d(feat_channels),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)
