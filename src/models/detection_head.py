import torch.nn as nn

class DetectionHead(nn.Module):
    def __init__(self, feat_channels=32):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(feat_channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.head(x)
