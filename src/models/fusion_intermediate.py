import torch
import torch.nn as nn

class IntermediateFusion(nn.Module):
    def __init__(self, feat_channels=32):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(feat_channels * 2, feat_channels, 1),
            nn.ReLU()
        )

    def forward(self, feat_veh, feat_rsu):
        fused = torch.cat([feat_veh, feat_rsu], dim=1)
        return self.fuse(fused)
