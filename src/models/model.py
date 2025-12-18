import torch.nn as nn
from .encoder_bev import BEVEncoder
from .fusion_intermediate import IntermediateFusion
from .detection_head import DetectionHead

class V2XFusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = BEVEncoder()
        self.fusion = IntermediateFusion()
        self.head = DetectionHead()

    def forward(self, bev_veh, bev_rsu):
        f_veh = self.encoder(bev_veh)
        f_rsu = self.encoder(bev_rsu)
        fused = self.fusion(f_veh, f_rsu)
        return self.head(fused)
