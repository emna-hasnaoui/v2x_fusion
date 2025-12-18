import torch
from src.models.model import V2XFusionModel

model = V2XFusionModel()

bev = torch.randn(1,1,200,200)
out = model(bev, bev)

print("Output shape:", out.shape)
