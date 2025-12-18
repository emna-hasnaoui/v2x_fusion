import matplotlib.pyplot as plt
import torch
from src.models.model import V2XFusionModel

def visualize(bev_veh, bev_rsu, pred):
    plt.figure(figsize=(12,4))

    plt.subplot(1,3,1)
    plt.title("Vehicle BEV")
    plt.imshow(bev_veh, cmap="hot")

    plt.subplot(1,3,2)
    plt.title("RSU BEV")
    plt.imshow(bev_rsu, cmap="hot")

    plt.subplot(1,3,3)
    plt.title("Fusion Output")
    plt.imshow(pred, cmap="hot")

    plt.show()
