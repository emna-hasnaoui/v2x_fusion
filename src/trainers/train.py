import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

from src.models.model import V2XFusionModel
from src.data.transforms import pointcloud_to_bev
from src.data.dair_v2x_dataset import DAIRV2XDataset

def train():
    dataset = DAIRV2XDataset("data/example-cooperative-vehicle-infrastructure")
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = V2XFusionModel().to(device)

    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCELoss()

    for epoch in range(5):
        total_loss = 0
        for sample in loader:
            veh_pts = sample["vehicle_points"][0].numpy()
            rsu_pts = sample["infra_points"][0].numpy()  # <-- remplacer rsu_in_vehicle


            bev_veh = pointcloud_to_bev(veh_pts)
            bev_rsu = pointcloud_to_bev(rsu_pts)

            bev_veh = torch.tensor(bev_veh)[None,None].to(device)
            bev_rsu = torch.tensor(bev_rsu)[None,None].to(device)


            # fake supervision (simulation)
            target = torch.max(bev_veh, bev_rsu)

            pred = model(bev_veh, bev_rsu)
            loss = criterion(pred, target)

            optim.zero_grad()
            loss.backward()
            optim.step()

            total_loss += loss.item()

        print(f"Epoch {epoch} | Loss {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), "experiments/model.pth")

if __name__ == "__main__":
    train()
