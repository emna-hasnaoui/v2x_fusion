# main.py
import os
import torch
import matplotlib.pyplot as plt
from src.models.model import V2XFusionModel
from src.data.dair_v2x_dataset import DAIRV2XDataset
from src.data.transforms import pointcloud_to_bev

def main(num_frames=5):
    # --------- 1. Charger le dataset ---------
    dataset = DAIRV2XDataset("data/example-cooperative-vehicle-infrastructure")
    print(f"Dataset length: {len(dataset)}")

    # Créer dossier results si n'existe pas
    os.makedirs("results", exist_ok=True)

    # --------- 2. Charger le modèle ---------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = V2XFusionModel().to(device)
    model.load_state_dict(torch.load("experiments/model.pth", map_location=device))
    model.eval()

    # --------- 3. Parcourir les frames ---------
    for idx in range(min(num_frames, len(dataset))):
        sample = dataset[idx]
        veh_pts = sample["vehicle_points"]
        infra_pts = sample["infra_points"]

        bev_veh = pointcloud_to_bev(veh_pts)
        bev_rsu = pointcloud_to_bev(infra_pts)

        bev_veh_tensor = torch.tensor(bev_veh, dtype=torch.float32)[None, None].to(device)
        bev_rsu_tensor = torch.tensor(bev_rsu, dtype=torch.float32)[None, None].to(device)

        with torch.no_grad():
            pred = model(bev_veh_tensor, bev_rsu_tensor)
        pred_bev = pred.squeeze().cpu().numpy()

        # --------- 4. Visualisation et sauvegarde ---------
        plt.figure(figsize=(12,4))
        
        plt.subplot(1,3,1)
        plt.title("Vehicle BEV")
        plt.imshow(bev_veh, cmap="hot")
        
        plt.subplot(1,3,2)
        plt.title("RSU BEV")
        plt.imshow(bev_rsu, cmap="hot")
        
        plt.subplot(1,3,3)
        plt.title("Fused Prediction BEV")
        plt.imshow(pred_bev, cmap="hot")
        
        plt.tight_layout()
        save_path = f"results/frame_{idx:03d}.png"
        plt.savefig(save_path)
        plt.close()
        print(f"Saved {save_path}")

if __name__ == "__main__":
    main(num_frames=25)  