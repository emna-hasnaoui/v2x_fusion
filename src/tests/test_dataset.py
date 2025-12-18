import matplotlib.pyplot as plt
from src.data.transforms import pointcloud_to_bev
from src.data.dair_v2x_dataset import DAIRV2XDataset

# Charger le dataset
dataset = DAIRV2XDataset("data/example-cooperative-vehicle-infrastructure")
sample = dataset[0]

# Générer les BEV
bev_vehicle = pointcloud_to_bev(sample["vehicle_points"])
bev_rsu = pointcloud_to_bev(sample["infra_points"])

# Visualisation
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title("Vehicle BEV")
plt.imshow(bev_vehicle, cmap="hot", origin="lower")  # origine en bas à gauche
plt.xlabel("X (grid)")
plt.ylabel("Y (grid)")

plt.subplot(1,2,2)
plt.title("RSU BEV")
plt.imshow(bev_rsu, cmap="hot", origin="lower")
plt.xlabel("X (grid)")
plt.ylabel("Y (grid)")

plt.tight_layout()
plt.show()
