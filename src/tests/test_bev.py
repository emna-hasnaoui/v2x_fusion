import matplotlib.pyplot as plt
from src.data.transforms import pointcloud_to_bev
from src.data.dair_v2x_dataset import DAIRV2XDataset
import numpy as np

dataset = DAIRV2XDataset("data/example-cooperative-vehicle-infrastructure")
sample = dataset[0]

bev_vehicle = pointcloud_to_bev(sample["vehicle_points"])
bev_rsu = pointcloud_to_bev(sample["infra_points"])


plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.title("Vehicle BEV")
plt.imshow(bev_vehicle, cmap="hot")

plt.subplot(1,2,2)
plt.title("RSU BEV")
plt.imshow(bev_rsu, cmap="hot")
plt.show()

bev_combined = np.zeros((*bev_vehicle.shape, 3))
bev_combined[..., 0] = bev_vehicle  # rouge pour vehicle
bev_combined[..., 1] = bev_rsu      # vert pour RSU

plt.imshow(bev_combined)
plt.title("Vehicle (Red) & RSU (Green) BEV")
plt.show()
