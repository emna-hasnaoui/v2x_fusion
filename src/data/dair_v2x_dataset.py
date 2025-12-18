import os
import numpy as np
import open3d as o3d

class DAIRV2XDataset:
    def __init__(self, root):
        """
        root: chemin vers data/example-cooperative-vehicle-infrastructure
        """
        self.root = root
        self.veh_lidar = os.path.join(root, "vehicle-side/velodyne")
        self.infra_lidar = os.path.join(root, "infrastructure-side/velodyne")

        # lister les fichiers existants
        self.veh_files = sorted([f for f in os.listdir(self.veh_lidar) if f.endswith(".pcd")])
        self.infra_files = sorted([f for f in os.listdir(self.infra_lidar) if f.endswith(".pcd")])

        print(f"Vehicle files: {len(self.veh_files)}, Infrastructure files: {len(self.infra_files)}")

    def load_pcd(self, path):
        """
        Lecture d'un fichier PCD en numpy array (N,3)
        """
        if os.path.exists(path):
            pcd = o3d.io.read_point_cloud(path)
            return np.asarray(pcd.points)
        else:
            # si le fichier n'existe pas, retourner tableau vide
            return np.zeros((0, 3))

    def __getitem__(self, idx):
        # sécuriser l'indice pour chaque côté
        veh_file = os.path.join(self.veh_lidar, self.veh_files[idx % len(self.veh_files)])
        infra_file = os.path.join(self.infra_lidar, self.infra_files[idx % len(self.infra_files)])

        veh_pts = self.load_pcd(veh_file)
        infra_pts = self.load_pcd(infra_file)

        return {
            "vehicle_points": veh_pts,
            "infra_points": infra_pts,
            "veh_file": self.veh_files[idx % len(self.veh_files)],
            "infra_file": self.infra_files[idx % len(self.infra_files)]
        }

    def __len__(self):
        return max(len(self.veh_files), len(self.infra_files))
