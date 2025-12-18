import numpy as np

def pointcloud_to_bev(points, grid_size=0.5, xlim=(-50,50), ylim=(-50,50)):
    W = int((xlim[1]-xlim[0]) / grid_size)
    H = int((ylim[1]-ylim[0]) / grid_size)
    bev = np.zeros((H, W), dtype=np.float32)

    for x, y, z in points:
        ix = int((x - xlim[0]) / grid_size)
        iy = int((y - ylim[0]) / grid_size)
        if 0 <= ix < W and 0 <= iy < H:
            bev[iy, ix] += 1

    bev = bev / (bev.max() + 1e-6)
    return bev
