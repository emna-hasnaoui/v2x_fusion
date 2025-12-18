import numpy as np
from scipy.ndimage import label

def bev_to_bboxes(
    bev_map,
    threshold=0.5,
    grid_size=0.5,
    xlim=(-50, 50),
    ylim=(-50, 50),
    min_pixels=10
):
    """
    Convert BEV heatmap to bounding boxes (2D BEV)

    Args:
        bev_map (np.ndarray): (H, W) heatmap
        threshold (float): occupancy threshold
        grid_size (float): meters per pixel
        xlim, ylim (tuple): BEV limits
        min_pixels (int): minimum size of object

    Returns:
        List of bounding boxes (dict)
    """

    # 1. Thresholding
    binary = bev_map > threshold

    # 2. Connected components
    labeled_map, num_objects = label(binary)

    boxes = []

    for obj_id in range(1, num_objects + 1):
        ys, xs = np.where(labeled_map == obj_id)

        if len(xs) < min_pixels:
            continue  # remove noise

        # Pixel bounding box
        x_min_pix, x_max_pix = xs.min(), xs.max()
        y_min_pix, y_max_pix = ys.min(), ys.max()

        # Convert to meters
        x_min = xlim[0] + x_min_pix * grid_size
        x_max = xlim[0] + x_max_pix * grid_size
        y_min = ylim[0] + y_min_pix * grid_size
        y_max = ylim[0] + y_max_pix * grid_size

        box = {
            "x_center": (x_min + x_max) / 2,
            "y_center": (y_min + y_max) / 2,
            "width": x_max - x_min,
            "height": y_max - y_min
        }

        boxes.append(box)

    return boxes
