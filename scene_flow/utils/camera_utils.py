import numpy as np


def depth_from_disparity(disparity: np.ndarray, focal_length: float, baseline: float = 0.065) -> np.ndarray:
    """
    Convert disparity to depth.
    
    Parameters:
    disparity (np.ndarray): Disparity map.
    baseline (float): Baseline distance between the two cameras.
    focal_length (float): Focal length of the camera.
    
    Returns:
    np.ndarray: Depth map.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        depth = (baseline * focal_length) / disparity
        depth[disparity == 0] = 0  # Avoid division by zero
    return depth


def map_uv_to_camera(uv: np.ndarray, depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    index_grid = np.stack((uv[..., 0] - cx, uv[..., 1] - cy, np.ones_like(uv[..., 0])), axis=-1)  # [H, W, 3]
    points_cam = (index_grid * depth[..., None] / np.array([fx, fy, 1], dtype=np.float32)).reshape((-1, 3))

    return points_cam

def map_depth_to_camera(depth: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Map depth to 3D points in camera coordinates and generate UV coordinates.
    Parameters:
        depth (np.ndarray): Depth map of shape (H, W).
        K (np.ndarray): Camera intrinsic matrix of shape (3, 3). 
    Returns:   
        tuple: A tuple containing:
            - points3d (np.ndarray): 3D points in camera coordinates of shape (H*W, 3).
            - uv (np.ndarray): UV coordinates of shape (H, W, 2).
            - valid_mask (np.ndarray): Mask indicating valid depth values of shape (H, W).
    """
    height, width = depth.shape

    y_indices, x_indices = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing='ij'
    )
    uv = np.stack((x_indices, y_indices), axis=-1)  # [H, W, 2]
    points3d = map_uv_to_camera(uv, depth, K)
    valid_mask = (depth > 0) & ~np.isnan(depth)

    return points3d, uv, valid_mask
