from dataclasses import dataclass
import numpy as np
import torch
from pathlib import Path
import cv2
import pdb
import matplotlib.pyplot as plt

mean_dims = 3
quat_dims = 4
pol_degree = 3
fourier_degree = 8


def get_dddm_params(
    num_points: int, sh_degree: int,
) -> tuple[tuple[str, torch.nn.Parameter], ...]:
    params = {
        # name, value, lr
        "mean_deform": torch.nn.Parameter(torch.zeros(num_points, pol_degree + fourier_degree*2, mean_dims)),
        "quat_deform": torch.nn.Parameter(torch.zeros(num_points, pol_degree + fourier_degree*2, quat_dims)),
        "color_deform": torch.nn.Parameter(torch.zeros(num_points, pol_degree + fourier_degree*2, 3 * (sh_degree + 1) ** 2)),
        "lambda_s": torch.nn.Parameter(torch.ones(num_points, 1)),
        "lambda_b": torch.nn.Parameter(torch.zeros(num_points, 1)),
    }
    return params


def get_polyfourier_fitting_deformation(
    params: torch.Tensor, # [num_points, num_polyfourier_params, par_dim]
    lambda_s: torch.Tensor, # [num_points]
    lambda_b: torch.Tensor, # [num_points]
    time: float,
    device: str = "cuda",
) -> torch.Tensor:
    """Applies polynomial fitting to the input parameters."""
    def modify_input(time: float, param_index: int):
        time_per_point = lambda_s * time + lambda_b  # [num_points]
        if param_index < pol_degree:
            return time_per_point ** (param_index + 1)
        fourier_index = param_index - pol_degree
        if fourier_index % 2 == 0:
            return torch.cos((fourier_index // 2 + 1) * time_per_point * 2 * torch.pi) - 1
        return torch.sin((fourier_index // 2 + 1) * time_per_point * 2 * torch.pi)

    t_expanded = torch.stack(
        [modify_input(time, param_index) for param_index in range(params.shape[1])], dim=1
    ).reshape((-1, params.shape[1], 1)).to(device)
    while t_expanded.ndim < params.ndim:
        t_expanded = t_expanded.unsqueeze(-1)
    return torch.sum(t_expanded * params, dim=1, dtype=torch.float32)  # [num_points, par_dim]

def visualize_blurred(mapped_img: np.ndarray, current_img: np.ndarray, plot_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(20, 6))

    axes[0].imshow(mapped_img.astype(np.uint8), cmap='gray', interpolation='none')
    axes[0].set_title("Mapped Image")
    axes[0].axis('off')

    axes[1].imshow(current_img.astype(np.uint8), cmap='gray', interpolation='none')
    axes[1].set_title("Original Image")
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()

def visualize_flow(img_size: tuple[int, int], flow: np.ndarray, mapped_img: np.ndarray, current_img: np.ndarray, plot_path: Path):
    h, w = img_size
    step = 4
    y, x = np.mgrid[step//2:h:step, step//2:w:step].astype(int)

    fx, fy = flow[y, x, 0], flow[y, x, 1]  # Flow vectors

    # Plot with quiver
    fig, axes = plt.subplots(1, 2, figsize=(20, 6))

    axes[0].imshow(mapped_img.astype(np.uint8))
    axes[0].quiver(x, y, fx, fy, color='red', angles='xy', scale_units='xy', scale=1)
    axes[0].set_title("Mapped Image")
    axes[0].axis('off')

    axes[1].imshow(current_img.astype(np.uint8))
    axes[1].set_title("Original Image")
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()

def map_depth_to_world(depth: np.ndarray, rgb_img: np.ndarray, cam2world: np.ndarray, K: np.ndarray) -> np.ndarray:
    height, width  = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    y_indices, x_indices = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing='ij'
    )
    index_grid = np.stack((x_indices - cx, y_indices - cy, np.ones_like(x_indices)), axis=-1)  # [W, H, 3]
    points_cam = (index_grid * depth[..., None] / np.array([fx, fy, 1], dtype=np.float32)).reshape((-1, 3))

    points_homogeneous = np.concatenate([points_cam, np.ones_like(points_cam[..., :1])], axis=-1)  # [H*W, 4]
    points3d = (points_homogeneous @ cam2world.T)[:, :3].astype(np.float32)

    points_info = np.zeros((len(points3d), 7), np.float32)
    points_info[:, :6] = np.concatenate((points3d, rgb_img.reshape((-1, 3))), axis=-1)
    return points_info

def map_points_to_uv(points_info: np.ndarray, cam2world: np.ndarray, K: np.ndarray, img_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Creates a map between current image plane and all 3d points. Returnes updated array of all points that excludes points mapped.
    Returns:
        mapped_points: np.ndarray [h, w, 7] - mapped to uv points
        updated_points: np.ndarray [n, 7] - all points, excluding mapped ones
    """
    world2cam = np.linalg.inv(cam2world)

    points3d = points_info[:, :3]
    points_hom = np.concatenate([points3d, np.ones((points3d.shape[0], 1))], axis=1)  # [N, 4]
    points3d_cam = (points_hom @ world2cam.T)[:, :3]

    uv_hom = (K @ points3d_cam.T).T
    uv_hom[:, 2] = np.where(uv_hom[:, 2] == 0, 1e-10, uv_hom[:, 2])
    uv_map = uv_hom[:, :2] / uv_hom[:, 2:3]
    uv_map = np.round(uv_map).astype(np.int32)

    h, w = img_size
    valid_mask = (
        (uv_map[:, 0] >= 0) & (uv_map[:, 0] < w) &
        (uv_map[:, 1] >= 0) & (uv_map[:, 1] < h)
    )
    uv_map_valid = uv_map[valid_mask]
    points_info_valid = points_info[valid_mask]
    depth = points3d_cam[valid_mask, 2]

    pixel_indices = uv_map_valid[:, 1] * w + uv_map_valid[:, 0]

    # Sort by pixel index, then by depth ascending
    order = np.lexsort((depth, pixel_indices))
    pixel_indices_sorted = pixel_indices[order]
    depth_sorted = depth[order]
    points_info_sorted = points_info_valid[order]

    # Unique pixels and first occurrence (closest point)
    unique_pixels, unique_indices = np.unique(pixel_indices_sorted, return_index=True)

    depth_sorted = depth_sorted[unique_indices]
    closest_points = points_info_sorted[unique_indices]
    closest_pixel_indices = unique_pixels

    ys = closest_pixel_indices // w
    xs = closest_pixel_indices % w

    mapped_points = np.zeros((h, w, points_info.shape[1]), dtype=points_info.dtype)
    mapped_points[ys, xs] = closest_points
    mapped_depth = np.zeros((h, w), dtype=np.float32)
    mapped_depth[ys, xs] = depth_sorted

    # points inside image: points_info_valid
    # selected points inside image: closest_points (indices: unique_indices)
    selected_mask = np.zeros(points_info_valid.shape[0], dtype=bool)
    selected_mask[unique_indices] = True

    # Points inside image but not selected (occluded)
    occluded_points = points_info_valid[~selected_mask]

    # Points outside image
    outside_points = points_info[~valid_mask]

    # All updated (not mapped) points
    updated_points = np.concatenate([occluded_points, outside_points], axis=0)
    return mapped_points, updated_points, mapped_depth

def get_new_points(prev_points: np.ndarray, new_points: np.ndarray, flow: np.ndarray, current_depth) -> np.ndarray:
    flow_round = np.round(flow).astype(np.int32) 
    h, w, _ = flow.shape

    points: np.ndarray = new_points
    y_indices, x_indices = np.meshgrid(
        np.arange(h, dtype=np.uint32),
        np.arange(w, dtype=np.uint32),
        indexing='ij'
    )
    uv = np.stack((y_indices, x_indices), axis=-1)  # [W, H, 2]
    flow_uv = uv + flow_round
    mask = (flow_uv[..., 0] >= 0) & (flow_uv[..., 1] >= 0) & (flow_uv[..., 0] < h) & (flow_uv[..., 1] < w)

    flow_masked = flow_uv[mask]
    uv_masked = uv[mask]

    prev_dynamic_flag = prev_points[uv_masked[:, 0], uv_masked[:, 1], 6].astype(np.int32)
    is_flow_present = np.any(abs(flow_round[mask]) > 3, axis=-1).astype(np.int32)
    points[flow_masked[:, 0], flow_masked[:, 1], 6] = prev_dynamic_flag | is_flow_present

    # cv2.imwrite(flow_path, 255 * np.any(flow_round != 0, axis=-1).astype(np.int32).reshape((h, w)))

    # uv_coords = uv_masked[..., 0] * w + uv_masked[..., 1]  
    # dest_coords = flow_masked[..., 0] * w + flow_masked[..., 1]  # flatten to 1D index

    # # Step 2: Find duplicates
    # unique_coords, unique_indices, inverse_indices, counts = np.unique(
    #     dest_coords, return_index=True, return_inverse=True, return_counts=True
    # )

    # # Step 3: Identify duplicated destinations
    # duplicated_mask = counts[inverse_indices] > 1

    # # Step 4: Get original (conflicting) source points
    # conflicting_uv = uv_masked.reshape((-1, 2))[duplicated_mask]
    # conflicting_flow_uv = flow_masked.reshape((-1, 2))[duplicated_mask]
    # conflicting_prev_depth = prev_depth[uv_coords][duplicated_mask]
    # conflicting_current_depth = current_depth[dest_coords][duplicated_mask]
    # keep_mask = conflicting_prev_depth > conflicting_current_depth

    # conflicting_points = prev_points[conflicting_uv[keep_mask, 0], conflicting_uv[keep_mask, 1]]
    # output_points = points.reshape(-1, 7)

    # final_points = np.concatenate([output_points, conflicting_points], axis=0)

    return points[current_depth > 1e-6].reshape(-1, 7)




