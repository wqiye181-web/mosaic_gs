from dataclasses import dataclass
import numpy as np
import torch
import pdb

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

def map_points_to_uv(points_info: np.ndarray, cam2world: np.ndarray, K: np.ndarray, img_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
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
    uv_hom[uv_hom[:, 2] == 0] += 1e-10 
    uv_map = uv_hom[:, :2] / uv_hom[:, 2:3]
    uv_map = np.round(uv_map).astype(np.int32).reshape((-1, 2))

    h, w = img_size
    mapped_points: np.ndarray = np.zeros((h, w, 7), np.float32)
    updated_points: list[np.ndarray] = []
    for uv, point_info in zip(uv_map, points_info):
        u, v = uv[0], uv[1]
        if u < 0 or v < 0 or u >= w or v >= h:
            updated_points.append(point_info)
            continue
        mapped_points[v, u] = point_info
    return mapped_points, np.ndarray(updated_points) if len(updated_points) > 0 else np.empty((0, 7), np.float32)

def get_new_points(prev_points: np.ndarray, new_points: np.ndarray, flow: np.ndarray) -> np.ndarray:
    flow = np.round(flow).astype(np.int32) 
    h, w, _ = flow.shape

    points: np.ndarray = new_points.reshape(prev_points.shape)
    y_indices, x_indices = np.meshgrid(
        np.arange(h, dtype=np.uint32),
        np.arange(w, dtype=np.uint32),
        indexing='ij'
    )
    uv = np.stack((y_indices, x_indices), axis=-1)  # [W, H, 2]
    flow_uv = uv + flow
    mask = (flow_uv[..., 0] > 0) & (flow_uv[..., 1] > 0) & (flow_uv[..., 0] < h) & (flow_uv[..., 1] < w)

    flow_masked = flow_uv[mask]
    uv_masked = uv[mask]

    prev_dynamic_flag = prev_points[uv_masked[:, 0], uv_masked[:, 1], 6].astype(np.int32)
    is_flow_present = np.any(flow[mask] != 0, axis=-1).astype(np.int32)
    points[flow_masked[:, 0], flow_masked[:, 1], 6] = prev_dynamic_flag | is_flow_present

    # for prev_uv, point in prev_points.items():
    #     flow_uv = flow[prev_uv]
    #     new_uv = prev_uv + flow_uv
    #     v, u = new_uv[0], new_uv[1]
    #     if u < 0 or v < 0 or u >= w or v >= h:
    #         continue
    #     points[(v, u)].is_dynamic = point.is_dynamic or (flow_uv != 0).any()

    return points.reshape(-1, 7)




