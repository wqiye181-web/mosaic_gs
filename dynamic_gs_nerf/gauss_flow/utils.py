from dataclasses import dataclass
import numpy as np
import torch

mean_dims = 3
quat_dims = 4
pol_degree = 3
fourier_degree = 8


def get_dddm_params(
    num_points: int, sh_degree: int,
) -> tuple[tuple[str, torch.nn.Parameter], ...]:
    params = {
        # name, value, lr
        "flag": torch.nn.Parameter(torch.ones(num_points, 1)),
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


@dataclass
class PointInfo:
    xyz: np.ndarray
    rgb: np.ndarray

    is_dynamic: bool = False

def map_depth_to_world(depth: np.ndarray, rgb_img: np.ndarray, cam2world: np.ndarray, K: np.ndarray) -> dict[tuple, PointInfo]:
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

    uv_map = np.stack((x_indices, y_indices), axis=-1).reshape((-1, 2))
    mapped_points: dict[tuple, PointInfo] = {}
    for uv, xyz, rgb in zip(uv_map, points3d, rgb_img.reshape((-1, 3))): 
        u, v = uv[0], uv[1]
        mapped_points[(v, u)] = PointInfo(xyz, rgb)
    return mapped_points


def map_points_to_uv(points_info: list[PointInfo], cam2world: np.ndarray, K: np.ndarray, img_size: tuple[int, int]) -> tuple[dict[tuple, PointInfo], list[PointInfo]]:
    world2cam = np.linalg.inv(cam2world)

    points3d = np.array([point.xyz for point in points_info])
    points_hom = np.concatenate([points3d, np.ones((points3d.shape[0], 1))], axis=1)  # [N, 4]
    points3d_cam = (points_hom @ world2cam.T)[:, :3]

    uv_hom = (K @ points3d_cam.T).T
    # mask = uv_hom[:, 2] != 0
    uv_hom[uv_hom[:, 2] == 0] += 1e-10 
    uv_map = uv_hom[:, :2] / uv_hom[:, 2:3]
    uv_map = np.round(uv_map).astype(np.int32).reshape((-1, 2))

    mapped_points: dict[tuple, PointInfo] = {}
    updated_points: list[PointInfo] = []

    h, w = img_size
    for uv, point_info in zip(uv_map, points_info):
        u, v = uv[0], uv[1]
        if u < 0 or v < 0 or u >= w or v >= h:
            updated_points.append(point_info)
            continue
        mapped_points[(v, u)] = point_info
    return mapped_points, updated_points

def get_new_points(prev_points: dict[tuple, PointInfo], new_points: dict[tuple, PointInfo], flow: np.ndarray) -> list[PointInfo]:
    points: dict[tuple, PointInfo] = new_points

    flow = np.round(flow).astype(np.int32) 
    h, w, _ = flow.shape
    for prev_uv, point in prev_points.items():
        flow_uv = flow[prev_uv]
        new_uv = prev_uv + flow_uv
        v, u = new_uv[0], new_uv[1]
        if u < 0 or v < 0 or u >= w or v >= h:
            continue
        points[(v, u)].is_dynamic = point.is_dynamic or (flow_uv != 0).any()

    return list(points.values())




