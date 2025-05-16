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

def map_depth_to_world(depth: torch.Tensor, cam2world: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    height, width, _  = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    device = depth.device

    y_indices, x_indices = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=device),
        torch.arange(width, dtype=torch.float32, device=device),
        indexing='ij'
    )
    index_grid = torch.stack((x_indices - cx, y_indices - cy, torch.ones_like(x_indices)), dim=-1)  # [W, H, 3]
    points3D = index_grid * depth / torch.tensor([fx, fy, 1], dtype=torch.float32, device=device)
    points3D = points3D.reshape((-1, 3))
    points_homogeneous = torch.cat([points3D, torch.ones_like(points3D[..., :1])], dim=-1)  # [H*W, 4]
    return (points_homogeneous @ cam2world.T).to(torch.float32)[:, :3]

def map_world_to_uv(points3d: torch.Tensor, cam2world: torch.Tensor, K: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
    if cam2world.shape[0] != 4:
        cam2world = torch.cat([cam2world, torch.tensor([[0, 0, 0, 1]], device=points3d.device)], dim=0)
    world2cam = torch.linalg.inv(cam2world)

    ones = torch.ones((points3d.shape[0], 1), device=points3d.device)
    points_hom = torch.cat([points3d, ones], dim=1)  # [N, 4]
    points3d_cam = (points_hom @ world2cam.T)[:, :3]

    uv_hom = (K @ points3d_cam.T).T
    mask = uv_hom[:, 2] != 0
    uv = uv_hom[mask, :2] / uv_hom[mask, 2:3]
    uv = torch.round(uv).to(torch.int)
    return uv, mask

