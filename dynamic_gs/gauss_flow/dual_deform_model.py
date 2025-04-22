import torch

mean_dims = 3
quat_dims = 4
pol_degree = 3
fourier_degree = 16


def get_dddm_params(
    num_points: int, sh_degree: int,
) -> tuple[tuple[str, torch.nn.Parameter], ...]:
    params = [
        # name, value, lr
        ("mean_deform", torch.nn.Parameter(torch.zeros(num_points, pol_degree + fourier_degree*2, mean_dims)), 4e-4, 8e-7),
        ("quat_deform", torch.nn.Parameter(torch.zeros(num_points, pol_degree + fourier_degree*2, quat_dims)), 4e-4, 8e-7),
        ("color_deform", torch.nn.Parameter(torch.zeros(num_points, pol_degree + fourier_degree*2, 3 * (sh_degree + 1) ** 2)), 4e-4, 8e-7),
        ("lambda_s", torch.nn.Parameter(torch.ones(num_points, 1)), 4e-4, 8e-7),
        ("lambda_b", torch.nn.Parameter(torch.zeros(num_points, 1)), 4e-4, 8e-7),
    ]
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

