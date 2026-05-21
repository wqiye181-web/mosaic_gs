import torch

mean_dims = 3
quat_dims = 4
pol_degree = 3
fourier_degree = 16


def get_dddm_params(
    num_points: int, sh_degree: int, with_color_deform: bool = False, with_mean_deform: bool = True
) -> tuple[tuple[str, torch.nn.Parameter], ...]:
    params = {
        # name, value, lr
        "quat_deform": torch.nn.Parameter(torch.zeros(num_points, pol_degree + fourier_degree*2, quat_dims)),
        "lambda_s": torch.nn.Parameter(torch.ones(num_points, 1)),
        "lambda_b": torch.nn.Parameter(torch.zeros(num_points, 1)),
    }
    if with_color_deform:
        params["color_deform"] = torch.nn.Parameter(torch.zeros(num_points, pol_degree + fourier_degree*2, 3 * (sh_degree + 1) ** 2))
    if with_mean_deform:
        params["mean_deform"] = torch.nn.Parameter(torch.zeros(num_points, pol_degree + fourier_degree*2, mean_dims))
    return params

def modify_matrix(A):
    num_rows = len(A)
    pol_d = pol_degree - 1
    num_cols = pol_d + fourier_degree * 2
    A = A.unsqueeze(1).expand(-1, num_cols)
    col_idx = torch.arange(num_cols, device=A.device).expand(num_rows, -1)

    time_per_point = A  # [num_rows, num_cols]

    # Case 1: polynomial terms
    poly_mask = col_idx < pol_d
    poly_vals = time_per_point ** (col_idx + 1)

    # Case 2: Fourier terms
    fourier_index = col_idx - pol_d
    cos_mask = (col_idx >= pol_d) & (fourier_index % 2 == 0)
    sin_mask = (col_idx >= pol_d) & (fourier_index % 2 == 1)

    cos_vals = torch.cos((fourier_index // 2 + 1) * time_per_point * 2 * torch.pi)
    sin_vals = torch.sin((fourier_index // 2 + 1) * time_per_point * 2 * torch.pi)

    # Select correct values
    result = torch.zeros_like(time_per_point)
    result[poly_mask] = poly_vals[poly_mask]
    result[cos_mask] = cos_vals[cos_mask]
    result[sin_mask] = sin_vals[sin_mask]

    return result

def expand_time_range_to_polyfourier(time_range: torch.Tensor, poly_degree: int, fourier_degree: int) -> torch.Tensor:
    num_rows = len(time_range)
    num_cols = poly_degree + fourier_degree * 2
    col_idx = torch.arange(num_cols, device=time_range.device).expand(num_rows, -1)

    time_per_point = time_range.unsqueeze(1).expand(-1, num_cols)

    # Case 1: polynomial terms
    poly_mask = col_idx < poly_degree
    poly_vals = time_per_point ** (col_idx + 1)

    # Case 2: Fourier terms
    fourier_index = col_idx - poly_degree
    cos_mask = (col_idx >= poly_degree) & (fourier_index % 2 == 0)
    sin_mask = (col_idx >= poly_degree) & (fourier_index % 2 == 1)

    cos_vals = torch.cos((fourier_index // 2 + 1) * time_per_point * 2 * torch.pi)
    sin_vals = torch.sin((fourier_index // 2 + 1) * time_per_point * 2 * torch.pi)

    # Select correct values
    result = torch.zeros_like(time_per_point)
    result[poly_mask] = poly_vals[poly_mask]
    result[cos_mask] = cos_vals[cos_mask]
    result[sin_mask] = sin_vals[sin_mask]

    return result
    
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
            return torch.cos((fourier_index // 2 + 1) * time_per_point * 2 * torch.pi)
        return torch.sin((fourier_index // 2 + 1) * time_per_point * 2 * torch.pi)

    t_expanded = torch.stack(
        [modify_input(time, param_index) for param_index in range(params.shape[1])], dim=1
    ).reshape((-1, params.shape[1], 1)).to(device)
    while t_expanded.ndim < params.ndim:
        t_expanded = t_expanded.unsqueeze(-1)
    return torch.sum(t_expanded * params, dim=1, dtype=torch.float32)  # [num_points, par_dim]
