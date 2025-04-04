import torch

mean_dims = 3
quat_dims = 4
mean_pol_degree = 3
quat_pol_degree = 1

def get_dddm_params(
    num_points: int,
) -> tuple[tuple[str, torch.nn.Parameter], ...]:
    params = [
        # name, value, lr
        ("mean_deform", torch.nn.Parameter(torch.zeros(num_points, mean_pol_degree + 1, mean_dims)), 1e-2),
        ("quat_deform", torch.nn.Parameter(torch.zeros(num_points, quat_pol_degree + 1, quat_dims)), 1e-2),
    ]
    return params


def get_polynomial_fitting_deformation(
    params: torch.Tensor, # [num_points, pol_degree + 1, par_dim]
    time: float,
    device: str = "cuda",
) -> torch.Tensor:
    """Applies polynomial fitting to the input parameters."""
    t_expanded = torch.tensor([time**i for i in range(params.shape[1])], dtype=torch.float32)[None, :, None].to(device)
    return torch.sum(t_expanded * params, dim=1)  # [num_points, par_dim]

