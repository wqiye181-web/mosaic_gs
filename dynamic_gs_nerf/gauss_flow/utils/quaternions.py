import torch

def normalize_quat(q):
    return q / torch.linalg.norm(q, dim=-1, keepdim=True)

def align_quaternion_signs(quats: torch.Tensor) -> torch.Tensor:
    """
    Ensures all quaternions are in the same hemisphere as the first.
    Args:
        quats: [N, 4] tensor of unit quaternions
    Returns:
        [N, 4] tensor with consistent signs
    """
    ref = quats[0:1]  # [1, 4]
    signs = torch.sign(torch.sum(quats * ref, dim=1, keepdim=True))  # [N, 1]
    return quats * signs

def quaternion_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """
    Multiply two quaternions q2 * q1.
    q1, q2: tensors [..., 4] with scalar-first convention [w, x, y, z]
    Returns product quaternion of same shape.
    """
    w1, x1, y1, z1 = normalize_quat(q1).unbind(-1)
    w2, x2, y2, z2 = normalize_quat(q2).unbind(-1)

    w = w2*w1 - x2*x1 - y2*y1 - z2*z1
    x = w2*x1 + x2*w1 + y2*z1 - z2*y1
    y = w2*y1 - x2*z1 + y2*w1 + z2*x1
    z = w2*z1 + x2*y1 - y2*x1 + z2*w1

    return torch.stack((w, x, y, z), dim=-1)
