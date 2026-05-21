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
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)

    w = w2*w1 - x2*x1 - y2*y1 - z2*z1
    x = w2*x1 + x2*w1 + y2*z1 - z2*y1
    y = w2*y1 - x2*z1 + y2*w1 + z2*x1
    z = w2*z1 + x2*y1 - y2*x1 + z2*w1

    return torch.stack((w, x, y, z), dim=-1)

def rotation_matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """
    Convert a batch of 3x3 rotation matrices to quaternions.
    
    Args:
        R: Tensor of shape (..., 3, 3)
        
    Returns:
        q: Tensor of shape (..., 4) with quaternion components [w, x, y, z]
    """
    assert R.shape[-2:] == (3, 3), "Input must be a batch of 3x3 matrices"

    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    trace = m00 + m11 + m22

    # Allocate output
    q = torch.empty(R.shape[:-2] + (4,), dtype=R.dtype, device=R.device)

    # Case 1: trace positive
    t = trace > 0.0
    s = torch.sqrt(trace[t] + 1.0) * 2  # s = 4 * qw
    q[t, 0] = 0.25 * s
    q[t, 1] = (m21[t] - m12[t]) / s
    q[t, 2] = (m02[t] - m20[t]) / s
    q[t, 3] = (m10[t] - m01[t]) / s

    # Case 2: diagonal element 0 is largest
    t = (m00 > m11) & (m00 > m22) & ~t
    s = torch.sqrt(1.0 + m00[t] - m11[t] - m22[t]) * 2
    q[t, 0] = (m21[t] - m12[t]) / s
    q[t, 1] = 0.25 * s
    q[t, 2] = (m01[t] + m10[t]) / s
    q[t, 3] = (m02[t] + m20[t]) / s

    # Case 3: diagonal element 1 is largest
    t = (m11 > m22) & (m11 >= m00) & ~t
    s = torch.sqrt(1.0 + m11[t] - m00[t] - m22[t]) * 2
    q[t, 0] = (m02[t] - m20[t]) / s
    q[t, 1] = (m01[t] + m10[t]) / s
    q[t, 2] = 0.25 * s
    q[t, 3] = (m12[t] + m21[t]) / s

    # Case 4: diagonal element 2 is largest
    t = ~t
    s = torch.sqrt(1.0 + m22[t] - m00[t] - m11[t]) * 2
    q[t, 0] = (m10[t] - m01[t]) / s
    q[t, 1] = (m02[t] + m20[t]) / s
    q[t, 2] = (m12[t] + m21[t]) / s
    q[t, 3] = 0.25 * s

    # Normalize for numerical stability
    q = q / q.norm(dim=-1, keepdim=True)
    return q

def quaternion_rotate(points: torch.Tensor, quaternions: torch.Tensor) -> torch.Tensor:
    """
    Rotate 3D points by quaternions (batched).
    
    Args:
        points: Tensor of shape [N, 3]
        quaternions: Tensor of shape [N, 4] (w, x, y, z)
    
    Returns:
        rotated_points: Tensor of shape [N, 3]
    """
    # Normalize quaternions to be safe
    q = quaternions / quaternions.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    
    # Compute rotation matrix elements directly
    ww, xx, yy, zz = w*w, x*x, y*y, z*z
    wx, wy, wz = w*x, w*y, w*z
    xy, xz, yz = x*y, x*z, y*z

    R = torch.stack([
        torch.stack([1 - 2*(yy + zz),     2*(xy - wz),     2*(xz + wy)], dim=-1),
        torch.stack([    2*(xy + wz), 1 - 2*(xx + zz),     2*(yz - wx)], dim=-1),
        torch.stack([    2*(xz - wy),     2*(yz + wx), 1 - 2*(xx + yy)], dim=-1),
    ], dim=-2)  # [N, 3, 3]

    return torch.bmm(R, points.unsqueeze(-1)).squeeze(-1)

def transform_points(points: torch.Tensor, quaternions: torch.Tensor, translations: torch.Tensor) -> torch.Tensor:
    """
    Apply rotation (via quaternion) and translation to each point.
    
    Args:
        points: [N, 3]
        quaternions: [N, 4] (w, x, y, z)
        translations: [N, 3]
    
    Returns:
        transformed_points: [N, 3]
    """
    rotated = quaternion_rotate(points, quaternions)
    return rotated + translations

def inverse_transform_points(points: torch.Tensor, quaternions: torch.Tensor, translations: torch.Tensor) -> torch.Tensor:
    """
    Apply inverse transformation (inverse rotation and translation) to each point.
    
    Args:
        points: [N, 3]
        quaternions: [N, 4] (w, x, y, z)
        translations: [N, 3]
    
    Returns:
        inv_transformed_points: [N, 3]
    """
    translated = points - translations
    quaternions = quaternions / quaternions.norm(dim=-1, keepdim=True)
    inv_quat = quaternions * torch.tensor([1, -1, -1, -1], device=quaternions.device)
    return quaternion_rotate(translated, inv_quat)


def quat_to_axis_angle(q):
    """
    Convert unit quaternions to axis-angle rotation vectors.
    
    Args:
        q: Tensor of shape (..., 4) where each quaternion is [w, x, y, z].
           Should be unit-normalized (if not, will be normalized here).
    Returns:
        Tensor of shape (..., 3): rotation vectors (axis * angle).
    """
    # Normalize to ensure unit quaternions
    q = q / q.norm(dim=-1, keepdim=True)

    w, x, y, z = q.unbind(-1)
    v = torch.stack([x, y, z], dim=-1)
    norm_v = v.norm(dim=-1, keepdim=True)

    # Clamp w for numerical safety
    w = torch.clamp(w, -1.0, 1.0)
    theta = 2.0 * torch.acos(w).unsqueeze(-1)  # rotation angle in radians

    # For small angles, use Taylor expansion to avoid division by zero
    small = norm_v < 1e-8
    scale = torch.where(
        small,
        torch.ones_like(norm_v),  # near zero, axis doesn't matter much
        theta / (norm_v + 1e-8)
    )

    import pdb; pdb.set_trace()
    axis_angle = v * scale
    return axis_angle

def axis_angle_to_quat(v):
    theta = v.norm(dim=-1, keepdim=True)
    half = 0.5 * theta
    small = theta < 1e-8
    w = torch.cos(half)
    xyz = torch.sin(half) * v / (theta + 1e-8)
    q = torch.cat([w, xyz], dim=-1)
    q[small.squeeze(-1)] = torch.tensor([1, 0, 0, 0], device=v.device)
    return q / q.norm(dim=-1, keepdim=True)

def rotmat_to_rotvec(R):
    # R: [..., 3, 3]
    cos_theta = (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1) / 2
    cos_theta = cos_theta.clamp(-1.0, 1.0)
    theta = torch.acos(cos_theta)

    # Small angle case
    small = theta < 1e-6
    r = torch.zeros_like(R[..., :3, 0])

    # General case
    r[..., 0] = R[..., 2, 1] - R[..., 1, 2]
    r[..., 1] = R[..., 0, 2] - R[..., 2, 0]
    r[..., 2] = R[..., 1, 0] - R[..., 0, 1]
    r = r / (2 * torch.sin(theta).unsqueeze(-1) + 1e-8) * theta.unsqueeze(-1)

    # For small angles, axis doesn't matter much
    r[small] = 0
    return r  # [..., 3]

def rotvec_to_rotmat(r):
    # r: [..., 3]
    theta = r.norm(dim=-1, keepdim=True)
    axis = r / (theta + 1e-8)
    cos = torch.cos(theta)
    sin = torch.sin(theta)
    one_minus_cos = 1 - cos

    x, y, z = axis.unbind(-1)
    # Rodrigues formula
    R = torch.zeros(r.shape[:-1] + (3, 3), device=r.device, dtype=r.dtype)
    R[..., 0, 0] = cos + x*x*one_minus_cos
    R[..., 0, 1] = x*y*one_minus_cos - z*sin
    R[..., 0, 2] = x*z*one_minus_cos + y*sin

    R[..., 1, 0] = y*x*one_minus_cos + z*sin
    R[..., 1, 1] = cos + y*y*one_minus_cos
    R[..., 1, 2] = y*z*one_minus_cos - x*sin

    R[..., 2, 0] = z*x*one_minus_cos - y*sin
    R[..., 2, 1] = z*y*one_minus_cos + x*sin
    R[..., 2, 2] = cos + z*z*one_minus_cos
    return R
