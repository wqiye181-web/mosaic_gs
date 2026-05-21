import math

import torch 
from nerfstudio.cameras.cameras import Cameras

import pdb


def _focal2fov(focal, pixels):
    return 2 * math.atan(pixels / (2 * focal))

def _getProjectionMatrix(znear, zfar, fovX, fovY, device):
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4, device=device)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P

def get_projection_info(fx, fy, width, height, device="cuda"):
    fovX = _focal2fov(fx, width)
    fovY = _focal2fov(fy, height)

    znear = 0.01
    zfar = 100.0

    projection_matrix = _getProjectionMatrix(znear, zfar, fovX, fovY, device)

    tan_fovX = math.tan(fovX * 0.5)
    tan_fovY = math.tan(fovY * 0.5)
    return projection_matrix, tan_fovX, tan_fovY


def _project_to_world_uv(camera: Cameras, depth: torch.Tensor, sample_vu: torch.Tensor) -> torch.Tensor:
    device = camera.device
    depth = depth.squeeze(-1).to(device)

    v_grid, u_grid = sample_vu[..., 0], sample_vu[..., 1]
    depth = depth[v_grid, u_grid]  # Get depth values at the sampled UV coordinates
    # assert (depth <= 1e-5).sum() == 0, "Depth contains zero values."

    x = (u_grid - camera.cx) * depth / camera.fx
    y = (v_grid - camera.cy) * depth / camera.fy
    cam_points = torch.stack([x, y, depth], dim=0).reshape(3, -1)  # [3, H*W]
    cam_points_h = torch.cat([cam_points, torch.ones(1, cam_points.shape[1], device=device)], dim=0)  # [4, H*W]

    cam_to_world = torch.tensor(camera.camera_to_worlds)
    cam_to_world[0:3, 1:3] *= -1
    world_points = cam_to_world @ cam_points_h  # [3, H*W]
    return world_points.T  # [H*W, 3]

def _project_to_world(camera: Cameras, depth: torch.Tensor) -> torch.Tensor:
    """
    Projects depth map to world coordinates.
    Args:
        camera: Cameras object containing camera parameters
        depth: [H, W] tensor of depth values
    Returns:
        [H*W, 3] tensor of points in world coordinates
    """
    H, W = depth.shape[:2]
    sample_vu = torch.stack(torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij'), dim=-1).to(camera.device)
    return _project_to_world_uv(camera, depth, sample_vu)

def project_to_world(camera: Cameras, depth: torch.Tensor, sample_uv: torch.Tensor) -> torch.Tensor:
    return _project_to_world_uv(camera, depth, sample_uv)

def get_viewmat(optimized_camera_to_world):
    """
    function that converts c2w to gsplat world2camera matrix, using compile for some speed
    """
    R = optimized_camera_to_world[:3, :3]  # 3 x 3
    T = optimized_camera_to_world[:3, 3:4]  # 3 x 1
    # flip the z and y axes to align with gsplat conventions
    R = R * torch.tensor([[1, -1, -1]], device=R.device, dtype=R.dtype)
    # analytic matrix inverse to get world2camera matrix
    R_inv = R.T
    T_inv = -R_inv @ T 
    viewmat = torch.zeros(4, 4, device=R.device, dtype=R.dtype)
    viewmat[3, 3] = 1.0  # homogenous
    viewmat[:3, :3] = R_inv
    viewmat[:3, 3:4] = T_inv
    return viewmat

def _map_world_to_camera(world_points: torch.Tensor, camera: Cameras) -> torch.Tensor:
    """
    Maps world points to camera coordinates.
    Args:
        world_points: [N, 3] tensor of points in world coordinates
        camera: Cameras object containing camera parameters
    Returns:
        [N, 2] tensor of points in camera coordinates (u, v)
    """
    device = camera.device

    # cam_to_world = torch.eye(4, device=device)
    # cam_to_world[:3, :4] = camera.camera_to_worlds[0]
    world_to_cam = get_viewmat(camera.camera_to_worlds)  # [N, 4, 4]

    world_points_h = torch.cat([world_points, torch.ones_like(world_points[:, :1])], dim=1)  # [N, 4]
    cam_points_h = (world_to_cam @ world_points_h.T).T  # [N, 4]
    cam_points = cam_points_h[:, :3] / cam_points_h[:, 3:].clamp(min=1e-8)  # [N, 3]

    K = torch.tensor([[camera.fx, 0, camera.cx],
                    [0, camera.fy, camera.cy],
                    [0, 0, 1]], device=device).float()  # [3, 3]
    uv_h = (K @ cam_points.T).T
    uv = uv_h[:, :2] / uv_h[:, 2:3]  # [N, 2]
    return uv  # [N, 2]

def get_visible_regions(cameras: Cameras, depths: list[torch.Tensor], target_camera: Cameras) -> torch.Tensor:
    H, W = depths[0].shape[:2]
    covisible_uv = torch.zeros((H, W), dtype=torch.bool, device=target_camera.device)

    for idx in range(len(cameras)):
        world_points = _project_to_world(cameras[idx][0], depths[idx])
        uv = _map_world_to_camera(world_points, target_camera[idx])
        uv_long = uv.round().long()

        H, W = target_camera.height[idx], target_camera.width[idx]
        valid_uv_mask = (
            (uv_long[:, 0] >= 0) & (uv_long[:, 0] < W) &
            (uv_long[:, 1] >= 0) & (uv_long[:, 1] < H)
        )
        uv_valid = uv_long[valid_uv_mask]
        covisible_uv[uv_valid[:, 1], uv_valid[:, 0]] = True

    return covisible_uv


def get_visible_regions_2(target_cameras: Cameras, world_points: torch.Tensor) -> list[torch.Tensor]:
    visible_regions: list[torch.Tensor] = []
    for camera in target_cameras:
        uv = _map_world_to_camera(world_points, camera)
        uv_long = uv.round().long()

        H, W = camera.height, camera.width
        valid_uv_mask = (
            (uv_long[:, 0] >= 0) & (uv_long[:, 0] < W) &
            (uv_long[:, 1] >= 0) & (uv_long[:, 1] < H)
        )
        uv_valid = uv_long[valid_uv_mask]
        visible_regions.append(uv_valid)

    return visible_regions
