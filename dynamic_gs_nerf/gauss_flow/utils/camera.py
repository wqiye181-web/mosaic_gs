import numpy as np
from dataclasses import dataclass
import pdb

@dataclass
class CameraInfo:
    cam2world: np.ndarray
    K: np.ndarray
    depth: np.ndarray


def _map_depth_to_world(depth: np.ndarray, cam2world: np.ndarray, K: np.ndarray) -> np.ndarray:
    height, width = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    y_indices, x_indices = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing='ij'
    )
    index_grid = np.stack((x_indices - cx, y_indices - cy, np.ones_like(x_indices)), axis=-1)  # [H, W, 3]
    points_cam = (index_grid * depth[..., None] / np.array([fx, fy, 1], dtype=np.float32)).reshape((-1, 3))
    points_homogeneous = np.concatenate([points_cam, np.ones_like(points_cam[..., :1])], axis=-1)  # [H*W, 4]
    points3d = (points_homogeneous @ cam2world.T)[:, :3].astype(np.float32)
    uv = np.stack((x_indices, y_indices), axis=-1)  # [H, W, 2]
    valid_mask = (depth > 0) & ~np.isnan(depth)

    return points3d, uv, valid_mask

def _map_points_to_camera(points3d: np.ndarray, cam2world: np.ndarray, K: np.ndarray) -> np.ndarray:
    world2cam = np.linalg.inv(cam2world)
    points_homogeneous = np.concatenate([points3d, np.ones((points3d.shape[0], 1))], axis=-1)  # [N, 4]
    points3d_cam = (points_homogeneous @ world2cam.T)[:, :3]

    uv_hom = (K @ points3d_cam.T).T
    uv_hom[:, 2] = np.where(uv_hom[:, 2] == 0, 1e-10, uv_hom[:, 2])  # Avoid division by zero
    uv_map = uv_hom[:, :2] / uv_hom[:, 2:3]
    return np.round(uv_map).astype(np.int32)

def get_camera_flow(camera_t: CameraInfo, camera_t_1: CameraInfo) -> np.ndarray:
    points3d, uv, valid_mask = _map_depth_to_world(
        camera_t.depth, camera_t.cam2world, camera_t.K
    )
    uv_warped = _map_points_to_camera(points3d, camera_t_1.cam2world, camera_t_1.K)
    camera_flow = uv - uv_warped.reshape(uv.shape)
    return camera_flow, valid_mask

def map_depth_to_world(depth: np.ndarray, rgb_img: np.ndarray, cam2world: np.ndarray, K: np.ndarray) -> np.ndarray:
    points3d = _map_depth_to_world(depth, cam2world, K)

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

def get_new_points(prev_points: np.ndarray, new_points: np.ndarray, flow: np.ndarray) -> np.ndarray:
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

    return points


def get_new_points_from_sam(prev_points: np.ndarray, new_points: np.ndarray, masks: np.ndarray, bboxes: np.ndarray) -> np.ndarray:
    h, w = prev_points.shape[:2]
    dynamic_regions = np.zeros((h, w), dtype=np.uint8)
    for mask in masks:
        dynamic_regions = dynamic_regions | (mask[0].astype(np.uint8))
    new_points[dynamic_regions == 1, 6] = True

    movement_regions = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in bboxes:
        movement_regions[y1:y2, x1:x2] = 1

    new_points[movement_regions == 0, 6] = prev_points[movement_regions == 0, 6]
    return new_points

