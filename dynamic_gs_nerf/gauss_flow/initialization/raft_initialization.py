from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Type

import cv2
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from skimage.metrics import structural_similarity as ssim
import open3d as o3d

import torch
from torchvision.models.optical_flow import raft_large
import torchvision.transforms as T

from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.sam2_video_predictor import SAM2VideoPredictor

from cotracker.utils.visualizer import Visualizer
from cotracker.predictor import CoTrackerOnlinePredictor

from gauss_flow.initialization.file_initialization import BaseInitializationConfig, BaseInitialization
from gauss_flow.utils.visualization import visualize_flow, save_masks, visualize_ssim_difference, get_cotracker_vis_dir
from gauss_flow.utils.visualizer import VisVisualizer

import pdb

@dataclass
class FrameInfo:
    rgb_img: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    cam2world: np.ndarray

def _map_points_to_camera(points3d: np.ndarray, cam2world: np.ndarray, K: np.ndarray) -> np.ndarray:
    world2cam = np.linalg.inv(cam2world)
    points_homogeneous = np.concatenate([points3d, np.ones((points3d.shape[0], 1))], axis=-1)  # [N, 4]
    points3d_cam = (points_homogeneous @ world2cam.T)[:, :3]

    uv_hom = (K @ points3d_cam.T).T
    uv_hom[:, 2] = np.where(uv_hom[:, 2] == 0, 1e-10, uv_hom[:, 2])  # Avoid division by zero
    uv_map = uv_hom[:, :2] / uv_hom[:, 2:3]
    return np.round(uv_map).astype(np.int32)

def _map_points_to_camera_2(points3d: np.ndarray, cam2world: np.ndarray, K: np.ndarray) -> np.ndarray:
    world2cam = np.linalg.inv(cam2world)
    points_homogeneous = np.concatenate([points3d, np.ones((points3d.shape[0], 1))], axis=-1)  # [N, 4]
    points3d_cam = (points_homogeneous @ world2cam.T)[:, :3]

    uv_hom = (K @ points3d_cam.T).T
    uv_hom[:, 2] = np.where(uv_hom[:, 2] == 0, 1e-10, uv_hom[:, 2])  # Avoid division by zero
    uv_map = uv_hom[:, :2] / uv_hom[:, 2:3]
    return np.round(uv_map).astype(np.int32), points3d_cam

def _map_uv_to_camera(uv: np.ndarray, depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Map UV coordinates to 3D points in camera coordinates.
    
    Parameters:
        uv (np.ndarray): UV coordinates of shape (H, W, 2).
        depth (np.ndarray): Depth map of shape (H, W).
        K (np.ndarray): Camera intrinsic matrix of shape (3, 3).
        
    Returns:
        np.ndarray: 3D points in camera coordinates of shape (H*W, 3).
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    index_grid = np.stack((uv[..., 0] - cx, uv[..., 1] - cy, np.ones_like(uv[..., 0])), axis=-1)  # [H, W, 3]
    points_cam = (index_grid * depth[..., None] / np.array([fx, fy, 1], dtype=np.float32)).reshape((-1, 3))
    
    return points_cam

def map_camera_to_uv(points3d: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Map 3D points in camera coordinates to UV coordinates.
    
    Parameters:
        points3d (np.ndarray): 3D points in camera coordinates of shape (N, 3).
        K (np.ndarray): Camera intrinsic matrix of shape (3, 3).
        
    Returns:
        np.ndarray: UV coordinates of shape (N, 2).
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = points3d[:, 0] / points3d[:, 2] * fx + cx
    y = points3d[:, 1] / points3d[:, 2] * fy + cy
    uv = np.stack((x, y), axis=-1)  # [N, 2]
    
    return uv

def map_depth_to_camera(depth: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Map depth to 3D points in camera coordinates and generate UV coordinates.
    
    Parameters:
        depth (np.ndarray): Depth map of shape (H, W).
        K (np.ndarray): Camera intrinsic matrix of shape (3, 3). 
        
    Returns:   
        tuple: A tuple containing:
            - points3d (np.ndarray): 3D points in camera coordinates of shape (H*W, 3).
            - uv (np.ndarray): UV coordinates of shape (H, W, 2).
            - valid_mask (np.ndarray): Mask indicating valid depth values of shape (H, W).
    """
    height, width = depth.shape

    y_indices, x_indices = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing='ij'
    )
    uv = np.stack((x_indices, y_indices), axis=-1)  # [H, W, 2]
    points3d = _map_uv_to_camera(uv, depth, K)
    
    valid_mask = (depth > 0) & ~np.isnan(depth)
    return points3d, uv, valid_mask

def map_depth_to_other_camera(depth: np.ndarray, K: np.ndarray, cam2world: np.ndarray, cam2world_target: np.ndarray) -> np.ndarray:
    rel_matrix = cam2world_target @ np.linalg.inv(cam2world)
    points3d, _, valid_mask = _map_depth_to_camera(depth,  K)

    points3d = np.concatenate((points3d, np.ones((points3d.shape[0], 1))), axis=1) 
    points3d_frame = (points3d @ rel_matrix.T)[:, :3]
    points3d_frame = points3d_frame.reshape(depth.shape[0], depth.shape[1], 3)
    return points3d_frame, valid_mask

def _map_uv_to_world(uv: np.ndarray, depth: np.ndarray, cam2world: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    index_grid = np.stack((uv[..., 0] - cx, uv[..., 1] - cy, np.ones_like(uv[..., 0])), axis=-1)  # [H, W, 3]
    points_cam = (index_grid * depth[..., None] / np.array([fx, fy, 1], dtype=np.float32)).reshape((-1, 3))
    points_homogeneous = np.concatenate([points_cam, np.ones_like(points_cam[..., :1])], axis=-1)  # [H*W, 4]
    points3d = (points_homogeneous @ cam2world.T)[:, :3].astype(np.float32)
    valid_mask = (depth > 0) & ~np.isnan(depth)
    return points3d, valid_mask

def _map_depth_to_camera(depth:np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Map depth to 3D points in camera coordinates and generate UV coordinates.
    
    Parameters:
        depth (np.ndarray): Depth map of shape (H, W).
        K (np.ndarray): Camera intrinsic matrix of shape (3, 3). 
        
    Returns:   
        tuple: A tuple containing:
            - points3d (np.ndarray): 3D points in camera coordinates of shape (H*W, 3).
            - uv (np.ndarray): UV coordinates of shape (H, W, 2).
            - valid_mask (np.ndarray): Mask indicating valid depth values of shape (H, W).
    """
    height, width = depth.shape

    y_indices, x_indices = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing='ij'
    )
    uv = np.stack((x_indices, y_indices), axis=-1)  # [H, W, 2]
    points3d = _map_uv_to_camera(uv, depth, K)
    
    valid_mask = (depth > 0) & ~np.isnan(depth)
    return points3d, uv, valid_mask

def _map_depth_to_world(depth: np.ndarray, cam2world: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = depth.shape

    y_indices, x_indices = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing='ij'
    )
    uv = np.stack((x_indices, y_indices), axis=-1)  # [H, W, 2]
    points3d, valid_mask = _map_uv_to_world(uv, depth, cam2world, K)

    return points3d, uv, valid_mask

def _get_camera_flow(frame_t: FrameInfo, frame_t_1: FrameInfo) -> np.ndarray:
    points3d, uv, valid_mask = _map_depth_to_world(
        frame_t.depth, frame_t.cam2world, frame_t.K
    )
    uv_warped = _map_points_to_camera(points3d, frame_t_1.cam2world, frame_t_1.K)
    uv_warped = uv_warped.reshape(uv.shape)
    camera_flow = uv_warped - uv

    valid_mask = valid_mask & (uv_warped[..., 0] >= 0) & (uv_warped[..., 0] < frame_t_1.rgb_img.shape[1]) & \
                 (uv_warped[..., 1] >= 0) & (uv_warped[..., 1] < frame_t_1.rgb_img.shape[0])
    return camera_flow, valid_mask, points3d

def _get_warped_image(camera_flow: np.ndarray, rgb_img: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    h, w = rgb_img.shape[:2]
    x, y = np.meshgrid(np.arange(w), np.arange(h))

    mask = (~valid_mask).astype(np.uint8) * 255
    flow_x = camera_flow[..., 0].astype(np.float32)
    flow_y = camera_flow[..., 1].astype(np.float32)
    # flow_x = cv2.inpaint(camera_flow[..., 0].astype(np.float32), mask, 3, flags=cv2.INPAINT_TELEA)
    # flow_y = cv2.inpaint(camera_flow[..., 1].astype(np.float32), mask, 3, flags=cv2.INPAINT_TELEA)
    map_x = (x - flow_x).astype(np.float32)
    map_y = (y - flow_y).astype(np.float32)
    map_x[~valid_mask] = -1
    map_y[~valid_mask] = -1

    warped_img = cv2.remap(rgb_img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped_img

def _get_dssim(prev_img: np.ndarray, next_img: np.ndarray) -> np.ndarray:
    prev_gray = cv2.cvtColor(prev_img, cv2.COLOR_RGB2GRAY)
    next_gray = cv2.cvtColor(next_img, cv2.COLOR_RGB2GRAY)
    score, ssim_val = ssim(prev_gray, next_gray, full=True)
    diff = 1 - ssim_val
    return diff

def estimate_rigid_transform(P, Q):
    """
    Estimate 3D rigid transform (R, t) such that: Q ≈ R @ P + t

    Parameters:
        P: (N, 3) array of source 3D points
        Q: (N, 3) array of destination 3D points

    Returns:
        R: (3, 3) rotation matrix
        t: (3,) translation vector
        T: (4, 4) transformation matrix
    """
    assert P.shape == Q.shape
    N = P.shape[0]

    # Step 1: Compute centroids
    centroid_P = np.mean(P, axis=0)
    centroid_Q = np.mean(Q, axis=0)

    # Step 2: Center the points
    P_centered = P - centroid_P
    Q_centered = Q - centroid_Q

    # Step 3: Compute covariance matrix
    H = P_centered.T @ Q_centered

    # Step 4: Compute SVD
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Step 5: Handle reflection case (if det(R) = -1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Step 6: Compute translation
    t = centroid_Q - R @ centroid_P

    # Step 7: Assemble 4x4 transformation matrix
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    return T

@dataclass
class DepthInitializationConfig(BaseInitializationConfig):
    """Basic initialization config"""

    _target: Type = field(default_factory=lambda: DepthInitialization)
    """_target: target class to instantiate"""
    depth_unit_scale_factor: float = 1.0
    """Scale factor for depth values to match the unit scale of the scene."""
    downscale_factor: int = 2
    """The downscale factor for the images during initialization."""
    frame_stride: int = 2
    """Frame stride for extracting initialization points."""
    video_stride: int = 10
    """Video stride for processing video frames."""
    flow_threshold_scene: float = 0.005
    """Video stride for processing video frames."""
    flow_threshold_img: float = 3
    """Threshold for optical flow to consider a point as dynamic."""
    segmentation_threshold: float = 0.8
    """Threshold for segmentation masks to consider a region as dynamic."""
    countour_area_threshold: float = 0.02
    """Threshold for contour area to consider a region as dynamic."""
    proximity_threshold: float = 0.03
    """Threshold for proximity to consider points new."""
    visualization: bool = False
    """Flag to enable visualization of the initialization process."""
    device: str = "cuda"
    """Device to use for processing, e.g., 'cuda' or 'cpu'."""


class DepthInitialization(BaseInitialization):
    """A class for extarcting initial points from a file."""

    config: DepthInitializationConfig

    def __init__(self, config: DepthInitializationConfig):
        super().__init__(config)
        self._sam_img_predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2-hiera-large", 
                                                                     device=self.config.device, 
                                                                     mode="eval")
        self._sam_video_tracker = SAM2VideoPredictor.from_pretrained("facebook/sam2-hiera-large",
                                                                     device=self.config.device,  
                                                                     mode="eval")
        self._flow_vis: VisVisualizer | None = None

    
    def _downscale_masks(self, masks_by_obj: dict[int, np.ndarray]) -> np.ndarray:
        cv2_factor = 1.0 / self.config.downscale_factor
        return {k: cv2.resize(v.astype(np.uint8), (0, 0), fx=cv2_factor, fy=cv2_factor).astype(np.bool_) for k, v in masks_by_obj.items()}

    def _extract_downscaled_img(self, filename: str):
        rgb_img = cv2.imread(filename, cv2.IMREAD_COLOR)
        rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
        cv2_factor = 1.0 / self.config.downscale_factor
        rgb_img = cv2.resize(rgb_img, (0, 0), fx=cv2_factor, fy=cv2_factor)
        return rgb_img

    def _extract_downscaled_depth(self, filename: str):
        depth_img = np.load(filename)
        cv2_factor = 1.0 / self.config.downscale_factor
        depth_img = cv2.resize(depth_img, (0, 0), fx=cv2_factor, fy=cv2_factor, interpolation=cv2.INTER_NEAREST)
        return depth_img

    def _get_cams_matrices(self, cams: dict[str, list], frame_num: int):
        downscale_factor = self.config.downscale_factor
        fx, fy = cams["fx"][frame_num] / downscale_factor, cams["fy"][frame_num] / downscale_factor
        cx, cy = cams["cx"][frame_num] / downscale_factor, cams["cy"][frame_num] / downscale_factor
        return cams["camera_to_worlds"][frame_num], np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    
    def _extract_frame_info(self, img_filenames: list[Path], depth_filenames: list[Path], cams: dict[str, list], frame_num: int) -> FrameInfo:
        rgb_img = self._extract_downscaled_img(img_filenames[frame_num])
        depth_img = self._extract_downscaled_depth(depth_filenames[frame_num])
        depth_img *= self.config.depth_unit_scale_factor
        cam2world, K = self._get_cams_matrices(cams, frame_num)
        return FrameInfo(rgb_img=rgb_img, depth=depth_img, K=K, cam2world=cam2world)
    
    def _get_motion_flow(self, optical_flow: np.ndarray, camera_flow: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        motion_flow = optical_flow - camera_flow
        motion_flow[~valid_mask] = 0
        return motion_flow
    
    @abstractmethod
    def _get_optical_flow(self, curr_img: np.ndarray, next_img: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Optical flow extraction is not implemented in this base class. Please implement it in subclasses.")

    def _get_flow_difference(self, flow: np.ndarray) -> np.ndarray:
        h, w = flow.shape[:2]
        flow_threshold = (h ** 2 + w ** 2) ** 0.5 * self.config.flow_threshold_scene
        flow_magnitude = np.round(np.linalg.norm(flow, axis=-1)).astype(np.uint8)
        img_diff = np.zeros_like(flow)
        img_diff[flow_magnitude > flow_threshold] = flow[flow_magnitude > flow_threshold]

        return img_diff
    
    def _get_cluster_bounding_boxes(self, cluster_map: np.ndarray):
        bboxes = []
        cluster_ids = np.unique(cluster_map)
        cluster_ids = cluster_ids[cluster_ids != -1]  # Exclude background/unlabeled

        pad = 5
        img_h, img_w = cluster_map.shape[:2]
        min_area = img_h * img_w * self.config.countour_area_threshold
        for cluster_id in cluster_ids:
            contours, _ = cv2.findContours((cluster_map == cluster_id).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                countour_area = cv2.contourArea(cnt)
                if countour_area > min_area:
                    x, y, w, h = cv2.boundingRect(cnt)
                    bboxes.append([x - pad, y - pad, x + w + pad, y + h + pad])

        return np.array(bboxes)

    def _extract_difference_regions(self, img_diff: np.ndarray) -> np.ndarray:
        img_h, img_w = img_diff.shape[:2]
        cluster_map = -np.ones((img_h, img_w), dtype=np.int32)
        fx, fy = img_diff[..., 0], img_diff[..., 1]
        magnitude = np.linalg.norm(img_diff, axis=-1, keepdims=True)
        valid_mask = (magnitude > self.config.flow_threshold_img).squeeze(-1)
        if valid_mask.sum() == 0:
            return cluster_map, np.array([])

        angles_deg = np.degrees(np.arctan2(fy, fx))[valid_mask]
        min_angle = np.min(angles_deg)

        hist, bin_edges = np.histogram(angles_deg, bins=5, range=(min_angle, min_angle + 360))
        dominant_bins = np.where(hist > 50)[0]
        n_clusters = len(dominant_bins)
        if n_clusters == 0:
            return cluster_map, np.array([])

        flow_norm = (img_diff / (magnitude + 1e-6))[valid_mask]
        flow_vectors = flow_norm.reshape(-1, 2)

        kmeans = KMeans(n_clusters=n_clusters).fit(flow_vectors)
        cluster_map[valid_mask] = kmeans.labels_

        return cluster_map, self._get_cluster_bounding_boxes(cluster_map)
    
    def _get_dynamic_regions(self, motion_flow: np.ndarray, tracked_items: dict[int, np.ndarray] | None, ) -> np.ndarray:
        img_diff = self._get_flow_difference(motion_flow)
        if tracked_items is not None:
            for mask in tracked_items.values():
                img_diff[mask > 0] = 0

        cluster_map, rectangles = self._extract_difference_regions(img_diff)
        return cluster_map, rectangles  
    
    def _get_dynamic_regions_3d(
            self, 
            motion_flow_dense: np.ndarray,
            tracked_items: dict[int, np.ndarray] | None, 
        ) -> np.ndarray:
        if tracked_items is not None:
            for mask in tracked_items.values():
                motion_flow_dense[mask > 0] = 0
        
        cluster_map, rectangles = self._extract_difference_regions(motion_flow_dense)
        return cluster_map, rectangles

    def _generate_masks(self, img: np.ndarray, rectangles: np.ndarray) -> np.ndarray:
        if len(rectangles) == 0:
            return []
        
        with torch.inference_mode(), torch.autocast(self.config.device, dtype=torch.bfloat16):
            self._sam_img_predictor.set_image(img)
            masks, scores, _ = self._sam_img_predictor.predict(box=rectangles, multimask_output=False)

        masks = masks[scores > self.config.segmentation_threshold]
        masks = masks[np.newaxis, ...] if masks.ndim != 4 else masks
        if masks.shape[1] == 0:
            return []

        return masks 
    
    def _get_dynamic_mask(self, rgb_img: np.ndarray, masks: np.ndarray) -> np.ndarray:
        h, w = rgb_img.shape[:2]
        dynamic_mask = np.zeros((h, w), dtype=np.bool_)
        for mask in masks:
            dynamic_mask = dynamic_mask | (mask[0].astype(np.bool_))
        return dynamic_mask
    
    def _get_frame_points(self, points3d: np.ndarray, rgb_img: np.ndarray, video_segment: dict[int, np.ndarray], uv_correspondence: np.ndarray) -> np.ndarray:
        h, w = rgb_img.shape[:2]
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        for ann_id, mask in video_segment.items():
            combined_mask[mask] = ann_id
        
        valid_mask = np.zeros((h, w), dtype=bool)
        valid_mask[uv_correspondence[:, 1], uv_correspondence[:, 0]] = True
        points_info = np.concatenate([points3d, 
                                      rgb_img[valid_mask].reshape(-1, 3), 
                                      combined_mask[valid_mask].reshape(-1, 1)], axis=-1)
        return points_info
    
    def _get_updated_points_old(self, points_info: np.ndarray, frame_points_info: np.ndarray) -> np.ndarray:
        if points_info is None:
            return frame_points_info
        
        curr_segm_ids = np.unique(frame_points_info[:, 6].astype(np.int32))
        curr_segm_ids = curr_segm_ids[curr_segm_ids != 0]

        remove_mask = ~np.isin(points_info[:, 6].astype(np.int32), curr_segm_ids)
        add_mask = np.isin(frame_points_info[:, 6].astype(np.int32), curr_segm_ids)
        points_info = np.concatenate([points_info[remove_mask], frame_points_info[add_mask]], axis=0)
        tree = cKDTree(points_info[:, :3])

        next_points3d = frame_points_info[:, :3]
        distances, _ = tree.query(next_points3d, k=1)
        unseen_mask = distances > self.config.proximity_threshold
        unseen_points_info = frame_points_info[unseen_mask]
        if unseen_points_info.shape[0] == 0:
            return points_info

        points_info = np.concatenate([points_info, unseen_points_info], axis=0)
        return points_info
    
    def _get_updated_points(self, points_info: np.ndarray, frame_points_info: np.ndarray, transformations: dict[int, np.ndarray], cam2world: np.ndarray, K: np.ndarray, rgb_image: np.ndarray) -> np.ndarray:
        if points_info is None:
            points_info = frame_points_info
        else:
            tree = cKDTree(points_info[:, :3])

            next_points3d = frame_points_info[:, :3]
            distances, _ = tree.query(next_points3d, k=1)
            unseen_mask = distances > self.config.proximity_threshold
            unseen_points_info = frame_points_info[unseen_mask]
            points_info = np.concatenate([points_info, unseen_points_info], axis=0)

        next_points_info = points_info.copy()
        for ann_id, T in transformations.items():
            mask = next_points_info[:, 6] == ann_id
            points3d = next_points_info[mask, :3]
            transformed_points3d = (T[:3, :3] @ points3d.T + T[:3, 3:]).T
            next_points_info[mask, :3] = transformed_points3d

        if self.config.visualization:
            segmented_points_info = points_info[points_info[:, 6] > 0]
            segmented_next_points_info = next_points_info[next_points_info[:, 6] > 0]

            uv_curr, points3d_cam = _map_points_to_camera_2(segmented_points_info[:, :3], cam2world, K)
            uv_next = _map_points_to_camera(segmented_next_points_info[:, :3], cam2world, K)
            flow = uv_next - uv_curr

            uv_curr = np.round(uv_curr).astype(np.int32)
            valid_mask = (uv_curr[..., 0] >= 0) & (uv_curr[..., 0] < rgb_image.shape[1]) & \
                         (uv_curr[..., 1] >= 0) & (uv_curr[..., 1] < rgb_image.shape[0])
            uv_curr = uv_curr[valid_mask]
            points3d_cam = points3d_cam[valid_mask]
            segmented_points_info = segmented_points_info[valid_mask]
            flow = flow[valid_mask]
             
            curr_rgb_img = np.zeros_like(rgb_image, dtype=np.uint8)
            curr_rgb_img[uv_curr[..., 1], uv_curr[..., 0]] = segmented_points_info[:, 3:6].astype(np.uint8)
            self._flow_vis.add_new_frame(curr_rgb_img, points3d_cam, uv_curr, flow)

        return next_points_info
    
    def _propagate_in_video(self, inference_state, start_frame_idx: int, max_frame_num_to_track: int | None = None, reverse: bool = False) -> dict[int, dict]:
        """Propagate the segmentation masks in the video."""
        video_segments = {}
        for out_frame_idx, out_obj_ids, out_mask_logits in self._sam_video_tracker.propagate_in_video(
            inference_state, start_frame_idx=start_frame_idx, max_frame_num_to_track=max_frame_num_to_track, reverse=reverse
        ):
            video_segments[out_frame_idx] = {
                out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()[0]
                for i, out_obj_id in enumerate(out_obj_ids)
            }
        return video_segments
    
    def _extract_masks_prev(self, curr_frame: FrameInfo, next_frame: FrameInfo, video_segment: dict[int, np.ndarray], filename: str) -> dict[int, np.ndarray]:
        camera_flow, valid_mask, _ = _get_camera_flow(curr_frame, next_frame)
        optical_flow = self._get_optical_flow(curr_frame.rgb_img, next_frame.rgb_img)
        motion_flow = self._get_motion_flow(optical_flow, camera_flow, valid_mask)

        img_diff, dynamic_regions = self._get_dynamic_regions(motion_flow, tracked_items=video_segment)
        masks = self._generate_masks(curr_frame.rgb_img, dynamic_regions)

        if self.config.visualization:
            visualize_flow(camera_flow, next_frame.rgb_img, curr_frame.rgb_img, valid_mask, f"{filename}_camera_flow.png")
            # visualize_flow(optical_flow, curr_frame.rgb_img, frame_info.rgb_img, valid_mask, f"{folder}/{vis_filename}_optical_flow.png")
            visualize_flow(motion_flow, curr_frame.rgb_img, next_frame.rgb_img, valid_mask, f"{filename}_motion_flow.png")
            # visualize_ssim_difference(current_img, warped_img, img_diff, dynamic_regions, f"{folder}/{vis_filename}_diff.png")   
            if video_segment is not None:
                save_masks(next_frame.rgb_img, video_segment.values(), f"{filename}.png", input_boxes=dynamic_regions, borders=True)   

        return masks
    
    def _extract_masks(self, curr_frame: FrameInfo, next_frame: FrameInfo, video_segment: dict[int, np.ndarray], filename: str) -> dict[int, np.ndarray]:
        camera_flow, valid_mask, _ = _get_camera_flow(next_frame, curr_frame)
        warped_img = _get_warped_image(camera_flow, next_frame.rgb_img, valid_mask)

        current_img = curr_frame.rgb_img.copy()
        current_img[warped_img == 0] = 0  # Set pixels in warped image to zero if they are not valid
        optical_flow = self._get_optical_flow(current_img, warped_img)
        motion_flow = optical_flow

        img_diff, dynamic_regions = self._get_dynamic_regions(motion_flow, tracked_items=video_segment)
        masks = self._generate_masks(curr_frame.rgb_img, dynamic_regions)

        if self.config.visualization:
            visualize_flow(camera_flow, next_frame.rgb_img, curr_frame.rgb_img, valid_mask, f"{filename}_camera_flow.png")
            visualize_flow(motion_flow, current_img, warped_img, valid_mask, f"{filename}_motion_flow.png")
            if video_segment is not None:
                save_masks(current_img, video_segment.values(), f"{filename}.png", input_boxes=dynamic_regions, borders=True)   

        return masks
    
    def _extract_masks_3d(self, curr_frame: FrameInfo, next_frame: FrameInfo, video_segment: dict[int, np.ndarray], filename: str) -> dict[int, np.ndarray]:
        points3d_cam_curr, uv_curr, valid_mask = map_depth_to_camera(curr_frame.depth, curr_frame.K)
        optical_flow = self._get_optical_flow(curr_frame.rgb_img, next_frame.rgb_img)
        uv_curr = uv_curr.astype(np.int32)
        uv_next = uv_curr + optical_flow.reshape(uv_curr.shape)
        uv_next = np.round(uv_next).astype(np.int32)
        valid_mask = valid_mask & (uv_next[..., 0] >= 0) & (uv_next[..., 0] < curr_frame.depth.shape[1]) & \
                    (uv_next[..., 1] >= 0) & (uv_next[..., 1] < curr_frame.depth.shape[0])
        
        points3d_cam_curr = points3d_cam_curr[valid_mask.flatten()]
        uv_curr = uv_curr[valid_mask]
        uv_next = uv_next[valid_mask]
        curr_depth = curr_frame.depth[valid_mask]

        points3d_cam_next, _ = map_depth_to_other_camera(next_frame.depth, next_frame.K, next_frame.cam2world, curr_frame.cam2world)
        points3d_cam_next = points3d_cam_next[uv_next[..., 1], uv_next[..., 0]].reshape(-1, 3)

        next_depth = next_frame.depth[uv_next[..., 1], uv_next[..., 0]]
        add_valid_mask = (next_depth > 0) & ~np.isnan(next_depth)
        points3d_cam_curr = points3d_cam_curr[add_valid_mask.flatten()]
        points3d_cam_next = points3d_cam_next[add_valid_mask.flatten()]
        uv_curr = uv_curr[add_valid_mask]
        uv_next = uv_next[add_valid_mask]

        uv_next_mapped = map_camera_to_uv(points3d_cam_next, curr_frame.K)
        motion_flow = uv_next_mapped - uv_curr

        motion_flow_dense = np.zeros_like(optical_flow, dtype=np.float32)
        motion_flow_dense[uv_curr[..., 1], uv_curr[..., 0]] = motion_flow

        vis_mask = np.ones_like(valid_mask, dtype=np.bool_)
        visualize_flow(motion_flow_dense, curr_frame.rgb_img, next_frame.rgb_img, vis_mask, f"{filename}_motion_flow.png")

        img_diff, dynamic_regions = self._get_dynamic_regions_3d(motion_flow_dense, video_segment)
        masks = self._generate_masks(curr_frame.rgb_img, dynamic_regions)
        if self.config.visualization:
            self._flow_vis.add_new_frame(curr_frame.rgb_img, points3d_cam_curr, uv_curr, motion_flow)

        points3d_cam_curr_h = np.concatenate((points3d_cam_curr, np.ones((points3d_cam_curr.shape[0], 1))), axis=1)  # [N, 4]
        points3d_world_curr = (points3d_cam_curr_h @ curr_frame.cam2world.T)[:, :3]

        points3d_cam_next_h = np.concatenate((points3d_cam_next, np.ones((points3d_cam_next.shape[0], 1))), axis=1)  # [N, 4]
        points3d_world_next = (points3d_cam_next_h @ curr_frame.cam2world.T)[:, :3]

        return masks, (points3d_world_curr, points3d_world_next, uv_curr)

    def _correct_mask_based_on_depth(self, video_segment: dict[int, np.ndarray], depth: np.ndarray) -> dict[int, np.ndarray]:
        """Correct masks based on depth information."""
        if video_segment is None:
            return {}
        depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        inpainted = cv2.inpaint(depth_norm, (depth == 0).astype(np.uint8), inpaintRadius=3, flags=cv2.INPAINT_TELEA)
        depth_inpainted = inpainted.astype(np.float32) / 255.0
        grad_x = cv2.Sobel(depth_inpainted, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(depth_inpainted, cv2.CV_64F, 0, 1, ksize=3)
        depth_grad = np.sqrt(grad_x**2 + grad_y**2)

        corrected_masks: dict[int, np.ndarray] = {}
        for ann_id, seg_mask in video_segment.items():
            corrected_mask = seg_mask
            corrected_mask[depth_grad > 0.2] = 0  # Remove points with high depth gradient
            corrected_mask = cv2.morphologyEx(corrected_mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
            corrected_masks[ann_id] = corrected_mask > 0
        return corrected_masks
    
    def _extract_rigid_transformations(
            self, 
            curr_points3d: np.ndarray, 
            next_points3d: np.ndarray,
            video_segment: dict[int, np.ndarray] | None, 
            uv_correspondence: np.ndarray
        ) -> dict[int, np.ndarray]:
        """Extract rigid transformations between two frames."""
        if video_segment is None:
            return {}
        transfromations: dict[int, np.ndarray] = {}
        for ann_id, seg_mask in video_segment.items():
            points3d_mask = seg_mask[uv_correspondence[:, 1], uv_correspondence[:, 0]]

            curr_obj_points3d = curr_points3d[points3d_mask]
            next_obj_points3d = next_points3d[points3d_mask]
            
            T = estimate_rigid_transform(curr_obj_points3d, next_obj_points3d)
            transfromations[ann_id] = T
        return transfromations

    def _extract_rigid_transformations_ransac(
            self, 
            curr_points3d: np.ndarray, 
            next_points3d: np.ndarray,
            video_segment: dict[int, np.ndarray], 
            uv_correspondence: np.ndarray
        ) -> dict[int, np.ndarray]:
        """Extract rigid transformations between two frames using RANSAC."""
        transfromations: dict[int, np.ndarray] = {}
        for ann_id, seg_mask in video_segment.items():
            points3d_mask = seg_mask[uv_correspondence[:, 1], uv_correspondence[:, 0]]

            curr_obj_points3d = curr_points3d[points3d_mask]
            next_obj_points3d = next_points3d[points3d_mask]

            pcd_src = o3d.geometry.PointCloud()
            pcd_src.points = o3d.utility.Vector3dVector(curr_obj_points3d)

            pcd_dst = o3d.geometry.PointCloud()
            pcd_dst.points = o3d.utility.Vector3dVector(next_obj_points3d)

            correspondences = np.array([[i, i] for i in range(len(curr_obj_points3d))])
            correspondences = o3d.utility.Vector2iVector(correspondences)

            result = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
                pcd_src,
                pcd_dst,
                correspondences,
                max_correspondence_distance=0.005,  # adjust as needed
                estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
                ransac_n=3,
                checkers=[
                    o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(0.05)
                ],
                criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(50000, 50)
            )

            T = result.transformation
            transfromations[ann_id] = T
        return transfromations

    
    # TODO: refactor the way how I process segmentation files
    def get_init_points(self, img_filenames: list[Path], depth_filenames: list[Path], cams: dict[str, list], data_dir: Path) -> torch.Tensor:
        downsampling_dir_name = img_filenames[0].parent.name

        segmentation_dir = data_dir / "segmentation_jpg" / downsampling_dir_name
        segmentation_dir.mkdir(parents=True, exist_ok=True)
        points_info_file: Path = data_dir / "points_info" / downsampling_dir_name / "points_info.npy"
        if points_info_file.exists():
            print(f"Points info already exists at {points_info_file}. Skipping initialization.")
            return np.load(points_info_file), sorted(str(path) for path in segmentation_dir.glob("*.npy"))

        curr_frame: FrameInfo | None = None
        inference_state = self._sam_video_tracker.init_state(video_path=str(img_filenames[0].parent), 
                                                             offload_video_to_cpu=True)

        video_segments: dict[int, dict]  = {}
        ann_obj_id = 1  # Initialize object ID for SAM tracker
        should_propogate = False
        points_by_frame: dict[int, tuple] = {}
        stride = self.config.frame_stride

        if self.config.visualization:
            self._flow_vis: VisVisualizer = VisVisualizer(len(img_filenames) - 1)

        first_frame = self._extract_frame_info(img_filenames, depth_filenames, cams, 0)
        curr_frame = first_frame
        for frame_num in range(0, len(img_filenames) - stride, stride):
            if should_propogate and frame_num % self.config.video_stride == 0:
                # Propagate the masks in the video
                video_segments.update(self._propagate_in_video(inference_state, frame_num, self.config.video_stride - 1))

            frame_info = self._extract_frame_info(img_filenames, depth_filenames, cams, frame_num + stride)
            # masks = self._extract_masks_prev(
            #     curr_frame, frame_info, video_segments.get(frame_num), f"raft/{frame_num}"
            # )
            video_segment = video_segments.get(frame_num, {})
            video_segment = self._downscale_masks(video_segment)
            masks, points_tuple = self._extract_masks_3d(curr_frame, frame_info, video_segment, f"raft/{frame_num}")
            points_by_frame[frame_num] = points_tuple

            if len(masks) > 0:
                for mask in masks:
                    _, out_obj_ids, out_mask_logits = self._sam_video_tracker.add_new_mask(
                        inference_state=inference_state,
                        frame_idx=frame_num,
                        obj_id=ann_obj_id,
                        mask=mask[0],
                    )
                    ann_obj_id += 1
                num_to_next_propogation = self.config.video_stride - frame_num % self.config.video_stride
                video_segments.update(self._propagate_in_video(inference_state, frame_num, num_to_next_propogation - 1))
                should_propogate = True
            
            curr_frame = frame_info
            print(f"Finished extracting segmentation {frame_num}/{len(img_filenames)}")

        # Reverse tracking to propogate all masks to the first frame
        if should_propogate:
            video_segments.update(self._propagate_in_video(inference_state, frame_num, len(img_filenames)-frame_num))
            video_segments.update(self._propagate_in_video(inference_state, frame_num, reverse=True))
        
        if self.config.visualization:
            self._flow_vis.cleanup()

        segmentation_filenames: list[str] = []
        points_info: np.ndarray | None = None
        for frame_num in range(len(img_filenames)):
            video_segment = video_segments.get(frame_num, {})
            h, w = cams["height"][frame_num], cams["width"][frame_num]
            combined_mask = np.zeros((h, w), dtype=np.uint8)

            for ann_id, mask in video_segment.items():
                combined_mask[mask] = ann_id

            seg_filename = segmentation_dir / f"{img_filenames[frame_num].stem}.npy"
            np.save(seg_filename, combined_mask)
            
            segmentation_filenames.append(str(seg_filename))
            if frame_num % stride != 0 or frame_num >= len(img_filenames) - stride or frame_num > 0:
                continue

            video_segment = self._downscale_masks(video_segment)
            # points3d, uv, valid_mask = _map_depth_to_world(
            #     curr_frame.depth, curr_frame.cam2world, curr_frame.K
            # )
            # video_segment = self._correct_mask_based_on_depth(video_segment, curr_frame.depth)

            curr_frame = self._extract_frame_info(img_filenames, depth_filenames, cams, frame_num)
            points3d, next_points3d, uv_correspondence = points_by_frame[frame_num]
            frame_points_info = self._get_frame_points(points3d, curr_frame.rgb_img, video_segment, uv_correspondence)
            points_info = frame_points_info
            # frame_points_info = self._get_frame_points(points3d, curr_frame.rgb_img, video_segment, valid_mask)

            # transformations = self._extract_rigid_transformations(points3d, next_points3d, video_segment, uv_correspondence)
            # transformations = self._extract_rigid_transformations_ransac(points3d, next_points3d, video_segment, uv_correspondence)
            # points_info = self._get_updated_points(points_info, frame_points_info, transformations, first_frame.cam2world, first_frame.K, first_frame.rgb_img)
            # if video_segment is not None:
                # save_masks(curr_frame.rgb_img, video_segment.values(), f"raft/{frame_num}.png", borders=True)   

            print(f"Finished extracting points {frame_num}/{len(img_filenames)}")

        if self.config.visualization:
            self._flow_vis.close()
            
        points_info_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(points_info_file, points_info)
        return points_info, segmentation_filenames

    
@dataclass
class RaftInitializationConfig(DepthInitializationConfig):
    """RAFT initialization config"""

    _target: Type = field(default_factory=lambda: RaftInitialization)
    """_target: target class to instantiate"""


class RaftInitialization(DepthInitialization):
    """A class for extracting initial points using RAFT optical flow."""

    config: RaftInitializationConfig

    def __init__(self, config: RaftInitializationConfig):
        super().__init__(config)
        self._raft_predictor = raft_large(pretrained=True, progress=False).to(self.config.device).eval()
        self.transforms = T.Compose(
            [
                T.ConvertImageDtype(torch.float32),
                T.Normalize(mean=0.5, std=0.5),  # map [0, 1] into [-1, 1]
            ]
        )

    def _get_optical_flow(self, curr_img: np.ndarray, next_img: np.ndarray) -> np.ndarray:
        prev_tensor = self.transforms(torch.tensor(curr_img, device=self.config.device).permute(2, 0, 1)[None])
        curr_tensor = self.transforms(torch.tensor(next_img, device=self.config.device).permute(2, 0, 1)[None])

        with torch.no_grad():
            predicted_flows = self._raft_predictor(prev_tensor, curr_tensor)[-1]

        predicted_flows = predicted_flows.squeeze().permute(1, 2, 0).cpu().numpy()
        return predicted_flows
    
@dataclass
class CV2InitializationConfig(DepthInitializationConfig):
    """RAFT initialization config"""

    _target: Type = field(default_factory=lambda: CV2Initialization)
    """_target: target class to instantiate"""


class CV2Initialization(DepthInitialization):
    """A class for extracting initial points using OpenCV optical flow."""

    config: CV2InitializationConfig

    def _get_optical_flow(self, curr_img: np.ndarray, next_img: np.ndarray) -> np.ndarray:
        prev_gray = cv2.cvtColor(curr_img, cv2.COLOR_RGB2GRAY)
        next_gray = cv2.cvtColor(next_img, cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            prev=prev_gray, next=next_gray,
            flow=None, pyr_scale=0.5, levels=3, winsize=25,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        return flow
    
@dataclass
class CoTrackerInitializationConfig(DepthInitializationConfig):
    """RAFT initialization config"""

    _target: Type = field(default_factory=lambda: CoTrackerInitialization)
    """_target: target class to instantiate"""
    grid_size: int = 16
    """Grid size for the CoTracker."""
    grid_query_frame: int = 0
    """Query frame for the CoTracker to extract initial points."""


class CoTrackerInitialization(DepthInitialization):
    """A class for extracting initial points using OpenCV optical flow."""

    config: CoTrackerInitializationConfig

    def __init__(self, config: CoTrackerInitializationConfig):
        super().__init__(config)
        self._co_tracker: CoTrackerOnlinePredictor = torch.hub.load("facebookresearch/co-tracker", "cotracker3_online").to(self.config.device).eval()
        self._vis = Visualizer(save_dir=get_cotracker_vis_dir(), pad_value=120, linewidth=3)

    def _process_step(self, window_frames, is_first_step):
        video_chunk = (
            torch.tensor(
                np.stack(window_frames[-self._co_tracker.step * 2 :]), device=self.config.device
            )
            .float()
            .permute(0, 3, 1, 2)[None]
        )  # (1, T, 3, H, W)
        return self._co_tracker(
            video_chunk,
            is_first_step=is_first_step,
            grid_size=self.config.grid_size,
            grid_query_frame=self.config.grid_query_frame,
        )
    
    def get_init_points(self, img_filenames: list[Path], depth_filenames: list[Path], cams: dict[str, list], data_dir: Path) -> torch.Tensor:
        window_frames = []
        is_first_step = True
        for frame_num in range(len(img_filenames)):
            frame = self._extract_downscaled_img(img_filenames[frame_num])
            if frame_num % self._co_tracker.step == 0 and frame_num != 0:
                pred_tracks, pred_visibility = self._process_step(window_frames, is_first_step)
                is_first_step = False
            window_frames.append(frame)
        
        model_step = self._co_tracker.step
        pred_tracks, pred_visibility = self._process_step(
            window_frames[-(frame_num % model_step) - model_step - 1:],
            is_first_step
        )
        video = torch.tensor(np.stack(window_frames), device=self.config.device).permute(
            0, 3, 1, 2
        )[None]
        self._vis.visualize(
            video, pred_tracks, pred_visibility, query_frame=self.config.grid_query_frame
        )
        return []
    
    def _get_optical_flow(self, curr_img: np.ndarray, next_img: np.ndarray) -> np.ndarray:
        pass
    