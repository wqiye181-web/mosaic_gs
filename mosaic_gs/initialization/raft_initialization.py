from abc import abstractmethod
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import shutil
from typing import Literal, Type

import cv2
import math
import numpy as np
import csv
from scipy import ndimage
import matplotlib.pyplot as plt
import time

import torch
from torchvision.models.optical_flow import raft_large
import torchvision.transforms as T

from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.sam2_video_predictor import SAM2VideoPredictor

from cotracker.utils.visualizer import Visualizer
from cotracker.predictor import CoTrackerOnlinePredictor

from mosaic_gs.initialization.file_initialization import BaseInitializationConfig, BaseInitialization
from mosaic_gs.initialization.halr import (
    HALR_VERSION,
    params_from_config,
    refine_halr,
)
from mosaic_gs.utils.visualization import visualize_flow_correspondences, visualize_flow, save_masks, visualize_new_masks, get_cotracker_vis_dir, visualize_epipolar_error, visualize_dynamic_regions, visualize_segmentation, visualize_bboxes

from mosaic_gs.tracking.tracking import bootstapir_process_folder, cotracker_process_folder, visualize_tracks
from mosaic_gs.utils.visualizer import VisVisualizer
from mosaic_gs.utils.camera_torch import project_to_world
from mosaic_gs.deformation_models.gauss_flow import expand_time_range_to_polyfourier
from mosaic_gs.utils.strategy import get_lapla_norm

from nerfstudio.models.splatfacto import RGB2SH
from nerfstudio.cameras.cameras import Cameras, CameraType

import pdb

time_breakdown_file = 'time_breakdown.csv'

@dataclass
class FrameInfo:
    rgb_img: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    cam2world: np.ndarray

def _map_uv_to_world(uv: np.ndarray, depth: np.ndarray, cam2world: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    index_grid = np.stack((uv[..., 0] - cx, uv[..., 1] - cy, np.ones_like(uv[..., 0])), axis=-1)  # [H, W, 3]
    points_cam = (index_grid * depth[..., None] / np.array([fx, fy, 1], dtype=np.float32)).reshape((-1, 3))
    points_homogeneous = np.concatenate([points_cam, np.ones_like(points_cam[..., :1])], axis=-1)  # [H*W, 4]
    points3d = (points_homogeneous @ cam2world.T)[:, :3].astype(np.float32)
    valid_mask = (depth > 0) & ~np.isnan(depth)
    return points3d, valid_mask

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

def _get_relative_cam_transform(cam2world_prev, cam2world_curr):
    cam2world_prev[:3, 1:3] *= -1
    cam2world_curr[:3, 1:3] *= -1
    return np.linalg.inv(cam2world_curr) @ cam2world_prev

def _is_camera_dynamic(rel_cam_transform, eps_t=1e-6, eps_angle=np.deg2rad(0.1)):
    R = rel_cam_transform[:3, :3]
    t = rel_cam_transform[:3, 3]
    
    angle = np.arccos(np.clip((np.trace(R)-1)/2, -1.0, 1.0))
    return np.linalg.norm(t) > eps_t or angle > eps_angle

def is_camera_translating(rel_cam_transform, eps_t=1e-3):
    t = rel_cam_transform[:3, 3]
    return np.linalg.norm(t) > eps_t

def is_camera_rotating(rel_cam_transform, eps_angle=np.deg2rad(0.1)):
    R = rel_cam_transform[:3, :3]
    angle = np.arccos(np.clip((np.trace(R)-1)/2, -1.0, 1.0))
    return angle > eps_angle

def _get_essential_matrix(rel_cam_transform):
    R = rel_cam_transform[:3, :3]
    t = rel_cam_transform[:3, 3]
    skew = np.array([[0, -t[2], t[1]],
                     [t[2], 0, -t[0]],
                     [-t[1], t[0], 0]])

    E = skew @ R
    E /= np.linalg.norm(E, "fro") + 1e-12
    return E

def fundamental_from_essential(E, K):
    Kinv = np.linalg.inv(K)
    return Kinv.T @ E @ Kinv


def epipolar_pixel_distance_batch(E, K, uv1, uv2, eps=1e-12):
    """
    uv1, uv2: (N,2) pixel coords
    E: (3,3) essential matrix
    K: (3,3) intrinsics
    returns: (N,) perpendicular distances in pixels
    """
    F = fundamental_from_essential(E, K)            # 3x3
    N = uv1.shape[0]
    # homogeneous pixels
    x1 = np.hstack([uv1, np.ones((N,1))])           # N x 3
    x2 = np.hstack([uv2, np.ones((N,1))])           # N x 3

    # epipolar line in image2
    l2 = (F @ x1.T).T                                # N x 3
    num = np.abs(np.sum(x2 * l2, axis=1))           # |x2^T F x1|
    denom = np.sqrt(l2[:, 0] ** 2 + l2[:, 1] ** 2)        # sqrt(a^2 + b^2)
    return num / (denom + eps)

def compute_sampson_error(x1, x2, F):
    """
    Compute the Sampson error between corresponding points under a fundamental matrix.

    Parameters
    ----------
    x1 : ndarray
        Array of shape (..., N, 2) — points in image 1.
    x2 : ndarray
        Array of shape (..., N, 2) — corresponding points in image 2.
    F : ndarray
        Array of shape (..., 3, 3) — fundamental matrix (can be batched).

    Returns
    -------
    err : ndarray
        Sampson error of shape (..., N)
    """
    h1 = np.concatenate([x1, np.ones_like(x1[..., :1])], axis=-1)
    h2 = np.concatenate([x2, np.ones_like(x2[..., :1])], axis=-1)

    # Equivalent of torch.matmul for batched arrays
    d1 = np.matmul(h1, np.swapaxes(F, -1, -2))  # (..., N, 3)
    d2 = np.matmul(h2, F)                       # (..., N, 3)

    z = np.sum(h2 * d1, axis=-1)                # (..., N)
    denom = d1[..., 0]**2 + d1[..., 1]**2 + d2[..., 0]**2 + d2[..., 1]**2

    err = z**2 / denom
    return err

def rotation_homography_error(R, K, x_prev, x_curr):
    """
    x_prev, x_curr: Nx2 pixel coordinates
    R: 3x3 relative rotation
    K: 3x3 intrinsics
    """
    N = x_prev.shape[0]
    x_prev_h = np.hstack([x_prev, np.ones((N,1))])
    H = K @ R @ np.linalg.inv(K)
    x_proj = (H @ x_prev_h.T).T
    x_proj /= x_proj[:, 2:3]  # dehomogenize
    error = np.linalg.norm(x_curr - x_proj[:, :2], axis=1)
    return error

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


def extract_rigid_motion(prev_p, curr_q) -> tuple[torch.Tensor, torch.Tensor]:
    assert prev_p.shape == curr_q.shape and prev_p.shape[1] == 3, f"Shapes: prev {prev_p.shape}, curr {curr_q.shape}"
    N = prev_p.shape[0]
    if N < 3:
        return torch.eye(3, device=prev_p.device), torch.zeros(3, device=prev_p.device)

    prev_centroid = prev_p.mean(dim=0, keepdim=True)
    curr_centroid = curr_q.mean(dim=0, keepdim=True)

    prev_centered = prev_p - prev_centroid
    curr_centered = curr_q - curr_centroid

    H = prev_centered.T @ curr_centered

    U, S, Vt = torch.linalg.svd(H)
    R = Vt.T @ U.T

    if torch.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    trace_R = torch.trace(R)
    angle = torch.acos(torch.clamp((trace_R - 1) / 2, -1.0, 1.0))
    if angle < 1e-6:
        return torch.eye(3, device=prev_p.device), torch.zeros(3, device=prev_p.device)

    translation = curr_centroid - prev_centroid @ R.T

    return R, translation


def extract_rigid_motion_ransac(points_src, points_dst, n_iters=100, threshold=0.05, min_inliers_ratio=0.6):
    """
    RANSAC version of rigid motion extraction.
    Args:
        points_src: [N,3] source points
        points_dst: [N,3] destination points
        n_iters: number of RANSAC iterations
        threshold: inlier distance threshold
        min_inliers_ratio: early stop ratio (e.g. 0.8)
    Returns:
        best_R: [3,3]
        best_t: [3]
        best_inliers: bool mask [N]
    """
    N = points_src.shape[0]
    if N < 3:
        raise ValueError("Need at least 3 points for rigid motion estimation")

    best_inlier_count = 0
    best_R = torch.eye(3, device=points_src.device)
    best_t = torch.zeros(3, device=points_src.device)
    best_inliers = torch.zeros(N, dtype=torch.bool, device=points_src.device)

    for _ in range(n_iters):
        idx = torch.randperm(N, device=points_src.device)[:3]
        src_subset = points_src[idx]
        dst_subset = points_dst[idx]

        R, t = extract_rigid_motion(src_subset, dst_subset)

        pred = (R @ points_src.T).T + t
        errors = torch.norm(pred - points_dst, dim=1)

        inliers = errors < threshold
        n_inliers = inliers.sum().item()

        if n_inliers > best_inlier_count:
            best_inlier_count = n_inliers
            best_R, best_t, best_inliers = R, t, inliers

            # Early exit if sufficient ratio achieved
            if n_inliers / N > min_inliers_ratio:
                break

    if best_inlier_count >= 3:
        best_R, best_t = extract_rigid_motion(points_src[best_inliers], points_dst[best_inliers])

    return best_R, best_t, best_inliers

def interpolate_visibility(skeleton, visibility):
    V, T, C = skeleton.shape
    result = skeleton.clone()
    time = np.linspace(0, 1, T)

    for v in range(V):
        vis_mask = visibility[v].cpu().numpy()  # convert to bool array
        if vis_mask.sum() < 2:
            continue
        t_vis = time[vis_mask]
        for c in range(C):
            vals = skeleton[v, vis_mask, c].cpu().numpy()
            interp_vals = np.interp(time, t_vis, vals)
            result[v, :, c] = torch.from_numpy(interp_vals).to(skeleton.device)

    return result

def _get_uv(img: np.ndarray):
    height, width = img.shape[:2]
    y_indices, x_indices = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing='ij'
    )
    uv = np.stack((x_indices, y_indices), axis=-1)  # [H, W, 2]
    return uv


@dataclass
class DepthInitializationConfig(BaseInitializationConfig):
    """Basic initialization config"""

    _target: Type = field(default_factory=lambda: DepthInitialization)
    """_target: target class to instantiate"""
    downscale_factor: int = 1
    """The downscale factor for the images during initialization."""
    video_stride: int = 10
    """Video stride for processing video frames."""
    segmentation_threshold: float = 0.8
    """Threshold for segmentation masks to consider a region as dynamic."""
    sam2_checkpoint: str | None = None
    """Optional local SAM2 checkpoint; falls back to Hugging Face when unset."""
    sam2_model_cfg: str = "configs/sam2/sam2_hiera_l.yaml"
    """SAM2 model config used with a local checkpoint."""
    countour_area_threshold: float = 0.02
    """Threshold for contour area to consider a region as dynamic."""
    visualization: bool = False
    """Flag to enable visualization of the initialization process."""
    device: str = "cuda"
    """Device to use for processing, e.g., 'cuda' or 'cpu'."""
    new_depth_initialization: bool = True

    should_reload_masks: bool = False
    sampson_threshold: float = 3
    pixel_threshold: float = 0.5
    num_subset_images: int = 150
    tracker_mode: Literal["cotracker", "bootstapir"] = "cotracker"
    num_dynamic_pts: int = 10_000
    poly_degree: int = 3
    fourier_degree: int = 32
    init_proba_scaler: float = 1.0
    apply_rigid_transforms: bool = True
    scene_disentanglement: bool = True
    motion_encoding: bool = True

    # HALR keeps the original global rigidity path as its fallback and is
    # disabled by default so the baseline remains byte-for-byte available.
    use_halr: bool = False
    halr_cache_dir: str = "halr_preprocess"
    halr_rigid_inlier_threshold: float = 0.88
    halr_rigid_residual_threshold: float = 0.035
    halr_min_points: int = 15
    halr_max_points: int = 2048
    halr_max_parts: int = 4
    halr_temporal_samples: int = 32
    halr_sigma_quantile: float = 0.35
    halr_epsilon_local: float = 0.02
    halr_min_split_gain: float = 0.08
    halr_parent_strength: float = 1.0
    halr_joint_lambda: float = 0.2
    halr_joint_radius_ratio: float = 0.12
    halr_ransac_threshold_ratio: float = 0.015
    halr_ransac_iters: int = 64
    halr_seed: int = 0
    should_reload_tracking: bool = False


class DepthInitialization(BaseInitialization):
    """A class for extracting initial points from a file."""

    config: DepthInitializationConfig

    def __init__(self, config: DepthInitializationConfig):
        super().__init__(config)
        sam2_checkpoint = self.config.sam2_checkpoint
        if sam2_checkpoint and Path(sam2_checkpoint).is_file():
            from sam2.build_sam import build_sam2, build_sam2_video_predictor

            sam2_model = build_sam2(
                self.config.sam2_model_cfg,
                sam2_checkpoint,
                device=self.config.device,
                mode="eval",
            )
            self._sam_img_predictor = SAM2ImagePredictor(sam2_model)
            self._sam_video_tracker = build_sam2_video_predictor(
                self.config.sam2_model_cfg,
                sam2_checkpoint,
                device=self.config.device,
                mode="eval",
            )
        else:
            self._sam_img_predictor = SAM2ImagePredictor.from_pretrained(
                "facebook/sam2-hiera-large",
                device=self.config.device,
                mode="eval",
            )
            self._sam_video_tracker = SAM2VideoPredictor.from_pretrained(
                "facebook/sam2-hiera-large",
                device=self.config.device,
                mode="eval",
            )
        self._flow_vis: VisVisualizer | None = None
        radius = 3
        self.disc_kernel = torch.zeros(1, 1, 2 * radius + 1, 2 * radius + 1)
        y, x = torch.meshgrid(
            torch.arange(-radius, radius + 1),
            torch.arange(-radius, radius + 1),
            indexing="ij",
        )
        self.disc_kernel[0, 0, torch.sqrt(x**2 + y**2) <= radius + 0.5] = 1
        self.disc_kernel = self.disc_kernel.cuda() / self.disc_kernel.sum()

    def _halr_cache_signature(self) -> str:
        payload = {
            "version": HALR_VERSION,
            "params": asdict(params_from_config(self.config)),
            "poly_degree": self.config.poly_degree,
            "fourier_degree": self.config.fourier_degree,
            "motion_encoding": self.config.motion_encoding,
            "scene_disentanglement": self.config.scene_disentanglement,
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    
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
        depth_img = np.load(filename).astype(np.float32)
        # cv2_factor = 1.0 / self.config.downscale_factor
        # depth_img = cv2.resize(depth_img, (0, 0), fx=cv2_factor, fy=cv2_factor, interpolation=cv2.INTER_NEAREST)
        return depth_img

    def _get_cams_matrices(self, cams: list[Cameras], frame_num: int):
        downscale_factor = self.config.downscale_factor
        fx, fy = cams[frame_num].fx.item() / downscale_factor, cams[frame_num].fy.item() / downscale_factor
        cx, cy = cams[frame_num].cx.item() / downscale_factor, cams[frame_num].cy.item() / downscale_factor
        cam2world = cams[frame_num].camera_to_worlds.clone().numpy()
        cam2world = np.concatenate([cam2world[:3, :4], np.array([[0, 0, 0, 1]])], axis=0)
        return cam2world, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

    def _extract_frame_info(self, img_filenames: list[Path], depth_filenames: list[Path], cams: Cameras, frame_num: int, depth_unit_scale: float) -> FrameInfo:
        rgb_img = self._extract_downscaled_img(img_filenames[frame_num])
        depth_img = self._extract_downscaled_depth(depth_filenames[frame_num])
        depth_img *= depth_unit_scale
        cam2world, K = self._get_cams_matrices(cams, frame_num)
        return FrameInfo(rgb_img=rgb_img, depth=depth_img, K=K, cam2world=cam2world)
    
    @abstractmethod
    def _get_optical_flow(self, curr_img: np.ndarray, next_img: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Optical flow extraction is not implemented in this base class. Please implement it in subclasses.")    

    def smooth_and_get_bboxes(self, mask, kernel_size=3):
        mask = ndimage.binary_closing(mask, structure=np.ones((kernel_size, kernel_size)))
        mask = ndimage.binary_fill_holes(mask)
        
        pad = 5
        bboxes = []
        img_h, img_w = mask.shape[:2]
        min_area = img_h * img_w * self.config.countour_area_threshold
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            countour_area = cv2.contourArea(cnt)
            if countour_area > min_area:
                x, y, w, h = cv2.boundingRect(cnt)
                bboxes.append([x - pad, y - pad, x + w + pad, y + h + pad])

        return mask, np.array(bboxes)

    def _generate_masks(self, img: np.ndarray, rectangles: np.ndarray, filename: str) -> np.ndarray:
        if len(rectangles) == 0:
            return []
        
        with torch.inference_mode(), torch.autocast(self.config.device, dtype=torch.bfloat16):
            self._sam_img_predictor.set_image(img)
            masks, scores, _ = self._sam_img_predictor.predict(box=rectangles, multimask_output=False)
            if self.config.visualization:
                big_mask = np.zeros_like(img[..., 0], dtype=np.bool_)
                masks = masks[np.newaxis, ...] if masks.ndim != 4 else masks
                for idx, mask in enumerate(masks):
                    big_mask[mask[0] != 0] = scores[idx]

                visualize_new_masks(big_mask, filename)

        masks = masks[scores > self.config.segmentation_threshold]
        masks = masks[np.newaxis, ...] if masks.ndim != 4 else masks
        if masks.shape[1] == 0:
            return []

        return masks 
    
    def _get_frame_points(self, points3d: np.ndarray, rgb_img: np.ndarray, video_segment: dict[int, np.ndarray], uv_correspondence: np.ndarray) -> np.ndarray:
        h, w = rgb_img.shape[:2]
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        for ann_id, mask in video_segment.items():
            combined_mask[mask] = ann_id
        
        valid_mask = np.zeros((h, w), dtype=bool)
        valid_mask[uv_correspondence[..., 1], uv_correspondence[..., 0]] = True
        points_info = np.concatenate([points3d, 
                                      rgb_img[valid_mask].reshape(-1, 3), 
                                      combined_mask[valid_mask].reshape(-1, 1)], axis=-1)
        return points_info
    
    def _propagate_in_video(self, inference_state, start_frame_idx: int, current_video_segments, max_frame_num_to_track: int | None = None, reverse: bool = False) -> dict[int, dict]:
        """Propagate the segmentation masks in the video."""
        video_segments = current_video_segments
        for out_frame_idx, out_obj_ids, out_mask_logits in self._sam_video_tracker.propagate_in_video(
            inference_state, start_frame_idx=start_frame_idx, max_frame_num_to_track=max_frame_num_to_track, reverse=reverse
        ):
            video_segments[out_frame_idx] = video_segments.get(out_frame_idx, {})
            video_segments[out_frame_idx].update({
                out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()[0]
                for i, out_obj_id in enumerate(out_obj_ids)
                if out_obj_id not in video_segments[out_frame_idx]
            })
        return video_segments
    
    # TODO: refactor the way how I process segmentation files
    def get_init_points(self, img_filenames: list[Path], depth_filenames: list[Path], cams: dict[str, list], data_dir: Path, depth_unit_scale: float) -> torch.Tensor:
        if self.config.new_depth_initialization:
            return self.get_init_points_new(img_filenames, depth_filenames, cams, data_dir, depth_unit_scale)

        first_frame = self._extract_frame_info(img_filenames, depth_filenames, cams, 0)
        points_3d, uv, _ = _map_depth_to_world(first_frame.depth, first_frame.cam2world, first_frame.K) 
        return self._get_frame_points(points_3d, first_frame.rgb_img, {}, uv.astype(np.int64)), {}

    def _create_training_subset(
        self,
        img_filenames: list[Path],
        depth_filenames: list[Path],
        cams: Cameras,
        data_dir: Path,
        work_dir: Path | None = None,
    ) -> list[Path]:
        subset_dir = (data_dir if work_dir is None else work_dir) / "subset_training_images"
        subset_dir.mkdir(parents=True, exist_ok=True)

        subset_filenames: list[Path] = []
        subset_depths: list[Path] = []
        subset_cams: list[Cameras] = []
        stride = max(1, math.ceil(len(img_filenames) / self.config.num_subset_images))
        for i in range(0, len(img_filenames), stride):
            src_path = img_filenames[i]
            dst_path = subset_dir / src_path.name
            if not dst_path.exists():
                shutil.copy(src_path, dst_path)
            subset_filenames.append(dst_path)
            subset_depths.append(depth_filenames[i])
            subset_cams.append(cams[i])
        return subset_filenames, subset_depths, subset_cams

    def _extract_segmentation_info(self, img_filenames: list[Path], depth_filenames: list[Path], cams: Cameras, depth_unit_scale: float):
        inference_state = self._sam_video_tracker.init_state(video_path=str(img_filenames[0].parent), 
                                                             offload_video_to_cpu=True)

        video_segments = {}
        ann_obj_id = 1  # Initialize object ID for SAM tracker
        next_propogation_frame = 0

        prev_frame = self._extract_frame_info(img_filenames, depth_filenames, cams, 0, depth_unit_scale)
        frames_subset: list[torch.Tensor] = [torch.tensor(prev_frame.rgb_img, device=self.config.device)]
        depth_subset: list[torch.Tensor] = [torch.tensor(prev_frame.depth, device=self.config.device)]
        uv = _get_uv(prev_frame.rgb_img)
        scene_name = img_filenames[0].parent.parent.name

        for frame_idx in range(1, len(img_filenames)):
            if frame_idx >= next_propogation_frame and len(video_segments) > 0:
                # Propagate the masks in the video
                video_segments = self._propagate_in_video(inference_state, next_propogation_frame, video_segments, self.config.video_stride - 1)
                next_propogation_frame = frame_idx + self.config.video_stride - 1

            frame_info = self._extract_frame_info(img_filenames, depth_filenames, cams, frame_idx, depth_unit_scale)
            optical_flow = self._get_optical_flow(prev_frame.rgb_img, frame_info.rgb_img)

            h, w = optical_flow.shape[:2]
            uv_next = uv + optical_flow
            relative_transform = _get_relative_cam_transform(prev_frame.cam2world.copy(), frame_info.cam2world.copy())
            if self.config.visualization:
                vis_mask = np.ones((h, w), dtype=np.bool_)
                visualize_flow_correspondences(optical_flow, prev_frame.rgb_img, frame_info.rgb_img, vis_mask, f"{scene_name}/{frame_idx}_flow_corr.png")
                visualize_flow(optical_flow, f"{scene_name}/{frame_idx}_flow.png")
            
            if _is_camera_dynamic(relative_transform):
                E = _get_essential_matrix(relative_transform)
                F = fundamental_from_essential(E, prev_frame.K) 
                # F, mask = cv2.findFundamentalMat(uv.reshape(-1, 2), uv_next.reshape(-1, 2), cv2.FM_LMEDS)

                sampson_d = compute_sampson_error(uv, uv_next, F)
                sampson_d = (sampson_d ** 1/2)
                depth = frame_info.depth / frame_info.depth.max()
                depth[depth < 1e-5] = depth.mean()
                dynamic_mask = sampson_d > (self.config.sampson_threshold)
                dynamic_mask &= np.linalg.norm(optical_flow, axis=-1) > self.config.pixel_threshold
                dynamic_mask &= depth < np.percentile(depth, 90)  # ignore far away regions
                dynamic_mask = dynamic_mask.reshape(h, w)

                if self.config.visualization:
                    visualize_epipolar_error(sampson_d, f"{scene_name}/{frame_idx}_sampson.png")
            else:
                dynamic_mask = np.linalg.norm(optical_flow, axis=-1) > self.config.pixel_threshold

            dynamic_regions = np.zeros((h, w), dtype=np.int32)
            dynamic_regions[dynamic_mask] = 1

            if self.config.visualization:
                visualize_dynamic_regions(dynamic_regions != 0, f"{scene_name}/{frame_idx}_dynamic_regions.png")

            video_segment = video_segments.get(frame_idx - 1, {})
            video_segment = self._downscale_masks(video_segment)
            segmentation_mask = np.zeros((h, w), dtype=np.uint8)
            if video_segment is not None:
                for ann_id, mask in video_segment.items():
                    dynamic_regions[mask > 0] = 0
                    segmentation_mask[mask > 0] = ann_id
            
            dynamic_regions_clean, bboxes = self.smooth_and_get_bboxes(dynamic_regions)

            if self.config.visualization:
                visualize_segmentation(segmentation_mask, f"{scene_name}/{frame_idx}_segmentation_mask.png")
                visualize_dynamic_regions(dynamic_regions != 0, f"{scene_name}/{frame_idx}_dynamic_regions_filtered.png")
                visualize_dynamic_regions(dynamic_regions_clean != 0, f"{scene_name}/{frame_idx}_dynamic_regions_filtered_2.png")
                visualize_bboxes(prev_frame.rgb_img, bboxes, f"{scene_name}/{frame_idx}_bboxes.png")

            masks = self._generate_masks(prev_frame.rgb_img, bboxes, f"{scene_name}/{frame_idx}.png")
            if len(masks) > 0:
                for mask in masks:
                    print(f"New object found with id {ann_obj_id}")
                    _, out_obj_ids, out_mask_logits = self._sam_video_tracker.add_new_mask(
                        inference_state=inference_state,
                        frame_idx=frame_idx - 1,
                        obj_id=ann_obj_id,
                        mask=mask[0],
                    )
                    ann_obj_id += 1
                video_segments = self._propagate_in_video(inference_state, frame_idx - 1, video_segments, self.config.video_stride - 1)
                next_propogation_frame = frame_idx + self.config.video_stride - 2

            prev_frame = frame_info
            frames_subset.append(torch.tensor(frame_info.rgb_img, device=self.config.device))
            depth_subset.append(torch.tensor(frame_info.depth, device=self.config.device))
        frames_subset = torch.stack(frames_subset, dim=0)
        depth_subset = torch.stack(depth_subset, dim=0)

        if len(video_segments) > 0:
            if next_propogation_frame < len(img_filenames):
                video_segments = self._propagate_in_video(inference_state, next_propogation_frame, video_segments, len(img_filenames)-next_propogation_frame)
            video_segments = self._propagate_in_video(inference_state, frame_idx - 1, video_segments, reverse=True)

        segmentation_subset: list[torch.Tensor] = []
        for frame_idx in range(len(img_filenames)):
            h, w = cams[frame_idx].height, cams[frame_idx].width
            combined_mask = torch.zeros((h, w), dtype=torch.uint8, device=self.config.device)

            for ann_id, mask in video_segments.get(frame_idx, {}).items():
                combined_mask[mask] = ann_id
            segmentation_subset.append(combined_mask)
        segmentation_subset = torch.stack(segmentation_subset, dim=0)

        return frames_subset, depth_subset, segmentation_subset

    def _extract_initialization_points(
        self,
        frames_subset,
        depth_subset,
        segmentation_subset,
        cameras,
        data_dir,
        cache_root: Path | None = None,
    ):
        cache_root = data_dir if cache_root is None else cache_root
        cache_root.mkdir(parents=True, exist_ok=True)
        tracking_data_path = cache_root / "tracking_data_10.npz"
        tracking_func = bootstapir_process_folder if self.config.tracker_mode == "bootstapir" else cotracker_process_folder
        tracking_segmentation_masks = segmentation_subset
        if not self.config.scene_disentanglement:
            tracking_segmentation_masks = torch.ones_like(segmentation_subset)
        invalid_depths_mask = (depth_subset < 1e-5) | (depth_subset > 1e6) | torch.isnan(depth_subset)
        tracking_segmentation_masks[invalid_depths_mask] = 0  # Mark invalid depth

        start_time = time.time()
        if tracking_data_path.exists() and not self.config.should_reload_tracking:
            with np.load(tracking_data_path) as cached_tracking:
                tracking_data = {key: cached_tracking[key] for key in cached_tracking.files}
            tracking_stage = "Tracking(cache)"
        else:
            tracking_data = tracking_func(
                frames_subset,
                tracking_segmentation_masks,
                self.config.num_dynamic_pts,
                save_name=data_dir.stem,
                device=self.config.device
            )
            tracking_stage = "Tracking"
        
        with open(time_breakdown_file, 'a', newline='') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow([data_dir.stem, tracking_stage, f"{(time.time() - start_time):.3f}"])

        if tracking_stage == "Tracking":
            np.savez_compressed(tracking_data_path, **tracking_data)
        lapla_vis_dir = cache_root / "lapla_vis"
        lapla_vis_dir.mkdir(parents=True, exist_ok=True)

        deformations, filtered_query_pts, filtered_segm_ids, filtered_tracks, skeleton = self._get_deformations(
            data_dir,
            tracking_data,
            cameras,
            depth_subset,
            segmentation_subset,
            artifact_dir=cache_root / "halr_gating" if self.config.use_halr else None,
        )
        frame_num = 0
        all_static_dicts, all_dynamic_dicts = [], []
        frame_stride = 20 if frame_num > 50 else 2
        for img, depth, segmentation, camera in zip(frames_subset, depth_subset, segmentation_subset, cameras):
            gt_img = img.float() / 255.0
            lapla_norm = get_lapla_norm(gt_img, self.disc_kernel, pool_factor=4)
            if self.config.visualization:
                lapla_norm_np = lapla_norm.cpu().numpy()
                cv2.imwrite(lapla_vis_dir / f"lapla_norm_{frame_num:03d}.png", (np.clip(lapla_norm_np, 0, 1) * 255).astype(np.uint8))

            init_proba = self.config.init_proba_scaler * lapla_norm
            valid_depth_mask = (depth > 1e-5) & (depth < 1e6) & ~torch.isnan(depth)
            random_noise = torch.rand_like(init_proba)
            sample_mask = (random_noise < init_proba) & valid_depth_mask

            if self.config.visualization:
                cv2.imwrite(lapla_vis_dir / f"random_{frame_num:03d}.png", (random_noise.cpu().numpy() * 255).astype(np.uint8))
                cv2.imwrite(lapla_vis_dir / f"sample_{frame_num:03d}.png", (sample_mask.cpu().numpy() * 255).astype(np.uint8))
            if frame_num % frame_stride == 0 and self.config.scene_disentanglement:
                static_sample_mask = (segmentation == 0) & sample_mask

                if self.config.visualization:
                    cv2.imwrite(lapla_vis_dir / f"static_sample_{frame_num:03d}.png", (static_sample_mask.cpu().numpy() * 255).astype(np.uint8))
                # Add static points
                all_static_dicts.append(self._get_points(camera, gt_img, depth, static_sample_mask, init_proba, f"{lapla_vis_dir}/scales_{frame_num:03d}.png"))

            query_points_mask = filtered_query_pts[:, 0] == frame_num
            if query_points_mask.sum() > 0:
                keypoints = filtered_query_pts[query_points_mask]
                keypoints = keypoints[:, [2, 1]]

                H, W = gt_img.shape[:2]
                keypoints = keypoints.long()
                keypoints[:, 0] = keypoints[:, 0].clamp(0, W - 1)  # x coordinates
                keypoints[:, 1] = keypoints[:, 1].clamp(0, H - 1)  # y coordinates

                keypoints_mask = valid_depth_mask[keypoints[:, 1], keypoints[:, 0]]
                keypoints = keypoints[keypoints_mask]
                if keypoints.shape[0] == 0:
                    frame_num += 1
                    continue

                dynamic_mask = torch.zeros((H, W), device=self.config.device, dtype=torch.bool)
                dynamic_mask[keypoints[:, 1], keypoints[:, 0]] = True
                dynamic_points = self._get_points(camera, gt_img, depth, dynamic_mask, init_proba)

                deformations_sampled = torch.zeros((H, W, *deformations.shape[1:]), device=self.config.device)
                deformations_sampled[keypoints[:, 1], keypoints[:, 0]] = deformations[query_points_mask][keypoints_mask]
                dynamic_points["deformations"] = deformations_sampled[dynamic_mask]

                segmentations_sampled = torch.zeros((H, W, 1), device=self.config.device, dtype=torch.int64)
                segmentations_sampled[keypoints[:, 1], keypoints[:, 0]] = filtered_segm_ids[query_points_mask][keypoints_mask]
                dynamic_points["segmentation_ids"] = segmentations_sampled[dynamic_mask]
                all_dynamic_dicts.append(dynamic_points)

            frame_num += 1
        
        dynamic_dict = {key: torch.cat([d[key] for d in all_dynamic_dicts], dim=0) for key in all_dynamic_dicts[0].keys()}
        if len(all_static_dicts) > 0:
            static_dict = {key: torch.cat([d[key] for d in all_static_dicts], dim=0) for key in all_static_dicts[0].keys()}
        else:
            static_dict = {"points": torch.zeros((0, 3), device=self.config.device),
                           "f_dc": torch.zeros((0, 1, 3), device=self.config.device),
                           "scales": torch.zeros((0, 3), device=self.config.device)}
        dynamic_dict["poly_degree"] = self.config.poly_degree
        return static_dict, dynamic_dict

    def _get_points(self, camera: Cameras, gt_rgb: torch.Tensor, gt_depth: torch.Tensor, sample_mask: torch.Tensor, init_proba: torch.Tensor, vis_file: str | None = None):
        H, W = gt_rgb.shape[:2]
        sample_uv = torch.stack(torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij'), dim=-1).to(self.config.device)
        sample_uv = sample_uv[sample_mask]

        new_pts = project_to_world(camera.to(self.config.device), gt_depth, sample_uv)
        camera_f = camera.fx.item()

        f_dc = gt_rgb[sample_mask]
        f_dc = RGB2SH(f_dc.unsqueeze(1))

        ## Initialize Scales  eq. 4
        sampled_init_proba = init_proba
        scales = 1 / (2 * torch.sqrt(sampled_init_proba))
        scales.clamp_(1, W / 10)
        scales = gt_depth * scales / camera_f
        if self.config.visualization and vis_file is not None:
            scales_np = scales.cpu().numpy() / scales.max().item()
            cv2.imwrite(vis_file, (scales_np * 255).astype(np.uint8))

        scales = torch.log(scales[sample_mask].clamp(1e-6, 1e6)).unsqueeze(-1).repeat(1, 3)
        return {
            "points": new_pts,
            "f_dc": f_dc,
            "scales": scales,
        }             

    def get_init_points_new(self, img_filenames: list[Path], depth_filenames: list[Path], cams: Cameras, data_dir: Path, depth_unit_scale: float):
        downsampling_dir_name = img_filenames[0].parent.name
        cache_root = (
            data_dir / self.config.halr_cache_dir
            if self.config.use_halr
            else data_dir
        )
        cache_root.mkdir(parents=True, exist_ok=True)
        segmentation_dir = cache_root / "segmentation_new" / downsampling_dir_name
        segmentation_filenames: list[str | None] = [None] * len(img_filenames)
        static_dict_path = cache_root / "static_dict.pth"
        dynamic_dict_path = cache_root / "dynamic_dict.pth"
        halr_manifest_path = cache_root / "halr_manifest.json"
        expected_halr_signature = (
            self._halr_cache_signature() if self.config.use_halr else None
        )
        
        test_depth = cache_root / "test_depth"
        test_depth.mkdir(parents=True, exist_ok=True)
        if len(list(test_depth.glob("*.jpg"))) != len(depth_filenames):
            for depth_file in depth_filenames:
                depth = np.load(depth_file)
                depth *= depth_unit_scale
                min_depth = np.nanmin(depth)
                max_depth = np.nanmax(depth)
                depth_norm = (depth - min_depth) / (max_depth - min_depth + 1e-8)
                depth_norm = np.clip(depth_norm, 0, 1) * 255
                cv2.imwrite(test_depth / f"{depth_file.stem}.jpg", depth_norm)

        segmentation_found = False
        if segmentation_dir.exists():
            for seg_path in sorted(segmentation_dir.glob("*.npy")):
                try:
                    org_frame_num = int(str(seg_path.stem).split("_")[-1])
                except ValueError:
                    continue
                if 0 <= org_frame_num < len(segmentation_filenames):
                    segmentation_filenames[org_frame_num] = str(seg_path)
                    segmentation_found = True

        halr_cache_valid = True
        if self.config.use_halr and halr_manifest_path.exists():
            try:
                manifest = json.loads(halr_manifest_path.read_text(encoding="utf-8"))
                halr_cache_valid = (
                    manifest.get("signature") == expected_halr_signature
                )
            except (json.JSONDecodeError, OSError):
                halr_cache_valid = False
        elif self.config.use_halr:
            halr_cache_valid = False

        if (
            segmentation_found
            and static_dict_path.exists()
            and dynamic_dict_path.exists()
            and halr_cache_valid
            and not self.config.should_reload_masks
        ):
            print("Segmentation already extracted. Skipping initialization.")
            return torch.load(static_dict_path), torch.load(dynamic_dict_path), segmentation_filenames

        segmentation_dir.mkdir(parents=True, exist_ok=True)

        frames, depths = [], []
        # extract frames and depths
        for frame_idx in range(len(img_filenames)):
            frame_info = self._extract_frame_info(img_filenames, depth_filenames, cams, frame_idx, depth_unit_scale)
            frames.append(torch.tensor(frame_info.rgb_img, device=self.config.device))
            depths.append(torch.tensor(frame_info.depth, device=self.config.device))

        height, width = frames[0].shape[:2]
        # cmap = plt.get_cmap('tab20')
        segmentations: list[torch.Tensor] = [torch.ones((height, width), dtype=torch.int64, device=self.config.device) * -1] * len(img_filenames)
        if segmentation_found and not self.config.should_reload_masks:
            for seg_filename in segmentation_filenames:
                if seg_filename is None:
                    continue
                seg_path = Path(seg_filename)
                org_frame_num = int(str(seg_path.stem).split("_")[-1])
                segmentation_np = np.load(seg_path)
                segmentations[org_frame_num] = torch.tensor(
                    segmentation_np, dtype=torch.int64, device=self.config.device
                )
        else:
            subset_filenames, subset_depths, subset_cams = self._create_training_subset(
                img_filenames, depth_filenames, cams, data_dir, work_dir=cache_root
            )
            start_time = time.time()
            frames_subset, depth_subset, segmentation_subset = self._extract_segmentation_info(
                subset_filenames, subset_depths, subset_cams, depth_unit_scale
            )

            with open(time_breakdown_file, 'a', newline='') as csvfile:
                csv_writer = csv.writer(csvfile)
                csv_writer.writerow([data_dir.stem, 'Segmentation', f"{(time.time() - start_time):.3f}"])
                csv_writer.writerow([data_dir.stem, 'Num Items', segmentation_subset.max().item()])

            shutil.rmtree(subset_filenames[0].parent)
            for frame_idx, filename in enumerate(subset_filenames):
                segmentation_np = segmentation_subset[frame_idx].cpu().numpy()
                seg_filename = segmentation_dir / f"{filename.stem}.npy"
                np.save(seg_filename, segmentation_np)

                org_frame_num = int(str(filename.stem).split("_")[-1])
                segmentation_filenames[org_frame_num] = str(seg_filename)
                segmentations[org_frame_num] = segmentation_subset[frame_idx]

                seg_filename_jpg = segmentation_dir / f"{filename.stem}.jpg"
                max_segmentation = max(int(segmentation_np.max()), 1)
                combined_mask = (segmentation_np / max_segmentation * 255).astype(np.uint8)
                cv2.imwrite(str(seg_filename_jpg), combined_mask)

        frames = torch.stack(frames, dim=0)
        depths = torch.stack(depths, dim=0)
        segmentations = torch.stack(segmentations, dim=0)

        static_dict, dynamic_dict = self._extract_initialization_points(
            frames,
            depths,
            segmentations,
            cams,
            data_dir,
            cache_root=cache_root,
        )

        torch.save(static_dict, static_dict_path)
        torch.save(dynamic_dict, dynamic_dict_path)
        if self.config.use_halr:
            halr_manifest_path.write_text(
                json.dumps(
                    {
                        "version": HALR_VERSION,
                        "signature": expected_halr_signature,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        return static_dict, dynamic_dict, segmentation_filenames
    
    def _get_deformations(self, 
        data_dir: Path, 
        tracking_data: dict[str, np.ndarray], 
        cameras: list[Cameras], 
        depths: torch.Tensor, 
        segmentation_masks: torch.Tensor,
        artifact_dir: Path | None = None,
    ):
        device = self.config.device
        tracks = torch.tensor(tracking_data["tracks"]).to(device)
        visibles = torch.tensor(tracking_data["visibility"]).to(device)
        query_points = torch.tensor(tracking_data["queries"]).to(device)

        num_frames, h, w = segmentation_masks.shape[:3]
        N = tracks.shape[0]
        coords = torch.clamp(
            torch.round(tracks), 
            min=torch.tensor([0.0, 0.0], device=device), 
            max=torch.tensor([w - 1, h - 1], device=device)
        ).long()
        x, y = coords.unbind(-1)
        frames_num = torch.arange(num_frames, device=device)[None].expand(N, -1)
        segmentation_ids_per_frame = segmentation_masks[frames_num, y, x]
        segmentation_ids = torch.zeros((N, 1), dtype=torch.int64, device=device)
        for vert_idx, vert_segm_ids in enumerate(segmentation_ids_per_frame):
            visible_mask = visibles[vert_idx].bool()
            visible_mask &= (vert_segm_ids >= 0)
            if visible_mask.sum() == 0:
                segmentation_ids[vert_idx] = 0
                continue
            segm_id_mode, _ = torch.mode(vert_segm_ids[visible_mask])
            segmentation_ids[vert_idx] = segm_id_mode
        unique_segm_ids = segmentation_ids.unique()
        mask_same_id = segmentation_ids_per_frame == segmentation_ids
        mask_not_in_unique = ~torch.isin(segmentation_ids_per_frame, unique_segm_ids) | (segmentation_ids_per_frame == 0)
        visibles = (mask_same_id | mask_not_in_unique) & visibles.bool()

        deformations, skeleton, valid_tracks = self._add_skeleton(
            data_dir,
            tracks,
            cameras,
            depths,
            segmentation_ids,
            visibles,
            artifact_dir=artifact_dir,
        )
        return deformations, query_points[valid_tracks], segmentation_ids[valid_tracks], tracks[valid_tracks], skeleton

    def _add_skeleton(
        self, 
        data_dir: Path,
        tracks: torch.Tensor, 
        cameras: Cameras, 
        depths: list[torch.Tensor], 
        segmentation_ids: torch.Tensor, 
        visibility: torch.Tensor,
        artifact_dir: Path | None = None,
    ):
        device = self.config.device
        skeleton = []
        start_time = time.time()
        for frame_idx, depth in enumerate(depths):
            uv = torch.round(tracks[:, frame_idx])
            vu = torch.stack((uv[:, 1], uv[:, 0]), dim=1).to(device)
            vu = torch.clamp(vu, min=torch.tensor([0.0, 0.0], device=device), max=torch.tensor(depth.shape[:2], device=device) - 1).long()
            new_pts = project_to_world(cameras[frame_idx].to(device), depth, vu)
            invalid_mask = (depth < 1e-5) | (depth > 1e6) | torch.isinf(depth) | torch.isnan(depth)
            visibility[:, frame_idx] &= ~invalid_mask[vu[:, 0], vu[:, 1]]
            skeleton.append(new_pts)

        valid_tracks = (segmentation_ids > 0).squeeze(-1) 
        for segm_id in segmentation_ids.unique():
            obj_mask = (segmentation_ids == segm_id).squeeze(-1)
            obj_visibility = visibility[obj_mask]
            if obj_visibility.sum() == 0:
                continue
            mean_vis = obj_visibility.float().mean(dim=1)
            valid_tracks[obj_mask] &= (mean_vis >= mean_vis.max() * 0.2)

        skeleton = torch.stack(skeleton, dim=1)[valid_tracks]
        visibility = visibility[valid_tracks]
        segmentation_ids = segmentation_ids[valid_tracks]
        if self.config.use_halr:
            num_frames = tracks.shape[1]
            frame_stride = max(
                1, math.ceil(num_frames / self.config.num_subset_images)
            )
            skeleton, interp_visibility, halr_metadata = refine_halr(
                skeleton,
                visibility,
                segmentation_ids,
                frame_stride=frame_stride,
                params=params_from_config(self.config),
                artifact_dir=artifact_dir,
            )
            if artifact_dir is not None:
                artifact_dir.mkdir(parents=True, exist_ok=True)
                (artifact_dir / "halr_refinement.json").write_text(
                    json.dumps(halr_metadata, indent=2),
                    encoding="utf-8",
                )
            refinement_stage = "HALR"
        elif self.config.apply_rigid_transforms:
            num_frames = tracks.shape[1]
            interp_visibility = visibility
            for obj_id in segmentation_ids.unique():
                obj_mask = (segmentation_ids == obj_id).squeeze(-1)
                frame_stride = max(1, math.ceil(num_frames / self.config.num_subset_images))
                for frame_num in range(frame_stride, num_frames, frame_stride):
                    prev_visibility_mask = visibility[:, frame_num - frame_stride]
                    curr_visibility_mask = visibility[:, frame_num]
                    
                    covisible_mask = (prev_visibility_mask & curr_visibility_mask) & obj_mask
                    if covisible_mask.sum() < 10:
                        continue
                    vis_prev_points = skeleton[covisible_mask, frame_num - frame_stride]
                    vis_current_points = skeleton[covisible_mask, frame_num]

                    rotation, translation, inlier_mask = extract_rigid_motion_ransac(vis_prev_points, vis_current_points)

                    forward_mask = interp_visibility[:, frame_num - frame_stride] & obj_mask
                    skeleton[forward_mask, frame_num] = (rotation @ skeleton[forward_mask, frame_num - frame_stride].T).T + translation
                    interp_visibility[forward_mask, frame_num] = 1

                for frame_num in range(frame_stride, num_frames, frame_stride)[::-1]:
                    prev_visibility_mask = visibility[:, frame_num - frame_stride]
                    curr_visibility_mask = visibility[:, frame_num]
                    covisible_mask = (prev_visibility_mask & curr_visibility_mask) & obj_mask
                    prev_not_extracted_mask = ~interp_visibility[:, frame_num - frame_stride] & obj_mask
                    if covisible_mask.sum() < 10 or prev_not_extracted_mask.sum() == 0:
                        continue
                    vis_prev_points = skeleton[covisible_mask, frame_num - frame_stride]
                    vis_current_points = skeleton[covisible_mask, frame_num]

                    rotation, translation, inlier_mask = extract_rigid_motion_ransac(vis_current_points, vis_prev_points)

                    backward_mask = prev_not_extracted_mask & interp_visibility[:, frame_num]
                    skeleton[backward_mask, frame_num - frame_stride] = (rotation @ skeleton[backward_mask, frame_num].T).T + translation
                    interp_visibility[backward_mask, frame_num - frame_stride] = 1
            refinement_stage = "Kabsh&RANSAC"
        else:
            interp_visibility = visibility
            num_frames = tracks.shape[1]
            refinement_stage = "NoRigidRefinement"

        poly_degree = self.config.poly_degree
        fourier_degree = min(self.config.fourier_degree, (num_frames - poly_degree - 2) // 2)

        skeleton = interpolate_visibility(skeleton, interp_visibility)

        with open(time_breakdown_file, 'a', newline='') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow([data_dir.stem, refinement_stage, f"{(time.time() - start_time):.3f}"])

        start_time = time.time()
        deformations = torch.zeros((skeleton.shape[0], 1 + poly_degree + fourier_degree * 2, 3), device=device)
        time_range = torch.linspace(0, 1, num_frames, device=device)
        for vert_idx, vertex in enumerate(skeleton):
            A = expand_time_range_to_polyfourier(time_range, poly_degree, fourier_degree)
            deformations[vert_idx, 0] = vertex[0]
            b = vertex - vertex[0:1]

            if self.config.motion_encoding:
                AtA = A.T @ A + 1e-12 * torch.eye(A.shape[1], device=device, dtype=A.dtype)
                x = torch.linalg.solve(AtA, A.T @ b)
                deformations[vert_idx, 1:] = x

        with open(time_breakdown_file, 'a', newline='') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow([data_dir.stem, 'Init', f"{(time.time() - start_time):.3f}"])
        return deformations, skeleton, valid_tracks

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
        H, W = curr_img.shape[:2]

        pad_h = (8 - H % 8) % 8
        pad_w = (8 - W % 8) % 8

        padding = ((0, pad_h), (0, pad_w), (0, 0))

        curr_img = np.pad(curr_img, padding, mode='constant', constant_values=0)
        next_img = np.pad(next_img, padding, mode='constant', constant_values=0)
        prev_tensor = self.transforms(torch.tensor(curr_img, device=self.config.device).permute(2, 0, 1)[None])
        curr_tensor = self.transforms(torch.tensor(next_img, device=self.config.device).permute(2, 0, 1)[None])

        with torch.no_grad():
            predicted_flows = self._raft_predictor(prev_tensor, curr_tensor)[-1]

        predicted_flows = predicted_flows.squeeze().permute(1, 2, 0).cpu().numpy()
        return predicted_flows[:H, :W]
    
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

