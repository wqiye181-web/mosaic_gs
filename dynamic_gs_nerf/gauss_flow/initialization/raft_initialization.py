from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Type

import cv2
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

import torch
from torchvision.models.optical_flow import raft_large
import torchvision.transforms as T

from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.sam2_video_predictor import SAM2VideoPredictor

from gauss_flow.initialization.file_initialization import BaseInitializationConfig, BaseInitialization
from gauss_flow.utils.visualization import visualize_flow, save_masks, visualize_ssim_difference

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
    """Frame stride for processing images."""
    flow_threshold: float = 0.008
    """Threshold for optical flow to consider a point as dynamic."""
    segmentation_threshold: float = 0.7
    """Threshold for segmentation masks to consider a region as dynamic."""
    countour_area_threshold: float = 0.02
    """Threshold for contour area to consider a region as dynamic."""
    proximity_threshold: float = 0.02
    """Threshold for proximity to consider points new."""
    visualization: bool = True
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
        flow_threshold = (h ** 2 + w ** 2) ** 0.5 * self.config.flow_threshold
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
        valid_mask = (magnitude > 0).squeeze(-1)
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
    
    def _get_dynamic_regions(self, motion_flow: np.ndarray, tracked_items: dict[int, np.ndarray] | None) -> np.ndarray:
        img_diff = self._get_flow_difference(motion_flow)
        if tracked_items is not None:
            for mask in tracked_items.values():
                img_diff[mask > 0] = 0

        cluster_map, rectangles = self._extract_difference_regions(img_diff)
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
    
    def _get_frame_points(self, points3d: np.ndarray, rgb_img: np.ndarray, tracked_items: dict[int, np.ndarray] | None, valid_mask: np.ndarray) -> np.ndarray:
        if tracked_items is None:
            segmented_mask = np.zeros_like(valid_mask, dtype=np.uint8)
        else:
            segmented_mask = np.zeros_like(valid_mask, dtype=np.uint8)
            for ann_id, mask in tracked_items.items():
                segmented_mask[mask] = ann_id
        points_info = np.concatenate([points3d[valid_mask.flatten()], 
                                      rgb_img[valid_mask].reshape(-1, 3), 
                                      segmented_mask[valid_mask].reshape(-1, 1)], axis=-1)
        return points_info
    
    def _get_updated_points(self, points_info: np.ndarray, frame_points_info: np.ndarray) -> np.ndarray:
        if points_info is None:
            return frame_points_info
        
        next_points3d = frame_points_info[:, :3]
        
        prev_segm_ids = np.unique(points_info[:, 6].astype(np.int32))
        curr_segm_ids = np.unique(frame_points_info[:, 6].astype(np.int32))
        new_segm_ids = np.setdiff1d(curr_segm_ids, prev_segm_ids)
        if len(new_segm_ids) > 0:  
            tree = cKDTree(points_info[:, :3])
            _, indices = tree.query(next_points3d, k=1)
            for segm_id in new_segm_ids:
                segm_mask = frame_points_info[:, 6] == segm_id
                segm_indices = indices[segm_mask]
                points_info[segm_indices, 6] = segm_id

        for segm_id in curr_segm_ids:
            if segm_id == 0:
                continue
            segm_mask = points_info[:, 6] != segm_id
            points_info = np.concatenate([points_info[segm_mask], frame_points_info[frame_points_info[:, 6] == segm_id]], axis=0)  

        tree = cKDTree(points_info[:, :3])
        distances, _ = tree.query(next_points3d, k=1)
        unseen_mask = distances > self.config.proximity_threshold
        unseen_points_info = frame_points_info[unseen_mask]
        if unseen_points_info.shape[0] == 0:
            return points_info

        points_info = np.concatenate([points_info, unseen_points_info], axis=0)
        return points_info
    
    def get_init_points(self, img_filenames: list[Path], depth_filenames: list[Path], cams: dict[str, list]) -> torch.Tensor:
        points_info: np.ndarray | None = None
        curr_frame: FrameInfo | None = None
        stride = self.config.frame_stride
        inference_state = self._sam_video_tracker.init_state(video_path=str(img_filenames[0].parent))
        video_segments = {}

        ann_obj_id = 1  # Initialize object ID for SAM tracker
        for frame_num in range(0, len(img_filenames) - stride, stride):
            if curr_frame is None:
                curr_frame = self._extract_frame_info(img_filenames, depth_filenames, cams, frame_num)
            next_frame = self._extract_frame_info(img_filenames, depth_filenames, cams, frame_num + stride)

            camera_flow, valid_mask, points3d = _get_camera_flow(curr_frame, next_frame)
            optical_flow = self._get_optical_flow(curr_frame.rgb_img, next_frame.rgb_img)
            motion_flow = self._get_motion_flow(optical_flow, camera_flow, valid_mask)
            img_diff, dynamic_regions = self._get_dynamic_regions(motion_flow, tracked_items=video_segments.get(frame_num))
            masks = self._generate_masks(curr_frame.rgb_img, dynamic_regions)

            if len(masks) > 0 and len(masks) == len(dynamic_regions):
                for mask in masks:
                    _, out_obj_ids, out_mask_logits = self._sam_video_tracker.add_new_mask(
                        inference_state=inference_state,
                        frame_idx=frame_num,
                        obj_id=ann_obj_id,
                        mask=mask[0],
                    )
                    ann_obj_id += 1
                for out_frame_idx, out_obj_ids, out_mask_logits in self._sam_video_tracker.propagate_in_video(inference_state, start_frame_idx=frame_num):
                    def downscale_mask(mask: np.ndarray) -> np.ndarray:
                        cv2_factor = 1.0 / self.config.downscale_factor
                        return cv2.resize(mask[0].astype(np.uint8), (0, 0), fx=cv2_factor, fy=cv2_factor).astype(np.bool_)
                    video_segments[out_frame_idx] = {
                        out_obj_id: downscale_mask((out_mask_logits[i] > 0.0).cpu().numpy())
                        for i, out_obj_id in enumerate(out_obj_ids)
                    }

            frame_points_info = self._get_frame_points(points3d, curr_frame.rgb_img, video_segments.get(frame_num), valid_mask)
            points_info = self._get_updated_points(points_info, frame_points_info)

            if self.config.visualization:
                vis_filename = f"{frame_num}"
                folder = "cv2"
                visualize_flow(camera_flow, curr_frame.rgb_img, next_frame.rgb_img, valid_mask, f"{folder}/{vis_filename}_camera_flow.png")
                visualize_flow(optical_flow, curr_frame.rgb_img, next_frame.rgb_img, valid_mask, f"{folder}/{vis_filename}_optical_flow.png")
                visualize_flow(motion_flow, curr_frame.rgb_img, next_frame.rgb_img, valid_mask, f"{folder}/{vis_filename}_motion_flow.png")
                visualize_ssim_difference(curr_frame.rgb_img, next_frame.rgb_img, img_diff, dynamic_regions, f"{folder}/{vis_filename}_diff.png")
                video_segment = video_segments.get(frame_num)
                if video_segment is not None:
                    save_masks(curr_frame.rgb_img, video_segment.values(), f"{folder}/{vis_filename}.png", input_boxes=dynamic_regions, borders=True)

            curr_frame = next_frame
            print(f"Finished extracting {frame_num}/{len(img_filenames)}")
        return points_info

    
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
    
