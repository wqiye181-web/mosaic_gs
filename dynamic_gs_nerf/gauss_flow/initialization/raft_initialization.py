from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Type

import cv2
import numpy as np
from scipy.spatial import cKDTree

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
    camera_flow = uv_warped.reshape(uv.shape) - uv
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
    frame_stride: int = 10
    """Frame stride for processing images."""
    flow_threshold: float = 5
    """Threshold for optical flow to consider a point as dynamic."""
    segmentation_threshold: float = 0.9
    """Threshold for segmentation masks to consider a region as dynamic."""
    countour_area_threshold: float = 0.02
    """Threshold for contour area to consider a region as dynamic."""
    proximity_threshold: float = 0.01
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
        flow_threshold = self.config.flow_threshold
        flow_magnitude = np.round(np.linalg.norm(flow, axis=-1)).astype(np.uint8)
        img_diff = np.zeros_like(flow_magnitude)
        img_diff[flow_magnitude > flow_threshold] = flow_magnitude[flow_magnitude > flow_threshold]

        return img_diff

    def _extract_difference_regions(self, img_diff: np.ndarray) -> np.ndarray:
        contours, _ = cv2.findContours(img_diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        img_h, img_w = img_diff.shape[:2]
        rectangles = []
        for cnt in contours:
            countour_area = cv2.contourArea(cnt)
            if countour_area > img_h * img_w * self.config.countour_area_threshold:
                x, y, w, h = cv2.boundingRect(cnt)
                rectangles.append([x, y, x + w, y + h])

        return np.array(rectangles)
    
    def _get_dynamic_regions(self, motion_flow: np.ndarray, tracked_items: dict[int, np.ndarray] | None) -> np.ndarray:
        img_diff = self._get_flow_difference(motion_flow)
        if tracked_items is not None:
            for mask in tracked_items.values():
                cv2_factor = 1.0 / self.config.downscale_factor
                mask_downscaled = cv2.resize(mask[0].astype(np.uint8), (0, 0), fx=cv2_factor, fy=cv2_factor)
                img_diff[mask_downscaled > 0] = 0

        rectangles = self._extract_difference_regions(img_diff)
        return img_diff, rectangles  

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
                cv2_factor = 1.0 / self.config.downscale_factor
                mask_downscaled = cv2.resize(mask[0].astype(np.uint8), (0, 0), fx=cv2_factor, fy=cv2_factor).astype(np.bool_)
                segmented_mask[mask_downscaled] = ann_id
        points_info = np.concatenate([points3d[valid_mask.flatten()], 
                                      rgb_img[valid_mask].reshape(-1, 3), 
                                      segmented_mask[valid_mask].reshape(-1, 1)], axis=-1)
        return points_info
    
    def _get_updated_points(self, points_info: np.ndarray, frame_points_info: np.ndarray) -> np.ndarray:
        if points_info is None:
            return frame_points_info
        tree = cKDTree(points_info[:, :3])
        next_points3d = frame_points_info[:, :3]
        distances, indices = tree.query(next_points3d, k=1)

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

            if len(masks) > 0:
                for mask in masks:
                    _, out_obj_ids, out_mask_logits = self._sam_video_tracker.add_new_mask(
                        inference_state=inference_state,
                        frame_idx=frame_num,
                        obj_id=ann_obj_id,
                        mask=mask[0],
                    )
                    ann_obj_id += 1
                for out_frame_idx, out_obj_ids, out_mask_logits in self._sam_video_tracker.propagate_in_video(inference_state, start_frame_idx=frame_num):
                    video_segments[out_frame_idx] = {
                        out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                        for i, out_obj_id in enumerate(out_obj_ids)
                    }

            # dynamic_mask = self._get_dynamic_mask(curr_frame.rgb_img, masks)
            frame_points_info = self._get_frame_points(points3d, curr_frame.rgb_img, video_segments.get(frame_num), valid_mask)
            points_info = self._get_updated_points(points_info, frame_points_info)

            if self.config.visualization:
                vis_filename = f"{frame_num}"
                visualize_flow(motion_flow, curr_frame.rgb_img, next_frame.rgb_img, valid_mask, f"{vis_filename}_motion_flow.png")
                visualize_ssim_difference(curr_frame.rgb_img, next_frame.rgb_img, img_diff, dynamic_regions, f"{vis_filename}_diff.png")
                if len(masks) > 0:
                    save_masks(curr_frame.rgb_img, masks, vis_filename, input_boxes=dynamic_regions, borders=True)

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
    
