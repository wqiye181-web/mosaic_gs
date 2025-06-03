import torch
from pathlib import Path
import numpy as np
import cv2

from gauss_flow.utils.visualization import visualize_blurred, visualize_flow, save_masks, visualize_ssim_difference
from skimage.metrics import structural_similarity as ssim
from sam2.sam2_image_predictor import SAM2ImagePredictor
from cotracker.predictor import CoTrackerOnlinePredictor

from torchvision.utils import flow_to_image
import torchvision.transforms as T

import pdb


def cv2_optical_flow(prev_img: np.ndarray, next_img: np.ndarray, blur_factor: int) -> np.ndarray:
    prev_gray = cv2.cvtColor(prev_img, cv2.COLOR_RGB2GRAY)
    next_gray = cv2.cvtColor(next_img, cv2.COLOR_RGB2GRAY)
    prev_blurred = cv2.GaussianBlur(prev_gray, (blur_factor, blur_factor), 0)
    next_blurred = cv2.GaussianBlur(next_gray, (blur_factor, blur_factor), 0)
    flow = cv2.calcOpticalFlowFarneback(
        prev=next_blurred, next=prev_blurred,
        flow=None, pyr_scale=0.5, levels=3, winsize=25,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )

    return flow

def raft_optical_flow(raft_predictor, prev_img: np.ndarray, next_img: np.ndarray, device: str) -> np.ndarray:
    transforms = T.Compose(
        [
            T.ConvertImageDtype(torch.float32),
            T.Normalize(mean=0.5, std=0.5),  # map [0, 1] into [-1, 1]
        ]
    )
    prev_tensor = transforms(torch.tensor(prev_img, device=device).permute(2, 0, 1)[None])
    next_tensor = transforms(torch.tensor(next_img, device=device).permute(2, 0, 1)[None])
    predicted_flows = raft_predictor(next_tensor, prev_tensor)[-1]

    with torch.no_grad():
        predicted_flows = predicted_flows.squeeze().permute(1, 2, 0).cpu().numpy()

    return predicted_flows

def cotracker_optical_flow(co_tracker: CoTrackerOnlinePredictor, video_chunk: list[np.ndarray], is_first_step: int) -> np.ndarray:
    video_tensor = torch.tensor(np.stack([img for img in video_chunk], axis=0), device="cuda").permute(0, 3, 1, 2).float()[None]
    if is_first_step:
        co_tracker(video_tensor, is_first_step=True, grid_query_frame=0, grid_size=24)
        return None, None
    pred_tracks, pred_visibility = co_tracker(video_tensor, grid_query_frame=0, grid_size=24)
    return pred_tracks, pred_visibility

def get_dssim(prev_img: np.ndarray, next_img: np.ndarray, blur_factor: int) -> np.ndarray:
    prev_blurred = cv2.GaussianBlur(cv2.cvtColor(prev_img, cv2.COLOR_RGB2GRAY), (blur_factor, blur_factor), 0)
    next_blurred = cv2.GaussianBlur(cv2.cvtColor(next_img, cv2.COLOR_RGB2GRAY), (blur_factor, blur_factor), 0)
    score, ssim_val = ssim(prev_blurred, next_blurred, full=True)
    diff = 1 - ssim_val
    threshold = 0.15
    diff[diff < threshold] = 0
    img_diff = (diff * 255).astype(np.uint8)
    return img_diff

def get_flow_difference(flow: np.ndarray) -> np.ndarray:
    flow_threshold = 3
    flow_magnitude = np.round(np.linalg.norm(flow, axis=-1)).astype(np.uint8)
    img_diff = np.zeros_like(flow_magnitude)
    img_diff[flow_magnitude > flow_threshold] = flow_magnitude[flow_magnitude > flow_threshold]

    return img_diff

def extract_difference_regions(img_diff: np.ndarray, prev_img: np.ndarray, next_img: np.ndarray, vis_filename: str | None = None) -> np.ndarray:
    contours, _ = cv2.findContours(img_diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_h, img_w = next_img.shape[:2]
    rectangles = []
    for cnt in contours:
        countour_area = cv2.contourArea(cnt)
        if countour_area > img_h * img_w * 0.02:
            x, y, w, h = cv2.boundingRect(cnt)
            rectangles.append([x, y, x + w, y + h])

    return np.array(rectangles)

def generate_masks(segmentor: SAM2ImagePredictor, img: np.ndarray, rectangles: np.ndarray, vis_filename: str | None = None) -> np.ndarray:
    if len(rectangles) == 0:
        return []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        segmentor.set_image(img)
        masks, scores, _ = segmentor.predict(box=rectangles, multimask_output=False)

    masks = masks[scores > 0.9]
    masks = masks[np.newaxis, ...] if masks.ndim != 4 else masks
    if masks.shape[1] == 0:
        return []

    return masks
