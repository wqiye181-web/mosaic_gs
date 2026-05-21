import torch
import numpy as np
import cv2

from skimage.metrics import structural_similarity as ssim
from cotracker.predictor import CoTrackerOnlinePredictor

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

