import torch

import numpy as np
import cv2

from gauss_flow.utils.visualization import visualize_blurred, visualize_flow, save_masks, visualize_ssim_difference
from skimage.metrics import structural_similarity as ssim
from sam2.sam2_image_predictor import SAM2ImagePredictor

import pdb


def cv2_optical_flow(prev_img: np.ndarray, next_img: np.ndarray, blur_factor: int, vis_filename: str | None = None) -> np.ndarray:
    prev_blurred = cv2.GaussianBlur(cv2.cvtColor(prev_img, cv2.COLOR_RGB2GRAY), (blur_factor, blur_factor), 0)
    next_blurred = cv2.GaussianBlur(cv2.cvtColor(next_img, cv2.COLOR_RGB2GRAY), (blur_factor, blur_factor), 0)
    flow = cv2.calcOpticalFlowFarneback(
        prev=prev_blurred, next=next_blurred,
        flow=None, pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )

    if vis_filename is not None:
        visualize_blurred(prev_blurred, next_blurred, vis_filename)
        visualize_flow(flow, prev_img, next_img, vis_filename)
    return flow

def extract_difference_regions(prev_img: np.ndarray, next_img: np.ndarray, blur_factor: int, vis_filename: str | None = None) -> np.ndarray:
    prev_blurred = cv2.GaussianBlur(cv2.cvtColor(prev_img, cv2.COLOR_RGB2GRAY), (blur_factor, blur_factor), 0)
    next_blurred = cv2.GaussianBlur(cv2.cvtColor(next_img, cv2.COLOR_RGB2GRAY), (blur_factor, blur_factor), 0)
    score, ssim_val = ssim(prev_blurred, next_blurred, full=True)
    diff = 1 - ssim_val
    threshold = 0.15
    diff[diff < threshold] = 0
    img_diff = (diff * 255).astype(np.uint8)
    contours, _ = cv2.findContours(img_diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_h, img_w = prev_img.shape[:2]
    rectangles = []
    for cnt in contours:
        countour_area = cv2.contourArea(cnt)
        if countour_area > img_h * img_w * 0.02:
            x, y, w, h = cv2.boundingRect(cnt)
            rectangles.append([x, y, x + w, y + h])

    if vis_filename is not None:
        copy_next_img = next_img.copy()
        for rect in rectangles:
            cv2.rectangle(copy_next_img, rect[:2], rect[2:], (0, 0, 255), 2)
        visualize_ssim_difference(prev_img, copy_next_img, diff, vis_filename)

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
    
    if vis_filename is not None:
        save_masks(img, masks, scores, vis_filename, input_boxes=rectangles, borders=True)

    return masks
