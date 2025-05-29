import numpy as np
import cv2

from gauss_flow.utils.visualization import visualize_blurred, visualize_flow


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
