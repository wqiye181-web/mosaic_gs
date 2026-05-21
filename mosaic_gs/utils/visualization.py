from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

import torch
from torchvision.utils import flow_to_image

from cotracker.predictor import CoTrackerOnlinePredictor

import pdb


visualization_dir = Path("results/vis_images")

def visualize_blurred(mapped_img: np.ndarray, current_img: np.ndarray, vis_filename: str):
    test_dir = visualization_dir / "blurred"
    test_dir.mkdir(exist_ok=True, parents=True)

    _, axes = plt.subplots(1, 2, figsize=(20, 6))

    axes[0].imshow(mapped_img.astype(np.uint8), cmap='gray', interpolation='none')
    axes[0].set_title("Mapped Image")
    axes[0].axis('off')

    axes[1].imshow(current_img.astype(np.uint8), cmap='gray', interpolation='none')
    axes[1].set_title("Original Image")
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(test_dir / vis_filename, bbox_inches='tight')
    plt.close()

def visualize_flow_correspondences(flow: np.ndarray, prev_img: np.ndarray, current_img: np.ndarray, valid_mask: np.ndarray, vis_filename: str):
    target_file = visualization_dir / "flow" / vis_filename
    target_file.parent.mkdir(exist_ok=True, parents=True)

    h, w = flow.shape[:2]
    step = 7
    grid_mask = np.zeros((h, w), dtype=bool)
    grid_mask[step//2:h:step, step//2:w:step] = True
    valid_mask = valid_mask & grid_mask

    y_indices, x_indices = np.mgrid[:h, :w].astype(int)
    uv = np.stack((x_indices, y_indices), axis=-1)

    x, y = uv[valid_mask].T
    fx, fy = flow[y, x, 0], flow[y, x, 1]  # Flow vectors

    # Plot with quiver
    _, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].imshow(prev_img.astype(np.uint8))
    axes[0].set_title("Current Image")
    axes[0].quiver(x, y, fx, fy, color='red', angles='xy', scale_units='xy', scale=1)
    axes[0].axis('off')

    axes[1].imshow(current_img.astype(np.uint8))
    axes[1].set_title("Next Image")
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(target_file, bbox_inches='tight')
    plt.close()

def visualize_flow(flow: np.ndarray, vis_file: str):
    target_file = visualization_dir / "flow_color" / vis_file
    target_file.parent.mkdir(exist_ok=True, parents=True)

    flow_rgb = flow2D_to_rgb(flow)
    cv2.imwrite(str(target_file), flow_rgb.astype(np.uint8))

def visualize_epipolar_error(sampson_d: np.ndarray, vis_filename: str):
    target_file = visualization_dir / "epipolar_error" / vis_filename
    target_file.parent.mkdir(exist_ok=True, parents=True)

    max_sampson_d = 5
    normalized_sampson_d = np.clip(sampson_d / max_sampson_d, 0, 1)
    cv2.imwrite(str(target_file), (255 * normalized_sampson_d).astype(np.uint8))

def visualize_dynamic_regions(dynamic_regions: np.ndarray, vis_filename: str):
    target_file = visualization_dir / "dynamic_regions" / vis_filename
    target_file.parent.mkdir(exist_ok=True, parents=True)

    cv2.imwrite(str(target_file), (255 * dynamic_regions).astype(np.uint8))

def visualize_bboxes(img: np.ndarray, bboxes: np.ndarray, vis_filename: str):
    target_file = visualization_dir / "bboxes" / vis_filename
    target_file.parent.mkdir(exist_ok=True, parents=True)

    img_copy = img.copy()
    cv2.cvtColor(img_copy, cv2.COLOR_RGB2BGR, img_copy)
    for box in bboxes:
        cv2.rectangle(img_copy, box[:2], box[2:], (0, 0, 255), 2)

    cv2.imwrite(str(target_file), img_copy.astype(np.uint8))

def visualize_segmentation(segmentation_mask: np.ndarray, vis_filename: str):
    target_file = visualization_dir / "segmentation_masks" / vis_filename
    target_file.parent.mkdir(exist_ok=True, parents=True)

    segmentation_mask = segmentation_mask / np.max(segmentation_mask)
    cv2.imwrite(str(target_file), (255 * segmentation_mask).astype(np.uint8))

def visualize_new_masks(mask: np.ndarray, vis_filename: str):
    target_file = visualization_dir / "new_masks" / vis_filename
    target_file.parent.mkdir(exist_ok=True, parents=True)

    cv2.imwrite(str(target_file), (255 * mask).astype(np.uint8))

def visualize_ssim_difference(prev_img: np.ndarray, current_img: np.ndarray, cluster_map: np.ndarray, rectangles: np.ndarray, vis_filename: str):
    target_file = visualization_dir / "ssim" / vis_filename
    target_file.parent.mkdir(exist_ok=True, parents=True)

    copy_prev_img = prev_img.copy()
    for rect in rectangles:
        cv2.rectangle(copy_prev_img, rect[:2], rect[2:], (0, 0, 255), 2)

    _, axes = plt.subplots(1, 3, figsize=(20, 5))
    axes[0].imshow(copy_prev_img)
    axes[0].set_title("Current Image")
    axes[0].axis('off')

    axes[1].imshow(current_img)
    axes[1].set_title("Next Image")
    axes[1].axis('off')
    
    normalized_cluster_map = (cluster_map - np.min(cluster_map)) / (np.max(cluster_map) - np.min(cluster_map))
    axes[2].imshow(255 * normalized_cluster_map.astype(np.uint8), cmap='hot')
    axes[2].set_title("Difference Clusters")
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(target_file, bbox_inches='tight')
    plt.close()


def show_mask(mask, ax, random_color=False, borders = True):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask = mask.astype(np.uint8)
    mask_image =  mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    if borders:
        import cv2
        contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE) 
        # Try to smooth contours
        contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
        mask_image = cv2.drawContours(mask_image, contours, -1, (1, 1, 1, 0.5), thickness=2) 
    ax.imshow(mask_image)

def show_points(coords, labels, ax, marker_size=375):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)   

def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0, 0, 0, 0), lw=2))    

def save_masks(image, masks, vis_filename, point_coords=None, input_boxes=None, input_labels=None, borders=True):
    target_file = visualization_dir / "segmentation" / vis_filename
    target_file.parent.mkdir(exist_ok=True, parents=True)
    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    for mask in masks:
        show_mask(mask, plt.gca(), random_color=True)
    if point_coords is not None:
        assert input_labels is not None
        show_points(point_coords, input_labels, plt.gca())
    if input_boxes is not None:
        for box in input_boxes:
            # boxes
            show_box(box, plt.gca())
    plt.axis('off')
    plt.savefig(target_file, bbox_inches='tight')

def get_cotracker_vis_dir() -> Path:
    test_dir = visualization_dir / "cotracker"
    test_dir.mkdir(exist_ok=True, parents=True)
    return test_dir

def save_cotracker_tracks(
    cotracker_vis: CoTrackerOnlinePredictor,
    video_chunk: torch.Tensor, 
    tracks: torch.Tensor, 
    visibility: torch.Tensor, 
    vis_filename: str, 
):
    cotracker_vis.visualize(
        video_chunk, tracks, visibility, query_frame=0, filename=vis_filename,
    )

def flow2D_to_rgb(flow: np.ndarray) -> np.ndarray:
    """
    Convert 2D optical flow to RGB color representation.
    
    Args:
        flow (np.ndarray): Optical flow array of shape (H, W, 2).
        
    Returns:
        np.ndarray: RGB image of shape (H, W, 3) representing the flow.
    """
    # pdb.set_trace()
    flow_torch = torch.tensor(flow, dtype=torch.float).permute(2, 0, 1)  # Shape: [2, H, W]
    flow_image = flow_to_image(flow_torch)  # Shape: [3, H, W], values in [0, 255]
    return flow_image.permute(1, 2, 0).cpu().numpy()  # Convert to (H, W, 3)
