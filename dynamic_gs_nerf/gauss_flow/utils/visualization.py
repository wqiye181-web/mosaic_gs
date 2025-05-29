from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

visualization_dir = Path("/cluster/home/smorkva/workspace/vis_images")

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

def visualize_flow(flow: np.ndarray, mapped_img: np.ndarray, current_img: np.ndarray, vis_filename: str):
    test_dir = visualization_dir / "flow"
    test_dir.mkdir(exist_ok=True, parents=True)

    h, w = flow.shape[:2]
    step = 4
    y, x = np.mgrid[step//2:h:step, step//2:w:step].astype(int)

    fx, fy = flow[y, x, 0], flow[y, x, 1]  # Flow vectors

    # Plot with quiver
    _, axes = plt.subplots(1, 2, figsize=(20, 6))

    axes[0].imshow(mapped_img.astype(np.uint8))
    axes[0].quiver(x, y, fx, fy, color='red', angles='xy', scale_units='xy', scale=1)
    axes[0].set_title("Mapped Image")
    axes[0].axis('off')

    axes[1].imshow(current_img.astype(np.uint8))
    axes[1].set_title("Original Image")
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(test_dir / vis_filename, bbox_inches='tight')
    plt.close()
