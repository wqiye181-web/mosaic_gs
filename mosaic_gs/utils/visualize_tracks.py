import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")  # ✅ use headless backend (no display)
import matplotlib.pyplot as plt
import torch
import matplotlib.pyplot as plt
import imageio


def visualize_point_tracks(points_over_time: torch.Tensor, obj_id: int = 0): 
    """
    Visualize 3D point tracks over time and save as a video.

    Args:
        points_over_time: Tensor of shape (num_frames, num_points, 3) representing 3D points over time.
    """
    num_frames = points_over_time.shape[0]

    # Initialize writer
    with imageio.get_writer(f"points_animation_{obj_id}.mp4", fps=1) as writer:
        for i in range(num_frames):
            fig = plt.figure(figsize=(6,6))
            ax = fig.add_subplot(111, projection='3d')
            pts = points_over_time[i].cpu().numpy()
            ax.scatter(pts[:,0], pts[:,1], pts[:,2], s=5, c='blue')

            # Optionally set axes limits
            ax.set_xlim(-1,1)
            ax.set_ylim(-1,1)
            ax.set_zlim(-1,1)

            # Render figure to image
            fig.canvas.draw()
            image = np.frombuffer(fig.canvas.tostring_argb(), dtype='uint8')
            image = image.reshape(fig.canvas.get_width_height()[::-1] + (4,))
            writer.append_data(image)
            plt.close(fig)
