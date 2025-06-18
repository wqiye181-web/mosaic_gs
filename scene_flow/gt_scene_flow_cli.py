import argparse
from pathlib import Path
import pdb
import time

import imageio.v2 as imageio
import numpy as np
import open3d as o3d
from scipy.ndimage import map_coordinates
 
from utils.flow_IO import readDispFile, readFlowFile
from utils.camera_utils import map_depth_to_camera, map_uv_to_camera, depth_from_disparity
from utils.sceneflow_plot3D import flow2D_to_rgb, visualize_flow_2d


class SceneFlowVis:
    """
    Base class for scene flow visualization.
    """
    def __init__(self, data_path: Path, interactive: bool = False):
        self._image_path = data_path / "frame_left"
        self._cam_data_path = data_path / "cam_data"
        self._disparity_path = data_path / "disp1_left"
        self._flow_data_path = data_path / "flow_FW_left"
        self._disp_FW_path = data_path / "disp2_FW_left"

        self._extrinsics = np.loadtxt(self._cam_data_path / "extrinsics.txt")
        self._intrinsics = np.loadtxt(self._cam_data_path / "intrinsics.txt")

        self._interactive = interactive
        self._should_advance = not interactive

        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.vis.create_window(visible=interactive)
        if interactive:
            self.vis.register_key_callback(ord(" "), self.advance_visualization)
        opt = self.vis.get_render_option()
        opt.background_color = np.asarray([0.15, 0.15, 0.15])

        self._pcl = o3d.geometry.PointCloud()
        self._geometry_is_set = False

        self._downsample = 16
        self._blend_lambda = 0.5
        self._view_extrinsics = np.array([[1, 0, 0, 0],
                                          [0, 1, 0, 0],
                                          [0, 0, 1, -0.5],
                                          [0, 0, 0, 1]], dtype=np.float32)

    def advance_visualization(self, vis):
        self._should_advance = True
        return False  # Return False to keep the visualizer running
    
    def cleanup(self):
        """
        Clean up the visualizer.
        """
        self.vis.destroy_window()

    @property
    def num_images(self) -> int:
        return len(list(self._image_path.glob("*.png")))
    
    def _get_scene_flow(self, depth: np.ndarray, next_depth: np.ndarray, flow: np.ndarray, intrinsics: np.ndarray):
        """
        Compute the scene flow from depth and flow data.
        
        :param depth: Current frame depth map.
        :param next_depth: Next frame depth map.
        :param flow: Optical flow between current and next frame.
        :param intrinsics: Camera intrinsics.
        :returns
            uv: Pixel coordinates in the current frame.
            points3d: 3D points in camera coordinates from the current frame.
            uv_next: Pixel coordinates in the next frame.
            next_points3d: 3D points in camera coordinates from the next frame.
        """
        points3d, uv, valid_mask = map_depth_to_camera(depth, intrinsics)
        uv_next = uv + flow
        
        points3d = points3d[valid_mask.flatten()]
        uv = uv[valid_mask]
        uv_next = uv_next[valid_mask]
        next_depth = map_coordinates(depth, np.stack([uv_next[..., 1], uv_next[..., 0]], axis=0), order=1, mode='nearest')

        add_valid_mask = (next_depth > 0) & ~np.isnan(next_depth)
        points3d = points3d[add_valid_mask.flatten()]
        uv = uv[add_valid_mask]
        uv_next = uv_next[add_valid_mask]
        next_depth = next_depth[add_valid_mask]

        next_points3d = map_uv_to_camera(uv_next, next_depth, intrinsics)

        return uv, points3d, uv_next, next_points3d
    
    def _get_new_points(self, rgb_image: np.ndarray, points3d: np.ndarray, uv: np.ndarray, uv_next: np.ndarray):
        """
        Get new points and colors for visualization.
        
        :param rgb_image: RGB image of the current frame.
        :param points3d: 3D points in camera coordinates.
        :param uv: Pixel coordinates in the current frame.
        :param uv_next: Pixel coordinates in the next frame.
        :param next_points3d: 3D points in camera coordinates from the next frame.
        :return: Points and colors for visualization.
        """
        h, w = rgb_image.shape[:2]
        
        uv = uv.astype(np.uint32)
        flow_2d = np.zeros((h, w, 2), dtype=np.float32)
        flow_2d[uv[..., 1], uv[..., 0]] = uv_next - uv

        flow_rgb = flow2D_to_rgb(flow_2d)
        flow_rgb_filtered = flow_rgb[uv[..., 1], uv[..., 0]] / 255.0

        gray_rgb = np.repeat(np.mean(rgb_image, axis=2, keepdims=True), 3, axis=2)
        gray_rgb_masked = gray_rgb[uv[..., 1], uv[..., 0]] / 255.0
        colors = gray_rgb_masked * (1 - self._blend_lambda) + flow_rgb_filtered * self._blend_lambda
        colors = colors.reshape(-1, 3)
        
        return points3d[::self._downsample], colors[::self._downsample]
    
    def _get_new_points_2d(self, rgb_image: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, flow_2d: np.ndarray):
        """
        Get new points and colors for 2D visualization.
        
        :param rgb_image: RGB image of the current frame.
        :param depth: Depth map of the current frame.
        :param intrinsics: Camera intrinsics.
        :param flow_2d: Optical flow in 2D.
        :return: Points and colors for visualization.
        """
        points3d, _, _ = map_depth_to_camera(depth, intrinsics)
        gray_rgb = np.repeat(np.mean(rgb_image, axis=2, keepdims=True), 3, axis=2) / 255.0
        flow_rgb = flow2D_to_rgb(flow_2d) / 255.0

        colors = gray_rgb * (1 - self._blend_lambda) + flow_rgb * self._blend_lambda
        colors = colors.reshape(-1, 3)
        
        return points3d[::self._downsample], colors[::self._downsample]
    
    def _update_visualization(self, points3d: np.ndarray, colors: np.ndarray):
        """
        Update the point cloud visualization with new points and colors.
        
        :param points3d: 3D points in camera coordinates.
        :param colors: Colors for the points.
        """
        self._pcl.points = o3d.utility.Vector3dVector(points3d)
        self._pcl.colors = o3d.utility.Vector3dVector(colors.reshape(-1, 3))
        
        if not self._geometry_is_set:
            self.vis.add_geometry(self._pcl)
            ctr = self.vis.get_view_control()
            params = ctr.convert_to_pinhole_camera_parameters()
            params.extrinsic = self._view_extrinsics
            ctr.convert_from_pinhole_camera_parameters(params)

            self._geometry_is_set = True
        else:
            self.vis.update_geometry(self._pcl)
        
        self.vis.poll_events()
        self.vis.update_renderer()
        time.sleep(0.1)
    
    def process_frame(self, frame_idx: int):
        """
        Process a single frame to extract scene flow data.
        
        :param frame_idx: Index of the frame to process.
        :return: Processed point cloud and RGB data.
        """
        print(f"Processing frame {frame_idx}...")
        frame_idx_str = f"{frame_idx:04d}"

        frame_path = self._image_path / f"frame_left_{frame_idx_str}.png"
        disparity_file = self._disparity_path / f"disp1_left_{frame_idx_str}.dsp5"
        flow_file = self._flow_data_path / f"flow_FW_left_{frame_idx_str}.flo5"
        disp_FW_file = self._disp_FW_path / f"disp2_FW_left_{frame_idx_str}.dsp5"
        frame_intrinsics = self._intrinsics[frame_idx]

        if not disparity_file.exists() or not flow_file.exists() or not disp_FW_file.exists():
            print(f"Missing files for frame {frame_idx}, skipping...")
            return None
        
        # Load disparity and flow data
        rgb_image = np.asarray(o3d.io.read_image(str(frame_path)))
        disparity = readDispFile(str(disparity_file))[::2, ::2] 
        flow = readFlowFile(str(flow_file))[::2, ::2]
        disp_FW = readDispFile(str(disp_FW_file))[::2, ::2]

        # Convert disparity to depth
        focal_length = frame_intrinsics[0]
        depth = depth_from_disparity(disparity, focal_length, baseline=0.065)
        next_depth = depth_from_disparity(disp_FW, focal_length, baseline=0.065)

        # Get scene flow data
        uv, points3d, uv_next, next_points3d = self._get_scene_flow(depth, next_depth, flow, frame_intrinsics)
        vis_points3d, vis_colors = self._get_new_points(rgb_image, points3d, uv, uv_next)
        # vis_points3d, vis_colors = self._get_new_points_2d(rgb_image, depth, frame_intrinsics, flow)
        self._update_visualization(vis_points3d, vis_colors)

        while not self._should_advance:
            self.vis.poll_events()
            self.vis.update_renderer()
            time.sleep(0.1)

        self._should_advance = not self._interactive # Reset the advance flag if not in interactive mode
        return self.vis.capture_screen_float_buffer(do_render=True)

def main():
    parser = argparse.ArgumentParser(description="Generate ground truth scene flow.")
    parser.add_argument("--data", type=Path, required=True, help="Path to the configuration file.")
    parser.add_argument("--interactive", type=bool, default=False, help="Enable interactive mode for visualization.")

    args = parser.parse_args()
    
    scene_vis = SceneFlowVis(data_path=args.data, interactive=args.interactive)

    rendered_frames = []
    for frame_idx in range(1, scene_vis.num_images + 1):
        open3d_img = scene_vis.process_frame(frame_idx)
        rendered_frames.append((255 * np.asarray(open3d_img)).astype(np.uint8))

    scene_vis.cleanup()
    imageio.mimsave("scene_flow.gif", rendered_frames, format='GIF', duration=1.0)


if __name__ == "__main__":
    main()
