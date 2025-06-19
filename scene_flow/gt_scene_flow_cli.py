import argparse
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np
import open3d as o3d
 
from utils.flow_IO import readDispFile, readFlowFile
from utils.camera_utils import map_depth_to_camera, depth_from_disparity, map_camera_to_uv
from utils.visualizer import BaseVisualizer, Open3DVisualizer, VisVisualizer

class SpringDataset:
    """
    Base class for scene flow visualization.
    """
    def __init__(self, data_path: Path):
        self._image_path = data_path / "frame_left"
        self._cam_data_path = data_path / "cam_data"
        self._disparity_path = data_path / "disp1_left"
        self._flow_data_path = data_path / "flow_FW_left"
        self._disp_FW_path = data_path / "disp2_FW_left"

        self._metric_f = np.loadtxt(self._cam_data_path / "focaldistance.txt")
        self._extrinsics = np.loadtxt(self._cam_data_path / "extrinsics.txt")
        self._intrinsics = np.loadtxt(self._cam_data_path / "intrinsics.txt")

        self._visualize_2d_flow = False

    @property
    def num_images(self) -> int:
        return len(list(self._disp_FW_path.glob("*.dsp5")))
    
    def _get_scene_flow(self, depth: np.ndarray, next_depth: np.ndarray, flow: np.ndarray, frame_idx: int) -> tuple:
        """
        Compute the scene flow from depth and flow data.
        
        :param depth: Current frame depth map.
        :param next_depth: Next frame depth map.
        :param flow: Optical flow between current and next frame.
        :param intrinsics: Camera intrinsics.
        :returns
        points3d: 3D points in camera coordinates.
        next_points3d: 3D points in camera coordinates.
        uv: Pixel coordinates in the current frame.
        flow_2d: Optical flow in 2D.       
        """
        frame_intrinsics = self._intrinsics[frame_idx]
        frame_extrinsics = self._extrinsics[frame_idx].reshape(4, 4)
        next_intrinsics = self._intrinsics[frame_idx + 1]
        next_extrinsics = self._extrinsics[frame_idx + 1].reshape(4, 4)

        points3d, uv, valid_mask = map_depth_to_camera(depth, frame_intrinsics)
        uv_next = uv + flow
        uv_next = np.round(uv_next).astype(np.int32)
        valid_mask = valid_mask & (uv_next[..., 0] >= 0) & (uv_next[..., 0] < depth.shape[1]) & \
                    (uv_next[..., 1] >= 0) & (uv_next[..., 1] < depth.shape[0])
        
        points3d = points3d[valid_mask.flatten()]
        uv = uv[valid_mask]
        uv_next = uv_next[valid_mask]

        rel_matrix = frame_extrinsics @ np.linalg.inv(next_extrinsics)
        next_points3d, _, next_valid_mask = map_depth_to_camera(next_depth, next_intrinsics)

        next_points3d = np.concatenate((next_points3d, np.ones((next_points3d.shape[0], 1))), axis=1) 
        next_points3d_frame = (next_points3d @ rel_matrix.T)[:, :3]
        next_points3d_frame = next_points3d_frame.reshape(depth.shape[0], depth.shape[1], 3)
        next_points3d_frame = next_points3d_frame[uv_next[..., 1], uv_next[..., 0]].reshape(-1, 3)

        add_valid_mask = next_valid_mask[uv_next[..., 1], uv_next[..., 0]]
        points3d = points3d[add_valid_mask.flatten()]
        next_points3d_frame = next_points3d_frame[add_valid_mask.flatten()]
        uv = uv[add_valid_mask]
        uv_next = uv_next[add_valid_mask]
        
        uv_next_mapped = map_camera_to_uv(next_points3d_frame, frame_intrinsics)
        uv_mapped = map_camera_to_uv(points3d, frame_intrinsics)
        flow_2d = uv_next_mapped - uv_mapped

        return points3d, next_points3d_frame, uv, flow_2d
    
    def extract_scene_flow(self, frame_idx: int):
        """
        Process a single frame to extract scene flow data.
        
        :param frame_idx: Index of the frame to process.
        :return: Processed point cloud and RGB data.
        """
        print(f"Processing frame {frame_idx + 1}...")
        frame_idx_str = f"{(frame_idx + 1):04d}"

        frame_path = self._image_path / f"frame_left_{frame_idx_str}.png"
        disparity_file = self._disparity_path / f"disp1_left_{frame_idx_str}.dsp5"
        flow_file = self._flow_data_path / f"flow_FW_left_{frame_idx_str}.flo5"
        disp_FW_file = self._disp_FW_path / f"disp2_FW_left_{frame_idx_str}.dsp5"

        if not disparity_file.exists() or not flow_file.exists() or not disp_FW_file.exists():
            print(f"Missing files for frame {frame_idx + 1}, skipping...")
            return None
        
        # Load disparity and flow data
        rgb_image = np.asarray(o3d.io.read_image(str(frame_path)))
        disparity = readDispFile(str(disparity_file))[::2, ::2] 
        flow = readFlowFile(str(flow_file))[::2, ::2]
        disp_FW = readDispFile(str(disp_FW_file))[::2, ::2]

        # Convert disparity to depth
        focal_length = self._intrinsics[frame_idx, 0]
        depth = depth_from_disparity(disparity, focal_length, baseline=0.065)
        next_depth = depth_from_disparity(disp_FW, focal_length, baseline=0.065)

        points3d, next_points3d, uv, flow_2d = self._get_scene_flow(depth, next_depth, flow, frame_idx)
        return rgb_image, points3d, uv, flow_2d

def main():
    parser = argparse.ArgumentParser(description="Generate ground truth scene flow.")
    parser.add_argument("--data", type=Path, required=True, help="Path to the configuration file.")
    parser.add_argument("--interactive", type=bool, default=False, help="Enable interactive mode for visualization.")

    args = parser.parse_args()
    
    spring_dataset = SpringDataset(data_path=args.data)
    # scene_vis: BaseVisualizer = Open3DVisualizer(interactive=args.interactive)
    scene_vis: BaseVisualizer = VisVisualizer(max_frames=spring_dataset.num_images)

    rendered_frames = []
    # for frame_idx in range(0, spring_dataset.num_images):
    for frame_idx in range(0, 10):
        rgb_image, points3d, uv, flow_2d = spring_dataset.extract_scene_flow(frame_idx)
        scene_vis.add_new_frame(rgb_image, points3d, uv, flow_2d)
        if scene_vis.can_capture_screen:
            rendered_frame = scene_vis.capture_screen()
            rendered_frames.append(rendered_frame)

    scene_vis.cleanup()
    if len(rendered_frames) > 0:
        # Save the rendered frames as a video
        print(f"Saving scene flow video to scene_flow_{args.data.stem}.mp4")
        imageio.mimsave(f"scene_flow_{args.data.stem}.mp4", rendered_frames, fps=10, codec='libx264')


if __name__ == "__main__":
    main()
