import argparse
from pathlib import Path

import numpy as np
import open3d
from open3d.visualization.rendering import OffscreenRenderer, MaterialRecord, Scene

from utils.flow_IO import readDispFile, readFlowFile
from utils.camera_utils import map_depth_to_camera, map_uv_to_camera, depth_from_disparity


def visualize_scene_flow(pc1, pc2, flow_3d):
    point_cloud1 = open3d.geometry.PointCloud()
    point_cloud2 = open3d.geometry.PointCloud()
    point_cloud3 = open3d.geometry.PointCloud()  # pc1 + flow3d
    point_cloud1.points = open3d.utility.Vector3dVector(pc1)
    point_cloud2.points = open3d.utility.Vector3dVector(pc2)
    point_cloud3.points = open3d.utility.Vector3dVector(pc1 + flow_3d)
    point_cloud1.colors = open3d.utility.Vector3dVector(np.zeros_like(pc1) + [1, 0, 0])
    point_cloud2.colors = open3d.utility.Vector3dVector(np.zeros_like(pc2) + [0, 1, 0])
    point_cloud3.colors = open3d.utility.Vector3dVector(np.zeros_like(pc1) + [0, 0, 1])
    open3d.visualization.draw_geometries([point_cloud1, point_cloud2, point_cloud3])

def visualize_scene_flow_2(pc1, pc2, flow_3d, output_path="scene_flow.png"):
    w, h = 800, 600
    renderer = OffscreenRenderer(w, h)
    scene = renderer.scene

    material = MaterialRecord()
    material.shader = "defaultUnlit"

    for pc, color in zip([pc1, pc2, pc1 + flow_3d], [[1, 0, 0], [0, 1, 0], [0, 0, 1]]):
        pcd = open3d.geometry.PointCloud()
        pcd.points = open3d.utility.Vector3dVector(pc)
        pcd.colors = open3d.utility.Vector3dVector(np.tile(color, (pc.shape[0], 1)))
        scene.add_geometry("pc_{}".format(color), pcd, material)

    img = renderer.render_to_image()
    open3d.io.write_image(output_path, img)



def extract_scene_flow(data_path: Path):
    """
    Extract ground truth scene flow from the dataset.
    
    :param data_path: Path to the dataset configuration file.
    """
    image_path = data_path / "frame_left"
    cam_data_path = data_path / "cam_data"
    disparity_path = data_path / "disp1_left"
    flow_data_path = data_path / "flow_FW_left"
    disp_FW_path = data_path / "disp2_FW_left"

    extrinsics = np.loadtxt(cam_data_path / "extrinsics.txt")
    intrinsics = np.loadtxt(cam_data_path / "intrinsics.txt")

    for frame_path in sorted(image_path.glob("*.png")):
        frame_idx_str = frame_path.stem.split('_')[-1]
        frame_idx = int(frame_idx_str)
        print(f"Processing frame {frame_idx}...")

        # Read disparity and flow files
        disparity_file = disparity_path / f"disp1_left_{frame_idx_str}.dsp5"
        flow_file = flow_data_path / f"flow_FW_left_{frame_idx_str}.flo5"
        disp_FW_file = disp_FW_path / f"disp2_FW_left_{frame_idx_str}.dsp5"

        frame_intrinsics = intrinsics[frame_idx]

        if not disparity_file.exists() or not flow_file.exists() or not disp_FW_file.exists():
            print(f"Missing files for frame {frame_idx}, skipping...")
            continue

        # Load disparity and flow data
        disparity = readDispFile(str(disparity_file))
        flow = readFlowFile(str(flow_file))
        disp_FW = readDispFile(str(disp_FW_file))

        # Convert disparity to depth
        focal_length = frame_intrinsics[0]
        depth = depth_from_disparity(disparity, focal_length, baseline=0.065)
        next_depth = depth_from_disparity(disp_FW, focal_length, baseline=0.065)

        # Map depth to camera coordinates
        points3d, uv, valid_mask = map_depth_to_camera(depth, intrinsics)
        uv_next = uv + flow
        uv_next = np.round(uv_next).astype(np.int32)
        valid_mask &= (uv_next[..., 0] >= 0) & (uv_next[..., 0] < depth.shape[1]) & \
                     (uv_next[..., 1] >= 0) & (uv_next[..., 1] < depth.shape[0])
        
        points3d = points3d[valid_mask.flatten()]
        uv = uv[valid_mask]
        uv_next = uv_next[valid_mask]
        next_depth = next_depth[uv_next[..., 1], uv_next[..., 0]]

        add_valid_mask = (next_depth > 0) & ~np.isnan(next_depth)
        points3d = points3d[add_valid_mask.flatten()]
        uv = uv[add_valid_mask]
        uv_next = uv_next[add_valid_mask]
        next_depth = next_depth[add_valid_mask]

        next_points3d = map_uv_to_camera(uv_next, next_depth, intrinsics)
        flow_3d = next_points3d - points3d
        # Visualize the scene flow
        visualize_scene_flow_2(points3d, next_points3d, flow_3d)


def main():
    parser = argparse.ArgumentParser(description="Generate ground truth scene flow.")
    parser.add_argument("--data", type=Path, required=True, help="Path to the configuration file.")

    args = parser.parse_args()
    extract_scene_flow(args.data)


if __name__ == "__main__":
    main()
