import pdb
import cv2
from matplotlib import pyplot as plt
import open3d as o3d
import numpy as np
import torch
from utils.flow_utils import inv_project, backproject_flow3d

from torchvision.utils import flow_to_image
import matplotlib.colors as mcolors

def flow_to_rgb_colors(flow_3d, max_magnitude=None):
    # flow_3d: (N, 3) numpy array
    fx, fy = flow_3d[:, 0], flow_3d[:, 1]
    magnitude = np.sqrt(fx**2 + fy**2)

    # Normalize direction to unit vectors to get hue
    direction = flow_3d / (magnitude[:, np.newaxis] + 1e-8)

    # Convert direction to angles (spherical coordinates)
    angle = np.arctan2(fy, fx) 
    phi = np.arctan2(direction[:, 1], -direction[:, 0])  # azimuthal angle
    # pdb.set_trace()

    hue = (phi + np.pi) / (2 * np.pi)  # Normalize to [0, 1]

    if max_magnitude is None:
        max_magnitude = np.max(magnitude)
    value = np.clip(magnitude / (max_magnitude + 1e-8), 0, 1)
    saturation = np.ones_like(value)

    hsv = np.stack([hue, saturation, value], axis=1)
    rgb = mcolors.hsv_to_rgb(hsv)

    return rgb  # (N, 3)


def sceneflow_plot3D(disp_0, disp_1, flow, intrinsics, image1=None, crop_top=0):
    pcl, pc2, _ = getPointCloud(disp_0, disp_1, flow, intrinsics, image1=image1, crop_top=crop_top)

    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(pcl)
    # vis.add_geometry(pc2)
    # vis.add_geometry(line_set)
    opt = vis.get_render_option()
    opt.background_color = np.asarray([0.15, 0.15, 0.15])
    vis.run()
    vis.destroy_window()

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

def visualize_flow_2d(flow: np.ndarray, image: np.ndarray):
    plt.figure(figsize=(12, 6))

    # Color wheel plot
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Image")
    plt.axis('off')

    # Optical flow visualization plot
    plt.subplot(1, 2, 2)
    plt.imshow(flow2D_to_rgb(flow))
    plt.title("Color-Coded Optical Flow Visualization")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def getPointCloud(disp_0, disp_1, flow, intrinsics, image1=None, crop_top=0):
    if image1 is not None:
        image1 = np.asarray(image1, dtype=np.float64)
        image1 /= 255.0

    depth_0 = (intrinsics[0] / disp_0)
    depth_1 = (intrinsics[0] / disp_1)

    points1_3D = inv_project(depth_0, intrinsics)
     
    # flow_torch = torch.tensor(flow, dtype=torch.float).permute(2, 0, 1)  # Shape: [2, H, W]
    # flow_image = flow_to_image(flow_torch)  # Shape: [3, H, W], values in [0, 255]
    # vis_frame_with_color_flow = flow_image.permute(1, 2, 0).cpu().numpy()
    # plt.figure(figsize=(12, 6))

    # # Color wheel plot
    # plt.subplot(1, 2, 1)
    # plt.imshow(image1)
    # plt.title("Image")
    # plt.axis('off')

    # # Optical flow visualization plot
    # plt.subplot(1, 2, 2)
    # plt.imshow(vis_frame_with_color_flow)
    # plt.title("Color-Coded Optical Flow Visualization")
    # plt.axis("off")

    # plt.tight_layout()
    # plt.show()

    flow_3D = backproject_flow3d(flow, depth_0, depth_1, intrinsics)
    points2_3D = points1_3D + flow_3D

    points1_3D[:crop_top,:,:] = np.nan

    points1_3D = points1_3D.reshape((-1,3))
    points2_3D = points2_3D.reshape((-1,3))
    valid = ~np.isnan(points1_3D[:,0]) & ~np.isnan(points1_3D[:,1]) & ~np.isnan(points1_3D[:,2]) & ~np.isnan(points2_3D[:,0]) & ~np.isnan(points2_3D[:,1]) & ~np.isnan(points2_3D[:,2])
    points1_3D = points1_3D[valid]
    points2_3D = points2_3D[valid]
    if image1 is not None:
        image1 = image1.reshape((-1,3))
        image1 = image1[valid]

    points = np.vstack((points1_3D, points2_3D))
    lines = [[i, i+len(points1_3D)] for i in range(len(points1_3D))]

    pcl = o3d.geometry.PointCloud()
    pcl.points = o3d.utility.Vector3dVector(points1_3D[::16])  # Downsample for visualization
    # pcl.colors = o3d.utility.Vector3dVector([[1, 0, 0]] * len(points1_3D[::16]))  # Red for first point cloud
    pcl.colors = o3d.utility.Vector3dVector(flow_to_rgb_colors(flow_3D.reshape(-1, 3)[::16]))  # Color based on flow magnitude

    pc2 = o3d.geometry.PointCloud()
    pc2.points = o3d.utility.Vector3dVector(points2_3D[::16])
    pc2.colors = o3d.utility.Vector3dVector([[0, 0, 1]] * len(points1_3D[::16]))  # Blue for first point cloud
    # if image1 is not None:
    #     pcl.colors = o3d.utility.Vector3dVector(image1)

    line_set = o3d.geometry.LineSet(points=o3d.utility.Vector3dVector(points), lines=o3d.utility.Vector2iVector(lines))

    return pcl, pc2, line_set



# should_advance = True

# def advance_visualization(vis):
#     global should_advance
#     should_advance = True
#     return False  # Return False to keep the visualizer running

# def extract_scene_flow(data_path: Path):
#     """
#     Extract ground truth scene flow from the dataset.
    
#     :param data_path: Path to the dataset configuration file.
#     """
#     global should_advance

#     image_path = data_path / "frame_left"
#     cam_data_path = data_path / "cam_data"
#     disparity_path = data_path / "disp1_left"
#     flow_data_path = data_path / "flow_FW_left"
#     disp_FW_path = data_path / "disp2_FW_left"

#     extrinsics = np.loadtxt(cam_data_path / "extrinsics.txt")
#     intrinsics = np.loadtxt(cam_data_path / "intrinsics.txt")

#     vis = o3d.visualization.VisualizerWithKeyCallback()
#     vis.create_window(visible=False)
#     vis.register_key_callback(ord(" "), advance_visualization)
#     opt = vis.get_render_option()
#     opt.background_color = np.asarray([0.15, 0.15, 0.15])

#     pcl = o3d.geometry.PointCloud()

#     rendered_frames = []
#     for frame_path in sorted(image_path.glob("*.png")):
#         frame_idx_str = frame_path.stem.split('_')[-1]
#         frame_idx = int(frame_idx_str)
#         print(f"Processing frame {frame_idx}...")

#         # Read disparity and flow files
#         disparity_file = disparity_path / f"disp1_left_{frame_idx_str}.dsp5"
#         flow_file = flow_data_path / f"flow_FW_left_{frame_idx_str}.flo5"
#         disp_FW_file = disp_FW_path / f"disp2_FW_left_{frame_idx_str}.dsp5"

#         frame_intrinsics = intrinsics[frame_idx]

#         if not disparity_file.exists() or not flow_file.exists() or not disp_FW_file.exists():
#             print(f"Missing files for frame {frame_idx}, skipping...")
#             continue

#         # Load disparity and flow data
#         rgb_image = np.asarray(o3d.io.read_image(str(frame_path)))
#         disparity = readDispFile(str(disparity_file))[::2, ::2] 
#         flow = readFlowFile(str(flow_file))[::2, ::2]
#         disp_FW = readDispFile(str(disp_FW_file))[::2, ::2]

#         # Convert disparity to depth
#         focal_length = frame_intrinsics[0]
#         depth = depth_from_disparity(disparity, focal_length, baseline=0.065)
#         next_depth = depth_from_disparity(disp_FW, focal_length, baseline=0.065)

#         # Map depth to camera coordinates
#         points3d, uv, valid_mask = map_depth_to_camera(depth, intrinsics)
#         uv_next = uv + flow
#         uv_next = np.round(uv_next).astype(np.int32)
#         valid_mask &= (uv_next[..., 0] >= 0) & (uv_next[..., 0] < depth.shape[1]) & \
#                      (uv_next[..., 1] >= 0) & (uv_next[..., 1] < depth.shape[0])
        
#         points3d = points3d[valid_mask.flatten()]
#         uv = uv[valid_mask]
#         uv_next = uv_next[valid_mask]
#         next_depth = next_depth[uv_next[..., 1], uv_next[..., 0]]

#         add_valid_mask = (next_depth > 0) & ~np.isnan(next_depth)
#         points3d = points3d[add_valid_mask.flatten()]
#         uv = uv[add_valid_mask]
#         uv_next = uv_next[add_valid_mask]
#         next_depth = next_depth[add_valid_mask]

#         next_points3d = map_uv_to_camera(uv_next, next_depth, intrinsics)

#         uv = uv.astype(np.uint32)
#         h, w = rgb_image.shape[:2]
        
#         flow_2d = np.zeros((h, w, 2), dtype=np.float32)
#         flow_2d[uv[..., 1], uv[..., 0]] = uv_next - uv

#         flow_rgb = flow2D_to_rgb(flow_2d)
#         flow_rgb_filtered = flow_rgb[uv[..., 1], uv[..., 0]] / 255.0

#         # pdb.set_trace()
#         gray_rgb = np.repeat(np.mean(rgb_image, axis=2, keepdims=True), 3, axis=2)
#         gray_rgb_masked = gray_rgb[uv[..., 1], uv[..., 0]] / 255.0
#         colors = gray_rgb_masked[::16] * 0.5 + flow_rgb_filtered[::16] * 0.5
#         pcl.points = o3d.utility.Vector3dVector(points3d[::16])
#         pcl.colors = o3d.utility.Vector3dVector(colors.reshape(-1, 3))

#         # pdb.set_trace()

#         if frame_idx == 1:
#             vis.add_geometry(pcl)
#             ctr = vis.get_view_control()
#             params = ctr.convert_to_pinhole_camera_parameters()
#             params.extrinsic = [[1, 0, 0, 0],
#                                 [0, 1, 0, 0],
#                                 [0, 0, 1, -0.5],
#                                 [0, 0, 0, 1]]
#             ctr.convert_from_pinhole_camera_parameters(params)
#         else:
#             vis.update_geometry(pcl)

#         img = vis.capture_screen_float_buffer(do_render=True)
#         rendered_frames.append((255 * np.asarray(img)).astype(np.uint8))

#         vis.poll_events()
#         vis.update_renderer()

#         while not should_advance:
#             time.sleep(0.1)

#         # should_advance = False


#     vis.destroy_window()
#     imageio.mimsave("scene_flow.gif", rendered_frames, duration=1.0)