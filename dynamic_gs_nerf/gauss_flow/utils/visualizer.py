import asyncio
import time
from abc import ABC, abstractmethod 

import numpy as np
import viser
import open3d as o3d
from scipy.spatial.transform import Rotation as R

from gauss_flow.utils.visualization import flow2D_to_rgb

class BaseVisualizer(ABC):
    def __init__(self):
        self._downsample = 4
        self._blend_lambda = 0.5

        self._all_points, self._all_colors = [], []
        self._current_frame = 0

        self._view_extrinsics = np.array([[1, 0, 0, 0],
                                          [0, 1, 0, 0],
                                          [0, 0, 1, -0.5],
                                          [0, 0, 0, 1]], dtype=np.float32)

    def cleanup(self):
        """
        Cleanup the visualizer resources.
        This method should be overridden by subclasses if needed.
        """
        pass

    @property
    def can_capture_screen(self):
        return False

    def add_new_frame(self, rgb_image: np.ndarray, points3d: np.ndarray, uv: np.ndarray, flow_2d: np.ndarray):
        """
        Add a new frame to the visualizer.
        
        Parameters:
            rgb_image (np.ndarray): The RGB image for the frame.
            points3d (np.ndarray): The 3D points for the frame.
            uv (np.ndarray): The UV coordinates for the frame.
            flow_2d (np.ndarray): The 2D flow for the frame.
        """
        h, w = rgb_image.shape[:2]
        
        uv = uv.astype(np.uint32)
        flow_2d_full = np.zeros((h, w, 2), dtype=np.float32)
        flow_2d_full[uv[..., 1], uv[..., 0]] = flow_2d
        # flow_2d_full[abs(flow_2d_full) < 1] = 0.0  # Set small flow values to zero

        flow_rgb = flow2D_to_rgb(flow_2d_full)
        flow_rgb_filtered = flow_rgb[uv[..., 1], uv[..., 0]] / 255.0

        gray_rgb = np.repeat(np.mean(rgb_image, axis=2, keepdims=True), 3, axis=2)
        gray_rgb_masked = gray_rgb[uv[..., 1], uv[..., 0]] / 255.0
        colors = gray_rgb_masked * (1 - self._blend_lambda) + flow_rgb_filtered * self._blend_lambda
        colors = colors.reshape(-1, 3)

        # if self._interactive and self._visualize_2d_flow:
        #     visualize_flow_2d(flow, rgb_image)
        
        self._all_points.append(points3d[::self._downsample])
        self._all_colors.append(colors.reshape(-1, 3)[::self._downsample])
        self._current_frame = len(self._all_points) - 1

        self._update()

    
    @abstractmethod
    def _update():
        """
        Update the visualizer with new data.
        This method should be implemented in subclasses.
        """
        raise NotImplementedError("This method should be overridden by subclasses.")
    

class Open3DVisualizer(BaseVisualizer):
    def __init__(self, interactive: bool = False):
        super().__init__()

        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.vis.create_window()
        
        self._interactive = interactive
        self._should_advance = not interactive

        if interactive:
            self.vis.register_key_callback(ord(" "), self._advance_visualization)
        opt = self.vis.get_render_option()
        opt.background_color = np.asarray([0.15, 0.15, 0.15])

        self._pcl = o3d.geometry.PointCloud()
        self._next_pcl = o3d.geometry.PointCloud()
        self._geometry_is_set = False
        self._visualize_2d_flow = False

    @property
    def can_capture_screen(self):
        return True
    
    def cleanup(self):
        self.vis.destroy_window()

    def _advance_visualization(self, vis):
        self._should_advance = True
        return False  # Return False to keep the visualizer running

    def _update(self):
        self._pcl.points = o3d.utility.Vector3dVector(self._all_points[self._current_frame])
        self._pcl.colors = o3d.utility.Vector3dVector(self._all_colors[self._current_frame])
        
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

        while not self._should_advance:
            self.vis.poll_events()
            self.vis.update_renderer()
            time.sleep(0.1)

        self._should_advance = not self._interactive  # Reset the flag if not in interactive mode

        
    def _update_visualization_2(self, points3d: np.ndarray, next_points3d: np.ndarray):
        """
        Update the point cloud visualization with new points and colors for 2D flow.
        
        :param points3d: 3D points in camera coordinates.
        :param next_points3d: 3D points in camera coordinates from the next frame.
        """
        self._pcl.points = o3d.utility.Vector3dVector(points3d)
        self._pcl.colors = o3d.utility.Vector3dVector([[1, 0, 0]] * len(points3d))  # Red color for current points

        self._next_pcl.points = o3d.utility.Vector3dVector(next_points3d)
        self._next_pcl.colors = o3d.utility.Vector3dVector([[0, 1, 0]] * len(next_points3d))
        
        if not self._geometry_is_set:
            self.vis.add_geometry(self._pcl)
            self.vis.add_geometry(self._next_pcl)
            ctr = self.vis.get_view_control()
            params = ctr.convert_to_pinhole_camera_parameters()
            params.extrinsic = self._view_extrinsics
            ctr.convert_from_pinhole_camera_parameters(params)

            self._geometry_is_set = True
        else:
            self.vis.update_geometry(self._pcl)
            self.vis.update_geometry(self._next_pcl)
                
        self.vis.poll_events()
        self.vis.update_renderer()

    def capture_screen(self):
        """
        Capture the current screen of the visualizer.
        
        Returns:
            np.ndarray: The captured image as a numpy array.
        """
        img = self.vis.capture_screen_float_buffer(do_render=True)
        return (255 * np.asarray(img)).astype(np.uint8)
    

class VisVisualizer(BaseVisualizer):
    def __init__(self, max_frames: int = 100):
        super().__init__()

        self.server = viser.ViserServer(port=7008)
        self.num_frames = max_frames
        self._add_gui()
        self._blend_lambda = 0.7

        self.server.on_client_connect(self._set_camera)
        self._point_cloud = None

    def cleanup(self):
        """
        Cleanup the visualizer resources.
        This method should be overridden by subclasses if needed.
        """
        self._all_colors = []
        self._all_points = []
        self._current_frame = 0
        if self._point_cloud is not None:
            self._point_cloud.remove()
            self._point_cloud = None      

    def close(self):
        """
        Close the visualizer.
        """
        self.server.stop() 

    def update_view_extrinsics(self, extrinsics: np.ndarray):
        self._view_extrinsics = extrinsics 
        for client in self.server.get_clients():
            self._set_camera(client)

    def _set_camera(self, client: viser.ClientHandle):
        """
        Set the camera extrinsics for the visualizer.
        
        :param extrinsics: Camera extrinsics matrix.
        """
        position = self._view_extrinsics[:3, 3]
        forward_cam = np.array([0, 0, 1, 0])  # +Z axis
        look_dir_world = self._view_extrinsics @ forward_cam
        look_at = look_dir_world[:3] + position

        # Step 3: Extract rotation and convert to quaternion
        rotation_matrix = self._view_extrinsics[:3, :3]
        quat = R.from_matrix(rotation_matrix).as_quat()  # Returns (x, y, z, w)
        wxyz = np.roll(quat, shift=1)  # Convert to (w, x, y, z)

        # Step 4: Set in Viser
        print(f"Previous camera position: {client.camera.position}")
        client.camera.position = position
        client.camera.look_at = look_at
        client.camera.wxyz = wxyz

    def add_new_frame(self, rgb_image: np.ndarray, points3d: np.ndarray, uv: np.ndarray, flow_2d: np.ndarray):
        super().add_new_frame(rgb_image, points3d, uv, flow_2d)
        self._gui_timestep.value = self._current_frame        

    def _add_gui(self):
        # Add playback UI.
        with self.server.gui.add_folder("Playback"):
            self._gui_point_size = self.server.gui.add_slider(
                "Point size",
                min=0.001,
                max=0.02,
                step=1e-3,
                initial_value=0.01,
            )
            self._gui_timestep = self.server.gui.add_slider(
                "Timestep",
                min=0,
                max=self.num_frames - 1,
                step=1,
                initial_value=0,
                disabled=False,
            )
            self._gui_next_frame = self.server.gui.add_button("Next Frame", disabled=False)
            self._gui_prev_frame = self.server.gui.add_button("Prev Frame", disabled=False)
            self._gui_pause = self.server.gui.add_checkbox("Pause", True)

            self._gui_point_size.on_update(self.on_point_size_update)
            self._gui_timestep.on_update(self._on_timestep_update)
            self._gui_next_frame.on_click(self._on_next_frame)
            self._gui_prev_frame.on_click(self._on_prev_frame)        

    def on_point_size_update(self, _):
        self._update()

    def _on_next_frame(self, _):
        new_frame = (self._current_frame + 1) % self.num_frames
        self._gui_timestep.value = new_frame

    def _on_prev_frame(self, _):
        new_frame = (self._current_frame - 1) % self.num_frames
        self._gui_timestep.value = new_frame

    def _on_timestep_update(self, _):
        if self._gui_timestep.value >= len(self._all_points):
            return
        self._current_frame = self._gui_timestep.value
        self._update()

    def _update(self):
        if self._point_cloud is not None:
            self._point_cloud.remove()
        self._point_cloud = self.server.scene.add_point_cloud(
            name=f"/frames/t{self._current_frame}/point_cloud",
            points=self._all_points[self._current_frame],
            colors=self._all_colors[self._current_frame],
            point_size=self._gui_point_size.value,
            point_shape="rounded",
        )
        while self._gui_pause.value:
            asyncio.sleep(0.1)

if __name__ == "__main__":
    vis = VisVisualizer()
    while True:
        time.sleep(1)
