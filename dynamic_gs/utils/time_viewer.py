import time
import os
import traceback
import viser
import nerfview
from nerfview.viewer import CameraState
from nerfview._renderer import Renderer, RenderTask, InterruptRenderException, set_trace_context
from viser._viser import _CameraHandleState

import numpy as np
from typing import Callable, Union
from jaxtyping import UInt8
from scipy.spatial.transform import Rotation as R


# Dirty hacks, importing from private modules
class TimeViewerRenderer(Renderer):
    def run(self):
        while self.running:
            while not self.is_prepared_fn():
                time.sleep(0.1)
            if not self._render_event.wait(0.2):
                self.submit(
                    RenderTask("static", self.viewer.get_camera_state(self.client))
                )
            self._render_event.clear()
            task = self._task
            assert task is not None
            #  print(self._state, task.action, self.transitions[self._state][task.action])
            if self._state == "high" and task.action == "static":
                continue
            self._state = self.transitions[self._state][task.action]
            assert task.camera_state is not None
            try:
                with self.lock, set_trace_context(self._may_interrupt_trace):
                    tic = time.time()
                    W, H = img_wh = self._get_img_wh(task.camera_state.aspect)
                    rendered = self.viewer.render_fn(task.camera_state, img_wh, self.viewer.time_slider.value)
                    if isinstance(rendered, tuple):
                        img, depth = rendered
                    else:
                        img, depth = rendered, None
                    self.viewer.state.num_view_rays_per_sec = (W * H) / (
                        time.time() - tic
                    )
            except InterruptRenderException:
                continue
            except Exception:
                traceback.print_exc()
                os._exit(1)
            self.client.scene.set_background_image(
                img,
                format="jpeg",
                jpeg_quality=70 if task.action in ["static", "update"] else 40,
                depth=depth,
            )

class TimeViewer(nerfview.Viewer):
    def __init__(self, port: int, render_fn: Callable[
            [CameraState, tuple[int, int]],
            Union[
                UInt8[np.ndarray, "H W 3"],
                tuple[int, int],
                int,
            ],
        ], mode: str = "rendering", movement_speed = 10.0, cameras: list[tuple[np.ndarray, np.ndarray]] = []):
        self.server = viser.ViserServer(host="0.0.0.0", port=port, verbose=False)
        width, height = 640, 480
        for cam_num, (cam_K, cam2world) in enumerate(cameras):
            # fx, fy, cx, cy = cam_K[0, 0], cam_K[1, 1], cam_K[0, 2], cam_K[1, 2]
            # viewmat = cam2world.inverse()
            rotation_matrix = cam2world[:3, :3]
            quat_xyzw = R.from_matrix(rotation_matrix).as_quat()
            quat_wxyz = (quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2])

            self.server.scene.add_camera_frustum(
                name=f"Camera {cam_num}",
                fov=2 * np.arctan2(height / 2, cam_K[1, 1]) * 180 / np.pi,
                aspect=width / height,
                scale=0.1,
                position=cam2world[:3, 3],
                wxyz=quat_wxyz,
                color=[255, 255, 255]
            )

        super().__init__(server=self.server, render_fn=render_fn, mode=mode)
        self._renderers: dict[int, TimeViewerRenderer] = {}
        self._movement_speed = movement_speed
        self._cameras = cameras
        self._camera_num = 0

    def _switch_camera(self, arg):
        K, cam2world = self._cameras[self._camera_num]
        self._camera_num = (self._camera_num + 1) % len(self._cameras)

        position = cam2world[:3, 3]
        rotation_matrix = cam2world[:3, :3]
        quaternion = R.from_matrix(rotation_matrix).as_quat()  # xyzw
        wxyz = np.roll(quaternion, 1)  # COLMAP / Nerfstudio expects wxyz order
        forward = cam2world[:3, 2]  # Z axis points *into* the scene
        look_at = position + forward * 1.0  # 1 meter forward
        up_direction = cam2world[:3, 1]

        fx = K[0, 0]  # focal length in x
        image_width = 2048

        fov = 2 * np.arctan(image_width / (2 * fx)) * (180 / np.pi)
        for client in self.server.get_clients().values():
            state = _CameraHandleState(
                client=client,
                wxyz=wxyz,
                position=position,
                fov=fov,
                aspect=2,
                near=0.01,
                far=1000.0,
                look_at=look_at,
                up_direction=up_direction,
                update_timestamp=time.time(),
                camera_cb=client.camera._state.camera_cb
            )
            client.camera._state = state
        self.rerender(arg)

    def _define_guis(self):
        super()._define_guis()
        self.time_slider = self.server.gui.add_slider(
            "Time", min=0.0, max=1.0, step=0.01, initial_value=0.0
        )
        self.time_slider.on_update(self.rerender)
        self.switch_camera_button = self.server.gui.add_button(
            "Switch camera"
        )
        # self.switch_camera_button.on_click(self._switch_camera)

    def _connect_client(self, client: viser.ClientHandle):
        client_id = client.client_id
        self._renderers[client_id] = TimeViewerRenderer(
            viewer=self, client=client, lock=self.lock
        )
        self._renderers[client_id].start()

        @client.camera.on_update
        def _(_: viser.CameraHandle):
            self._last_move_time = time.time()
            # client.camera._state.position *= self._movement_speed
            with self.server.atomic():
                camera_state: CameraState = self.get_camera_state(client)
                self._renderers[client_id].submit(RenderTask("move", camera_state))

