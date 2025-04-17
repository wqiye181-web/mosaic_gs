import time
import os
import traceback
import viser
import nerfview
from nerfview.viewer import CameraState
from nerfview._renderer import Renderer, RenderTask, InterruptRenderException, set_trace_context

import numpy as np
from typing import Callable, Union
from jaxtyping import UInt8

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
        ], mode: str = "rendering"):
        self.server = viser.ViserServer(host="0.0.0.0", port=port, verbose=False)
        super().__init__(server=self.server, render_fn=render_fn, mode=mode)
        self._renderers: dict[int, TimeViewerRenderer] = {}

    def _define_guis(self):
        super()._define_guis()
        self.time_slider = self.server.gui.add_slider(
            "Time", min=0.0, max=1.0, step=0.01, initial_value=0.0
        )
        self.time_slider.on_update(self.rerender)

    def _connect_client(self, client: viser.ClientHandle):
        client_id = client.client_id
        self._renderers[client_id] = TimeViewerRenderer(
            viewer=self, client=client, lock=self.lock
        )
        self._renderers[client_id].start()

        @client.camera.on_update
        def _(_: viser.CameraHandle):
            self._last_move_time = time.time()
            with self.server.atomic():
                camera_state = self.get_camera_state(client)
                self._renderers[client_id].submit(RenderTask("move", camera_state))
