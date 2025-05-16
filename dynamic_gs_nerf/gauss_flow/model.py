from dataclasses import dataclass, field
from typing import List, Optional, Type, Union, Dict
import numpy as np
import torch
from torch.nn import Parameter
from gauss_flow.utils import get_polyfourier_fitting_deformation, get_dddm_params

try:
    from gsplat.strategy import DefaultStrategy
    from gsplat.rendering import rasterization
except ImportError:
    print("Please install gsplat>=1.0.0")

from nerfstudio.model_components.lib_bilagrid import total_variation_loss
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.utils.rich_utils import CONSOLE

from nerfstudio.models.splatfacto import SplatfactoModelConfig, SplatfactoModel, get_viewmat

from gauss_flow.utils import map_depth_to_world, map_world_to_uv

from pathlib import Path
import cv2


def normalize_depths(depth: torch.Tensor, gt_depth: torch.Tensor):
    min_gt = gt_depth.min()
    max_gt = gt_depth.max()

    # Normalize both predicted depth and ground truth depth
    normalized_pred = (depth - min_gt) / (max_gt - min_gt)
    normalized_gt = (gt_depth - min_gt) / (max_gt - min_gt)

    return normalized_pred, normalized_gt

@dataclass
class GaussFlowModelConfig(SplatfactoModelConfig):
    _target: Type = field(default_factory=lambda: GaussFlowModel)

    sh_degree: int = 0
    output_depth_during_training: bool = True
    depth_lambda: float = 0.2


class GaussFlowModel(SplatfactoModel):
    config: GaussFlowModelConfig
    parameter_names = [
        "means", "scales", "quats", "features_dc", "features_rest", "opacities", "mean_deform", 
        "quat_deform", "color_deform", "lambda_s", "lambda_b", "flag"
    ]

    def populate_modules(self) -> None:
        super().populate_modules()

        self.gauss_params.update(get_dddm_params(self.num_points, self.config.sh_degree))
        scene_scale = self.scene_box.get_diagonal_length().item()
        CONSOLE.print(f"Scene scale {scene_scale}")
        self.strategy_state = self.strategy.initialize_state(scene_scale)

        self._camera_time_pairs: list[tuple[int, float]] = []
        self._prev_camera_id: int = -1
        self._prev_camera, self._prev_batch = None, None

    def forward(self, ray_bundle: Cameras, batch: Dict) -> Dict[str, Union[torch.Tensor, List]]:
        if self.collider is not None:
            ray_bundle = self.collider(ray_bundle)

        return self.get_outputs(ray_bundle, batch)

    def get_outputs(self, camera: Cameras, batch: Optional[Dict] = None) -> dict[str, Union[torch.Tensor, list]]:
        """Takes in a camera and returns a dictionary of outputs.

        Args:
            camera: The camera(s) for which output images are rendered. It should have
            all the needed information to compute the outputs.

        Returns:
            Outputs of model. (ie. rendered colors)
        """
        if not isinstance(camera, Cameras):
            print("Called get_outputs with not a camera")
            return {}

        time_t = camera.times[0].item()
        if self.training and batch is not None:
            cam_id = camera.metadata["camera_ids"][0].item()

            self.test_dir = Path("/cluster/home/smorkva/workspace/test")
            self.test_dir.mkdir(exist_ok=True)
            if (cam_id, time_t) not in self._camera_time_pairs:
                if cam_id == self._prev_camera_id:
                    self._extract_moving_parts(camera, batch, cam_id, time_t)
                
                self._prev_camera_id = cam_id
                self._prev_camera, self._prev_batch = camera, batch
                self._camera_time_pairs.append((cam_id, time_t))

        if self.training:
            assert camera.shape[0] == 1, "Only one camera at a time"
            optimized_camera_to_world = self.camera_optimizer.apply_to_camera(camera)
        else:
            optimized_camera_to_world = camera.camera_to_worlds

        # cropping
        if self.crop_box is not None and not self.training:
            crop_ids = self.crop_box.within(self.means).squeeze()
            if crop_ids.sum() == 0:
                return self.get_empty_outputs(
                    int(camera.width.item()), int(camera.height.item()), self.background_color
                )
        else:
            crop_ids = None

        if crop_ids is not None:
            opacities_crop = self.opacities[crop_ids]
            means_crop = self.means[crop_ids]
            features_dc_crop = self.features_dc[crop_ids]
            features_rest_crop = self.features_rest[crop_ids]
            scales_crop = self.scales[crop_ids]
            quats_crop = self.quats[crop_ids]
        else:
            opacities_crop = self.opacities
            means_crop = self.means
            features_dc_crop = self.features_dc
            features_rest_crop = self.features_rest
            scales_crop = self.scales
            quats_crop = self.quats

        colors_crop = torch.cat((features_dc_crop[:, None, :], features_rest_crop), dim=1)

        camera_scale_fac = self._get_downscale_factor()
        camera.rescale_output_resolution(1 / camera_scale_fac)
        viewmat = get_viewmat(optimized_camera_to_world)
        K = camera.get_intrinsics_matrices().cuda()
        W, H = int(camera.width.item()), int(camera.height.item())
        self.last_size = (H, W)
        camera.rescale_output_resolution(camera_scale_fac)  # type: ignore

        # apply the compensation of screen space blurring to gaussians
        if self.config.rasterize_mode not in ["antialiased", "classic"]:
            raise ValueError("Unknown rasterize_mode: %s", self.config.rasterize_mode)

        if self.config.output_depth_during_training or not self.training:
            render_mode = "RGB+ED"
        else:
            render_mode = "RGB"

        if self.config.sh_degree > 0:
            sh_degree_to_use = min(self.step // self.config.sh_degree_interval, self.config.sh_degree)
        else:
            colors_crop = torch.sigmoid(colors_crop).squeeze(1)  # [N, 1, 3] -> [N, 3]
            sh_degree_to_use = None

        # DDDM
        means_diff = self._get_position_flow(time_t, crop_ids)  # [N, 3]
        quats_diff = self._get_rotation_flow(time_t, crop_ids)  # [N, 4]
        colors_diff = self._get_color_flow(time_t, crop_ids)  # [N, K, 3]

        render, alpha, self.info = rasterization(
            means=means_crop + means_diff,
            quats=quats_crop + quats_diff,  # rasterization does normalization internally
            scales=torch.exp(scales_crop),
            opacities=torch.sigmoid(opacities_crop).squeeze(-1),
            colors=colors_crop + colors_diff.view(*colors_crop.shape),
            viewmats=viewmat,  # [1, 4, 4]
            Ks=K,  # [1, 3, 3]
            width=W,
            height=H,
            packed=False,
            near_plane=0.01,
            far_plane=1e10,
            render_mode=render_mode,
            sh_degree=sh_degree_to_use,
            sparse_grad=False,
            absgrad=self.strategy.absgrad,
            rasterize_mode=self.config.rasterize_mode,
            # set some threshold to disregrad small gaussians for faster rendering.
            # radius_clip=3.0,
        )
        if self.training:
            self.strategy.step_pre_backward(
                self.gauss_params, self.optimizers, self.strategy_state, self.step, self.info
            )
        alpha = alpha[:, ...]

        background = self._get_background_color()
        rgb = render[:, ..., :3] + (1 - alpha) * background
        rgb = torch.clamp(rgb, 0.0, 1.0)

        # apply bilateral grid
        if self.config.use_bilateral_grid and self.training:
            if camera.metadata is not None and "cam_idx" in camera.metadata:
                rgb = self._apply_bilateral_grid(rgb, camera.metadata["cam_idx"], H, W)

        if render_mode == "RGB+ED":
            depth_im = render[:, ..., 3:4]
            depth_im = torch.where(alpha > 0, depth_im, depth_im.detach().max()).squeeze(0)
        else:
            depth_im = None

        if background.shape[0] == 3 and not self.training:
            background = background.expand(H, W, 3)

        return {
            "rgb": rgb.squeeze(0),  # type: ignore
            "depth": depth_im,  # type: ignore
            "accumulation": alpha.squeeze(0),  # type: ignore
            "background": background,  # type: ignore
        }  # type: ignore
    
    def get_gaussian_param_groups(self) -> dict[str, list[Parameter]]:
        return {
            name: [self.gauss_params[name]] for name in self.parameter_names
        }

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> dict[str, torch.Tensor]:
        """Computes and returns the losses dict.

        Args:
            outputs: the output to compute loss dict to
            batch: ground truth batch corresponding to outputs
            metrics_dict: dictionary of metrics, some of which we can use for loss
        """
        loss_dict = super().get_loss_dict(outputs, batch, metrics_dict)        
        if self.config.output_depth_during_training and batch.get("depth_image") is not None:
            gt_depth = self.get_gt_img(batch["depth_image"])
            pred_depth, gt_depth = normalize_depths(outputs["depth"], gt_depth)
            loss_dict["depth_loss"] = self.config.depth_lambda * torch.abs(gt_depth - pred_depth).mean()
        return loss_dict
    
    def _get_position_flow(self, time_t: float, crop_ids=None):
        return self._get_polyfourier_fitting("mean_deform", time_t, crop_ids)
    
    def _get_rotation_flow(self, time_t: float, crop_ids=None):
        return self._get_polyfourier_fitting("quat_deform", time_t, crop_ids)
    
    def _get_color_flow(self, time_t: float, crop_ids=None):
        return self._get_polyfourier_fitting("color_deform", time_t, crop_ids)

    def _get_polyfourier_fitting(self, param_name: str, time_t: float, crop_ids=None):
        if crop_ids is not None:
            lambda_s = self.gauss_params["lambda_s"][crop_ids]
            lambda_b = self.gauss_params["lambda_b"][crop_ids]
            parameter = self.gauss_params[param_name][crop_ids]
        else:
            lambda_s = self.gauss_params["lambda_s"]
            lambda_b = self.gauss_params["lambda_b"]
            parameter = self.gauss_params[param_name]
        return self.gauss_params["flag"] * get_polyfourier_fitting_deformation(
            parameter, lambda_s, lambda_b, time_t, self.device
        )
    
    def _extract_moving_parts(self, camera: Cameras, batch: Dict, cam_id, time_t):
        rgb_img, depth = batch["image"].to(self.device), batch["depth_image"].to(self.device)

        cam2world = camera.camera_to_worlds[0]
        K = camera.get_intrinsics_matrices().cuda()[0]
        prev_cam2world, prev_K = self._prev_camera.camera_to_worlds[0], self._prev_camera.get_intrinsics_matrices().cuda()[0]

        # cam2world[0:3, 1:3] *= -1
        # prev_cam2world[0:3, 1:3] *= -1
        target_w, target_h = int(self._prev_camera.width.item()), int(self._prev_camera.height.item())

        points3d = map_depth_to_world(depth, cam2world, K)
        uv_map, mask = map_world_to_uv(points3d, prev_cam2world, prev_K)
        mask2 = (uv_map[:, 0] >= 0) & (uv_map[:, 0] < target_w) & (uv_map[:, 1] >= 0) & (uv_map[:, 1] < target_h)  
        uv_map = uv_map[mask2]
        points3d = points3d[mask][mask2]
        rgb_values = rgb_img.reshape((-1, 3))[mask][mask2]

        mapped_rgb = torch.zeros(target_h, target_w, 3, dtype=torch.float32, device=self.device)
        mapped_rgb[uv_map[:, 1], uv_map[:, 0], :] = rgb_values
        prev_rgb = self._prev_batch["image"].to(self.device)

        diff = cv2.absdiff(mapped_rgb.cpu().numpy() * 255, prev_rgb.cpu().numpy() * 255).astype(np.uint8)
        gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
        _, thresh = cv2.threshold(gray, 2, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5,5), np.uint8)
        thresh = cv2.dilate(thresh, kernel, iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bounding_boxes = [cv2.boundingRect(c) for c in contours]

        points3d[:, 1:3] *= -1
        for (x, y, w, h) in bounding_boxes:
            target1, target2 = torch.tensor([x, y], device=self.device), torch.tensor([x + w, y + h], device=self.device)
            target_id1, target_id2 = torch.nonzero((uv_map == target1).all(dim=1), as_tuple=True)[0], torch.nonzero((uv_map == target2).all(dim=1), as_tuple=True)[0]

            if len(target_id1) == 0 or len(target_id2) == 0:
                continue

            point3d_1, point3d_2 = points3d[target_id1.item()], points3d[target_id2.item()]

            center = (point3d_1 + point3d_2) / 2
            max_distance = torch.norm(point3d_1 - center).item() * 5
            # bbox_min, bbox_max = torch.minimum(point3d_1, point3d_2), torch.maximum(point3d_1, point3d_2)

            # print(f"BBBOX {bbox_min}; {bbox_max}")
            # print(f"Means min {self.means.min(dim=0)} max {self.means.max(dim=0)}")

            mask = torch.norm(self.means - center, dim=1) <= max_distance
            indices = torch.nonzero(mask, as_tuple=True)[0]
            print(f"Center {center}; max distance {max_distance}")
            print(f"Means {self.means}")
            with torch.no_grad():
                self.gauss_params["flag"][indices] = torch.ones(len(indices), 1, device=self.gauss_params["flag"].device)

        cv2.imwrite(self.test_dir / f"cam_{cam_id}_{time_t:.2f}.jpg", (mapped_rgb * 255).cpu().numpy())
        cv2.imwrite(self.test_dir / f"prev_cam_{cam_id}_{time_t:.2f}.jpg", (prev_rgb * 255).cpu().numpy())
        

