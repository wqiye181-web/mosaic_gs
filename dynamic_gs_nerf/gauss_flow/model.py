from dataclasses import dataclass, field
from typing import List, Optional, Type, Union, Dict

import torch
import torch.nn.functional as F
from torch.nn import Parameter
from pytorch_msssim import MS_SSIM

try:
    from gsplat.rendering import rasterization
except ImportError:
    print("Please install gsplat>=1.0.0")

from nerfstudio.cameras.cameras import Cameras
from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.model_components.lib_bilagrid import color_correct
from nerfstudio.models.splatfacto import SplatfactoModelConfig, SplatfactoModel, get_viewmat

from gauss_flow.models.gauss_flow import get_polyfourier_fitting_deformation, get_dddm_params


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

    # strategy
    stop_split_at: int = 5000

    sh_degree: int = 0
    output_depth_during_training: bool = True
    depth_lambda: float = 0.5
    add_loss_lambda: float = 0.01


class GaussFlowModel(SplatfactoModel):
    config: GaussFlowModelConfig
    parameter_names = [
        "means", "scales", "quats", "features_dc", "features_rest", "opacities", "mean_deform", 
        "quat_deform", "color_deform", "lambda_s", "lambda_b", "flag"
    ]

    def __init__(
        self,
        *args,
        max_time_t: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self._eps = 0.1 / max_time_t
        dddm_params = get_dddm_params(self.num_points, self.config.sh_degree)
        self.gauss_params.update(dddm_params)
        if len(self.seed_points) > 2:
            self.gauss_params["flag"] = torch.nn.Parameter(self.seed_points[2])
        else:
            self.gauss_params["flag"] = torch.nn.Parameter(torch.ones(self.num_points, 1))
        
        scene_scale = self.scene_box.get_diagonal_length().item()
        CONSOLE.print(f"Scene scale {scene_scale}")
        self.strategy_state = self.strategy.initialize_state(scene_scale)

        self.ms_ssim = MS_SSIM(data_range=1.0, size_average=True, channel=3)
        self._additional_loss = 0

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

        eps_time_t = time_t + self._eps if time_t < 1 else time_t - self._eps
        t2_means_diff = self._get_position_flow(eps_time_t)
        t2_quats_diff = self._get_rotation_flow(eps_time_t)     
        t2_color_diff = self._get_color_flow(eps_time_t)
        self._additional_loss = F.mse_loss(means_diff, t2_means_diff) + F.mse_loss(quats_diff, t2_quats_diff) + F.mse_loss(colors_diff, t2_color_diff)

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
        )

        flag_color = torch.ones(*colors_crop.shape, dtype=torch.float32, device=self.device)
        flag_color[(self.gauss_params["flag"] == 1).flatten()] = torch.tensor([1., 0., 0.], device=self.device)

        render_static, _, _ = rasterization(
            means=means_crop + means_diff,
            quats=quats_crop + quats_diff,  # rasterization does normalization internally
            scales=torch.exp(scales_crop),
            opacities=torch.ones(opacities_crop.shape[0], dtype=torch.float32, device=self.device),
            colors=flag_color,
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
        )
        if self.training:
            self.strategy.step_pre_backward(
                self.gauss_params, self.optimizers, self.strategy_state, self.step, self.info
            )
        alpha = alpha[:, ...]

        background = self._get_background_color()
        rgb = render[:, ..., :3] + (1 - alpha) * background
        rgb = torch.clamp(rgb, 0.0, 1.0)

        rgb_static = render_static[:, ..., :3]
        rgb_static = torch.clamp(rgb_static, 0.0, 1.0)    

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
            "rgb_static": rgb_static.squeeze(0),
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

        loss_dict["additional_loss"] = self.config.add_loss_lambda * self._additional_loss 
        return loss_dict
    
    def get_image_metrics_and_images(
        self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]
    ) -> tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        """Writes the test image outputs.

        Args:
            image_idx: Index of the image.
            step: Current step.
            batch: Batch of data.
            outputs: Outputs of the model.

        Returns:
            A dictionary of metrics.
        """
        gt_rgb = self.composite_with_background(self.get_gt_img(batch["image"]), outputs["background"])
        predicted_rgb = outputs["rgb"]
        cc_rgb = None

        combined_rgb = torch.cat([gt_rgb, predicted_rgb], dim=1)

        if self.config.color_corrected_metrics:
            cc_rgb = color_correct(predicted_rgb, gt_rgb)
            cc_rgb = torch.moveaxis(cc_rgb, -1, 0)[None, ...]

        # Switch images from [H, W, C] to [1, C, H, W] for metrics computations
        gt_rgb = torch.moveaxis(gt_rgb, -1, 0)[None, ...]
        predicted_rgb = torch.moveaxis(predicted_rgb, -1, 0)[None, ...]

        psnr = self.psnr(gt_rgb, predicted_rgb)
        ssim = self.ssim(gt_rgb, predicted_rgb)
        ms_ssim = self.ms_ssim(gt_rgb, predicted_rgb)
        lpips = self.lpips(gt_rgb, predicted_rgb)

        # all of these metrics will be logged as scalars
        metrics_dict = {"psnr": float(psnr.item()), "ssim": float(ssim), "ms-ssim": float(ms_ssim), "num_points": float(self.num_points)}  # type: ignore
        metrics_dict["lpips"] = float(lpips)

        if self.config.color_corrected_metrics:
            assert cc_rgb is not None
            cc_psnr = self.psnr(gt_rgb, cc_rgb)
            cc_ssim = self.ssim(gt_rgb, cc_rgb)
            cc_lpips = self.lpips(gt_rgb, cc_rgb)
            metrics_dict["cc_psnr"] = float(cc_psnr.item())
            metrics_dict["cc_ssim"] = float(cc_ssim)
            metrics_dict["cc_lpips"] = float(cc_lpips)

        images_dict = {"img": combined_rgb}

        return metrics_dict, images_dict
    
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
