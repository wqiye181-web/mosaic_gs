from dataclasses import dataclass, field
from enum import Enum
import pdb
from typing import List, Optional, Type, Union, Dict

import torch
import torch.nn.functional as F
from torch.nn import Parameter

# metrics
from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from pytorch_msssim import MS_SSIM

try:
    from gsplat.rendering import rasterization
    from gsplat.strategy import DefaultStrategy
except ImportError:
    print("Please install gsplat>=1.0.0")
from pytorch_msssim import SSIM

from nerfstudio.cameras.camera_optimizers import CameraOptimizer
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.scene_box import OrientedBox
from nerfstudio.model_components.lib_bilagrid import BilateralGrid, color_correct
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.model_components.lib_bilagrid import color_correct
from nerfstudio.models.splatfacto import SplatfactoModelConfig, SplatfactoModel, get_viewmat, random_quat_tensor, num_sh_bases, RGB2SH
from nerfstudio.utils.colors import get_color

from gauss_flow.models.gauss_flow import get_polyfourier_fitting_deformation, get_dddm_params


def normalize_depths(depth: torch.Tensor, gt_depth: torch.Tensor):
    min_gt = gt_depth.min()
    max_gt = gt_depth.max()

    # Normalize both predicted depth and ground truth depth
    normalized_pred = (depth - min_gt) / (max_gt - min_gt)
    normalized_gt = (gt_depth - min_gt) / (max_gt - min_gt)

    return normalized_pred, normalized_gt

@dataclass
class CameraRasterize:
    viewmat: torch.Tensor
    K_mat: torch.Tensor
    W: int
    H: int


class OptimizationMode(Enum):
    STATIC = 0
    DYNAMIC = 1
    ALL = 2
    

@dataclass
class GaussFlowModelConfig(SplatfactoModelConfig):
    _target: Type = field(default_factory=lambda: GaussFlowModel)

    # strategy
    stop_split_at: int = 5000
    dynamic_start_step: int = 1000

    sh_degree: int = 0
    output_depth_during_training: bool = True
    depth_lambda: float = 0.5
    add_loss_lambda: float = 0.01


class GaussFlowModel(SplatfactoModel):
    config: GaussFlowModelConfig
    parameter_names = [
        "means", "scales", "quats", "features_dc", "features_rest", "opacities", "mean_deform", 
        "quat_deform", "color_deform", "lambda_s", "lambda_b", "seg_ids"
    ]

    def __init__(
        self,
        *args,
        max_time_t: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self._eps = 0.1 / max_time_t
        self._additional_loss = 0
        self.step = 0

    def _get_init_colors(self, num_points: int) -> tuple[torch.nn.Parameter, torch.nn.Parameter]:
        dim_sh = num_sh_bases(self.config.sh_degree)
        if (
            self.seed_points is not None
            and not self.config.random_init
            # We can have colors without points.
            and self.seed_points[1].shape[0] > 0
        ):
            shs = torch.zeros((self.seed_points[1].shape[0], dim_sh, 3)).float().cuda()
            if self.config.sh_degree > 0:
                shs[:, 0, :3] = RGB2SH(self.seed_points[1] / 255)
                shs[:, 1:, 3:] = 0.0
            else:
                CONSOLE.log("use color only optimization with sigmoid activation")
                shs[:, 0, :3] = torch.logit(self.seed_points[1] / 255, eps=1e-10)
            features_dc = torch.nn.Parameter(shs[:, 0, :])
            features_rest = torch.nn.Parameter(shs[:, 1:, :])
        else:
            features_dc = torch.nn.Parameter(torch.rand(num_points, 3))
            features_rest = torch.nn.Parameter(torch.zeros((num_points, dim_sh - 1, 3)))
        return features_dc, features_rest   
    
    def _get_init_segmentation(self, num_points: int) -> torch.nn.Parameter:
        if self.seed_points is not None and not self.config.random_init:
            seg_ids = torch.nn.Parameter(self.seed_points[2])
        else:
            seg_ids = torch.nn.Parameter(torch.ones(num_points, 1))
        return seg_ids
    
    def _init_advanced_tools(self):
        self.camera_optimizer: CameraOptimizer = self.config.camera_optimizer.setup(
            num_cameras=self.num_train_data, device="cpu"
        )
        self.crop_box: Optional[OrientedBox] = None
        if self.config.background_color == "random":
            self.background_color = torch.tensor(
                [0.1490, 0.1647, 0.2157]
            )  # This color is the same as the default background color in Viser. This would only affect the background color when rendering.
        else:
            self.background_color = get_color(self.config.background_color)
        if self.config.use_bilateral_grid:
            self.bil_grids = BilateralGrid(
                num=self.num_train_data,
                grid_X=self.config.grid_shape[0],
                grid_Y=self.config.grid_shape[1],
                grid_W=self.config.grid_shape[2],
            )

    def _create_strategy(self, scene_scale) -> tuple[DefaultStrategy, dict]:
        strategy = DefaultStrategy(
            prune_opa=self.config.cull_alpha_thresh,
            grow_grad2d=self.config.densify_grad_thresh,
            grow_scale3d=self.config.densify_size_thresh,
            grow_scale2d=self.config.split_screen_size,
            prune_scale3d=self.config.cull_scale_thresh,
            prune_scale2d=self.config.cull_screen_size,
            refine_scale2d_stop_iter=self.config.stop_screen_size_at,
            refine_start_iter=self.config.warmup_length,
            refine_stop_iter=self.config.stop_split_at,
            reset_every=self.config.reset_alpha_every * self.config.refine_every,
            refine_every=self.config.refine_every,
            pause_refine_after_reset=self.num_train_data + self.config.refine_every,
            absgrad=self.config.use_absgrad,
            revised_opacity=False,
            verbose=True,
        )
        strategy_state = strategy.initialize_state(scene_scale=scene_scale)
        return strategy, strategy_state


    def populate_modules(self):
        if self.seed_points is not None and not self.config.random_init:
            means = torch.nn.Parameter(self.seed_points[0])  # (Location, Color)
        else:
            means = torch.nn.Parameter((torch.rand((self.config.num_random, 3)) - 0.5) * self.config.random_scale)
        distances, _ = self.k_nearest_sklearn(means.data, 3)
        distances = torch.from_numpy(distances)
        # find the average of the three nearest neighbors for each point and use that as the scale
        avg_dist = distances.mean(dim=-1, keepdim=True)
        scales = torch.nn.Parameter(torch.log(avg_dist.repeat(1, 3)))
        num_points = means.shape[0]
        quats = torch.nn.Parameter(random_quat_tensor(num_points))
        opacities = torch.nn.Parameter(torch.logit(0.1 * torch.ones(num_points, 1)))

        features_dc, features_rest = self._get_init_colors(num_points)
        segm_ids = self._get_init_segmentation(num_points)

        self._dynamic_mask = torch.ones(num_points, dtype=torch.bool)
        self._dynamic_mask[(segm_ids == 0).flatten()] = False

        self.gauss_params = torch.nn.ParameterDict(
            {
                "means": means,
                "scales": scales,
                "quats": quats,
                "features_dc": features_dc,
                "features_rest": features_rest,
                "opacities": opacities,
            }
        )

        dddm_params = get_dddm_params(self._dynamic_mask.sum().item(), self.config.sh_degree)
        self.gauss_params.update(dddm_params)
        self._init_advanced_tools()

        self.psnr = PeakSignalNoiseRatio(data_range=1.0)
        self.ssim = SSIM(data_range=1.0, size_average=True, channel=3)
        self.lpips = LearnedPerceptualImagePatchSimilarity(normalize=True)
        self.ms_ssim = MS_SSIM(data_range=1.0, size_average=True, channel=3)

        scene_scale = self.scene_box.get_diagonal_length().item()

        # Strategy for GS densification
        self.strategy, self.strategy_state = self._create_strategy(scene_scale)

    def step_post_backward(self, step):
        assert step == self.step

        self.strategy.step_post_backward(
            params=self.gauss_params,
            optimizers=self.optimizers,
            state=self.strategy_state,
            step=self.step,
            info=self.info,
            packed=False,
        )

    def forward(self, ray_bundle: Cameras, batch: Dict) -> Dict[str, Union[torch.Tensor, List]]:
        if self.collider is not None:
            ray_bundle = self.collider(ray_bundle)

        return self.get_outputs(ray_bundle, batch)
    
    def _get_outputs(self, cam_rast: CameraRasterize, render_mode: str, time_t: float, mode: int) -> dict[str, Union[torch.Tensor, list]]:
        if mode == OptimizationMode.STATIC:
            mask = ~self._dynamic_mask
        elif mode == OptimizationMode.DYNAMIC:
            mask = self._dynamic_mask
        else:  # ALL
            mask = torch.ones_like(self._dynamic_mask)
        
        opacities = self.gauss_params["opacities"][mask]
        means = self.gauss_params["means"][mask]
        features_dc = self.gauss_params["features_dc"][mask]
        features_rest = self.gauss_params["features_rest"][mask]
        scales = self.gauss_params["scales"][mask]
        quats = self.gauss_params["quats"][mask]

        colors = torch.cat((features_dc[:, None, :], features_rest), dim=1)
        if self.config.sh_degree > 0:
            sh_degree_to_use = min(self.step // self.config.sh_degree_interval, self.config.sh_degree)
        else:
            colors = torch.sigmoid(colors).squeeze(1)  # [N, 1, 3] -> [N, 3]
            sh_degree_to_use = None

        if mode == OptimizationMode.DYNAMIC or mode == OptimizationMode.ALL:
            mean_diff = self._get_position_flow(time_t)  # [N, 3]
            quat_diff = self._get_rotation_flow(time_t)  # [N, 4]
            color_diff = self._get_color_flow(time_t)

            if mode == OptimizationMode.DYNAMIC:
                means = means + mean_diff
                quats = quats + quat_diff
                colors = colors + color_diff
            else: 
                dynamic_indices = torch.nonzero(self._dynamic_mask, as_tuple=False).to(self.device)
                means = means.scatter_add(dim=0, index=dynamic_indices.expand_as(mean_diff), src=mean_diff)   
                quats = quats.scatter_add(dim=0, index=dynamic_indices.expand_as(quat_diff), src=quat_diff)
                colors = colors.scatter_add(dim=0, index=dynamic_indices, src=color_diff)       

        render, alpha, self.info = rasterization(
            means=means,
            quats=quats,  # rasterization does normalization internally
            scales=torch.exp(scales),
            opacities=torch.sigmoid(opacities).squeeze(-1),
            colors=colors,
            viewmats=cam_rast.viewmat,  # [1, 4, 4]
            Ks=cam_rast.K_mat,  # [1, 3, 3]
            width=cam_rast.W,
            height=cam_rast.H,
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

        return render, alpha                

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

        optimization_mode = OptimizationMode.STATIC if self.step < self.config.dynamic_start_step else OptimizationMode.DYNAMIC
        render, alpha = self._get_outputs(
            cam_rast=CameraRasterize(viewmat=viewmat, K_mat=K, W=W, H=H),
            render_mode=render_mode,
            time_t=time_t,
            optimization_mode=optimization_mode.value,
        )

        # flag_color = self.gauss_params["seg_id"] / max(self.gauss_params["seg_id"].max(), 1)  # normalize to [0, 1]
        # flag_color = flag_color[:, None].squeeze(-1).expand(-1, 3)

        # render_static, _, _ = rasterization(
        #     means=means_crop,
        #     quats=quats_crop,  # rasterization does normalization internally
        #     scales=torch.exp(scales_crop),
        #     opacities=torch.ones(opacities_crop.shape[0], dtype=torch.float32, device=self.device),
        #     colors=flag_color,
        #     viewmats=viewmat,  # [1, 4, 4]
        #     Ks=K,  # [1, 3, 3]
        #     width=W,
        #     height=H,
        #     packed=False,
        #     near_plane=0.01,
        #     far_plane=1e10,
        #     render_mode=render_mode,
        #     sh_degree=sh_degree_to_use,
        #     sparse_grad=False,
        #     absgrad=self.strategy.absgrad,
        #     rasterize_mode=self.config.rasterize_mode,
        # )
        alpha = alpha[:, ...]

        background = self._get_background_color()
        rgb = render[:, ..., :3] + (1 - alpha) * background
        rgb = torch.clamp(rgb, 0.0, 1.0)

        # rgb_static = render_static[:, ..., :3]
        # rgb_static = torch.clamp(rgb_static, 0.0, 1.0)    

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
            # "rgb_static": rgb_static.squeeze(0),
        }  # type: ignore
    
    def get_gaussian_param_groups(self) -> dict[str, list[Parameter]]:
        return {
            name: [param] for name, param in dict(self.gauss_params).items()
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
    
    def _get_position_flow(self, time_t: float):
        return self._get_polyfourier_fitting("mean_deform", time_t)
    
    def _get_rotation_flow(self, time_t: float):
        return self._get_polyfourier_fitting("quat_deform", time_t)
    
    def _get_color_flow(self, time_t: float):
        return self._get_polyfourier_fitting("color_deform", time_t)

    def _get_polyfourier_fitting(self, param_name: str, time_t: float):
        lambda_s = self.gauss_params["lambda_s"]
        lambda_b = self.gauss_params["lambda_b"]
        parameter = self.gauss_params[param_name]

        param_diff = get_polyfourier_fitting_deformation(
            parameter, lambda_s, lambda_b, time_t, self.device
        )

        return param_diff

