from dataclasses import dataclass, field
from enum import Enum
import pdb
from typing import List, Literal, Optional, Type, Union, Dict

from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch.nn import Parameter

# metrics
from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from pytorch_msssim import MS_SSIM
from torchvision.transforms.functional import gaussian_blur

try:
    from gsplat.rendering import rasterization
    from gsplat.strategy import DefaultStrategy
except ImportError:
    print("Please install gsplat>=1.0.0")
from pytorch_msssim import SSIM

from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.cameras.camera_optimizers import CameraOptimizer
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.scene_box import OrientedBox
from nerfstudio.model_components.lib_bilagrid import BilateralGrid, color_correct
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.model_components.lib_bilagrid import color_correct
from nerfstudio.models.splatfacto import SplatfactoModelConfig, SplatfactoModel, get_viewmat, random_quat_tensor, num_sh_bases, RGB2SH
from nerfstudio.utils.colors import get_color
from nerfstudio.model_components.lib_bilagrid import BilateralGrid, color_correct, total_variation_loss

from mosaic_gs.utils.eval_metrics import compute_masked_psnr, compute_ssim, get_compute_lpips
from mosaic_gs.deformation_models.gauss_flow import expand_time_range_to_polyfourier, get_dddm_params, get_polyfourier_fitting_deformation
from mosaic_gs.utils.quaternions import normalize_quat, quaternion_multiply, align_quaternion_signs


def k_nearest_sklearn(x: torch.Tensor, k: int):
    """Return k nearest neighbors, excluding each query point itself."""

    from sklearn.neighbors import NearestNeighbors

    x_np = x.detach().cpu().numpy()
    neighbors = NearestNeighbors(
        n_neighbors=k + 1, algorithm="auto", metric="euclidean"
    ).fit(x_np)
    distances, indices = neighbors.kneighbors(x_np)
    return (
        distances[:, 1:].astype(np.float32),
        indices[:, 1:].astype(np.float32),
    )

@dataclass
class CameraRasterize:
    viewmat: torch.Tensor
    K_mat: torch.Tensor
    W: int
    H: int
    

@dataclass
class GaussFlowModelConfig(SplatfactoModelConfig):
    _target: Type = field(default_factory=lambda: GaussFlowModel)

    sh_degree: int = 0
    resolution_schedule: int = 3000
    stop_split_at: int = 15000
    add_loss_lambda: float = 0.01    

    with_color_deform: bool = True
    num_downscales: int = 1

    poly_degree: int = 3


class GaussFlowModel(SplatfactoModel):
    config: GaussFlowModelConfig

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self._eps = 0.001
        self._additional_loss = 0
        self.lpips_2 = get_compute_lpips()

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
        print(f"Loaded means {len(means)}")
        distances, _ = k_nearest_sklearn(means.data, 3)
        # find the average of the three nearest neighbors for each point and use that as the scale
        avg_dist = distances.mean(dim=-1, keepdim=True)
        scales = torch.nn.Parameter(torch.log(avg_dist.repeat(1, 3)))
        num_points = means.shape[0]
        quats = torch.nn.Parameter(random_quat_tensor(num_points))
        opacities = torch.nn.Parameter(torch.logit(0.1 * torch.ones(num_points, 1)))

        features_dc, features_rest = self._get_init_colors(num_points)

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

        dddm_params = get_dddm_params(num_points, self.config.sh_degree, self.config.with_color_deform)
        self.gauss_params.update(dddm_params)
        self._init_advanced_tools()

        self.psnr = PeakSignalNoiseRatio(data_range=1.0)
        self.ssim = SSIM(data_range=1.0, size_average=True, channel=3)
        self.lpips = LearnedPerceptualImagePatchSimilarity(normalize=True)
        self.ms_ssim = MS_SSIM(data_range=1.0, size_average=True, channel=3)

        self.scene_scale = self.scene_box.get_diagonal_length().item()
        print(f"Scene scale {self.scene_scale}")

        # Strategy for GS densification
        self.strategy, self.strategy_state = self._create_strategy(self.scene_scale)
        self.step = 0
        self.segmentation_probs = None

    def load_state_dict(self, dict, **kwargs):  # type: ignore
        # resize the parameters to match the new number of points
        self.step = 30000
        if "means" in dict:
            # For backwards compatibility, we remap the names of parameters from
            # means->gauss_params.means since old checkpoints have that format
            for p in ["means", "scales", "quats", "features_dc", "features_rest", "opacities"]:
                dict[f"gauss_params.{p}"] = dict[p]
        newp = dict["gauss_params.means"].shape[0]
        for name, param in self.gauss_params.items():
            old_shape = param.shape
            new_shape = (newp,) + old_shape[1:]
            self.gauss_params[name] = torch.nn.Parameter(torch.zeros(new_shape, device=self.device))
        super().load_state_dict(dict, **kwargs)

    def step_cb(self, optimizers: Optimizers, step):
        self.step = step
        self.optimizers = optimizers.optimizers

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

    def get_training_callbacks(
        self, training_callback_attributes: TrainingCallbackAttributes
    ) -> List[TrainingCallback]:
        cbs = []
        cbs.append(
            TrainingCallback(
                [TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                self.step_cb,
                args=[training_callback_attributes.optimizers],
            )
        )
        cbs.append(
            TrainingCallback(
                [TrainingCallbackLocation.AFTER_TRAIN_ITERATION],
                self.step_post_backward,
            )
        )
        return cbs

    def forward(self, ray_bundle: Cameras, batch: Dict) -> Dict[str, Union[torch.Tensor, List]]:
        if self.collider is not None:
            ray_bundle = self.collider(ray_bundle)
        return self.get_outputs(ray_bundle, batch)
    
    def dynamic_means(self, time_t: float) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns the means of the static and dynamic gaussians."""
        mean_diff = self._get_position_flow(time_t)
        return self.gauss_params["means"] + mean_diff, mean_diff
    
    def dynamic_quats(self, time_t: float) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns the quaternions of the static and dynamic gaussians."""
        quat_diff = self._get_rotation_flow(time_t)
        dynamic_quats = self.gauss_params["quats"] + quat_diff
        return dynamic_quats, quat_diff

    def dynamic_colors(self, time_t: float) -> tuple[torch.Tensor, torch.Tensor]:
        colors = torch.cat((self.gauss_params["features_dc"][:, None, :], self.gauss_params["features_rest"]), dim=1)
        colors_diff = self._get_color_flow(time_t)
        if self.config.sh_degree == 0:
            colors = colors.squeeze(1) + colors_diff
            colors = torch.sigmoid(colors)
        else: 
            colors = colors + colors_diff.view(*colors.shape)
        return colors, colors_diff
    
    @property
    def scales(self) -> torch.Tensor:
        """Returns the scales of the static and dynamic gaussians."""
        return self.gauss_params["scales"]
    
    @property
    def colors(self) -> torch.Tensor:
        """Returns the colors of the static and dynamic gaussians."""
        colors = torch.cat((self.gauss_params["features_dc"][:, None, :], self.gauss_params["features_rest"]), dim=1)
        if self.config.sh_degree == 0:
            colors = torch.sigmoid(colors).squeeze(1)
        return colors
    
    @property
    def opacities(self) -> torch.Tensor:
        """Returns the opacities of the static and dynamic gaussians."""
        return self.gauss_params["opacities"]

    @property
    def segmentation_ids(self) -> dict:
        static_seg_ids = torch.zeros(self.gauss_params["means"].shape[0], 1, device=self.device)
        return static_seg_ids
    
    def _get_background_color(self):
        return super()._get_background_color()
    
    def _get_outputs(self, cam_rast: CameraRasterize, render_mode: str, time_t: float) -> dict[str, Union[torch.Tensor, list]]:
        self._additional_loss = 0
        
        means, mean_diff = self.dynamic_means(time_t)  # [N, 3]
        quats, quat_diff = self.dynamic_quats(time_t)  # [N, 4]
        if self.config.with_color_deform:
            colors, colors_diff = self.dynamic_colors(time_t)  # [N, 3] or [N, 9] if SH
        else:
            colors = torch.cat((self.gauss_params["features_dc"][:, None, :], self.gauss_params["features_rest"]), dim=1)
            if self.config.sh_degree == 0:
                colors = torch.sigmoid(colors.squeeze(1))
                
        scales = self.scales  # [N, 3]
        opacities = self.opacities  # [N, 1]

        sh_degree_to_use = self.config.sh_degree if self.config.sh_degree > 0 else None
        eps_time_t = time_t + self._eps if time_t < 1 else time_t - self._eps
        t2_means_diff = self._get_position_flow(eps_time_t)
        t2_quats_diff = self._get_rotation_flow(eps_time_t)   

        self._additional_loss += self.config.add_loss_lambda * (
            F.mse_loss(mean_diff, t2_means_diff, reduction="mean")
            + F.mse_loss(quat_diff, t2_quats_diff, reduction="mean")
        )  
        if self.config.with_color_deform:
            t2_colors_diff = self._get_color_flow(eps_time_t)
            self._additional_loss += self.config.add_loss_lambda * (
                F.mse_loss(colors_diff, t2_colors_diff, reduction="mean")
            )
        # import pdb; pdb.set_trace()
      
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
    
    def _get_downscale_factor(self):
        if self.training:
            return 2 ** max(
                (self.config.num_downscales - self.step // self.config.resolution_schedule),
                0,
            )
        else:
            return 1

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
        # if self.training:
        #     assert camera.shape[0] == 1, "Only one camera at a time"
        #     optimized_camera_to_world = self.camera_optimizer.apply_to_camera(camera)
        # else:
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

        render, alpha = self._get_outputs(
            cam_rast=CameraRasterize(viewmat=viewmat, K_mat=K, W=W, H=H),
            render_mode=render_mode,
            time_t=time_t,
        )

        self.alpha = alpha[:, ...]
        rgb = torch.clamp(render[:, ..., :3], 0.0, 1.0)

        background = self._get_background_color()
        rgb = render[:, ..., :3] + (1 - alpha) * background
        rgb = torch.clamp(rgb, 0.0, 1.0)
        if background.shape[0] == 3 and not self.training:
            background = background.expand(H, W, 3)

        # apply bilateral grid
        if self.config.use_bilateral_grid and self.training:
            if camera.metadata is not None and "cam_idx" in camera.metadata:
                rgb = self._apply_bilateral_grid(rgb, camera.metadata["cam_idx"], H, W)

        if render_mode == "RGB+ED":
            depth_im = render[:, ..., 3:]
            depth_im = torch.where(alpha > 0, depth_im, 0).squeeze(0)
        else:
            depth_im = None
        
        outputs = {
            "rgb": rgb.squeeze(0),  # type: ignore
            "depth": depth_im,  # type: ignore
            "accumulation": alpha.squeeze(0),  # type: ignore
            "background": background,  # type: ignore
        }  # type: ignore

        return outputs
    
    def get_gaussian_param_groups(self) -> dict[str, list[Parameter]]:
        return {
            name: [param] for name, param in dict(**self.gauss_params).items()
        }

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> dict[str, torch.Tensor]:
        """Computes and returns the losses dict.

        Args:
            outputs: the output to compute loss dict to
            batch: ground truth batch corresponding to outputs
            metrics_dict: dictionary of metrics, some of which we can use for loss
        """
        predicted_rgb, gt_rgb = self._get_rgb_for_visible_regions(outputs, batch)
        loss_dict = self._default_loss_dict(gt_rgb, predicted_rgb)
        return loss_dict
    
    def _default_loss_dict(self, gt_img: torch.Tensor, pred_img: torch.Tensor) -> dict[str, torch.Tensor]:
        Ll1 = (torch.abs(gt_img - pred_img)).mean()
        simloss = 1 - self.ssim(gt_img.permute(2, 0, 1)[None, ...], pred_img.permute(2, 0, 1)[None, ...])
        if self.config.use_scale_regularization and self.step % 10 == 0:
            scale_exp = torch.exp(self.scales)
            scale_reg = (
                torch.maximum(
                    scale_exp.amax(dim=-1) / scale_exp.amin(dim=-1),
                    torch.tensor(self.config.max_gauss_ratio),
                )
                - self.config.max_gauss_ratio
            )
            scale_reg = 0.1 * scale_reg.mean()
        else:
            scale_reg = torch.tensor(0.0).to(self.device)

        loss_dict = {
            "main_loss": (1 - self.config.ssim_lambda) * Ll1 + self.config.ssim_lambda * simloss,
            "scale_reg": scale_reg,
        }

        # if self.training:
        #     # Add loss from camera optimizer
        #     self.camera_optimizer.get_loss_dict(loss_dict)
        #     if self.config.use_bilateral_grid:
        #         loss_dict["tv_loss"] = 10 * total_variation_loss(self.bil_grids.grids)

        return loss_dict

    @property
    def num_points(self):
        return self.gauss_params["means"].shape[0]  

    def get_metrics_dict(self, outputs, batch) -> Dict[str, torch.Tensor]:
        """Compute and returns metrics.

        Args:
            outputs: the output to compute loss dict to
            batch: ground truth batch corresponding to outputs
        """
        predicted_rgb, gt_rgb = self._get_rgb_for_visible_regions(outputs, batch)
        metrics_dict = {}

        metrics_dict["psnr"] = self.psnr(predicted_rgb, gt_rgb)
        if self.config.color_corrected_metrics:
            cc_rgb = color_correct(predicted_rgb, gt_rgb)
            metrics_dict["cc_psnr"] = self.psnr(cc_rgb, gt_rgb)

        metrics_dict["gaussian_count"] = self.num_points

        # self.camera_optimizer.get_metrics_dict(metrics_dict)
        return metrics_dict
    
    def get_image_metrics_and_images(
        self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], visible_regions: list[torch.Tensor]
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
        predicted_rgb, gt_rgb = self._get_rgb_for_visible_regions(outputs, batch)
        
        visible_regions = visible_regions[..., None]
        combined_rgb = torch.cat([gt_rgb * visible_regions, predicted_rgb * visible_regions], dim=1)
        l1_error_img = torch.abs(gt_rgb * visible_regions - predicted_rgb * visible_regions).mean(dim=-1)

        predicted_rgb = torch.clip(predicted_rgb, 0.0, 1.0)        
        psnr = compute_masked_psnr(gt_rgb, predicted_rgb, visible_regions)
        ssim = compute_ssim(gt_rgb, predicted_rgb, visible_regions)
        lpips = self.lpips_2(gt_rgb, predicted_rgb, visible_regions)

        # all of these metrics will be logged as scalars
        metrics_dict = {"psnr": float(psnr.item()), 
                        "ssim": float(ssim), 
                        "num_points": float(self.num_points)}  # type: ignore
        metrics_dict["lpips"] = float(lpips)
        # images_dict = {"img": combined_rgb, "l1_error": l1_error_img[..., None], "rendered_img": predicted_rgb}
        images_dict = {"rendered_img": predicted_rgb}

        return metrics_dict, images_dict

    def _get_rgb_for_visible_regions(self, outputs, batch):
        predicted_rgb = outputs["rgb"]
        gt_rgb = self.get_gt_img(batch["image"])

        gt_rgb = self.composite_with_background(gt_rgb, outputs["background"])
        return predicted_rgb, gt_rgb

    def _get_position_flow(self, time_t: float):
        return self._get_polyfourier_fitting("mean_deform", time_t)
    
    def _get_rotation_flow(self, time_t: float):
        return self._get_polyfourier_fitting("quat_deform", time_t)
        
    def _get_color_flow(self, time_t: float):
        return self._get_polyfourier_fitting("color_deform", time_t)

    def _get_polyfourier_fitting(self, param_name: str, time_t: float):
        lambda_s = self.gauss_params["lambda_s"]
        lambda_b = self.gauss_params["lambda_b"]
        # params = self.gauss_params[param_name]
        # fourier_degree = (params.shape[1] - self.config.poly_degree) // 2
        # t_expanded = expand_time_range_to_polyfourier((lambda_s * time_t + lambda_b).squeeze(-1), self.config.poly_degree, fourier_degree)  # [1, num_polyfourier_params]

        # return torch.sum(t_expanded.unsqueeze(-1) * params, dim=1, dtype=torch.float32)  # [1, par_dim]
        parameter = self.gauss_params[param_name]

        param_diff = get_polyfourier_fitting_deformation(parameter, lambda_s, lambda_b, time_t, self.device)

        return param_diff
