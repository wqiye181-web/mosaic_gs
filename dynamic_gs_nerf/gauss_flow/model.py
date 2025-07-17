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
    from gauss_flow.custom_strategy import CustomStrategy
except ImportError:
    print("Please install gsplat>=1.0.0")
from pytorch_msssim import SSIM
import faiss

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

from gauss_flow.models.gauss_flow import get_polyfourier_fitting_deformation, get_dddm_params
from gauss_flow.utils.quaternions import normalize_quat, quaternion_multiply, align_quaternion_signs


def normalize_depths(depth: torch.Tensor, gt_depth: torch.Tensor):
    # Normalize both predicted depth and ground truth depth
    normalized_pred = depth / depth.max()
    normalized_gt = gt_depth / gt_depth.max()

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
    DEFAULT = 3
    

@dataclass
class StrategyConfig:
    warmup_length: int = 500
    refine_every: int = 100
    resolution_schedule: int = 2000
    stop_split_at: int = 5_000
    max_num_iterations: int = 30_000


@dataclass
class GaussFlowModelConfig(SplatfactoModelConfig):
    _target: Type = field(default_factory=lambda: GaussFlowModel)

    background_color: Literal["random", "black", "white"] = "random"
    use_scale_regularization: bool = True

    static_strategy_config: StrategyConfig = field(default_factory=lambda: StrategyConfig(
        warmup_length=100,
        resolution_schedule=200,
        stop_split_at=800,
        max_num_iterations=1000
    ))
    dynamic_strategy_config: StrategyConfig = field(default_factory=StrategyConfig)

    sh_degree: int = 0
    output_depth_during_training: bool = True
    depth_lambda: float = 0.5
    add_loss_lambda: float = 0.1
    segm_loss_lambda: float = 0.1
    instance_loss_lambda: float = 10.0

    is_default: bool = True

    debug: bool = False


class GaussFlowModel(SplatfactoModel):
    config: GaussFlowModelConfig

    def __init__(
        self,
        *args,
        max_time_t: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self._eps = 0.1 / max_time_t
        self._additional_loss = 0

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

    def _create_strategy(self, scene_scale, strategy_config: StrategyConfig) -> tuple[CustomStrategy, dict]:
        strategy = CustomStrategy(
            prune_opa=self.config.cull_alpha_thresh,
            grow_grad2d=self.config.densify_grad_thresh,
            grow_scale3d=self.config.densify_size_thresh,
            grow_scale2d=self.config.split_screen_size,
            prune_scale3d=self.config.cull_scale_thresh,
            prune_scale2d=self.config.cull_screen_size,
            refine_scale2d_stop_iter=self.config.stop_screen_size_at,
            refine_start_iter=strategy_config.warmup_length,
            refine_stop_iter=strategy_config.stop_split_at,
            reset_every=self.config.reset_alpha_every * strategy_config.refine_every,
            refine_every=strategy_config.refine_every,
            pause_refine_after_reset=self.num_train_data + strategy_config.refine_every,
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
        seg_ids = self._get_init_segmentation(num_points)
        self._num_seg_classes = int(seg_ids.max().item()) + 1
        self._seg_colormap = plt.get_cmap('tab20')

        dynamic_mask = (seg_ids != 0).flatten()

        self.gauss_params = torch.nn.ParameterDict(
            {
                "means": means[~dynamic_mask],
                "scales": scales[~dynamic_mask],
                "quats": quats[~dynamic_mask],
                "features_dc": features_dc[~dynamic_mask],
                "features_rest": features_rest[~dynamic_mask],
                "opacities": opacities[~dynamic_mask],
            }
        )

        # TODO: only store dynamic parameters for dynamic gaussians
        dddm_params = get_dddm_params(dynamic_mask.sum().item(), self.config.sh_degree)
        self.dynamic_params = torch.nn.ParameterDict(
            {
                "d_means": means[dynamic_mask],
                "d_scales": scales[dynamic_mask],
                "d_quats": quats[dynamic_mask],
                "d_features_dc": features_dc[dynamic_mask],
                "d_features_rest": features_rest[dynamic_mask],
                "d_opacities": opacities[dynamic_mask],
                "seg_ids": seg_ids[dynamic_mask],
            }
        )
        self.dynamic_params.update(dddm_params)
        self._init_advanced_tools()

        self.psnr = PeakSignalNoiseRatio(data_range=1.0)
        self.ssim = SSIM(data_range=1.0, size_average=True, channel=3)
        self.lpips = LearnedPerceptualImagePatchSimilarity(normalize=True)
        self.ms_ssim = MS_SSIM(data_range=1.0, size_average=True, channel=3)

        self.scene_scale = self.scene_box.get_diagonal_length().item()

        # Strategy for GS densification
        self.strategy, self.strategy_state = self._create_strategy(self.scene_scale, self.config.static_strategy_config)
        self.dynamic_strategy, self.dynamic_strategy_state = self._create_strategy(self.scene_scale, self.config.dynamic_strategy_config)
        self.static_step = 0
        self.dynamic_step = 0
        self.segmentation_probs = None
    
    @property
    def optimization_mode(self) -> OptimizationMode:
        """Returns the current optimization mode based on the step."""
        if self.static_step < self.config.static_strategy_config.max_num_iterations:           
            return OptimizationMode.STATIC
        return OptimizationMode.DYNAMIC if self.training else OptimizationMode.ALL
        # return OptimizationMode.ALL

    def step_cb(self, optimizers: Optimizers, step):
        if self.optimization_mode != OptimizationMode.STATIC:
            self.dynamic_step = step - self.static_step
            self.step = step
        else:
            self.static_step = step
            self.step = step
        self.optimizers = optimizers.optimizers

    def step_post_backward(self, step):
        assert step == (self.static_step + self.dynamic_step)

        if self.optimization_mode == OptimizationMode.STATIC:
            mask = torch.ones(self.gauss_params["means"].shape[0], dtype=torch.bool, device=self.device)
            self.strategy.step_post_backward(
                params=self.gauss_params,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=self.static_step,
                info=self.info,
                mask=mask,
                packed=False,
            )
        else:
            if self.optimization_mode == OptimizationMode.ALL:
                num_static_points = self.gauss_params["means"].shape[0]
                num_dynamic_points = self.dynamic_params["d_means"].shape[0]
                mask = torch.ones(num_static_points + num_dynamic_points, dtype=torch.bool, device=self.device)
                mask[:num_static_points] = False  # only dynamic points are updated
            else:
                mask = torch.ones(self.dynamic_params["d_means"].shape[0], dtype=torch.bool, device=self.device)
            self.dynamic_strategy.step_post_backward(
                params=self.dynamic_params,
                optimizers=self.optimizers,
                state=self.dynamic_strategy_state,
                step=self.dynamic_step,
                info=self.info,
                mask=mask,
                packed=False,
                suffix="d_",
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

        if self.optimization_mode != OptimizationMode.STATIC:
            for param in self.gauss_params.values():
                if isinstance(param, Parameter):
                    param.requires_grad = False
        return self.get_outputs(ray_bundle, batch)
    
    def dynamic_means(self, time_t: float) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns the means of the static and dynamic gaussians."""
        if self.optimization_mode == OptimizationMode.STATIC:
            return self.gauss_params["means"], None
        mean_diff = self._get_position_flow(time_t)
        if self.optimization_mode == OptimizationMode.DYNAMIC:
            return self.dynamic_params["d_means"] + mean_diff, mean_diff

        return torch.cat((self.gauss_params["means"], self.dynamic_params["d_means"] + mean_diff), dim=0), mean_diff
    
    def dynamic_quats(self, time_t: float) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns the quaternions of the static and dynamic gaussians."""
        if self.optimization_mode == OptimizationMode.STATIC:
            return self.gauss_params["quats"], None
        quat_diff = self._get_rotation_flow(time_t)
        dynamic_quats = quaternion_multiply(self.dynamic_params["d_quats"], quat_diff)
        if self.optimization_mode == OptimizationMode.DYNAMIC:
            return dynamic_quats, quat_diff

        return torch.cat((self.gauss_params["quats"], dynamic_quats), dim=0), quat_diff
    
    @property
    def scales(self) -> torch.Tensor:
        """Returns the scales of the static and dynamic gaussians."""
        if self.optimization_mode == OptimizationMode.STATIC:
            return self.gauss_params["scales"]
        if self.optimization_mode == OptimizationMode.DYNAMIC:
            return self.dynamic_params["d_scales"]

        return torch.cat((self.gauss_params["scales"], self.dynamic_params["d_scales"]), dim=0)
    
    @property
    def colors(self) -> torch.Tensor:
        """Returns the colors of the static and dynamic gaussians."""
        colors = torch.cat((self.gauss_params["features_dc"][:, None, :], self.gauss_params["features_rest"]), dim=1)
        if self.optimization_mode == OptimizationMode.STATIC:
            if self.config.sh_degree == 0:
                colors = torch.sigmoid(colors).squeeze(1)
            return colors
        d_colors = torch.cat((self.dynamic_params["d_features_dc"][:, None, :], self.dynamic_params["d_features_rest"]), dim=1)
        if self.optimization_mode == OptimizationMode.DYNAMIC:
            if self.config.sh_degree == 0:
                d_colors = torch.sigmoid(d_colors).squeeze(1)
            return d_colors
        
        colors = torch.cat((colors, d_colors), dim=0)
        if self.config.sh_degree == 0:
            colors = torch.sigmoid(colors).squeeze(1)
        return colors
    
    @property
    def opacities(self) -> torch.Tensor:
        """Returns the opacities of the static and dynamic gaussians."""
        if self.optimization_mode == OptimizationMode.STATIC:
            return self.gauss_params["opacities"]
        if self.optimization_mode == OptimizationMode.DYNAMIC:
            return self.dynamic_params["d_opacities"]

        return torch.cat((self.gauss_params["opacities"], self.dynamic_params["d_opacities"]), dim=0)

    @property
    def segmentation_ids(self) -> dict:
        static_seg_ids = torch.zeros(self.gauss_params["means"].shape[0], 1, device=self.device)
        if self.optimization_mode == OptimizationMode.STATIC:
            return static_seg_ids
        if self.optimization_mode == OptimizationMode.DYNAMIC:
            return self.dynamic_params["seg_ids"]
        return torch.cat((static_seg_ids, self.dynamic_params["seg_ids"]), dim=0)
    
    def _get_instance_isometry_loss(self, mean_diff: torch.Tensor, quat_diff: torch.Tensor, segmentation_ids: torch.Tensor) -> float:
        isometry_loss = 0.0

        unique_ids = torch.unique(segmentation_ids)
        for instance_id in unique_ids:
            instance_mask = (segmentation_ids == instance_id).squeeze(-1)
            if instance_mask.sum() < 2:
                continue
            instance_means = mean_diff[instance_mask]
            instance_quats = quat_diff[instance_mask]
            instance_quats = align_quaternion_signs(normalize_quat(instance_quats))

            mean_k = instance_means.mean(dim=0, keepdim=True)  
            quat_k = normalize_quat(instance_quats.mean(dim=0))  # [4]

            mean_loss = ((instance_means - mean_k)**2).sum() / instance_mask.sum()
            dot = torch.abs(torch.sum(instance_quats * quat_k, dim=-1)) 
            quat_loss = (1 - dot ** 2).mean()  # quaternion distance
            isometry_loss += mean_loss + quat_loss

        return isometry_loss / len(unique_ids) if len(unique_ids) > 0 else 0.0
    
    def _get_rasterize_colors(self, colors: torch.Tensor) -> torch.Tensor:
        if self.optimization_mode == OptimizationMode.STATIC and self.training:
            return colors
        
        seg_feat = F.one_hot(self.segmentation_ids.long().flatten(), num_classes=self._num_seg_classes)
        seg_feat = seg_feat.float().view(-1, self._num_seg_classes)
        return torch.cat([colors, seg_feat], dim=1)  # [N, 3 + num_classes]
    
    def _get_rasterize_backgrounds(self, background_color: torch.Tensor) -> torch.Tensor:
        background_color = background_color.unsqueeze(0)
        if self.optimization_mode == OptimizationMode.STATIC and self.training:
            return background_color
        
        black_background = torch.zeros((1, self._num_seg_classes)).to(background_color)
        return torch.cat([background_color, black_background], dim=-1)
    
    def _get_background_color(self):
        if self.optimization_mode == OptimizationMode.STATIC:
            return torch.zeros(3, device=self.device)
        return super()._get_background_color()
    
    def _get_outputs(self, cam_rast: CameraRasterize, render_mode: str, time_t: float) -> dict[str, Union[torch.Tensor, list]]:
        opt_step = self.static_step if self.optimization_mode == OptimizationMode.STATIC else self.dynamic_step
        self._additional_loss = 0
        self._instance_isometry_loss = 0.0
        
        time_t = 1.0 - time_t
        means, mean_diff = self.dynamic_means(time_t)  # [N, 3]
        quats, quat_diff = self.dynamic_quats(time_t)  # [N, 4]
        scales = self.scales  # [N, 3]
        opacities = self.opacities  # [N, 1]
        colors = self.colors  # [N, 3] or [N, 9] for SH
        
        sh_degree_to_use = self.config.sh_degree if self.config.sh_degree > 0 else None
        if self.optimization_mode != OptimizationMode.STATIC:
            eps_time_t = time_t + self._eps if time_t < 1 else time_t - self._eps
            t2_means_diff = self._get_position_flow(eps_time_t)
            t2_quats_diff = self._get_rotation_flow(eps_time_t)     
            # t2_color_diff = self._get_color_flow(eps_time_t, dynamic_mask)
            # self._additional_loss = self.config.add_loss_lambda * (F.mse_loss(mean_diff, t2_means_diff) + F.mse_loss(quat_diff, t2_quats_diff))
            self._instance_isometry_loss = self.config.instance_loss_lambda * self._get_instance_isometry_loss(mean_diff, quat_diff, self.dynamic_params["seg_ids"])

            # segmentation_ids = self.segmentation_ids
            # repulsion_loss, cohesion_loss, punished_flag = self.context_aware_segm_losses(means=means, seg_ids=segmentation_ids.squeeze(-1))
            # self.gauss_params["punished"].data[mask, 0] = punished_flag.float()
            # self._additional_loss += 0.5 * cohesion_loss + 0.5 * repulsion_loss

        absgrad = self.strategy.absgrad if self.optimization_mode == OptimizationMode.STATIC else self.dynamic_strategy.absgrad
        self._current_background = self._get_background_color()
        render, alpha, self.info = rasterization(
            means=means,
            quats=quats,  # rasterization does normalization internally
            scales=torch.exp(scales),
            opacities=torch.sigmoid(opacities).squeeze(-1),
            colors=self._get_rasterize_colors(colors),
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
            absgrad=absgrad,
            rasterize_mode=self.config.rasterize_mode,
            backgrounds=self._get_rasterize_backgrounds(self._current_background),
        )
        
        if self.training:
            if self.optimization_mode == OptimizationMode.STATIC:
                self.strategy.step_pre_backward(
                    self.gauss_params, self.optimizers, self.strategy_state, opt_step, self.info
                )
            else:
                self.dynamic_strategy.step_pre_backward(
                    self.dynamic_params, self.optimizers, self.dynamic_strategy_state, opt_step, self.info
                )
       
        return render, alpha
    
    def _get_downscale_factor(self):
        strategy_config = self.config.static_strategy_config if self.optimization_mode == OptimizationMode.STATIC else self.config.dynamic_strategy_config
        step = self.static_step if self.optimization_mode == OptimizationMode.STATIC else self.dynamic_step
        if self.training:
            return 2 ** max(
                (self.config.num_downscales - step // strategy_config.resolution_schedule),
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

        num_rgb_chnls = 3
        num_depth_chnls = 0
        num_segm_chnls = 0
        if self.config.output_depth_during_training or not self.training:
            render_mode = "RGB+ED"
            num_depth_chnls = 1  # add depth channel
        else:
            render_mode = "RGB"

        render, alpha = self._get_outputs(
            cam_rast=CameraRasterize(viewmat=viewmat, K_mat=K, W=W, H=H),
            render_mode=render_mode,
            time_t=time_t,
        )

        self.alpha = alpha[:, ...]
        rgb = torch.clamp(render[:, ..., :3], 0.0, 1.0)

        background = self._current_background
        if background.shape[0] == 3 and not self.training:
            background = background.expand(H, W, 3)

        segmentation_img = None
        if render.shape[-1] > num_rgb_chnls + num_depth_chnls:
            num_segm_chnls = self._num_seg_classes    
            self.segmentation_probs = render[:, ..., num_rgb_chnls:-num_depth_chnls].squeeze(0)
            label_map = torch.argmax(self.segmentation_probs, dim=-1).cpu().numpy()
            segmentation_img = torch.tensor(self._seg_colormap(label_map / num_segm_chnls)[..., :3], device=self.device)
            segmentation_img = (self.alpha * segmentation_img + (1 - self.alpha) * background).squeeze(0)

        # apply bilateral grid
        if self.config.use_bilateral_grid and self.training:
            if camera.metadata is not None and "cam_idx" in camera.metadata:
                rgb = self._apply_bilateral_grid(rgb, camera.metadata["cam_idx"], H, W)

        if render_mode == "RGB+ED":
            depth_im = render[:, ..., num_segm_chnls+num_segm_chnls:]
            depth_im = torch.where(alpha > 0, depth_im, 0).squeeze(0)
        else:
            depth_im = None
        
        return {
            "rgb": rgb.squeeze(0),  # type: ignore
            "depth": depth_im,  # type: ignore
            "segmentation": segmentation_img,  # type: ignore
            "accumulation": alpha.squeeze(0),  # type: ignore
            "background": background,  # type: ignore
        }  # type: ignore
    
    def get_gaussian_param_groups(self) -> dict[str, list[Parameter]]:
        return {
            name: [param] for name, param in dict({**self.gauss_params, **self.dynamic_params}).items()
        }

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> dict[str, torch.Tensor]:
        """Computes and returns the losses dict.

        Args:
            outputs: the output to compute loss dict to
            batch: ground truth batch corresponding to outputs
            metrics_dict: dictionary of metrics, some of which we can use for loss
        """
        seg_image = batch.get("seg_image", torch.ones_like(batch["image"][..., :1], dtype=torch.float32))
        seg_image = self._downscale_if_required(seg_image).to(self.device)
        pred_img = outputs["rgb"]
        gt_img = self.composite_with_background(self.get_gt_img(batch["image"]), outputs["background"])

        loss_dict = {}
        l1_mask = torch.ones(pred_img.shape[:2], dtype=torch.bool, device=self.device)
        depth_mask = torch.ones(pred_img.shape[:2], dtype=torch.bool, device=self.device)
        if self.optimization_mode == OptimizationMode.STATIC:
            static_gt_mask = seg_image == 0
            # gt_img = gt_img * static_gt_mask
            # pred_img = pred_img * static_gt_mask
            gt_img = torch.where(static_gt_mask, gt_img, outputs["background"])
            pred_img = torch.where(static_gt_mask, pred_img, outputs["background"])

            l1_mask = static_gt_mask.bool().squeeze(-1)
            depth_mask = l1_mask
        elif self.optimization_mode == OptimizationMode.DYNAMIC:
            # empty_segm_pred = torch.sum(self.segmentation_probs, dim=-1) < 0.05
            # pred_img = torch.where(empty_segm_pred[..., None], gt_img, pred_img)

            # pred_img = pred_img + (1 - self.alpha[0]) * gt_img

            dynamic_mask = seg_image != 0
            gt_img = torch.where(dynamic_mask, gt_img, outputs["background"])
            pred_object_map = torch.any(self.segmentation_probs[..., 1:] > 0, dim=-1) # ignore background
            l1_mask = dynamic_mask.bool().squeeze(-1) | pred_object_map
            depth_mask = dynamic_mask.bool().squeeze(-1)
        else:
            dynamic_mask = seg_image != 0
            pred_object_map = torch.any(self.segmentation_probs[..., 1:] > 0, dim=-1) # ignore background
            l1_mask = dynamic_mask.bool().squeeze(-1) | pred_object_map
        
        loss_dict = self._default_loss_dict(gt_img, pred_img, l1_mask)
        
        if self.config.output_depth_during_training and batch.get("depth_image") is not None:
            gt_depth = self.get_gt_img(batch["depth_image"])
            pred_depth_norm, gt_depth_norm = normalize_depths(outputs["depth"][depth_mask], gt_depth[depth_mask])
            loss_dict["depth_loss"] = self.config.depth_lambda * torch.abs(gt_depth_norm - pred_depth_norm).mean()
            if self.config.debug:
                from pathlib import Path
                import matplotlib.pyplot as plt
                import numpy as np
                import cv2
                mode = "dynamic" if self.optimization_mode == OptimizationMode.DYNAMIC else "static"
                img_results = Path("/cluster/home/smorkva/workspace/vis_images") / f"train_debug_{mode}"
                img_results.mkdir(parents=True, exist_ok=True)

                combined_rgb = torch.cat([gt_img, pred_img], dim=1)
                opt_step = self.static_step if self.optimization_mode == OptimizationMode.STATIC else self.dynamic_step
                with torch.no_grad():
                    cv2.imwrite(str(img_results / f"{opt_step:06d}.png"), (combined_rgb.cpu().numpy() * 255).astype(np.uint8))
                # combined_depth = torch.cat([gt_depth, outputs["depth"]], dim=1)

                # with torch.no_grad():
                #     plt.imshow(combined_depth.cpu().numpy(), cmap="plasma", vmin=1.5, vmax=3.5)
                #     plt.colorbar(label='Depth')
                #     plt.axis('off')
                #     plt.title('Depth Map (Fixed Scale)')
                #     plt.savefig(str(img_results / f"gt_{opt_step:06d}.png"), bbox_inches='tight', dpi=300)
                #     plt.close()

        loss_dict["additional_loss"] = self._additional_loss 
        loss_dict["instance_isometry_loss"] = self._instance_isometry_loss
        if "seg_image" in batch and self.optimization_mode != OptimizationMode.STATIC:
            empty_segm_pred = torch.sum(self.segmentation_probs, dim=-1) < 0.05
            foreground_mask = ~((seg_image == 0).bool().squeeze(-1) & empty_segm_pred).flatten()

            pred_probs = self.segmentation_probs.view(-1, self._num_seg_classes)  # [B*H*W, C]
            gt_segmentation = seg_image.flatten().long()  # [B*H*W]
            nll_loss = F.nll_loss(torch.log(pred_probs[foreground_mask] + 1e-8), gt_segmentation[foreground_mask]).item()
            loss_dict["segmentation_loss"] = self.config.segm_loss_lambda * nll_loss
        return loss_dict
    
    def dice_loss_from_ids(self, gt_seg_image, epsilon=1e-6):
        max_class = int(gt_seg_image.max().item())
        num_classes = max_class + 1
        pred_image = self.segmentation_probs[:, :, 0].squeeze(-1) * max_class
        gt_seg_image = self._downscale_if_required(gt_seg_image).to(self.device).squeeze(-1)

        # pred_ids, target_ids: [B, H, W] or [H, W]
        pred_ids = torch.round(pred_image).unsqueeze(0).long()
        target_ids = gt_seg_image.unsqueeze(0).long()

        # One-hot encode both
        pred_onehot = F.one_hot(pred_ids, num_classes=num_classes).permute(0, 3, 1, 2).float()
        target_onehot = F.one_hot(target_ids, num_classes=num_classes).permute(0, 3, 1, 2).float()
        pred_onehot = pred_onehot[:, 1:, :, :]  # Ensure correct shape
        target_onehot = target_onehot[:, 1:, :, :]  # Ensure correct

        # Dice computation
        intersection = (pred_onehot * target_onehot).sum(dim=(2, 3))
        union = pred_onehot.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))

        dice = (2 * intersection + epsilon) / (union + epsilon)
        return 1 - dice.mean()
    
    def _default_loss_dict(self, gt_img: torch.Tensor, pred_img: torch.Tensor, l1_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        # Ll2 = ((gt_img[l2_mask] - pred_img[l2_mask]) ** 2).mean()
        Ll1 = (torch.abs(gt_img[l1_mask] - pred_img[l1_mask])).mean()
        simloss = 1 - self.ssim(gt_img.permute(2, 0, 1)[None, ...], pred_img.permute(2, 0, 1)[None, ...])
        opt_step = self.static_step if self.optimization_mode == OptimizationMode.STATIC else self.dynamic_step
        if self.config.use_scale_regularization and opt_step % 10 == 0:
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

        if self.training:
            # Add loss from camera optimizer
            self.camera_optimizer.get_loss_dict(loss_dict)
            if self.config.use_bilateral_grid:
                loss_dict["tv_loss"] = 10 * total_variation_loss(self.bil_grids.grids)

        return loss_dict
    
    def _gaussian_shape_loss(self):
        big_gaussian_threshold = self.scene_scale * 0.01
        gaussian_scales = torch.exp(self.dynamic_params["d_scales"])  # [N, 3]
        gaussian_sizes = gaussian_scales.norm(dim=1)

        size_mask = gaussian_sizes > big_gaussian_threshold
        size_loss = torch.mean((gaussian_sizes[size_mask] - big_gaussian_threshold) ** 2)
        anisotropy_loss = torch.mean((gaussian_scales - gaussian_scales.mean(dim=1, keepdim=True)) ** 2)
        return size_loss + anisotropy_loss
    
    def context_aware_segm_losses(self, means, seg_ids):
        repulsion_loss = 0.0
        cohesion_loss = 0.0
        num_classes = int(seg_ids.max().item()) + 1

        scene_margin = self.scene_scale * 0.005
        punished_flag = torch.zeros_like(seg_ids, dtype=torch.bool)

        for i in range(1, num_classes):
            idx_i = seg_ids == i
            if idx_i.sum() == 0:
                continue
            centers_i = means[idx_i]  # [Ni, 3]
            centroid = centers_i.mean(dim=0, keepdim=True)
            distances = torch.norm(centers_i - centroid, dim=1) 
            threshold = torch.quantile(distances, 0.7)
            margin = (threshold * 1.5)
            outliers = distances > margin
            if outliers.sum() > 0:
                punished_flag[idx_i] = outliers
                excess = distances[outliers] - margin
                cohesion_loss += (excess ** 2).mean()

            dists_ii = torch.cdist(centers_i, centers_i)  # [Ni, Ni]
            close_to_i = (dists_ii < scene_margin).float().sum(dim=1)     # [Ni]
            min_neighbors = len(centers_i) * 0.05
            for j in range(1, num_classes):
                if i == j:
                    continue
                idx_j = seg_ids == j
                if idx_j.sum() == 0:
                    continue
                centers_j = means[idx_j]  # [Nj, 3]

                # Compute distances from each i to all j
                dists_ij = torch.cdist(centers_i, centers_j)  # [Ni, Nj]

                # Find j-dominant Gaussians: close to many js, but few is
                close_to_j = (dists_ij < scene_margin).float().sum(dim=1)     # [Ni]

                k = len(centers_j) * 0.01

                # Lonely Gaussians: close to others from j but not their own
                lonely_mask = (close_to_j >= k) & (close_to_i <= min_neighbors)
                lonely_dists = dists_ij[lonely_mask]  # [L, Nj]

                if lonely_dists.numel() > 0:
                    # Penalize only those close to class j
                    punished_flag[idx_i] = punished_flag[idx_i] | lonely_mask
                    penalties = (scene_margin - lonely_dists) ** 2
                    if penalties.numel() > 0:
                        repulsion_loss += penalties.mean()

        return repulsion_loss, cohesion_loss, punished_flag
    
    def smoothness_loss(self, mean_diff, quat_diff, seg_ids, epsilon=1e-6):
        loss = 0.0
        unique_ids = seg_ids.unique()
        
        for seg_id in unique_ids:
            idx = (seg_ids == seg_id)
            if idx.sum() <= 1:
                continue  # no pairs to compare
            
            # Select only Gaussians of this segment
            means_seg = mean_diff[idx]       # [M, 3]
            quats_seg = quat_diff[idx]       # [M, 4]
            
            # Pairwise differences
            mean_dists = torch.cdist(means_seg, means_seg, p=2)  # [M, M]
            
            # For quaternions: use angular distance
            # Normalize quats to avoid drift
            quats_seg = quats_seg / (quats_seg.norm(dim=1, keepdim=True) + epsilon)
            
            # Compute pairwise dot products for angular distance
            dot_products = torch.matmul(quats_seg, quats_seg.T).clamp(-1 + epsilon, 1 - epsilon)  # [M, M]
            # Angular distance = acos(|dot|)
            angles = torch.acos(dot_products.abs())
            
            # Penalize differences (excluding diagonal)
            mean_diff_loss = mean_dists.sum() - mean_dists.diag().sum()
            quat_diff_loss = angles.sum() - angles.diag().sum()
            
            # Normalize by number of pairs (M*(M-1))
            M = means_seg.shape[0]
            loss += (0.5 * mean_diff_loss + 0.5 * quat_diff_loss) / (M * (M - 1))
        
        loss /= unique_ids.numel()  # Average over segments
        return loss
    
    # def _get_segmentation_loss(self, gt_segmentation: torch.Tensor) -> torch.Tensor:
    #     if self.segmentation_probs is None:
    #         return torch.tensor(0.0, device=self.device)
        
    #     max_class = int(gt_segmentation.max().item())
    #     pred_segmentation = (self.segmentation_probs * max_class)[0, ..., 1]
    #     gt_segmentation = self._downscale_if_required(gt_segmentation).squeeze(-1)

    #     num_classes = max_class + 1
    #     loss = 0.0
    #     for c in range(0, num_classes):
    #         gt_mask = (gt_segmentation == c).float()
    #         dist_map = torch.tensor(distance_transform_edt((1 - gt_mask).cpu().numpy())).to(self.device)

    #         pred_mask = (pred_segmentation == c).float()
    #         loss += (pred_mask * dist_map).mean()
    #     loss /= num_classes
    #     return loss     

    def _inpaint_empty(self, rgb, segmentation):
        # filter image to (a) empty pixels and (b) background pixels
        d = 2
        index = faiss.IndexFlatL2(d)  # L2 = Euclidean distance
        gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)

        empty = segmentation == -1
        background = (segmentation >= 0) & (segmentation < (0.5 / self.num_classes))
        empty_pixels, background_pixels = torch.where(empty), torch.where(background)

        # copy closest background color to empty pixels
        if empty_pixels[0].size(0) > 0:
            # copy colors to background
            empty_pixels = torch.stack([empty_pixels[0], empty_pixels[1]], dim=1)
            background_pixels = torch.stack([background_pixels[0], background_pixels[1]], dim=1)

            gpu_index.add(background_pixels.float().cpu().numpy())
            _, idxs = gpu_index.search(empty_pixels.float().cpu().numpy(), k=1)
            idxs = idxs.flatten()
            copied_colors = rgb[background_pixels[idxs, 0], background_pixels[idxs, 1]]
            rgb[empty_pixels[:, 0], empty_pixels[:, 1]] = copied_colors

            # blur for more visually appealing effect
            rgb_blurred = gaussian_blur(rgb.permute(2, 0, 1), kernel_size=59).permute(1, 2, 0)
            rgb_blurred = gaussian_blur(rgb_blurred.permute(2, 0, 1), kernel_size=59).permute(1, 2, 0)

            rolling_background = rgb_blurred.detach().clone()
            # finally, composite into new image
            inpainted_rgb = rgb * (1 - empty[:, :, None].float()) + rolling_background * empty[:, :, None].float()
        else:
            inpainted_rgb = rgb

        return inpainted_rgb     

    @property
    def num_points(self):
        return self.gauss_params["means"].shape[0] + self.dynamic_params["d_means"].shape[0]      
    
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

        # empty_pixels = torch.where(outputs["segmentation"][..., 0] == -1)
        # empty_pixels = torch.stack([empty_pixels[0], empty_pixels[1]], dim=1)
        # predicted_rgb[empty_pixels[:, 0], empty_pixels[:, 1]] = gt_rgb[empty_pixels[:, 0], empty_pixels[:, 1]]
        # predicted_rgb = self._inpaint_empty(predicted_rgb, outputs["segmentation"][..., 0])
        cc_rgb = None

        combined_rgb = torch.cat([gt_rgb, predicted_rgb], dim=1)
        l1_error_img = torch.abs(gt_rgb - predicted_rgb).mean(dim=-1)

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
        num_points_objects = self.dynamic_params["seg_ids"].shape[0]
        metrics_dict = {"psnr": float(psnr.item()), 
                        "ssim": float(ssim), 
                        "ms-ssim": float(ms_ssim), 
                        "num_points": float(self.num_points),
                        "num_points_objects": float(num_points_objects)}  # type: ignore
        metrics_dict["lpips"] = float(lpips)

        if self.config.color_corrected_metrics:
            assert cc_rgb is not None
            cc_psnr = self.psnr(gt_rgb, cc_rgb)
            cc_ssim = self.ssim(gt_rgb, cc_rgb)
            cc_lpips = self.lpips(gt_rgb, cc_rgb)
            metrics_dict["cc_psnr"] = float(cc_psnr.item())
            metrics_dict["cc_ssim"] = float(cc_ssim)
            metrics_dict["cc_lpips"] = float(cc_lpips)

        images_dict = {"img": combined_rgb, "l1_error": l1_error_img[..., None]}

        return metrics_dict, images_dict
    
    def _get_position_flow(self, time_t: float):
        return self._get_polyfourier_fitting("mean_deform", time_t)
    
    def _get_rotation_flow(self, time_t: float):
        base_quaternion = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        quat_diff = base_quaternion + self._get_polyfourier_fitting("quat_deform", time_t)
        return quat_diff
        
    def _get_color_flow(self, time_t: float):
        return self._get_polyfourier_fitting("color_deform", time_t)

    def _get_polyfourier_fitting(self, param_name: str, time_t: float):
        lambda_s = self.dynamic_params["lambda_s"]
        lambda_b = self.dynamic_params["lambda_b"]
        parameter = self.dynamic_params[param_name]

        param_diff = get_polyfourier_fitting_deformation(parameter, lambda_s, lambda_b, time_t, self.device)

        return param_diff

