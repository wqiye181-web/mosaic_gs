from dataclasses import dataclass, field
from typing import Type, Dict

import torch
from torch.nn import Parameter

from pytorch_msssim import SSIM

from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.models.base_model import Model
from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.utils.spherical_harmonics import RGB2SH, SH2RGB, num_sh_bases

from gsplat.strategy import DefaultStrategy

from mosaic_gs.utils.strategy import get_lapla_norm
from mosaic_gs.utils.camera_torch import project_to_world
from mosaic_gs.strategies.dynamic_strategy import CustomStrategy


@dataclass
class StaticGSModelConfig(InstantiateConfig):
    _target: Type = field(default_factory=lambda: StaticGSModel)
    
    cull_scale_thresh: float = 0.2
    cull_opacity: float = 0.1

    color_corrected_metrics: bool = False

    # density strategy
    init_proba_scaler: float = 1
    max_num_main_gaussian: int = 10
    pool_ground_truth: bool = True

    should_learn_base_mean: bool = True

    # densification strategy parameters
    warmup_length: int = 500
    """period of steps where refinement is turned off"""
    refine_every: int = 100
    """period of steps where gaussians are culled and densified"""
    cull_alpha_thresh: float = 0.1
    """threshold of opacity for culling gaussians. One can set it to a lower value (e.g. 0.005) for higher quality."""
    cull_scale_thresh: float = 0.5
    """threshold of scale for culling huge gaussians"""
    reset_alpha_every: int = 30
    """Every this many refinement steps, reset the alpha"""
    densify_grad_thresh: float = 0.0008
    """threshold of positional gradient norm for densifying gaussians"""
    use_absgrad: bool = True
    """Whether to use absgrad to densify gaussians, if False, will use grad rather than absgrad"""    
    densify_size_thresh: float = 0.01
    """below this size, gaussians are *duplicated*, otherwise split"""
    n_split_samples: int = 2
    """number of samples to split gaussians into"""
    cull_screen_size: float = 0.15
    """if a gaussian is more than this percent of screen space, cull it"""
    split_screen_size: float = 0.05
    """if a gaussian is more than this percent of screen space, split it"""
    stop_screen_size_at: int = 4000
    """stop culling/splitting at this step WRT screen size of gaussians"""
    stop_split_at: int = 15000
    """stop splitting at this step"""


class StaticGSModel(Model):
    config: StaticGSModelConfig

    def __init__(
        self,
        *args,
        points_dict: dict[str, torch.Tensor],
        sh_degree: int,
        **kwargs,
    ):
        self._sh_degree = sh_degree
        self._points_dict = points_dict

        super().__init__(*args, **kwargs)
        self.step = 0

        self.scene_scale = self.scene_box.get_diagonal_length().item()
        self.ssim = SSIM(data_range=1.0, size_average=True, channel=3)

        radius = 3
        self.disc_kernel = torch.zeros(1, 1, 2 * radius + 1, 2 * radius + 1)
        y, x = torch.meshgrid(
            torch.arange(-radius, radius + 1),
            torch.arange(-radius, radius + 1),
            indexing="ij",
        )
        self.disc_kernel[0, 0, torch.sqrt(x**2 + y**2) <= radius + 0.5] = 1
        self.disc_kernel = self.disc_kernel.cuda() / self.disc_kernel.sum()
        self._downscale_factor: int = 1
        self._main_gaussian_ids = None
        self._downscale_sampling_gt = self.config.pool_ground_truth

        self.strategy, self.strategy_state = self._create_strategy()

    # def populate_modules(self):
    #     num_points = 0
    #     self.gauss_params = torch.nn.ParameterDict(
    #         {
    #             "means": torch.empty(num_points, 3),
    #             "scales": torch.empty(num_points, 3),
    #             "quats": torch.empty(num_points, 4),
    #             "features_dc": torch.empty(num_points, 1, 3),
    #             "features_rest": torch.empty(num_points, (self._sh_degree + 1) ** 2 - 1, 3),
    #             "opacities": torch.empty(num_points, 1),
    #         }
    #     )
    #     self.gauss_params["means"].requires_grad_(self.config.should_learn_base_mean)

    def populate_modules(self):
        points = self._points_dict["points"]
        num_points = points.shape[0]
        quat_init = torch.zeros(num_points, 4)
        quat_init[:, 0] = 1
        self.gauss_params = torch.nn.ParameterDict(
            {
                "means": self._points_dict["points"],
                "scales": self._points_dict["scales"],
                "quats": quat_init,
                "features_dc": self._points_dict["f_dc"],
                "features_rest": torch.zeros(num_points, (self._sh_degree + 1) ** 2 - 1, 3),
                "opacities": torch.logit(0.1 * torch.ones(num_points, 1)),
            }
        )

    def _create_strategy(self) -> tuple[CustomStrategy, dict]:
        strategy = CustomStrategy(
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
        strategy_state = strategy.initialize_state(scene_scale=self.scene_scale)
        return strategy, strategy_state

    def load_state_dict(self, dict, model_name, **kwargs):  # type: ignore
        # resize the parameters to match the new number of points
        self.step = 30000
        if f"{model_name}.gauss_params.means" in dict:
            # For backwards compatibility, we remap the names of parameters from
            # means->gauss_params.means since old checkpoints have that format
            for p in self.gauss_params.keys():
                dict[f"gauss_params.{p}"] = dict[f"{model_name}.gauss_params.{p}"]
        for name, param in self.gauss_params.items():
            old_shape = param.shape
            new_shape = (dict[f"gauss_params.{name}"].shape[0],) + old_shape[1:]
            self.gauss_params[name] = torch.nn.Parameter(torch.zeros(new_shape, device=self.device))

        for name, buffer in self.named_buffers():
            state_value = dict.get(f"{model_name}.{name}", torch.zeros((self.num_points, *buffer.shape[1:]))).to(self.device)
            self.register_buffer(name, state_value)
            
        super().load_state_dict(dict, **kwargs)

    def add_all_frame_points(
        self, 
        frames: torch.Tensor, 
        cameras: list[Cameras], 
        depths: list[torch.Tensor],
        segmentation_masks: list[torch.Tensor],
    ):
        frame_num = len(frames)
        frame_stride = 20 if frame_num > 50 else 3
        for frame_idx in range(0, frame_num, frame_stride):
            self.add_points(cameras[frame_idx], frames[frame_idx], depths[frame_idx].squeeze(-1), segmentation_masks[frame_idx])

    def add_points(self, camera: Cameras, gt_rgb: torch.Tensor, gt_depth: torch.Tensor, segmentation_mask: torch.Tensor):
        valid_depth_mask = (gt_depth > 1e-5) & (gt_depth < 1e6) & ~torch.isnan(gt_depth)

        init_proba = self.config.init_proba_scaler * get_lapla_norm(gt_rgb, self.disc_kernel, pool_factor=4)
        sample_mask = torch.rand_like(init_proba) < init_proba  # eq. 3\
        static_mask = segmentation_mask == 0
        sample_mask = sample_mask & valid_depth_mask & (static_mask if self._optimizer_name_suffix == "" else ~static_mask).squeeze(-1)
        
        H, W = gt_rgb.shape[:2]
        sample_uv = torch.stack(torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij'), dim=-1).to(self.device)
        sample_uv = sample_uv[sample_mask]

        new_pts = project_to_world(camera[0], gt_depth, sample_uv)
        camera_f = camera[0].fx

        f_dc = gt_rgb[sample_mask]
        f_dc = RGB2SH(f_dc.unsqueeze(1))

        ## Initialize Scales  eq. 4
        sampled_init_proba = init_proba[sample_mask]
        scales = 1 / (2 * torch.sqrt(sampled_init_proba))
        scales.clamp_(1, W / 10)
        scales = gt_depth[sample_mask] * scales / camera_f
        scales = torch.log(scales.clamp(1e-6, 1e6)).unsqueeze(-1).repeat(1, 3)

        opacities = torch.logit(0.3 * torch.ones((f_dc.shape[0], 1), device=self.device))
        ## Initialize SH, rotations as identity
        f_rest = torch.zeros(
            f_dc.shape[0],
            (self._sh_degree + 1) * (self._sh_degree + 1) - 1,
            3,
            device=self.device,
        )
        rots = torch.zeros(f_dc.shape[0], 4, device=self.device)
        rots[:, 0] = 1
        
        new_gaussians: dict[str, torch.Tensor] = {
            "means": new_pts,
            "scales": scales,
            "quats": rots,
            "features_dc": f_dc,
            "features_rest": f_rest,
            "opacities": opacities,
        }
        new_dynamic_params = self._get_additional_new_params(new_gaussians, sample_mask, camera.times[0].item(), segmentation_mask)
        new_gaussians.update(new_dynamic_params)
        valid_gs_mask = torch.ones(self.num_points, device=self.device, dtype=torch.bool)
        self._add_new_gaussians(valid_gs_mask, new_gaussians)

    def set_downscale_factor(self, downscale_factor: int):
        self._downscale_factor = downscale_factor

    def set_main_gaussian_id(self, main_gaussian_ids: torch.Tensor):
        self._main_gaussian_ids = main_gaussian_ids

    def requires_grad(self, requires_grad: bool):
        for param in self.parameters():
            param.requires_grad = requires_grad

    @property
    def num_points(self):
        return self.means.shape[0]
    
    @property
    def means(self):
        return self.gauss_params["means"]

    @property
    def scales(self):
        return self.gauss_params["scales"]

    @property
    def quats(self):
        return self.gauss_params["quats"]

    @property
    def features_dc(self):
        return self.gauss_params["features_dc"]

    @property
    def features_rest(self):
        return self.gauss_params["features_rest"]

    @property
    def opacities(self):
        return self.gauss_params["opacities"]

    @property
    def colors(self):
        colors = torch.cat([self.features_dc, self.features_rest], dim=1)  # [N, 1 + shs_bases, 3]
        if self._sh_degree == 0:
            colors = torch.sigmoid(colors).squeeze(1)
        return colors    

    def step_cb(self, optimizers: Optimizers, step):
        self.step = step
        self.optimizers = optimizers.optimizers

    def prune_gaussians(self, step: int):
        valid_gs_mask = torch.sigmoid(self.opacities).squeeze(-1) > self.config.cull_opacity
        valid_gs_mask *= torch.exp(self.scales).max(dim=-1).values < (self.config.cull_scale_thresh * self.scene_scale)
        self._add_new_gaussians(valid_gs_mask, {})
    
    def get_gaussian_param_groups(self) -> dict[str, list[Parameter]]:
        return {
            f"{self._optimizer_name_suffix}{name}": [param] for name, param in dict(**self.gauss_params).items()
        }

    def get_additional_losses(self, time: float):
        return {}

    def set_downscale_sampling_gt(self, should_pool: bool):
        self._downscale_sampling_gt = should_pool
                
    @torch.no_grad()
    def update_parameters(self, camera: Cameras, batch: Dict, outputs: Dict):
        gt_rgb, predicted_rgb = batch["image"], outputs["rgb"]
        gt_depth = batch["depth_image"].squeeze(-1)
        valid_depth_mask = (gt_depth > 0) & (gt_depth < 1e6) & ~torch.isnan(gt_depth)

        init_proba = self.config.init_proba_scaler * get_lapla_norm(gt_rgb, self.disc_kernel, should_pool=self._downscale_sampling_gt)
        penalty = self.config.init_proba_scaler * get_lapla_norm(predicted_rgb, self.disc_kernel)
        sample_prob = init_proba - penalty
        sample_mask = torch.rand_like(init_proba) < sample_prob  # eq. 3
        sample_mask = sample_mask & valid_depth_mask
        
        H, W = gt_rgb.shape[:2]
        sample_uv = torch.stack(torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij'), dim=-1).to(self.device)
        sample_uv = sample_uv[sample_mask]

        new_pts = project_to_world(camera[0], gt_depth, sample_uv)
        camera_f = camera[0].fx

        f_dc = gt_rgb[sample_mask]
        f_dc = RGB2SH(f_dc.unsqueeze(1))

        ## Initialize Scales  eq. 4
        sampled_init_proba = init_proba[sample_mask]
        scales = 1 / (2 * torch.sqrt(sampled_init_proba))
        scales.clamp_(1, W / 10)
        scales = gt_depth[sample_mask] * scales / camera_f
        scales = torch.log(scales.clamp(1e-6, 1e6)).unsqueeze(-1).repeat(1, 3)

        opacities = torch.logit(0.3 * torch.ones((f_dc.shape[0], 1), device=self.device))
        ## Initialize SH, rotations as identity
        f_rest = torch.zeros(
            f_dc.shape[0],
            (self._sh_degree + 1) * (self._sh_degree + 1) - 1,
            3,
            device=self.device,
        )
        rots = torch.zeros(f_dc.shape[0], 4, device=self.device)
        rots[:, 0] = 1
        
        new_gaussians: dict[str, torch.Tensor] = {
            "means": new_pts,
            "scales": scales,
            "quats": rots,
            "features_dc": f_dc,
            "features_rest": f_rest,
            "opacities": opacities,
        }
        new_dynamic_params = self._get_additional_new_params(batch, new_gaussians, sample_mask, camera.times[0].item())
        new_gaussians.update(new_dynamic_params)

        valid_gs_mask = torch.sigmoid(self.opacities).squeeze(-1) > self.config.cull_opacity
        valid_gs_mask *= torch.exp(self.scales).max(dim=-1).values < (self.config.cull_scale_thresh * self.scene_scale)
        if self.num_points > 0 and self._main_gaussian_ids is not None:
            selected_main_gaussians = self._main_gaussian_ids[:, sample_mask]
            ids, counts = torch.unique(
                selected_main_gaussians[selected_main_gaussians >= 0],
                return_counts=True,
            )
            valid_gs_mask[ids] *= counts < self.config.max_num_main_gaussian
            
        self._add_new_gaussians(valid_gs_mask, new_gaussians)
        # print(f"Num points {self.num_points}")

    def _get_additional_new_params(self, batch: Dict, new_gaussians: dict[str, torch.Tensor], sample_mask: torch.Tensor, time: float):
        return {}

    @property
    def _optimizer_name_suffix(self) -> str:
        return ""
    
    def _add_new_gaussians(self, valid_gs_mask: torch.Tensor, new_gaussians: dict[str, torch.Tensor]):
        params = self.gauss_params

        for par_name in params.keys():
            if par_name == "skeleton" or par_name == "skeleton_ids" or par_name == "visibility":
                continue
            optimizer = self.optimizers[f"{self._optimizer_name_suffix}{par_name}"]

            for i, param_group in enumerate(optimizer.param_groups):
                param = param_group["params"][0]
                extension_tensor = new_gaussians.get(par_name, torch.zeros((0, *param.shape[1:]), device=self.device))

                p_state = optimizer.state[param]
                del optimizer.state[param]
                for key in p_state.keys():
                    if key != "step":
                        p_state[key] = torch.cat([p_state[key][valid_gs_mask], torch.zeros_like(extension_tensor)], dim=0).contiguous()

                param_new = torch.nn.Parameter(torch.cat([param[valid_gs_mask], extension_tensor]), requires_grad=param.requires_grad)
                optimizer.param_groups[i]["params"] = [param_new]
                optimizer.state[param_new] = p_state
                params[par_name] = param_new

        for name, buffer in self.named_buffers():
            extension_tensor = new_gaussians.get(name, torch.zeros((0, *buffer.shape[1:]), device=self.device))
            new_buffer_value = torch.cat([buffer[valid_gs_mask], extension_tensor], dim=0).contiguous()
            self.register_buffer(name, new_buffer_value)
