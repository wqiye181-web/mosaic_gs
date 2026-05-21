import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Literal, Optional, Type, Union, Dict

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import Parameter

import lpips

# metrics
from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchvision.transforms.functional import gaussian_blur
from pytorch_msssim import MS_SSIM, SSIM

from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.cameras.camera_optimizers import CameraOptimizer, CameraOptimizerConfig
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.scene_box import OrientedBox
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.models.base_model import Model
from nerfstudio.models.splatfacto import get_viewmat
from nerfstudio.model_components.lib_bilagrid import color_correct
from nerfstudio.utils.spherical_harmonics import RGB2SH, SH2RGB

from mosaic_gs.models.static_model import StaticGSModel, StaticGSModelConfig
from mosaic_gs.models.dynamic_model import DynamicModel, DynamicModelConfig
from mosaic_gs.utils.camera_torch import project_to_world, get_projection_info
from mosaic_gs.utils.eval_metrics import compute_masked_psnr, compute_ssim, get_compute_lpips
from mosaic_gs.strategies.rendering import rasterization


class OptimizationMode(Enum):
    # STATIC = 0
    DYNAMIC = 0
    ALL = 1

@dataclass
class CameraRasterize:
    viewmat: torch.Tensor
    K_mat: torch.Tensor
    W: int
    H: int
    time: float

def resize_image(image: torch.Tensor, d: int, max_pooling: bool=False):
    """
    Downscale images using the same 'area' method in opencv

    :param image shape [H, W, C]
    :param d downscale factor (must be 2, 4, 8, etc.)

    return downscaled image in shape [H//d, W//d, C]
    """
    import torch.nn.functional as tf

    image = image.to(torch.float32)
    if max_pooling:
        return tf.max_pool2d(image.permute(2, 0, 1)[None, ...], d, stride=d).squeeze(0).permute(1, 2, 0)
    weight = (1.0 / (d * d)) * torch.ones((1, 1, d, d), dtype=torch.float32, device=image.device)
    return tf.conv2d(image.permute(2, 0, 1)[:, None, ...], weight, stride=d).squeeze(1).permute(1, 2, 0)

def normalize_depths(depth: torch.Tensor, gt_depth: torch.Tensor):
    # Normalize both predicted depth and ground truth depth

    normalized_pred = depth / depth.max()
    normalized_gt = gt_depth / gt_depth.max()

    return normalized_pred, normalized_gt


@dataclass
class MosaicModelConfig(InstantiateConfig):
    _target: Type = field(default_factory=lambda: MosaicModel)

    static_model: StaticGSModelConfig = field(default_factory=StaticGSModelConfig)
    dynamic_model: DynamicModelConfig = field(default_factory=DynamicModelConfig)

    ssim_lambda: float = 0.2
    depth_lambda: float = 0.2
    rigidity_lambda: float = 0.2
    use_scale_regularization: bool = True
    max_gauss_ratio: float = 10.0
    num_downscales: int = 0
    resolution_schedule: int = 3000
    
    background_color: Literal["random", "black", "white"] = "random"
    color_corrected_metrics: bool = False
    sh_degree: int = 0
    sh_degree_interval: int = 1000
    with_camera_optimization: bool = False
    visualize_add_apps: bool = False
    """every n intervals turn on another sh degree"""

    use_absgrad: bool = True
    """Whether to use absgrad to densify gaussians, if False, will use grad rather than absgrad"""

    rasterize_mode: Literal["classic", "antialiased"] = "classic"
    depth_loss_type: Literal["l1", "pearson"] = "pearson"

    camera_optimizer: CameraOptimizerConfig = field(default_factory=lambda: CameraOptimizerConfig(mode="off"))
    """Config of the camera optimizer to use"""
    """
    Classic mode of rendering will use the EWA volume splatting with a [0.3, 0.3] screen space blurring kernel. This
    approach is however not suitable to render tiny gaussians at higher or lower resolution than the captured, which
    results "aliasing-like" artifacts. The antialiased mode overcomes this limitation by calculating compensation factors
    and apply them to the opacities of gaussians to preserve the total integrated density of splats.

    However, PLY exported with antialiased rasterize mode is not compatible with classic mode. Thus many web viewers that
    were implemented for classic mode can not render antialiased mode PLY properly without modifications.
    """


class MosaicModel(Model):
    config: MosaicModelConfig

    def __init__(
        self,
        *args,
        metadata: dict,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.static_model: StaticGSModel = self.config.static_model.setup(
            **kwargs, 
            sh_degree=self.config.sh_degree,
            points_dict=metadata["static_dict"]
        )
        self.dynamic_model: DynamicModel = self.config.dynamic_model.setup(
            **kwargs,
            sh_degree=self.config.sh_degree,
            points_dict=metadata["dynamic_dict"]
        )

        self.ssim = SSIM(data_range=1.0, size_average=True, channel=3)
        self.lpips = get_compute_lpips()

        self.step = 0
        self._downscale_factor = 0
        self._optimization_mode = OptimizationMode.ALL
        self._main_gauss_ids = None

    def load_state_dict(self, dict, **kwargs):  # type: ignore
        self.static_model.load_state_dict(dict, model_name="static_model", **kwargs)
        self.dynamic_model.load_state_dict(dict, model_name="dynamic_model", **kwargs)

    def add_skeleton(self, tracks: torch.Tensor, cameras: Cameras, depths: list[torch.Tensor], segmentation_ids: torch.Tensor, visibility: torch.Tensor):
        self.dynamic_model.add_skeleton(tracks, cameras, depths, segmentation_ids, visibility)

    def add_trajectories(
        self, 
        frames: torch.Tensor, 
        cameras: list[Cameras], 
        depths: list[torch.Tensor],
        query_points: torch.Tensor,
        segmentation_ids: torch.Tensor, 
        segmentation_masks: list[torch.Tensor],
    ):
        self.static_model.add_all_frame_points(frames, cameras, depths, segmentation_masks)
        self.dynamic_model.add_trajectories(frames, cameras, depths, query_points, segmentation_ids)

    def add_all_frame_points(self, frames: torch.Tensor, cameras: list[Cameras], depths: list[torch.Tensor], segmentation_masks: list[torch.Tensor]):
        frame_num = len(frames)
        frame_stride = 30
        for frame_idx in range(0, frame_num, frame_stride):
            self.static_model.add_points(cameras[frame_idx], frames[frame_idx], depths[frame_idx].squeeze(-1), segmentation_masks[frame_idx])
            self.dynamic_model.add_points(cameras[frame_idx], frames[frame_idx], depths[frame_idx].squeeze(-1), segmentation_masks[frame_idx])

    @property
    def num_points(self):
        return self.static_model.num_points + self.dynamic_model.num_points
    
    def populate_modules(self):
        # self.camera_optimizer: CameraOptimizer = self.config.camera_optimizer.setup(
        #     num_cameras=self.num_train_data, device="cpu"
        # )
        pass

    def step_cb(self, optimizers: Optimizers, step: int):
        self.step = step
        self.static_model.step_cb(optimizers, step)
        self.dynamic_model.step_cb(optimizers, step)

    def step_pre_backward(self):
        """Callback function to be executed before the `loss.backward()` call."""
        self.static_model.strategy.step_pre_backward(
            params=self.static_model.gauss_params,
            optimizers=self.static_model.optimizers,
            state=self.static_model.strategy_state,
            step=self.step,
            info=self.info,
        )
        self.dynamic_model.strategy.step_pre_backward(
            params=self.dynamic_model.gauss_params,
            optimizers=self.dynamic_model.optimizers,
            state=self.dynamic_model.strategy_state,
            step=self.step,
            info=self.info,
        )

    def step_post_backward(self, step: int):
        assert step == self.step

        static_mask = torch.ones(self.num_points, dtype=torch.bool, device=self.device)
        static_mask[self.static_model.num_points:] = False

        self.static_model.strategy.step_post_backward(
            params=self.static_model.gauss_params,
            optimizers=self.static_model.optimizers,
            state=self.static_model.strategy_state,
            step=self.step,
            info=self.info,
            packed=False,
            mask=static_mask,
        )
        dynamic_suffix = "d_"
        self.dynamic_model.strategy.step_post_backward(
            params=self.dynamic_model.gauss_params,
            optimizers=self.dynamic_model.optimizers,
            state=self.dynamic_model.strategy_state,
            step=self.step,
            info=self.info,
            packed=False,
            mask=~static_mask,
            suffix=dynamic_suffix
        )

    def get_training_callbacks(
        self, training_callback_attributes: TrainingCallbackAttributes
    ) -> List[TrainingCallback]:
        cbs = [
            TrainingCallback(
                [TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                self.step_cb,
                args=[training_callback_attributes.optimizers],
            ),
            TrainingCallback(
                [TrainingCallbackLocation.AFTER_TRAIN_ITERATION],
                self.step_post_backward,
            ),
        ]

        return cbs
    
    def set_downscale_factor(self, downscale_factor: int):
        self._downscale_factor = downscale_factor

    def set_downscale_sampling_gt(self, should_pool: bool):
        self.static_model.set_downscale_sampling_gt(should_pool)
        self.dynamic_model.set_downscale_sampling_gt(should_pool)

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

        if self.training:
            assert camera.shape[0] == 1, "Only one camera at a time"
            # optimized_camera_to_world = self.camera_optimizer.apply_to_camera(camera) if self.config.with_camera_optimization else camera.camera_to_worlds
            # if self.dynamic_model.should_update_neighbors(self.step - 1):
            #     self.dynamic_model.update_nearest_neighbors()
        # else:
        optimized_camera_to_world = camera.camera_to_worlds
        rast_cam = self._get_rasterize_camera(camera, optimized_camera_to_world)   
        if self.num_points > 0: 
            render, alpha = self._get_outputs(rast_cam)
        else:
            render = torch.zeros((1, rast_cam.H, rast_cam.W, 4), device=self.device)
            alpha = torch.zeros((1, rast_cam.H, rast_cam.W, 1), device=self.device)

        num_rgb_chnls = 3
        self.alpha = alpha[:, ...]

        background = self._get_background_color()
        rgb = render[:, ..., :num_rgb_chnls] + (1 - alpha) * background
        rgb = torch.clamp(rgb, 0.0, 1.0)
        if background.shape[0] == 3 and not self.training:
            background = background.expand(rast_cam.H, rast_cam.W, 3)

        num_segm_chnls = self.dynamic_model.num_seg_classes
        segmentation_probs = render[:, ..., num_rgb_chnls:num_rgb_chnls + num_segm_chnls].squeeze(0)
        label_map = torch.argmax(segmentation_probs, dim=-1).cpu().numpy()
        segmentation_img = self.dynamic_model.segmentation_colors[label_map]
        segmentation_img = (self.alpha * segmentation_img + (1 - self.alpha) * background).squeeze(0)
        segmentation_img = 0.7 * segmentation_img + 0.3 * rgb.squeeze(0)

        depth_im = render[:, ..., -1:]
        depth_im = torch.where(alpha > 0, depth_im, 0)

        outputs = {
            "rgb": rgb.squeeze(0),  # type: ignore
            # "rgb": segmentation_img,
            "depth": depth_im.squeeze(0),  # type: ignore
            "accumulation": alpha.squeeze(0),  # type: ignore
            "background": background,  # type: ignore
            "segmentation_image": segmentation_img,
        }  # type: ignore
        if not self.training and self.config.visualize_add_apps:
            rgb_edit = self.render2[:, ..., :num_rgb_chnls] + (1 - self.alpha2) * background
            rgb_edit = torch.clamp(rgb_edit, 0.0, 1.0)
            outputs["edit"] = rgb_edit.squeeze(0)

        return outputs

    def get_gaussian_param_groups(self) -> dict[str, list[Parameter]]:
        param_groups = self.static_model.get_gaussian_param_groups()
        param_groups.update(self.dynamic_model.get_gaussian_param_groups())
        return param_groups

    def get_loss_dict(self, outputs, batch, time: float, metrics_dict=None, visible_regions: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Computes and returns the losses dict.

        Args:
            outputs: the output to compute loss dict to
            batch: ground truth batch corresponding to outputs
            metrics_dict: dictionary of metrics, some of which we can use for loss
        """
        batch, outputs = self._preprocess_images(batch, outputs, visible_regions_mask=visible_regions)
        gt_img, pred_img = batch["image"], outputs["rgb"]

        Ll1 = torch.abs(gt_img - pred_img).mean()

        simloss = 1 - self.ssim(gt_img.permute(2, 0, 1)[None, ...], pred_img.permute(2, 0, 1)[None, ...])
        loss_dict = {
            "main_loss": (1 - self.config.ssim_lambda) * Ll1 + self.config.ssim_lambda * simloss
        }

        if self.config.use_scale_regularization and self.step % 10 == 0:
            scales = torch.cat([self.static_model.scales, self.dynamic_model.scales], dim=0)
            scale_exp = torch.exp(scales)
            scale_reg = (
                torch.maximum(
                    scale_exp.amax(dim=-1) / scale_exp.amin(dim=-1),
                    torch.tensor(self.config.max_gauss_ratio),
                )
                - self.config.max_gauss_ratio
            )
            scale_reg = 0.1 * scale_reg.mean()
            loss_dict["scale_reg"] = scale_reg

        if batch.get("depth_image") is not None:
            gt_depth, pred_depth = batch["depth_image"], outputs["depth"]
            invalid_depth = (gt_depth < 1e-5) | (gt_depth > 1e6) | torch.isinf(gt_depth) | torch.isnan(gt_depth)
            gt_depth = gt_depth[~invalid_depth]
            pred_depth = pred_depth[~invalid_depth]

            if self.config.depth_loss_type == "pearson":
                pred_centered = pred_depth - pred_depth.mean()
                gt_centered = gt_depth - gt_depth.mean()
                numerator = ((pred_centered) * (gt_centered)).sum()
                denominator = torch.sqrt(((pred_centered)**2).sum() * ((gt_centered)**2).sum()) + 1e-8

                correlation = numerator / denominator  # Pearson correlation loss
                loss_dict["depth_loss"] = self.config.depth_lambda * (1 - correlation).mean()
            else:
                pred_depth, gt_depth = normalize_depths(pred_depth, gt_depth)
                depth_loss = F.l1_loss(pred_depth, gt_depth)
                loss_dict["depth_loss"] = self.config.depth_lambda * depth_loss

        # if self.training:
        #     # Add loss from camera optimizer
        #     self.camera_optimizer.get_loss_dict(loss_dict)

        # loss_dict["rigidity_loss"] = self.dynamic_model.calculate_rigidity_loss() * self.config.rigidity_lambda
        return loss_dict

    @torch.no_grad()
    def get_outputs_for_camera(self, camera: Cameras, obb_box: Optional[OrientedBox] = None) -> Dict[str, torch.Tensor]:
        """Takes in a camera, generates the raybundle, and computes the output of the model.
        Overridden for a camera-based gaussian model.

        Args:
            camera: generates raybundle
        """
        if self.training:
            print(f"ERROR: get_outputs_for_camera called in training mode!")
            return {}
        
        assert camera is not None, "must provide camera to gaussian model"
        return self.get_outputs(camera.to(self.device))  # type: ignore
    
    def get_metrics_dict(self, outputs, batch, visible_regions: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        """Compute and returns metrics.

        Args:
            outputs: the output to compute loss dict to
            batch: ground truth batch corresponding to outputs
        """
        batch, outputs = self._preprocess_images(batch, outputs, visible_regions_mask=visible_regions)
        gt_rgb, predicted_rgb = batch["image"], outputs["rgb"]
        metrics_dict = {}
        predicted_rgb = torch.clip(predicted_rgb, 0.0, 1.0)
        metrics_dict["psnr"] = compute_masked_psnr(gt_rgb, predicted_rgb, visible_regions)
        metrics_dict["gaussian_count"] = self.num_points
        return metrics_dict

    def get_image_metrics_and_images(
        self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], visible_regions: torch.Tensor = None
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
        if self.training:
            print(f"ERROR: get_image_metrics_and_images called in training mode!")
            return {}, {}

        batch, outputs = self._preprocess_images(batch, outputs, visible_regions_mask=visible_regions)
        gt_rgb, predicted_rgb = batch["image"], outputs["rgb"]

        visible_regions = visible_regions[..., None]
        combined_rgb = torch.cat([gt_rgb * visible_regions, predicted_rgb * visible_regions], dim=1)
        l1_error_img = torch.abs(gt_rgb - predicted_rgb).mean(dim=-1)

        predicted_rgb = torch.clip(predicted_rgb, 0.0, 1.0)        
        psnr = compute_masked_psnr(gt_rgb, predicted_rgb, visible_regions)
        ssim = compute_ssim(gt_rgb, predicted_rgb, visible_regions)
        lpips = self.lpips(gt_rgb, predicted_rgb, visible_regions)

        # all of these metrics will be logged as scalars
        metrics_dict = {"psnr": float(psnr.item()), 
                        "ssim": float(ssim), 
                        "num_points": float(self.num_points),
                        "d_num_points": float(self.dynamic_model.num_points),}  # type: ignore
        metrics_dict["lpips"] = float(lpips)
        images_dict = {"rendered_img": predicted_rgb}
        images_dict["combined_img"] = combined_rgb
        if self.config.visualize_add_apps:
            images_dict["edit_img"] = outputs["edit"]
            images_dict["segmentation"] = outputs["segmentation_image"]
            
        return metrics_dict, images_dict
        

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        """Obtain the parameter groups for the optimizers

        Returns:
            Mapping of different parameter groups
        """
        gps = self.get_gaussian_param_groups()
        return gps
    
    def _get_outputs(self, cam_rast: CameraRasterize) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:     
        time = cam_rast.time.item()
        means3D = self.dynamic_model.dynamic_means(time)
        quats = self.dynamic_model.dynamic_quats(time)
        scales = self.dynamic_model.scales
        colors = self.dynamic_model.get_rasterize_colors() if not self.training else self.dynamic_model.colors
        opacities = self.dynamic_model.opacities

        if self._optimization_mode == OptimizationMode.ALL:
            means3D = torch.cat([self.static_model.means, means3D], dim=0)
            quats = torch.cat([self.static_model.quats, quats], dim=0)
            scales = torch.cat([self.static_model.scales, scales], dim=0)
            opacities = torch.cat([self.static_model.opacities, opacities], dim=0)

            colors_static = self.static_model.colors
            if not self.training:
                num_segm_classes = self.dynamic_model.num_seg_classes
                if colors_static.ndim == 2:
                    seg_feat = torch.zeros((self.static_model.num_points, num_segm_classes), device=self.device)
                else:
                    seg_feat = torch.zeros((self.static_model.num_points, colors_static.shape[1], num_segm_classes), device=self.device)
                seg_feat[..., 0] = 1.0  # static class is 0
                colors_static = torch.cat([colors_static, seg_feat], dim=-1)
            colors = torch.cat([colors_static, colors], dim=0)

        if self.config.sh_degree > 0:
            sh_degree_to_use = min(self.step // self.config.sh_degree_interval, self.config.sh_degree)
        else:
            sh_degree_to_use = None

        render, alpha, self.info = rasterization(
            means=means3D,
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
            render_mode="RGB+ED",
            sh_degree=sh_degree_to_use,
            sparse_grad=False,
            absgrad=self.config.use_absgrad,
            rasterize_mode=self.config.rasterize_mode,
        )
        if not self.training and self.config.visualize_add_apps:
            segmentation_ids = torch.cat([torch.zeros((self.static_model.num_points,1), dtype=torch.int64, device=self.device),
                                          self.dynamic_model.gauss_params["seg_ids"]], dim=0)
            
            mask_segm_ids = (segmentation_ids != 2).squeeze(-1)
            # colors_copy = colors.clone()
            # green_filter = torch.tensor([0.7, 1.1, 0.8], device=colors.device)
            # tinted_colors = SH2RGB(colors_copy[mask_segm_ids, :3]) * green_filter
            # tinted_colors = torch.clamp(tinted_colors, 0.0, 1.0)
            # colors_copy[mask_segm_ids, :3] = RGB2SH(tinted_colors)
            self.render2, self.alpha2, _ = rasterization(
                means=means3D[mask_segm_ids],
                quats=quats[mask_segm_ids],  # rasterization does normalization internally
                scales=torch.exp(scales[mask_segm_ids]),
                opacities=torch.sigmoid(opacities[mask_segm_ids]).squeeze(-1),
                colors=colors[mask_segm_ids],
                viewmats=cam_rast.viewmat,  # [1, 4, 4]
                Ks=cam_rast.K_mat,  # [1, 3, 3]
                width=cam_rast.W,
                height=cam_rast.H,
                packed=False,
                near_plane=0.01,
                far_plane=1e10,
                render_mode="RGB+ED",
                sh_degree=sh_degree_to_use,
                sparse_grad=False,
                absgrad=self.config.use_absgrad,
                rasterize_mode=self.config.rasterize_mode,
            )

        if self.training:
            self.step_pre_backward()
        return render, alpha
    
    def _get_rasterize_camera(self, camera: Cameras, camera_to_world: torch.Tensor) -> CameraRasterize:
        camera_scale_fac = self._get_downscale_factor()
        camera.rescale_output_resolution(1 / camera_scale_fac)

        viewmat = get_viewmat(camera_to_world)
        K = camera.get_intrinsics_matrices().cuda()
        W, H = int(camera.width.item()), int(camera.height.item())

        camera.rescale_output_resolution(camera_scale_fac)  # type: ignore
        return CameraRasterize(viewmat=viewmat, K_mat=K, W=W, H=H, time=camera.times[0])
    
    def _get_background_color(self):
        if self.config.background_color == "random":
            if self.training:
                background = torch.rand(3, device=self.device)
            else:
                background = torch.tensor([0.1490, 0.1647, 0.2157], device=self.device)
        elif self.config.background_color == "white":
            background = torch.ones(3, device=self.device)
        elif self.config.background_color == "black":
            background = torch.zeros(3, device=self.device)
        else:
            raise ValueError(f"Unknown background color {self.config.background_color}")
        return background
    
    def _get_downscale_factor(self):
        if self.training:
            # return 2 ** self._downscale_factor
            return 2 ** max(
                (self.config.num_downscales - self.step // self.config.resolution_schedule),
                0,
            )
        return 1

    def _downscale_if_required(self, image: torch.Tensor, max_pooling: bool=False):
        d = self._get_downscale_factor()
        if d > 1:
            return resize_image(image, d, max_pooling)
        return image

    def _get_gt_img(self, image: torch.Tensor, normalization: bool=False, max_pooling: bool=False):
        """Compute groundtruth image with iteration dependent downscale factor for evaluation purpose

        Args:
            image: tensor.Tensor in type uint8 or float32
        """
        if image.dtype == torch.uint8 and normalization:
            image = image.float() / 255.0
        gt_img = self._downscale_if_required(image, max_pooling)
        return gt_img.to(self.device)

    def _get_active_region_mask(self, seg_image: torch.Tensor):
        # if self.config.without_static_model:
        #     return torch.ones_like(seg_image, dtype=torch.bool)
        if self._optimization_mode == OptimizationMode.DYNAMIC:
            return seg_image != 0
        return torch.ones_like(seg_image, dtype=torch.bool)

    def _preprocess_images(self, batch: Dict, outputs: Dict, visible_regions_mask = None):
        new_batch = batch.copy()
        new_outputs = outputs.copy()
        if visible_regions_mask is None:
            new_outputs["rgb"] = outputs["rgb"]
            new_batch["image"] = self._get_gt_img(batch["image"], normalization=True)

            if "seg_image" in batch:
                new_batch["seg_image"] = self._get_gt_img(batch["seg_image"], max_pooling=True)
            if "depth_image" in batch:
                new_batch["depth_image"] = self._get_gt_img(batch["depth_image"])
        else: 
            new_batch["image"] = outputs["background"].clone()
            new_batch["image"][visible_regions_mask] = batch["image"][visible_regions_mask]

            new_outputs["rgb"] = outputs["background"].clone()
            new_outputs["rgb"][visible_regions_mask] = outputs["rgb"][visible_regions_mask]

        if "seg_image" in new_batch:
            seg_mask = self._get_active_region_mask(new_batch["seg_image"])
            new_batch["image"] = torch.where(seg_mask, new_batch["image"], outputs["background"])
            if "depth_image" in batch:
                new_batch["depth_image"] = torch.where(seg_mask, new_batch["depth_image"], 0)
        return new_batch, new_outputs  

