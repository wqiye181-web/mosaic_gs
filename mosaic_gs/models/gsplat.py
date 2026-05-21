from dataclasses import dataclass, field
from typing import List, Type, Union, Dict

import torch

from nerfstudio.models.splatfacto import SplatfactoModelConfig, SplatfactoModel
from nerfstudio.cameras.cameras import Cameras
from mosaic_gs.utils.eval_metrics import compute_masked_psnr, compute_ssim, get_compute_lpips
    

@dataclass
class GSplatModelConfig(SplatfactoModelConfig):
    _target: Type = field(default_factory=lambda: GSplatModel)

    sh_degree: int = 0
    num_downscales: int = 1


class GSplatModel(SplatfactoModel):
    config: GSplatModelConfig

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.lpips_2 = get_compute_lpips()

    def forward(self, ray_bundle: Cameras, batch: Dict) -> Dict[str, Union[torch.Tensor, List]]:
        if self.collider is not None:
            ray_bundle = self.collider(ray_bundle)

        return self.get_outputs(ray_bundle)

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

        gt_rgb, predicted_rgb = batch["image"], outputs["rgb"]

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
        images_dict = {"img": combined_rgb, "l1_error": l1_error_img[..., None], "rendered_img": predicted_rgb}

        return metrics_dict, images_dict